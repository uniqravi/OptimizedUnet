"""
Deep Supervision Trainer.

Extends DiscreteUNetTrainer to handle multi-output training with auxiliary heads
while keeping validation logic unchanged.
"""
from typing import Dict
import numpy as np
import torch
from tqdm import tqdm

from training.unet_training.trainer import UNetTrainer


class DeepSupervisionTrainer(UNetTrainer):
    """
    Trainer for U-Net models with deep supervision.

    Extends UNetTrainer to:
    1. Compute weighted loss from multiple outputs during training
    2. Keep validation unchanged (model.eval() returns only main output)
    3. Log auxiliary losses to TensorBoard

    The model must return:
    - Training mode: List of [main_output, aux_output_1, aux_output_2, ...]
    - Eval mode: Single tensor (main_output only)
    """

    def __init__(
        self,
        config,
        model,
        train_loader,
        val_loader,
        val_loader_patches=None,
        device=None,
        aux_loss_weights: list[float] | None = None,
    ):
        """
        Args:
            config: Training configuration
            model: UNetDeepSupervisionModel instance (base_model + aux_heads)
            train_loader: Training data loader
            val_loader: Validation data loader
            val_loader_patches: Optional patch-based validation loader
            device: Training device
            aux_loss_weights: Weights for auxiliary losses (default: [0.3, 0.5])
                Main output always has weight 1.0

        Implementation:
            - Training: Uses full supervision model (base + aux heads)
            - Validation: Uses ONLY base model (no aux heads)
            - This ensures validation metrics reflect actual model performance
        """
        # Store supervision model for training (will be used in train_epoch)
        # This has base_model + aux_heads
        self._supervision_model = model

        # Store base model separately - we'll use this for parent init
        # Parent will set self.model = self._build_model() which returns base_model
        self._base_model_for_parent = model.base_model

        # Initialize parent trainer (builds optimizer, scheduler, etc.)
        # Parent calls self._build_model() which we override to return base model
        # Parent also calls self._build_optimizer() which we override to use supervision model
        # Parent moves self.model to device, which moves base_model
        # So self.model will be the base model (used for validation)
        super().__init__(config, train_loader, val_loader, val_loader_patches, device)

        # Move supervision model to device (ensures aux_heads are also on device)
        # Note: base_model is shared, so it's already on device from parent init
        self._supervision_model = self._supervision_model.to(self.device)

        # Now:
        # - self.model = base model on device (used by inherited validate() method)
        # - self._supervision_model = base + aux heads on device (used in our train_epoch())

        # Set auxiliary loss weights
        if aux_loss_weights is None:
            # Default: stages closer to output get higher weight
            aux_loss_weights = [0.3, 0.5]

        self.aux_loss_weights = [1.0] + list(aux_loss_weights)  # [1.0, 0.3, 0.5]

        # Handle base model freezing if requested
        if config.freeze_base_model:
            self.freeze_base_model()
        else:
            self.unfreeze_base_model()

        # Print configuration
        print(f"\n{'='*100}")
        print("Deep Supervision Training Configuration")
        print(f"{'='*100}")
        print(f"  Loss weights:")
        print(f"    Main output:  {self.aux_loss_weights[0]:.2f}")
        for i, weight in enumerate(aux_loss_weights):
            print(f"    Auxiliary {i+1}:   {weight:.2f}")
        print(f"  Total weight: {sum(self.aux_loss_weights):.2f}")
        print(f"  Training: Uses supervision model (base + aux heads)")
        print(f"  Validation: Uses ONLY base model (no aux heads)")

        if config.freeze_base_model:
            print(f"\n  🧊 BASE MODEL FROZEN - Only training auxiliary heads")
            print(f"     Trainable params: {sum(p.numel() for p in self._supervision_model.parameters() if p.requires_grad):,}")
            print(f"     Total params:     {sum(p.numel() for p in self._supervision_model.parameters()):,}")
        else:
            print(f"\n  🔥 BASE MODEL UNFROZEN - Training entire model")
            print(f"     Trainable params: {sum(p.numel() for p in self._supervision_model.parameters() if p.requires_grad):,}")

        print(f"{'='*100}\n")

    def _build_model(self):
        """
        Override parent's _build_model to return the base model.

        Parent's __init__ calls this and sets self.model = self._build_model()
        We return the base model so validation uses it directly.
        """
        return self._base_model_for_parent

    def _build_optimizer(self):
        """
        Override parent's _build_optimizer to use supervision model parameters.

        Optimizer must train BOTH base model AND auxiliary heads.
        """
        # Use supervision model parameters (base + aux heads)
        params = self._supervision_model.parameters()

        if self.config.optimizer.lower() == "adam":
            return torch.optim.Adam(
                params,
                lr=self.config.learning_rate,
                betas=self.config.betas,
                weight_decay=self.config.weight_decay,
            )
        elif self.config.optimizer.lower() == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.config.learning_rate,
                betas=self.config.betas,
                weight_decay=self.config.weight_decay,
            )
        elif self.config.optimizer.lower() == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.config.learning_rate,
                momentum=self.config.sgd_momentum,
                weight_decay=self.config.weight_decay,
                nesterov=self.config.sgd_nesterov,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.config.optimizer}")

    def freeze_base_model(self):
        """
        Freeze base model parameters - only aux heads will be trained.

        Use this to settle auxiliary heads first without disturbing
        the already well-trained base model.
        """
        for param in self._supervision_model.base_model.parameters():
            param.requires_grad = False

        print(f"🧊 Base model frozen. Only auxiliary heads will be trained.")

    def unfreeze_base_model(self):
        """
        Unfreeze base model parameters - train entire model.

        Use this after aux heads have settled to fine-tune the whole model.
        """
        for param in self._supervision_model.base_model.parameters():
            param.requires_grad = True

        print(f"🔥 Base model unfrozen. Training entire model (base + aux heads).")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train one epoch with deep supervision.

        Computes weighted loss from all outputs:
        total_loss = w0 * loss(main) + w1 * loss(aux1) + w2 * loss(aux2) + ...

        Uses self._supervision_model (base + aux heads) for training.
        """
        # Use supervision model for training (has aux heads)
        # Note: base model is part of supervision model, so this sets both to train mode
        self._supervision_model.train()

        pbar = tqdm(
            total=len(self.train_loader),
            desc=f"Epoch {epoch+1}/{self.config.num_epochs} [Deep Supervision]",
            ncols=140,
        )

        # Metrics accumulators
        epoch_loss = 0.0
        epoch_main_loss = 0.0
        epoch_aux_losses = [0.0] * (len(self.aux_loss_weights) - 1)
        num_batches = 0
        patch_seen = 0
        epoch_fg_ratios = []  # Track foreground ratios for sanity check

        for batch in self.train_loader:
            # Sanity check: Compute foreground ratio BEFORE moving to GPU
            lbl = batch["label"]  # shape (B,1,D,H,W)
            fg_ratio = (lbl > 0).float().mean().item()
            epoch_fg_ratios.append(fg_ratio)

            # Move to device
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            if self.config.use_amp:
                # Mixed precision training
                with torch.cuda.amp.autocast():
                    # Use supervision model (base + aux heads) for forward pass
                    outputs = self._supervision_model(images)

                    # Verify model returns list in training mode
                    if not isinstance(outputs, list):
                        raise RuntimeError(
                            f"Deep supervision model must return list in training mode, "
                            f"got {type(outputs)}. Check model.training is True and "
                            f"model is UNetDeepSupervisionModel instance."
                        )

                    # Compute weighted loss
                    total_loss = torch.tensor(0.0, device=self.device)
                    loss_components = []

                    for output, weight in zip(outputs, self.aux_loss_weights):
                        component_loss = self.criterion(output, labels.long())
                        total_loss = total_loss + weight * component_loss
                        loss_components.append(component_loss.item())

                # Backward pass with gradient scaling
                self.scaler.scale(total_loss).backward()

                # Gradient clipping (must clip ALL parameters: base + aux heads)
                if self.config.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self._supervision_model.parameters(),  # Clip base + aux heads
                        self.config.max_grad_norm
                    )

                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()

            else:
                # Standard precision training
                # Use supervision model (base + aux heads) for forward pass
                outputs = self._supervision_model(images)

                # Verify model returns list in training mode
                if not isinstance(outputs, list):
                    raise RuntimeError(
                        f"Deep supervision model must return list in training mode, "
                        f"got {type(outputs)}. Check model.training is True and "
                        f"model is UNetDeepSupervisionModel instance."
                    )

                # Compute weighted loss
                total_loss = torch.tensor(0.0, device=self.device)
                loss_components = []

                for output, weight in zip(outputs, self.aux_loss_weights):
                    component_loss = self.criterion(output, labels.long())
                    total_loss = total_loss + weight * component_loss
                    loss_components.append(component_loss.item())

                # Backward pass
                total_loss.backward()

                # Gradient clipping (must clip ALL parameters: base + aux heads)
                if self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self._supervision_model.parameters(),  # Clip base + aux heads
                        self.config.max_grad_norm
                    )

                # Optimizer step
                self.optimizer.step()

            # Accumulate losses
            epoch_loss += total_loss.item()
            epoch_main_loss += loss_components[0]
            for i, aux_loss in enumerate(loss_components[1:]):
                epoch_aux_losses[i] += aux_loss

            num_batches += 1
            B_eff = images.shape[0]
            patch_seen += B_eff

            # Update progress bar
            postfix = {
                "loss": f"{total_loss.item():.4f}",
                "main": f"{loss_components[0]:.4f}",
            }
            for i, aux_loss in enumerate(loss_components[1:]):
                postfix[f"aux{i+1}"] = f"{aux_loss:.4f}"
            postfix["patches"] = patch_seen

            pbar.set_postfix(postfix)
            pbar.update(1)

            # Log to TensorBoard
            if self.global_step % self.config.log_interval == 0:
                self.logger.log_scalar("train/loss_total", total_loss.item(), self.global_step)
                self.logger.log_scalar("train/loss_main", loss_components[0], self.global_step)

                for i, aux_loss in enumerate(loss_components[1:]):
                    self.logger.log_scalar(f"train/loss_aux_{i+1}", aux_loss, self.global_step)

                # Flush periodically
                if self.global_step % (self.config.log_interval * 5) == 0:
                    self.logger.flush()

            self.global_step += 1

        pbar.close()

        # Sanity check: Report FG/BG ratio statistics for the epoch
        if epoch_fg_ratios:
            fg_array = np.array(epoch_fg_ratios)
            mean_fg = np.mean(fg_array)
            median_fg = np.median(fg_array)
            min_fg = np.min(fg_array)
            max_fg = np.max(fg_array)

            print(f"\n📊 Patch FG Ratio Stats:")
            print(f"   Mean: {mean_fg*100:.2f}% | Median: {median_fg*100:.2f}% | Min: {min_fg*100:.2f}% | Max: {max_fg*100:.2f}%")

            if mean_fg < 0.005:  # Less than 0.5%
                print(f"   ⚠️  WARNING: Very low foreground! Consider tuning pos_sample_ratio.")

        # Compute average losses
        avg_total_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
        avg_main_loss = epoch_main_loss / num_batches if num_batches > 0 else 0.0
        avg_aux_losses = [
            aux_loss / num_batches if num_batches > 0 else 0.0
            for aux_loss in epoch_aux_losses
        ]

        # Return metrics
        metrics = {
            "train_loss": avg_total_loss,
            "train_main_loss": avg_main_loss,
        }
        for i, aux_loss in enumerate(avg_aux_losses):
            metrics[f"train_aux_{i+1}_loss"] = aux_loss

        # Add FG ratio stats to metrics (will be logged at epoch-level)
        if epoch_fg_ratios:
            metrics["fg_ratio_mean"] = float(np.mean(epoch_fg_ratios))
            metrics["fg_ratio_median"] = float(np.median(epoch_fg_ratios))
            metrics["fg_ratio_min"] = float(np.min(epoch_fg_ratios))
            metrics["fg_ratio_max"] = float(np.max(epoch_fg_ratios))

        return metrics

    # Validation is inherited from DiscreteUNetTrainer
    # No changes needed - model.eval() automatically returns only main output
