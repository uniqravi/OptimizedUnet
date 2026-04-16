"""
Deep Supervision U-Net Trainer.

Trainer with deep supervision at each decoder stage for improved gradient flow
and feature learning. Commonly used in medical image segmentation.

References:
- "Deep Supervision for Pancreatic Cyst Segmentation in Abdominal CT Scans"
- nnU-Net uses deep supervision by default
"""
from typing import Optional, Dict, Any, List
import json
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# MONAI imports
try:
    from monai.losses import DiceCELoss
    from monai.metrics import DiceMetric, MeanIoU
    from monai.inferers import sliding_window_inference
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False
    raise ImportError(
        "MONAI is required for training. Install with:\n"
        "  pip install monai"
    )

from model.se_unet import SEUNet
from model.gelan_unet import GELANUNet
from model.channel_depth_unet import ChannelDepthUNet
from model.nas_discovered_unet import NASDiscoveredUNet
from training.unet_training.config import UNetTrainingConfig
from nas_training.logger import NASLogger


class DeepSupervisionWrapper(nn.Module):
    """
    Wrapper that adds deep supervision heads to any U-Net model.

    Adds auxiliary segmentation heads at each decoder stage to provide
    supervision signals throughout the network depth.
    """

    def __init__(self, base_model: nn.Module, encoder_channels: tuple[int, ...], num_classes: int):
        """
        Args:
            base_model: Base U-Net model (SE, GELAN, ChannelDepth, or NAS-Discovered)
            encoder_channels: Channel progression (e.g., (64, 128, 256, 512))
            num_classes: Number of segmentation classes
        """
        super().__init__()
        self.base_model = base_model
        self.num_classes = num_classes

        # Number of decoder stages (excluding final output)
        # For encoder_channels=(64, 128, 256, 512), we have 3 decoder stages
        self.num_decoder_stages = len(encoder_channels) - 1

        # Create auxiliary segmentation heads for each decoder stage
        # These will be applied to intermediate decoder outputs
        self.aux_heads = nn.ModuleList()
        for i in range(self.num_decoder_stages):
            # Decoder stages output channels: [256, 128, 64] for encoder_channels=(64, 128, 256, 512)
            decoder_channels = encoder_channels[self.num_decoder_stages - 1 - i]
            aux_head = nn.Conv3d(decoder_channels, num_classes, kernel_size=1, bias=True)
            self.aux_heads.append(aux_head)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Forward pass with deep supervision.

        Returns:
            main_output: Final segmentation output (B, num_classes, D, H, W)
            aux_outputs: List of auxiliary outputs from each decoder stage
                         [(B, num_classes, D1, H1, W1), ...] with different spatial sizes
        """
        input_spatial = x.shape[2:]

        # 1) Stem
        x = self.base_model.stem(x)

        # 2) Encoder path with skip connections
        skips = []
        for encoder in self.base_model.encoder_stages:
            x = encoder(x)
            skips.append(x)

        # 3) Bottleneck
        x = self.base_model.bottleneck(x)

        # 4) Decoder with auxiliary outputs
        aux_outputs = []
        for idx, (upsample, fusion, skip) in enumerate(zip(
            self.base_model.upsample_stages,
            self.base_model.fusion_stages,
            reversed(skips)
        )):
            x = upsample(x)
            if x.shape[2:] != skip.shape[2:]:
                x = torch.nn.functional.interpolate(
                    x, size=skip.shape[2:], mode='trilinear', align_corners=False
                )
            x = torch.cat([x, skip], dim=1)
            x = fusion(x)

            # Generate auxiliary output at this decoder stage
            aux_out = self.aux_heads[idx](x)
            aux_outputs.append(aux_out)

        # 5) Tail balancing
        x = self.base_model.decoder_stem(x)

        # 6) Final spatial restore
        if x.shape[2:] != input_spatial:
            x = torch.nn.functional.interpolate(
                x, size=input_spatial, mode='trilinear', align_corners=False
            )

        # 7) Main output (final segmentation)
        main_output = self.base_model.head(x)

        return main_output, aux_outputs


class DeepSupervisionUNetTrainer:
    """
    U-Net Trainer with Deep Supervision.

    Adds auxiliary losses at each decoder stage to improve gradient flow
    and feature learning. Uses weighted combination of losses with decay
    for auxiliary outputs (following nnU-Net approach).

    Loss weights: [1.0, 0.5, 0.25] for [main, aux1, aux2] (exponential decay)
    """

    def __init__(
        self,
        config: UNetTrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        val_loader_patches: DataLoader,
        aux_loss_weights: Optional[List[float]] = None,
        device: Optional[str | torch.device] = None,
    ):
        """
        Args:
            config: Training configuration
            train_loader: Training data loader
            val_loader: Validation data loader (full volumes)
            val_loader_patches: Validation patches loader
            aux_loss_weights: Weights for auxiliary losses (default: exponential decay [1.0, 0.5, 0.25, ...])
            device: Training device
        """
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.val_loader_patches = val_loader_patches
        self.device = device or torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )

        # Default auxiliary loss weights: exponential decay (nnU-Net style)
        num_decoder_stages = len(config.encoder_channels) - 1
        if aux_loss_weights is None:
            # Main output: 1.0, Aux outputs: [0.5, 0.25, 0.125, ...]
            aux_loss_weights = [1.0] + [0.5 ** (i + 1) for i in range(num_decoder_stages)]
        self.aux_loss_weights = aux_loss_weights

        print("="*70)
        print(f" Initializing Deep Supervision U-Net Trainer ({config.model_type.upper()})")
        print("="*70)

        # Build base model
        base_model = self._build_base_model()

        # Wrap with deep supervision
        self.model = DeepSupervisionWrapper(
            base_model=base_model,
            encoder_channels=config.encoder_channels,
            num_classes=config.num_classes,
        )
        self.model.to(self.device)

        # Build loss function (MONAI DiceCELoss)
        self.criterion = self._build_criterion()

        # Build optimizer
        self.optimizer = self._build_optimizer()

        # Build learning rate scheduler
        self.scheduler = self._build_scheduler()

        # Build metrics (MONAI)
        self.metrics = self._build_metrics()

        # Build logger (TensorBoard)
        self.logger = NASLogger(
            log_dir=str(config.get_experiment_dir()),
            experiment_name=f"{config.model_type}_unet_deep_supervision",
        )

        # Mixed precision scaler
        self.scaler = torch.cuda.amp.GradScaler() if config.use_amp else None

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = 0.0
        self.best_epoch = 0

        # Log configuration
        self.logger.log_config(self._config_to_dict())

        print(f"\n✓ Deep Supervision Trainer initialized")
        print(f"  Device: {self.device}")
        print(f"  Model: {config.model_type.upper()}-UNet with Deep Supervision")
        print(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  Deep supervision stages: {len(self.aux_loss_weights) - 1}")
        print(f"  Loss weights (main + aux): {self.aux_loss_weights}")
        print(f"  Loss function: MONAI DiceCELoss")
        print(f"    - Dice weight: {config.loss_dice_weight:.1f}")
        print(f"    - CE weight: {config.loss_ce_weight:.1f}")
        if config.class_weights:
            print(f"    - Class weights: {config.class_weights} (bg/fg)")
        print(f"  Optimizer: {config.optimizer.upper()}")
        print(f"  Learning rate: {config.learning_rate}")
        print(f"  Mixed precision: {config.use_amp}")
        print("="*70 + "\n")

    def _build_base_model(self) -> nn.Module:
        """Build base U-Net model (without deep supervision wrapper)."""
        model_kwargs = {
            "in_channels": self.config.in_channels,
            "num_classes": self.config.num_classes,
            "encoder_channels": self.config.encoder_channels,
            "norm_type": self.config.norm_type,
        }

        if self.config.model_type == "se":
            model = SEUNet(**model_kwargs)
        elif self.config.model_type == "gelan":
            model = GELANUNet(**model_kwargs)
        elif self.config.model_type == "channel_depth":
            model = ChannelDepthUNet(**model_kwargs)
        elif self.config.model_type == "nas_discovered":
            model = NASDiscoveredUNet(**model_kwargs)
        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")

        return model

    def _build_criterion(self) -> nn.Module:
        """Build loss function using MONAI's DiceCELoss."""
        ce_weight = None
        if self.config.class_weights is not None:
            ce_weight = torch.tensor(
                self.config.class_weights,
                device=self.device,
                dtype=torch.float32
            )

        criterion = DiceCELoss(
            include_background=not self.config.loss_ignore_background,
            to_onehot_y=True,
            softmax=True,
            squared_pred=False,
            lambda_dice=self.config.loss_dice_weight,
            lambda_ce=self.config.loss_ce_weight,
            smooth_nr=self.config.loss_dice_smooth,
            smooth_dr=self.config.loss_dice_smooth,
            weight=ce_weight,
        )
        return criterion

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Build optimizer."""
        if self.config.optimizer == "adamw":
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                betas=self.config.betas,
                weight_decay=self.config.weight_decay,
            )
        elif self.config.optimizer == "sgd":
            optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=0.9,
                weight_decay=self.config.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

        return optimizer

    def _build_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Build learning rate scheduler with warmup."""
        if self.config.lr_scheduler == "cosine":
            total_epochs = self.config.num_epochs
            warmup_epochs = self.config.warmup_epochs

            def lr_lambda(epoch):
                if epoch < warmup_epochs:
                    return (epoch + 1) / warmup_epochs
                else:
                    import math
                    progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
                    cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
                    min_factor = self.config.min_lr / self.config.learning_rate
                    return min_factor + (1.0 - min_factor) * cosine_factor

            scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        elif self.config.lr_scheduler == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=self.config.num_epochs // 3, gamma=0.1
            )
        elif self.config.lr_scheduler == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=0.5, patience=10, min_lr=self.config.min_lr
            )
        else:
            scheduler = None

        return scheduler

    def _build_metrics(self) -> Dict[str, Any]:
        """Build evaluation metrics."""
        metrics = {
            "dice": DiceMetric(
                include_background=not self.config.loss_ignore_background,
                reduction="mean",
                get_not_nans=False,
            ),
            "iou": MeanIoU(
                include_background=not self.config.loss_ignore_background,
                reduction="mean",
            ),
        }
        return metrics

    def _config_to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "model_type": self.config.model_type,
            "deep_supervision": True,
            "aux_loss_weights": self.aux_loss_weights,
            "num_epochs": self.config.num_epochs,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate,
            "weight_decay": self.config.weight_decay,
            "optimizer": self.config.optimizer,
            "lr_scheduler": self.config.lr_scheduler,
            "loss_type": self.config.loss_type,
            "encoder_channels": self.config.encoder_channels,
        }

    def _compute_deep_supervision_loss(
        self,
        main_output: torch.Tensor,
        aux_outputs: List[torch.Tensor],
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute weighted combination of main loss and auxiliary losses.

        Args:
            main_output: Main segmentation output (B, C, D, H, W)
            aux_outputs: List of auxiliary outputs with different spatial sizes
            labels: Ground truth labels (B, 1, D, H, W)

        Returns:
            total_loss: Weighted combination of all losses
            loss_dict: Dictionary of individual losses for logging
        """
        # Main loss
        main_loss = self.criterion(main_output, labels.long())
        total_loss = self.aux_loss_weights[0] * main_loss

        loss_dict = {
            "main": main_loss.item(),
        }

        # Auxiliary losses (need to resize labels to match aux output sizes)
        for i, aux_output in enumerate(aux_outputs):
            # Resize labels to match auxiliary output size
            aux_labels = torch.nn.functional.interpolate(
                labels.float(),
                size=aux_output.shape[2:],
                mode='nearest',
            ).long()

            # Compute auxiliary loss
            aux_loss = self.criterion(aux_output, aux_labels)

            # Add weighted auxiliary loss
            weight = self.aux_loss_weights[i + 1]
            total_loss = total_loss + weight * aux_loss

            loss_dict[f"aux_{i}"] = aux_loss.item()

        loss_dict["total"] = total_loss.item()

        return total_loss, loss_dict

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train one epoch with deep supervision."""
        self.model.train()

        pbar = tqdm(
            total=len(self.train_loader),
            desc=f"Epoch {epoch+1}/{self.config.num_epochs}",
            ncols=120,
        )

        epoch_metrics = {
            "train_loss": 0.0,
            "train_main_loss": 0.0,
        }
        num_batches = 0

        for batch in self.train_loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad()

            if self.config.use_amp:
                with torch.cuda.amp.autocast():
                    main_output, aux_outputs = self.model(images)
                    loss, loss_dict = self._compute_deep_supervision_loss(
                        main_output, aux_outputs, labels
                    )

                self.scaler.scale(loss).backward()

                if self.config.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                main_output, aux_outputs = self.model(images)
                loss, loss_dict = self._compute_deep_supervision_loss(
                    main_output, aux_outputs, labels
                )
                loss.backward()

                if self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                self.optimizer.step()

            epoch_metrics["train_loss"] += loss_dict["total"]
            epoch_metrics["train_main_loss"] += loss_dict["main"]
            num_batches += 1

            pbar.set_postfix({
                "loss": f"{loss_dict['total']:.4f}",
                "main": f"{loss_dict['main']:.4f}",
            })
            pbar.update(1)

            if self.global_step % self.config.log_interval == 0:
                self.logger.log_scalar("train/loss_total", loss_dict["total"], self.global_step)
                self.logger.log_scalar("train/loss_main", loss_dict["main"], self.global_step)
                for i, aux_key in enumerate([k for k in loss_dict.keys() if k.startswith("aux_")]):
                    self.logger.log_scalar(f"train/{aux_key}", loss_dict[aux_key], self.global_step)

                if self.global_step % (self.config.log_interval * 5) == 0:
                    self.logger.flush()

            self.global_step += 1

        pbar.close()

        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches if num_batches > 0 else 1

        return epoch_metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model (only using main output, not auxiliary)."""
        self.model.eval()

        for metric in self.metrics.values():
            metric.reset()

        val_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.val_loader, desc="Validation", ncols=120, leave=False)

        if self.config.use_sliding_window_val:
            roi_size = self.config.val_patch_size

            for batch in pbar:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                # Sliding window inference (only use main output)
                def predictor(x):
                    main_out, _ = self.model(x)
                    return main_out

                logits = sliding_window_inference(
                    inputs=images,
                    roi_size=roi_size,
                    sw_batch_size=self.config.sw_batch_size,
                    predictor=predictor,
                    overlap=self.config.sw_overlap,
                    device=self.device,
                )

                loss = self.criterion(logits, labels.long())
                val_loss += loss.item()
                num_batches += 1

                preds = logits.argmax(dim=1, keepdim=True)
                self.metrics["dice"](y_pred=preds, y=labels)
                self.metrics["iou"](y_pred=preds, y=labels)

                pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        else:
            val_data = self.val_loader_patches if self.val_loader_patches else self.val_loader
            for batch in val_data:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                main_output, _ = self.model(images)
                loss = self.criterion(main_output, labels.long())
                val_loss += loss.item()
                num_batches += 1

                preds = main_output.argmax(dim=1, keepdim=True)
                self.metrics["dice"](y_pred=preds, y=labels)
                self.metrics["iou"](y_pred=preds, y=labels)

                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        dice_scores = self.metrics["dice"].aggregate()
        iou_scores = self.metrics["iou"].aggregate()

        metrics = {
            "val_loss": val_loss / num_batches if num_batches > 0 else 0.0,
            "val_dice": dice_scores.mean().item(),
            "val_iou": iou_scores.mean().item(),
        }

        return metrics

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save checkpoint."""
        checkpoint_dir = self.config.get_checkpoint_dir()

        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "config": self._config_to_dict(),
        }

        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        latest_path = checkpoint_dir / "latest.pth"
        torch.save(checkpoint, latest_path)

        if is_best:
            best_path = checkpoint_dir / "best.pth"
            torch.save(checkpoint, best_path)
            print(f"\n✓ Best model saved (epoch {epoch+1}, dice={self.best_metric:.4f})")

        if (epoch + 1) % self.config.save_interval == 0:
            epoch_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, epoch_path)

    def train(self):
        """Main training loop."""
        print("\n" + "="*70)
        print(" Starting Deep Supervision U-Net Training")
        print("="*70)
        self.config.print_summary()

        start_time = time.time()

        for epoch in range(self.current_epoch, self.config.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.config.num_epochs}")
            print("-" * 70)

            train_metrics = self.train_epoch(epoch)
            self.logger.log_metrics(train_metrics, epoch, prefix="epoch/")
            print(f"Training   - Total Loss: {train_metrics['train_loss']:.4f}, "
                  f"Main Loss: {train_metrics['train_main_loss']:.4f}")

            if (epoch + 1) % self.config.val_interval == 0:
                val_metrics = self.validate(epoch)
                self.logger.log_metrics(val_metrics, epoch, prefix="epoch/")

                print(f"Validation - Loss: {val_metrics['val_loss']:.4f}, "
                      f"Dice: {val_metrics['val_dice']:.4f}, "
                      f"IoU: {val_metrics['val_iou']:.4f}")

                current_metric = val_metrics["val_dice"]
                is_best = current_metric > self.best_metric
                if is_best:
                    self.best_metric = current_metric
                    self.best_epoch = epoch + 1

                self.save_checkpoint(epoch, is_best=is_best)

            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    if (epoch + 1) % self.config.val_interval == 0:
                        self.scheduler.step(val_metrics['val_dice'])
                else:
                    self.scheduler.step()

            self.logger.log_scalar("train/lr", self.optimizer.param_groups[0]["lr"], epoch)
            self.logger.flush()

        elapsed = time.time() - start_time
        print("\n" + "="*70)
        print(" Training Complete!")
        print("="*70)
        print(f"Total time: {elapsed/3600:.2f} hours")
        print(f"Best Dice: {self.best_metric:.4f} (epoch {self.best_epoch})")
        print(f"Checkpoints: {self.config.get_checkpoint_dir()}")

        results = {
            "model_type": self.config.model_type,
            "deep_supervision": True,
            "best_dice": float(self.best_metric),
            "best_epoch": self.best_epoch,
            "final_epoch": epoch + 1,
            "total_time_hours": elapsed / 3600,
        }

        results_path = self.config.get_experiment_dir() / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)

        self.logger.close()
