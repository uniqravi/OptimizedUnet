"""
NAS Trainer using MONAI for patch-based 3D medical image segmentation.

Uses industry-standard MONAI implementations:
- DiceCELoss: Combined Dice + Cross-Entropy loss
- RandCropByPosNegLabeld: Smart patch-based sampling (handled in data loading)
- DiceMetric & MeanIoU: Evaluation metrics
- sliding_window_inference: For full volume validation

Full volume: (125, 448, 448) - too large for GPU memory
Solution: Train on patches (64×128×128 or 96×160×160)
"""

from pathlib import Path
from typing import Optional, Dict, Any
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
        "MONAI is required for NAS training. Install with:\n"
        "  pip install monai\n"
        "Or:\n"
        "  pip install -r requirement.txt"
    )

from model.nas.nas_super_unet import NasSearchSuperUnet3D
from model.nas.architect import Architect
from nas_training.config import NASConfig
from nas_training.logger import NASLogger


class NASTrainer:
    """
    NAS Trainer with MONAI-based patch training for 3D medical images.

    Key features:
    - Patch-based training using MONAI (handles large volumes)
    - MONAI DiceCELoss (industry standard: Dice + Cross-Entropy)
    - MONAI metrics (DiceMetric, MeanIoU)
    - Sliding window inference for validation
    - Bi-level optimization (Architect for α, SGD for weights)
    - Mixed precision training (AMP)
    - Gradient clipping for stability
    - TensorBoard logging

    Args:
        config: NAS configuration
        train_loader: Training data loader (with patch sampling)
        val_loader: Validation data loader with FULL VOLUMES
                   - Patches extracted on-the-fly for architect.step() (fast)
                   - Full volumes used for validate() with sliding window (accurate)
        device: Training device

    Example:
        >>> from nas_training import NASTrainer, NASConfig
        >>> from monai.data import DataLoader, Dataset
        >>>
        >>> config = NASConfig(
        ...     num_epochs=50,
        ...     batch_size=2,
        ...     lambda_flops=0.01
        ... )
        >>>
        >>> # Single validation loader with full volumes
        >>> # Patches extracted on-the-fly during architect.step()
        >>> trainer = NASTrainer(config, train_loader, val_loader)
        >>> trainer.train()
    """

    def __init__(
        self,
        config: NASConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        val_loader_patches: DataLoader,
        device: Optional[str | torch.device] = None,
    ):
        self.config = config
        self.train_loader = train_loader
        # val_loader: full volumes for validation metrics (Dice, IoU)
        self.val_loader = val_loader
        # val_loader_patches: patches for architecture parameter updates
        self.val_loader_patches = val_loader_patches
        self.device = device or torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )

        print("="*70)
        print(" Initializing NAS Trainer (MONAI-based)")
        print("="*70)

        # Build model
        self.model = self._build_model()

        # Build loss function (MONAI DiceCELoss)
        self.criterion = self._build_criterion()

        # Build architect (for architecture parameter optimization)
        self.architect = Architect(
            model=self.model,
            arch_lr=config.arch_lr,
            arch_weight_decay=config.arch_weight_decay,
        )

        # Build weight optimizer
        self.weight_optimizer = self._build_weight_optimizer()

        # Build learning rate scheduler
        self.weight_scheduler = self._build_scheduler()

        # Build metrics (MONAI)
        self.metrics = self._build_metrics()

        # Build logger (TensorBoard)
        self.logger = NASLogger(
            log_dir=config.log_dir,
            experiment_name=config.experiment_name,
        )

        # use_amp helpful for fast training with low memory , cast number to low precision
        self.scaler = torch.cuda.amp.GradScaler() if config.use_amp else None

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = 0.0
        self.best_epoch = 0

        # Log configuration
        self.logger.log_config(config.to_dict())

        print(f"\n✓ Trainer initialized")
        print(f"  Device: {self.device}")
        print(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  Architecture parameters: {self.architect.get_num_arch_params()}")
        print(f"  Loss function: MONAI DiceCELoss")
        print(f"    - Dice weight: {config.loss_dice_weight:.1f} (lambda_dice)")
        print(f"    - CE weight: {config.loss_ce_weight:.1f} (lambda_ce)")
        if config.class_weights:
            print(f"    - Class weights: {config.class_weights} (bg/fg)")
        print(f"  Metrics: MONAI DiceMetric, MeanIoU")
        print(f"  Mixed precision: {config.use_amp}")
        print(f"  Gradient clipping: {config.max_grad_norm}")
        print("="*70 + "\n")

    def _build_model(self) -> nn.Module:
        """Build NAS supernet."""
        model = NasSearchSuperUnet3D(
            in_channels=self.config.in_channels,
            num_classes=self.config.num_classes,
            encoder_channels=self.config.encoder_channels,
            stem_stride=(1,2,2),
            stem_kernel_size=(1,3,3)
        )
        model = model.to(self.device)
        return model

    def _build_criterion(self) -> nn.Module:
        """
        Build loss function using MONAI's DiceCELoss.

        DiceCELoss = lambda_dice × DiceLoss + lambda_ce × CrossEntropyLoss

        With class weights for handling class imbalance:
        - Background (~98% of volume): low weight (0.1)
        - Foreground (pancreas ~2%): high weight (0.9)

        This is the industry standard for medical image segmentation.
        """
        # Prepare class weights if specified
        ce_weight = None
        if self.config.class_weights is not None:
            ce_weight = torch.tensor(
                self.config.class_weights,
                device=self.device,
                dtype=torch.float32
            )

        criterion = DiceCELoss(
            include_background=not self.config.loss_ignore_background,
            to_onehot_y=True,  # Convert target to one-hot encoding
            softmax=True,      # Apply softmax to logits
            squared_pred=False,
            lambda_dice=self.config.loss_dice_weight,  # Default: 0.7 (70%)
            lambda_ce=self.config.loss_ce_weight,      # Default: 0.3 (30%)
            smooth_nr=self.config.loss_dice_smooth,
            smooth_dr=self.config.loss_dice_smooth,
            weight=ce_weight,  # Class weights: [0.1, 0.9] for background/pancreas
        )
        return criterion

    def _build_weight_optimizer(self) -> torch.optim.Optimizer:
        """Build optimizer for network weights (SGD or AdamW)."""
        if self.config.weight_optimizer == "adamw":
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.weight_lr,
                betas=self.config.weight_adam_betas,
                weight_decay=self.config.weight_weight_decay,
            )
        elif self.config.weight_optimizer == "sgd":
            optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.config.weight_lr,
                momentum=self.config.weight_momentum,
                weight_decay=self.config.weight_weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.weight_optimizer}")

        return optimizer

    def _build_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """
        Build learning rate scheduler with warmup.

        Warmup schedule:
        - Epochs 0-4: Linear warmup from weight_warmup_lr to weight_lr
        - Epochs 5+: Cosine annealing from weight_lr to weight_lr_min

        This prevents large gradient updates early in training and stabilizes
        architecture search.
        """
        if self.config.weight_lr_scheduler == "cosine":
            # Cosine with linear warmup
            total_epochs = self.config.num_epochs
            warmup_epochs = self.config.weight_warmup_epochs

            def lr_lambda(epoch):
                if epoch < warmup_epochs:
                    # Linear warmup from warmup_lr to base_lr
                    # Progress: 0 -> 1 over warmup_epochs
                    return (epoch + 1) / warmup_epochs
                else:
                    # Cosine annealing from warmup_epochs to total_epochs
                    import math
                    progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
                    # Cosine from 1.0 to eta_min/base_lr
                    cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
                    min_factor = self.config.weight_lr_min / self.config.weight_lr
                    return min_factor + (1.0 - min_factor) * cosine_factor

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.weight_optimizer,
                lr_lambda
            )

        elif self.config.weight_lr_scheduler == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.weight_optimizer,
                step_size=self.config.num_epochs // 3,
                gamma=0.1,
            )
        elif self.config.weight_lr_scheduler == "poly":
            scheduler = torch.optim.lr_scheduler.PolynomialLR(
                self.weight_optimizer,
                total_iters=self.config.num_epochs,
                power=0.9,
            )
        else:  # "none"
            scheduler = None

        return scheduler

    def _build_metrics(self) -> Dict[str, Any]:
        """Build evaluation metrics using MONAI."""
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

    def _get_temperature(self, epoch: int) -> float:
        """
        Get current Gumbel-Softmax temperature with annealing.

        Temperature annealing: high (exploration) → low (exploitation)
        """
        tau = max(
            self.config.tau_min,
            self.config.tau_init * (self.config.tau_decay ** epoch)
        )
        return tau

    def _get_lambda_flops(self, epoch: int) -> float:
        """
        Get FLOPs regularization weight with linear warmup schedule.

        Why warmup?
        - Prevents FLOPs regularization from interfering with early architecture learning
        - Allows model to focus on segmentation performance first
        - Gradually introduces computational efficiency objective

        Warmup Schedule (linear from 0 to lambda_flops):
        - Epoch 0: lambda_flops = 0.0 (0% - FLOPs calculation DISABLED, displays 0.0G)
        - Epoch 1: lambda_flops = 1/N * target (e.g., 20% if warmup=5)
        - ...
        - Epoch N-1: lambda_flops = (N-1)/N * target (e.g., 80% if warmup=5)
        - Epoch N+: lambda_flops = target (100% - full regularization)

        NOTE: During warmup, 'flops=0.0G' in logs is EXPECTED BEHAVIOR.
              FLOPs calculation is skipped when lambda_flops=0 to save computation.

        Args:
            epoch: Current epoch (0-indexed)

        Returns:
            Current FLOPs regularization weight (0.0 to self.config.lambda_flops)
        """
        if epoch < self.config.lambda_flops_warmup_epochs:
            # Linear warmup: gradually increase from 0 to lambda_flops
            current_lambda = self.config.lambda_flops * (
                epoch / self.config.lambda_flops_warmup_epochs
            )
            return current_lambda
        return self.config.lambda_flops

    def train_epoch(self, epoch: int) -> dict[str, float] | None:
        """
        Train one epoch with bi-level optimization.

        Bi-level optimization:
        1. Update network weights (w) on training set
        2. Update architecture parameters (α) on validation set

        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        tau = self._get_temperature(epoch)
        lambda_flops = self._get_lambda_flops(epoch)

        # Create iterators
        train_iter = iter(self.train_loader)
        val_patches_iter = iter(self.val_loader_patches)  # Patches for architecture updates

        pbar = tqdm(
            total=len(self.train_loader),
            desc=f"Epoch {epoch+1}/{self.config.num_epochs}",
            ncols=120,
        )

        epoch_metrics = {
            "train_loss": 0.0,
            "arch_loss": 0.0,
            "arch_seg_loss": 0.0,
            "arch_flops_gflops": 0.0,
        }
        num_batches = 0

        try:
            while True:
                # Get training batch (patches)
                try:
                    train_batch = next(train_iter)
                except StopIteration:
                    break

                # Get validation batch (patches for architecture updates)
                try:
                    val_batch = next(val_patches_iter)
                except StopIteration:
                    # Restart validation patches iterator
                    val_patches_iter = iter(self.val_loader_patches)
                    val_batch = next(val_patches_iter)

                # Move training batch to device
                train_images = train_batch["image"].to(self.device)
                train_labels = train_batch["label"].to(self.device)

                # Move validation batch (patches) to device
                val_images = val_batch["image"].to(self.device)
                val_labels = val_batch["label"].to(self.device)

                # ============================================
                # Step 1: Update Network Weights (w)
                # ============================================
                # Update on training set with fixed architecture
                self.weight_optimizer.zero_grad()

                if self.config.use_amp:
                    # Mixed precision training (faster, less memory)
                    with torch.cuda.amp.autocast():
                        train_logits = self.model(train_images, tau=tau)
                        train_loss = self.criterion(
                            train_logits,
                            train_labels.long()  # (B, 1, D, H, W) - keep channel dimension for MONAI
                        )

                    self.scaler.scale(train_loss).backward()

                    # Gradient clipping (prevents exploding gradients)
                    if self.config.max_grad_norm > 0:
                        self.scaler.unscale_(self.weight_optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config.max_grad_norm
                        )

                    self.scaler.step(self.weight_optimizer)
                    self.scaler.update()
                else:
                    # Standard training
                    train_logits = self.model(train_images, tau=tau)
                    train_loss = self.criterion(
                        train_logits,
                        train_labels.long()  # (B, 1, D, H, W) - keep channel dimension for MONAI
                    )
                    train_loss.backward()

                    # Gradient clipping
                    if self.config.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config.max_grad_norm
                        )

                    self.weight_optimizer.step()

                # ============================================
                # Step 2: Update Architecture Parameters (α)
                # ============================================
                # Alpha freeze: Skip architecture search for first N epochs
                # This allows weights to learn basic features before searching for optimal operations
                if epoch >= self.config.freeze_alpha_epochs:
                    # Update on validation set with fixed weights to prevent architecture overfitting
                    arch_metrics = self.architect.step(
                        input1=val_images,
                        target=val_labels.long(),  # (B, 1, D, H, W) - keep channel dimension for MONAI
                        criterion=self.criterion,
                        tau=tau,
                        lambda_flops=lambda_flops,
                    )
                else:
                    # Alphas frozen - run forward pass for metrics only (no gradient update)
                    with torch.no_grad():
                        val_logits = self.model(val_images, tau=tau)
                        arch_seg_loss = self.criterion(val_logits, val_labels.long())

                    # Placeholder metrics (no architecture update)
                    arch_metrics = {
                        "total": arch_seg_loss.item(),
                        "seg_loss": arch_seg_loss.item(),
                        "flops": 0.0,  # No FLOPs calculation during freeze
                    }

                # Accumulate metrics
                epoch_metrics["train_loss"] += train_loss.item()
                epoch_metrics["arch_loss"] += arch_metrics["total"]
                epoch_metrics["arch_seg_loss"] += arch_metrics["seg_loss"]
                epoch_metrics["arch_flops_gflops"] += arch_metrics["flops"]
                num_batches += 1

                # Update progress bar
                alpha_status = "FROZEN" if epoch < self.config.freeze_alpha_epochs else "ACTIVE"
                pbar.set_postfix({
                    "loss": f"{train_loss.item():.4f}",
                    "arch": f"{arch_metrics['total']:.4f}",
                    "flops": f"{arch_metrics['flops']:.1f}G",
                    "tau": f"{tau:.2f}",
                    "α": alpha_status,
                })
                pbar.update(1)

                # Log to TensorBoard
                if self.global_step % self.config.log_interval == 0:
                    self.logger.log_scalar(
                        "train/loss", train_loss.item(), self.global_step
                    )
                    self.logger.log_scalar(
                        "train/arch_loss", arch_metrics["total"], self.global_step
                    )
                    self.logger.log_scalar(
                        "train/arch_seg_loss", arch_metrics["seg_loss"], self.global_step
                    )
                    self.logger.log_scalar(
                        "train/arch_flops_gflops", arch_metrics["flops"], self.global_step
                    )

                    self.logger.log_temperature(tau, self.global_step)
                    self.logger.log_learning_rates(
                        self.architect.get_learning_rate(),
                        self.weight_optimizer.param_groups[0]["lr"],
                        self.global_step
                    )
                    # Flush every N steps to ensure data is written (important for Colab)
                    if self.global_step % (self.config.log_interval * 5) == 0:
                        self.logger.flush()

                self.global_step += 1

        finally:
            pbar.close()

        # Average metrics
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches if num_batches > 0 else 1

        return epoch_metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        Validate the model using MONAI metrics.

        Two validation modes:
        1. Sliding window inference (use_sliding_window_val=True):
           - Processes entire volumes with overlapping patches
           - Provides accurate full-volume metrics
           - Uses MONAI's sliding_window_inference with Gaussian blending

        2. Patch-based validation (use_sliding_window_val=False):
           - Validates on random patches (faster but less accurate)
           - Uses whatever patches the data loader provides

        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        tau = self._get_temperature(epoch)

        # Reset MONAI metrics
        for metric in self.metrics.values():
            metric.reset()

        val_loss = 0.0
        num_batches = 0

        # Use full volumes from val_loader for sliding window inference
        # Patches are extracted on-the-fly in train_epoch() for architect.step()
        pbar = tqdm(
            self.val_loader,
            desc="Validation",
            ncols=120,
            leave=False,
        )

        if self.config.use_sliding_window_val:
            # ============================================
            # Mode 1: Sliding Window Inference (Full Volume)
            # ============================================
            from monai.inferers import sliding_window_inference

            # Infer patch size from model or config (assuming square patches)
            # We'll use the training patch size as the sliding window ROI
            # For your case: (32, 64, 64) from train_nas_pancreas.py
            roi_size = getattr(self.config, 'val_patch_size')

            for batch in pbar:
                images = batch["image"].to(self.device)  # (B, 1, D, H, W) - full volume
                labels = batch["label"].to(self.device)  # (B, 1, D, H, W) - full volume

                # Sliding window inference
                # This processes the entire volume by breaking it into overlapping patches
                logits = sliding_window_inference(
                    inputs=images,
                    roi_size=roi_size,
                    sw_batch_size=self.config.sw_batch_size,
                    predictor=lambda x: self.model(x, tau=tau),
                    overlap=self.config.sw_overlap,
                    mode=self.config.sw_blend_mode,  # "gaussian" or "constant"
                    device=self.device,
                )

                # Compute loss on full volume
                loss = self.criterion(logits, labels.long())
                val_loss += loss.item()
                num_batches += 1

                # Prepare predictions
                preds = logits.argmax(dim=1, keepdim=True)  # (B, 1, D, H, W)

                # Update MONAI metrics with full volume
                self.metrics["dice"](y_pred=preds, y=labels)
                self.metrics["iou"](y_pred=preds, y=labels)

                # Update progress bar
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        else:
            # ============================================
            # Mode 2: Patch-Based Validation (Fast)
            # ============================================
            for batch in pbar:
                images = batch["image"].to(self.device)  # (B, 1, D, H, W) - patches
                labels = batch["label"].to(self.device)  # (B, 1, D, H, W) - patches

                # Forward pass on patches
                logits = self.model(images, tau=tau)

                # Compute loss
                loss = self.criterion(logits, labels.long())
                val_loss += loss.item()
                num_batches += 1

                # Prepare predictions
                preds = logits.argmax(dim=1, keepdim=True)  # (B, 1, D, H, W)

                # Update MONAI metrics
                self.metrics["dice"](y_pred=preds, y=labels)
                self.metrics["iou"](y_pred=preds, y=labels)

                # Update progress bar
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Aggregate metrics
        dice_scores = self.metrics["dice"].aggregate()
        iou_scores = self.metrics["iou"].aggregate()

        metrics = {
            "val_loss": val_loss / num_batches if num_batches > 0 else 0.0,
            "val_dice": dice_scores.mean().item(),
            "val_iou": iou_scores.mean().item(),
        }

        return metrics

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint_dir = self.config.get_checkpoint_dir()

        checkpoint = {
            "epoch": epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "architect_state_dict": self.architect.state_dict(),
            "weight_optimizer_state_dict": self.weight_optimizer.state_dict(),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "config": self.config.to_dict(),
        }

        if self.weight_scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.weight_scheduler.state_dict()

        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        # Save latest
        latest_path = checkpoint_dir / "latest.pth"
        torch.save(checkpoint, latest_path)

        # Save best
        if is_best:
            best_path = checkpoint_dir / "best.pth"
            torch.save(checkpoint, best_path)
            print(f"\n✓ Best model saved (epoch {epoch+1}, dice={self.best_metric:.4f})")

            architecture = self.model.architecture_summary()
            arch_path = checkpoint_dir / f"architecture_epoch_{epoch+1}.json"
            with open(arch_path, "w") as f:
                json.dump(architecture, f, indent=2)
            self.logger.log_architecture_summary(architecture, epoch + 1)

        # Save periodic
        if (epoch + 1) % self.config.save_interval == 0:
            epoch_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, epoch_path)

    def load_checkpoint(self, checkpoint_path: str | Path):
        """Load checkpoint and resume training."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.architect.load_state_dict(checkpoint["architect_state_dict"])
        self.weight_optimizer.load_state_dict(checkpoint["weight_optimizer_state_dict"])

        if "scheduler_state_dict" in checkpoint and self.weight_scheduler is not None:
            self.weight_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        if "scaler_state_dict" in checkpoint and self.scaler is not None:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self.current_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]
        self.best_metric = checkpoint.get("best_metric", 0.0)
        self.best_epoch = checkpoint.get("best_epoch", 0)

        print(f"\n✓ Resumed from epoch {self.current_epoch}")

    def train(self):
        """
        Main training loop with bi-level optimization.

        In each epoch:
        1. Update network weights on training set (with fixed architecture)
        2. Update architecture parameters on validation set (with fixed weights)
        """
        print("\n" + "="*70)
        print(" Starting NAS Training")
        print("="*70)
        self.config.print_summary()

        # Print FLOPs warmup schedule
        # if self.config.lambda_flops_warmup_epochs > 0:
        #     print("\n" + "-"*70)
        #     print(" FLOPs Regularization Warmup Schedule")
        #     print("-"*70)
        #     print(f"Target lambda_flops: {self.config.lambda_flops}")
        #     print(f"Warmup epochs: {self.config.lambda_flops_warmup_epochs}")
        #     print(f"\nSchedule:")
        #     for ep in range(min(self.config.lambda_flops_warmup_epochs + 1, 6)):
        #         lf = self._get_lambda_flops(ep)
        #         pct = (lf / self.config.lambda_flops * 100) if self.config.lambda_flops > 0 else 0
        #         status = "WARMUP" if ep < self.config.lambda_flops_warmup_epochs else "FULL"
        #         flops_display = "0.0G (SKIPPED)" if lf == 0 else f"X.XG ({pct:.0f}%)"
        #         print(f"  Epoch {ep+1:2d}: lambda={lf:.6f} ({pct:3.0f}%) - flops={flops_display} [{status}]")
        #     if self.config.lambda_flops_warmup_epochs > 5:
        #         print(f"  ...")
        #         lf = self.config.lambda_flops
        #         print(f"  Epoch {self.config.lambda_flops_warmup_epochs+1}+: lambda={lf:.6f} (100%) - flops=X.XG [FULL]")
        #     print(f"\nNOTE: 'flops=0.0G' during warmup is EXPECTED - calculation is skipped.")
        #     print("-"*70)

        # Resume if needed
        if self.config.resume_from is not None:
            self.load_checkpoint(self.config.resume_from)

        start_time = time.time()

        for epoch in range(self.current_epoch, self.config.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.config.num_epochs}")
            print("-" * 70)

            # Train one epoch
            train_metrics = self.train_epoch(epoch)

            # Log training metrics
            self.logger.log_metrics(train_metrics, epoch, prefix="epoch/")
            print(f"Training   - Loss: {train_metrics['train_loss']:.4f}, "
                  f"FLOPs: {train_metrics['arch_flops_gflops']:.2f} GFLOPs")

            # Validate
            if (epoch + 1) % self.config.val_interval == 0:
                val_metrics = self.validate(epoch)
                self.logger.log_metrics(val_metrics, epoch, prefix="epoch/")

                print(f"Validation - Loss: {val_metrics['val_loss']:.4f}, "
                      f"Dice: {val_metrics['val_dice']:.4f}, "
                      f"IoU: {val_metrics['val_iou']:.4f}")

                # Check if best model
                current_metric = val_metrics["val_dice"]
                is_best = current_metric > self.best_metric
                if is_best:
                    self.best_metric = current_metric
                    self.best_epoch = epoch + 1

                # Save checkpoint
                self.save_checkpoint(epoch, is_best=is_best)

            # Log architecture parameters
            if (
                self.config.visualize_alphas and
                (epoch + 1) % self.config.visualize_alpha_interval == 0
            ):
                self.logger.log_alphas(self.architect, epoch, mode="softmax")
                print("\nArchitecture Parameters:")
                self.architect.print_alphas(mode="softmax")

            # Step scheduler
            if self.weight_scheduler is not None:
                self.weight_scheduler.step()

            self.logger.flush()

        # Training complete
        elapsed = time.time() - start_time
        print("\n" + "="*70)
        print(" Training Complete!")
        print("="*70)
        print(f"Total time: {elapsed/3600:.2f} hours")
        print(f"Best Dice: {self.best_metric:.4f} (epoch {self.best_epoch})")
        print(f"Checkpoints: {self.config.get_checkpoint_dir()}")
        print(f"\nView training logs with:")
        print(f"  tensorboard --logdir {self.config.log_dir}")

        self.logger.close()

    def get_best_checkpoint(self) -> Path:
        """Get path to best checkpoint."""
        return self.config.get_checkpoint_dir() / "best.pth"
