"""
U-Net Trainer for discrete models.

Simplified trainer based on NAS trainer but without architecture search.
Uses MONAI for patch-based 3D medical image segmentation.
"""
from pathlib import Path
from typing import Optional, Dict, Any
import json
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# MONAI imports
try:
    from monai.losses import DiceCELoss, DiceLoss
    from monai.metrics import DiceMetric, MeanIoU
    from monai.inferers import sliding_window_inference
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False
    raise ImportError(
        "MONAI is required for training. Install with:\n"
        "  pip install monai\n"
        "Or:\n"
        "  pip install -r requirement.txt"
    )

from model.se_unet import SEUNet
from model.gelan_unet import GELANUNet
from model.channel_depth_unet import ChannelDepthUNet
from model.nas_discovered_unet import NASDiscoveredUNet
from model.se_unet_with_res import SEUNetWithRes
from model.gelan_unet_with_res import GELANUNetWithRes
from model.channel_depth_unet_with_res import ChannelDepthUNetWithRes
from model.nas_discovered_unet_with_res import NASDiscoveredUNetWithRes
from model.resnet_unet import ResNetUNet
from model.mobilenetv3_unet import (
    mobilenetv3_unet_small,
    mobilenetv3_unet_large,
    mobilenetv3_unet_xlarge
)
from training.unet_training.config import UNetTrainingConfig
from nas_training.logger import NASLogger  # Reuse NAS logger
from training.wandb_utils import WandBLogger, log_predictions_into_tables  # WandB logger
from training.local_visualization import LocalVisualizationLogger  # Local visualization

class DiceBCEWithLogitsLoss(nn.Module):
    """
    Multi-label loss for overlapping organs:
      - DiceLoss(sigmoid=True) for region overlap quality
      - BCEWithLogits(pos_weight=...) for class imbalance (tiny foreground)
    """
    def __init__(self, dice_weight=0.7, bce_weight=0.3, smooth=1e-5, pos_weight=None):
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.pos_weight = pos_weight  # torch.Tensor shape (C,) or None

        self.dice = DiceLoss(
            sigmoid=True,
            squared_pred=True,
            smooth_nr=smooth,
            smooth_dr=smooth,
            include_background=True,  # IMPORTANT: channel-0 is an organ in UW (NOT background)
            reduction="mean",
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits:  (B, C, D, H, W)
        # targets: (B, C, D, H, W) in {0,1}
        targets = targets.float()
        dice = self.dice(logits, targets)

        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pos_weight, reduction="mean"
        )
        return self.dice_weight * dice + self.bce_weight * bce


class UNetTrainer:
    """
    Trainer for discrete U-Net models.

    Similar to NAS trainer but simplified:
    - No bi-level optimization (no architect)
    - No architecture parameters (alphas)
    - No FLOPs regularization
    - No temperature annealing
    - Uses discrete models instead of supernet

    Supports 4 model types:
    - SE-UNet
    - GELAN-UNet
    - ChannelDepth-UNet
    - NAS-Discovered-UNet
    """

    def __init__(
        self,
        config: UNetTrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader,
        val_loader_patches: Optional[DataLoader] = None,
        device: Optional[str | torch.device] = None,
    ):
        self.config = config
        self.train_loader = train_loader
        # val_loader: full volumes for validation metrics (Dice, IoU)
        self.val_loader = val_loader
        # val_loader_patches: patches for faster validation (optional, only used if use_sliding_window_val=False)
        self.val_loader_patches = val_loader_patches
        self.device = device or torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )

        # Warn if patch-based validation requested but no patch loader provided
        if not config.use_sliding_window_val and val_loader_patches is None:
            print("⚠️  Warning: use_sliding_window_val=False but val_loader_patches=None")
            print("   Will use val_loader for patch-based validation (may be slower)")

        print("="*70)
        print(f" Initializing U-Net Trainer ({config.model_type.upper()})")
        print("="*70)

        # Build model
        self.model = self._build_model()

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
            experiment_name=f"{config.model_type}_unet",
        )

        # Build WandB logger (optional)
        self.wandb_logger = None
        if config.use_wandb:
            wandb_config = self._config_to_dict()
            self.wandb_logger = WandBLogger(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.wandb_run_name or f"{config.model_type}_unet_{config.experiment_name}",
                config=wandb_config,
                tags=config.wandb_tags or [config.model_type, "unet", "segmentation"],
                notes=config.wandb_notes,
                enabled=True,
                resume=config.wandb_resume,
            )
            # Watch model for gradient/parameter tracking
            if self.wandb_logger.enabled:
                self.wandb_logger.watch_model(self.model, log="gradients", log_freq=100)

        # Build local visualization logger (optional)
        self.local_viz_logger = None
        if config.save_local_visualizations:
            viz_dir = config.get_experiment_dir() / "visualizations"
            self.local_viz_logger = LocalVisualizationLogger(
                output_dir=viz_dir,
                interval=config.local_viz_interval,
                max_samples=config.local_viz_max_samples,
                num_slices=config.local_viz_num_slices,
                enabled=True,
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

        print(f"\n✓ Trainer initialized")
        print(f"  Device: {self.device}")
        print(f"  Model: {config.model_type.upper()}-UNet")
        print(f"  Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  Loss function: MONAI DiceCELoss")
        print(f"    - Dice weight: {config.loss_dice_weight:.1f}")
        print(f"    - CE weight: {config.loss_ce_weight:.1f}")
        if config.class_weights:
            print(f"    - Class weights: {config.class_weights} (bg/fg)")
        if config.label_smoothing > 0:
            print(f"    - Label smoothing: {config.label_smoothing:.2f} (stabilizes training)")
        print(f"  Optimizer: {config.optimizer.upper()}")
        print(f"  Learning rate: {config.learning_rate}")
        if config.lr_manual_override:
            print(f"  ⚠️  LR MANUAL OVERRIDE ENABLED")
            print(f"     Will reset LR to {config.learning_rate:.2e} when resuming from checkpoint")
            print(f"     Scheduler will continue normally after reset")
        print(f"  Metrics: MONAI DiceMetric, MeanIoU")
        print(f"  Mixed precision: {config.use_amp}")
        print(f"  Gradient clipping: {config.max_grad_norm}")
        print("="*70 + "\n")

    def _build_model(self) -> nn.Module:
        """Build discrete U-Net model."""
        # Base model kwargs (common to all models)
        model_kwargs = {
            "in_channels": self.config.in_channels,
            "num_classes": self.config.num_classes,
            "encoder_channels": self.config.encoder_channels,
            "norm_type": self.config.norm_type,
        }

        # Stem kwargs — controls anisotropic compensation at model entry/exit.
        # stem_kernel_size=None  → isotropic 3×3×3 fallback (UW-Madison, isotropic mode)
        # stem_kernel_size=(1,3,3) → no depth mixing (PANTHER anisotropic mode)
        # stem_stride=(1,2,2)    → equalize Z:XY = 2:1 (PANTHER Task-2)
        # stem_stride=(1,2,2)    → equalize Z:XY ≈ 3:2 (PANTHER Task-1, pragmatic)
        stem_kwargs = {
            "stem_kernel_size": self.config.stem_kernel_size,
            "stem_stride": self.config.stem_stride,
        }

        skip_mode = self.config.skip_mode

        # V1 models (base, 1 conv layer per stage)
        if self.config.model_type == "se":
            model = SEUNet(**model_kwargs, **stem_kwargs, skip_mode=skip_mode)
        elif self.config.model_type == "gelan":
            model = GELANUNet(**model_kwargs)
        elif self.config.model_type == "channel_depth":
            model = ChannelDepthUNet(**model_kwargs, **stem_kwargs)
        elif self.config.model_type == "nas_discovered":
            model = NASDiscoveredUNet(**model_kwargs)

        # V2 models with residual blocks (configurable depth)
        elif self.config.model_type == "se_with_res":
            model = SEUNetWithRes(**model_kwargs, **stem_kwargs, num_res_blocks=self.config.num_res_blocks, skip_mode=skip_mode)
        elif self.config.model_type == "gelan_with_res":
            model = GELANUNetWithRes(**model_kwargs, num_res_blocks=self.config.num_res_blocks, skip_mode=skip_mode)
        elif self.config.model_type == "channel_depth_with_res":
            model = ChannelDepthUNetWithRes(**model_kwargs, **stem_kwargs, num_res_blocks=self.config.num_res_blocks, skip_mode=skip_mode)
        elif self.config.model_type == "nas_discovered_with_res":
            model = NASDiscoveredUNetWithRes(**model_kwargs, num_res_blocks=self.config.num_res_blocks, skip_mode=skip_mode)

        # Pure ResNet baseline
        elif self.config.model_type == "resnet":
            model = ResNetUNet(**model_kwargs, num_res_blocks=self.config.num_res_blocks)

        # MobileNetV3-UNet variants (efficient, mobile-friendly)
        elif self.config.model_type == "mobilenetv3_unet_small":
            model = mobilenetv3_unet_small(num_classes=self.config.num_classes)
        elif self.config.model_type == "mobilenetv3_unet_large":
            model = mobilenetv3_unet_large(num_classes=self.config.num_classes)
        elif self.config.model_type == "mobilenetv3_unet_xlarge":
            model = mobilenetv3_unet_xlarge(num_classes=self.config.num_classes)

        else:
            raise ValueError(f"Unknown model type: {self.config.model_type}")

        model = model.to(self.device)
        return model

    def _build_criterion(self) -> nn.Module:
        """Build loss function using MONAI's DiceCELoss.

        Supports two modes:
        - multi_label=False (default): softmax + CE for mutually exclusive classes
        - multi_label=True: sigmoid + BCE for overlapping classes (e.g. GI tract organs)
        """
        # Prepare class weights if specified
        ce_weight = None
        if self.config.class_weights is not None:
            ce_weight = torch.tensor(
                self.config.class_weights,
                device=self.device,
                dtype=torch.float32
            )

        is_multi_label = getattr(self.config, 'multi_label', False)

        if is_multi_label:
            print("  Loss mode: multi-label (sigmoid + Dice + BCEWithLogits)")

            pos_w = None
            if getattr(self.config, "bce_pos_weight", None) is not None:
                pos_w = torch.tensor(
                    self.config.bce_pos_weight,
                    device=self.device,
                    dtype=torch.float32,
                ).reshape(-1, 1, 1, 1)  # (C,) → (C,1,1,1) to broadcast with (B,C,D,H,W).reshape(-1, 1, 1, 1)  # (C,) → (C,1,1,1) to broadcast with (B,C,D,H,W)

            criterion = DiceBCEWithLogitsLoss(
                dice_weight=self.config.loss_dice_weight,
                bce_weight=self.config.loss_ce_weight,
                smooth=self.config.loss_dice_smooth,
                pos_weight=pos_w,
            )
        else:
            # Multi-class: softmax activation, labels are (B, 1, D, H, W) class indices
            try:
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
                    label_smoothing=self.config.label_smoothing,
                )
            except TypeError:
                print(f"⚠️  Warning: MONAI version doesn't support label_smooth parameter")
                criterion = DiceCELoss(
                    include_background=not self.config.loss_ignore_background,
                    to_onehot_y=True,
                    softmax=True,
                    squared_pred=False,
                    lambda_dice=self.config.loss_dice_weight,
                    lambda_ce=self.config.loss_ce_weight,
                    weight=ce_weight,
                )
        return criterion

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Build optimizer for network weights."""
        if self.config.optimizer == "adamw":
            optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                betas=self.config.betas,
                weight_decay=self.config.weight_decay,
            )
        elif self.config.optimizer == "adam":
            optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                betas=self.config.betas,
                weight_decay=self.config.weight_decay,
            )
        elif self.config.optimizer == "sgd":
            optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.config.learning_rate,
                momentum=self.config.sgd_momentum,
                weight_decay=self.config.weight_decay,
                nesterov=self.config.sgd_nesterov,  # Enable Nesterov momentum
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer}")

        return optimizer

    def _build_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Build learning rate scheduler with warmup."""
        if self.config.lr_scheduler == "cosine":
            # Cosine with linear warmup
            total_epochs = self.config.num_epochs
            warmup_epochs = self.config.warmup_epochs

            def lr_lambda(epoch):
                if epoch < warmup_epochs:
                    # Linear warmup
                    return (epoch + 1) / warmup_epochs
                else:
                    # Cosine annealing
                    import math
                    progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
                    cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
                    min_factor = self.config.min_lr / self.config.learning_rate
                    return min_factor + (1.0 - min_factor) * cosine_factor

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda
            )

        elif self.config.lr_scheduler == "poly":
            # Polynomial learning rate decay with linear warmup
            # Formula: lr = base_lr * (1 - epoch/max_epoch)^power
            # Commonly used in medical image segmentation (e.g., nnU-Net)
            total_epochs = self.config.num_epochs
            warmup_epochs = self.config.warmup_epochs
            power = self.config.poly_power

            def lr_lambda(epoch):
                if epoch < warmup_epochs:
                    # Linear warmup
                    return (epoch + 1) / warmup_epochs
                else:
                    # Polynomial decay
                    progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
                    poly_factor = (1.0 - progress) ** power
                    min_factor = self.config.min_lr / self.config.learning_rate
                    return max(min_factor, poly_factor)

            scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer,
                lr_lambda
            )

        elif self.config.lr_scheduler == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=self.config.num_epochs // 3,
                gamma=0.1,
            )
        elif self.config.lr_scheduler == "plateau":
            plateau_kwargs = dict(
                mode="max",
                factor=self.config.plateau_factor,
                patience=self.config.plateau_patience,
                cooldown=self.config.plateau_cooldown,
                min_lr=self.config.min_lr,
            )
            # verbose was removed in PyTorch 2.3+
            import inspect
            if 'verbose' in inspect.signature(torch.optim.lr_scheduler.ReduceLROnPlateau.__init__).parameters:
                plateau_kwargs['verbose'] = True
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, **plateau_kwargs
            )
        else:  # "none"
            scheduler = None

        return scheduler

    def _build_metrics(self) -> Dict[str, Any]:
        """Build evaluation metrics using MONAI."""
        metrics = {
            "dice": DiceMetric(
                include_background=not self.config.loss_ignore_background,
                reduction="mean_batch",
                get_not_nans=False,
            ),
            "iou": MeanIoU(
                include_background=not self.config.loss_ignore_background,
                reduction="mean_batch",
            ),
        }
        return metrics

    def _config_to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for logging."""
        # Simple conversion - adjust if needed
        return {
            "model_type": self.config.model_type,
            "num_epochs": self.config.num_epochs,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate,
            "weight_decay": self.config.weight_decay,
            "optimizer": self.config.optimizer,
            "lr_scheduler": self.config.lr_scheduler,
            "loss_type": self.config.loss_type,
            "encoder_channels": self.config.encoder_channels,
        }

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train one epoch."""
        self.model.train()
        pbar = tqdm(
            total=len(self.train_loader),
            desc=f"Epoch {epoch+1}/{self.config.num_epochs}",
            ncols=120,
        )
        epoch_loss = 0.0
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

            # Forward pass
            self.optimizer.zero_grad()

            is_multi_label = getattr(self.config, 'multi_label', False)
            label_input = labels.float() if is_multi_label else labels.long()

            if self.config.use_amp:
                # Mixed precision training
                with torch.cuda.amp.autocast():
                    logits = self.model(images)
                    loss = self.criterion(logits, label_input)

                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.config.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard training
                logits = self.model(images)
                loss = self.criterion(logits, label_input)
                loss.backward()

                # Gradient clipping
                if self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm
                    )

                self.optimizer.step()


            epoch_loss += loss.item()
            num_batches += 1

            B_eff = images.shape[0]
            patch_seen += B_eff

            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}","patches" : patch_seen})
            pbar.update(1)

            # Log to TensorBoard
            if self.global_step % self.config.log_interval == 0:
                self.logger.log_scalar(
                    "train/loss", loss.item(), self.global_step
                )
                # Flush periodically
                if self.global_step % (self.config.log_interval * 5) == 0:
                    self.logger.flush()

            self.global_step += 1

        pbar.close()

        # Sanity check: Report FG/BG ratio statistics for the epoch
        if epoch_fg_ratios:
            import numpy as np
            fg_array = np.array(epoch_fg_ratios)
            mean_fg = np.mean(fg_array)
            median_fg = np.median(fg_array)
            min_fg = np.min(fg_array)
            max_fg = np.max(fg_array)

            print(f"\n📊 Patch FG Ratio Stats:")
            print(f"   Mean: {mean_fg*100:.2f}% | Median: {median_fg*100:.2f}% | Min: {min_fg*100:.2f}% | Max: {max_fg*100:.2f}%")

            if mean_fg < 0.005:  # Less than 0.5%
                print(f"   ⚠️  WARNING: Very low foreground! Consider tuning pos_sample_ratio.")

        metrics = {
            "train_loss": epoch_loss / num_batches if num_batches > 0 else 0.0,
        }

        # Add FG ratio stats to metrics (will be logged at epoch-level)
        if epoch_fg_ratios:
            metrics["fg_ratio_mean"] = float(np.mean(epoch_fg_ratios))
            metrics["fg_ratio_median"] = float(np.median(epoch_fg_ratios))
            metrics["fg_ratio_min"] = float(np.min(epoch_fg_ratios))
            metrics["fg_ratio_max"] = float(np.max(epoch_fg_ratios))

        return metrics

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        """Validate the model using MONAI metrics."""
        self.model.eval()

        # Reset MONAI metrics
        for metric in self.metrics.values():
            metric.reset()

        val_loss = 0.0
        num_batches = 0

        # For wandb image logging
        log_images = (
            self.wandb_logger
            and self.config.wandb_log_images
            and (epoch + 1) % self.config.wandb_log_images_interval == 0
        )
        saved_images = []
        saved_labels = []
        saved_predictions = []

        is_multi_label = getattr(self.config, 'multi_label', False)
        import numpy as np

        pbar = tqdm(
            self.val_loader,
            desc="Validation",
            ncols=120,
            leave=False,
        )

        if self.config.use_sliding_window_val:
            # Sliding window inference on full volumes
            roi_size = self.config.val_patch_size

            for batch in pbar:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                # Sliding window inference
                logits = sliding_window_inference(
                    inputs=images,
                    roi_size=roi_size,
                    sw_batch_size=self.config.sw_batch_size,
                    predictor=self.model,
                    overlap=self.config.sw_overlap,
                    device=self.device,
                )

                # Compute loss
                label_input = labels.float() if is_multi_label else labels.long()
                loss = self.criterion(logits, label_input)
                val_loss += loss.item()
                num_batches += 1

                # Prepare predictions for metric computation
                if is_multi_label:
                    # Sigmoid threshold → (B, C, D, H, W) binary
                    preds_onehot = (torch.sigmoid(logits) > 0.5).float()
                    labels_onehot = labels.float()
                else:
                    # argmax → (B, 1, D, H, W), then scatter to (B, num_classes, D, H, W)
                    preds = logits.argmax(dim=1, keepdim=True)
                    num_classes = logits.shape[1]
                    preds_onehot = torch.zeros_like(logits).scatter_(1, preds, 1.0)
                    labels_onehot = torch.zeros(labels.shape[0], num_classes, *labels.shape[2:],
                                                device=labels.device, dtype=logits.dtype).scatter_(1, labels.long(), 1.0)

                # Update MONAI metrics
                self.metrics["dice"](y_pred=preds_onehot, y=labels_onehot)
                self.metrics["iou"](y_pred=preds_onehot, y=labels_onehot)

                # Save images for wandb logging
                if log_images and len(saved_images) < self.config.wandb_max_images:
                    saved_images.append(images.cpu())
                    saved_labels.append(labels.cpu())
                    saved_predictions.append(logits.cpu())

                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        else:
            # Patch-based validation (faster)
            val_data = self.val_loader_patches if self.val_loader_patches else self.val_loader
            for batch in val_data:
                images = batch["image"].to(self.device)
                labels = batch["label"].to(self.device)

                logits = self.model(images)
                label_input = labels.float() if is_multi_label else labels.long()
                loss = self.criterion(logits, label_input)
                val_loss += loss.item()
                num_batches += 1

                if is_multi_label:
                    preds_onehot = (torch.sigmoid(logits) > 0.5).float()
                    labels_onehot = labels.float()
                else:
                    preds = logits.argmax(dim=1, keepdim=True)
                    num_classes = logits.shape[1]
                    preds_onehot = torch.zeros_like(logits).scatter_(1, preds, 1.0)
                    labels_onehot = torch.zeros(labels.shape[0], num_classes, *labels.shape[2:],
                                                device=labels.device, dtype=logits.dtype).scatter_(1, labels.long(), 1.0)
                self.metrics["dice"](y_pred=preds_onehot, y=labels_onehot)
                self.metrics["iou"](y_pred=preds_onehot, y=labels_onehot)

                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Aggregate metrics
        dice_scores = self.metrics["dice"].aggregate()
        iou_scores = self.metrics["iou"].aggregate()

        metrics = {
            "val_loss": val_loss / num_batches if num_batches > 0 else 0.0,
            "val_dice": dice_scores.mean().item(),
            "val_iou": iou_scores.mean().item(),
        }

        # Add per-class metrics (for binary: class_0=background, class_1=foreground)
        if dice_scores.numel() > 1:  # Multi-class
            for i in range(dice_scores.numel()):
                metrics[f"val_dice_class_{i}"] = dice_scores[i].item()
                metrics[f"val_iou_class_{i}"] = iou_scores[i].item()

        # Log prediction images to WandB using table-based approach
        if log_images and saved_images:
            # Create prediction table (similar to brain tumor example)
            import wandb
            prediction_table = wandb.Table(
                columns=["Split", "Data Index", "Slice Index", "Segmentation"]
            )

            # Process each saved volume and add to table
            num_volumes = min(len(saved_images), self.config.wandb_max_images)
            for idx in range(num_volumes):
                img = saved_images[idx].numpy()  # (B, 1, D, H, W) or (1, D, H, W)
                label = saved_labels[idx].numpy()
                pred_logits = saved_predictions[idx].numpy()

                if is_multi_label:
                    # Sigmoid threshold → (C, D, H, W) binary, then take argmax for viz overlay
                    import scipy.special
                    pred_probs = scipy.special.expit(pred_logits)  # sigmoid
                    pred_binary = (pred_probs > 0.5).astype(np.float32)  # (C, D, H, W)
                    # For wandb overlay: collapse multi-label to single channel (highest class wins)
                    # Channel 0=large_bowel, 1=small_bowel, 2=stomach → class ids 1,2,3
                    pred_label = np.zeros((1, *pred_binary.shape[1:]), dtype=np.int64)
                    for c in range(pred_binary.shape[0]):
                        pred_label[0][pred_binary[c] > 0] = c + 1
                    # Label: (C, D, H, W) binary → collapse to single channel for viz
                    label_single = np.zeros((1, *label.shape[1:]), dtype=np.int64)
                    for c in range(label.shape[0]):
                        label_single[0][label[c] > 0] = c + 1
                    label = label_single
                    class_labels = {0: "background", 1: "large_bowel", 2: "small_bowel", 3: "stomach"}
                else:
                    # Softmax argmax → (1, D, H, W)
                    pred_label = pred_logits.argmax(axis=0, keepdims=True)
                    class_labels = {0: "background", 1: "pancreas"}

                # Add to table (each volume adds multiple rows - one per slice)
                prediction_table = log_predictions_into_tables(
                    sample_image=img,
                    sample_label=label,
                    predicted_label=pred_label,
                    split="val",
                    data_idx=idx,
                    table=prediction_table,
                    slice_indices=None,  # Auto-sample slices
                    class_labels=class_labels
                )

            # Log table to wandb - no step= param
            self.wandb_logger.log_metrics({
                "epoch": epoch,
                "val/predictions_table": prediction_table
            })

        # Save local visualizations (works without WandB)
        if self.local_viz_logger and self.local_viz_logger.should_log(epoch) and saved_images:
            num_volumes = min(len(saved_images), self.config.local_viz_max_samples)
            dice_scores_list = []

            for idx in range(num_volumes):
                img = saved_images[idx].numpy()
                label = saved_labels[idx].numpy()
                pred_logits = saved_predictions[idx].numpy()

                if is_multi_label:
                    import scipy.special
                    pred_probs = scipy.special.expit(pred_logits)
                    pred_binary = (pred_probs > 0.5).astype(np.float32)
                    # Collapse to single channel for viz: class ids 1,2,3
                    pred_label = np.zeros((1, *pred_binary.shape[1:]), dtype=np.int64)
                    for c in range(pred_binary.shape[0]):
                        pred_label[0][pred_binary[c] > 0] = c + 1
                    label_single = np.zeros((1, *label.shape[1:]), dtype=np.int64)
                    for c in range(label.shape[0]):
                        label_single[0][label[c] > 0] = c + 1
                    label = label_single
                    # Per-volume Dice: average across channels
                    dice = 0.0
                    for c in range(pred_binary.shape[0]):
                        p = pred_binary[c].flatten()
                        l = saved_labels[idx].numpy()[c].flatten()
                        inter = (p * l).sum()
                        dice += (2.0 * inter) / (p.sum() + l.sum() + 1e-8)
                    dice = dice / pred_binary.shape[0]
                else:
                    pred_label = pred_logits.argmax(axis=0, keepdims=True)
                    pred_flat = pred_label.flatten()
                    label_flat = label.flatten()
                    intersection = (pred_flat * label_flat).sum()
                    dice = (2.0 * intersection) / (pred_flat.sum() + label_flat.sum() + 1e-8)

                dice_scores_list.append(dice)

                # Save visualization
                self.local_viz_logger.log_volume(
                    image=img,
                    label=label,
                    prediction=pred_label,
                    epoch=epoch,
                    volume_idx=idx,
                    dice_score=dice,
                )

            # Save summary
            self.local_viz_logger.log_summary(epoch, dice_scores_list)
            print(f"  ✓ Local visualizations saved to {self.local_viz_logger.output_dir}/epoch_{epoch:04d}/")

        return metrics

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint_dir = self.config.get_checkpoint_dir()
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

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

        # Save latest
        latest_path = checkpoint_dir / "latest.pth"
        torch.save(checkpoint, latest_path)

        # Save best
        if is_best:
            best_path = checkpoint_dir / "best.pth"
            torch.save(checkpoint, best_path)
            print(f"\n✓ Best model saved (epoch {epoch+1}, dice={self.best_metric:.4f})")

            # Log best model to WandB
            if self.wandb_logger:
                self.wandb_logger.log_model_artifact(
                    checkpoint_path=best_path,
                    is_best=True,
                    metadata={
                        "epoch": epoch + 1,
                        "dice": self.best_metric,
                        "model_type": self.config.model_type,
                    }
                )

        # Save periodic
        if (epoch + 1) % self.config.save_interval == 0:
            epoch_path = checkpoint_dir / f"checkpoint_epoch_{epoch+1}.pth"
            torch.save(checkpoint, epoch_path)

    def load_checkpoint(self, checkpoint_path: str | Path):
        """Load checkpoint and resume training."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        # Load model state (strict=False to handle architecture changes like added/removed BN layers)
        result = self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        if result.missing_keys or result.unexpected_keys:
            print(f"⚠️  Model loaded with mismatches:")
            if result.missing_keys:
                print(f"   New params (randomly initialized): {len(result.missing_keys)}")
                for k in result.missing_keys:
                    print(f"     + {k}")
            if result.unexpected_keys:
                print(f"   Old params (ignored): {len(result.unexpected_keys)}")
                for k in result.unexpected_keys:
                    print(f"     - {k}")
        else:
            print(f"✓ Model state loaded from checkpoint (exact match)")

        # Try to load optimizer state, but gracefully handle mismatch
        try:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            print(f"✓ Optimizer state loaded from checkpoint")
        except (ValueError, KeyError) as e:
            print(f"⚠️  Warning: Could not load optimizer state from checkpoint")
            print(f"   Reason: {str(e)}")
            print(f"   Starting with fresh optimizer state (learning rate: {self.config.learning_rate})")
            # Optimizer will use its initialized state (from _build_optimizer)

        # Load training state
        if self.config.epoch_fresh_start:
            # Fresh start: reset epoch to 0 (transfer learning scenario)
            self.current_epoch = 0
            self.global_step = 0
            self.best_metric = 0.0
            self.best_epoch = 0
            print(f"\n✓ Fresh start enabled - epoch reset to 0")
            print(f"   Model weights loaded, but training state reset")
        else:
            # Normal resume: continue from checkpoint
            self.current_epoch = checkpoint["epoch"] + 1
            self.global_step = checkpoint["global_step"]
            self.best_metric = checkpoint.get("best_metric", 0.0)
            self.best_epoch = checkpoint.get("best_epoch", 0)

        # Manual LR override: Reset learning rate to config value (one-time)
        # IMPORTANT: Must set BOTH 'lr' AND 'initial_lr' — the scheduler uses
        # initial_lr as the base for computing lr = initial_lr * lambda(epoch).
        # Without updating initial_lr, scheduler.step() reverts to the old base LR.
        if self.config.lr_manual_override:
            old_lr = self.optimizer.param_groups[0].get('lr', '?')
            old_initial_lr = self.optimizer.param_groups[0].get('initial_lr', '?')
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.config.learning_rate
                param_group['initial_lr'] = self.config.learning_rate
            # Rebuild scheduler from scratch with new base LR
            # (don't load old scheduler state — it was tied to the old initial_lr)
            self.scheduler = self._build_scheduler()
            # Advance scheduler to current epoch so lr_lambda knows where we are
            if self.scheduler is not None and not isinstance(
                self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
            ):
                self.scheduler.last_epoch = self.current_epoch
            print(f"\n⚠️  MANUAL LR OVERRIDE APPLIED")
            print(f"   Old LR: {old_lr} → New base LR: {self.config.learning_rate:.2e}")
            print(f"   Old initial_lr: {old_initial_lr} → New initial_lr: {self.config.learning_rate:.2e}")
            print(f"   Scheduler rebuilt fresh ({self.config.lr_scheduler}) from epoch {self.current_epoch}")
        else:
            # No LR override: load scheduler state from checkpoint
            if "scheduler_state_dict" in checkpoint and self.scheduler is not None:
                try:
                    self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                    print(f"✓ Scheduler state loaded from checkpoint")
                except (ValueError, KeyError) as e:
                    print(f"⚠️  Warning: Could not load scheduler state: {str(e)}")
                    print(f"   Starting with fresh scheduler state")

        # Try to load scaler state
        if "scaler_state_dict" in checkpoint and self.scaler is not None:
            try:
                self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
                print(f"✓ Mixed precision scaler state loaded")
            except (ValueError, KeyError) as e:
                print(f"⚠️  Warning: Could not load scaler state: {str(e)}")
                print(f"   Starting with fresh scaler state")

        if not self.config.epoch_fresh_start:
            print(f"\n✓ Resumed from epoch {self.current_epoch}")

    def train(self):
        """Main training loop."""
        print("\n" + "="*70)
        print(" Starting U-Net Training")
        print("="*70)
        self.config.print_summary()

        # Load pretrained weights only (transfer learning — no optimizer/epoch/scheduler)
        if self.config.pretrained_checkpoint is not None:
            print(f"\n📦 Loading pretrained weights from: {self.config.pretrained_checkpoint}")
            checkpoint = torch.load(self.config.pretrained_checkpoint, map_location=self.device)
            result = self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            if result.missing_keys or result.unexpected_keys:
                print(f"⚠️  Model loaded with mismatches:")
                if result.missing_keys:
                    print(f"   New params (randomly initialized): {len(result.missing_keys)}")
                    for k in result.missing_keys:
                        print(f"     + {k}")
                if result.unexpected_keys:
                    print(f"   Old params (ignored): {len(result.unexpected_keys)}")
                    for k in result.unexpected_keys:
                        print(f"     - {k}")
            else:
                print(f"✓ Pretrained weights loaded (exact match)")
            print(f"   Optimizer, scheduler, epoch: fresh (not loaded from checkpoint)")

        # Resume if needed
        if self.config.resume_from is not None:
            self.load_checkpoint(self.config.resume_from)

        start_time = time.time()

        # Initialize epoch for case where training loop doesn't run (resume >= num_epochs)
        epoch = self.current_epoch - 1  # Will be overwritten by loop if it runs

        # Check if training is already complete
        if self.current_epoch >= self.config.num_epochs:
            print(f"\n⚠️  Training already complete!")
            print(f"   Resumed from epoch {self.current_epoch}, but num_epochs={self.config.num_epochs}")
            print(f"   To continue training, increase num_epochs in config or use --num_epochs flag")
            print(f"   Best model: epoch {self.best_epoch} with Dice={self.best_metric:.4f}")

        for epoch in range(self.current_epoch, self.config.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.config.num_epochs}")
            print("-" * 70)

            # Train one epoch
            train_metrics = self.train_epoch(epoch)

            # Log training metrics
            self.logger.log_metrics(train_metrics, epoch, prefix="epoch/")
            current_lr = self.optimizer.param_groups[0]["lr"]

            # Log to WandB - let wandb auto-increment step internally
            # This avoids "step must be monotonically increasing" warnings
            # and ensures gradient charts from wandb.watch() work correctly
            if self.wandb_logger:
                wandb_train_metrics = {
                    "epoch": epoch,  # Log epoch as metric for filtering in UI
                    "train/loss": train_metrics['train_loss'],
                    "train/lr": current_lr,
                }
                # Add FG ratio stats if available
                if "fg_ratio_mean" in train_metrics:
                    wandb_train_metrics["train/fg_ratio_mean"] = train_metrics["fg_ratio_mean"]
                    wandb_train_metrics["train/fg_ratio_median"] = train_metrics["fg_ratio_median"]
                    wandb_train_metrics["train/fg_ratio_min"] = train_metrics["fg_ratio_min"]
                    wandb_train_metrics["train/fg_ratio_max"] = train_metrics["fg_ratio_max"]
                # Log GPU memory
                if torch.cuda.is_available():
                    wandb_train_metrics["system/gpu_memory_gb"] = torch.cuda.memory_allocated() / (1024 ** 3)

                self.wandb_logger.log_metrics(wandb_train_metrics)  # No step= param

            print(f"Training   - Loss: {train_metrics['train_loss']:.4f}, LR: {current_lr:.2e}")

            # Validate
            if (epoch + 1) % self.config.val_interval == 0:
                val_metrics = self.validate(epoch)
                self.logger.log_metrics(val_metrics, epoch, prefix="epoch/")

                # Log to WandB (validation metrics) - no step= param
                if self.wandb_logger:
                    wandb_val_metrics = {
                        "epoch": epoch,
                        "val/loss": val_metrics['val_loss'],
                        "val/dice": val_metrics['val_dice'],
                        "val/iou": val_metrics['val_iou'],
                    }

                    # Add per-class metrics to wandb
                    for key, value in val_metrics.items():
                        if key.startswith("val_dice_class_"):
                            class_idx = key.split("_")[-1]
                            wandb_val_metrics[f"val/dice_class_{class_idx}"] = value
                        elif key.startswith("val_iou_class_"):
                            class_idx = key.split("_")[-1]
                            wandb_val_metrics[f"val/iou_class_{class_idx}"] = value

                    self.wandb_logger.log_metrics(wandb_val_metrics)  # No step= param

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

            # Step scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    # ReduceLROnPlateau needs metric
                    if (epoch + 1) % self.config.val_interval == 0:
                        self.scheduler.step(val_metrics['val_dice'])
                else:
                    self.scheduler.step()

            # Log learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.logger.log_scalar("train/lr", current_lr, epoch)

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
        print(f"  tensorboard --logdir {self.config.get_experiment_dir()}")

        # Save final results
        results = {
            "model_type": self.config.model_type,
            "best_dice": float(self.best_metric),
            "best_epoch": self.best_epoch,
            "final_epoch": epoch + 1,
            "total_time_hours": elapsed / 3600,
        }

        results_path = self.config.get_experiment_dir() / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {results_path}")

        # Close loggers
        self.logger.close()
        if self.wandb_logger:
            self.wandb_logger.finish()

    def get_best_checkpoint(self) -> Path:
        """Get path to best checkpoint."""
        return self.config.get_checkpoint_dir() / "best.pth"
