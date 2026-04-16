"""
Configuration classes for organ-lesion cascade training.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class OrganTrainingConfig:
    """
    Configuration for Phase 1: Organ Detection Training.

    Train organ model (e.g., pancreas) to high accuracy for reliable ROI proposals.
    Target: Dice ≥ 0.85 for good downstream lesion detection.
    """

    # Model
    model_type: Literal["se", "gelan", "channel_depth", "nas_discovered"] = "nas_discovered"
    in_channels: int = 1
    num_classes: int = 2  # Background + organ
    encoder_channels: tuple[int, ...] = (64, 128, 256, 512)
    norm_type: str = "batch"

    # Training
    num_epochs: int = 200
    batch_size: int = 2
    num_samples: int = 6  # Patches per volume
    num_workers: int = 4

    # Optimizer
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    max_grad_norm: float = 1.0

    # LR Scheduler
    lr_scheduler: str = "cosine"
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Loss (Hybrid: Dice + CE)
    loss_type: str = "hybrid"
    loss_dice_weight: float = 0.7
    loss_ce_weight: float = 0.3
    loss_dice_smooth: float = 1e-3
    class_weights: list[float] = field(default_factory=lambda: [0.1, 0.9])  # Background, organ
    loss_ignore_background: bool = True

    # Data
    patch_size: tuple[int, int, int] = (64, 96, 96)
    val_patch_size: tuple[int, int, int] = (64, 96, 96)
    train_val_split: float = 0.8
    use_augmentation: bool = True

    # Validation
    use_sliding_window_val: bool = True
    sw_batch_size: int = 4
    sw_overlap: float = 0.5

    # Logging
    log_dir: str = "./experiments"
    experiment_name: str = "organ_detection"
    log_interval: int = 10
    val_interval: int = 1
    save_interval: int = 10

    # Hardware
    device: str = "cuda"
    use_amp: bool = True
    pin_memory: bool = True
    seed: int = 42

    def get_experiment_dir(self) -> Path:
        """Get experiment directory path."""
        model_name = f"{self.model_type}_organ_unet"
        return Path(self.log_dir) / self.experiment_name / model_name

    def get_checkpoint_dir(self) -> Path:
        """Get checkpoint directory path."""
        return self.get_experiment_dir() / "checkpoints"

    def print_summary(self):
        """Print configuration summary."""
        print(f"\n{'='*80}")
        print(f" PHASE 1: ORGAN DETECTION TRAINING CONFIG")
        print(f"{'='*80}")
        print(f"\nModel:")
        print(f"  Type: {self.model_type}")
        print(f"  Architecture: {self.encoder_channels}")
        print(f"  Norm: {self.norm_type}")
        print(f"\nTraining:")
        print(f"  Epochs: {self.num_epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Optimizer: {self.optimizer}")
        print(f"\nLoss:")
        print(f"  Type: {self.loss_type}")
        print(f"  Dice weight: {self.loss_dice_weight}")
        print(f"  CE weight: {self.loss_ce_weight}")
        print(f"  Class weights: {self.class_weights}")
        print(f"\nData:")
        print(f"  Patch size: {self.patch_size}")
        print(f"  Augmentation: {self.use_augmentation}")
        print(f"  Train/Val split: {self.train_val_split}")
        print(f"\nOutput:")
        print(f"  Experiment dir: {self.get_experiment_dir()}")
        print(f"{'='*80}\n")


@dataclass
class LesionROITrainingConfig:
    """
    Configuration for Phase 2: Lesion Detection with Teacher Forcing.

    Train lesion model on cropped organ ROIs with gradual transition
    from GT ROIs to predicted ROIs.
    """

    # Model
    model_type: Literal["se", "gelan", "channel_depth", "nas_discovered"] = "nas_discovered"
    in_channels: int = 1
    num_classes: int = 2  # Background + lesion
    encoder_channels: tuple[int, ...] = (64, 128, 256, 512)
    norm_type: str = "batch"

    # Training
    num_epochs: int = 200
    batch_size: int = 2
    num_samples: int = 6  # Patches per ROI
    num_workers: int = 4

    # Optimizer
    optimizer: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    max_grad_norm: float = 1.0

    # LR Scheduler
    lr_scheduler: str = "cosine"
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Loss (Hybrid: Dice + CE)
    loss_type: str = "hybrid"
    loss_dice_weight: float = 0.7
    loss_ce_weight: float = 0.3
    loss_dice_smooth: float = 1e-3
    class_weights: list[float] = field(default_factory=lambda: [0.1, 0.9])  # Background, lesion
    loss_ignore_background: bool = True

    # ROI Configuration
    roi_margin: tuple[int, int, int] = (16, 32, 32)  # Margin in (Z, H, W) voxels
    min_roi_size: tuple[int, int, int] = (32, 64, 64)  # Minimum ROI size

    # Teacher Forcing Schedule
    teacher_forcing_mode: Literal["linear", "step", "exponential"] = "step"
    teacher_forcing_start_ratio: float = 1.0  # 100% GT ROIs at start
    teacher_forcing_mid_ratio: float = 0.5    # 50% GT ROIs at middle
    teacher_forcing_end_ratio: float = 0.2    # 20% GT ROIs at end

    # Positive Sampling (for rare lesions)
    pos_sample_ratio: float = 6.0  # pos:neg = 6:1
    force_positive_sampling: bool = True

    # Data
    patch_size: tuple[int, int, int] = (64, 96, 96)
    val_patch_size: tuple[int, int, int] = (64, 96, 96)
    train_val_split: float = 0.8
    use_augmentation: bool = True

    # Validation
    use_sliding_window_val: bool = True
    sw_batch_size: int = 4
    sw_overlap: float = 0.5

    # Organ Model (for ROI proposals)
    organ_model_checkpoint: str = ""  # Path to trained organ model
    organ_confidence_threshold: float = 0.5  # Threshold for organ predictions

    # Logging
    log_dir: str = "./experiments"
    experiment_name: str = "lesion_roi_detection"
    log_interval: int = 10
    val_interval: int = 1
    save_interval: int = 10

    # Hardware
    device: str = "cuda"
    use_amp: bool = True
    pin_memory: bool = True
    seed: int = 42

    def get_experiment_dir(self) -> Path:
        """Get experiment directory path."""
        model_name = f"{self.model_type}_lesion_roi_unet"
        return Path(self.log_dir) / self.experiment_name / model_name

    def get_checkpoint_dir(self) -> Path:
        """Get checkpoint directory path."""
        return self.get_experiment_dir() / "checkpoints"

    def print_summary(self):
        """Print configuration summary."""
        print(f"\n{'='*80}")
        print(f" PHASE 2: LESION ROI DETECTION TRAINING CONFIG")
        print(f"{'='*80}")
        print(f"\nModel:")
        print(f"  Type: {self.model_type}")
        print(f"  Architecture: {self.encoder_channels}")
        print(f"  Norm: {self.norm_type}")
        print(f"\nTraining:")
        print(f"  Epochs: {self.num_epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Optimizer: {self.optimizer}")
        print(f"\nROI Configuration:")
        print(f"  ROI margin: {self.roi_margin}")
        print(f"  Min ROI size: {self.min_roi_size}")
        print(f"  Organ checkpoint: {self.organ_model_checkpoint}")
        print(f"\nTeacher Forcing:")
        print(f"  Mode: {self.teacher_forcing_mode}")
        print(f"  Start ratio (GT): {self.teacher_forcing_start_ratio:.1%}")
        print(f"  Mid ratio (GT): {self.teacher_forcing_mid_ratio:.1%}")
        print(f"  End ratio (GT): {self.teacher_forcing_end_ratio:.1%}")
        print(f"\nPositive Sampling:")
        print(f"  Pos:Neg ratio: {self.pos_sample_ratio}:1")
        print(f"  Force positive: {self.force_positive_sampling}")
        print(f"\nLoss:")
        print(f"  Type: {self.loss_type}")
        print(f"  Dice weight: {self.loss_dice_weight}")
        print(f"  CE weight: {self.loss_ce_weight}")
        print(f"  Class weights: {self.class_weights}")
        print(f"\nData:")
        print(f"  Patch size: {self.patch_size}")
        print(f"  Augmentation: {self.use_augmentation}")
        print(f"  Train/Val split: {self.train_val_split}")
        print(f"\nOutput:")
        print(f"  Experiment dir: {self.get_experiment_dir()}")
        print(f"{'='*80}\n")
