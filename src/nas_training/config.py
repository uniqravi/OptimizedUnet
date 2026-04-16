"""
Configuration management for NAS training.

Provides a centralized configuration system with validation, defaults,
and easy serialization for reproducibility.
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any
import json


@dataclass
class NASConfig:
    """
    Configuration for Neural Architecture Search training.

    This class contains all hyperparameters and settings needed for NAS training,
    organized into logical groups.
    """

    # ============================================
    # Model Architecture
    # ============================================
    in_channels: int = 1
    num_classes: int = 2
    encoder_channels: tuple[int, ...] = (32, 64, 128, 256, 512)

    # ============================================
    # Architecture Search
    # ============================================
    arch_lr: float = 1e-3  # Increased from 3e-4 for faster alpha convergence
    arch_weight_decay: float = 1e-3
    arch_adam_betas: tuple[float, float] = (0.5, 0.999)

    # Temperature annealing for Gumbel-Softmax
    tau_init: float = 10.0  # Increased from 5.0 for more exploration
    tau_min: float = 1.0  # Increased from 0.5 to avoid over-sharpening
    tau_decay: float = 0.98  # Slower decay from 0.95 for gradual convergence

    # Alpha freeze (delay architecture search to stabilize weights first)
    freeze_alpha_epochs: int = 10  # Freeze alphas for first N epochs (no arch search)

    # FLOPs regularization
    lambda_flops: float = 0.01
    lambda_flops_warmup_epochs: int = 5  # Epochs before enabling FLOPs loss

    # ============================================
    # Weight Optimization
    # ============================================
    weight_optimizer: str = "adamw"  # "sgd" or "adamw"
    weight_lr: float = 1e-3  # AdamW typically uses smaller LR than SGD
    weight_momentum: float = 0.9  # Only used for SGD
    weight_weight_decay: float = 1e-4  # Reduced from 1e-2 for better feature learning with batch_size=1
    weight_adam_betas: tuple[float, float] = (0.9, 0.999)  # AdamW beta parameters

    # Learning rate scheduling
    weight_lr_scheduler: str = "cosine"  # "cosine", "step", "poly", "none"
    weight_lr_min: float = 1e-5
    weight_warmup_epochs: int = 5
    weight_warmup_lr: float = 1e-4

    # ============================================
    # Loss Function
    # ============================================
    loss_type: str = "hybrid"  # "dice", "hybrid", "gdl", "focal_dice", "tversky"
    loss_ce_weight: float = 0.3  # Reduced from 1.0 - CrossEntropy weight (30%)
    loss_dice_weight: float = 0.7  # Increased from 1.0 - Dice weight (70%)
    loss_dice_smooth: float = 1.0
    loss_ignore_background: bool = False
    loss_use_gdl: bool = False
    # Class weights for Cross-Entropy: [background, foreground]
    # [0.1, 0.9] means 10% weight on background, 90% on pancreas (9× emphasis)
    class_weights: list[float] | None = field(default_factory=lambda: [0.1, 0.9])

    # ============================================
    # Training
    # ============================================
    num_epochs: int = 100  # Increased from 50 for better architecture convergence
    batch_size: int = 1
    num_samples: int = 6
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 5.0  # Gradient clipping

    # Mixed precision training
    use_amp: bool = True  # Automatic Mixed Precision
    amp_opt_level: str = "O1"

    # ============================================
    # Data
    # ============================================
    train_val_split: float = 0.8
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

    # Patch size for training and on-the-fly validation patch extraction
    patch_size: tuple[int, int, int] = (32, 64, 64)  # (D, H, W)
    val_patch_size: tuple[int, int, int] = (32, 64, 64)

    # Data augmentation
    use_augmentation: bool = True
    augment_flip_prob: float = 0.5
    augment_rotate_prob: float = 0.3
    augment_scale_range: tuple[float, float] = (0.9, 1.1)

    # Sliding window inference for validation
    use_sliding_window_val: bool = True  # Use full-volume validation with sliding window
    sw_batch_size: int = 4  # Number of patches to process in parallel
    sw_overlap: float = 0.5  # Overlap ratio between patches (0.5 = 50%)
    sw_blend_mode: str = "gaussian"  # "gaussian" or "constant" blending

    # ============================================
    # Logging & Checkpointing
    # ============================================
    log_dir: str = "./experiments"
    experiment_name: str = "nas_search"
    log_interval: int = 10  # Log every N iterations
    val_interval: int = 1  # Validate every N epochs
    save_interval: int = 10  # Save checkpoint every N epochs

    # Visualization
    visualize_alphas: bool = True
    visualize_alpha_interval: int = 5  # Visualize every N epochs

    # ============================================
    # Hardware
    # ============================================
    device: str = "cuda"
    gpu_ids: list[int] = field(default_factory=lambda: [0])
    distributed: bool = False
    local_rank: int = 0

    # ============================================
    # Reproducibility
    # ============================================
    seed: int = 42
    deterministic: bool = True
    benchmark: bool = True  # CuDNN benchmark for speed

    # ============================================
    # Early Stopping
    # ============================================
    early_stopping: bool = False
    early_stopping_patience: int = 20
    early_stopping_metric: str = "val_dice"
    early_stopping_mode: str = "max"  # "max" or "min"

    # ============================================
    # Advanced
    # ============================================
    resume_from: str | None = None  # Path to checkpoint
    pretrained_weights: str | None = None
    freeze_weights: bool = False  # Only search architecture

    def __post_init__(self):
        """Validate configuration after initialization."""
        # Validate paths
        if self.resume_from is not None:
            self.resume_from = str(Path(self.resume_from).resolve())
            if not Path(self.resume_from).exists():
                raise FileNotFoundError(f"Resume checkpoint not found: {self.resume_from}")

        # Validate numeric ranges
        assert 0 < self.train_val_split < 1, "train_val_split must be in (0, 1)"
        assert self.tau_min < self.tau_init, "tau_min must be less than tau_init"
        assert 0 < self.tau_decay < 1, "tau_decay must be in (0, 1)"
        assert self.lambda_flops >= 0, "lambda_flops must be non-negative"

        # Validate loss type
        valid_losses = ["dice", "hybrid", "gdl", "focal_dice", "tversky"]
        assert self.loss_type in valid_losses, f"loss_type must be one of {valid_losses}"

        # Validate optimizer
        valid_optimizers = ["sgd", "adamw"]
        assert self.weight_optimizer in valid_optimizers, \
            f"weight_optimizer must be one of {valid_optimizers}"

        # Validate scheduler
        valid_schedulers = ["cosine", "step", "poly", "none"]
        assert self.weight_lr_scheduler in valid_schedulers, \
            f"weight_lr_scheduler must be one of {valid_schedulers}"

        # Create log directory
        Path(self.log_dir).mkdir(parents=True, exist_ok=True)

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    def save(self, path: str | Path) -> None:
        """
        Save configuration to JSON file.

        Args:
            path: Path to save configuration
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "NASConfig":
        """
        Load configuration from JSON file.

        Args:
            path: Path to configuration file

        Returns:
            NASConfig instance
        """
        with open(path, 'r') as f:
            config_dict = json.load(f)

        # Convert lists to tuples where needed
        if 'encoder_channels' in config_dict and isinstance(config_dict['encoder_channels'], list):
            config_dict['encoder_channels'] = tuple(config_dict['encoder_channels'])
        if 'arch_adam_betas' in config_dict and isinstance(config_dict['arch_adam_betas'], list):
            config_dict['arch_adam_betas'] = tuple(config_dict['arch_adam_betas'])
        if 'weight_adam_betas' in config_dict and isinstance(config_dict['weight_adam_betas'], list):
            config_dict['weight_adam_betas'] = tuple(config_dict['weight_adam_betas'])
        if 'augment_scale_range' in config_dict and isinstance(config_dict['augment_scale_range'], list):
            config_dict['augment_scale_range'] = tuple(config_dict['augment_scale_range'])

        return cls(**config_dict)

    def update(self, **kwargs) -> None:
        """
        Update configuration with new values.

        Args:
            **kwargs: Key-value pairs to update
        """
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown config parameter: {key}")

        # Re-validate after update
        self.__post_init__()

    def get_experiment_dir(self) -> Path:
        """Get experiment directory path."""
        exp_dir = Path(self.log_dir) / self.experiment_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        return exp_dir

    def get_checkpoint_dir(self) -> Path:
        """Get checkpoint directory path."""
        ckpt_dir = self.get_experiment_dir() / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        return ckpt_dir

    def get_log_file(self) -> Path:
        """Get log file path."""
        return self.get_experiment_dir() / "training.log"

    def __repr__(self) -> str:
        """String representation."""
        lines = ["NASConfig("]
        for key, value in self.to_dict().items():
            lines.append(f"  {key}={value},")
        lines.append(")")
        return "\n".join(lines)

    def print_summary(self) -> None:
        """Print configuration summary with all important parameters."""
        print("="*70)
        print(" NAS Training Configuration")
        print("="*70)

        sections = {
            "Model Architecture": [
                "in_channels", "num_classes", "encoder_channels"
            ],
            "Architecture Search": [
                "arch_lr", "arch_weight_decay", "arch_adam_betas",
                "tau_init", "tau_min", "tau_decay",
                "freeze_alpha_epochs",  # NEW: Alpha freeze
                "lambda_flops", "lambda_flops_warmup_epochs"
            ],
            "Weight Optimization": [
                "weight_optimizer",  # adamw or sgd
                "weight_lr", "weight_weight_decay",
                "weight_adam_betas", "weight_momentum",
                "weight_lr_scheduler", "weight_lr_min",
                "weight_warmup_epochs", "weight_warmup_lr"
            ],
            "Loss Function": [
                "loss_type",
                "loss_dice_weight",  # 0.7 (70%)
                "loss_ce_weight",    # 0.3 (30%)
                "class_weights",     # NEW: [0.1, 0.9]
                "loss_dice_smooth",
                "loss_ignore_background"
            ],
            "Training": [
                "num_epochs", "batch_size", "num_samples",
                "gradient_accumulation_steps", "max_grad_norm",
                "use_amp", "amp_opt_level"
            ],
            "Data": [
                "patch_size", "val_patch_size",
                "train_val_split", "num_workers",
                "use_augmentation", "use_sliding_window_val"
            ],
            "Logging": [
                "log_dir", "experiment_name",
                "log_interval", "val_interval", "save_interval",
                "visualize_alphas", "visualize_alpha_interval"
            ],
            "Hardware": [
                "device", "gpu_ids", "distributed"
            ],
        }

        for section, keys in sections.items():
            print(f"\n{section}:")
            print("-" * 70)
            for key in keys:
                if hasattr(self, key):
                    value = getattr(self, key)
                    print(f"  {key:30s}: {value}")

        print("="*70 + "\n")
