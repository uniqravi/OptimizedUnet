"""
Configuration for U-Net Training.

Simplified configuration for training discrete U-Net models without NAS overhead.
"""
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Literal
import json


@dataclass
class UNetTrainingConfig:
    """Configuration for discrete U-Net training."""

    # ============================================
    # Model Selection
    # ============================================
    model_type: Literal[
        # V1 models (base, 1 conv layer per stage)
        "se", "gelan", "channel_depth", "nas_discovered",
        # V2 models with residual blocks (configurable depth)
        "se_with_res", "gelan_with_res", "channel_depth_with_res", "nas_discovered_with_res",
        # Pure ResNet baseline
        "resnet",
        # MobileNetV3-UNet variants (efficient, mobile-friendly)
        "mobilenetv3_unet_small", "mobilenetv3_unet_large", "mobilenetv3_unet_xlarge"
    ] = "nas_discovered_with_res"

    # ============================================
    # Model Architecture
    # ============================================
    in_channels: int = 1
    num_classes: int = 2
    encoder_channels: tuple[int, ...] = (32, 64, 128, 256, 320)  # Configurable channel progression
    norm_type: str = "batch"  # "batch" or "instance"

    # ============================================
    # Stem + Spacing Configuration
    # ============================================
    # Controls anisotropic handling at model entry/exit.
    #
    # PANTHER Task-1 (Z=3mm, XY=1mm):
    #   stem_kernel_size=(1,3,3)  — no depth mixing in kernel
    #   stem_stride=(1,2,2)       — equalize: H/W ×2 → ~2mm ≈ Z/1.5 (pragmatic)
    #   target_spacing=(1.0,1.0,3.0)  — preserve native 3mm Z, resample XY to 1mm
    #
    # PANTHER Task-2 (Z=2mm, XY=1mm):
    #   stem_kernel_size=(1,3,3), stem_stride=(1,2,2)
    #   target_spacing=(1.0,1.0,2.0)
    #
    # UW-Madison (stacked PNG, Z spacing unknown):
    #   stem_kernel_size=None     — isotropic 3×3×3 fallback, no anisotropic equalization
    #   stem_stride=(1,1,1)       — no stride in stem
    #   target_spacing=None       — no Spacingd (PNG has no Z metadata)
    #
    # Isotropic experiment (all datasets):
    #   stem_kernel_size=None, stem_stride=(1,1,1)
    #   target_spacing=(1.0,1.0,1.0)
    stem_kernel_size: tuple[int, int, int] | None = None
    stem_stride: tuple[int, int, int] = (1, 1, 1)

    # Target voxel spacing for MONAI Spacingd (pixdim order: X, Y, Z in mm after RAS orientation).
    # None = skip Spacingd entirely (UW-Madison, or caller handles spacing externally).
    target_spacing: tuple[float, float, float] | None = None

    # Skip Connection Mode
    skip_mode: str = "fusion"  # "fusion" (adaptive BiFPN+SpatialGate), "concat", "bifpn", "spatial_gate", "add"

    # V2 Model Parameters (only used for models with "with_res" and "resnet")
    num_res_blocks: int = 2  # Number of residual blocks per stage
                             # 1 block = +2 conv layers/stage (total 3-4 layers)
                             # 2 blocks = +4 conv layers/stage (total 5-6 layers)
                             # 3 blocks = +6 conv layers/stage (total 7-8 layers)

    # ============================================
    # Training
    # ============================================
    num_epochs: int = 200
    batch_size: int = 2  # Can be larger than NAS (no MixedOps overhead)
    num_samples: int = 6  # Patches per volume
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 5.0

    # ============================================
    # Optimizer
    # ============================================
    optimizer: str = "adamw"  # "adamw", "sgd", "adam"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4

    # AdamW/Adam specific
    betas: tuple[float, float] = (0.9, 0.999)

    # SGD specific
    sgd_momentum: float = 0.9
    sgd_nesterov: bool = True  # Enable Nesterov momentum for SGD

    # ============================================
    # Learning Rate Scheduler
    # ============================================
    lr_scheduler: str = "cosine"  # "cosine", "poly", "step", "plateau", or "none"
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # Polynomial decay specific (for lr_scheduler="poly")
    poly_power: float = 0.9  # Power for polynomial decay (commonly 0.9 or 2.0)

    # ReduceLROnPlateau specific (for lr_scheduler="plateau")
    plateau_patience: int = 25  # Epochs with no improvement before reducing LR
    plateau_factor: float = 0.5  # Multiply LR by this on plateau
    plateau_cooldown: int = 10  # Epochs to wait after reduction before next check

    # Manual LR override
    # When True, ignores scheduler and uses learning_rate directly
    # Useful for manually setting LR after resuming from checkpoint
    lr_manual_override: bool = False

    # ============================================
    # Loss (NO FLOPs regularizer in Phase 2)
    # ============================================
    loss_type: str = "hybrid"  # "dice", "ce", or "hybrid"
    loss_dice_weight: float = 0.7
    loss_ce_weight: float = 0.3
    loss_dice_smooth: float = 1e-3
    class_weights: list[float] = field(default_factory=lambda: [0.1, 0.9])
    loss_ignore_background: bool = True  # Ignore background in Dice loss
    label_smoothing: float = 0.05  # Label smoothing for CE loss (0.05 for organ, 0.1 for lesion)
    multi_label: bool = False  # True = sigmoid + BCE (overlapping classes), False = softmax + CE (mutually exclusive)
    # Multi-label BCE pos_weight (length must equal num_classes). If None, BCE is unweighted.
    # Example for UW (3 organs): [w_large, w_small, w_stomach]
    bce_pos_weight: list[float] | None = None

    # Augmentation preset (used by UW-Madison transforms): "light" or "strong"
    augmentation_preset: str = "light"

    # Class-balanced cropping (UW-Madison multi-label)
    # When True, each patch independently picks an organ channel for center selection
    class_balanced_crop: bool = False
    crop_class_probs: list[float] | None = None  # e.g. [0.25, 0.27, 0.48] from EDA inverse-freq

    # ============================================
    # Data
    # ============================================
    # Default for Phase 1 (Organ Detection) - Expert recommendation: Balanced preset
    patch_size: tuple[int, int, int] = (64, 128, 192)  # 95th percentile, GPU-optimized
    val_patch_size: tuple[int, int, int] = (64, 128, 192)
    train_val_split: float = 0.8  # 80% train, 20% validation
    use_augmentation: bool = True

    # Data loading
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

    # ============================================
    # Validation
    # ============================================
    use_sliding_window_val: bool = True
    sw_batch_size: int = 4
    sw_overlap: float = 0.5

    # ============================================
    # Logging and Checkpointing
    # ============================================
    log_dir: str = "./experiments"
    experiment_name: str = "unet_training"
    log_interval: int = 10
    val_interval: int = 1
    save_interval: int = 10
    save_best_only: bool = True
    resume_from: str | None = None  # Path to checkpoint
    epoch_fresh_start: bool = False  # Reset epoch to 0 when resuming (for transfer learning)

    # WandB Integration (optional, complementary to TensorBoard)
    use_wandb: bool = False  # Enable wandb logging
    wandb_project: str = "pancreas-segmentation"  # WandB project name
    wandb_entity: str | None = None  # WandB entity (username/team)
    wandb_run_name: str | None = None  # Custom run name (auto-generated if None)
    wandb_tags: list[str] = field(default_factory=list)  # Tags for wandb run
    wandb_notes: str | None = None  # Optional notes for the run
    wandb_resume: str | None = None  # "allow", "must", "never", or run_id
    wandb_log_images: bool = True  # Log segmentation images to wandb
    wandb_log_images_interval: int = 5  # Log images every N epochs
    wandb_max_images: int = 4  # Max volumes to log per epoch
    wandb_num_slices: int = 5  # Slices to sample from each volume

    # Local Visualization (saves PNG files locally, works without WandB)
    save_local_visualizations: bool = False  # Save prediction visualizations locally
    local_viz_interval: int = 5  # Save visualizations every N epochs
    local_viz_max_samples: int = 4  # Max volumes to visualize
    local_viz_num_slices: int = 5  # Slices per volume

    # ============================================
    # Hardware
    # ============================================
    device: str = "cuda"
    use_amp: bool = True  # Automatic Mixed Precision
    seed: int = 42

    # ============================================
    # Deep Supervision (Optional)
    # ============================================
    use_deep_supervision: bool = False  # Enable deep supervision training

    # Decoder channels to attach auxiliary heads (matched by output channels)
    # Examples:
    #   [128, 64] - attach aux heads to 2 decoder stages with 128 and 64 output channels
    #   [320, 256, 128] - attach aux heads to 3 decoder stages with 320, 256, and 128 output channels
    # The system automatically finds decoder stages by matching their out_ch attribute
    decoder_channels: list[int] = field(default_factory=lambda: [128, 64])

    # Stage names (optional, only for logging/debugging)
    decoder_stage_names: list[str] | None = None

    # Auxiliary loss weights (one weight per decoder_channels entry)
    aux_loss_weights: list[float] = field(default_factory=lambda: [0.3, 0.5])

    # Path to pretrained checkpoint (optional, for transfer learning)
    pretrained_checkpoint: str | None = None

    # Freeze base model during deep supervision training
    # When True: Only train auxiliary heads (let them settle first)
    # When False: Train entire model (base + aux heads together)
    # Workflow: freeze_base=True -> settle aux heads -> freeze_base=False -> train all
    freeze_base_model: bool = False

    # ============================================
    # Lesion ROI Training (Phase 2 specific)
    # ============================================
    # ROI Configuration - Expert recommendation: Balanced preset
    roi_margin: tuple[int, int, int] = (4, 12, 12)  # Margin (Z,H,W) voxels = (8,12,12) mm
    min_roi_size: tuple[int, int, int] = (40, 96, 96)  # Minimum ROI (covers 75% of organs)

    # Teacher Forcing Schedule
    teacher_forcing_mode: Literal["linear", "step", "exponential"] = "step"
    teacher_forcing_start_ratio: float = 1.0  # 100% GT ROIs at start
    teacher_forcing_mid_ratio: float = 0.5    # 50% GT ROIs at middle
    teacher_forcing_end_ratio: float = 0.2    # 20% GT ROIs at end

    # Positive Sampling (for rare lesions)
    pos_sample_ratio: float = 6.0  # pos:neg = 6:1
    force_positive_sampling: bool = True

    # Organ Model (for ROI proposals)
    organ_model_checkpoint: str = ""  # Path to trained organ model
    organ_confidence_threshold: float = 0.5  # Threshold for organ predictions

    def __post_init__(self):
        """Validate configuration."""
        # Validate paths
        if self.resume_from is not None:
            self.resume_from = str(Path(self.resume_from).resolve())
            if not Path(self.resume_from).exists():
                raise FileNotFoundError(f"Resume checkpoint not found: {self.resume_from}")

        valid_models = ["se", "gelan", "channel_depth", "nas_discovered",
                       "se_with_res", "gelan_with_res", "channel_depth_with_res", "nas_discovered_with_res",
                       "resnet",
                       "mobilenetv3_unet_small", "mobilenetv3_unet_large", "mobilenetv3_unet_xlarge"]
        assert self.model_type in valid_models, f"model_type must be one of {valid_models}"
        assert self.batch_size > 0, "batch_size must be > 0"
        assert 0 < self.train_val_split < 1, "train_val_split must be in (0, 1)"
        assert self.num_epochs > 0
        assert self.learning_rate > 0

        # For batch normalization, batch_size should be > 1
        if self.norm_type == "batch" and self.batch_size == 1:
            import warnings
            warnings.warn(
                "Using BatchNorm with batch_size=1 may cause issues. "
                "Consider using norm_type='instance' or increasing batch_size."
            )

    def get_experiment_dir(self) -> Path:
        """Get experiment directory path."""
        model_name = f"{self.model_type}_unet"
        return Path(self.log_dir) / self.experiment_name / model_name

    def get_checkpoint_dir(self) -> Path:
        """Get checkpoint directory path."""
        return self.get_experiment_dir() / "checkpoints"

    def get_log_file(self) -> Path:
        """Get log file path."""
        return self.get_experiment_dir() / "training.log"

    def save(self, path: Path):
        """Save configuration to JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)

    def save_yaml(self, path: Path):
        """Save configuration to YAML file."""
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML support. Install with: pip install pyyaml")

        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(asdict(self), f, indent=2, default_flow_style=False)

    @classmethod
    def load(cls, path: Path) -> "UNetTrainingConfig":
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            config_dict = json.load(f)

        # Convert lists back to tuples where needed
        if 'encoder_channels' in config_dict:
            config_dict['encoder_channels'] = tuple(config_dict['encoder_channels'])
        if 'betas' in config_dict:
            config_dict['betas'] = tuple(config_dict['betas'])
        if 'patch_size' in config_dict:
            config_dict['patch_size'] = tuple(config_dict['patch_size'])
        if 'val_patch_size' in config_dict:
            config_dict['val_patch_size'] = tuple(config_dict['val_patch_size'])
        if 'stem_kernel_size' in config_dict and config_dict['stem_kernel_size'] is not None:
            config_dict['stem_kernel_size'] = tuple(int(x) for x in config_dict['stem_kernel_size'])
        if 'stem_stride' in config_dict:
            config_dict['stem_stride'] = tuple(int(x) for x in config_dict['stem_stride'])
        if 'target_spacing' in config_dict and config_dict['target_spacing'] is not None:
            config_dict['target_spacing'] = tuple(float(x) for x in config_dict['target_spacing'])
        if 'roi_margin' in config_dict:
            config_dict['roi_margin'] = tuple(config_dict['roi_margin'])
        if 'min_roi_size' in config_dict:
            config_dict['min_roi_size'] = tuple(config_dict['min_roi_size'])

        # Ensure numeric types are properly converted (for safety)
        float_fields = ['learning_rate', 'weight_decay', 'min_lr', 'poly_power', 'sgd_momentum',
                        'plateau_factor',
                        'loss_dice_weight', 'loss_ce_weight', 'loss_dice_smooth', 'label_smoothing',
                        'train_val_split', 'sw_overlap', 'teacher_forcing_start_ratio',
                        'teacher_forcing_mid_ratio', 'teacher_forcing_end_ratio',
                        'organ_confidence_threshold', 'pos_sample_ratio']
        for field in float_fields:
            if field in config_dict and config_dict[field] is not None:
                config_dict[field] = float(config_dict[field])

        int_fields = ['num_epochs', 'batch_size', 'num_samples', 'gradient_accumulation_steps',
                      'num_res_blocks', 'num_workers', 'prefetch_factor', 'sw_batch_size',
                      'log_interval', 'val_interval', 'save_interval', 'seed', 'warmup_epochs',
                      'in_channels', 'num_classes', 'plateau_patience', 'plateau_cooldown']
        for field in int_fields:
            if field in config_dict and config_dict[field] is not None:
                config_dict[field] = int(config_dict[field])

        # Convert list of floats
        if 'aux_loss_weights' in config_dict and config_dict['aux_loss_weights'] is not None:
            config_dict['aux_loss_weights'] = [float(x) for x in config_dict['aux_loss_weights']]
        if 'class_weights' in config_dict and config_dict['class_weights'] is not None:
            config_dict['class_weights'] = [float(x) for x in config_dict['class_weights']]
        if 'bce_pos_weight' in config_dict and config_dict['bce_pos_weight'] is not None:
            config_dict['bce_pos_weight'] = [float(x) for x in config_dict['bce_pos_weight']]
        if 'crop_class_probs' in config_dict and config_dict['crop_class_probs'] is not None:
            config_dict['crop_class_probs'] = [float(x) for x in config_dict['crop_class_probs']]

        # Convert list of ints
        if 'decoder_channels' in config_dict and config_dict['decoder_channels'] is not None:
            config_dict['decoder_channels'] = [int(x) for x in config_dict['decoder_channels']]

        return cls(**config_dict)

    @classmethod
    def load_yaml(cls, path: Path) -> "UNetTrainingConfig":
        """Load configuration from YAML file."""
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required for YAML support. Install with: pip install pyyaml")

        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)

        # Convert lists back to tuples where needed
        if 'encoder_channels' in config_dict:
            config_dict['encoder_channels'] = tuple(config_dict['encoder_channels'])
        if 'betas' in config_dict:
            config_dict['betas'] = tuple(config_dict['betas'])
        if 'patch_size' in config_dict:
            config_dict['patch_size'] = tuple(config_dict['patch_size'])
        if 'val_patch_size' in config_dict:
            config_dict['val_patch_size'] = tuple(config_dict['val_patch_size'])
        if 'stem_kernel_size' in config_dict and config_dict['stem_kernel_size'] is not None:
            config_dict['stem_kernel_size'] = tuple(int(x) for x in config_dict['stem_kernel_size'])
        if 'stem_stride' in config_dict:
            config_dict['stem_stride'] = tuple(int(x) for x in config_dict['stem_stride'])
        if 'target_spacing' in config_dict and config_dict['target_spacing'] is not None:
            config_dict['target_spacing'] = tuple(float(x) for x in config_dict['target_spacing'])
        if 'roi_margin' in config_dict:
            config_dict['roi_margin'] = tuple(config_dict['roi_margin'])
        if 'min_roi_size' in config_dict:
            config_dict['min_roi_size'] = tuple(config_dict['min_roi_size'])

        # Ensure numeric types are properly converted (in case YAML parser reads them as strings)
        float_fields = ['learning_rate', 'weight_decay', 'min_lr', 'poly_power', 'sgd_momentum',
                        'plateau_factor',
                        'loss_dice_weight', 'loss_ce_weight', 'loss_dice_smooth', 'label_smoothing',
                        'train_val_split', 'sw_overlap', 'teacher_forcing_start_ratio',
                        'teacher_forcing_mid_ratio', 'teacher_forcing_end_ratio',
                        'organ_confidence_threshold', 'pos_sample_ratio']
        for field in float_fields:
            if field in config_dict and config_dict[field] is not None:
                config_dict[field] = float(config_dict[field])

        int_fields = ['num_epochs', 'batch_size', 'num_samples', 'gradient_accumulation_steps',
                      'num_res_blocks', 'num_workers', 'prefetch_factor', 'sw_batch_size',
                      'log_interval', 'val_interval', 'save_interval', 'seed', 'warmup_epochs',
                      'in_channels', 'num_classes', 'plateau_patience', 'plateau_cooldown']
        for field in int_fields:
            if field in config_dict and config_dict[field] is not None:
                config_dict[field] = int(config_dict[field])

        # Convert list of floats
        if 'aux_loss_weights' in config_dict and config_dict['aux_loss_weights'] is not None:
            config_dict['aux_loss_weights'] = [float(x) for x in config_dict['aux_loss_weights']]
        if 'class_weights' in config_dict and config_dict['class_weights'] is not None:
            config_dict['class_weights'] = [float(x) for x in config_dict['class_weights']]

        # Convert list of ints
        if 'decoder_channels' in config_dict and config_dict['decoder_channels'] is not None:
            config_dict['decoder_channels'] = [int(x) for x in config_dict['decoder_channels']]

        return cls(**config_dict)

    def print_summary(self):
        """Print configuration summary."""
        print("=" * 100)
        print(f"{'U-NET TRAINING CONFIGURATION':^100}")
        print("=" * 100)

        print(f"\nModel:")
        print(f"  Type: {self.model_type.upper()}-UNet")
        print(f"  Encoder channels: {self.encoder_channels}")
        print(f"  Normalization: {self.norm_type}")
        print(f"  Skip mode: {self.skip_mode}")
        print(f"  Stem kernel: {self.stem_kernel_size} | Stem stride: {self.stem_stride}")
        print(f"  Target spacing: {self.target_spacing}")
        if "with_res" in self.model_type or self.model_type == "resnet":
            print(f"  Residual blocks per stage: {self.num_res_blocks}")
            print(f"  Depth per stage: ~{1 + self.num_res_blocks * 2 + 1} conv layers")

        print(f"\nTraining:")
        print(f"  Epochs: {self.num_epochs}")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Patches per volume: {self.num_samples}")
        print(f"  Train/Val split: {self.train_val_split:.0%}/{1-self.train_val_split:.0%}")

        print(f"\nOptimizer ({self.optimizer.upper()}):")
        print(f"  Learning rate: {self.learning_rate}")
        print(f"  Weight decay: {self.weight_decay}")
        if self.optimizer in ["adam", "adamw"]:
            print(f"  Betas: {self.betas}")
        elif self.optimizer == "sgd":
            print(f"  Momentum: {self.sgd_momentum}")
            print(f"  Nesterov: {self.sgd_nesterov}")

        print(f"\nLR Scheduler ({self.lr_scheduler}):")
        print(f"  Warmup epochs: {self.warmup_epochs}")
        print(f"  Min LR: {self.min_lr}")
        if self.lr_scheduler == "poly":
            print(f"  Polynomial power: {self.poly_power}")
        if self.lr_scheduler == "plateau":
            print(f"  Patience: {self.plateau_patience} epochs")
            print(f"  Factor: {self.plateau_factor}")
            print(f"  Cooldown: {self.plateau_cooldown} epochs")

        print(f"\nLoss ({self.loss_type}):")
        if self.loss_type == "hybrid":
            print(f"  Dice weight: {self.loss_dice_weight}")
            print(f"  CE weight: {self.loss_ce_weight}")
        print(f"  Class weights: {self.class_weights}")
        print(f"  Ignore background in Dice: {self.loss_ignore_background}")
        print(f"  NOTE: No FLOPs regularizer (Phase 2)")

        print(f"\nData:")
        print(f"  Patch size: {self.patch_size}")
        print(f"  Augmentation: {self.use_augmentation}")

        print(f"\nValidation:")
        print(f"  Sliding window: {self.use_sliding_window_val}")
        if self.use_sliding_window_val:
            print(f"  SW batch size: {self.sw_batch_size}")
            print(f"  SW overlap: {self.sw_overlap}")

        print(f"\nHardware:")
        print(f"  Device: {self.device}")
        print(f"  Mixed precision: {self.use_amp}")
        print(f"  Num workers: {self.num_workers}")

        print(f"\nLogging:")
        print(f"  Experiment: {self.experiment_name}")
        print(f"  Log dir: {self.get_experiment_dir()}")
        print(f"  Checkpoint interval: {self.save_interval} epochs")
        print(f"  Save best only: {self.save_best_only}")

        print("=" * 100)
