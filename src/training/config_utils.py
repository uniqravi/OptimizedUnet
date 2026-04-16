"""
Utilities for loading and managing training configurations.

Supports loading from YAML files with command-line argument overrides.
"""

import argparse
from pathlib import Path
from typing import Dict, Any

from training.unet_training.config import UNetTrainingConfig


def create_config_parser(description: str = "Training Script") -> argparse.ArgumentParser:
    """
    Create argument parser with common config options.

    Args:
        description: Description for the parser

    Returns:
        ArgumentParser with common arguments
    """
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file"
    )

    # Data
    parser.add_argument(
        "--data_dir",
        type=str,
        help="Path to dataset directory"
    )

    # Image Dir
    parser.add_argument(
        "--image_dir",
        type=str,
        help="Path to image directory (e.g., ImagesTr). Use with --label_dir. Overrides --data_dir."
    )

    # label Dir
    parser.add_argument(
        "--label_dir",
        type=str,
        help="Path to label directory (e.g., LabelsTr). Use with --image_dir. Overrides --data_dir."
    )

    # Model
    parser.add_argument(
        "--model_type",
        type=str,
        choices=[
            "se", "gelan", "channel_depth", "nas_discovered",  # V1 models
            "se_with_res", "gelan_with_res", "channel_depth_with_res", "nas_discovered_with_res",  # V2 WithRes models
            "resnet",  # Pure ResNet baseline
            "mobilenetv3_unet_small", "mobilenetv3_unet_large", "mobilenetv3_unet_xlarge"  # MobileNetV3-UNet variants
        ],
        help="Model architecture type"
    )
    parser.add_argument(
        "--encoder_channels",
        type=int,
        nargs="+",
        help="Encoder channels (e.g., 64 128 256 512)"
    )
    parser.add_argument(
        "--num_res_blocks",
        type=int,
        help="Number of residual blocks per stage (WithRes models and ResNet)"
    )
    parser.add_argument(
        "--skip_mode",
        type=str,
        choices=["fusion", "concat", "bifpn", "spatial_gate", "add"],
        help="Skip connection mode: fusion (adaptive), concat, bifpn, spatial_gate, add"
    )

    # Loss mode
    parser.add_argument(
        "--multi_label",
        type=lambda x: x.lower() in ['true', '1', 'yes'],
        help="Multi-label sigmoid mode for overlapping classes (true/false)"
    )

    # Training
    parser.add_argument(
        "--epochs",
        type=int,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        help="Training batch size"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        help="Number of patches per volume"
    )
    parser.add_argument(
        "--learning_rate",
        "--lr",
        type=float,
        help="Initial learning rate"
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        help="Weight decay (L2 regularization)"
    )

    # Optimizer
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["adamw", "sgd", "adam"],
        help="Optimizer type"
    )
    parser.add_argument(
        "--sgd_momentum",
        type=float,
        help="Momentum for SGD optimizer"
    )
    parser.add_argument(
        "--sgd_nesterov",
        action="store_true",
        default=None,
        help="Enable Nesterov momentum for SGD"
    )
    parser.add_argument(
        "--no_sgd_nesterov",
        action="store_false",
        dest="sgd_nesterov",
        help="Disable Nesterov momentum for SGD"
    )

    # Learning Rate Scheduler
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        choices=["cosine", "poly", "step", "plateau", "none"],
        help="Learning rate scheduler type"
    )
    parser.add_argument(
        "--poly_power",
        type=float,
        help="Power for polynomial learning rate decay"
    )
    # ReduceLROnPlateau parameters
    parser.add_argument(
        "--plateau_patience",
        type=int,
        help="Epochs with no improvement before reducing LR (default: 25)"
    )
    parser.add_argument(
        "--plateau_factor",
        type=float,
        help="Multiply LR by this factor on plateau (default: 0.5)"
    )
    parser.add_argument(
        "--plateau_cooldown",
        type=int,
        help="Epochs to wait after LR reduction before next check (default: 10)"
    )

    parser.add_argument(
        "--lr_manual_override",
        action="store_true",
        default=None,
        help="Reset LR to learning_rate when resuming (one-time override)"
    )
    parser.add_argument(
        "--no_lr_manual_override",
        action="store_false",
        dest="lr_manual_override",
        help="Don't reset LR when resuming (use checkpoint LR)"
    )

    # Data augmentation
    parser.add_argument(
        "--use_augmentation",
        type=lambda x: x.lower() in ['true', '1', 'yes'],
        help="Enable/disable data augmentation (true/false)"
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        nargs=3,
        metavar=("D", "H", "W"),
        help="Patch size (depth height width)"
    )

    # Logging
    parser.add_argument(
        "--log_dir",
        type=str,
        help="Logging directory"
    )
    parser.add_argument(
        "--experiment_name",
        type=str,
        help="Experiment name"
    )

    # Hardware
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        help="Device to use for training"
    )
    parser.add_argument(
        "--use_amp",
        action="store_true",
        default=None,
        help="Use automatic mixed precision"
    )
    parser.add_argument(
        "--no_amp",
        action="store_false",
        dest="use_amp",
        help="Disable automatic mixed precision"
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed"
    )

    # Phase 2 specific (lesion training)
    parser.add_argument(
        "--organ_ckpt",
        "--organ_model_checkpoint",
        type=str,
        dest="organ_model_checkpoint",
        help="Path to organ model checkpoint (Phase 2 only)"
    )
    parser.add_argument(
        "--p_gt",
        "--teacher_forcing_start_ratio",
        type=float,
        dest="teacher_forcing_start_ratio",
        help="Initial teacher forcing ratio (Phase 2 only)"
    )
    parser.add_argument(
        "--roi_margin",
        type=int,
        nargs=3,
        metavar=("D", "H", "W"),
        help="ROI margin in voxels (Phase 2 only)"
    )

    parser.add_argument(
        "--resume_from",
        type=str,
        help="Resume From"
    )
    parser.add_argument(
        "--epoch_fresh_start",
        type=lambda x: x.lower() in ['true', '1', 'yes'],
        help="Reset epoch to 0 when resuming from checkpoint (true/false)"
    )

    # Deep Supervision parameters
    parser.add_argument(
        "--use_deep_supervision",
        type=lambda x: x.lower() in ['true', '1', 'yes'],
        help="Enable deep supervision training (true/false)"
    )
    parser.add_argument(
        "--pretrained_checkpoint",
        type=str,
        help="Path to pretrained checkpoint (for deep supervision)"
    )
    parser.add_argument(
        "--decoder_channels",
        type=int,
        nargs="+",
        help="Decoder output channels for auxiliary heads (auto-detects stages, e.g., 256 128 64)"
    )
    parser.add_argument(
        "--aux_loss_weights",
        type=float,
        nargs="+",
        help="Loss weights for auxiliary heads (e.g., 0.3 0.5 0.7)"
    )
    parser.add_argument(
        "--freeze_base_model",
        type=lambda x: x.lower() in ['true', '1', 'yes'],
        help="Freeze base model during deep supervision (true/false)"
    )

    # WandB Integration
    parser.add_argument(
        "--use_wandb",
        type=lambda x: x.lower() in ['true', '1', 'yes'],
        help="Enable WandB logging (true/false)"
    )
    parser.add_argument(
        "--wandb_project",
        type=str,
        help="WandB project name"
    )
    parser.add_argument(
        "--wandb_entity",
        type=str,
        help="WandB entity (username or team)"
    )
    parser.add_argument(
        "--wandb_run_name",
        type=str,
        help="WandB run name (auto-generated if not specified)"
    )
    parser.add_argument(
        "--wandb_tags",
        type=str,
        nargs="+",
        help="WandB tags for the run (e.g., organ phase1 experiment1)"
    )
    parser.add_argument(
        "--wandb_notes",
        type=str,
        help="WandB notes for the run"
    )
    parser.add_argument(
        "--wandb_resume",
        type=str,
        help="WandB resume mode: 'allow', 'must', 'never', or run_id"
    )
    parser.add_argument(
        "--wandb_log_images",
        type=lambda x: x.lower() in ['true', '1', 'yes'],
        help="Enable WandB image logging (true/false)"
    )
    parser.add_argument(
        "--wandb_log_images_interval",
        type=int,
        help="Log images every N epochs"
    )
    parser.add_argument(
        "--wandb_max_images",
        type=int,
        help="Max volumes to log per epoch"
    )
    parser.add_argument(
        "--wandb_num_slices",
        type=int,
        help="Slices to sample from each volume"
    )

    # Local Visualization (saves PNG files locally)
    parser.add_argument(
        "--save_local_visualizations",
        type=lambda x: x.lower() in ['true', '1', 'yes'],
        help="Save prediction visualizations locally (true/false)"
    )
    parser.add_argument(
        "--local_viz_interval",
        type=int,
        help="Save visualizations every N epochs"
    )
    parser.add_argument(
        "--local_viz_max_samples",
        type=int,
        help="Max volumes to visualize"
    )
    parser.add_argument(
        "--local_viz_num_slices",
        type=int,
        help="Slices per volume for visualization"
    )

    return parser


def load_config_from_args(
    args: argparse.Namespace,
    config_class: type = UNetTrainingConfig
) -> UNetTrainingConfig:
    """
    Load configuration from YAML file and apply command-line overrides.

    Args:
        args: Parsed command-line arguments
        config_class: Configuration class to use (default: UNetTrainingConfig)

    Returns:
        Configuration instance with overrides applied

    Example:
        >>> parser = create_config_parser("Phase 1 Training")
        >>> args = parser.parse_args()
        >>> config = load_config_from_args(args)
    """
    # Load from YAML if provided
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        print(f"\n{'='*80}")
        print(f" Loading config from: {config_path}")
        print(f"{'='*80}")
        config = config_class.load_yaml(config_path)
    else:
        print(f"\n{'='*80}")
        print(" No config file provided, using defaults")
        print(f"{'='*80}")
        config = config_class()

    # Apply command-line overrides
    overrides = apply_arg_overrides(config, args)

    if overrides:
        print(f"\nCommand-line overrides applied:")
        for key, value in overrides.items():
            print(f"  • {key} = {value}")

    return config


def apply_arg_overrides(
    config: UNetTrainingConfig,
    args: argparse.Namespace
) -> Dict[str, Any]:
    """
    Apply command-line argument overrides to config.

    Args:
        config: Configuration instance to modify
        args: Parsed command-line arguments

    Returns:
        Dictionary of applied overrides
    """
    overrides = {}

    # Model parameters
    if hasattr(args, 'model_type') and args.model_type is not None:
        config.model_type = args.model_type
        overrides['model_type'] = args.model_type

    if hasattr(args, 'encoder_channels') and args.encoder_channels is not None:
        config.encoder_channels = tuple(args.encoder_channels)
        overrides['encoder_channels'] = config.encoder_channels

    if hasattr(args, 'num_res_blocks') and args.num_res_blocks is not None:
        config.num_res_blocks = args.num_res_blocks
        overrides['num_res_blocks'] = args.num_res_blocks

    if hasattr(args, 'skip_mode') and args.skip_mode is not None:
        config.skip_mode = args.skip_mode
        overrides['skip_mode'] = args.skip_mode

    # Training parameters
    if hasattr(args, 'epochs') and args.epochs is not None:
        config.num_epochs = args.epochs
        overrides['num_epochs'] = args.epochs

    if hasattr(args, 'batch_size') and args.batch_size is not None:
        config.batch_size = args.batch_size
        overrides['batch_size'] = args.batch_size

    if hasattr(args, 'num_samples') and args.num_samples is not None:
        config.num_samples = args.num_samples
        overrides['num_samples'] = args.num_samples

    if hasattr(args, 'learning_rate') and args.learning_rate is not None:
        config.learning_rate = args.learning_rate
        overrides['learning_rate'] = args.learning_rate

    if hasattr(args, 'weight_decay') and args.weight_decay is not None:
        config.weight_decay = args.weight_decay
        overrides['weight_decay'] = args.weight_decay

    # Optimizer parameters
    if hasattr(args, 'optimizer') and args.optimizer is not None:
        config.optimizer = args.optimizer
        overrides['optimizer'] = args.optimizer

    if hasattr(args, 'sgd_momentum') and args.sgd_momentum is not None:
        config.sgd_momentum = args.sgd_momentum
        overrides['sgd_momentum'] = args.sgd_momentum

    if hasattr(args, 'sgd_nesterov') and args.sgd_nesterov is not None:
        config.sgd_nesterov = args.sgd_nesterov
        overrides['sgd_nesterov'] = args.sgd_nesterov

    # Scheduler parameters
    if hasattr(args, 'lr_scheduler') and args.lr_scheduler is not None:
        config.lr_scheduler = args.lr_scheduler
        overrides['lr_scheduler'] = args.lr_scheduler

    if hasattr(args, 'poly_power') and args.poly_power is not None:
        config.poly_power = args.poly_power
        overrides['poly_power'] = args.poly_power

    if hasattr(args, 'plateau_patience') and args.plateau_patience is not None:
        config.plateau_patience = args.plateau_patience
        overrides['plateau_patience'] = args.plateau_patience

    if hasattr(args, 'plateau_factor') and args.plateau_factor is not None:
        config.plateau_factor = args.plateau_factor
        overrides['plateau_factor'] = args.plateau_factor

    if hasattr(args, 'plateau_cooldown') and args.plateau_cooldown is not None:
        config.plateau_cooldown = args.plateau_cooldown
        overrides['plateau_cooldown'] = args.plateau_cooldown

    if hasattr(args, 'lr_manual_override') and args.lr_manual_override is not None:
        config.lr_manual_override = args.lr_manual_override
        overrides['lr_manual_override'] = args.lr_manual_override

    # Data parameters
    if hasattr(args, 'patch_size') and args.patch_size is not None:
        config.patch_size = tuple(args.patch_size)
        config.val_patch_size = tuple(args.patch_size)
        overrides['patch_size'] = config.patch_size

    # Logging parameters
    if hasattr(args, 'log_dir') and args.log_dir is not None:
        config.log_dir = args.log_dir
        overrides['log_dir'] = args.log_dir

    if hasattr(args, 'experiment_name') and args.experiment_name is not None:
        config.experiment_name = args.experiment_name
        overrides['experiment_name'] = args.experiment_name

    # Hardware parameters
    if hasattr(args, 'device') and args.device is not None:
        config.device = args.device
        overrides['device'] = args.device

    if hasattr(args, 'use_amp') and args.use_amp is not None:
        config.use_amp = args.use_amp
        overrides['use_amp'] = args.use_amp

    if hasattr(args, 'seed') and args.seed is not None:
        config.seed = args.seed
        overrides['seed'] = args.seed

    # Phase 2 specific (lesion training)
    if hasattr(args, 'organ_model_checkpoint') and args.organ_model_checkpoint is not None:
        config.organ_model_checkpoint = args.organ_model_checkpoint
        overrides['organ_model_checkpoint'] = args.organ_model_checkpoint

    if hasattr(args, 'teacher_forcing_start_ratio') and args.teacher_forcing_start_ratio is not None:
        config.teacher_forcing_start_ratio = args.teacher_forcing_start_ratio
        overrides['teacher_forcing_start_ratio'] = args.teacher_forcing_start_ratio

    if hasattr(args, 'roi_margin') and args.roi_margin is not None:
        config.roi_margin = tuple(args.roi_margin)
        overrides['roi_margin'] = config.roi_margin

    if hasattr(args, 'resume_from') and args.resume_from is not None:
        config.resume_from = args.resume_from
        overrides['resume_from'] = config.resume_from

    if hasattr(args, 'epoch_fresh_start') and args.epoch_fresh_start is not None:
        config.epoch_fresh_start = args.epoch_fresh_start
        overrides['epoch_fresh_start'] = args.epoch_fresh_start

    # Deep Supervision parameters
    if hasattr(args, 'use_augmentation') and args.use_augmentation is not None:
        config.use_augmentation = args.use_augmentation
        overrides['use_augmentation'] = args.use_augmentation

    if hasattr(args, 'use_deep_supervision') and args.use_deep_supervision is not None:
        config.use_deep_supervision = args.use_deep_supervision
        overrides['use_deep_supervision'] = args.use_deep_supervision

    if hasattr(args, 'pretrained_checkpoint') and args.pretrained_checkpoint is not None:
        config.pretrained_checkpoint = args.pretrained_checkpoint
        overrides['pretrained_checkpoint'] = args.pretrained_checkpoint

    if hasattr(args, 'decoder_channels') and args.decoder_channels is not None:
        config.decoder_channels = args.decoder_channels
        overrides['decoder_channels'] = args.decoder_channels

    if hasattr(args, 'aux_loss_weights') and args.aux_loss_weights is not None:
        config.aux_loss_weights = args.aux_loss_weights
        overrides['aux_loss_weights'] = args.aux_loss_weights

    if hasattr(args, 'freeze_base_model') and args.freeze_base_model is not None:
        config.freeze_base_model = args.freeze_base_model
        overrides['freeze_base_model'] = args.freeze_base_model

    # WandB parameters
    if hasattr(args, 'use_wandb') and args.use_wandb is not None:
        config.use_wandb = args.use_wandb
        overrides['use_wandb'] = args.use_wandb

    if hasattr(args, 'wandb_project') and args.wandb_project is not None:
        config.wandb_project = args.wandb_project
        overrides['wandb_project'] = args.wandb_project

    if hasattr(args, 'wandb_entity') and args.wandb_entity is not None:
        config.wandb_entity = args.wandb_entity
        overrides['wandb_entity'] = args.wandb_entity

    if hasattr(args, 'wandb_run_name') and args.wandb_run_name is not None:
        config.wandb_run_name = args.wandb_run_name
        overrides['wandb_run_name'] = args.wandb_run_name

    if hasattr(args, 'wandb_tags') and args.wandb_tags is not None:
        config.wandb_tags = args.wandb_tags
        overrides['wandb_tags'] = args.wandb_tags

    if hasattr(args, 'wandb_notes') and args.wandb_notes is not None:
        config.wandb_notes = args.wandb_notes
        overrides['wandb_notes'] = args.wandb_notes

    if hasattr(args, 'wandb_resume') and args.wandb_resume is not None:
        config.wandb_resume = args.wandb_resume
        overrides['wandb_resume'] = args.wandb_resume

    if hasattr(args, 'wandb_log_images') and args.wandb_log_images is not None:
        config.wandb_log_images = args.wandb_log_images
        overrides['wandb_log_images'] = args.wandb_log_images

    if hasattr(args, 'wandb_log_images_interval') and args.wandb_log_images_interval is not None:
        config.wandb_log_images_interval = args.wandb_log_images_interval
        overrides['wandb_log_images_interval'] = args.wandb_log_images_interval

    if hasattr(args, 'wandb_max_images') and args.wandb_max_images is not None:
        config.wandb_max_images = args.wandb_max_images
        overrides['wandb_max_images'] = args.wandb_max_images

    if hasattr(args, 'wandb_num_slices') and args.wandb_num_slices is not None:
        config.wandb_num_slices = args.wandb_num_slices
        overrides['wandb_num_slices'] = args.wandb_num_slices

    # Local visualization parameters
    if hasattr(args, 'save_local_visualizations') and args.save_local_visualizations is not None:
        config.save_local_visualizations = args.save_local_visualizations
        overrides['save_local_visualizations'] = args.save_local_visualizations

    if hasattr(args, 'local_viz_interval') and args.local_viz_interval is not None:
        config.local_viz_interval = args.local_viz_interval
        overrides['local_viz_interval'] = args.local_viz_interval

    if hasattr(args, 'local_viz_max_samples') and args.local_viz_max_samples is not None:
        config.local_viz_max_samples = args.local_viz_max_samples
        overrides['local_viz_max_samples'] = args.local_viz_max_samples

    if hasattr(args, 'local_viz_num_slices') and args.local_viz_num_slices is not None:
        config.local_viz_num_slices = args.local_viz_num_slices
        overrides['local_viz_num_slices'] = args.local_viz_num_slices

    return overrides


def save_config_to_yaml(config: UNetTrainingConfig, save_path: Path) -> None:
    """
    Save configuration to YAML file.

    Args:
        config: Configuration instance
        save_path: Path to save YAML file

    Example:
        >>> config = UNetTrainingConfig()
        >>> save_config_to_yaml(config, Path("my_config.yaml"))
    """
    config.save_yaml(save_path)
    print(f"\nConfiguration saved to: {save_path}")
