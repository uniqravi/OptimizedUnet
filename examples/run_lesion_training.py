#!/usr/bin/env python
"""
Phase 2: Lesion Detection Training Script with Teacher Forcing.

Prerequisites:
    - Phase 1 organ model checkpoint

Usage:
    # With YAML config and data directory
    python examples/run_lesion_training.py --config configs/lesion_config.yaml --data_dir /path/to/data

    # With separate image and label directories (overrides data_dir)
    python examples/run_lesion_training.py \
        --config configs/lesion_config.yaml \
        --image_dir /path/to/ImagesTr \
        --label_dir /path/to/LabelsTr

    # With command-line overrides
    python examples/run_lesion_training.py \
        --config configs/lesion_config.yaml \
        --organ_ckpt /path/to/organ/best.pth \
        --p_gt 0.7 \
        --epochs 100 \
        --batch_size 2 \
        --patch_size 64 128 128

    # Override ROI settings
    python examples/run_lesion_training.py \
        --config configs/lesion_config.yaml \
        --roi_margin 16 32 32 \
        --log_dir ./my_logs

    # Default (uses default data directory if no paths specified)
    python examples/run_lesion_training.py --config configs/lesion_config.yaml
"""

import sys
from pathlib import Path

# Add src to path - works for both local and Colab environments
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
src_dir = project_root / "src"

if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

# Verify path was added correctly
if not src_dir.exists():
    raise RuntimeError(
        f"Source directory not found: {src_dir}\n"
        f"Script location: {script_dir}\n"
        f"Project root: {project_root}\n"
        "Please run this script from the examples/ directory or adjust paths."
    )

from training.config_utils import create_config_parser, load_config_from_args
from training.organ_lesion_training import LesionROITrainer
from training.organ_lesion_training.build_lesion_loaders import build_lesion_roi_loaders

TARGET_SPACING = (1.0, 1.0, 2.0)  # Target voxel spacing (Z, Y, X) in mm


def get_data_dicts(data_dir: Path = None, image_dir: Path = None, label_dir: Path = None):
    """
    Get data dictionaries for pancreas + lesion dataset.

    Args:
        data_dir: Root data directory (contains ImagesTr/, LabelsTr/, LesionLabelsTr/)
        image_dir: Direct path to image directory (overrides data_dir)
        label_dir: Direct path to organ label directory (overrides data_dir)

    Returns:
        List of data dictionaries with 'image', 'organ_label', and 'lesion_label' paths

    Note:
        For lesion training, we need both organ labels (for ROI) and lesion labels.
        LesionLabelsTr/ is expected in the same parent directory as label_dir.
    """
    # Priority: image_dir/label_dir > data_dir
    if image_dir and label_dir:
        print(f"\n✓ Using direct image and label directories:")
        print(f"  Images: {image_dir}")
        print(f"  Organ labels: {label_dir}")
        # For lesion labels, assume LesionLabelsTr is sibling to label_dir
        lesion_label_dir = label_dir.parent / "LesionLabelsTr"
    else:
        if not data_dir:
            raise ValueError("Either data_dir or both image_dir and label_dir must be provided")
        image_dir = data_dir / "ImagesTr"
        label_dir = data_dir / "LabelsTr"
        lesion_label_dir = data_dir / "LesionLabelsTr"
        print(f"\n✓ Using data directory structure:")
        print(f"  Data dir: {data_dir}")
        print(f"  Images: {image_dir}")
        print(f"  Organ labels: {label_dir}")

    print(f"  Lesion labels: {lesion_label_dir}")

    # Validate directories exist
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Organ label directory not found: {label_dir}")
    if not lesion_label_dir.exists():
        print(f"⚠ Warning: Lesion label directory not found: {lesion_label_dir}")
        print("  Will use organ labels as fallback for lesion labels")

    image_files = sorted(image_dir.glob("*_0000.mha"))

    if not image_files:
        raise ValueError(f"No image files (*_0000.mha) found in {image_dir}")

    data_dicts = []
    for img_path in image_files:
        patient_id = img_path.stem.split("_")[0]
        organ_label_path = label_dir / f"{patient_id}.mha"
        lesion_label_path = lesion_label_dir / f"{patient_id}.mha"

        if organ_label_path.exists():
            data_dicts.append({
                "image": str(img_path),
                "organ_label": str(organ_label_path),
                "lesion_label": str(lesion_label_path if lesion_label_path.exists() else organ_label_path),
            })
        else:
            print(f"⚠ Warning: Organ label not found for {patient_id}, skipping...")

    return data_dicts


def main():
    """Main training function."""

    # Parse arguments
    parser = create_config_parser("Phase 2: Lesion Detection Training")
    args = parser.parse_args()

    # Load config with overrides
    config = load_config_from_args(args)

    print("\n" + "="*80)
    print(" PHASE 2: LESION ROI DETECTION WITH TEACHER FORCING")
    print("="*80)
    print("\nObjective: Train lesion model on organ ROI crops")
    print("Method: Teacher forcing - gradual GT → predicted ROI transition")
    print("="*80)

    # Print configuration
    config.print_summary()

    # Validate organ checkpoint
    organ_checkpoint = Path(config.organ_model_checkpoint)
    if not organ_checkpoint.exists():
        raise FileNotFoundError(
            f"Organ checkpoint not found: {organ_checkpoint}\n"
            "Use --organ_ckpt to specify the correct path."
        )

    # Load organ model using LesionROITrainer's static method
    organ_model = LesionROITrainer.load_organ_model(
        checkpoint_path=organ_checkpoint,
        model_type=config.model_type,
        in_channels=config.in_channels,
        encoder_channels=config.encoder_channels,
        norm_type=config.norm_type,
        device=config.device,
    )

    print("\n" + "="*80)
    print(" PREPARING DATA")
    print("="*80)

    # Determine data paths (priority: image_dir/label_dir > data_dir > default)
    data_dir = None
    image_dir = None
    label_dir = None

    if args.image_dir and args.label_dir:
        # Use separate image and label directories
        image_dir = Path(args.image_dir)
        label_dir = Path(args.label_dir)
    elif args.data_dir:
        # Use data directory with standard structure
        data_dir = Path(args.data_dir)
    else:
        # Use default data directory
        data_dir = Path("/Users/ravi/Downloads/PANTHER_Task2")

    # Get data dictionaries
    data_dicts = get_data_dicts(data_dir=data_dir, image_dir=image_dir, label_dir=label_dir)
    print(f"\nTotal cases: {len(data_dicts)}")

    # Split train/val
    split_idx = int(len(data_dicts) * config.train_val_split)
    train_dicts = data_dicts[:split_idx]
    val_dicts = data_dicts[split_idx:]

    print(f"Training cases: {len(train_dicts)}")
    print(f"Validation cases: {len(val_dicts)}")

    print("\nCreating MONAI-style lesion ROI pipeline...")
    print("Stage 1: Full volume loading & geometry standardization (cached)")
    print("Stage 2: Teacher forcing + ROI extraction + patch sampling (per-iteration)")

    # Create data loaders with new MONAI pipeline
    train_loader, val_loader_full = build_lesion_roi_loaders(
        train_files=train_dicts,
        val_files=val_dicts,
        organ_model=organ_model,
        batch_size=config.batch_size,
        num_workers=0,  # Set to 0 to avoid CUDA-in-fork issues
        pixdim=TARGET_SPACING,
        patch_size=config.patch_size,
        train_num_samples=config.num_samples,
        val_num_samples=config.num_samples,
        teacher_forcing_ratio_train=config.teacher_forcing_start_ratio,
        teacher_forcing_ratio_val=config.teacher_forcing_start_ratio,
        roi_margin=config.roi_margin,
        min_roi_size=config.min_roi_size,
        device=config.device,
        use_aug=config.use_augmentation,
        cache_rate=0.2,  # Cache 20% of data
    )

    # For compatibility with trainer, create val_loader_patches (same as val_loader_full)
    val_loader_patches = val_loader_full

    print("✓ Data preparation complete")
    print(f"  Train loader: {len(train_loader)} batches")
    print(f"  Val loader: {len(val_loader_full)} batches\n")

    # Create trainer
    print("="*80)
    print(" CREATING LESION ROI TRAINER")
    print("="*80 + "\n")

    trainer = LesionROITrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader_full,
        val_loader_patches=val_loader_patches,
    )

    # Train
    print("\n" + "="*80)
    print(" STARTING TRAINING")
    print("="*80)
    print(f"\nTeacher Forcing Schedule ({config.teacher_forcing_mode} mode):")
    print(f"  Start ratio: {config.teacher_forcing_start_ratio:.0%} GT ROIs")
    print(f"  Mid ratio: {config.teacher_forcing_mid_ratio:.0%} GT ROIs")
    print(f"  End ratio: {config.teacher_forcing_end_ratio:.0%} GT ROIs")
    print("="*80 + "\n")

    trainer.train()

    # Summary
    print("\n" + "="*80)
    print(" PHASE 2 TRAINING COMPLETE")
    print("="*80)
    print(f"\nLesion Model Performance:")
    print(f"  Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
    print(f"\nInference Pipeline:")
    print(f"  1. Organ model → ROI detection")
    print(f"  2. Extract ROI with margin {config.roi_margin}")
    print(f"  3. Lesion model → prediction on ROI")
    print(f"  4. Map back to full volume")
    print(f"\nModels saved:")
    print(f"  Organ: {config.organ_model_checkpoint}")
    print(f"  Lesion: {config.get_checkpoint_dir() / 'best.pth'}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
