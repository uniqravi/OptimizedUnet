#!/usr/bin/env python
"""
UW-Madison GI Tract Segmentation Training Script.

Prerequisites:
    # Prepare data (one-time — decodes RLE labels, builds data_dicts.json):
    python -m preprocessing.uw_madison_preprocessing \
        --data_dir /path/to/uw-madison-gi-tract-image-segmentation \
        --output_dir /path/to/uw_madison_prepared

Usage:
    # Train with config
    python examples/run_uw_madison_training.py \
        --config configs/uw_madison_gi_tract.yaml \
        --data_dir /path/to/uw_madison_prepared

    # With overrides
    python examples/run_uw_madison_training.py \
        --config configs/uw_madison_gi_tract.yaml \
        --data_dir /path/to/uw_madison_prepared \
        --num_epochs 100 --batch_size 1 --use_augmentation false
"""

import json
import sys
from pathlib import Path

# Add src to path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
src_dir = project_root / "src"

if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

if not src_dir.exists():
    raise RuntimeError(
        f"Source directory not found: {src_dir}\n"
        f"Script location: {script_dir}\n"
        f"Project root: {project_root}\n"
        "Please run this script from the examples/ directory or adjust paths."
    )

from torch.utils.data import DataLoader
from monai.data import CacheDataset, list_data_collate

from training.config_utils import create_config_parser, load_config_from_args
from training.organ_lesion_training.organ_trainer import create_organ_trainer
from preprocessing.uw_madison_transforms import (
    get_uw_training_transforms,
    get_uw_validation_transforms,
)

from torch.utils.data import DataLoader
from monai.data import list_data_collate


def build_dataloaders(train_ds, val_ds_full, config):
    """
    DataLoader settings for smooth run:
    - num_workers > 0 enables multiprocessing data loading
    - persistent_workers keeps workers alive across epochs (reduces epoch boundary stall)
    - prefetch_factor preloads batches per worker (reduces GPU idle)
    - pin_memory speeds up host->GPU transfer
    """
    # -------------------- TRAIN LOADER --------------------
    train_loader_kwargs = {}
    if config.num_workers and config.num_workers > 0:
        train_loader_kwargs["persistent_workers"] = True
        # prefetch_factor is only valid when num_workers > 0
        train_loader_kwargs["prefetch_factor"] = int(getattr(config, "prefetch_factor", 2))

    train_loader = DataLoader(
        train_ds,
        batch_size=int(config.batch_size),
        shuffle=True,
        num_workers=int(config.num_workers),
        collate_fn=list_data_collate,
        pin_memory=bool(getattr(config, "pin_memory", True)),
        drop_last=True,   # better GPU utilization; remove if you want every sample
        **train_loader_kwargs,
    )

    # -------------------- VAL LOADER --------------------
    # val is lighter; using half workers avoids CPU overload
    val_workers = max(0, int(config.num_workers) // 2)

    val_loader_kwargs = {}
    if val_workers > 0:
        val_loader_kwargs["persistent_workers"] = True
        val_loader_kwargs["prefetch_factor"] = int(getattr(config, "prefetch_factor", 2))

    val_loader_full = DataLoader(
        val_ds_full,
        batch_size=1,
        shuffle=False,
        num_workers=val_workers,
        collate_fn=list_data_collate,  # safe even if val returns list samples
        pin_memory=bool(getattr(config, "pin_memory", True)),
        drop_last=False,
        **val_loader_kwargs,
    )
    return train_loader, val_loader_full

def load_data_dicts(data_dir: Path):
    """Load data_dicts.json produced by uw_madison_preprocessing.py.

    Args:
        data_dir: Directory containing data_dicts.json (output of preprocessing).

    Returns:
        List of data dictionaries with 'image' (list of PNG paths) and 'label' (.npy path).
    """
    dicts_path = data_dir / "data_dicts.json"

    if not dicts_path.exists():
        raise FileNotFoundError(
            f"data_dicts.json not found in {data_dir}\n"
            f"Run preprocessing first:\n"
            f"  python -m preprocessing.uw_madison_preprocessing \\\n"
            f"    --data_dir /path/to/uw-madison-gi-tract-image-segmentation \\\n"
            f"    --output_dir {data_dir}"
        )

    with open(dicts_path) as f:
        data_dicts = json.load(f)

    print(f"\nLoaded {len(data_dicts)} volumes from {dicts_path}")
    # Show sample
    sample = data_dicts[0]
    print(f"  Sample image: {len(sample['image'])} PNG slices")
    print(f"  Sample label: {sample['label']}")

    return data_dicts


def main():
    """Main training function."""

    # Parse arguments
    parser = create_config_parser("UW-Madison GI Tract Segmentation Training")
    args = parser.parse_args()

    # Load config with overrides
    config = load_config_from_args(args)

    print("\n" + "=" * 80)
    print(" UW-MADISON GI TRACT SEGMENTATION TRAINING")
    print("=" * 80)
    print("\nClasses: background(0), large_bowel(1), small_bowel(2), stomach(3)")
    print(f"num_classes: {config.num_classes}")
    print("=" * 80)

    config.print_summary()

    print("\n" + "=" * 80)
    print(" PREPARING DATA")
    print("=" * 80)

    if not args.data_dir:
        raise ValueError(
            "Must provide --data_dir pointing to prepared data directory.\n"
            "Run preprocessing first:\n"
            "  python -m preprocessing.uw_madison_preprocessing \\\n"
            "    --data_dir /path/to/uw-madison-gi-tract-image-segmentation \\\n"
            "    --output_dir /path/to/uw_madison_prepared"
        )

    data_dir = Path(args.data_dir)
    data_dicts = load_data_dicts(data_dir)

    # Split train/val
    split_idx = int(len(data_dicts) * config.train_val_split)
    train_dicts = data_dicts[:split_idx]
    val_dicts = data_dicts[split_idx:]

    print(f"Training cases: {len(train_dicts)}")
    print(f"Validation cases: {len(val_dicts)}")

    # Transformations
    train_transforms = get_uw_training_transforms(
        patch_size=config.patch_size,
        num_sample=config.num_samples,
        enable_augmentation=config.use_augmentation,
        augmentation_preset=getattr(config, 'augmentation_preset', 'light'),
        pos_sample_ratio=0.85,  # 85% FG / 15% BG crop centers (not config.pos_sample_ratio which is Phase 2 lesion ratio)
        class_balanced=getattr(config, 'class_balanced_crop', False),
        crop_class_probs=getattr(config, 'crop_class_probs', None),
    )

    val_full_transforms = get_uw_validation_transforms(
        patch_size=config.val_patch_size,
        enable_crop=False,
    )

    # Create datasets
    print("\nCreating datasets...")
    train_ds = CacheDataset(
        data=train_dicts,
        transform=train_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    val_ds_full = CacheDataset(
        data=val_dicts,
        transform=val_full_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    # Create data loaders
    train_loader, val_loader_full = build_dataloaders(train_ds, val_ds_full, config)

    print("Data preparation complete\n")

    # Create trainer
    print("=" * 80)
    print(" CREATING TRAINER")
    print("=" * 80 + "\n")

    trainer = create_organ_trainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader_full,
    )

    # Train
    print("\n" + "=" * 80)
    print(" STARTING TRAINING")
    print("=" * 80 + "\n")

    trainer.train()

    # Summary
    print("\n" + "=" * 80)
    print(" TRAINING COMPLETE")
    print("=" * 80)
    print(f"\nGI Tract Model Performance:")
    print(f"  Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
    print(f"\nModel saved to: {config.get_checkpoint_dir() / 'best.pth'}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
