#!/usr/bin/env python
"""
Test script to verify if num_samples is working correctly in the data pipeline.

Expected behavior with num_samples=4:
- 40 training volumes should yield ~160 patches per epoch
- With batch_size=2, should see ~80 steps per epoch
- Batch shape should be (batch_size * num_samples, C, D, H, W) if working correctly
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch
from torch.utils.data import DataLoader
from monai.data import CacheDataset, list_data_collate, decollate_batch

from training.unet_training.config import UNetTrainingConfig
from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations
)

TARGET_SPACING = (1.0, 1.0, 2.0)


def get_data_dicts(data_dir: Path):
    """Get data dictionaries for pancreas dataset."""
    image_dir = data_dir / "ImagesTr"
    label_dir = data_dir / "LabelsTr"

    image_files = sorted(image_dir.glob("*_0000.mha"))

    data_dicts = []
    for img_path in image_files:
        patient_id = img_path.stem.split("_")[0]
        label_path = label_dir / f"{patient_id}.mha"

        if label_path.exists():
            data_dicts.append({
                "image": str(img_path),
                "label": str(label_path),
            })

    return data_dicts


def test_num_samples():
    """Test if num_samples parameter is working."""

    print("\n" + "="*100)
    print("TESTING NUM_SAMPLES PARAMETER")
    print("="*100)

    # Configuration
    config = UNetTrainingConfig()
    data_dir = Path("/Users/ravi/Downloads/PANTHER_Task2")

    print(f"\nConfiguration:")
    print(f"  num_samples: {config.num_samples}")
    print(f"  batch_size: {config.batch_size}")
    print(f"  patch_size: {config.patch_size}")

    # Get data
    data_dicts = get_data_dicts(data_dir)
    split_idx = int(len(data_dicts) * config.train_val_split)
    train_dicts = data_dicts[:split_idx]

    print(f"\nData:")
    print(f"  Total cases: {len(data_dicts)}")
    print(f"  Training cases: {len(train_dicts)}")

    # Expected calculations
    expected_patches = len(train_dicts) * config.num_samples
    expected_steps = expected_patches // config.batch_size

    print(f"\nExpected behavior:")
    print(f"  Patches per epoch: {len(train_dicts)} volumes × {config.num_samples} samples = {expected_patches} patches")
    print(f"  Steps per epoch: {expected_patches} patches ÷ {config.batch_size} batch_size = {expected_steps} steps")

    # Create transforms
    print(f"\nCreating transforms...")
    train_transforms = get_complete_training_transformations(
        patch_size=config.patch_size,
        target_spacing=TARGET_SPACING,
        num_sample=config.num_samples,
        label=2,
    )

    # Create dataset
    print(f"Creating CacheDataset...")
    train_ds = CacheDataset(
        data=train_dicts,
        transform=train_transforms,
        cache_rate=1.0,
        num_workers=config.num_workers,
    )

    print(f"\nDataset created:")
    print(f"  Dataset length: {len(train_ds)}")
    print(f"  Expected if num_samples works: {expected_patches}")
    print(f"  Expected if num_samples DOESN'T work: {len(train_dicts)}")

    # Create dataloader
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=list_data_collate,
        pin_memory=False,
    )

    print(f"\n" + "="*100)
    print("TESTING FIRST BATCH")
    print("="*100)

    # Get first batch
    print(f"\nFetching first batch...")
    batch = next(iter(train_loader))

    print(f"\nBatch shapes:")
    print(f"  image shape: {batch['image'].shape}")
    print(f"  label shape: {batch['label'].shape}")

    # Analyze results
    actual_batch_size = batch['image'].shape[0]

    print(f"\n" + "="*100)
    print("DIAGNOSIS")
    print("="*100)

    print(f"\nActual batch size: {actual_batch_size}")
    print(f"Expected batch size: {config.batch_size}")

    if actual_batch_size == config.batch_size:
        print(f"\n❌ PROBLEM CONFIRMED: num_samples is NOT working!")
        print(f"   - Batch size is {actual_batch_size} (should be {config.batch_size})")
        print(f"   - Dataset length is {len(train_ds)} (should be ~{expected_patches})")
        print(f"   - num_samples multiplication is NOT happening")
        print(f"\n   Root cause: CacheDataset is caching the patching transform")
        print(f"   Solution: Need to separate caching from patching")

    elif actual_batch_size == config.batch_size * config.num_samples:
        print(f"\n✓ SUCCESS: num_samples IS working!")
        print(f"   - Batch size is {actual_batch_size} = {config.batch_size} × {config.num_samples}")
        print(f"   - Each volume generates {config.num_samples} patches")
        print(f"   - Total patches per epoch: ~{len(train_loader) * actual_batch_size}")

    else:
        print(f"\n⚠ UNEXPECTED: Batch size is {actual_batch_size}")
        print(f"   Expected either {config.batch_size} (not working) or {config.batch_size * config.num_samples} (working)")

    # Count actual iterations
    print(f"\n" + "="*100)
    print("COUNTING ACTUAL ITERATIONS")
    print("="*100)

    print(f"\nCounting batches in one epoch...")
    step_count = 0
    for batch in train_loader:
        step_count += 1
        if step_count <= 3:
            print(f"  Step {step_count}: image shape = {batch['image'].shape}")

    print(f"\nActual steps per epoch: {step_count}")
    print(f"Expected steps per epoch: {expected_steps}")

    if step_count < expected_steps // 2:
        print(f"\n❌ CONFIRMED: Only getting ~{step_count} steps instead of ~{expected_steps}")
        print(f"   Impact: Training on only {step_count / expected_steps * 100:.1f}% of intended data per epoch")
        print(f"   This will cause slower convergence and background bias")
    else:
        print(f"\n✓ Good: Getting expected number of steps")

    print("\n" + "="*100)


if __name__ == "__main__":
    test_num_samples()
