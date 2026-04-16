#!/usr/bin/env python
"""
Training Issue Diagnosis Script

Runs comprehensive checks to find why model plateaus at ~40% Dice.

Usage:
    python diagnose_training.py
"""

import sys
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np

# Add src to path
project_root = Path(__file__).parent
src_dir = project_root / "src"
sys.path.insert(0, str(src_dir))

from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations
)
from monai.data import CacheDataset, DataLoader, list_data_collate
from model.se_unet_with_res import SEUNetWithRes
from monai.losses import DiceCELoss


def get_data_dicts(data_dir):
    """Load data dictionaries."""
    image_dir = data_dir / "ImagesTr"
    label_dir = data_dir / "LabelsTr"

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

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


def main():
    print("\n" + "="*80)
    print(" TRAINING DIAGNOSIS - Finding Why Model Plateaus at ~40% Dice")
    print("="*80)

    # Configuration
    data_dir = Path("/Users/ravi/Downloads/PANTHER_Task2")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\nDevice: {device}")
    print(f"Data directory: {data_dir}")

    # ========== CHECK 1: DATA LOADING ==========
    print("\n" + "="*80)
    print(" CHECK 1: DATA LOADING")
    print("="*80)

    data_dicts = get_data_dicts(data_dir)
    print(f"✓ Total cases found: {len(data_dicts)}")

    # Split
    split_idx = int(len(data_dicts) * 0.8)
    train_dicts = data_dicts[:split_idx]
    val_dicts = data_dicts[split_idx:]

    print(f"✓ Training cases: {len(train_dicts)}")
    print(f"✓ Validation cases: {len(val_dicts)}")

    # ========== CHECK 2: TRANSFORMATIONS & LABELS ==========
    print("\n" + "="*80)
    print(" CHECK 2: DATA PREPROCESSING & LABEL DISTRIBUTION")
    print("="*80)

    train_transforms = get_complete_training_transformations(
        patch_size=(64, 128, 192),
        target_spacing=(1.0, 1.0, 2.0),
        num_sample=6,
        label=[2, 1],  # Pancreas + tumor
        modality="MRI"
    )

    print("Creating dataset (this may take a minute for caching)...")
    train_ds = CacheDataset(
        data=train_dicts[:5],  # Only load 5 cases for speed
        transform=train_transforms,
        cache_rate=1.0,
        num_workers=0
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=list_data_collate
    )

    print("\nChecking labels in first 5 batches...")
    all_fg_ratios = []
    all_unique_values = set()

    for i, batch in enumerate(train_loader):
        if i >= 5:
            break

        images = batch['image']
        labels = batch['label']

        unique_vals = torch.unique(labels).numpy()
        all_unique_values.update(unique_vals)

        fg_ratio = (labels == 1).float().mean().item()
        all_fg_ratios.append(fg_ratio)

        print(f"\nBatch {i}:")
        print(f"  Image shape: {tuple(images.shape)}")
        print(f"  Label shape: {tuple(labels.shape)}")
        print(f"  Unique label values: {unique_vals}")
        print(f"  Foreground ratio: {fg_ratio:.4f} ({fg_ratio*100:.2f}%)")
        print(f"  Image intensity - min: {images.min():.3f}, max: {images.max():.3f}, mean: {images.mean():.3f}")

    print(f"\n" + "-"*80)
    print(f"Label Summary:")
    print(f"  All unique values across batches: {sorted(all_unique_values)}")

    if not all_unique_values.issubset({0, 1, 0.0, 1.0}):
        print(f"  ❌ ERROR: Labels contain values other than 0 and 1!")
        print(f"     Found: {all_unique_values}")
    else:
        print(f"  ✓ Labels are binary")

    avg_fg = np.mean(all_fg_ratios)
    print(f"\n  Average foreground ratio: {avg_fg:.4f} ({avg_fg*100:.2f}%)")

    if avg_fg < 0.01:
        print(f"  ❌ SEVERE CLASS IMBALANCE: Only {avg_fg*100:.2f}% foreground!")
        print(f"     This is likely why your model predicts mostly background")
    elif avg_fg < 0.05:
        print(f"  ⚠️  HIGH CLASS IMBALANCE: {avg_fg*100:.2f}% foreground")
        print(f"     Consider increasing pos/neg ratio in patch sampling")
    else:
        print(f"  ✓ Class balance looks reasonable")

    # ========== CHECK 3: MODEL & LOSS ==========
    print("\n" + "="*80)
    print(" CHECK 3: MODEL PREDICTIONS & LOSS")
    print("="*80)

    print("Creating model...")
    model = SEUNetWithRes(
        in_channels=1,
        out_channels=2,
        encoder_channels=[32, 64, 128, 256, 320, 520],
        num_res_blocks=3,
        reduction_ratio=16,
        deep_supervision=False  # Disable for testing
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model created: {total_params:,} parameters")

    criterion = DiceCELoss(
        to_onehot_y=True,
        softmax=True,
        squared_pred=True,
        include_background=False
    )

    # Test forward pass
    model.eval()
    with torch.no_grad():
        batch = next(iter(train_loader))
        images = batch['image'].to(device)
        labels = batch['label'].to(device)

        print(f"\nForward pass...")
        print(f"  Input: {tuple(images.shape)}")

        try:
            logits = model(images)
            if isinstance(logits, list):
                print(f"  ⚠️  Model has deep supervision (list output)")
                logits = logits[0]

            print(f"  Output logits: {tuple(logits.shape)}")

            # Check for NaN/Inf
            if torch.isnan(logits).any():
                print(f"  ❌ ERROR: NaN in logits!")
            elif torch.isinf(logits).any():
                print(f"  ❌ ERROR: Inf in logits!")
            else:
                print(f"  ✓ Logits are valid")

            # Logit statistics
            print(f"\n  Logit statistics:")
            print(f"    Class 0 (BG): min={logits[:,0].min():.3f}, max={logits[:,0].max():.3f}, mean={logits[:,0].mean():.3f}")
            print(f"    Class 1 (FG): min={logits[:,1].min():.3f}, max={logits[:,1].max():.3f}, mean={logits[:,1].mean():.3f}")

            # Get predictions
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1, keepdim=True)

            # Count predictions
            total_pixels = preds.numel()
            pred_fg = (preds == 1).sum().item()
            label_fg = (labels == 1).sum().item()

            print(f"\n  Prediction analysis:")
            print(f"    Total pixels: {total_pixels:,}")
            print(f"    Ground truth FG: {label_fg:,} ({100*label_fg/total_pixels:.2f}%)")
            print(f"    Predicted FG: {pred_fg:,} ({100*pred_fg/total_pixels:.2f}%)")

            if pred_fg == 0:
                print(f"    ❌ CRITICAL: Model predicts ALL BACKGROUND!")
                print(f"       This is your problem! Model is not learning to segment.")
            elif pred_fg == total_pixels:
                print(f"    ❌ ERROR: Model predicts ALL FOREGROUND!")
            elif pred_fg < total_pixels * 0.001:
                print(f"    ⚠️  WARNING: Model predicts <0.1% foreground")
                print(f"       Model is heavily biased toward background")
            else:
                print(f"    ✓ Model is making predictions")

            # Calculate loss
            print(f"\n  Loss calculation:")
            try:
                loss = criterion(logits, labels.long())
                print(f"    Loss value: {loss.item():.4f}")

                if torch.isnan(loss):
                    print(f"    ❌ ERROR: Loss is NaN!")
                elif loss.item() > 5.0:
                    print(f"    ⚠️  WARNING: Loss is very high (>5.0)")
                else:
                    print(f"    ✓ Loss is computed correctly")
            except Exception as e:
                print(f"    ❌ ERROR computing loss: {e}")

            # Calculate Dice manually for first sample
            pred_np = preds[0].cpu().numpy()
            label_np = labels[0].cpu().numpy()

            intersection = ((pred_np == 1) & (label_np == 1)).sum()
            pred_sum = (pred_np == 1).sum()
            label_sum = (label_np == 1).sum()

            if pred_sum + label_sum > 0:
                dice = 2 * intersection / (pred_sum + label_sum)
                print(f"\n  Dice score (first sample): {dice:.4f}")

                if dice < 0.01:
                    print(f"    ❌ Dice < 0.01: Model predictions don't overlap with GT")
            else:
                print(f"\n  Cannot compute Dice (no predictions or no GT)")

        except Exception as e:
            print(f"  ❌ ERROR during forward pass: {e}")
            import traceback
            traceback.print_exc()

    # ========== CHECK 4: GRADIENT FLOW ==========
    print("\n" + "="*80)
    print(" CHECK 4: GRADIENT FLOW")
    print("="*80)

    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    batch = next(iter(train_loader))
    images = batch['image'].to(device)
    labels = batch['label'].to(device)

    # Forward
    logits = model(images)
    if isinstance(logits, list):
        logits = logits[0]

    # Backward
    optimizer.zero_grad()
    loss = criterion(logits, labels.long())
    loss.backward()

    # Check gradients
    total_norm = 0
    zero_grad = 0
    total_params = 0

    for name, param in model.named_parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2).item()
            total_norm += param_norm ** 2
            total_params += 1
            if param_norm == 0:
                zero_grad += 1

    total_norm = total_norm ** 0.5

    print(f"Gradient statistics:")
    print(f"  Total parameters with gradients: {total_params}")
    print(f"  Parameters with zero gradient: {zero_grad}")
    print(f"  Gradient norm: {total_norm:.4f}")

    if total_norm == 0:
        print(f"  ❌ CRITICAL: All gradients are zero!")
    elif total_norm > 1000:
        print(f"  ⚠️  WARNING: Gradient explosion (norm > 1000)")
        print(f"     Reduce learning rate or use gradient clipping")
    else:
        print(f"  ✓ Gradients are flowing")

    # ========== FINAL SUMMARY ==========
    print("\n" + "="*80)
    print(" DIAGNOSIS SUMMARY")
    print("="*80)

    print("\nMost Likely Issues (check above for details):")
    print("  1. ⚠️  Severe class imbalance (<5% foreground in patches)")
    print("  2. ⚠️  Model predicting mostly/all background")
    print("  3. ⚠️  Loss function not penalizing background predictions enough")

    print("\nRecommended Fixes:")
    print("  1. Increase pos/neg ratio: Change from pos=7,neg=1 to pos=9,neg=1")
    print("  2. Use class weights in loss function")
    print("  3. Check if learning rate is appropriate")
    print("  4. Verify labels are correct (pancreas + tumor = foreground)")

    print("\n" + "="*80)
    print("Run complete! Review the output above for specific issues.")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
