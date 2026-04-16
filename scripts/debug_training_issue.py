"""
Comprehensive Training Debugging Script

This script checks for common issues that prevent medical image segmentation from converging:
1. Data/label quality
2. Class imbalance
3. Patch sampling issues
4. Loss calculation correctness
5. Model prediction sanity check

Usage:
    python debug_training_issue.py --config configs/organ_with_res.yaml --data_root /path/to/data
"""

import torch
import numpy as np
import argparse
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations
)
from monai.data import Dataset, DataLoader
from model.unet_architecture.se_encoder_stage_v2_with_res import SEUNetWithRes
from torch.nn import functional as F


def check_data_split(data_list):
    """Check if data split makes sense."""
    print("\n" + "="*70)
    print("1. DATA SPLIT CHECK")
    print("="*70)

    print(f"Total cases: {len(data_list)}")

    # Check for duplicates
    image_paths = [d['image'] for d in data_list]
    if len(image_paths) != len(set(image_paths)):
        print("⚠️  WARNING: Duplicate cases found in dataset!")
    else:
        print("✓ No duplicates found")

    # Check if files exist
    missing = []
    for d in data_list:
        if not Path(d['image']).exists():
            missing.append(d['image'])
        if not Path(d['label']).exists():
            missing.append(d['label'])

    if missing:
        print(f"❌ ERROR: {len(missing)} files not found:")
        for f in missing[:5]:
            print(f"   - {f}")
    else:
        print("✓ All files exist")


def check_label_distribution(dataloader):
    """Check label statistics across dataset."""
    print("\n" + "="*70)
    print("2. LABEL DISTRIBUTION CHECK")
    print("="*70)

    all_fg_ratios = []
    all_label_values = set()

    print("Sampling 10 batches to check labels...")
    for i, batch in enumerate(dataloader):
        if i >= 10:  # Check first 10 batches
            break

        labels = batch['label'].numpy()

        # Check unique values
        unique_vals = np.unique(labels)
        all_label_values.update(unique_vals)

        # Check foreground ratio
        fg_ratio = (labels == 1).sum() / labels.size
        all_fg_ratios.append(fg_ratio)

        print(f"Batch {i}: "
              f"Shape={labels.shape}, "
              f"Unique values={unique_vals}, "
              f"FG ratio={fg_ratio:.4f}")

    print(f"\nLabel value summary:")
    print(f"  All unique values found: {sorted(all_label_values)}")
    if not all_label_values.issubset({0, 1}):
        print(f"  ❌ ERROR: Labels contain values other than 0 and 1!")
    else:
        print(f"  ✓ Labels are binary (0 and 1)")

    print(f"\nForeground ratio statistics:")
    print(f"  Mean: {np.mean(all_fg_ratios):.4f}")
    print(f"  Std:  {np.std(all_fg_ratios):.4f}")
    print(f"  Min:  {np.min(all_fg_ratios):.4f}")
    print(f"  Max:  {np.max(all_fg_ratios):.4f}")

    if np.mean(all_fg_ratios) < 0.01:
        print(f"  ⚠️  WARNING: Very low foreground ratio (<1%)! Class imbalance is severe.")
    elif np.mean(all_fg_ratios) > 0.5:
        print(f"  ⚠️  WARNING: High foreground ratio (>50%)! Check if labels are inverted.")
    else:
        print(f"  ✓ Foreground ratio looks reasonable")


def check_patch_sampling(dataloader, num_patches=50):
    """Check if patches contain foreground."""
    print("\n" + "="*70)
    print("3. PATCH SAMPLING CHECK")
    print("="*70)

    empty_patches = 0
    fg_pixels_per_patch = []

    print(f"Checking {num_patches} random patches...")

    batch_count = 0
    for batch in dataloader:
        labels = batch['label']
        batch_size = labels.shape[0]

        for i in range(batch_size):
            patch_label = labels[i]
            fg_pixels = (patch_label == 1).sum().item()
            fg_pixels_per_patch.append(fg_pixels)

            if fg_pixels == 0:
                empty_patches += 1

            batch_count += 1
            if batch_count >= num_patches:
                break

        if batch_count >= num_patches:
            break

    fg_pixels_per_patch = np.array(fg_pixels_per_patch)

    print(f"\nPatch statistics:")
    print(f"  Total patches checked: {len(fg_pixels_per_patch)}")
    print(f"  Empty patches (0 FG pixels): {empty_patches} ({100*empty_patches/len(fg_pixels_per_patch):.1f}%)")
    print(f"  Mean FG pixels per patch: {fg_pixels_per_patch.mean():.1f}")
    print(f"  Median FG pixels per patch: {np.median(fg_pixels_per_patch):.1f}")

    if empty_patches > len(fg_pixels_per_patch) * 0.3:
        print(f"  ❌ ERROR: {empty_patches}/{len(fg_pixels_per_patch)} patches are empty!")
        print(f"     → Check your RandCropByPosNegLabeld pos/neg ratio")
        print(f"     → Current setting should be pos=7, neg=1 (87.5% positive)")
    else:
        print(f"  ✓ Patch sampling looks good")


def check_loss_calculation(model, dataloader, device):
    """Check if loss is calculated correctly."""
    print("\n" + "="*70)
    print("4. LOSS CALCULATION CHECK")
    print("="*70)

    from monai.losses import DiceCELoss

    criterion = DiceCELoss(
        to_onehot_y=True,
        softmax=True,
        squared_pred=True,
        include_background=False
    )

    model.eval()
    with torch.no_grad():
        batch = next(iter(dataloader))
        images = batch['image'].to(device)
        labels = batch['label'].to(device)

        print(f"Batch shape:")
        print(f"  Images: {images.shape}")
        print(f"  Labels: {labels.shape}")

        # Forward pass
        if isinstance(model(images), list):
            logits = model(images)[0]  # Main output (if deep supervision)
            print(f"  Model has deep supervision (returning list)")
        else:
            logits = model(images)

        print(f"  Logits: {logits.shape}")

        # Check logit values
        print(f"\nLogit statistics:")
        print(f"  Min: {logits.min().item():.4f}")
        print(f"  Max: {logits.max().item():.4f}")
        print(f"  Mean: {logits.mean().item():.4f}")

        if torch.isnan(logits).any():
            print(f"  ❌ ERROR: NaN values in logits!")
        elif torch.isinf(logits).any():
            print(f"  ❌ ERROR: Inf values in logits!")
        else:
            print(f"  ✓ Logits are valid")

        # Calculate loss
        try:
            loss = criterion(logits, labels.long())
            print(f"\nLoss value: {loss.item():.4f}")

            if torch.isnan(loss):
                print(f"  ❌ ERROR: Loss is NaN!")
            elif loss.item() > 10.0:
                print(f"  ⚠️  WARNING: Loss is very high (>{10.0})")
            elif loss.item() < 0:
                print(f"  ❌ ERROR: Loss is negative!")
            else:
                print(f"  ✓ Loss calculation works")
        except Exception as e:
            print(f"  ❌ ERROR calculating loss: {e}")


def check_model_predictions(model, dataloader, device):
    """Visualize model predictions."""
    print("\n" + "="*70)
    print("5. MODEL PREDICTION CHECK")
    print("="*70)

    model.eval()
    with torch.no_grad():
        batch = next(iter(dataloader))
        images = batch['image'].to(device)
        labels = batch['label'].to(device)

        # Forward pass
        if isinstance(model(images), list):
            logits = model(images)[0]
        else:
            logits = model(images)

        # Get predictions
        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1, keepdim=True)

        print(f"Prediction statistics (first sample in batch):")

        pred_np = preds[0].cpu().numpy()
        label_np = labels[0].cpu().numpy()

        # Count predictions
        pred_fg = (pred_np == 1).sum()
        label_fg = (label_np == 1).sum()
        total_pixels = pred_np.size

        print(f"  Total pixels: {total_pixels}")
        print(f"  Ground truth FG: {label_fg} ({100*label_fg/total_pixels:.2f}%)")
        print(f"  Predicted FG: {pred_fg} ({100*pred_fg/total_pixels:.2f}%)")

        # Calculate Dice for this sample
        intersection = ((pred_np == 1) & (label_np == 1)).sum()
        dice = 2 * intersection / (pred_fg + label_fg + 1e-5)

        print(f"  Dice score: {dice:.4f}")

        if pred_fg == 0:
            print(f"  ❌ ERROR: Model predicts all background!")
            print(f"     → Model is not learning to segment anything")
        elif pred_fg == total_pixels:
            print(f"  ❌ ERROR: Model predicts all foreground!")
            print(f"     → Model is not learning to discriminate")
        elif dice < 0.01:
            print(f"  ⚠️  WARNING: Very low Dice (<0.01)")
            print(f"     → Model predictions don't align with ground truth")
        else:
            print(f"  ✓ Model is making reasonable predictions")


def check_gradient_flow(model, dataloader, device):
    """Check if gradients are flowing properly."""
    print("\n" + "="*70)
    print("6. GRADIENT FLOW CHECK")
    print("="*70)

    from monai.losses import DiceCELoss

    criterion = DiceCELoss(
        to_onehot_y=True,
        softmax=True,
        squared_pred=True,
        include_background=False
    )

    model.train()
    batch = next(iter(dataloader))
    images = batch['image'].to(device)
    labels = batch['label'].to(device)

    # Forward pass
    if isinstance(model(images), list):
        logits = model(images)[0]
    else:
        logits = model(images)

    loss = criterion(logits, labels.long())

    # Backward pass
    model.zero_grad()
    loss.backward()

    # Check gradients
    total_norm = 0
    num_params = 0
    zero_grad_params = 0

    for name, param in model.named_parameters():
        if param.grad is not None:
            param_norm = param.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
            num_params += 1

            if param_norm.item() == 0:
                zero_grad_params += 1
        else:
            print(f"  ⚠️  Parameter {name} has no gradient!")

    total_norm = total_norm ** 0.5

    print(f"Gradient statistics:")
    print(f"  Total parameters with gradients: {num_params}")
    print(f"  Parameters with zero gradient: {zero_grad_params}")
    print(f"  Total gradient norm: {total_norm:.4f}")

    if total_norm == 0:
        print(f"  ❌ ERROR: All gradients are zero! Model cannot learn.")
    elif total_norm > 1000:
        print(f"  ⚠️  WARNING: Gradient norm is very high (>{1000})")
        print(f"     → Possible gradient explosion")
        print(f"     → Try gradient clipping or lower learning rate")
    elif zero_grad_params > num_params * 0.1:
        print(f"  ⚠️  WARNING: {zero_grad_params}/{num_params} params have zero gradient")
        print(f"     → Some layers might not be learning")
    else:
        print(f"  ✓ Gradients look healthy")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--model_type', type=str, default='se_with_res')
    args = parser.parse_args()

    print("\n" + "="*70)
    print("TRAINING DEBUGGING SCRIPT")
    print("="*70)
    print(f"This will help identify why your model plateaus at ~40% Dice")

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Load data (you'll need to adapt this to your actual data loading)
    # For now, let's assume you have a function to get your data list
    print(f"\nLoading data from: {args.data_root}")

    # TODO: Replace with your actual data loading
    # train_list, val_list = load_your_data(args.data_root)

    # For demonstration, create dummy data structure
    # You should replace this with your actual data loading code
    print("\n⚠️  NOTE: You need to add your data loading code here!")
    print("Replace the TODO section with code that loads your train_list and val_list")

    # Example of what you need:
    # train_list = [
    #     {'image': '/path/to/image1.nii.gz', 'label': '/path/to/label1.nii.gz'},
    #     ...
    # ]

    return  # Remove this when you add your data loading

    # Create transforms
    train_transforms = get_complete_training_transformations(
        patch_size=(64, 128, 192),
        target_spacing=(1.0, 1.0, 2.0),
        num_sample=6,
        label=[1, 2],
        modality="MRI"
    )

    # Create datasets
    train_ds = Dataset(data=train_list, transform=train_transforms)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)

    # Run checks
    check_data_split(train_list)
    check_label_distribution(train_loader)
    check_patch_sampling(train_loader, num_patches=50)

    # Create model
    print("\nCreating model...")
    model = SEUNetWithRes(
        in_channels=1,
        out_channels=2,
        encoder_channels=[32, 64, 128, 256, 320, 520],
        num_res_blocks=3,
        reduction_ratio=16
    ).to(device)

    check_loss_calculation(model, train_loader, device)
    check_model_predictions(model, train_loader, device)
    check_gradient_flow(model, train_loader, device)

    print("\n" + "="*70)
    print("DEBUGGING COMPLETE")
    print("="*70)
    print("\nReview the output above to identify issues.")
    print("Common problems:")
    print("  - Labels not binary (0, 1)")
    print("  - Too many empty patches")
    print("  - NaN in logits or loss")
    print("  - Model predicting all background or all foreground")
    print("  - Zero gradients")


if __name__ == '__main__':
    main()
