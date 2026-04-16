"""
Simple memory footprint test without requiring PyTorch.

This script:
1. Loads your actual data using SimpleITK
2. Checks image and label properties
3. Estimates memory requirements for different patch sizes
"""

import sys
from pathlib import Path
import numpy as np

try:
    import SimpleITK as sitk
except ImportError:
    print("ERROR: SimpleITK not installed")
    print("Install with: pip install SimpleITK")
    sys.exit(1)


def format_bytes(bytes_val):
    """Format bytes to human-readable."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_val < 1024.0:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.2f} TB"


def analyze_image(image_path):
    """Analyze medical image properties."""
    print(f"\nAnalyzing: {image_path}")
    print("-" * 70)

    # Load image
    image = sitk.ReadImage(str(image_path))

    # Get properties
    size = image.GetSize()
    spacing = image.GetSpacing()
    origin = image.GetOrigin()
    direction = image.GetDirection()

    # Convert to numpy
    array = sitk.GetArrayFromImage(image)

    print(f"Size (Width, Height, Depth): {size}")
    print(f"Array shape (D, H, W): {array.shape}")
    print(f"Spacing (mm): {spacing}")
    print(f"Data type: {array.dtype}")
    print(f"Memory size: {format_bytes(array.nbytes)}")
    print(f"Value range: [{array.min():.2f}, {array.max():.2f}]")

    return array


def analyze_label(label_path):
    """Analyze label image and show class distribution."""
    print(f"\nAnalyzing: {label_path}")
    print("-" * 70)

    # Load label
    label = sitk.ReadImage(str(label_path))

    # Convert to numpy
    array = sitk.GetArrayFromImage(label)

    print(f"Array shape (D, H, W): {array.shape}")
    print(f"Data type: {array.dtype}")
    print(f"Memory size: {format_bytes(array.nbytes)}")

    # Class distribution
    unique, counts = np.unique(array, return_counts=True)
    total_voxels = array.size

    print(f"\nLabel Distribution:")
    for val, count in zip(unique, counts):
        percent = 100 * count / total_voxels
        print(f"  Label {int(val):2d}: {count:12,} voxels ({percent:6.2f}%)", end="")
        if val == 0:
            print(" [Background]")
        elif val == 1:
            print(" [Pancreas Lesion]")
        elif val == 2:
            print(" [Pancreas Organ]")
        else:
            print()

    # Binary pancreas (ignore lesions for now)
    pancreas_mask = (array == 2)
    pancreas_voxels = pancreas_mask.sum()
    pancreas_percent = 100 * pancreas_voxels / total_voxels

    print(f"\nBinary Segmentation (Pancreas vs Background):")
    print(f"  Background: {total_voxels - pancreas_voxels:12,} voxels ({100-pancreas_percent:6.2f}%)")
    print(f"  Pancreas:   {pancreas_voxels:12,} voxels ({pancreas_percent:6.2f}%)")

    return array


def estimate_memory(image_shape, patch_sizes, batch_sizes):
    """Estimate GPU memory for different configurations."""
    print("\n" + "="*70)
    print(" GPU Memory Estimation")
    print("="*70)

    # Full volume size
    full_voxels = np.prod(image_shape)
    bytes_per_voxel = 4  # float32

    print(f"\nFull volume: {image_shape}")
    print(f"  Input size: {format_bytes(full_voxels * bytes_per_voxel)}")

    print(f"\n{'Patch Size':<20} {'Batch':<8} {'Input':<12} {'Features':<12} {'Gradients':<12} {'Total (Est.)':<15}")
    print("-" * 90)

    safe_threshold_gb = 35

    for patch_size in patch_sizes:
        patch_voxels = np.prod(patch_size)
        patch_mb = (patch_voxels * bytes_per_voxel) / (1024 ** 2)

        for batch_size in batch_sizes:
            # Estimates (rough):
            # - Input: batch_size × patch_voxels × 4 bytes
            # - Features: ~5× input (encoder + decoder features)
            # - Gradients: ~2× features
            # - Optimizer states: ~2× parameters

            input_mb = batch_size * patch_mb
            features_mb = input_mb * 5  # Feature maps in U-Net
            gradients_mb = features_mb * 2  # Gradients for backprop
            total_mb = input_mb + features_mb + gradients_mb

            total_gb = total_mb / 1024

            status = "✓" if total_gb < safe_threshold_gb else "⚠️"

            print(f"{str(patch_size):<20} {batch_size:<8} {format_bytes(input_mb * 1024**2):<12} "
                  f"{format_bytes(features_mb * 1024**2):<12} {format_bytes(gradients_mb * 1024**2):<12} "
                  f"{total_gb:6.1f} GB {status}")

    print(f"\n✓ = Safe (< {safe_threshold_gb:.0f} GB)")
    print(f"⚠️ = May exceed {safe_threshold_gb:.0f} GB limit")


def main():
    print("="*70)
    print(" PANTHER Dataset Memory Footprint Analysis")
    print("="*70)

    # File paths
    image_path = Path("/Users/ravi/Downloads/PANTHER_Task2/ImagesTr/10307_0000.mha")
    label_path = Path("/Users/ravi/Downloads/PANTHER_Task2/LabelsTr/10307.mha")

    # Check files exist
    if not image_path.exists():
        print(f"\n❌ ERROR: Image not found at {image_path}")
        print("Please check the path and try again.")
        return

    if not label_path.exists():
        print(f"\n❌ ERROR: Label not found at {label_path}")
        print("Please check the path and try again.")
        return

    # Analyze image
    image_array = analyze_image(image_path)

    # Analyze label
    label_array = analyze_label(label_path)

    # Check shapes match
    if image_array.shape != label_array.shape:
        print(f"\n⚠️ WARNING: Image and label shapes don't match!")
        print(f"  Image: {image_array.shape}")
        print(f"  Label: {label_array.shape}")
    else:
        print(f"\n✓ Image and label shapes match: {image_array.shape}")

    # Memory estimation for different patch sizes
    image_shape = image_array.shape

    patch_sizes = [
        (64, 96, 96),      # Small patches
        (64, 128, 128),    # Medium patches (recommended)
        (96, 160, 160),    # Large patches
        (128, 192, 192),   # Very large patches
    ]

    batch_sizes = [1, 2, 4]

    estimate_memory(image_shape, patch_sizes, batch_sizes)

    # Recommendations
    print("\n" + "="*70)
    print(" Recommendations for Your Data")
    print("="*70)

    print(f"\n1. RECOMMENDED Configuration:")
    print(f"   - Patch size: (64, 128, 128)")
    print(f"   - Batch size: 2")
    print(f"   - Expected GPU memory: ~18-22 GB")
    print(f"   - Advantages: Good balance of context and memory")

    print(f"\n2. Alternative (More Context):")
    print(f"   - Patch size: (96, 160, 160)")
    print(f"   - Batch size: 1")
    print(f"   - Expected GPU memory: ~25-30 GB")
    print(f"   - Advantages: Better for large organs, more context")

    print(f"\n3. Alternative (More Batches):")
    print(f"   - Patch size: (64, 96, 96)")
    print(f"   - Batch size: 4")
    print(f"   - Expected GPU memory: ~30-35 GB")
    print(f"   - Advantages: More training samples per iteration")

    print(f"\nNOTE: These are estimates. Actual memory usage will be measured")
    print(f"      when running the full training script with PyTorch/MONAI.")

    print("\n" + "="*70)
    print(" Analysis Complete")
    print("="*70)

    # Check if pancreas is very small
    pancreas_voxels = (label_array == 2).sum()
    total_voxels = label_array.size
    pancreas_ratio = pancreas_voxels / total_voxels

    if pancreas_ratio < 0.01:  # Less than 1%
        print(f"\n⚠️  IMPORTANT: Pancreas is very small ({pancreas_ratio*100:.2f}% of volume)")
        print(f"   Recommendations:")
        print(f"   1. Use pos=3, neg=1 in RandCropByPosNegLabeld")
        print(f"      (75% patches centered on pancreas)")
        print(f"   2. Use num_samples=4 or higher")
        print(f"      (More patches per volume)")
        print(f"   3. Consider using class weights for imbalanced data")

    print()


if __name__ == "__main__":
    main()
