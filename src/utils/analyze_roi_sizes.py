"""
Utility to analyze organ ROI sizes from ground truth labels.

This helps determine optimal patch_size and min_roi_size parameters
by computing statistics from actual organ bounding boxes in the dataset.
"""

from pathlib import Path
from typing import Tuple, List, Dict, Optional
import numpy as np
import torch
import SimpleITK as sitk
from tqdm import tqdm


def compute_organ_bbox(
    label: np.ndarray,
    organ_value: int = 2,
    spacing: Optional[Tuple[float, float, float]] = None
) -> Optional[Dict]:
    """
    Compute bounding box for organ in label volume.

    Args:
        label: 3D label array (D, H, W)
        organ_value: Label value for organ (default: 2 for pancreas)
        spacing: Physical spacing in mm (Z, Y, X), optional

    Returns:
        Dict with bbox info or None if organ not found:
        - size_voxels: (D, H, W) size in voxels
        - size_mm: (D, H, W) size in mm (if spacing provided)
        - center: (D, H, W) center coordinates
        - volume_voxels: Number of organ voxels
    """
    # Find organ voxels
    organ_mask = (label == organ_value)

    if not organ_mask.any():
        return None

    # Get coordinates of all organ voxels
    coords = np.argwhere(organ_mask)  # (N, 3) array of (d, h, w) coordinates

    # Compute bounding box
    min_coords = coords.min(axis=0)  # (d_min, h_min, w_min)
    max_coords = coords.max(axis=0)  # (d_max, h_max, w_max)

    # Bounding box size in voxels
    size_voxels = (max_coords - min_coords + 1).tolist()  # +1 to include both endpoints

    # Center of bounding box
    center = ((min_coords + max_coords) / 2).tolist()

    # Volume (number of organ voxels)
    volume_voxels = int(organ_mask.sum())

    result = {
        'size_voxels': tuple(size_voxels),  # (D, H, W)
        'center': tuple(center),
        'volume_voxels': volume_voxels,
        'bbox_min': tuple(min_coords.tolist()),
        'bbox_max': tuple(max_coords.tolist()),
    }

    # If spacing provided, compute physical size in mm
    if spacing is not None:
        size_mm = tuple(s * v for s, v in zip(spacing, size_voxels))
        result['size_mm'] = size_mm
        result['spacing'] = spacing

    return result


def load_and_resample_label(
    label_path: Path,
    target_spacing: Tuple[float, float, float] = (2.0, 1.0, 1.0),  # (Z, Y, X) mm
    organ_value: int = 2
) -> Optional[Dict]:
    """
    Load label and resample to target spacing, then compute bbox.

    Args:
        label_path: Path to label file
        target_spacing: Target spacing (Z, Y, X) in mm
        organ_value: Label value for organ

    Returns:
        Dict with bbox info or None if organ not found
    """
    # Load label with SimpleITK
    sitk_img = sitk.ReadImage(str(label_path))

    # Get original spacing (X, Y, Z) in SimpleITK convention
    original_spacing_xyz = sitk_img.GetSpacing()

    # Resample to target spacing
    # Convert target_spacing from (Z,Y,X) to (X,Y,Z) for SimpleITK
    target_spacing_xyz = (target_spacing[2], target_spacing[1], target_spacing[0])

    # Create resampler
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing_xyz)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)  # Nearest for labels

    # Compute new size
    original_size = sitk_img.GetSize()  # (X, Y, Z)
    original_spacing = sitk_img.GetSpacing()  # (X, Y, Z)

    new_size = [
        int(round(original_size[i] * original_spacing[i] / target_spacing_xyz[i]))
        for i in range(3)
    ]
    resampler.SetSize(new_size)
    resampler.SetOutputOrigin(sitk_img.GetOrigin())
    resampler.SetOutputDirection(sitk_img.GetDirection())

    # Resample
    resampled = resampler.Execute(sitk_img)

    # Convert to numpy (Z, Y, X)
    label_np = sitk.GetArrayFromImage(resampled)

    # Compute bbox
    bbox_info = compute_organ_bbox(label_np, organ_value, target_spacing)

    if bbox_info:
        bbox_info['patient_id'] = label_path.stem
        bbox_info['original_spacing'] = original_spacing_xyz
        bbox_info['resampled_shape'] = label_np.shape  # (D, H, W)

    return bbox_info


def analyze_dataset_roi_sizes(
    data_dir: Path,
    target_spacing: Tuple[float, float, float] = (2.0, 1.0, 1.0),
    organ_value: int = 2,
    verbose: bool = True
) -> Dict:
    """
    Analyze ROI sizes for all cases in dataset.

    Args:
        data_dir: Root directory containing LabelsTr/
        target_spacing: Target spacing (Z, Y, X) in mm
        organ_value: Label value for organ (2 = pancreas)
        verbose: Print progress

    Returns:
        Dict with statistics:
        - bboxes: List of bbox info dicts
        - stats: Summary statistics (min, max, mean, median, percentiles)
        - recommendations: Suggested patch_size and min_roi_size
    """
    label_dir = data_dir / "LabelsTr"

    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    # Get all label files
    label_files = sorted(label_dir.glob("*.mha"))

    if len(label_files) == 0:
        raise ValueError(f"No .mha files found in {label_dir}")

    if verbose:
        print(f"\nAnalyzing {len(label_files)} label files...")
        print(f"Target spacing (Z, Y, X): {target_spacing} mm")
        print(f"Organ value: {organ_value}\n")

    # Collect bbox info for all cases
    bboxes = []
    skipped = []

    iterator = tqdm(label_files, desc="Processing labels") if verbose else label_files

    for label_path in iterator:
        bbox_info = load_and_resample_label(label_path, target_spacing, organ_value)

        if bbox_info is not None:
            bboxes.append(bbox_info)
        else:
            skipped.append(label_path.stem)

    if len(bboxes) == 0:
        raise ValueError(f"No organ (value={organ_value}) found in any labels!")

    if verbose and skipped:
        print(f"\n⚠ Skipped {len(skipped)} cases (no organ found): {skipped[:5]}{'...' if len(skipped) > 5 else ''}")

    # Compute statistics
    sizes_voxels = np.array([b['size_voxels'] for b in bboxes])  # (N, 3) array of (D, H, W)
    volumes = np.array([b['volume_voxels'] for b in bboxes])

    stats = {
        'num_cases': len(bboxes),
        'num_skipped': len(skipped),
        'target_spacing': target_spacing,

        # Size statistics (voxels)
        'size_voxels': {
            'min': tuple(sizes_voxels.min(axis=0).tolist()),  # (D, H, W)
            'max': tuple(sizes_voxels.max(axis=0).tolist()),
            'mean': tuple(sizes_voxels.mean(axis=0).tolist()),
            'median': tuple(np.median(sizes_voxels, axis=0).tolist()),
            'std': tuple(sizes_voxels.std(axis=0).tolist()),
            'p25': tuple(np.percentile(sizes_voxels, 25, axis=0).tolist()),
            'p75': tuple(np.percentile(sizes_voxels, 75, axis=0).tolist()),
            'p95': tuple(np.percentile(sizes_voxels, 95, axis=0).tolist()),
        },

        # Volume statistics
        'volume_voxels': {
            'min': int(volumes.min()),
            'max': int(volumes.max()),
            'mean': float(volumes.mean()),
            'median': float(np.median(volumes)),
            'std': float(volumes.std()),
        },
    }

    # Compute physical size if spacing available
    if target_spacing:
        sizes_mm = np.array([b['size_mm'] for b in bboxes])
        stats['size_mm'] = {
            'min': tuple(sizes_mm.min(axis=0).tolist()),
            'max': tuple(sizes_mm.max(axis=0).tolist()),
            'mean': tuple(sizes_mm.mean(axis=0).tolist()),
            'median': tuple(np.median(sizes_mm, axis=0).tolist()),
            'std': tuple(sizes_mm.std(axis=0).tolist()),
        }

    # Compute recommendations
    recommendations = compute_recommendations(stats)

    return {
        'bboxes': bboxes,
        'stats': stats,
        'recommendations': recommendations,
    }


def compute_recommendations(stats: Dict) -> Dict:
    """
    Compute recommended patch_size and min_roi_size based on statistics.

    Strategy:
    - min_roi_size: Based on 75th percentile (covers most organs)
    - patch_size: Based on median size (typical patch for training)
    - Both rounded to multiples of 16 for GPU efficiency
    """
    # Get 75th percentile for min_roi_size (covers 75% of organs)
    p75 = np.array(stats['size_voxels']['p75'])

    # Get median for patch_size (typical size)
    median = np.array(stats['size_voxels']['median'])

    # Round to multiples of 16 (GPU-friendly)
    def round_to_multiple(x, multiple=16):
        return int(np.ceil(x / multiple) * multiple)

    min_roi_size = tuple(round_to_multiple(v) for v in p75)
    patch_size = tuple(round_to_multiple(v) for v in median)

    # Ensure patch_size <= min_roi_size
    patch_size = tuple(min(p, m) for p, m in zip(patch_size, min_roi_size))

    # Compute margin (for CropToOrganROId)
    # Suggestion: ~10-20% of median size
    margin_suggestion = tuple(max(4, int(m * 0.15)) for m in median)

    return {
        'patch_size': patch_size,
        'min_roi_size': min_roi_size,
        'roi_margin': margin_suggestion,
        'explanation': {
            'patch_size': f"Based on median organ size, rounded to multiples of 16",
            'min_roi_size': f"Based on 75th percentile (covers 75% of organs)",
            'roi_margin': f"Suggested ~15% of median size for safety margin",
        }
    }


def print_analysis_report(results: Dict):
    """Print formatted analysis report."""
    stats = results['stats']
    recs = results['recommendations']

    print("\n" + "="*80)
    print(" ORGAN ROI SIZE ANALYSIS REPORT")
    print("="*80)

    print(f"\nDataset Summary:")
    print(f"  Cases analyzed: {stats['num_cases']}")
    print(f"  Cases skipped (no organ): {stats['num_skipped']}")
    print(f"  Target spacing (Z,Y,X): {stats['target_spacing']} mm")

    print("\n" + "-"*80)
    print(" BOUNDING BOX SIZE STATISTICS (Voxels)")
    print("-"*80)

    size_stats = stats['size_voxels']
    print(f"\n{'Statistic':<15} {'Depth (D)':<15} {'Height (H)':<15} {'Width (W)':<15}")
    print("-"*80)

    for key in ['min', 'p25', 'median', 'mean', 'p75', 'p95', 'max', 'std']:
        if key in size_stats:
            d, h, w = size_stats[key]
            print(f"{key.upper():<15} {d:>14.1f} {h:>15.1f} {w:>15.1f}")

    # Physical size if available
    if 'size_mm' in stats:
        print("\n" + "-"*80)
        print(" BOUNDING BOX SIZE STATISTICS (Millimeters)")
        print("-"*80)

        mm_stats = stats['size_mm']
        print(f"\n{'Statistic':<15} {'Depth (D)':<15} {'Height (H)':<15} {'Width (W)':<15}")
        print("-"*80)

        for key in ['min', 'median', 'mean', 'max', 'std']:
            if key in mm_stats:
                d, h, w = mm_stats[key]
                print(f"{key.upper():<15} {d:>14.1f} {h:>15.1f} {w:>15.1f}")

    # Volume statistics
    print("\n" + "-"*80)
    print(" ORGAN VOLUME STATISTICS")
    print("-"*80)
    vol_stats = stats['volume_voxels']
    print(f"\n  Min:    {vol_stats['min']:>10,} voxels")
    print(f"  Median: {vol_stats['median']:>10,.0f} voxels")
    print(f"  Mean:   {vol_stats['mean']:>10,.0f} voxels")
    print(f"  Max:    {vol_stats['max']:>10,} voxels")
    print(f"  Std:    {vol_stats['std']:>10,.0f} voxels")

    # Recommendations
    print("\n" + "="*80)
    print(" RECOMMENDED HYPERPARAMETERS")
    print("="*80)

    print(f"\n1. patch_size (for training):")
    print(f"   patch_size = {recs['patch_size']}")
    print(f"   → {recs['explanation']['patch_size']}")

    print(f"\n2. min_roi_size (for CropToOrganROId):")
    print(f"   min_roi_size = {recs['min_roi_size']}")
    print(f"   → {recs['explanation']['min_roi_size']}")

    print(f"\n3. roi_margin (for CropToOrganROId):")
    print(f"   roi_margin = {recs['roi_margin']}")
    print(f"   → {recs['explanation']['roi_margin']}")

    print("\n" + "="*80)
    print(" USAGE IN TRAINING")
    print("="*80)

    print(f"""
# In your training script, use these values:

from training.organ_lesion_training.build_lesion_loaders import build_lesion_roi_loaders

train_loader, val_loader = build_lesion_roi_loaders(
    train_files=train_dicts,
    val_files=val_dicts,
    organ_model=organ_model,
    patch_size={recs['patch_size']},  # ← From analysis
    roi_margin={recs['roi_margin']},  # ← From analysis
    min_roi_size={recs['min_roi_size']},  # ← From analysis
    # ... other parameters
)
""")

    print("="*80 + "\n")


def main():
    """Example usage of ROI size analysis."""
    import argparse

    parser = argparse.ArgumentParser(description="Analyze organ ROI sizes in dataset")
    parser.add_argument(
        '--data_dir',
        type=str,
        default="/Users/ravi/Downloads/PANTHER_Task2",
        help='Path to dataset directory (should contain LabelsTr/)'
    )
    parser.add_argument(
        '--spacing',
        nargs=3,
        type=float,
        default=[2.0, 1.0, 1.0],
        help='Target spacing (Z Y X) in mm (default: 2.0 1.0 1.0)'
    )
    parser.add_argument(
        '--organ_value',
        type=int,
        default=2,
        help='Label value for organ (default: 2 for pancreas)'
    )
    parser.add_argument(
        '--save_csv',
        type=str,
        default=None,
        help='Save detailed results to CSV file'
    )

    args = parser.parse_args()

    # Run analysis
    results = analyze_dataset_roi_sizes(
        data_dir=Path(args.data_dir),
        target_spacing=tuple(args.spacing),
        organ_value=args.organ_value,
        verbose=True
    )

    # Print report
    print_analysis_report(results)

    # Save to CSV if requested
    if args.save_csv:
        import pandas as pd

        df = pd.DataFrame(results['bboxes'])
        df.to_csv(args.save_csv, index=False)
        print(f"✓ Detailed results saved to: {args.save_csv}\n")


if __name__ == "__main__":
    main()
