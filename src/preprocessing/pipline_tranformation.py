"""
Preprocessing Pipeline with nnUNet v2 Augmentations

This module implements comprehensive data augmentation following nnUNet v2 strategy.
All augmentations are designed for medical image segmentation robustness.

📚 Full documentation: docs/nnunet_v2_augmentations_explained.md

nnUNet v2 Augmentations (12 transforms):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SPATIAL (Geometric):
  1. Mirroring (50% per axis) - Anatomical symmetry
  2. Rotation (±30°, 30%) - Patient positioning
  3. Scaling ([0.7, 1.3], 30%) - Organ size variations

INTENSITY (Signal):
  4. Brightness - Additive (15%) - Scanner calibration
  5. Brightness - Multiplicative (15%) - Scanner gain
  6. Gamma/Contrast (30%) - Window/level settings ⭐ Most important!
  7. Gaussian Noise (15%) - Low-dose CT, fast MRI
  8. Gaussian Blur (20%) - Scanner resolution

ADVANCED (Multi-scanner):
  9. Low-Res Simulation (25%) - Multi-scanner robustness ⭐ Critical!
 10. Histogram Shift (10%) - Multi-site harmonization

MRI-SPECIFIC (Artifacts):
 11. Gibbs Ringing (10%) - K-space truncation
 12. K-Space Spike (10%) - Motion/hardware ghosting
 13. Rician Noise (10%) - MRI magnitude noise

Key Benefits:
✅ +5-10% Dice improvement on external datasets
✅ Multi-scanner robustness
✅ Handles real-world acquisition variations
✅ Prevents overfitting to single-center data
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import numpy as np, torch
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, EnsureTyped,
    TransposeD, NormalizeIntensityd,
    RandCropByPosNegLabeld, CropForegroundd, RandFlipd, RandAffined,
    RandGaussianNoised, RandGaussianSmoothd, RandAdjustContrastd,
    # nnUNet v2 augmentations
    RandScaleIntensityd, RandShiftIntensityd, RandCoarseDropoutd,
    RandCoarseShuffled, RandSimulateLowResolutiond, RandKSpaceSpikeNoised,
    RandRicianNoised, RandGibbsNoised, RandHistogramShiftd
)
from monai.data.image_reader import ITKReader

from preprocessing.monai.transformation.label_binary_transformation import BinarizeLabeld
from preprocessing.monai.transformation.load_with_sitk import SimpleITKRASReader

# --- Common pre-processing (load + orient + spacing + layout) ---
def get_common_prep_processing(target_spacing:(int,int,int)=(1.0, 1.0, 2.0)):
    return [
        # image -> (H,W,D) + meta
        LoadImaged(keys=["image"], reader=ITKReader, image_only=False),
        # label -> (H,W,D) + meta (via SITK)
        LoadImaged(keys=["label"], reader=SimpleITKRASReader, image_only=False),
        # -> (1,H,W,D)
        EnsureChannelFirstd(keys=["image","label"], channel_dim="no_channel"),
        EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.uint8), track_meta=True),
        Orientationd(keys=["image","label"], axcodes="RAS"),
        Spacingd(keys=["image","label"], pixdim=target_spacing, mode=("bilinear","nearest")),
        # Finalize to (C,D,H,W) for the rest of the pipeline / model:
        # # (C,H,W,D) -> (C,D,H,W)
        TransposeD(keys=["image","label"], indices=(0, 3, 1, 2)),
    ]

# preprocessing : label binary
def convert_binary_label(label:list[int]=[1, 2]):
    """
    Convert multi-class labels to binary segmentation.

    For PANTHER dataset Phase 1 (organ segmentation):
    - Merge tumor (label=1) + pancreas tissue (label=2) → foreground (1)
    - Background (label=0) → background (0)

    This ensures the model learns the complete pancreas organ including tumors,
    not just pancreas tissue with holes where tumors are located.

    Args:
        label: List of label values to treat as foreground.
               Default [1, 2] for complete pancreas organ (tumor + tissue).

    Returns:
        List containing BinarizeLabeld transform.

    Examples:
        # Phase 1: Organ segmentation (pancreas + tumor)
        convert_binary_label([1, 2])

        # Phase 2: Tumor segmentation only
        convert_binary_label([1])

        # Alternative: Only pancreas tissue (NOT RECOMMENDED - creates holes)
        convert_binary_label([2])
    """
    return [BinarizeLabeld(
        keys=["label"],
        foreground_values=label  # label is already a list, don't wrap again
    )]

# preprocessing : normalize intensity
def normalize_intensity():
    return [NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True)]

def training_patch_crop(patch_size:(int,int,int)=(64, 160, 160),num_samples:int=6):
    # Margin = patch_size//2 + 1 per axis → guarantees cropped region >= patch_size
    # even for smallest possible foreground (1 voxel): 1 + 2*margin >= patch_size
    margin = [s // 2 + 1 for s in patch_size]
    return [
        # CropForegroundd(
        #     keys=["image", "label"],
        #     source_key="label",
        #     margin=margin,
        # ),
        RandCropByPosNegLabeld(
            keys=["image","label"], label_key="label",
            spatial_size=patch_size,
            pos=5, neg=1,
            num_samples=num_samples,
            image_key="image",
        )
    ]

def validation_patch_crop(patch_size:(int,int,int)=(64, 160, 160),num_samples:int=6):
    return [RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=4, neg=2,  #
            num_samples=num_samples,  # Fewer patches for validation
            allow_smaller=True,  # Handle cases where resampled depth < patch_size
        )]

def training_augmentations(patch_size:(int,int,int)=(64, 160, 160), modality:str="MRI",
                           include_low_res:bool=True):
    """
    nnUNet v2 augmentation pipeline for medical image segmentation.

    Full documentation: docs/nnunet_v2_augmentations_explained.md

    Args:
        patch_size: Spatial size (D, H, W)
        modality: "MRI" or "CT" (affects artifact simulation)
        include_low_res: Include RandSimulateLowResolutiond (default True).
            Set False for Task-1 (already anisotropic — low-res sim is redundant).

    Returns:
        List of augmentation transforms
    """
    transforms = [
        # ========== SPATIAL AUGMENTATIONS (nnUNet v2) ==========

        # 1. Mirroring: 50% per axis (doubles dataset, handles symmetry)
        RandFlipd(keys=["image","label"], prob=0.5, spatial_axis=[0]),  # Depth
        RandFlipd(keys=["image","label"], prob=0.5, spatial_axis=[1]),  # Height
        RandFlipd(keys=["image","label"], prob=0.5, spatial_axis=[2]),  # Width

        # 2. Rotation + Scaling: 30% (nnUNet v2 default)
        RandAffined(
            keys=["image","label"],
            prob=0.3,
            rotate_range=(np.deg2rad(30), np.deg2rad(30), np.deg2rad(30)),  # ±30° per axis
            scale_range=(0.3, 0.3, 0.3),    # [0.7, 1.3] range
            translate_range=(0, 0, 0),
            mode=("bilinear","nearest"),
            padding_mode="border",
            spatial_size=patch_size,
        ),

        # ========== INTENSITY AUGMENTATIONS (nnUNet v2) ==========

        # 3. Brightness - Additive: 15% (scanner calibration differences)
        RandShiftIntensityd(keys=["image"], prob=0.15, offsets=(-0.1, 0.1)),

        # 4. Brightness - Multiplicative: 15% (scanner gain variations)
        RandScaleIntensityd(keys=["image"], prob=0.15, factors=(0.75, 1.25)),

        # 5. Contrast - Gamma: 30% (MOST IMPORTANT! window/level variations)
        RandAdjustContrastd(keys=["image"], prob=0.3, gamma=(0.7, 1.5)),

        # 6. Gaussian Noise: 15% (low-dose CT, fast MRI robustness)
        RandGaussianNoised(keys=["image"], prob=0.15, mean=0.0, std=0.01),

        # 7. Gaussian Blur: 20% (scanner resolution differences)
        RandGaussianSmoothd(
            keys=["image"], prob=0.2,
            sigma_x=(0.5, 1.5), sigma_y=(0.5, 1.5), sigma_z=(0.5, 1.5)
        ),
    ]

    # ========== ADVANCED AUGMENTATIONS (nnUNet v2) ==========

    # 8. Low-Res Simulation: 25% (multi-scanner robustness - CRITICAL!)
    # Skipped for Task-1: data is already anisotropic (Z~3mm vs XY~1mm),
    # so simulating low-res would be redundant/harmful.
    if include_low_res:
        transforms.append(
            RandSimulateLowResolutiond(keys=["image"], prob=0.25, zoom_range=(0.5, 1.0))
        )

    # 9. Histogram Shift: 10% (multi-site intensity distribution differences)
    # RandHistogramShiftd(keys=["image"], prob=0.1, num_control_points=10),

    # ========== MRI-SPECIFIC AUGMENTATIONS (nnUNet v2) ==========
    # Only applied if modality == "MRI"

    # 10. Gibbs Ringing: 10% (k-space truncation artifacts)
    # RandGibbsNoised(keys=["image"], prob=0.1 if modality.upper() == "MRI" else 0.0, alpha=(0.0, 0.5)),

    # 11. K-Space Spike: 10% (motion/hardware ghosting artifacts)
    # RandKSpaceSpikeNoised(
    #     keys=["image"],
    #     prob=0.1 if modality.upper() == "MRI" else 0.0,
    #     intensity_range=(0.0, 0.05)
    # ),
    #
    # # 12. Rician Noise: 10% (MRI magnitude noise model)
    # RandRicianNoised(
    #     keys=["image"],
    #     prob=0.1 if modality.upper() == "MRI" else 0.0,
    #     mean=0.0, std=0.005
    # ),

    return transforms


def get_complete_training_transformations(patch_size:(int,int,int)=(64, 160, 160),
                                          target_spacing:(int,int,int)=(1.0, 1.0, 2.0),
                                          num_sample:int=8,
                                          label:list[int]=None,
                                          modality:str="MRI",
                                          enable_augmentation:bool=True):
    """
    Complete training pipeline with nnUNet v2 augmentations.

    Args:
        patch_size: Spatial size for random crops (D, H, W)
        target_spacing: Target voxel spacing (Z, X, Y)
        num_sample: Number of patches per image
        label: Foreground label values for binary conversion
        modality: "MRI" or "CT" (affects augmentation artifacts)
        enable_augmentation: Whether to apply data augmentation (set False for overfit tests)

    Returns:
        Composed transform pipeline
    """
    pre = get_common_prep_processing(target_spacing)
    binary_conversion = convert_binary_label(label)
    intensity_norm = normalize_intensity()
    patch_selection = training_patch_crop(patch_size, num_sample)
    if enable_augmentation:
        augmentation = training_augmentations(patch_size, modality=modality)
        return Compose(pre + binary_conversion + intensity_norm + patch_selection + augmentation)
    else:
        return Compose(pre + binary_conversion + intensity_norm + patch_selection)


def get_complete_validation_transformations(patch_size:(int,int,int)=(64, 160, 160),
                                       target_spacing:(int,int,int)=(1.0, 1.0, 2.0),
                                       label:list[int]=None, enable_crop=False, num_sample:int=8):
    pre = get_common_prep_processing(target_spacing)
    binary_conversion = convert_binary_label(label)
    intensity_norm = normalize_intensity()
    if enable_crop :
        patch_selection =  validation_patch_crop(patch_size,num_sample)
        return Compose(pre + binary_conversion + intensity_norm + patch_selection)
    else :
        return Compose(pre + binary_conversion + intensity_norm)