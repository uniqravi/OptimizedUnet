"""
PANTHER Task-1 Preprocessing & Augmentation Pipeline.

Task-1 differences from Task-2 (pipline_tranformation.py):
  - Both image AND label are loaded with ITKReader (not SimpleITKRASReader).
    SimpleITKRASReader double-reorients Task-1 data and causes an H/W axis swap.
  - SelectItemsd is applied at the end to strip inconsistent .mha metadata
    headers before collation.
  - Low-resolution simulation is omitted from augmentation because Task-1 data
    is already anisotropic (Z ~3 mm vs XY ~1 mm).

Augmentation list is shared with Task-2 via training_augmentations(include_low_res=False).
"""

import torch
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    Orientationd,
    Spacingd,
    TransposeD,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    SelectItemsd,
)
from monai.data.image_reader import ITKReader

from preprocessing.monai.transformation.label_binary_transformation import BinarizeLabeld
from preprocessing.pipline_tranformation import training_augmentations


def get_task1_common_preprocessing(target_spacing=(1.0, 1.0, 2.0)):
    """Load → orient → resample → transpose to (C, D, H, W).

    Uses ITKReader for BOTH image and label to avoid the H/W axis swap that
    SimpleITKRASReader causes on Task-1's inconsistent .mha headers.
    """
    return [
        LoadImaged(keys=["image"], reader=ITKReader, image_only=False),
        LoadImaged(keys=["label"], reader=ITKReader, image_only=False),
        EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
        EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.uint8), track_meta=True),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=target_spacing, mode=("bilinear", "nearest")),
        TransposeD(keys=["image", "label"], indices=(0, 3, 1, 2)),
    ]


def get_task1_training_transforms(
    patch_size=(64, 160, 160),
    target_spacing=(1.0, 1.0, 2.0),
    num_sample=6,
    label=None,
    enable_augmentation=True,
):
    """Full training pipeline for PANTHER Task-1.

    Args:
        patch_size: Random crop size (D, H, W).
        target_spacing: Voxel spacing after resampling (Z, X, Y).
        num_sample: Number of patches per volume.
        label: Foreground label values for binary conversion (e.g. [1, 2]).
        enable_augmentation: Set False for overfit / debug runs.
    """
    pre = get_task1_common_preprocessing(target_spacing)
    binary_conversion = [BinarizeLabeld(keys=["label"], foreground_values=label)]
    intensity_norm = [NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True)]

    patch_selection = [
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=5,
            neg=1,
            num_samples=num_sample,
            image_key="image",
        )
    ]

    augmentation = (
        training_augmentations(patch_size, include_low_res=False)
        if enable_augmentation
        else []
    )

    # SelectItemsd strips inconsistent .mha metadata before collation
    cleanup = [SelectItemsd(keys=["image", "label"])]

    return Compose(pre + binary_conversion + intensity_norm + patch_selection + augmentation + cleanup)


def get_task1_validation_transforms(target_spacing=(1.0, 1.0, 2.0), label=None):
    """Full-volume validation pipeline for PANTHER Task-1 (no cropping, no augmentation).

    SelectItemsd is included to strip inconsistent .mha metadata before MONAI
    collation — same reason as in training.
    """
    pre = get_task1_common_preprocessing(target_spacing)
    binary_conversion = [BinarizeLabeld(keys=["label"], foreground_values=label)]
    intensity_norm = [NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True)]
    cleanup = [SelectItemsd(keys=["image", "label"])]
    return Compose(pre + binary_conversion + intensity_norm + cleanup)
