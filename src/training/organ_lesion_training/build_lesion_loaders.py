"""
Build MONAI pipelines and loaders for Phase 2 lesion ROI training with teacher forcing.

Two-stage pipeline:
1. Full volume loading & geometry standardization (cached)
2. ROI extraction + patch sampling + augmentation (per-iteration)
"""

from __future__ import annotations
from typing import List, Dict, Optional, Tuple
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    EnsureTyped, ScaleIntensityRanged, RandCropByPosNegLabeld,
    RandFlipd, RandAffined, RandGaussianNoised, MapTransform
)
from monai.data import CacheDataset, DataLoader
from monai.data.image_reader import ITKReader
from monai.config import KeysCollection
import torch
import numpy as np

from .transforms_lesion_roi import OrganMaskOrPredictd, CropToOrganROId
from preprocessing.monai.transformation.load_with_sitk import SimpleITKRASReader
from preprocessing.monai.transformation.label_binary_transformation import BinarizeLabeld


class AdaptiveRandCropByPosNegLabeld(MapTransform):
    """
    Adaptive patch cropping that handles small ROIs gracefully.

    If ROI size < patch_size in any dimension, uses whole ROI instead of cropping.
    Otherwise, applies standard RandCropByPosNegLabeld.
    """

    def __init__(
        self,
        keys: KeysCollection,
        label_key: str,
        spatial_size: Tuple[int, int, int],
        pos: int = 3,
        neg: int = 1,
        num_samples: int = 4,
        image_key: str = "image",
        image_threshold: float = 0.0,
        allow_smaller: bool = True,
    ):
        super().__init__(keys, allow_missing_keys=False)
        self.label_key = label_key
        self.spatial_size = spatial_size
        self.num_samples = num_samples
        self.allow_smaller = allow_smaller

        # Create the actual crop transform
        self.crop_transform = RandCropByPosNegLabeld(
            keys=keys,
            label_key=label_key,
            spatial_size=spatial_size,
            pos=pos,
            neg=neg,
            num_samples=num_samples,
            image_key=image_key,
            image_threshold=image_threshold,
        )

    def __call__(self, data):
        d = dict(data)

        # Check if label exists and get its shape
        if self.label_key not in d:
            # No label, just return data as-is
            return d

        label_shape = d[self.label_key].shape[1:]  # Skip channel dimension

        # Check if ROI is too small for patch cropping
        can_crop = all(s >= p for s, p in zip(label_shape, self.spatial_size))

        if can_crop:
            # ROI is large enough, apply patch cropping
            return self.crop_transform(d)
        else:
            # ROI is too small, use whole ROI (no cropping)
            # Rename label to match expected output key
            if "label" not in d and self.label_key != "label":
                d["label"] = d[self.label_key]

            # Return single sample (whole ROI)
            return [d]


def build_lesion_roi_transforms(
    organ_model: torch.nn.Module,
    pixdim: Tuple[float,float,float] = (1.0, 1.0, 2.0),
    patch_size: Tuple[int,int,int] = (64,192,192),
    num_samples: int = 4,
    teacher_forcing_ratio: float = 1.0,
    roi_margin: Tuple[int,int,int] = (16,32,32),
    min_roi_size: Tuple[int,int,int] = (64,96,96),
    device: str = "cpu",
    use_aug: bool = True,
):
    """
    Build two-stage transform pipeline for lesion ROI training.

    Stage 1: Load full volume and standardize geometry (for caching)
    Stage 2: ROI extraction + patch sampling + augmentation (per-iteration)

    Args:
        organ_model: Trained organ detection model (eval mode)
        pixdim: Target voxel spacing (Z, Y, X) in mm
        patch_size: Patch size for training (D, H, W)
        num_samples: Number of patches to sample per volume
        teacher_forcing_ratio: Probability of using GT organ mask
        roi_margin: Margin around organ bbox (D, H, W)
        min_roi_size: Minimum ROI size (D, H, W)
        device: Device for organ model ("cpu" safe with workers)
        use_aug: Enable data augmentation

    Returns:
        (full_volume_tx, roi_patch_tx): Two-stage transform pipeline
    """

    # ========================================================================
    # STAGE 1: Full Volume Loading & Geometry Standardization
    # ========================================================================
    # This stage is cached to avoid repeated I/O and resampling
    full_volume_tx = Compose([
        # Use ITKReader for images
        LoadImaged(
            keys=["image"],
            reader=ITKReader,
            image_only=False
        ),
        # Use SimpleITKRASReader for labels (handles signed char pixel type)
        LoadImaged(
            keys=["organ_label", "lesion_label"],
            reader=SimpleITKRASReader,
            image_only=False
        ),
        # Binarize labels: organ_label keeps organ (2), lesion_label keeps lesion (1)
        BinarizeLabeld(
            keys=["organ_label"],
            foreground_values=[2,1]  # Keep only organ pixels
        ),
        BinarizeLabeld(
            keys=["lesion_label"],
            foreground_values=[1]  # Keep only lesion pixels
        ),
        EnsureChannelFirstd(
            keys=["image", "organ_label", "lesion_label"],
            channel_dim="no_channel"
        ),
        Orientationd(
            keys=["image", "organ_label", "lesion_label"],
            axcodes="RAS"
        ),
        Spacingd(
            keys=["image", "organ_label", "lesion_label"],
            pixdim=pixdim,
            mode=("bilinear", "nearest", "nearest"),
        ),
        # Intensity normalization (adapt to your dataset)
        ScaleIntensityRanged(
            keys=["image"],
            a_min=-1000,
            a_max=1000,
            b_min=0.0,
            b_max=1.0,
            clip=True
        ),
        EnsureTyped(
            keys=["image", "organ_label", "lesion_label"],
            dtype=(torch.float32, torch.uint8, torch.uint8),
            track_meta=True
        ),
    ])

    # ========================================================================
    # STAGE 2: ROI Extraction + Patch Sampling + Augmentation
    # ========================================================================
    roi_ops = [
        # Teacher forcing: decide GT vs predicted organ mask
        OrganMaskOrPredictd(
            keys=["image", "organ_label"],
            organ_model=organ_model,
            teacher_forcing_ratio=teacher_forcing_ratio,
            device=device,
            dilate=True,
            dilate_r=(1,3,3),
            out_key="organ_mask",
        ),
        # Crop to organ ROI with fixed size (enables batching)
        CropToOrganROId(
            keys=("image", "lesion_label", "organ_mask"),
            margin=roi_margin,
            min_size=min_roi_size,
            fallback_center_crop=True,
            force_size=patch_size,  # Enforce fixed size for batching
            pad_value_image=0.0,
            pad_value_label=0,
        ),
        # Adaptive patch sampling: uses whole ROI if too small for patches
        AdaptiveRandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=patch_size,
            pos=6,  # 6:1 ratio favoring lesion-containing patches (expert recommendation)
            neg=1,
            num_samples=num_samples,
            image_key="image",
            image_threshold=0.0,
            allow_smaller=True,
        ),
    ]

    # Data augmentation
    if use_aug:
        roi_ops += [
            RandFlipd(
                keys=["image", "label"],
                prob=0.2,
                spatial_axis=0
            ),
            RandFlipd(
                keys=["image", "label"],
                prob=0.2,
                spatial_axis=1
            ),
            RandFlipd(
                keys=["image", "label"],
                prob=0.2,
                spatial_axis=2
            ),
            RandAffined(
                keys=["image", "label"],
                prob=0.15,
                rotate_range=(0.0, 0.0, 0.35),  # Only rotate in-plane
                scale_range=(0.05, 0.05, 0.05),
                mode=("bilinear", "nearest"),
                padding_mode="border",
            ),
            RandGaussianNoised(
                keys=["image"],
                prob=0.15,
                mean=0.0,
                std=0.02
            ),
        ]

    # Final type conversion
    roi_patch_tx = Compose(roi_ops + [
        EnsureTyped(
            keys=["image", "label"],
            dtype=(torch.float32, torch.long),
            track_meta=False
        )
    ])

    return full_volume_tx, roi_patch_tx


def build_lesion_roi_loaders(
    train_files: List[Dict],
    val_files: List[Dict],
    organ_model: torch.nn.Module,
    batch_size: int = 2,
    num_workers: int = 4,
    pixdim: Tuple[float,float,float] = (1.0, 1.0, 2.0),
    patch_size: Tuple[int,int,int] = (64, 192, 192),
    train_num_samples: int = 4,
    val_num_samples: int = 2,
    teacher_forcing_ratio_train: float = 1.0,
    teacher_forcing_ratio_val: float = 1.0,
    roi_margin: Tuple[int,int,int] = (16, 32, 32),
    min_roi_size: Tuple[int,int,int] = (64, 192, 192),
    device: str = "cpu",
    use_aug: bool = True,
    cache_rate: float = 0.2,
):
    """
    Build train and validation DataLoaders for Phase 2 lesion ROI training.

    Uses two-stage pipeline:
    1. CacheDataset caches full volumes after geometry standardization
    2. ROI extraction + patching applied per-iteration

    Args:
        train_files: List of dicts with keys ["image", "organ_label", "lesion_label"]
        val_files: List of dicts with keys ["image", "organ_label", "lesion_label"]
        organ_model: Trained organ detection model
        batch_size: Batch size
        num_workers: DataLoader workers (forced to 0 if device="cuda")
        pixdim: Target voxel spacing (Z, Y, X) in mm
        patch_size: Training patch size (D, H, W)
        train_num_samples: Patches per volume (training)
        val_num_samples: Patches per volume (validation)
        teacher_forcing_ratio_train: GT ratio for training
        teacher_forcing_ratio_val: GT ratio for validation
        roi_margin: Margin around organ bbox (D, H, W)
        min_roi_size: Minimum ROI size (D, H, W)
        device: Device for organ model ("cpu" is safe with workers)
        use_aug: Enable augmentation (training only)
        cache_rate: Fraction of dataset to cache [0, 1]

    Returns:
        (train_loader, val_loader): DataLoader instances

    Note:
        If device="cuda" for organ_model, num_workers will be forced to 0
        to avoid CUDA-in-fork issues with multiprocessing.
    """

    # Build transforms for train and val
    full_tx_train, roi_tx_train = build_lesion_roi_transforms(
        organ_model=organ_model,
        pixdim=pixdim,
        patch_size=patch_size,
        num_samples=train_num_samples,
        teacher_forcing_ratio=teacher_forcing_ratio_train,
        roi_margin=roi_margin,
        min_roi_size=min_roi_size,
        device=device,
        use_aug=use_aug,
    )

    full_tx_val, roi_tx_val = build_lesion_roi_transforms(
        organ_model=organ_model,
        pixdim=pixdim,
        patch_size=patch_size,
        num_samples=val_num_samples,
        teacher_forcing_ratio=teacher_forcing_ratio_val,
        roi_margin=roi_margin,
        min_roi_size=min_roi_size,
        device=device,
        use_aug=False,  # No augmentation for validation
    )

    # Stage 1: Cache full volumes (geometry standardization)
    train_base = CacheDataset(
        train_files,
        transform=full_tx_train,
        cache_rate=cache_rate,
        num_workers=0  # Use 0 for caching to avoid issues
    )
    val_base = CacheDataset(
        val_files,
        transform=full_tx_val,
        cache_rate=cache_rate,
        num_workers=0
    )

    # Stage 2: Wrap with ROI transform adapter
    # This applies ROI extraction + patching per-iteration
    class _ROIPipelineDataset(torch.utils.data.Dataset):
        """Lightweight adapter to apply ROI transform on cached data."""
        def __init__(self, base_dataset, roi_transform):
            self.base_dataset = base_dataset
            self.roi_transform = roi_transform

        def __len__(self):
            return len(self.base_dataset)

        def __getitem__(self, idx):
            return self.roi_transform(self.base_dataset[idx])

    train_ds = _ROIPipelineDataset(train_base, roi_tx_train)
    val_ds = _ROIPipelineDataset(val_base, roi_tx_val)

    # Force num_workers=0 if using CUDA for organ model
    # (avoids CUDA-in-fork errors with multiprocessing)
    if device.startswith("cuda"):
        num_workers = 0

    # Build DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    return train_loader, val_loader
