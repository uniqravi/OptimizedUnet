"""
UW-Madison GI Tract: Preprocessing + Cropping + Augmentation (multi-label)

Verified label (.npy) format:
- shape: (3, D, H, W)
- dtype: uint8
- values: {0,1}
- channels are organs (NOT [bg, class1, class2...])

IMPORTANT (cropping correctness):
MONAI's map_binary_to_indices() does:
    if label.shape[0] > 1: label = label[1:]
So if you pass label_key="label" with C=3, it will DROP channel-0 when finding FG indices.
That means the organ in channel-0 is ignored for positive crop center sampling.
Fix: create label_union (1,D,H,W) = any-organ foreground, and crop using label_union.
"""

import numpy as np
import torch
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    EnsureTyped,
    NormalizeIntensityd,
    Lambdad,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandAffined,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandAdjustContrastd,
    RandScaleIntensityd,
    RandShiftIntensityd,
    RandSimulateLowResolutiond,
    MapTransform,
)

# ---------------------------------------------------------------------------
# Custom loader: loads a .npy file containing (3, D, H, W) multi-label masks
# ---------------------------------------------------------------------------
class LoadNpyLabeld(MapTransform):
    """
    Loads label from .npy.
    Expectation: saved as (3, D, H, W) with values {0,1} (or possibly {0,255} in some exports).
    """
    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            y = np.load(d[key])  # typically uint8 (3,D,H,W)
            d[key] = y
        return d


# ---------------------------------------------------------------------------
# Helper: create union label for cropping
# ---------------------------------------------------------------------------
class AddUnionLabeld(MapTransform):
    """
    Creates label_union = (any organ > 0) so cropping FG indices include ALL organs.

    Output:
      label_union: (1, D, H, W) float32 {0,1}
    """
    def __init__(self, label_key="label", out_key="label_union"):
        super().__init__([label_key])
        self.label_key = label_key
        self.out_key = out_key

    def __call__(self, data):
        d = dict(data)
        y = d[self.label_key]  # torch tensor after EnsureTyped: (3,D,H,W)

        # Union across channels -> (1,D,H,W)
        union = (y.sum(dim=0, keepdim=True) > 0).to(dtype=torch.float32)
        d[self.out_key] = union
        return d


class ClassBalancedRandCropd(MapTransform):
    """Per-patch class-balanced random cropping for multi-label segmentation.

    For each of num_samples patches, independently:
    1. Pick an organ channel based on class_probs
    2. Use that single channel as crop guide for center selection
    3. Crop image + label around that center

    Example with 6 patches and class_probs=[0.25, 0.27, 0.48]:
      patch 0: stomach     → centered on stomach voxel
      patch 1: large_bowel → centered on large_bowel voxel
      patch 2: stomach     → centered on stomach voxel
      patch 3: small_bowel → centered on small_bowel voxel
      patch 4: stomach     → centered on stomach voxel
      patch 5: large_bowel → centered on large_bowel voxel
    """

    def __init__(
        self,
        keys,
        label_key="label",
        spatial_size=(64, 192, 192),
        num_samples=6,
        class_probs=None,
        pos=0.85,
        neg=0.15,
        image_key=None,
    ):
        super().__init__(keys)
        self.label_key = label_key
        self.spatial_size = tuple(int(x) for x in spatial_size)
        self.num_samples = int(num_samples)
        self.class_probs = class_probs  # e.g. [0.25, 0.27, 0.48]
        self.pos = float(pos)
        self.neg = float(neg)
        self.image_key = image_key

    def __call__(self, data):
        d = dict(data)
        label = d[self.label_key]  # (C, D, H, W) e.g. (3, 144, 266, 266)
        C = label.shape[0]

        # Which classes have foreground in this volume?
        present = np.array(
            [(label[c].sum() > 0).item() for c in range(C)],
            dtype=np.float64,
        )

        # Build sampling probabilities
        if self.class_probs is not None:
            probs = np.array(self.class_probs, dtype=np.float64)
        else:
            probs = np.ones(C, dtype=np.float64)
        probs = probs * present  # zero out absent classes
        if probs.sum() > 0:
            probs /= probs.sum()
        else:
            probs = np.ones(C, dtype=np.float64) / C  # all-empty fallback

        results = []
        for _ in range(self.num_samples):
            # 1) Pick a class for this patch
            chosen = int(np.random.choice(C, p=probs))

            # 2) Build single-channel guide: (1, D, H, W)
            guide = label[chosen : chosen + 1].to(torch.float32)
            if guide.sum() == 0:
                # Fallback to union if selected class empty
                guide = (label.sum(dim=0, keepdim=True) > 0).to(torch.float32)

            # 3) Inject guide and crop 1 sample using MONAI
            d_temp = dict(d)
            d_temp["_crop_guide"] = guide

            cropper = RandCropByPosNegLabeld(
                keys=list(self.keys),
                label_key="_crop_guide",
                spatial_size=self.spatial_size,
                pos=self.pos,
                neg=self.neg,
                num_samples=1,
                image_key=self.image_key,
            )
            cropped_list = cropper(d_temp)  # list of 1 dict
            patch = cropped_list[0]
            patch.pop("_crop_guide", None)
            results.append(patch)

        return results


class RemoveKeysd:
    """Removes helper keys from dict safely."""
    def __init__(self, keys_to_remove):
        self.keys_to_remove = list(keys_to_remove)

    def __call__(self, data):
        d = dict(data)
        for k in self.keys_to_remove:
            d.pop(k, None)
        return d


# ---------------------------------------------------------------------------
# 1) Common preprocessing (train + val)
# ---------------------------------------------------------------------------
def get_uw_common_preprocessing():
    """
    Output after this stage:
      image: (1, D, H, W) float32, normalized
      label: (3, D, H, W) float32, binary {0,1}

    Steps:
    1) LoadImaged: stacks list of PNG paths -> (D,H,W)
    2) LoadNpyLabeld: loads (3,D,H,W)
    3) EnsureChannelFirstd for image -> (1,D,H,W)
    4) EnsureChannelFirstd for label -> keep (3,D,H,W)
    5) EnsureTyped -> torch.float32 tensors
    6) NormalizeIntensityd -> stable MRI-like normalization
    7) Binarize label -> protects if any file is {0,255} or has stray >1 values
    """
    return [
        # (A) Load volume: JSON provides list of PNG paths -> MONAI stacks to (D,H,W)
        LoadImaged(keys=["image"]),

        # (B) Load label: .npy -> (3,D,H,W)
        LoadNpyLabeld(keys=["label"]),

        # (C) Add channel for image: (D,H,W) -> (1,D,H,W)
        EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),

        # (D) Ensure label is channel-first (it already is, but keep explicit)
        EnsureChannelFirstd(keys=["label"], channel_dim=0),

        # (E) Convert to torch float32
        EnsureTyped(keys=["image"], dtype=torch.float32),
        EnsureTyped(keys=["label"], dtype=torch.float32),

        # (F) Normalize image: z-score on nonzero voxels, channel-wise
        #     (works well for MRI; more stable than x/x.max)
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),

        # (G) Ensure label is binary {0,1} float32
        #     If already {0,1} this changes nothing.
        #     If {0,255} it converts to {0,1}.
        Lambdad(keys=["label"], func=lambda y: (y > 0).to(torch.float32)),
    ]


# ---------------------------------------------------------------------------
# 2) Cropping (TRAIN) — union-guided to include channel-0 organ in sampling
# ---------------------------------------------------------------------------
def uw_training_patch_crop(
    patch_size=(64, 192, 192),
    num_samples=4,
    pos_sample_ratio=0.85,
    class_balanced=False,
    crop_class_probs=None,
):
    """
    Creates random patches with centers chosen from foreground/background.

    When class_balanced=False (default):
      Union-guided — all organs contribute equally to FG center pool.

    When class_balanced=True:
      Per-patch class selection — each patch independently picks an organ
      channel based on crop_class_probs, ensuring underrepresented organs
      (e.g. stomach) get proportional crop centers.
    """
    pos = float(pos_sample_ratio)
    neg = float(1.0 - pos_sample_ratio)

    if class_balanced:
        return [
            ClassBalancedRandCropd(
                keys=["image", "label"],
                label_key="label",
                spatial_size=patch_size,
                num_samples=num_samples,
                class_probs=crop_class_probs,
                pos=pos,
                neg=neg,
                image_key="image",
            ),
        ]

    # Default: union-guided (fixes MONAI channel-0 drop issue)
    return [
        AddUnionLabeld(label_key="label", out_key="label_union"),
        RandCropByPosNegLabeld(
            keys=["image", "label", "label_union"],
            label_key="label_union",
            spatial_size=patch_size,
            pos=pos,
            neg=neg,
            num_samples=num_samples,
            image_key="image",
        ),
        RemoveKeysd(keys_to_remove=["label_union"]),
    ]


# ---------------------------------------------------------------------------
# 3) Cropping (VAL) — same logic, allow_smaller for borders
# ---------------------------------------------------------------------------
def uw_validation_patch_crop(
    patch_size=(64, 192, 192),
    num_samples=4,
    pos_sample_ratio=0.85,
):
    pos = float(pos_sample_ratio)
    neg = float(1.0 - pos_sample_ratio)

    return [
        AddUnionLabeld(label_key="label", out_key="label_union"),
        RandCropByPosNegLabeld(
            keys=["image", "label", "label_union"],
            label_key="label_union",
            spatial_size=patch_size,
            pos=pos,
            neg=neg,
            num_samples=num_samples,
            allow_smaller=True,
        ),
        RemoveKeysd(keys_to_remove=["label_union"]),
    ]


# ---------------------------------------------------------------------------
# 4) Augmentations (TRAIN) — UW-safe (in-plane only, no depth mixing)
# ---------------------------------------------------------------------------
def uw_training_augmentations(
    patch_size=(64, 192, 192),
    preset: str = "light",
):
    """
    UW images are stacked 2D slices => keep slice order intact:
    - DO NOT flip along depth axis (axis 0 in (C,D,H,W))
    - DO NOT rotate/scale/translate across depth
    - Only in-plane (H,W) geometric changes + intensity changes
    """
    preset = (preset or "light").lower()
    if preset not in {"light", "strong"}:
        raise ValueError(f"preset must be 'light' or 'strong', got: {preset}")

    if preset == "light":
        affine_prob = 0.20
        rot_deg = 10
        scale = 0.08
        trans = 6
        inten_prob = 0.15
        noise_prob, noise_std = 0.10, 0.01
        smooth_prob = 0.10
    else:
        affine_prob = 0.35
        rot_deg = 17
        scale = 0.12
        trans = 10
        inten_prob = 0.25
        noise_prob, noise_std = 0.20, 0.015
        smooth_prob = 0.20

    rot = np.deg2rad(rot_deg)

    return [
        # -------------------- SPATIAL (IN-PLANE ONLY) --------------------
        # spatial_axis indices correspond to (D,H,W) in channel-first volume (C,D,H,W)
        # So H is axis=1, W is axis=2.
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=[1]),  # flip H
        RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=[2]),  # flip W

        # Affine: only rotate around Z (in-plane) and only scale/translate in H/W
        RandAffined(
            keys=["image", "label"],
            prob=affine_prob,
            rotate_range=(0.0, 0.0, rot),        # no depth tilt
            scale_range=(0.0, scale, scale),     # no depth scaling
            translate_range=(0, trans, trans),   # no depth translation
            mode=("bilinear", "nearest"),
            padding_mode="border",
            spatial_size=patch_size,
        ),

        # -------------------- INTENSITY --------------------
        RandShiftIntensityd(keys=["image"], prob=inten_prob, offsets=(-0.10, 0.10)),
        RandScaleIntensityd(keys=["image"], prob=inten_prob, factors=(0.90, 1.10)),
        RandAdjustContrastd(keys=["image"], prob=inten_prob, gamma=(0.8, 1.3)),

        RandGaussianNoised(keys=["image"], prob=noise_prob, mean=0.0, std=noise_std),

        # Smooth: keep sigma_z very small to avoid mixing slices
        RandGaussianSmoothd(
            keys=["image"],
            prob=smooth_prob,
            sigma_x=(0.5, 1.5),
            sigma_y=(0.5, 1.5),
            sigma_z=(0.0, 0.25),
        ),

        # -------------------- LOW-RES SIMULATION --------------------
        # Simulates lower-quality scanner data: downsample → upsample back
        # Teaches model to segment blurry inputs (multi-scanner robustness)
        RandSimulateLowResolutiond(
            keys=["image"],
            prob=0.25,
            zoom_range=(0.5, 1.0),
        ),
    ]


# ---------------------------------------------------------------------------
# 5) Full pipelines
# ---------------------------------------------------------------------------
def get_uw_training_transforms(
    patch_size=(64, 192, 192),
    num_sample=4,
    enable_augmentation=True,
    augmentation_preset: str = "light",
    pos_sample_ratio: float = 0.85,
    class_balanced: bool = False,
    crop_class_probs=None,
):
    """
    Train pipeline:
      preprocessing -> crop -> (optional) augmentation

    When class_balanced=True, each patch independently picks an organ channel
    based on crop_class_probs for center selection (per-patch diversity).
    """
    pre = get_uw_common_preprocessing()
    crop = uw_training_patch_crop(
        patch_size=patch_size,
        num_samples=num_sample,
        pos_sample_ratio=pos_sample_ratio,
        class_balanced=class_balanced,
        crop_class_probs=crop_class_probs,
    )

    if enable_augmentation:
        aug = uw_training_augmentations(patch_size, preset=augmentation_preset)
        return Compose(pre + crop + aug)

    return Compose(pre + crop)


def get_uw_validation_transforms(
    patch_size=(64, 192, 192),
    enable_crop=False,
    num_sample=4,
    pos_sample_ratio: float = 0.85,
):
    """
    Validation pipeline:
      preprocessing -> (optional) union-guided crop
    """
    pre = get_uw_common_preprocessing()
    if not enable_crop:
        return Compose(pre)

    crop = uw_validation_patch_crop(
        patch_size=patch_size,
        num_samples=num_sample,
        pos_sample_ratio=pos_sample_ratio,
    )
    return Compose(pre + crop)
