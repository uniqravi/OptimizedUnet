"""
Benchmark Dataset Registry.

Verified against production configs and actual Colab data paths:
  - panther_t1 → task1_organ_config.yaml + run_task1_organ_training.py
  - panther_t2 → organ_with_res_adamw.yaml + run_organ_training.py
  - uw_madison → uw_madison_gi_tract.yaml + run_uw_madison_training.py

Colab data paths used in production:
  Task-1:  image_dir = .../pantherData/ImagesTr
           label_dir = .../pantherData/LabelsTr
  Task-2:  image_dir = .../data/image        (non-standard, NOT ImagesTr/)
           label_dir = .../data/label        (non-standard, NOT LabelsTr/)

Key differences between Task-1 and Task-2:
  1. File naming:
       Task-1: {id}_{scan}_0000.mha → label {id}_{scan}.mha   (10000_0001_0000.mha)
       Task-2: {id}_0000.mha        → label {id}.mha           (pancreas_001_0000.mha)
  2. Transforms:
       Task-1: ITKReader for BOTH image+label + SelectItemsd (avoids H/W swap bug)
       Task-2: get_complete_training_transformations (SimpleITKRASReader)
  3. Label foreground values:
       Task-1: [2, 1]  (pancreas=2, lesion=1 — both are foreground for organ detection)
       Task-2: [2]     (pancreas only)
  4. Spacing:
       Task-1: target_spacing=(1.0, 1.0, 3.0)   Z native ~3mm
       Task-2: target_spacing=(1.0, 1.0, 2.0)   Z native ~2mm
"""

import json
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from monai.data import CacheDataset, list_data_collate

# ─── Path setup ─────────────────────────────────────────────────────────────
_src = Path(__file__).resolve().parent.parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

# Task-2 transforms (SimpleITKRASReader-based)
from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations,
)
# UW-Madison transforms
from preprocessing.uw_madison_transforms import (
    get_uw_training_transforms,
    get_uw_validation_transforms,
)
# Task-1 transforms (ITKReader for both keys — avoids H/W swap on Task-1 data)
from preprocessing.task1_transforms import (
    get_task1_training_transforms,
    get_task1_validation_transforms,
)
from preprocessing.monai.transformation.label_binary_transformation import BinarizeLabeld


# ─── Dataset metadata ─────────────────────────────────────────────────────────
# Values verified against production YAML configs.

DATASET_META = {
    "panther_t1": {
        "num_classes":    2,
        "is_multilabel":  False,
        "class_names":    ["background", "pancreas"],
        # Source: run_task1_organ_training.py line 236 → label=[2, 1]
        "label_values":   [2, 1],
        "target_spacing": (1.0, 1.0, 3.0),
        "description":    "PANTHER Task-1: T1-weighted MRI, 92 cases, pancreas+lesion",
        # Colab paths used in production
        "colab_image_dir": (
            "/content/drive/MyDrive/AI_ML_CLass/Research/"
            "MRIRealTimeCancerSegment/data/pantherData/ImagesTr"
        ),
        "colab_label_dir": (
            "/content/drive/MyDrive/AI_ML_CLass/Research/"
            "MRIRealTimeCancerSegment/data/pantherData/LabelsTr"
        ),
    },
    "panther_t2": {
        "num_classes":    2,
        "is_multilabel":  False,
        "class_names":    ["background", "pancreas"],
        # Source: train_unet_pancreas.py line 145 → label=2
        "label_values":   [2,1],
        "target_spacing": (1.0, 1.0, 2.0),
        "description":    "PANTHER Task-2: T2-weighted MRI-LINAC, 52 cases, pancreas",
        # Task-2 uses non-standard directory names (image/ label/, not ImagesTr/ LabelsTr/)
        "colab_image_dir": (
            "/content/drive/MyDrive/AI_ML_CLass/Research/"
            "MRIRealTimeCancerSegment/data/image"
        ),
        "colab_label_dir": (
            "/content/drive/MyDrive/AI_ML_CLass/Research/"
            "MRIRealTimeCancerSegment/data/label"
        ),
    },
    "uw_madison": {
        "num_classes":    3,
        "is_multilabel":  True,
        "class_names":    ["large_bowel", "small_bowel", "stomach"],
        "label_values":   None,
        "target_spacing": None,
        # EDA-derived from uw_madison_gi_tract.yaml: bce_pos_weight: [12.01, 12.56, 16.90]
        "bce_pos_weight": [12.01, 12.56, 16.90],
        "description":    "UW-Madison GI Tract: 274 scans, 3-class multi-label",
        "colab_image_dir": None,   # set via data_dir + data_dicts.json
        "colab_label_dir": None,
    },
}

SUPPORTED_DATASETS = list(DATASET_META.keys())


# ─── Data dict builders ──────────────────────────────────────────────────────

def _build_panther_dicts(image_dir: Path, label_dir: Path, task: str) -> list:
    """
    Build MONAI data dicts for a PANTHER dataset.

    task="t1": {id}_{scan}_0000.mha → {id}_{scan}.mha  (strips _0000 suffix)
    task="t2": {id}_0000.mha        → {id}.mha          (strips _0000 suffix)

    Both tasks use removesuffix("_0000") — the difference is only in how many
    underscore-separated tokens are in the base stem.
    """
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    image_files = sorted(image_dir.glob("*_0000.mha"))
    if not image_files:
        raise FileNotFoundError(f"No *_0000.mha files found in {image_dir}")

    dicts = []
    for img_path in image_files:
        label_stem = img_path.stem.removesuffix("_0000")
        label_path = label_dir / f"{label_stem}.mha"
        if label_path.exists():
            dicts.append({"image": str(img_path), "label": str(label_path)})
        else:
            print(f"  [WARN] Label not found: {label_path.name}, skipping.")

    print(f"  Found {len(dicts)} matched image-label pairs (task {task.upper()})")
    return dicts


def _get_uw_madison_dicts(data_dir: Path) -> list:
    """Load UW-Madison data_dicts.json produced by uw_madison_preprocessing."""
    json_path = data_dir / "data_dicts.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"data_dicts.json not found in: {data_dir}\n"
            "Run preprocessing first:\n"
            "  python -m preprocessing.uw_madison_preprocessing "
            "--data_dir /path/to/raw --output_dir /path/to/uw_madison_prepared"
        )
    with open(json_path) as f:
        return json.load(f)


# ─── Main API ─────────────────────────────────────────────────────────────────

def get_dataset(
    name: str,
    patch_size: tuple,
    # Provide EITHER data_dir (root) OR image_dir + label_dir directly
    data_dir:  Optional[str] = None,
    image_dir: Optional[str] = None,
    label_dir: Optional[str] = None,
    batch_size: int = 2,
    num_samples: int = 6,
    train_val_split: float = 0.8,
    num_workers: int = 4,
    seed: int = 42,
    val_only: bool = False,
) -> Tuple[DataLoader, DataLoader, dict]:
    """
    Load a benchmark dataset.

    Path resolution:
      - If image_dir + label_dir are given, use them directly.
      - If only data_dir is given:
          panther_t1 → data_dir/ImagesTr + data_dir/LabelsTr
          panther_t2 → data_dir/ImagesTr + data_dir/LabelsTr
          uw_madison → data_dir (root, reads data_dicts.json)
      - If neither is given, falls back to DATASET_META colab_image_dir/colab_label_dir.

    Returns:
        (train_loader, val_loader, meta)
    """
    if name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from: {SUPPORTED_DATASETS}")

    meta = dict(DATASET_META[name])

    # ── Resolve image/label paths ─────────────────────────────────────────────
    if image_dir and label_dir:
        _image_dir = Path(image_dir)
        _label_dir = Path(label_dir)
    elif data_dir:
        _root = Path(data_dir)
        if name == "uw_madison":
            _image_dir = _root     # UW-Madison uses data_dir directly for json
            _label_dir = _root
        else:
            _image_dir = _root / "ImagesTr"
            _label_dir = _root / "LabelsTr"
    elif meta.get("colab_image_dir"):
        # Fallback to hardcoded Colab paths from DATASET_META
        _image_dir = Path(meta["colab_image_dir"])
        _label_dir = Path(meta["colab_label_dir"])
        print(f"  [INFO] Using Colab default paths from DATASET_META.")
    else:
        raise ValueError(
            f"Provide data_dir or image_dir+label_dir for dataset '{name}'"
        )

    print(f"\n[Dataset: {name}]")
    print(f"  image_dir : {_image_dir}")
    print(f"  label_dir : {_label_dir}")
    print(f"  Patch size: {patch_size} | Batch: {batch_size}")

    # ── Build data dicts ──────────────────────────────────────────────────────
    if name == "panther_t1":
        all_dicts = _build_panther_dicts(_image_dir, _label_dir, task="t1")
    elif name == "panther_t2":
        all_dicts = _build_panther_dicts(_image_dir, _label_dir, task="t2")
    else:
        all_dicts = _get_uw_madison_dicts(_image_dir)

    # ── Deterministic train / val split ──────────────────────────────────────
    # Sequential split: first 80% → train, last 20% → val (no shuffling)
    split_idx   = int(len(all_dicts) * train_val_split)
    train_dicts = all_dicts[:split_idx]
    val_dicts   = all_dicts[split_idx:]

    meta["num_train"]    = len(train_dicts)
    meta["num_val"]      = len(val_dicts)
    meta["dataset_name"] = name
    meta["patch_size"]   = patch_size

    print(f"  Split: {len(train_dicts)} train | {len(val_dicts)} val")

    # ── Build transforms ──────────────────────────────────────────────────────
    if name == "panther_t1":
        train_tfm = get_task1_training_transforms(
            patch_size=patch_size,
            target_spacing=meta["target_spacing"],
            num_sample=num_samples,
            label=meta["label_values"],
        )
        val_tfm = get_task1_validation_transforms(
            target_spacing=meta["target_spacing"],
            label=meta["label_values"],
        )

    elif name == "panther_t2":
        train_tfm = get_complete_training_transformations(
            patch_size=patch_size,
            target_spacing=meta["target_spacing"],
            num_sample=num_samples,
            label=meta["label_values"],
        )
        val_tfm = get_complete_validation_transformations(
            patch_size=patch_size,
            target_spacing=meta["target_spacing"],
            label=meta["label_values"],
            enable_crop=False,
        )

    else:  # uw_madison
        # augmentation_preset="strong" per uw_madison_gi_tract.yaml
        train_tfm = get_uw_training_transforms(
            patch_size=patch_size,
            num_sample=num_samples,
            enable_augmentation=True,
            augmentation_preset="strong",
            class_balanced=True,
            crop_class_probs=[0.25, 0.27, 0.48],
        )
        val_tfm = get_uw_validation_transforms(
            patch_size=patch_size,
            enable_crop=False,
        )

    # ── CacheDatasets ─────────────────────────────────────────────────────────
    # val_only=True: skip train dataset entirely (used by evaluate_benchmark.py)
    # to avoid loading and caching training data into memory unnecessarily.
    if val_only:
        train_loader = None
    else:
        train_ds = CacheDataset(
            data=train_dicts, transform=train_tfm,
            cache_rate=1.0, num_workers=num_workers,
        )
        loader_kwargs = {}
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"]    = 2
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, collate_fn=list_data_collate,
            pin_memory=True, drop_last=True, **loader_kwargs,
        )

    val_ds = CacheDataset(
        data=val_dicts, transform=val_tfm,
        cache_rate=1.0, num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=1, shuffle=False,
        num_workers=0, collate_fn=list_data_collate, pin_memory=True,
    )

    return train_loader, val_loader, meta
