
#!/usr/bin/env python3
"""
Dataset analysis utilities for Chapter-4 (Section 4.2).

Supports:
  1) PANTHER / nnU-Net style MHA volumes: ImagesTr/*.mha, LabelsTr/*.mha
  2) UW-Madison GI prepared format: data_dicts.json + labels/*.npy + images/*.png list

Outputs a single JSON summary file with:
  - intensity statistics (global sampled histogram + per-volume summary)
  - spacing statistics
  - class/label distribution + imbalance
  - ROI size statistics (3D bounding boxes)
  - overlap/union analysis for multi-label UW dataset

Run examples:
  # PANTHER (mha)
  python examples/analyze_dataset_characteristics.py panther \
      --data_dir /path/to/PANTHER_Task2 \
      --out_json ./reports/panther_eda.json

  # UW prepared
  python examples/analyze_dataset_characteristics.py uw \
      --prepared_dir /path/to/uw_madison_prepared \
      --out_json ./reports/uw_eda.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
from tqdm import tqdm

# Optional imports (only needed for respective mode)
try:
    import SimpleITK as sitk
except Exception:
    sitk = None

try:
    from PIL import Image
except Exception:
    Image = None


def _np_stats(arr: np.ndarray, q: Tuple[int, ...] = (1, 5, 50, 95, 99)) -> Dict:
    arr = np.asarray(arr)
    out = {
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
    }
    for p in q:
        out[f"p{p}"] = float(np.percentile(arr, p))
    return out


def _vec_stats(vectors: np.ndarray, q: Tuple[int, ...] = (5, 50, 95)) -> Dict:
    """vectors: (N,3)"""
    vectors = np.asarray(vectors, dtype=np.float64)

    def tup(x) -> Tuple[float, float, float]:
        return tuple(float(i) for i in x.tolist())

    out = {
        "min": tup(vectors.min(axis=0)),
        "max": tup(vectors.max(axis=0)),
        "mean": tup(vectors.mean(axis=0)),
        "std": tup(vectors.std(axis=0)),
        "median": tup(np.median(vectors, axis=0)),
    }
    for p in q:
        out[f"p{p}"] = tup(np.percentile(vectors, p, axis=0))
    return out


def _bbox_3d(mask: np.ndarray) -> Optional[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]:
    """mask: (D,H,W) bool"""
    if not mask.any():
        return None
    coords = np.argwhere(mask)
    mn = coords.min(axis=0)
    mx = coords.max(axis=0)
    return (tuple(int(x) for x in mn), tuple(int(x) for x in mx))


def _bbox_size(mn: Tuple[int, int, int], mx: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (mx[0] - mn[0] + 1, mx[1] - mn[1] + 1, mx[2] - mn[2] + 1)


def _sample_voxels(arr: np.ndarray, max_samples: int, rng: random.Random) -> np.ndarray:
    flat = arr.reshape(-1)
    n = flat.size
    if n <= max_samples:
        return flat.astype(np.float32, copy=False)
    idx = rng.sample(range(n), k=max_samples)
    return flat[np.array(idx, dtype=np.int64)].astype(np.float32, copy=False)

def _estimate_resampled_shape_zyx(
    shape_zyx: Tuple[int, int, int],
    spacing_zyx: Tuple[float, float, float],
    target_spacing_zyx: Tuple[float, float, float],
) -> Tuple[int, int, int]:
    """
    Estimate new voxel shape after resampling to target spacing.
    Uses physical extent (mm) preserved approximately.
    """
    z, y, x = shape_zyx
    sz, sy, sx = spacing_zyx
    tz, ty, tx = target_spacing_zyx

    extent_z = z * sz
    extent_y = y * sy
    extent_x = x * sx

    nz = max(1, int(round(extent_z / tz)))
    ny = max(1, int(round(extent_y / ty)))
    nx = max(1, int(round(extent_x / tx)))
    return (nz, ny, nx)

def _resample_label_to_spacing_zyx(lbl_sitk, target_spacing_zyx: Tuple[float,float,float]) -> np.ndarray:
    """
    Resample a label image to target spacing using nearest neighbor interpolation.
    target_spacing_zyx: (Z,Y,X) in mm.
    Returns numpy array in (Z,Y,X).
    """
    # Convert to SimpleITK spacing order (X,Y,Z)
    target_xyz = (float(target_spacing_zyx[2]), float(target_spacing_zyx[1]), float(target_spacing_zyx[0]))
    original_xyz = lbl_sitk.GetSpacing()
    original_size = lbl_sitk.GetSize()  # (X,Y,Z)

    new_size = [
        int(round(original_size[i] * original_xyz[i] / target_xyz[i]))
        for i in range(3)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetOutputSpacing(target_xyz)
    resampler.SetSize(new_size)
    resampler.SetOutputOrigin(lbl_sitk.GetOrigin())
    resampler.SetOutputDirection(lbl_sitk.GetDirection())
    out = resampler.Execute(lbl_sitk)
    return sitk.GetArrayFromImage(out).astype(np.int16, copy=False)



# ---------------------------
# PANTHER (MHA) analysis
# ---------------------------

def analyze_panther(
    data_dir: Optional[Path] = None,
    image_dir: Optional[Path] = None,
    label_dir: Optional[Path] = None,
    organ_value: int = 2,
    lesion_value: int = 1,
    target_spacing_zyx: Optional[Tuple[float,float,float]] = None,
    max_voxel_samples_per_case: int = 200_000,
    max_total_voxel_samples: int = 5_000_000,
    seed: int = 1337,
) -> Dict:
    if sitk is None:
        raise RuntimeError("SimpleITK is required for PANTHER analysis. Please install SimpleITK.")

    # Support both:
    #  (a) nnU-Net style folders: <data_dir>/ImagesTr and <data_dir>/LabelsTr
    #  (b) custom folders passed explicitly via --image_dir / --label_dir
    if image_dir is None or label_dir is None:
        if data_dir is None:
            raise ValueError("Provide either data_dir (with ImagesTr/LabelsTr) or both image_dir and label_dir")
        img_dir = data_dir / "ImagesTr"
        lbl_dir = data_dir / "LabelsTr"
    else:
        img_dir = image_dir
        lbl_dir = label_dir

    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Image/Label directories not found: {img_dir} , {lbl_dir}")

    img_files = sorted(img_dir.glob("*.mha"))
    if len(img_files) == 0:
        raise ValueError(f"No .mha files found in {img_dir}")

    def case_id_from_img(p: Path) -> str:
        # Handles:
        #  - 10303_0000.mha -> 10303
        #  - 10000_0001_0000.mha -> 10000_0001
        s = p.stem
        if s.endswith("_0000"):
            s = s[:-5]
        return s

    case_to_img = {case_id_from_img(p): p for p in img_files}
    label_files = sorted(lbl_dir.glob("*.mha"))
    case_to_lbl = {p.stem: p for p in label_files}

    common_cases = sorted(set(case_to_img.keys()) & set(case_to_lbl.keys()))
    if len(common_cases) == 0:
        raise ValueError("No matching cases found between ImagesTr and LabelsTr. Check naming.")

    rng = random.Random(seed)

    spacing_list: List[Tuple[float, float, float]] = []
    shape_list: List[Tuple[int, int, int]] = []
    voxel_count_list: List[int] = []
    extent_mm_list: List[Tuple[float, float, float]] = []

    # Optional (only if target_spacing_zyx is provided)
    resampled_shape_list: List[Tuple[int, int, int]] = []
    resampled_voxel_count_list: List[int] = []
    per_case_intensity = []
    per_case_class_counts = []
    roi_sizes_organ = []
    roi_sizes_lesion = []
    global_samples: List[float] = []

    for cid in tqdm(common_cases, desc="PANTHER: scanning cases"):
        img_p = case_to_img[cid]
        lbl_p = case_to_lbl[cid]

        img = sitk.ReadImage(str(img_p))
        sp_xyz = img.GetSpacing()  # (X,Y,Z)
        spacing_list.append((sp_xyz[2], sp_xyz[1], sp_xyz[0]))  # store as (Z,Y,X)
        arr = sitk.GetArrayFromImage(img).astype(np.float32, copy=False)  # (Z,Y,X)
        shape_list.append(tuple(int(x) for x in arr.shape))
        # MRI image size analysis (native grid)
        shape_zyx = tuple(int(x) for x in arr.shape)  # (Z,Y,X)
        spacing_zyx = (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0]))  # (Z,Y,X)

        voxel_count_list.append(int(np.prod(shape_zyx)))
        extent_mm_list.append((shape_zyx[0] * spacing_zyx[0],
                               shape_zyx[1] * spacing_zyx[1],
                               shape_zyx[2] * spacing_zyx[2]))

        # Estimated size at training spacing (if provided)
        if target_spacing_zyx is not None:
            rs_shape = _estimate_resampled_shape_zyx(shape_zyx, spacing_zyx, target_spacing_zyx)
            resampled_shape_list.append(rs_shape)
            resampled_voxel_count_list.append(int(np.prod(rs_shape)))
        samp = _sample_voxels(arr, max_voxel_samples_per_case, rng)
        if len(global_samples) < max_total_voxel_samples:
            remaining = max_total_voxel_samples - len(global_samples)
            global_samples.extend(samp[:remaining].tolist())

        per_case_intensity.append({
            "case_id": cid,
            "shape_zyx": tuple(int(x) for x in arr.shape),
            "spacing_zyx": (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0])),
            "intensity": _np_stats(samp),
        })

        lbl_sitk = sitk.ReadImage(str(lbl_p))
        lbl = sitk.GetArrayFromImage(lbl_sitk).astype(np.int16, copy=False)
        uniq, cnt = np.unique(lbl, return_counts=True)
        cls_counts = {int(u): int(c) for u, c in zip(uniq, cnt)}
        per_case_class_counts.append({"case_id": cid, "counts": cls_counts, "num_voxels": int(lbl.size)})

        # ROI size analysis:
        # - voxel bbox at native spacing (always)
        # - optional voxel bbox at target spacing (if provided) so ROI sizes are comparable to training patch size
        organ_bbox = _bbox_3d(lbl == organ_value)
        if organ_bbox is not None:
            mn, mx = organ_bbox
            roi_sizes_organ.append(_bbox_size(mn, mx))

        lesion_bbox = _bbox_3d(lbl == lesion_value)
        if lesion_bbox is not None:
            mn, mx = lesion_bbox
            roi_sizes_lesion.append(_bbox_size(mn, mx))

        # Optional: compute ROI bbox sizes after resampling label to target spacing.
        # This is useful when you want ROI sizes in "training voxels" (same grid as your patch size).
        if target_spacing_zyx is not None:
            lbl_rs = _resample_label_to_spacing_zyx(lbl_sitk, target_spacing_zyx)
            # store in separate lists (created lazily)
            if 'roi_sizes_organ_rs' not in locals():
                roi_sizes_organ_rs = []
                roi_sizes_lesion_rs = []
            bb_o = _bbox_3d(lbl_rs == organ_value)
            if bb_o is not None:
                mn, mx = bb_o
                roi_sizes_organ_rs.append(_bbox_size(mn, mx))
            bb_l = _bbox_3d(lbl_rs == lesion_value)
            if bb_l is not None:
                mn, mx = bb_l
                roi_sizes_lesion_rs.append(_bbox_size(mn, mx))

    spacing_arr = np.array(spacing_list, dtype=np.float64)
    shapes_arr = np.array(shape_list, dtype=np.float64)
    voxel_counts_arr = np.array(voxel_count_list, dtype=np.float64)
    extent_mm_arr = np.array(extent_mm_list, dtype=np.float64)

    res_shapes_arr = np.array(resampled_shape_list, dtype=np.float64) if resampled_shape_list else None
    res_voxel_counts_arr = np.array(resampled_voxel_count_list,
                                    dtype=np.float64) if resampled_voxel_count_list else None

    global_samples_np = np.array(global_samples, dtype=np.float32)
    intensity_stats = _np_stats(global_samples_np)

    total_counts: Dict[int, int] = {}
    total_voxels = 0
    for d in per_case_class_counts:
        total_voxels += d["num_voxels"]
        for k, v in d["counts"].items():
            total_counts[k] = total_counts.get(k, 0) + v

    lesion_vox = total_counts.get(lesion_value, 0)
    organ_vox = total_counts.get(organ_value, 0)
    lesion_in_pancreas_ratio = float(lesion_vox / max(1, lesion_vox + organ_vox))

    roi_rs_block = None
    if target_spacing_zyx is not None and 'roi_sizes_organ_rs' in locals():
        roi_rs_block = {
            "target_spacing_zyx": list(target_spacing_zyx),
            "organ_bbox_size_voxels_stats": _vec_stats(np.array(roi_sizes_organ_rs, dtype=np.float64)) if roi_sizes_organ_rs else None,
            "lesion_bbox_size_voxels_stats": _vec_stats(np.array(roi_sizes_lesion_rs, dtype=np.float64)) if roi_sizes_lesion_rs else None,
        }

    return {
        "dataset": "PANTHER_MHA",
        "num_cases": len(common_cases),
        "spacing_zyx_stats": _vec_stats(spacing_arr),
        "shape_zyx_stats": _vec_stats(shapes_arr),
        "intensity_global_sampled": intensity_stats,
        "label_distribution": {
            "total_voxels": int(total_voxels),
            "voxel_counts_per_label": {str(k): int(v) for k, v in sorted(total_counts.items())},
            "foreground_ratio": float(1.0 - total_counts.get(0, 0) / max(1, total_voxels)),
            "lesion_in_pancreas_ratio": lesion_in_pancreas_ratio,
        },
        "roi_size_analysis": {
            "organ_value": int(organ_value),
            "lesion_value": int(lesion_value),
            "organ_bbox_size_voxels_stats": _vec_stats(np.array(roi_sizes_organ, dtype=np.float64)) if roi_sizes_organ else None,
            "lesion_bbox_size_voxels_stats": _vec_stats(np.array(roi_sizes_lesion, dtype=np.float64)) if roi_sizes_lesion else None,
            "roi_bbox_at_target_spacing": roi_rs_block,
        },
        "image_size_analysis": {
            "voxel_shape_zyx_stats": _vec_stats(shapes_arr),
            "voxel_count_stats": _np_stats(voxel_counts_arr),
            "physical_extent_mm_zyx_stats": _vec_stats(extent_mm_arr),

            # estimated after resampling to target spacing (useful for patch planning)
            "target_spacing_zyx_mm": list(target_spacing_zyx) if target_spacing_zyx is not None else None,
            "estimated_resampled_shape_zyx_stats": _vec_stats(res_shapes_arr) if res_shapes_arr is not None else None,
            "estimated_resampled_voxel_count_stats": _np_stats(
                res_voxel_counts_arr) if res_voxel_counts_arr is not None else None,
        },
        "examples": {
            "per_case_intensity_first10": per_case_intensity[:10],
            "per_case_label_counts_first10": per_case_class_counts[:10],
        },
        "notes": {
            "spacing_convention": "stored as (Z, Y, X) to match segmentation volume indexing",
            "roi_spacing_zyx": list(target_spacing_zyx) if target_spacing_zyx is not None else None,
            "input_dirs": {"image_dir": str(img_dir), "label_dir": str(lbl_dir)},
            "intensity_sampling": {
                "max_voxel_samples_per_case": int(max_voxel_samples_per_case),
                "max_total_voxel_samples": int(max_total_voxel_samples),
            },
        },
    }


# ---------------------------
# UW-Madison prepared analysis
# ---------------------------

_SLICE_RE = re.compile(r"slice_(\d+)_(\d+)_(\d+)_([\d.]+)_([\d.]+)\.png$")


def _parse_spacing_from_png(p: str) -> Tuple[float, float]:
    m = _SLICE_RE.search(Path(p).name)
    if not m:
        raise ValueError(f"Unexpected UW slice filename format: {p}")
    return float(m.group(4)), float(m.group(5))  # (spacingH, spacingW)


def analyze_uw(
    prepared_dir: Path,
    max_image_slices_sampled: int = 5000,
    seed: int = 1337,
) -> Dict:
    if Image is None:
        raise RuntimeError("Pillow is required for UW intensity analysis. Please install pillow.")

    data_dict_path = prepared_dir / "data_dicts.json"
    label_dir = prepared_dir / "labels"
    if not data_dict_path.exists() or not label_dir.exists():
        raise FileNotFoundError(f"Expected data_dicts.json and labels/ under {prepared_dir}")

    data_dicts = json.loads(data_dict_path.read_text())
    rng = random.Random(seed)

    spacing_hw = []
    label_shapes_seen = set()
    label_dtypes_seen = set()
    vol_shape_dhw: List[Tuple[int, int, int]] = []
    vol_voxel_counts: List[int] = []
    height_mm_list: List[float] = []
    width_mm_list: List[float] = []

    total_pos = np.zeros(3, dtype=np.int64)
    total_vox = 0
    union_pos = 0
    overlap_pos = 0

    per_volume_union_ratio = []
    per_volume_class_ratio = []  # list of (r0,r1,r2)

    bbox_sizes = {0: [], 1: [], 2: []}  # bbox size (D,H,W) per class

    sampled_intensities: List[float] = []
    remaining_slices = int(max_image_slices_sampled)

    for d in tqdm(data_dicts, desc="UW: scanning volumes"):
        img_paths = d["image"]
        lbl_path = Path(d["label"])

        sp_h, sp_w = _parse_spacing_from_png(img_paths[0])
        spacing_hw.append((sp_h, sp_w))

        # intensity: sample up to 3 slices per volume
        if remaining_slices > 0:
            k = min(3, len(img_paths), remaining_slices)
            picks = rng.sample(img_paths, k=k)
            for p in picks:
                im = np.array(Image.open(p), dtype=np.float32)
                sampled_intensities.extend(im.reshape(-1).tolist())
            remaining_slices -= k

        y = np.load(lbl_path)  # (3,D,H,W)
        label_shapes_seen.add(tuple(y.shape))
        label_dtypes_seen.add(str(y.dtype))

        C, D, H, W = y.shape
        if C != 3:
            raise ValueError(f"Expected 3 channels, got {C} for {lbl_path}")

        # Volume size analysis from labels (D,H,W)
        vol_shape_dhw.append((int(D), int(H), int(W)))
        vol_voxel_counts.append(int(D * H * W))

        # Physical in-plane extent (Z-spacing not available here)
        height_mm_list.append(float(H * sp_h))
        width_mm_list.append(float(W * sp_w))

        total_vox += D * H * W
        pos = y.reshape(C, -1).sum(axis=1).astype(np.int64)
        total_pos += pos

        union = (y.sum(axis=0) > 0).sum()
        overlap = (y.sum(axis=0) > 1).sum()
        union_pos += int(union)
        overlap_pos += int(overlap)

        per_volume_union_ratio.append(float(union / max(1, D * H * W)))
        per_volume_class_ratio.append(tuple(float(p / max(1, D * H * W)) for p in pos))

        for c in range(3):
            bb = _bbox_3d(y[c] > 0)
            if bb is not None:
                mn, mx = bb
                bbox_sizes[c].append(_bbox_size(mn, mx))

    spacing_hw_arr = np.array(spacing_hw, dtype=np.float64)
    sampled_intensities_np = np.array(sampled_intensities, dtype=np.float32) if sampled_intensities else np.array([0], dtype=np.float32)

    union_rat = np.array(per_volume_union_ratio, dtype=np.float64)
    cls_rat = np.array(per_volume_class_ratio, dtype=np.float64) if per_volume_class_ratio else np.zeros((0, 3), dtype=np.float64)

    neg = int(total_vox) - total_pos
    pos_weight = (neg / np.maximum(1, total_pos)).astype(np.float64)
    vol_shape_arr = np.array(vol_shape_dhw, dtype=np.float64) if vol_shape_dhw else np.zeros((0, 3), dtype=np.float64)
    vol_vox_arr = np.array(vol_voxel_counts, dtype=np.float64) if vol_voxel_counts else np.array([], dtype=np.float64)
    height_mm_arr = np.array(height_mm_list, dtype=np.float64) if height_mm_list else np.array([], dtype=np.float64)
    width_mm_arr = np.array(width_mm_list, dtype=np.float64) if width_mm_list else np.array([], dtype=np.float64)

    return {
        "dataset": "UW_Madison_GI_Tract_Prepared",
        "num_items": len(data_dicts),
        "label_shapes_seen": sorted(list(label_shapes_seen)),
        "label_dtypes_seen": sorted(list(label_dtypes_seen)),
        "spacing_hw_stats": {
            "min": (float(spacing_hw_arr[:, 0].min()), float(spacing_hw_arr[:, 1].min())),
            "max": (float(spacing_hw_arr[:, 0].max()), float(spacing_hw_arr[:, 1].max())),
            "mean": (float(spacing_hw_arr[:, 0].mean()), float(spacing_hw_arr[:, 1].mean())),
            "median": (float(np.median(spacing_hw_arr[:, 0])), float(np.median(spacing_hw_arr[:, 1]))),
        },
        "intensity_global_sampled": _np_stats(sampled_intensities_np),
        "dataset_total_voxels": int(total_vox),
        "dataset_pos_counts_per_class": total_pos.tolist(),  # [large, small, stomach]
        "dataset_neg_counts_per_class": neg.tolist(),
        "pos_ratio_per_class": (total_pos / max(1, total_vox)).astype(np.float64).tolist(),
        "dataset_union_pos_voxels": int(union_pos),
        "dataset_union_ratio": float(union_pos / max(1, total_vox)),
        "dataset_overlap_pos_voxels": int(overlap_pos),
        "dataset_overlap_ratio": float(overlap_pos / max(1, total_vox)),
        "bce_pos_weight": pos_weight.tolist(),
        "per_volume_union_ratio_quantiles": {
            "p5": float(np.percentile(union_rat, 5)),
            "p50": float(np.percentile(union_rat, 50)),
            "p95": float(np.percentile(union_rat, 95)),
        },
        "per_volume_class_ratio_quantiles": {
            "class0_p50": float(np.percentile(cls_rat[:, 0], 50)) if cls_rat.size else 0.0,
            "class1_p50": float(np.percentile(cls_rat[:, 1], 50)) if cls_rat.size else 0.0,
            "class2_p50": float(np.percentile(cls_rat[:, 2], 50)) if cls_rat.size else 0.0,
        },
        "roi_bbox_size_voxels_stats": {
            "class0_large_bowel": _vec_stats(np.array(bbox_sizes[0], dtype=np.float64)) if bbox_sizes[0] else None,
            "class1_small_bowel": _vec_stats(np.array(bbox_sizes[1], dtype=np.float64)) if bbox_sizes[1] else None,
            "class2_stomach": _vec_stats(np.array(bbox_sizes[2], dtype=np.float64)) if bbox_sizes[2] else None,
        },
        "image_size_analysis": {
            "volume_shape_dhw_stats": _vec_stats(vol_shape_arr) if vol_shape_dhw else None,
            "voxel_count_stats": _np_stats(vol_vox_arr) if vol_voxel_counts else None,
            "inplane_extent_mm_stats": {
                "height_mm": _np_stats(height_mm_arr) if height_mm_list else None,
                "width_mm": _np_stats(width_mm_arr) if width_mm_list else None,
            },
            "note": "Only in-plane physical size (H,W) is reported because Z-spacing is not available from the prepared PNG naming.",
        },
        "notes": {
            "spacing_source": "in-plane spacing parsed from slice PNG filenames: slice_*_H_W_spacingH_spacingW.png",
            "label_format": "3-channel binary masks (overlap preserved)",
            "intensity_sampling": {"max_image_slices_sampled": int(max_image_slices_sampled)},
        },
    }


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pan = sub.add_parser("panther", help="Analyze PANTHER MHA dataset (ImagesTr/LabelsTr or custom dirs).")
    p_pan.add_argument("--data_dir", type=str, default=None,
                       help="Path that contains ImagesTr/ and LabelsTr/ (nnU-Net style).")
    p_pan.add_argument("--image_dir", type=str, default=None,
                       help="Optional: direct path to image folder containing *.mha")
    p_pan.add_argument("--label_dir", type=str, default=None,
                       help="Optional: direct path to label folder containing *.mha")
    p_pan.add_argument("--out_json", type=str, required=True)
    p_pan.add_argument("--organ_value", type=int, default=2)
    p_pan.add_argument("--lesion_value", type=int, default=1)
    p_pan.add_argument("--target_spacing_zyx", type=float, nargs=3, default=None,
                       metavar=("SZ","SY","SX"),
                       help="Optional: resample labels for ROI bbox stats to this spacing (Z,Y,X) in mm, e.g., 2 1 1")
    p_pan.add_argument("--max_voxel_samples_per_case", type=int, default=200000)
    p_pan.add_argument("--max_total_voxel_samples", type=int, default=5000000)
    p_pan.add_argument("--seed", type=int, default=1337)

    p_uw = sub.add_parser("uw", help="Analyze prepared UW dataset (data_dicts.json + labels/*.npy).")
    p_uw.add_argument("--prepared_dir", type=str, required=True)
    p_uw.add_argument("--out_json", type=str, required=True)
    p_uw.add_argument("--max_image_slices_sampled", type=int, default=5000)
    p_uw.add_argument("--seed", type=int, default=1337)

    args = p.parse_args()
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.cmd == "panther":
        img_dir = Path(args.image_dir) if args.image_dir is not None else None
        lbl_dir = Path(args.label_dir) if args.label_dir is not None else None
        summary = analyze_panther(
            data_dir=Path(args.data_dir) if args.data_dir is not None else None,
            image_dir=img_dir,
            label_dir=lbl_dir,
            organ_value=args.organ_value,
            lesion_value=args.lesion_value,
            target_spacing_zyx=tuple(args.target_spacing_zyx) if args.target_spacing_zyx is not None else None,
            max_voxel_samples_per_case=args.max_voxel_samples_per_case,
            max_total_voxel_samples=args.max_total_voxel_samples,
            seed=args.seed,
        )
    else:
        summary = analyze_uw(
            prepared_dir=Path(args.prepared_dir),
            max_image_slices_sampled=args.max_image_slices_sampled,
            seed=args.seed,
        )

    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary → {out_path}\n")


if __name__ == "__main__":
    main()
