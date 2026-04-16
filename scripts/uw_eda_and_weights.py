#!/usr/bin/env python3
"""
UW-Madison GI Tract EDA + Loss Weights

Assumes label .npy files are:
  - shape: (C, D, H, W)  e.g. (3, D, 276, 276)
  - dtype: uint8 or float
  - values: {0,1} (or sometimes {0,255} depending on export)

This script:
  1) Computes dataset-level stats: per-class fg ratios, union fg ratio, overlap ratio
  2) Computes per-volume stats: fg counts/ratios, z-range for each class, overlap counts
  3) Computes bce_pos_weight = neg/pos per class (for BCEWithLogitsLoss)
  4) Optionally computes image intensity stats by sampling PNG slices

Outputs:
  - Prints a clean summary to stdout
  - Writes:
      out_dir/uw_eda_summary.json
      out_dir/uw_eda_per_volume.csv
"""

import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
import csv

try:
    from PIL import Image  # optional for image stats
except Exception:
    Image = None


# ------------------------- helpers -------------------------

def load_json_list(path: Path):
    with path.open("r") as f:
        items = json.load(f)
    if not isinstance(items, list) or len(items) == 0:
        raise ValueError("list_json must be a non-empty JSON list")
    if "label" not in items[0]:
        raise ValueError("each JSON item must contain key 'label' pointing to .npy")
    if "image" not in items[0]:
        raise ValueError("each JSON item must contain key 'image' (list of PNG paths)")
    return items


def resolve_path(base_dir: Path, p: str) -> Path:
    """Make relative paths (from json) work."""
    pp = Path(p)
    return pp if pp.is_absolute() else (base_dir / pp)


def safe_unique_values(y_cdhw: np.ndarray, max_items=8):
    u = np.unique(y_cdhw)
    if u.size > max_items:
        return u[:max_items].tolist() + ["..."]
    return u.tolist()


def compute_bce_pos_weight_from_counts(pos_counts, total_voxels, clamp_max=50.0):
    """
    pos_weight[c] = neg[c] / pos[c]
    where neg[c] = total_voxels - pos[c]
    """
    pos = np.array(pos_counts, dtype=np.float64)
    neg = float(total_voxels) - pos
    pw = neg / (pos + 1e-8)
    pw = np.clip(pw, 1.0, float(clamp_max)).astype(np.float32)
    return pw.tolist(), neg.tolist()


def compute_z_range(mask_dhw: np.ndarray):
    """Return (zmin,zmax) where mask has positives; None if empty."""
    # mask_dhw is (D,H,W) bool/0-1
    z_any = mask_dhw.reshape(mask_dhw.shape[0], -1).any(axis=1)
    if not np.any(z_any):
        return None
    z_idx = np.where(z_any)[0]
    return int(z_idx.min()), int(z_idx.max())


def sample_png_intensity_stats(png_paths, max_slices=12, stride=None):
    """
    Read a subset of png slices and compute basic stats.
    Assumes PNG is 16-bit grayscale (common in UW). We convert to np.int32.
    """
    if Image is None:
        return None

    if len(png_paths) == 0:
        return None

    # choose slices uniformly
    n = len(png_paths)
    if stride is None:
        stride = max(1, n // max_slices)
    chosen = png_paths[::stride][:max_slices]

    vals = []
    for p in chosen:
        try:
            img = Image.open(p)
            arr = np.array(img)
            vals.append(arr.reshape(-1))
        except Exception:
            continue

    if len(vals) == 0:
        return None

    v = np.concatenate(vals).astype(np.float32)
    # robust stats (no normalization assumed)
    return {
        "slices_used": int(len(chosen)),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
        "p1": float(np.percentile(v, 1)),
        "p50": float(np.percentile(v, 50)),
        "p99": float(np.percentile(v, 99)),
    }


# ------------------------- main EDA -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list_json", required=True, help="Path to train_image_label_list.json")
    ap.add_argument("--num_classes", type=int, default=3, help="C in (C,D,H,W) label npy")
    ap.add_argument("--out_dir", type=str, default="uw_eda_out", help="Output directory")
    ap.add_argument("--max_items", type=int, default=0,
                    help="If >0, process only first N items (quick test). 0 = all.")
    ap.add_argument("--clamp_max", type=float, default=50.0, help="Clamp for bce_pos_weight")
    ap.add_argument("--image_stats", action="store_true",
                    help="Also compute intensity stats by sampling PNG slices (needs pillow).")
    ap.add_argument("--max_slices_per_volume", type=int, default=12,
                    help="When --image_stats, how many PNG slices to read per volume.")
    args = ap.parse_args()

    list_path = Path(args.list_json)
    base_dir = list_path.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = load_json_list(list_path)
    if args.max_items and args.max_items > 0:
        items = items[: args.max_items]

    C = int(args.num_classes)

    # Dataset accumulators
    total_voxels_all = 0
    pos_counts_all = np.zeros((C,), dtype=np.float64)
    union_pos_all = 0
    overlap_pos_all = 0

    # collect fg ratios to compute quantiles
    per_vol_union_ratio = []
    per_vol_class_ratio = [[] for _ in range(C)]

    per_volume_rows = []

    shape_set = set()
    dtype_set = set()
    unique_values_examples = []

    for idx, it in enumerate(items):
        label_path = resolve_path(base_dir, it["label"])
        image_paths = [resolve_path(base_dir, p) for p in it["image"]]

        y = np.load(label_path)
        shape_set.add(tuple(y.shape))
        dtype_set.add(str(y.dtype))

        if y.ndim != 4 or y.shape[0] != C:
            raise ValueError(f"Bad label shape {y.shape} in {label_path} expected ({C},D,H,W)")

        # force binary 0/1 for counting (handles {0,255} too)
        yb = (y > 0).astype(np.uint8)  # (C,D,H,W)

        if idx < 5:
            unique_values_examples.append({
                "file": str(label_path),
                "per_channel_unique": [safe_unique_values(yb[c]) for c in range(C)]
            })

        D, H, W = yb.shape[1:]
        vox = D * H * W
        total_voxels_all += vox

        # per class counts
        pos_c = yb.reshape(C, -1).sum(axis=1).astype(np.int64)
        pos_counts_all += pos_c

        # union + overlap
        sumc = yb.sum(axis=0)  # (D,H,W) 0..C
        union = (sumc > 0)
        overlap = (sumc > 1)

        union_pos = int(union.sum())
        overlap_pos = int(overlap.sum())

        union_pos_all += union_pos
        overlap_pos_all += overlap_pos

        # ratios
        class_ratios = (pos_c / float(vox)).tolist()
        union_ratio = union_pos / float(vox)
        overlap_ratio = overlap_pos / float(vox)

        per_vol_union_ratio.append(union_ratio)
        for c in range(C):
            per_vol_class_ratio[c].append(class_ratios[c])

        # z-ranges (where organ exists)
        z_ranges = []
        for c in range(C):
            zr = compute_z_range(yb[c])
            z_ranges.append(zr)

        # optional image intensity stats
        img_stats = None
        if args.image_stats:
            if Image is None:
                print("WARNING: pillow not available; image_stats disabled.")
            else:
                img_stats = sample_png_intensity_stats(
                    png_paths=image_paths,
                    max_slices=int(args.max_slices_per_volume),
                )

        per_volume_rows.append({
            "index": idx,
            "label_file": str(label_path),
            "D": D, "H": H, "W": W,
            "pos_c0": int(pos_c[0]), "pos_c1": int(pos_c[1]), "pos_c2": int(pos_c[2]) if C >= 3 else "",
            "ratio_c0": class_ratios[0], "ratio_c1": class_ratios[1], "ratio_c2": class_ratios[2] if C >= 3 else "",
            "union_pos": union_pos,
            "union_ratio": union_ratio,
            "overlap_pos": overlap_pos,
            "overlap_ratio": overlap_ratio,
            "zrange_c0": z_ranges[0], "zrange_c1": z_ranges[1], "zrange_c2": z_ranges[2] if C >= 3 else "",
            "img_stats": img_stats,
        })

    # dataset-level bce_pos_weight
    bce_pos_weight, neg_counts_all = compute_bce_pos_weight_from_counts(
        pos_counts_all, total_voxels_all, clamp_max=float(args.clamp_max)
    )

    # summary stats
    def q(v, p):
        return float(np.percentile(np.array(v, dtype=np.float64), p)) if len(v) else 0.0

    summary = {
        "num_items": int(len(items)),
        "label_shapes_seen": sorted(list(shape_set)),
        "label_dtypes_seen": sorted(list(dtype_set)),
        "example_unique_values": unique_values_examples,

        "dataset_total_voxels_per_class": int(total_voxels_all),
        "dataset_pos_counts_per_class": pos_counts_all.astype(np.int64).tolist(),
        "dataset_neg_counts_per_class": [int(x) for x in neg_counts_all],

        "dataset_union_pos_voxels": int(union_pos_all),
        "dataset_union_ratio": float(union_pos_all / float(total_voxels_all)) if total_voxels_all else 0.0,
        "dataset_overlap_pos_voxels": int(overlap_pos_all),
        "dataset_overlap_ratio": float(overlap_pos_all / float(total_voxels_all)) if total_voxels_all else 0.0,

        # This is what you paste into YAML for multi-label training:
        "bce_pos_weight": bce_pos_weight,

        # distribution hints (useful to tune cropping/patch size)
        "per_volume_union_ratio_quantiles": {
            "p10": q(per_vol_union_ratio, 10),
            "p50": q(per_vol_union_ratio, 50),
            "p90": q(per_vol_union_ratio, 90),
        },
        "per_volume_class_ratio_quantiles": {
            f"class_{c}": {"p10": q(per_vol_class_ratio[c], 10),
                           "p50": q(per_vol_class_ratio[c], 50),
                           "p90": q(per_vol_class_ratio[c], 90)}
            for c in range(C)
        },
    }

    # write summary json
    summary_path = out_dir / "uw_eda_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    # write per-volume csv (img_stats dict is serialized as json string)
    csv_path = out_dir / "uw_eda_per_volume.csv"
    fieldnames = [
        "index", "label_file", "D", "H", "W",
        "pos_c0", "pos_c1", "pos_c2",
        "ratio_c0", "ratio_c1", "ratio_c2",
        "union_pos", "union_ratio",
        "overlap_pos", "overlap_ratio",
        "zrange_c0", "zrange_c1", "zrange_c2",
        "img_stats",
    ]
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in per_volume_rows:
            rr = dict(r)
            rr["img_stats"] = json.dumps(rr["img_stats"]) if rr["img_stats"] is not None else ""
            w.writerow(rr)

    # print clean console summary
    print("\n=== UW EDA Summary ===")
    print(f"Items processed: {summary['num_items']}")
    print(f"Shapes seen: {summary['label_shapes_seen']}")
    print(f"Dtypes seen: {summary['label_dtypes_seen']}")
    print(f"Dataset union fg ratio: {summary['dataset_union_ratio']:.6f}")
    print(f"Dataset overlap ratio : {summary['dataset_overlap_ratio']:.10f}")
    print("\nPer-class fg ratios (dataset):")
    total = float(total_voxels_all)
    for c in range(C):
        r = float(pos_counts_all[c] / (total + 1e-8))
        print(f"  class {c}: pos={int(pos_counts_all[c])} ratio={r:.6f}  -> bce_pos_weight={bce_pos_weight[c]:.3f}")

    print("\nSuggested YAML (multi-label):")
    print(f"bce_pos_weight: {bce_pos_weight}")
    print(f"\nWrote:\n  {summary_path}\n  {csv_path}\n")


if __name__ == "__main__":
    main()
