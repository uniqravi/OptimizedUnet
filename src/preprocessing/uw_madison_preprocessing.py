#!/usr/bin/env python
"""
UW-Madison GI Tract: Prepare data for training.

Images: NOT converted — stored as list of PNG paths (MONAI LoadImaged stacks them into 3D).
Labels: RLE decoded from CSV → 3D numpy array → saved as .npy (one-time).

Usage:
    python -m preprocessing.uw_madison_preprocessing \
        --data_dir /path/to/uw-madison-gi-tract-image-segmentation \
        --output_dir /path/to/uw_madison_prepared

Output:
    output_dir/
        labels/case101_day20.npy     (3D label volumes)
        data_dicts.json              (image PNG paths + label .npy paths)

Label format (multi-label, 3-channel binary):
    Channel 0: large_bowel (binary mask)
    Channel 1: small_bowel (binary mask)
    Channel 2: stomach (binary mask)
    Shape: (3, D, H, W) — overlapping organs are preserved.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


CLASS_MAP = {"large_bowel": 1, "small_bowel": 2, "stomach": 3}


def decode_rle(rle_string: str, height: int, width: int) -> np.ndarray:
    """Decode run-length encoding to a 2D binary mask.

    Args:
        rle_string: Space-separated pairs of (start, length). 1-indexed, column-major.
        height: Image height.
        width: Image width.

    Returns:
        Binary mask of shape (height, width).
    """
    mask = np.zeros(height * width, dtype=np.uint8)
    tokens = rle_string.strip().split()
    starts = tokens[0::2]
    lengths = tokens[1::2]
    for start, length in zip(starts, lengths):
        s = int(start) - 1  # convert to 0-indexed
        l = int(length)
        mask[s : s + l] = 1
    # RLE is column-major (Fortran order), reshape accordingly
    return mask.reshape((height, width), order="F")


def parse_csv(csv_path: str) -> dict:
    """Parse train.csv into nested dict: {case_day: {slice_num: {class: rle}}}.

    Args:
        csv_path: Path to train.csv.

    Returns:
        Nested dict mapping (case_day, slice_num, class_name) to RLE string.
    """
    data = defaultdict(lambda: defaultdict(dict))
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            # id format: case123_day20_slice_0001
            parts = row["id"].split("_")
            case = parts[0]        # case123
            day = parts[1]         # day20
            slice_num = int(parts[3])  # 0001
            case_day = f"{case}_{day}"
            class_name = row["class"]
            rle = row["segmentation"].strip()
            if rle:
                data[case_day][slice_num][class_name] = rle
    return data


def get_scan_info(scan_dir: Path) -> list:
    """Get sorted list of (slice_num, filepath, height, width, spacing_h, spacing_w).

    Filename pattern: slice_NNNN_H_W_spacingH_spacingW.png
    """
    pattern = re.compile(r"slice_(\d+)_(\d+)_(\d+)_([\d.]+)_([\d.]+)\.png")
    slices = []
    for f in sorted(scan_dir.iterdir()):
        m = pattern.match(f.name)
        if m:
            slices.append((
                int(m.group(1)),     # slice number
                f,                   # file path
                int(m.group(2)),     # height
                int(m.group(3)),     # width
                float(m.group(4)),   # spacing H
                float(m.group(5)),   # spacing W
            ))
    slices.sort(key=lambda x: x[0])
    return slices


def build_data_dicts(data_dir: str, output_dir: str):
    """Build data_dicts with PNG path lists + pre-save label .npy files.

    Images: NOT converted — stored as list of PNG paths.
            MONAI's LoadImaged handles reading + stacking into 3D.
    Labels: RLE decoded → 3D numpy array → saved as .npy (one-time).

    Args:
        data_dir: Root of UW-Madison dataset (contains train/ and train.csv).
        output_dir: Directory to save label .npy files and data_dicts.json.

    Returns:
        List of data dicts: [{"image": [png_paths...], "label": "path/to/label.npy"}, ...]
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    lbl_out = output_dir / "labels"
    lbl_out.mkdir(parents=True, exist_ok=True)

    csv_path = data_dir / "train.csv"
    train_dir = data_dir / "train"

    print("Parsing CSV...")
    rle_data = parse_csv(str(csv_path))
    print(f"  Found annotations for {len(rle_data)} case-day combinations")

    data_dicts = []
    total_saved = 0

    case_dirs = sorted(train_dir.iterdir())
    for case_dir in tqdm(case_dirs, desc="Processing cases"):
        if not case_dir.is_dir():
            continue
        for day_dir in sorted(case_dir.iterdir()):
            if not day_dir.is_dir():
                continue
            scan_dir = day_dir / "scans"
            if not scan_dir.exists():
                continue

            case_day = day_dir.name  # e.g., case101_day20
            slices_info = get_scan_info(scan_dir)
            if not slices_info:
                continue

            # Collect PNG paths in slice order (MONAI LoadImaged stacks these into 3D)
            png_paths = [str(s[1]) for s in slices_info]

            # Build 3D label volume from RLE
            depth = len(slices_info)
            height = slices_info[0][2]
            width = slices_info[0][3]
            label_vol = np.zeros((3, depth, height, width), dtype=np.uint8)

            for i, (slice_num, fpath, h, w, sh, sw) in enumerate(slices_info):
                rle_for_slice = rle_data.get(case_day, {}).get(slice_num, {})
                for class_name, class_id in CLASS_MAP.items():
                    rle_str = rle_for_slice.get(class_name)
                    if rle_str:
                        mask = decode_rle(rle_str, h, w)
                        if mask.shape != (height, width):
                            mask = np.array(Image.fromarray(mask).resize(
                                (width, height), Image.NEAREST), dtype=np.uint8)
                        # class_id 1,2,3 → channel 0,1,2 (preserves overlaps)
                        label_vol[class_id - 1, i][mask == 1] = 1

            # Save label as .npy
            label_path = lbl_out / f"{case_day}.npy"
            np.save(str(label_path), label_vol)

            data_dicts.append({
                "image": png_paths,
                "label": str(label_path),
            })
            total_saved += 1

    # Save data_dicts as JSON for reuse
    dicts_path = output_dir / "data_dicts.json"
    with open(dicts_path, "w") as f:
        json.dump(data_dicts, f, indent=2)

    print(f"\nDone! Processed {total_saved} volumes")
    print(f"  Labels saved to: {lbl_out}")
    print(f"  Data dicts saved to: {dicts_path}")

    # Print label statistics
    print("\nLabel distribution (sampling 5 volumes)...")
    label_files = sorted(lbl_out.glob("*.npy"))[:5]
    channel_names = {0: "large_bowel", 1: "small_bowel", 2: "stomach"}
    for lf in label_files:
        vol = np.load(str(lf))  # (3, D, H, W)
        total_voxels = vol.shape[1] * vol.shape[2] * vol.shape[3]
        dist = {}
        for ch, name in channel_names.items():
            fg = vol[ch].sum()
            dist[name] = f"{fg/total_voxels*100:.2f}%"
        # Check overlaps
        overlap = (vol.sum(axis=0) > 1).sum()
        dist["overlap"] = f"{overlap/total_voxels*100:.3f}%"
        print(f"  {lf.name}: shape={vol.shape}, {dist}")

    return data_dicts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare UW-Madison GI Tract data for training")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Root of UW-Madison dataset (contains train/ and train.csv)")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for labels and data_dicts.json")
    args = parser.parse_args()
    build_data_dicts(args.data_dir, args.output_dir)
