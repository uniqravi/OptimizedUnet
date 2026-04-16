#!/usr/bin/env python
"""
Qualitative Verification Script — Save Validation Predictions.

Runs sliding window inference on the validation split (last 20%, identical to
evaluate_run.py) and saves:
  {output_dir}/{case_id}/image.nii.gz       — preprocessed MRI
  {output_dir}/{case_id}/gt_label.nii.gz    — ground truth mask
  {output_dir}/{case_id}/pred_label.nii.gz  — predicted mask (multi-class: argmax)

For UW-Madison (multi-label / sigmoid), one binary file is saved per organ:
  {output_dir}/{case_id}/pred_large_bowel.nii.gz
  {output_dir}/{case_id}/pred_small_bowel.nii.gz
  {output_dir}/{case_id}/pred_stomach.nii.gz

Open the three files together in ITK-SNAP or 3D Slicer for visual inspection.

Usage
-----
# Panther Task-1 (best model: 6-stage, Res=3, Dual Fusion)
python examples/save_val_predictions.py \\
    --config    configs/task1_organ_config.yaml \\
    --dataset   panther_t1 \\
    --checkpoint experiments/task1_organ_detection/checkpoints/best.pth \\
    --image_dir /path/to/pantherData/ImagesTr \\
    --label_dir /path/to/pantherData/LabelsTr \\
    --output_dir ./qualitative/panther_t1

# Panther Task-2
python examples/save_val_predictions.py \\
    --config    configs/organ_with_res_adamw.yaml \\
    --dataset   panther_t2 \\
    --checkpoint experiments/organ_with_res_deep_supervision/checkpoints/best.pth \\
    --image_dir /path/to/pantherData_t2/ImagesTr \\
    --label_dir /path/to/pantherData_t2/LabelsTr \\
    --output_dir ./qualitative/panther_t2

# UW-Madison
python examples/save_val_predictions.py \\
    --config    configs/uw_madison_gi_tract.yaml \\
    --dataset   uw_madison \\
    --checkpoint experiments/uw_madison_gi_tract/checkpoints/best.pth \\
    --data_dir  /path/to/uw_madison_prepared \\
    --output_dir ./qualitative/uw_madison
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from monai.inferers import sliding_window_inference
from monai.transforms import AsDiscrete
from monai.utils import set_determinism

# ── path setup ────────────────────────────────────────────────────────────────
_src = Path(__file__).resolve().parent.parent / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from benchmark.dataset_registry import get_dataset, DATASET_META
from benchmark.train_benchmark import DEFAULT_PATCH
from training.unet_training.config import UNetTrainingConfig


# ── re-use the same model builder as evaluate_run.py ─────────────────────────
def build_model_from_config(config: UNetTrainingConfig, num_classes: int):
    from model.se_unet_with_res import SEUNetWithRes
    kwargs = dict(
        in_channels      = config.in_channels,
        num_classes      = num_classes,
        encoder_channels = tuple(config.encoder_channels),
        norm_type        = config.norm_type,
        skip_mode        = config.skip_mode,
        num_res_blocks   = config.num_res_blocks,
        stem_stride      = config.stem_stride,
    )
    if config.stem_kernel_size is not None:
        kwargs["stem_kernel_size"] = config.stem_kernel_size
    return SEUNetWithRes(**kwargs)


def _save_volume(array: np.ndarray, path: Path, dtype=np.uint8):
    """Save a 3-D numpy array as NIfTI with unit spacing (preprocessed space)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = sitk.GetImageFromArray(array.astype(dtype))
    sitk.WriteImage(img, str(path))


def run(args):
    set_determinism(args.seed)

    config = UNetTrainingConfig.load_yaml(args.config)
    if args.num_res_blocks   is not None: config.num_res_blocks   = args.num_res_blocks
    if args.encoder_channels is not None: config.encoder_channels = tuple(args.encoder_channels)
    if args.skip_mode        is not None: config.skip_mode        = args.skip_mode

    meta       = DATASET_META[args.dataset]
    patch_size = tuple(args.patch_size) if args.patch_size else DEFAULT_PATCH[args.dataset]
    output_dir = Path(args.output_dir)

    print(f"\n{'='*65}")
    print(f" Save Validation Predictions: {args.dataset}")
    print(f"{'='*65}")
    print(f"  Checkpoint : {args.checkpoint}")
    print(f"  Patch size : {patch_size}")
    print(f"  Output dir : {output_dir}")

    # ── val loader (identical split to evaluate_run.py) ───────────────────────
    _, val_loader, dataset_meta = get_dataset(
        name             = args.dataset,
        patch_size       = patch_size,
        data_dir         = args.data_dir,
        image_dir        = args.image_dir,
        label_dir        = args.label_dir,
        batch_size       = 1,
        num_samples      = 1,
        seed             = args.seed,
        val_only         = True,
    )
    n_val = dataset_meta["num_val"]
    print(f"  Val cases  : {n_val}")

    # ── model + weights ───────────────────────────────────────────────────────
    model = build_model_from_config(config, num_classes=meta["num_classes"])
    ckpt  = torch.load(args.checkpoint, map_location=args.device)
    state_dict = (
        ckpt.get("model_state_dict")
        or ckpt.get("state_dict")
        or ckpt
    )
    model.load_state_dict(state_dict)
    model.eval().to(args.device)
    print(f"  Checkpoint loaded (epoch {ckpt.get('epoch','?')}, "
          f"best_dsc={ckpt.get('best_metric', '?')})")

    is_multilabel = dataset_meta["is_multilabel"]
    num_classes   = dataset_meta["num_classes"]
    class_names   = dataset_meta["class_names"]

    if is_multilabel:
        post_pred = AsDiscrete(threshold=0.5)
    else:
        post_pred = AsDiscrete(argmax=True)   # → integer class map

    # ── inference loop ────────────────────────────────────────────────────────
    print(f"\nRunning inference and saving to: {output_dir}\n")

    with torch.no_grad():
        for case_idx, batch in enumerate(val_loader):
            images = batch["image"].to(args.device)   # (1, C, D, H, W)
            labels = batch["label"]                    # (1, 1, D, H, W) or (1, C, D, H, W)

            preds = sliding_window_inference(
                inputs      = images,
                roi_size    = patch_size,
                sw_batch_size = args.sw_batch_size,
                predictor   = model,
                overlap     = args.sw_overlap,
            )

            # post-process: sigmoid for multi-label, argmax for multi-class
            if is_multilabel:
                pred_post = post_pred(torch.sigmoid(preds[0]))  # (C, D, H, W) binary
            else:
                pred_post = post_pred(preds[0])                 # (1, D, H, W) int

            case_id    = f"case_{case_idx:03d}"
            case_dir   = output_dir / case_id

            # ── image (squeeze channel dim → D, H, W) ─────────────────────────
            img_np = images[0, 0].cpu().numpy()        # (D, H, W)
            _save_volume(img_np, case_dir / "image.nii.gz", dtype=np.float32)

            # ── ground truth ──────────────────────────────────────────────────
            if is_multilabel:
                for c, cname in enumerate(class_names):
                    gt_np = labels[0, c].cpu().numpy().astype(np.uint8)
                    _save_volume(gt_np, case_dir / f"gt_{cname}.nii.gz")
            else:
                gt_np = labels[0, 0].cpu().numpy().astype(np.uint8)
                _save_volume(gt_np, case_dir / "gt_label.nii.gz")

            # ── prediction ────────────────────────────────────────────────────
            if is_multilabel:
                for c, cname in enumerate(class_names):
                    pred_np = pred_post[c].cpu().numpy().astype(np.uint8)
                    _save_volume(pred_np, case_dir / f"pred_{cname}.nii.gz")
            else:
                pred_np = pred_post[0].cpu().numpy().astype(np.uint8)
                _save_volume(pred_np, case_dir / "pred_label.nii.gz")

            print(f"  [{case_idx+1:>2}/{n_val}] Saved → {case_dir.name}/")

    print(f"\nDone. {n_val} cases saved to: {output_dir}")
    print("\nOpen in ITK-SNAP / 3D Slicer:")
    print("  File > Open Image  → image.nii.gz")
    print("  File > Open Image  → gt_label.nii.gz       (as segmentation)")
    print("  File > Open Image  → pred_label.nii.gz     (as segmentation)")


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Save val-set predictions for qualitative verification",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--config",      required=True)
    p.add_argument("--dataset",     required=True,
                   choices=["panther_t1", "panther_t2", "uw_madison"])
    p.add_argument("--checkpoint",  required=True)
    p.add_argument("--output_dir",  default="./qualitative")

    p.add_argument("--data_dir",    default=None)
    p.add_argument("--image_dir",   default=None)
    p.add_argument("--label_dir",   default=None)

    # Architecture overrides (same flags as evaluate_run.py)
    p.add_argument("--num_res_blocks",   type=int,       default=None)
    p.add_argument("--encoder_channels", type=int, nargs="+", default=None)
    p.add_argument("--skip_mode",        default=None)

    p.add_argument("--patch_size",    type=int, nargs=3, default=None,
                   metavar=("D", "H", "W"))
    p.add_argument("--sw_batch_size", type=int,   default=4)
    p.add_argument("--sw_overlap",    type=float, default=0.5)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
