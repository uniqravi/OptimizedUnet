#!/usr/bin/env python
"""
Benchmark Evaluation Script.

Loads a trained checkpoint and evaluates it on the validation set using
sliding window inference. Outputs per-class DSC + mean DSC to CSV.

Run this AFTER train_benchmark.py has saved a best_model.pth checkpoint.

Usage:
    python -m benchmark.evaluate_benchmark \
        --model se_with_res \
        --dataset panther_t2 \
        --data_dir /path/to/PANTHER_Task2 \
        --checkpoint ./experiments/benchmark/panther_t2/se_with_res/best_model.pth \
        --output_dir ./experiments/benchmark_results

    # Auto-find checkpoint (if you used default output_dir in train_benchmark.py)
    python -m benchmark.evaluate_benchmark \
        --model monai_unet \
        --dataset panther_t1 \
        --data_dir /path/to/PANTHER_Task1 \
        --auto_checkpoint ./experiments/benchmark

Output:
    {output_dir}/{dataset}_{model}_eval.csv  — per-case + aggregate DSC
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import numpy as np
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.transforms import AsDiscrete
from monai.utils import set_determinism

# ─── Path setup ─────────────────────────────────────────────────────────────
_root = Path(__file__).resolve().parent.parent.parent
_src  = _root / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from benchmark.model_registry import build_model, REGISTERED_MODELS, DISPLAY_NAMES
from benchmark.dataset_registry import (
    get_dataset, SUPPORTED_DATASETS, DATASET_META,
)
from benchmark.train_benchmark import DEFAULT_PATCH
from training.wandb_utils import WandBLogger


# ─── Evaluator ───────────────────────────────────────────────────────────────

def evaluate(
    model: torch.nn.Module,
    val_loader,
    dataset_meta: dict,
    patch_size: tuple,
    device: str = "cuda",
    sw_batch_size: int = 4,
    sw_overlap: float = 0.5,
) -> dict:
    """
    Run sliding window inference on all validation cases.

    Returns:
        dict with keys: per_class_dsc (list), mean_dsc (float),
                        class_names (list), per_case_dsc (list of lists),
                        per_case_inference_ms (list), mean_inference_ms (float),
                        throughput_vol_per_s (float)
    """
    num_classes   = dataset_meta["num_classes"]
    is_multilabel = dataset_meta["is_multilabel"]
    class_names   = dataset_meta["class_names"]

    # Multi-label (UW-Madison): channels are [large_bowel, small_bowel, stomach] — all foreground.
    # Softmax (PANTHER): channels are [background, pancreas] — skip channel 0.
    dice_metric = DiceMetric(
        include_background=is_multilabel,
        reduction="none",        # keep per-case, aggregate manually
        get_not_nans=True,
    )

    if is_multilabel:
        post_pred  = AsDiscrete(threshold=0.5)
        post_label = torch.nn.Identity()
    else:
        post_pred  = AsDiscrete(argmax=True, to_onehot=num_classes)
        post_label = AsDiscrete(to_onehot=num_classes)

    model.eval().to(device)
    per_case_dsc = []
    inference_times_ms = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            # ── Time full-volume sliding window inference per case ────────────
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            preds = sliding_window_inference(
                inputs=images,
                roi_size=patch_size,
                sw_batch_size=sw_batch_size,
                predictor=model,
                overlap=sw_overlap,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            inference_times_ms.append((time.perf_counter() - t0) * 1000)

            if is_multilabel:
                preds_post  = [post_pred(torch.sigmoid(p)) for p in preds]
                labels_post = [l for l in labels]
            else:
                preds_post  = [post_pred(p)  for p in preds]
                labels_post = [post_label(l) for l in labels]

            dice_metric(y_pred=preds_post, y=labels_post)

    # (N_cases, N_foreground_classes)
    scores, not_nans = dice_metric.aggregate()
    dice_metric.reset()

    scores_np = scores.cpu().numpy()       # (N, C)
    per_case_dsc = scores_np.tolist()

    # Per-class mean (excluding NaNs)
    per_class_mean = []
    for c in range(scores_np.shape[1]):
        col = scores_np[:, c]
        valid = col[~np.isnan(col)]
        per_class_mean.append(float(valid.mean()) if len(valid) > 0 else float("nan"))

    mean_dsc = float(np.nanmean(scores_np))

    mean_inference_ms    = float(np.mean(inference_times_ms))
    throughput_vol_per_s = round(1000.0 / mean_inference_ms, 3)

    return {
        "per_class_dsc":       per_class_mean,     # one value per foreground class
        "mean_dsc":            mean_dsc,
        "class_names":         class_names[1:] if not is_multilabel else class_names,
        "per_case_dsc":        per_case_dsc,        # (N_cases, N_foreground_classes)
        "per_case_inference_ms": [round(t, 1) for t in inference_times_ms],
        "mean_inference_ms":   round(mean_inference_ms, 1),
        "throughput_vol_per_s": throughput_vol_per_s,
    }


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate a trained benchmark checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model",          type=str, required=True)
    p.add_argument("--dataset",        type=str, required=True)
    p.add_argument("--data_dir",       type=str, default=None,
                   help="Dataset root dir (UW-Madison) or PANTHER root with ImagesTr/LabelsTr")
    p.add_argument("--image_dir",      type=str, default=None,
                   help="Direct image dir (for Task-2: .../data/image)")
    p.add_argument("--label_dir",      type=str, default=None,
                   help="Direct label dir (for Task-2: .../data/label)")
    p.add_argument("--checkpoint",     type=str, default=None,
                   help="Path to best_model.pth checkpoint")
    p.add_argument("--auto_checkpoint", type=str, default=None,
                   help="Base dir from train_benchmark.py; auto-resolves path")
    p.add_argument("--output_dir",     type=str,
                   default="./experiments/benchmark_results")
    p.add_argument("--patch_size",     type=int, nargs=3, default=None,
                   metavar=("D", "H", "W"))
    p.add_argument("--sw_batch_size",  type=int, default=4)
    p.add_argument("--sw_overlap",     type=float, default=0.5)
    p.add_argument("--device",         type=str, default="cuda")
    p.add_argument("--seed",           type=int, default=42)
    # ── WandB ────────────────────────────────────────────────────────────────
    p.add_argument("--wandb_project",  type=str, default="benchmark-segmentation",
                   help="W&B project name")
    p.add_argument("--wandb_entity",   type=str, default=None,
                   help="W&B entity (username or team)")
    p.add_argument("--wandb_run_name", type=str, default=None,
                   help="W&B run name (default: eval_{model}_{dataset})")
    p.add_argument("--no_wandb",       action="store_true",
                   help="Disable W&B logging")
    return p.parse_args()


def main():
    args = parse_args()
    set_determinism(args.seed)

    # ── Resolve checkpoint path ───────────────────────────────────────────────
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
    elif args.auto_checkpoint:
        ckpt_path = (
            Path(args.auto_checkpoint) / args.dataset / args.model / "best_model.pth"
        )
    else:
        print("ERROR: provide --checkpoint or --auto_checkpoint")
        sys.exit(1)

    if not ckpt_path.exists():
        print(f"ERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    patch_size = tuple(args.patch_size) if args.patch_size else DEFAULT_PATCH[args.dataset]
    meta       = DATASET_META[args.dataset]

    print(f"\nEvaluating: {DISPLAY_NAMES.get(args.model, args.model)}")
    print(f"Dataset    : {args.dataset} | Patch: {patch_size}")
    print(f"Checkpoint : {ckpt_path}")

    # ── Load dataset (val only) ───────────────────────────────────────────────
    _, val_loader, dataset_meta = get_dataset(
        name=args.dataset,
        patch_size=patch_size,
        data_dir=args.data_dir,
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        batch_size=1,
        num_samples=1,
        seed=args.seed,
        val_only=True,
    )

    # ── Build model and load weights ──────────────────────────────────────────
    model = build_model(
        name=args.model,
        in_channels=1,
        num_classes=meta["num_classes"],
        patch_size=patch_size,
    )

    ckpt = torch.load(ckpt_path, map_location=args.device)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint (epoch={ckpt.get('epoch', '?')}, "
          f"val_dsc={ckpt.get('val_dsc', '?')})")

    # ── Evaluate ─────────────────────────────────────────────────────────────
    results = evaluate(
        model=model,
        val_loader=val_loader,
        dataset_meta=dataset_meta,
        patch_size=patch_size,
        device=args.device,
        sw_batch_size=args.sw_batch_size,
        sw_overlap=args.sw_overlap,
    )

    # ── Print results ─────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Results: {DISPLAY_NAMES.get(args.model, args.model)}")
    print(f"{'─'*50}")
    for cname, dsc in zip(results["class_names"], results["per_class_dsc"]):
        print(f"  DSC [{cname:<15}]: {dsc:.4f}")
    print(f"  DSC [mean           ]: {results['mean_dsc']:.4f}")
    print(f"  Inference time (mean): {results['mean_inference_ms']:.1f} ms/volume")
    print(f"  Throughput           : {results['throughput_vol_per_s']:.3f} vol/s")

    # ── Save to CSV ──────────────────────────────────────────────────────────
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{args.dataset}_{args.model}_eval.csv"

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        header = (
            ["model", "display_name", "dataset", "params_M", "mean_dsc"]
            + [f"dsc_{c}" for c in results["class_names"]]
            + ["mean_inference_ms", "throughput_vol_per_s"]
        )
        writer.writerow(header)
        row = (
            [args.model,
             DISPLAY_NAMES.get(args.model, args.model),
             args.dataset,
             round(n_params / 1e6, 3),
             round(results["mean_dsc"], 4)]
            + [round(v, 4) for v in results["per_class_dsc"]]
            + [results["mean_inference_ms"], results["throughput_vol_per_s"]]
        )
        writer.writerow(row)

    print(f"\nSaved → {csv_path}")

    # ── WandB logging ─────────────────────────────────────────────────────────
    wandb_logger = WandBLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name or f"eval_{args.model}_{args.dataset}",
        config={
            "model":         args.model,
            "dataset":       args.dataset,
            "patch_size":    patch_size,
            "sw_batch_size": args.sw_batch_size,
            "sw_overlap":    args.sw_overlap,
            "checkpoint":    str(ckpt_path),
            "params_M":      round(n_params / 1e6, 3),
        },
        tags=["benchmark", "eval", args.model, args.dataset],
        enabled=not args.no_wandb,
    )

    # Log scalar summary metrics
    summary_metrics = {
        "eval/mean_dsc":            round(results["mean_dsc"], 4),
        "eval/mean_inference_ms":   results["mean_inference_ms"],
        "eval/throughput_vol_per_s": results["throughput_vol_per_s"],
        "eval/params_M":            round(n_params / 1e6, 3),
    }
    for cname, dsc in zip(results["class_names"], results["per_class_dsc"]):
        summary_metrics[f"eval/dsc_{cname}"] = round(dsc, 4)
    wandb_logger.log_metrics(summary_metrics)

    # Log per-class DSC as a table
    wandb_logger.log_table(
        table_name="eval/per_class_dsc",
        columns=["class", "dsc"],
        data=[[c, round(d, 4)] for c, d in
              zip(results["class_names"], results["per_class_dsc"])],
    )

    # Log per-case inference times as a table
    wandb_logger.log_table(
        table_name="eval/per_case_inference",
        columns=["case_idx", "inference_ms"],
        data=[[i, t] for i, t in
              enumerate(results["per_case_inference_ms"])],
    )

    wandb_logger.finish()


if __name__ == "__main__":
    main()
