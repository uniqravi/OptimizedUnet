#!/usr/bin/env python
"""
Post-Training Evaluation Script for se_with_res Ablation Runs.

Evaluates ANY best.pth checkpoint on the correct dataset validation split
(last 20%, identical to benchmark) and reports:
  - DSC per class + mean DSC
  - Inference time per full MRI volume (ms)
  - Throughput (volumes / second)
  - Model parameter count (M)
  - Peak GPU memory allocated during inference (MB)
  - Peak GPU memory reserved by CUDA allocator (MB)
  - Peak CPU (RAM) usage during inference (MB)
  - Model checkpoint size on disk (MB)

Usage (from project root with venv active):
    # PANTHER Task-1 — res_blocks=0
    python evaluate_run.py \\
        --config   configs/task1_organ_config.yaml \\
        --dataset  panther_t1 \\
        --checkpoint experiments/task1_organ_detection/checkpoints/best.pth \\
        --image_dir /path/to/pantherData/ImagesTr \\
        --label_dir /path/to/pantherData/LabelsTr \\
        --num_res_blocks 0 \\
        --run_name t1_res_blocks_0 \\
        --wandb_project panther-t1-resblock-ablation

    # PANTHER Task-2 — res_blocks=3
    python evaluate_run.py \\
        --config   configs/organ_with_res_adamw.yaml \\
        --dataset  panther_t2 \\
        --checkpoint experiments/organ_with_res_deep_supervision/checkpoints/best.pth \\
        --image_dir /path/to/data/image \\
        --label_dir /path/to/data/label \\
        --num_res_blocks 3 \\
        --run_name t2_res_blocks_3 \\
        --wandb_project panther-t2-resblock-ablation

    # UW-Madison — res_blocks=1
    python evaluate_run.py \\
        --config   configs/uw_madison_gi_tract.yaml \\
        --dataset  uw_madison \\
        --checkpoint experiments/uw_madison_gi_tract/checkpoints/best.pth \\
        --data_dir /path/to/uw_madison_prepared \\
        --num_res_blocks 1 \\
        --run_name uw_res_blocks_1 \\
        --wandb_project uw-madison-resblock-ablation

    # Disable W&B:
        --no_wandb

Output:
    {output_dir}/{run_name}.csv   — one row with all metrics
    {output_dir}/all_runs.csv     — appended row (accumulates across runs)
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
from monai.utils import set_determinism

try:
    import psutil
    _PSUTIL = True
except ImportError:
    _PSUTIL = False

# ─── Path setup ──────────────────────────────────────────────────────────────
_root = Path(__file__).resolve().parent.parent.parent
_src  = Path(__file__).resolve().parent.parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from benchmark.dataset_registry import get_dataset, DATASET_META
from benchmark.train_benchmark  import DEFAULT_PATCH
from training.unet_training.config import UNetTrainingConfig
from training.wandb_utils import WandBLogger


# ─── Model builder ───────────────────────────────────────────────────────────

def build_model_from_config(config: UNetTrainingConfig, num_classes: int):
    from model.se_unet_with_res import SEUNetWithRes
    kwargs = dict(
        in_channels=config.in_channels,
        num_classes=num_classes,
        encoder_channels=tuple(config.encoder_channels),
        norm_type=config.norm_type,
        skip_mode=config.skip_mode,
        num_res_blocks=config.num_res_blocks,
        stem_stride=config.stem_stride,
    )
    # Only override stem_kernel_size when explicitly set in config.
    # When None, let the model use its class default (1,3,3) so that
    # checkpoints trained via organ_trainer.py (which never passed this
    # arg) load correctly.
    if config.stem_kernel_size is not None:
        kwargs["stem_kernel_size"] = config.stem_kernel_size
    return SEUNetWithRes(**kwargs)


# ─── Memory helpers ───────────────────────────────────────────────────────────

def _reset_gpu_memory_stats(device: str):
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def _get_gpu_memory_mb(device: str) -> dict:
    """
    Returns peak GPU memory since last reset.
      allocated_mb : memory actually used by tensors (tight measure)
      reserved_mb  : memory held by CUDA allocator (includes fragmentation)
    Both are the peak values recorded during the inference loop.
    """
    if device == "cuda" and torch.cuda.is_available():
        return {
            "gpu_peak_allocated_mb": round(
                torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
            "gpu_peak_reserved_mb":  round(
                torch.cuda.max_memory_reserved()  / (1024 ** 2), 1),
        }
    return {"gpu_peak_allocated_mb": None, "gpu_peak_reserved_mb": None}


def _get_cpu_memory_mb() -> float | None:
    """Current process RSS (resident set size) in MB — proxy for peak RAM usage."""
    if _PSUTIL:
        return round(
            psutil.Process().memory_info().rss / (1024 ** 2), 1)
    return None


# ─── Evaluation ──────────────────────────────────────────────────────────────

def evaluate(
    model: torch.nn.Module,
    val_loader,
    dataset_meta: dict,
    patch_size: tuple,
    device: str,
    sw_batch_size: int = 4,
    sw_overlap:    float = 0.5,
) -> dict:
    """
    Sliding window inference on all validation volumes.

    Memory measured as:
      - GPU: peak allocated / reserved across the entire inference loop
      - CPU: RSS just before and just after the loop; delta reported

    Returns dict with:
        mean_dsc, per_class_dsc, class_names,
        per_case_dsc, mean_inference_ms, throughput_vol_per_s,
        gpu_peak_allocated_mb, gpu_peak_reserved_mb,
        cpu_before_mb, cpu_after_mb, cpu_delta_mb
    """
    num_classes   = dataset_meta["num_classes"]
    is_multilabel = dataset_meta["is_multilabel"]
    class_names   = dataset_meta["class_names"]

    dice_metric = DiceMetric(
        include_background=is_multilabel,
        reduction="none",
        get_not_nans=True,
    )

    if is_multilabel:
        post_pred  = AsDiscrete(threshold=0.5)
        post_label = torch.nn.Identity()
    else:
        post_pred  = AsDiscrete(argmax=True, to_onehot=num_classes)
        post_label = AsDiscrete(to_onehot=num_classes)

    model.eval().to(device)
    inference_times_ms = []

    # ── Baseline memory before inference loop ─────────────────────────────────
    _reset_gpu_memory_stats(device)
    cpu_before_mb = _get_cpu_memory_mb()

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            # Time: start after data is on device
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

    # ── Memory after inference loop ───────────────────────────────────────────
    cpu_after_mb = _get_cpu_memory_mb()
    gpu_mem      = _get_gpu_memory_mb(device)

    scores, _ = dice_metric.aggregate()
    dice_metric.reset()

    scores_np = scores.cpu().numpy()

    per_class_mean = []
    for c in range(scores_np.shape[1]):
        col   = scores_np[:, c]
        valid = col[~np.isnan(col)]
        per_class_mean.append(float(valid.mean()) if len(valid) > 0 else float("nan"))

    mean_dsc          = float(np.nanmean(scores_np))
    mean_inference_ms = float(np.mean(inference_times_ms))
    throughput        = round(1000.0 / mean_inference_ms, 3)
    display_classes   = class_names[1:] if not is_multilabel else class_names

    cpu_delta = (
        round(cpu_after_mb - cpu_before_mb, 1)
        if cpu_before_mb is not None and cpu_after_mb is not None
        else None
    )

    return {
        "mean_dsc":              round(mean_dsc, 4),
        "per_class_dsc":         [round(v, 4) for v in per_class_mean],
        "class_names":           display_classes,
        "per_case_dsc":          scores_np.tolist(),
        "mean_inference_ms":     round(mean_inference_ms, 1),
        "throughput_vol_per_s":  throughput,
        "num_val_cases":         scores_np.shape[0],
        # Memory
        "gpu_peak_allocated_mb": gpu_mem["gpu_peak_allocated_mb"],
        "gpu_peak_reserved_mb":  gpu_mem["gpu_peak_reserved_mb"],
        "cpu_before_mb":         cpu_before_mb,
        "cpu_after_mb":          cpu_after_mb,
        "cpu_delta_mb":          cpu_delta,
    }


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate a trained se_with_res checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config",     required=True,
                   help="YAML config used for training")
    p.add_argument("--dataset",    required=True,
                   choices=["panther_t1", "panther_t2", "uw_madison"])
    p.add_argument("--checkpoint", required=True,
                   help="Path to best.pth saved by trainer")

    p.add_argument("--data_dir",   default=None)
    p.add_argument("--image_dir",  default=None)
    p.add_argument("--label_dir",  default=None)

    # Architecture overrides (take precedence over YAML)
    p.add_argument("--num_res_blocks",    type=int,   default=None)
    p.add_argument("--encoder_channels",  type=int,   nargs="+", default=None)
    p.add_argument("--skip_mode",         default=None)

    p.add_argument("--patch_size",    type=int, nargs=3, default=None,
                   metavar=("D", "H", "W"))
    p.add_argument("--sw_batch_size", type=int,   default=4)
    p.add_argument("--sw_overlap",    type=float, default=0.5)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--run_name",    default=None)
    p.add_argument("--output_dir",  default="./experiments/eval_results")

    p.add_argument("--wandb_project", default=None)
    p.add_argument("--wandb_entity",  default=None)
    p.add_argument("--no_wandb",      action="store_true")

    return p.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_determinism(args.seed)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"ERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    if not _PSUTIL:
        print("  [WARN] psutil not installed — CPU memory will not be measured.")
        print("         Install with: pip install psutil")

    run_name = args.run_name or f"{args.dataset}_{ckpt_path.parent.parent.name}"

    # ── Load config + apply overrides ────────────────────────────────────────
    config = UNetTrainingConfig.load_yaml(args.config)
    if args.num_res_blocks    is not None: config.num_res_blocks    = args.num_res_blocks
    if args.encoder_channels  is not None: config.encoder_channels  = tuple(args.encoder_channels)
    if args.skip_mode         is not None: config.skip_mode         = args.skip_mode

    meta       = DATASET_META[args.dataset]
    patch_size = tuple(args.patch_size) if args.patch_size else DEFAULT_PATCH[args.dataset]

    print(f"\n{'='*65}")
    print(f" Evaluating: {run_name}")
    print(f"{'='*65}")
    print(f"  Dataset        : {args.dataset} | patch={patch_size}")
    print(f"  Checkpoint     : {ckpt_path}")
    print(f"  num_res_blocks : {config.num_res_blocks}")
    print(f"  encoder_ch     : {list(config.encoder_channels)}")
    print(f"  skip_mode      : {config.skip_mode}  |  norm: {config.norm_type}")
    print(f"  device         : {args.device}")

    # ── Val data loader ───────────────────────────────────────────────────────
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
    print(f"  Val cases      : {dataset_meta['num_val']}")

    # ── Build model + load weights ────────────────────────────────────────────
    model = build_model_from_config(config, num_classes=meta["num_classes"])
    ckpt  = torch.load(ckpt_path, map_location=args.device)
    state_dict = (
        ckpt.get("model_state_dict")
        or ckpt.get("state_dict")
        or ckpt
    )
    model.load_state_dict(state_dict)
    saved_epoch    = ckpt.get("epoch", "?")
    saved_best_dsc = ckpt.get("best_metric", ckpt.get("val_dsc", "?"))
    print(f"  Saved epoch    : {saved_epoch}  best_dsc(training)={saved_best_dsc}")

    n_params     = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_M     = round(n_params / 1e6, 3)
    ckpt_size_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)
    print(f"  Params         : {params_M}M  |  checkpoint size: {ckpt_size_mb}MB")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print(f"\nRunning sliding window inference ...")
    results = evaluate(
        model=model,
        val_loader=val_loader,
        dataset_meta=dataset_meta,
        patch_size=patch_size,
        device=args.device,
        sw_batch_size=args.sw_batch_size,
        sw_overlap=args.sw_overlap,
    )

    # ── Print ─────────────────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Results: {run_name}")
    print(f"{'─'*55}")
    for cname, dsc in zip(results["class_names"], results["per_class_dsc"]):
        print(f"  DSC [{cname:<20}]: {dsc:.4f}")
    print(f"  DSC [mean               ]: {results['mean_dsc']:.4f}")
    print(f"  Inference / volume (mean): {results['mean_inference_ms']:.1f} ms")
    print(f"  Throughput               : {results['throughput_vol_per_s']:.3f} vol/s")
    print(f"  Params                   : {params_M} M")
    print(f"  --- Memory ---")
    if results["gpu_peak_allocated_mb"] is not None:
        print(f"  GPU peak allocated       : {results['gpu_peak_allocated_mb']} MB")
        print(f"  GPU peak reserved        : {results['gpu_peak_reserved_mb']} MB")
    else:
        print(f"  GPU memory               : N/A (CPU device)")
    if results["cpu_before_mb"] is not None:
        print(f"  CPU RSS before inference : {results['cpu_before_mb']} MB")
        print(f"  CPU RSS after  inference : {results['cpu_after_mb']} MB")
        print(f"  CPU RSS delta            : {results['cpu_delta_mb']:+.1f} MB")
    else:
        print(f"  CPU memory               : N/A (psutil not installed)")
    print(f"{'─'*55}")

    # ── Save CSV ──────────────────────────────────────────────────────────────
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    run_csv = output_dir / f"{run_name}.csv"
    _write_csv(run_csv, run_name, args, config, patch_size,
               params_M, ckpt_size_mb, results, saved_epoch, saved_best_dsc,
               write_header=True, append=False)

    all_csv = output_dir / "all_runs.csv"
    _write_csv(all_csv, run_name, args, config, patch_size,
               params_M, ckpt_size_mb, results, saved_epoch, saved_best_dsc,
               write_header=not all_csv.exists(), append=True)

    print(f"\nCSV  → {run_csv}")
    print(f"All  → {all_csv}")

    # ── W&B ───────────────────────────────────────────────────────────────────
    if not args.no_wandb and args.wandb_project:
        wandb_logger = WandBLogger(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config={
                "dataset":          args.dataset,
                "num_res_blocks":   config.num_res_blocks,
                "encoder_channels": list(config.encoder_channels),
                "skip_mode":        config.skip_mode,
                "norm_type":        config.norm_type,
                "patch_size":       list(patch_size),
                "params_M":         params_M,
            },
            tags=["eval", args.dataset, f"res{config.num_res_blocks}"],
            enabled=True,
        )
        metrics = {
            "eval/mean_dsc":             results["mean_dsc"],
            "eval/mean_inference_ms":    results["mean_inference_ms"],
            "eval/throughput_vol_per_s": results["throughput_vol_per_s"],
            "eval/params_M":             params_M,
            "eval/num_val_cases":        results["num_val_cases"],
        }
        for cname, dsc in zip(results["class_names"], results["per_class_dsc"]):
            metrics[f"eval/dsc_{cname}"] = dsc
        if results["gpu_peak_allocated_mb"] is not None:
            metrics["eval/gpu_peak_allocated_mb"] = results["gpu_peak_allocated_mb"]
            metrics["eval/gpu_peak_reserved_mb"]  = results["gpu_peak_reserved_mb"]
        if results["cpu_delta_mb"] is not None:
            metrics["eval/cpu_delta_mb"] = results["cpu_delta_mb"]

        wandb_logger.log_metrics(metrics)
        wandb_logger.log_table(
            table_name="eval/per_class_dsc",
            columns=["class", "dsc"],
            data=[[c, d] for c, d in zip(results["class_names"],
                                          results["per_class_dsc"])],
        )
        wandb_logger.finish()
        print(f"W&B  → {args.wandb_project}/{run_name}")


# ─── CSV writer ───────────────────────────────────────────────────────────────

def _write_csv(path, run_name, args, config, patch_size,
               params_M, ckpt_size_mb, results, saved_epoch, saved_best_dsc,
               write_header=True, append=False):
    mode = "a" if append else "w"
    class_cols = [f"dsc_{c}" for c in results["class_names"]]
    with open(path, mode, newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "run_name", "dataset",
                "num_res_blocks", "encoder_channels", "skip_mode", "norm_type",
                "patch_size", "params_M", "ckpt_size_mb",
                "mean_dsc",
            ] + class_cols + [
                "mean_inference_ms", "throughput_vol_per_s", "num_val_cases",
                "gpu_peak_allocated_mb", "gpu_peak_reserved_mb",
                "cpu_before_mb", "cpu_after_mb", "cpu_delta_mb",
                "saved_epoch", "best_dsc_training",
            ])
        writer.writerow([
            run_name, args.dataset,
            config.num_res_blocks,
            "-".join(str(c) for c in config.encoder_channels),
            config.skip_mode, config.norm_type,
            "x".join(str(d) for d in patch_size),
            params_M, ckpt_size_mb,
            results["mean_dsc"],
        ] + results["per_class_dsc"] + [
            results["mean_inference_ms"],
            results["throughput_vol_per_s"],
            results["num_val_cases"],
            results["gpu_peak_allocated_mb"],
            results["gpu_peak_reserved_mb"],
            results["cpu_before_mb"],
            results["cpu_after_mb"],
            results["cpu_delta_mb"],
            saved_epoch,
            saved_best_dsc,
        ])


if __name__ == "__main__":
    main()
