#!/usr/bin/env python
"""
Parameter Count, GFLOPs & Inference Latency — No Training Required.

Run this FIRST (Phase 0) before any training. Takes ~5 minutes on CPU or GPU.

Usage:
    # All models, all 3 dataset patch sizes
    python -m benchmark.count_parameters

    # Specific models only
    python -m benchmark.count_parameters --models monai_unet se_with_res

    # Specific patch size override
    python -m benchmark.count_parameters --patch_size 64 96 96

    # Save CSV
    python -m benchmark.count_parameters --output params_table.csv

Output columns:
    Model | Display Name | Params(M) | GFLOPs | Latency_cpu(ms) | Latency_gpu(ms) | Throughput(vol/s)

NOTE: ptflops is required for GFLOPs:
    pip install ptflops
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import numpy as np

# ─── Path setup ─────────────────────────────────────────────────────────────
_root = Path(__file__).resolve().parent.parent.parent
_src  = _root / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from benchmark.model_registry import build_model, REGISTERED_MODELS, DISPLAY_NAMES
from benchmark.train_benchmark import DEFAULT_PATCH
from training.wandb_utils import WandBLogger


# ─── Measurement helpers ─────────────────────────────────────────────────────

def count_params(model: torch.nn.Module) -> float:
    """Trainable parameters in millions."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6


def get_gflops(model: torch.nn.Module, input_shape: tuple) -> float | None:
    """
    GFLOPs via ptflops (MACs ≈ 2×FLOPs; we report GMACs as is standard).
    Returns None if ptflops is not installed.
    """
    try:
        from ptflops import get_model_complexity_info
        macs, _ = get_model_complexity_info(
            model.cpu(), input_shape,
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False,
        )
        return round(macs / 1e9, 2)
    except ImportError:
        return None
    except Exception:
        return None


def measure_latency(
    model: torch.nn.Module,
    input_shape: tuple,
    device: str,
    n_warmup: int = 5,
    n_runs:   int = 20,
) -> float:
    """Mean inference latency in ms over n_runs forward passes."""
    model.eval().to(device)
    dummy = torch.randn(1, *input_shape).to(device)

    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(dummy)
    if device == "cuda":
        torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _  = model(dummy)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    return round(float(np.mean(times)), 1)


def measure_memory_mb(
    model: torch.nn.Module,
    input_shape: tuple,
    device: str = "cuda",
) -> float | None:
    """Peak GPU memory used during a single forward pass (MB)."""
    if device != "cuda" or not torch.cuda.is_available():
        return None
    try:
        model.eval().to(device)
        dummy = torch.randn(1, *input_shape).to(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            _ = model(dummy)
        peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        return round(peak, 1)
    except Exception:
        return None


# ─── Main benchmark ───────────────────────────────────────────────────────────

def run_parameter_benchmark(
    models: list,
    patch_sizes: dict,  # {dataset_name: (D, H, W)}
    in_channels: int = 1,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_csv: str = None,
):
    """
    Compute parameter count, GFLOPs, and latency for each model × patch_size.

    Args:
        models:      List of model keys to evaluate.
        patch_sizes: Dict mapping dataset name → patch size tuple.
        in_channels: Input channels (1 for MRI).
        device:      "cuda" or "cpu".
        output_csv:  If set, save results to this CSV file.
    """
    all_rows = []

    for dataset_name, patch_size in patch_sizes.items():
        # num_classes per dataset
        from benchmark.dataset_registry import DATASET_META
        num_classes = DATASET_META[dataset_name]["num_classes"]
        input_shape = (in_channels, *patch_size)

        print(f"\n{'='*70}")
        print(f" Dataset: {dataset_name} | Patch: {patch_size} | Classes: {num_classes}")
        print(f"{'='*70}")

        for name in models:
            display = DISPLAY_NAMES.get(name, name)
            print(f"\n  [{display}]", flush=True)

            try:
                model = build_model(name, in_channels, num_classes, patch_size)
            except Exception as e:
                print(f"    Build ERROR: {e}")
                all_rows.append({
                    "dataset": dataset_name, "model": name,
                    "display_name": display, "error": str(e),
                })
                continue

            # Parameters
            params = round(count_params(model), 3)
            print(f"    Params       : {params:.3f} M")

            # GFLOPs
            gflops = get_gflops(model, input_shape)
            if gflops is not None:
                print(f"    GFLOPs       : {gflops:.2f}")
            else:
                print(f"    GFLOPs       : N/A (install ptflops: pip install ptflops)")

            # CPU latency (small model only; skip for UNETR/SwinUNETR)
            if name in ("unetr", "swinunetr"):
                lat_cpu = "N/A (too slow on CPU)"
            else:
                try:
                    lat_cpu = measure_latency(model, input_shape, "cpu",
                                              n_warmup=2, n_runs=5)
                    print(f"    Latency (CPU): {lat_cpu} ms")
                except Exception as e:
                    lat_cpu = f"ERR: {e}"

            # GPU latency
            if torch.cuda.is_available():
                try:
                    lat_gpu = measure_latency(model, input_shape, "cuda",
                                              n_warmup=5, n_runs=20)
                    print(f"    Latency (GPU): {lat_gpu} ms")
                except Exception as e:
                    lat_gpu = f"ERR: {e}"

                # GPU memory
                mem_mb = measure_memory_mb(model, input_shape, "cuda")
                print(f"    Peak GPU mem : {mem_mb} MB" if mem_mb else "")
            else:
                lat_gpu = "N/A"
                mem_mb  = None

            all_rows.append({
                "dataset":      dataset_name,
                "patch_size":   str(patch_size),
                "model":        name,
                "display_name": display,
                "params_M":     params,
                "gflops":       gflops if gflops is not None else "N/A",
                "latency_cpu_ms": lat_cpu,
                "latency_gpu_ms": lat_gpu,
                "peak_gpu_mem_mb": mem_mb if mem_mb else "N/A",
            })

            # Free GPU memory between models
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ── Print summary table ───────────────────────────────────────────────────
    print(f"\n\n{'='*90}")
    print(f" PARAMETER COMPARISON TABLE")
    print(f"{'='*90}")
    header = f"{'Dataset':<14} {'Model':<28} {'Params(M)':<12} {'GFLOPs':<10} {'GPU Lat(ms)':<14} {'GPU Mem(MB)'}"
    print(header)
    print("─" * 90)
    for r in all_rows:
        if "error" in r:
            continue
        print(
            f"{r['dataset']:<14} "
            f"{r['display_name']:<28} "
            f"{str(r['params_M']):<12} "
            f"{str(r['gflops']):<10} "
            f"{str(r['latency_gpu_ms']):<14} "
            f"{str(r['peak_gpu_mem_mb'])}"
        )

    # ── Save CSV ──────────────────────────────────────────────────────────────
    if output_csv:
        out_path = Path(output_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "dataset", "patch_size", "model", "display_name",
            "params_M", "gflops", "latency_cpu_ms",
            "latency_gpu_ms", "peak_gpu_mem_mb",
        ]
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows([r for r in all_rows if "error" not in r])
        print(f"\nSaved → {out_path}")

    return all_rows


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Count parameters, GFLOPs, latency for benchmark models.",
    )
    p.add_argument("--models", nargs="+", default=REGISTERED_MODELS,
                   help="Model keys to evaluate (default: all)")
    p.add_argument("--datasets", nargs="+",
                   default=["panther_t1", "panther_t2", "uw_madison"],
                   help="Datasets (determines patch size and num_classes)")
    p.add_argument("--patch_size", type=int, nargs=3, default=None,
                   metavar=("D", "H", "W"),
                   help="Override patch size for all datasets")
    p.add_argument("--output", type=str,
                   default="./experiments/benchmark_results/params_table.csv")
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    # ── WandB ────────────────────────────────────────────────────────────────
    p.add_argument("--wandb_project",  type=str, default="benchmark-segmentation",
                   help="W&B project name")
    p.add_argument("--wandb_entity",   type=str, default=None,
                   help="W&B entity (username or team)")
    p.add_argument("--wandb_run_name", type=str, default=None,
                   help="W&B run name (default: params_benchmark)")
    p.add_argument("--no_wandb",       action="store_true",
                   help="Disable W&B logging")
    return p.parse_args()


def main():
    args = parse_args()

    if args.patch_size:
        patch_sizes = {d: tuple(args.patch_size) for d in args.datasets}
    else:
        patch_sizes = {d: DEFAULT_PATCH[d] for d in args.datasets}

    all_rows = run_parameter_benchmark(
        models=args.models,
        patch_sizes=patch_sizes,
        device=args.device,
        output_csv=args.output,
    )

    # ── WandB: log params/GFLOPs/latency table ───────────────────────────────
    wandb_logger = WandBLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name or "params_benchmark",
        config={"device": args.device, "datasets": args.datasets},
        tags=["benchmark", "params"],
        enabled=not args.no_wandb,
    )

    valid_rows = [r for r in all_rows if "error" not in r]
    if valid_rows:
        wandb_logger.log_table(
            table_name="benchmark/params_table",
            columns=[
                "dataset", "patch_size", "model", "display_name",
                "params_M", "gflops", "latency_cpu_ms",
                "latency_gpu_ms", "peak_gpu_mem_mb",
            ],
            data=[
                [
                    r.get("dataset", ""),
                    r.get("patch_size", ""),
                    r.get("model", ""),
                    r.get("display_name", ""),
                    r.get("params_M", ""),
                    r.get("gflops", ""),
                    r.get("latency_cpu_ms", ""),
                    r.get("latency_gpu_ms", ""),
                    r.get("peak_gpu_mem_mb", ""),
                ]
                for r in valid_rows
            ],
        )

    wandb_logger.finish()


if __name__ == "__main__":
    main()
