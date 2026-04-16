#!/usr/bin/env python
"""
3-Stage Evaluation: PyTorch → ONNX → ONNX + Post-processing

Evaluates the proposed 3D Optimized-UNet (se_with_res) on the last 20% validation
split of each dataset, identical to the benchmark evaluation protocol, across three
consecutive stages:

  Stage 1: PyTorch model — sliding window inference (FP32)
  Stage 2: ONNX model    — same sliding window via ONNX Runtime (CPU)
  Stage 3: ONNX + Post-processing — largest-component + hole-fill applied per-class

Outputs:
  - Per-dataset console table (DSC per class + mean, inference time, model size)
  - onnx_eval_results.csv   — machine-readable summary
  - onnx_eval_{dataset}.csv — per-case DSC for each stage

Usage (run from project root with venv active):
    python evaluate_onnx_postprocessing.py \\
        --t1_image_dir /path/to/pantherData/ImagesTr \\
        --t1_label_dir /path/to/pantherData/LabelsTr \\
        --t2_image_dir /path/to/data/image \\
        --t2_label_dir /path/to/data/label \\
        --uw_data_dir  /path/to/uw_madison_prepared \\
        --checkpoint_dir ./experiments/benchmark \\
        --output_dir ./experiments/onnx_eval

    # Skip datasets you don't have locally (all are optional):
    python evaluate_onnx_postprocessing.py \\
        --t1_image_dir /path/to/pantherData/ImagesTr \\
        --t1_label_dir /path/to/pantherData/LabelsTr

    # Use Colab default paths (no path args needed if running on Colab):
    python evaluate_onnx_postprocessing.py
"""

import argparse
import csv
import os
import sys
import time
import tempfile
from pathlib import Path

import numpy as np
import torch
from monai.inferers import sliding_window_inference
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
from monai.utils import set_determinism
from scipy import ndimage

# ─── Path setup ──────────────────────────────────────────────────────────────
_root = Path(__file__).resolve().parent.parent.parent
_src  = Path(__file__).resolve().parent.parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from benchmark.model_registry   import build_model, DISPLAY_NAMES
from benchmark.dataset_registry import get_dataset, DATASET_META
from benchmark.train_benchmark  import DEFAULT_PATCH


# ─── ONNX sliding-window wrapper ─────────────────────────────────────────────

class ONNXPredictor:
    """
    Wraps an ONNX Runtime session so it can be passed directly to
    monai.inferers.sliding_window_inference as the `predictor` callable.

    Uses CUDAExecutionProvider when CUDA is available so that ONNX inference
    runs on the same device as PyTorch — making the timing comparison fair.
    Falls back to CPUExecutionProvider automatically if CUDA is unavailable
    or onnxruntime-gpu is not installed.

    Input : torch.Tensor  (B, C, D, H, W)  on any device
    Output: torch.Tensor  (B, num_classes, D, H, W)  on the same device
    """

    def __init__(self, onnx_path: str, use_gpu: bool = True):
        import onnxruntime as ort
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # Prefer CUDA if available — keeps comparison fair with PyTorch GPU timing
        available = ort.get_available_providers()
        if use_gpu and "CUDAExecutionProvider" in available:
            providers = [
                ("CUDAExecutionProvider", {"device_id": 0}),
                "CPUExecutionProvider",
            ]
            self._device = "cuda"
            print(f"  [ONNXPredictor] Using CUDAExecutionProvider")
        else:
            providers = ["CPUExecutionProvider"]
            self._device = "cpu"
            print(f"  [ONNXPredictor] Using CPUExecutionProvider"
                  f"{'  (onnxruntime-gpu not installed)' if use_gpu else ''}")

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=providers,
        )
        self.input_name  = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        # Report actual provider chosen (may fall back to CPU)
        self._active_provider = self.session.get_providers()[0]
        print(f"  [ONNXPredictor] Active provider: {self._active_provider}")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        np_input = x.cpu().numpy().astype(np.float32)
        np_out   = self.session.run([self.output_name], {self.input_name: np_input})[0]
        return torch.from_numpy(np_out).to(x.device)


# ─── Post-processing helpers ──────────────────────────────────────────────────

def postprocess_mask_3d(mask_np: np.ndarray) -> np.ndarray:
    """
    Largest-component filter + hole fill for a single binary 3D mask (D, H, W).
    Returns same dtype.
    """
    binary = mask_np > 0
    structure = ndimage.generate_binary_structure(3, 3)  # 26-connectivity

    labeled, n_comp = ndimage.label(binary, structure=structure)
    if n_comp == 0:
        return np.zeros_like(mask_np)

    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    largest = sizes.argmax()
    filtered = (labeled == largest)

    # Fill internal holes
    filled = ndimage.binary_fill_holes(filtered)
    return filled.astype(mask_np.dtype)


def postprocess_predictions(preds_post, is_multilabel: bool, num_classes: int):
    """
    Apply post-processing to a list of per-case binarised predictions.

    preds_post: list of tensors, each (num_foreground_classes, D, H, W)  — already binarised
    Returns:    list of tensors with same shapes, post-processed
    """
    result = []
    for pred in preds_post:
        # pred: (C, D, H, W)
        pred_np = pred.cpu().numpy()
        if is_multilabel:
            # Each channel is an independent binary mask
            clean = np.zeros_like(pred_np)
            for c in range(pred_np.shape[0]):
                clean[c] = postprocess_mask_3d(pred_np[c])
        else:
            # Softmax → one-hot → channel 1 is pancreas (foreground)
            # pred_np shape: (num_classes, D, H, W)  — one-hot
            # Post-process foreground channel (index 1)
            clean = pred_np.copy()
            fg = postprocess_mask_3d(pred_np[1])
            clean[1] = fg
            clean[0] = 1 - fg   # background is complement
        result.append(torch.from_numpy(clean).to(pred.device))
    return result


# ─── Core evaluation (single stage) ──────────────────────────────────────────

def evaluate_stage(
    predictor,            # callable: Tensor → Tensor
    val_loader,
    dataset_meta: dict,
    patch_size: tuple,
    device: str,
    sw_batch_size: int = 2,
    sw_overlap: float = 0.5,
    apply_postproc: bool = False,
) -> dict:
    """
    Run one evaluation stage (PyTorch / ONNX / ONNX+postproc).

    Returns dict with mean_dsc, per_class_dsc, class_names,
    per_case_dsc, mean_inference_ms.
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

    inference_times_ms = []
    per_case_dsc_raw   = []

    with torch.no_grad():
        for batch in val_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)

            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            preds = sliding_window_inference(
                inputs=images,
                roi_size=patch_size,
                sw_batch_size=sw_batch_size,
                predictor=predictor,
                overlap=sw_overlap,
            )

            if device == "cuda":
                torch.cuda.synchronize()
            inference_times_ms.append((time.perf_counter() - t0) * 1000)

            # Binarise predictions
            if is_multilabel:
                preds_post  = [post_pred(torch.sigmoid(p)) for p in preds]
                labels_post = [l for l in labels]
            else:
                preds_post  = [post_pred(p)  for p in preds]
                labels_post = [post_label(l) for l in labels]

            # Optional: post-process binarised masks
            if apply_postproc:
                preds_post = postprocess_predictions(preds_post, is_multilabel, num_classes)

            dice_metric(y_pred=preds_post, y=labels_post)

    scores, _ = dice_metric.aggregate()
    dice_metric.reset()

    scores_np = scores.cpu().numpy()
    per_case_dsc_raw = scores_np.tolist()

    per_class_mean = []
    for c in range(scores_np.shape[1]):
        col   = scores_np[:, c]
        valid = col[~np.isnan(col)]
        per_class_mean.append(float(valid.mean()) if len(valid) > 0 else float("nan"))

    mean_dsc           = float(np.nanmean(scores_np))
    mean_inference_ms  = float(np.mean(inference_times_ms))

    # Class names: skip background for softmax models
    display_classes = class_names[1:] if not is_multilabel else class_names

    return {
        "mean_dsc":            round(mean_dsc, 4),
        "per_class_dsc":       [round(v, 4) for v in per_class_mean],
        "class_names":         display_classes,
        "per_case_dsc":        per_case_dsc_raw,
        "mean_inference_ms":   round(mean_inference_ms, 1),
    }


# ─── Dataset evaluation (all 3 stages) ───────────────────────────────────────

def evaluate_dataset(
    dataset_name: str,
    checkpoint_path: Path,
    image_dir,
    label_dir,
    data_dir,
    output_dir: Path,
    patch_size: tuple,
    device: str,
    seed: int = 42,
) -> dict:
    """
    Run all 3 stages for one dataset.
    Returns a dict keyed by stage name, each containing the evaluate_stage output.
    """
    meta = DATASET_META[dataset_name]
    print(f"\n{'='*70}")
    print(f" Dataset: {dataset_name.upper()} | Patch: {patch_size}")
    print(f"{'='*70}")

    # ── Load validation data ──────────────────────────────────────────────────
    _, val_loader, dataset_meta = get_dataset(
        name=dataset_name,
        patch_size=patch_size,
        data_dir=str(data_dir) if data_dir else None,
        image_dir=str(image_dir) if image_dir else None,
        label_dir=str(label_dir) if label_dir else None,
        batch_size=1,
        num_samples=1,
        seed=seed,
        val_only=True,
    )

    # ── Build + load PyTorch model ────────────────────────────────────────────
    model = build_model(
        name="se_with_res",
        in_channels=1,
        num_classes=meta["num_classes"],
        patch_size=patch_size,
    )
    ckpt      = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state_dict)
    model.eval().to(device)
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Epoch: {ckpt.get('epoch','?')}  val_dsc={ckpt.get('val_dsc','?')}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  PyTorch params: {n_params/1e6:.3f}M")

    # ── Stage 1: PyTorch ──────────────────────────────────────────────────────
    print(f"\n[Stage 1] PyTorch inference...")
    results_pytorch = evaluate_stage(
        predictor=model,
        val_loader=val_loader,
        dataset_meta=dataset_meta,
        patch_size=patch_size,
        device=device,
        apply_postproc=False,
    )
    _print_stage_summary("PyTorch", results_pytorch)

    # ── Export to ONNX ────────────────────────────────────────────────────────
    onnx_dir  = output_dir / dataset_name
    onnx_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = str(onnx_dir / "se_with_res.onnx")

    dummy_patch = (1, 1) + tuple(patch_size)
    dummy_input = torch.randn(*dummy_patch, requires_grad=False).to(device)
    print(f"\n[ONNX Export] dummy shape: {dummy_patch}")

    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["output"],
            verbose=False,
        )
    onnx_size_mb = Path(onnx_path).stat().st_size / (1024 ** 2)
    print(f"  Saved: {onnx_path}  ({onnx_size_mb:.2f} MB)")

    # Verify ONNX vs PyTorch on dummy input
    import onnxruntime as ort
    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    # Verification always on CPU to get a clean numerical diff (no CUDA fp16 rounding)
    with torch.no_grad():
        pt_out  = model(dummy_input).cpu().numpy()
    onnx_out = ort_session.run(["output"], {"input": dummy_input.cpu().numpy()})[0]
    max_diff = float(np.abs(pt_out - onnx_out).max())
    print(f"  Verification max-diff PyTorch vs ONNX (dummy): {max_diff:.6f}")

    onnx_predictor = ONNXPredictor(onnx_path, use_gpu=(device == "cuda"))

    # ── Stage 2: ONNX ─────────────────────────────────────────────────────────
    print(f"\n[Stage 2] ONNX Runtime inference (CPU)...")
    results_onnx = evaluate_stage(
        predictor=onnx_predictor,
        val_loader=val_loader,
        dataset_meta=dataset_meta,
        patch_size=patch_size,
        device=device,
        apply_postproc=False,
    )
    _print_stage_summary("ONNX", results_onnx)

    # ── Stage 3: ONNX + Post-processing ──────────────────────────────────────
    print(f"\n[Stage 3] ONNX + post-processing (largest component + hole fill)...")
    results_postproc = evaluate_stage(
        predictor=onnx_predictor,
        val_loader=val_loader,
        dataset_meta=dataset_meta,
        patch_size=patch_size,
        device=device,
        apply_postproc=True,
    )
    _print_stage_summary("ONNX+PostProc", results_postproc)

    # ── Save per-case CSV ─────────────────────────────────────────────────────
    _save_per_case_csv(
        output_dir / f"onnx_eval_{dataset_name}.csv",
        dataset_name,
        results_pytorch,
        results_onnx,
        results_postproc,
    )

    return {
        "pytorch":   results_pytorch,
        "onnx":      results_onnx,
        "postproc":  results_postproc,
        "params_M":  round(n_params / 1e6, 3),
        "onnx_size_mb": round(onnx_size_mb, 2),
        "max_diff_dummy": round(max_diff, 6),
    }


# ─── Printing helpers ─────────────────────────────────────────────────────────

def _print_stage_summary(label: str, r: dict):
    print(f"  [{label}]")
    for cname, dsc in zip(r["class_names"], r["per_class_dsc"]):
        print(f"    DSC [{cname:<15}]: {dsc:.4f}")
    print(f"    DSC [mean           ]: {r['mean_dsc']:.4f}")
    print(f"    Inference time (mean): {r['mean_inference_ms']:.1f} ms")


def _print_comparison_table(dataset_name: str, stages: dict):
    """Print a side-by-side comparison table for all 3 stages."""
    r_pt = stages["pytorch"]
    r_on = stages["onnx"]
    r_pp = stages["postproc"]
    cls  = r_pt["class_names"]

    print(f"\n{'─'*72}")
    print(f"  {dataset_name.upper()} — 3-Stage Comparison  "
          f"(params={stages['params_M']}M  ONNX={stages['onnx_size_mb']}MB)")
    print(f"{'─'*72}")
    hdr = f"  {'Metric':<25} {'PyTorch':>12} {'ONNX':>12} {'ONNX+PostProc':>15}"
    print(hdr)
    print(f"  {'─'*67}")

    for cname, dv, dq, dp in zip(cls, r_pt["per_class_dsc"],
                                   r_on["per_class_dsc"],
                                   r_pp["per_class_dsc"]):
        delta_onnx = dq - dv
        delta_pp   = dp - dq
        print(f"  DSC [{cname:<20}] {dv:>12.4f} {dq:>12.4f}  {dp:>14.4f}"
              f"   (Δonnx={delta_onnx:+.4f}  Δpp={delta_pp:+.4f})")

    dm_v  = r_pt["mean_dsc"]
    dm_q  = r_on["mean_dsc"]
    dm_p  = r_pp["mean_dsc"]
    print(f"  {'DSC mean':<25} {dm_v:>12.4f} {dm_q:>12.4f}  {dm_p:>14.4f}"
          f"   (Δonnx={dm_q-dm_v:+.4f}  Δpp={dm_p-dm_q:+.4f})")
    print(f"  {'Inference (ms)':<25} {r_pt['mean_inference_ms']:>12.1f}"
          f" {r_on['mean_inference_ms']:>12.1f}  {r_pp['mean_inference_ms']:>14.1f}")
    print(f"  ONNX max-diff (dummy): {stages['max_diff_dummy']:.6f}")
    print(f"{'─'*72}")


# ─── CSV writers ──────────────────────────────────────────────────────────────

def _save_per_case_csv(csv_path: Path, dataset_name: str, r_pt, r_on, r_pp):
    """Save per-case DSC across all 3 stages."""
    cls = r_pt["class_names"]
    n   = len(r_pt["per_case_dsc"])

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        # Header
        header = ["dataset", "case_idx"]
        for stage in ["pytorch", "onnx", "onnx_postproc"]:
            for c in cls:
                header.append(f"{stage}_dsc_{c}")
            header.append(f"{stage}_mean_dsc")
        writer.writerow(header)

        # Rows
        for i in range(n):
            row = [dataset_name, i]
            for r in [r_pt, r_on, r_pp]:
                case_dscs = r["per_case_dsc"][i]          # list of per-class DSC
                row.extend([round(v, 4) for v in case_dscs])
                row.append(round(float(np.nanmean(case_dscs)), 4))
            writer.writerow(row)

    print(f"  Per-case CSV → {csv_path}")


def _save_summary_csv(csv_path: Path, all_results: dict):
    """Save one-row-per-(dataset, stage) summary CSV."""
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset", "stage",
            "mean_dsc", "mean_inference_ms",
            "params_M", "onnx_size_mb",
            "class_names", "per_class_dsc",
        ])
        for dataset_name, stages in all_results.items():
            for stage_key, stage_label in [
                ("pytorch",  "PyTorch"),
                ("onnx",     "ONNX"),
                ("postproc", "ONNX+PostProc"),
            ]:
                r = stages[stage_key]
                writer.writerow([
                    dataset_name,
                    stage_label,
                    r["mean_dsc"],
                    r["mean_inference_ms"],
                    stages["params_M"],
                    stages["onnx_size_mb"] if stage_key != "pytorch" else "N/A",
                    "|".join(r["class_names"]),
                    "|".join(str(v) for v in r["per_class_dsc"]),
                ])
    print(f"\nSummary CSV → {csv_path}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="3-stage evaluation: PyTorch → ONNX → ONNX+PostProc",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # PANTHER Task-1
    p.add_argument("--t1_image_dir", default=None,
                   help="PANTHER T1 ImagesTr directory")
    p.add_argument("--t1_label_dir", default=None,
                   help="PANTHER T1 LabelsTr directory")
    # PANTHER Task-2
    p.add_argument("--t2_image_dir", default=None,
                   help="PANTHER T2 image directory (usually .../data/image)")
    p.add_argument("--t2_label_dir", default=None,
                   help="PANTHER T2 label directory (usually .../data/label)")
    # UW-Madison
    p.add_argument("--uw_data_dir", default=None,
                   help="UW-Madison prepared directory (contains data_dicts.json)")
    # Checkpoints
    p.add_argument("--checkpoint_dir", default="./experiments/benchmark",
                   help="Root dir of benchmark checkpoints "
                        "(structure: {root}/{dataset}/se_with_res/best_model.pth)")
    p.add_argument("--t1_checkpoint", default=None,
                   help="Direct path to T1 se_with_res best_model.pth")
    p.add_argument("--t2_checkpoint", default=None,
                   help="Direct path to T2 se_with_res best_model.pth")
    p.add_argument("--uw_checkpoint", default=None,
                   help="Direct path to UW-Madison se_with_res best_model.pth")
    # Output
    p.add_argument("--output_dir", default="./experiments/onnx_eval")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed",   type=int, default=42)
    # Patch sizes (override defaults)
    p.add_argument("--t1_patch", type=int, nargs=3, default=None)
    p.add_argument("--t2_patch", type=int, nargs=3, default=None)
    p.add_argument("--uw_patch", type=int, nargs=3, default=None)
    return p.parse_args()


def _resolve_checkpoint(direct_path, checkpoint_dir, dataset_name):
    """Return Path to best_model.pth or None if it doesn't exist."""
    if direct_path:
        p = Path(direct_path)
    else:
        p = Path(checkpoint_dir) / dataset_name / "se_with_res" / "best_model.pth"
    if not p.exists():
        print(f"  [SKIP] Checkpoint not found: {p}")
        return None
    return p


def main():
    args = parse_args()
    set_determinism(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    print(f"\nDevice: {device}")

    datasets_to_run = {
        "panther_t1": dict(
            checkpoint=_resolve_checkpoint(
                args.t1_checkpoint, args.checkpoint_dir, "panther_t1"),
            image_dir=args.t1_image_dir,
            label_dir=args.t1_label_dir,
            data_dir=None,
            patch_size=tuple(args.t1_patch) if args.t1_patch else DEFAULT_PATCH["panther_t1"],
        ),
        "panther_t2": dict(
            checkpoint=_resolve_checkpoint(
                args.t2_checkpoint, args.checkpoint_dir, "panther_t2"),
            image_dir=args.t2_image_dir,
            label_dir=args.t2_label_dir,
            data_dir=None,
            patch_size=tuple(args.t2_patch) if args.t2_patch else DEFAULT_PATCH["panther_t2"],
        ),
        "uw_madison": dict(
            checkpoint=_resolve_checkpoint(
                args.uw_checkpoint, args.checkpoint_dir, "uw_madison"),
            image_dir=None,
            label_dir=None,
            data_dir=args.uw_data_dir,
            patch_size=tuple(args.uw_patch) if args.uw_patch else DEFAULT_PATCH["uw_madison"],
        ),
    }

    all_results = {}

    for dataset_name, cfg in datasets_to_run.items():
        if cfg["checkpoint"] is None:
            print(f"\n[{dataset_name}] Skipped — no checkpoint found.")
            continue

        try:
            stages = evaluate_dataset(
                dataset_name=dataset_name,
                checkpoint_path=cfg["checkpoint"],
                image_dir=cfg["image_dir"],
                label_dir=cfg["label_dir"],
                data_dir=cfg["data_dir"],
                output_dir=output_dir,
                patch_size=cfg["patch_size"],
                device=device,
                seed=args.seed,
            )
            all_results[dataset_name] = stages
            _print_comparison_table(dataset_name, stages)

        except FileNotFoundError as e:
            print(f"\n[{dataset_name}] Skipped — {e}")
        except Exception as e:
            import traceback
            print(f"\n[{dataset_name}] ERROR: {e}")
            traceback.print_exc()

    if all_results:
        _save_summary_csv(output_dir / "onnx_eval_results.csv", all_results)
        print(f"\nAll outputs saved to: {output_dir}")
    else:
        print("\nNo datasets were evaluated. Provide checkpoint and data paths.")


if __name__ == "__main__":
    main()
