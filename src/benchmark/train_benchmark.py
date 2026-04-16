#!/usr/bin/env python
"""
Benchmark Training Script.

Trains one model on one dataset. Run this once per model × dataset combination.
Results (best checkpoint + training CSV) are saved to:
    {output_dir}/{dataset}/{model}/

Usage:
    # PANTHER Task-2 (pancreas, binary)
    python -m benchmark.train_benchmark \
        --model se_with_res \
        --dataset panther_t2 \
        --data_dir /path/to/PANTHER_Task2 \
        --output_dir ./experiments/benchmark \
        --epochs 200

    # UW-Madison (GI tract, multi-label)
    python -m benchmark.train_benchmark \
        --model attention_unet \
        --dataset uw_madison \
        --data_dir /path/to/uw_madison_prepared \
        --output_dir ./experiments/benchmark \
        --epochs 200

    # List available models and datasets
    python -m benchmark.train_benchmark --list

Patch sizes (per dataset, tuned for A100 40GB):
    panther_t1  → (64, 128, 128)  [T1-MRI, Z=3mm]
    panther_t2  → (64, 96, 96)    [T2-MRI-LINAC, Z=2mm]
    uw_madison  → (64, 192, 192)  [stacked PNGs, covers p95 large bowel bbox]

NOTE: SwinUNETR requires patch_size divisible by 32 in each dim.
      UNETR img_size at build time must match roi_size at inference.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

# ─── Path setup ─────────────────────────────────────────────────────────────
_root = Path(__file__).resolve().parent.parent.parent
_src  = _root / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from monai.losses import DiceCELoss, DiceLoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.transforms import AsDiscrete
from monai.utils import set_determinism

from benchmark.model_registry import build_model, REGISTERED_MODELS, DISPLAY_NAMES
from benchmark.dataset_registry import get_dataset, SUPPORTED_DATASETS, DATASET_META
from training.wandb_utils import WandBLogger

# ─── Per-dataset default patch sizes ─────────────────────────────────────────
# Verified against production YAMLs:
#   panther_t1 → task1_organ_config.yaml     patch_size: [64, 128, 192]
#   panther_t2 → organ_with_res_adamw.yaml   patch_size: [64, 128, 192]
#   uw_madison → uw_madison_gi_tract.yaml    patch_size: [64, 192, 192]
DEFAULT_PATCH = {
    "panther_t1": (64, 128, 192),
    "panther_t2": (64, 128, 192),
    "uw_madison": (64, 192, 192),
}

# ─── Per-dataset training hyperparameters ────────────────────────────────────
# lr verified against YAMLs (all three use lr=0.001).
# bce_pos_weight from uw_madison_gi_tract.yaml: [12.01, 12.56, 16.90]
DATASET_HP = {
    "panther_t1": dict(batch_size=2, num_samples=6, lr=1e-3, class_weights=[0.1, 0.9]),
    "panther_t2": dict(batch_size=2, num_samples=6, lr=1e-3, class_weights=[0.1, 0.9]),
    "uw_madison": dict(batch_size=2, num_samples=4, lr=1e-3, class_weights=None,
                       bce_pos_weight=[12.01, 12.56, 16.90]),
}


# ─── Benchmark Trainer ────────────────────────────────────────────────────────

class BenchmarkTrainer:
    """
    Minimal trainer for fair benchmarking.

    Identical training protocol across all models:
    - AdamW optimizer
    - Cosine LR scheduler with 5-epoch warmup
    - DiceCELoss (binary) / DiceLoss + BCEWithLogitsLoss (multi-label)
    - AMP (fp16) for memory efficiency
    - Best checkpoint by validation DSC (mean, excluding background)
    """

    def __init__(
        self,
        model: nn.Module,
        model_name: str,
        train_loader,
        val_loader,
        dataset_meta: dict,
        output_dir: Path,
        num_epochs: int = 200,
        lr: float = 1e-3,
        class_weights=None,
        sw_batch_size: int = 4,
        sw_overlap: float = 0.5,
        device: str = "cuda",
        seed: int = 42,
        amp_dtype: str = "float16",
        wandb_logger: WandBLogger = None,
    ):
        set_determinism(seed)

        self.model        = model.to(device)
        self.model_name   = model_name
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.meta         = dataset_meta
        self.output_dir   = output_dir
        self.num_epochs   = num_epochs
        self.device       = device
        self.sw_batch_size = sw_batch_size
        self.sw_overlap    = sw_overlap
        self.patch_size    = dataset_meta["patch_size"]

        self.is_multilabel  = dataset_meta["is_multilabel"]
        self.num_classes    = dataset_meta["num_classes"]
        self.wandb_logger   = wandb_logger

        # ── AMP dtype ───────────────────────────────────────────────────────
        # bfloat16: same exponent range as float32 → no activation overflow.
        #   GradScaler is unnecessary and should be disabled (it scales the
        #   loss to prevent fp16 gradient underflow, which cannot occur in bf16).
        # float16: standard path — GradScaler prevents gradient underflow in
        #   the backward pass.
        import torch as _torch
        self._amp_dtype  = _torch.bfloat16 if amp_dtype == "bfloat16" else _torch.float16
        self._use_scaler = (amp_dtype != "bfloat16") and (device == "cuda")

        output_dir.mkdir(parents=True, exist_ok=True)

        # ── Loss ────────────────────────────────────────────────────────────
        if self.is_multilabel:
            # Multi-label: sigmoid + weighted BCE + Dice
            # bce_pos_weight from uw_madison_gi_tract.yaml: [12.01, 12.56, 16.90]
            # Reflects severe class imbalance (stomach is rarest)
            raw_pw = dataset_meta.get("bce_pos_weight") or [1.0] * self.num_classes
            # Reshape to (1, C, 1, 1, 1) so it broadcasts against (B, C, D, H, W).
            # torch.amp aligns from the right, so shape (C,) would match W, not C.
            pos_weight = torch.tensor(raw_pw, dtype=torch.float32, device=device).view(1, -1, 1, 1, 1)
            self.bce_loss  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            self.dice_loss = DiceLoss(sigmoid=True, reduction="mean")
        else:
            # Binary / multi-class: softmax + DiceCE
            cw = None
            if class_weights:
                cw = torch.tensor(class_weights, dtype=torch.float32, device=device)
            self.dice_ce_loss = DiceCELoss(
                to_onehot_y=True,
                softmax=True,
                weight=cw,
            )

        # ── Optimizer ───────────────────────────────────────────────────────
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=1e-4
        )

        # ── Cosine LR with linear warmup ─────────────────────────────────────
        warmup_steps = 5
        def lr_lambda(epoch):
            if epoch < warmup_steps:
                return (epoch + 1) / warmup_steps
            progress = (epoch - warmup_steps) / max(1, num_epochs - warmup_steps)
            import math
            return max(1e-6 / lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=lr_lambda
        )

        # ── AMP ─────────────────────────────────────────────────────────────
        # GradScaler is only needed for float16 (prevents gradient underflow).
        # For bfloat16 it is disabled: bf16 has float32 exponent range so
        # gradients cannot underflow, and scaling would be counter-productive.
        self.scaler = GradScaler("cuda", enabled=self._use_scaler)

        # ── Metrics ─────────────────────────────────────────────────────────
        # Multi-label (UW-Madison): all 3 channels are foreground classes
        #   (large_bowel, small_bowel, stomach) — no background channel exists.
        #   include_background=True to score all 3 channels.
        # Softmax (PANTHER): one-hot has [background, pancreas] at channels 0/1.
        #   include_background=False to skip channel 0 (background).
        self.dice_metric = DiceMetric(
            include_background=self.is_multilabel,
            reduction="mean_batch",
            get_not_nans=False,
        )
        if self.is_multilabel:
            self.post_pred  = AsDiscrete(threshold=0.5)
            self.post_label = nn.Identity()
        else:
            self.post_pred  = AsDiscrete(argmax=True, to_onehot=self.num_classes)
            self.post_label = AsDiscrete(to_onehot=self.num_classes)

        # ── State ───────────────────────────────────────────────────────────
        self.best_dsc   = -1.0
        self.best_epoch = 0
        self.history    = []

    # ── Training loop ────────────────────────────────────────────────────────

    def _compute_loss(self, logits, labels):
        # BasicUNetPlusPlus always returns a list even with deep_supervision=False.
        # logits[0] = final refined prediction; safe for all other models (no-op).
        if isinstance(logits, list):
            logits = logits[0]
        if self.is_multilabel:
            # labels: (B, C, D, H, W) float binary masks
            bce  = self.bce_loss(logits, labels.float())
            dice = self.dice_loss(logits, labels.float())
            return 0.5 * bce + 0.5 * dice
        else:
            # labels: (B, 1, D, H, W) integer class indices
            return self.dice_ce_loss(logits, labels.long())

    def _run_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        n_batches  = 0

        for batch in self.train_loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            with autocast("cuda", dtype=self._amp_dtype, enabled=(self.device == "cuda")):
                logits = self.model(images)
                loss   = self._compute_loss(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            n_batches  += 1

        return total_loss / max(1, n_batches)

    @torch.no_grad()
    def _run_validation(self) -> tuple:
        """Returns (val_dsc, val_loss)."""
        self.model.eval()
        total_loss = 0.0
        n_batches  = 0

        for batch in self.val_loader:
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device)

            def _predictor(x):
                out = self.model(x)
                return out[0] if isinstance(out, list) else out

            preds = sliding_window_inference(
                inputs=images,
                roi_size=self.patch_size,
                sw_batch_size=self.sw_batch_size,
                predictor=_predictor,
                overlap=self.sw_overlap,
            )

            with autocast("cuda", dtype=self._amp_dtype, enabled=(self.device == "cuda")):
                total_loss += self._compute_loss(preds, labels).item()
            n_batches += 1

            if self.is_multilabel:
                preds_bin  = [self.post_pred(torch.sigmoid(p)) for p in preds]
                labels_bin = [l for l in labels]
            else:
                preds_bin  = [self.post_pred(p)  for p in preds]
                labels_bin = [self.post_label(l) for l in labels]

            self.dice_metric(y_pred=preds_bin, y=labels_bin)

        per_class = self.dice_metric.aggregate().cpu()
        self.dice_metric.reset()
        return float(per_class.mean()), total_loss / max(1, n_batches)

    def train(self) -> dict:
        """Run full training loop. Returns result dict."""
        ckpt_path = self.output_dir / "best_model.pth"
        csv_path  = self.output_dir / "training_log.csv"

        print(f"\n{'='*70}")
        print(f"  Training: {DISPLAY_NAMES.get(self.model_name, self.model_name)}")
        print(f"  Dataset : {self.meta['dataset_name']} | Epochs: {self.num_epochs}")
        print(f"  Output  : {self.output_dir}")
        print(f"{'='*70}\n")

        if self.wandb_logger:
            self.wandb_logger.watch_model(self.model, log="gradients", log_freq=10)

        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_dsc", "lr", "best_dsc"])

        for epoch in range(1, self.num_epochs + 1):
            t0                  = time.perf_counter()
            train_loss          = self._run_epoch(epoch)
            val_dsc, val_loss   = self._run_validation()
            self.scheduler.step()
            elapsed    = time.perf_counter() - t0
            cur_lr     = self.optimizer.param_groups[0]["lr"]

            is_best = val_dsc > self.best_dsc
            if is_best:
                self.best_dsc   = val_dsc
                self.best_epoch = epoch
                torch.save(
                    {
                        "epoch":      epoch,
                        "model_name": self.model_name,
                        "state_dict": self.model.state_dict(),
                        "val_dsc":    val_dsc,
                        "meta":       self.meta,
                    },
                    ckpt_path,
                )
                if self.wandb_logger:
                    self.wandb_logger.log_model_artifact(
                        ckpt_path,
                        name=f"{self.model_name}_{self.meta['dataset_name']}",
                        is_best=True,
                        metadata={"epoch": epoch, "val_dsc": val_dsc},
                    )

            self.history.append(
                dict(epoch=epoch, train_loss=train_loss,
                     val_dsc=val_dsc, lr=cur_lr, best_dsc=self.best_dsc)
            )

            with open(csv_path, "a", newline="") as f:
                csv.writer(f).writerow(
                    [epoch, f"{train_loss:.4f}", f"{val_dsc:.4f}",
                     f"{cur_lr:.2e}", f"{self.best_dsc:.4f}"]
                )

            if self.wandb_logger:
                gpu_alloc = torch.cuda.memory_allocated() / 1024**3 if torch.cuda.is_available() else 0.0
                gpu_res   = torch.cuda.memory_reserved()  / 1024**3 if torch.cuda.is_available() else 0.0
                self.wandb_logger.log_metrics({
                    "epoch":                          epoch,
                    "train/loss":                     train_loss,
                    "val/loss":                       val_loss,
                    "val/dsc":                        val_dsc,
                    "val/best_dsc":                   self.best_dsc,
                    "train/lr":                       cur_lr,
                    "epoch/time_s":                   elapsed,
                    "system/gpu_memory_allocated_gb": gpu_alloc,
                    "system/gpu_memory_reserved_gb":  gpu_res,
                })

            marker = " *" if is_best else ""
            print(
                f"Epoch {epoch:3d}/{self.num_epochs} | "
                f"loss={train_loss:.4f} | val_dsc={val_dsc:.4f} | "
                f"best={self.best_dsc:.4f} | {elapsed:.0f}s{marker}"
            )

        print(f"\nDone. Best DSC={self.best_dsc:.4f} at epoch {self.best_epoch}")
        print(f"Checkpoint: {ckpt_path}")

        if self.wandb_logger:
            self.wandb_logger.finish()

        return {
            "model":       self.model_name,
            "dataset":     self.meta["dataset_name"],
            "best_dsc":    self.best_dsc,
            "best_epoch":  self.best_epoch,
            "checkpoint":  str(ckpt_path),
        }


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Train one benchmark model on one dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model",      type=str, help="Model key")
    p.add_argument("--dataset",    type=str, help="Dataset key")
    # Path args: use image_dir+label_dir for PANTHER (separate dirs),
    # or data_dir for UW-Madison (root dir with data_dicts.json).
    p.add_argument("--data_dir",   type=str, default=None,
                   help="Dataset root (UW-Madison: root with data_dicts.json; "
                        "PANTHER: root with ImagesTr/LabelsTr)")
    p.add_argument("--image_dir",  type=str, default=None,
                   help="Direct image directory (overrides data_dir; use for Task-2 "
                        "which has image/ not ImagesTr/)")
    p.add_argument("--label_dir",  type=str, default=None,
                   help="Direct label directory (pair with --image_dir)")
    p.add_argument("--output_dir", type=str, default="./experiments/benchmark",
                   help="Base output directory")
    p.add_argument("--epochs",     type=int, default=200)
    p.add_argument("--batch_size", type=int, default=None,
                   help="Override default batch size for this dataset")
    p.add_argument("--patch_size", type=int, nargs=3, default=None,
                   metavar=("D", "H", "W"),
                   help="Override default patch size")
    p.add_argument("--device",     type=str, default="cuda")
    p.add_argument("--seed",       type=int, default=42)
    p.add_argument("--list",           action="store_true",
                   help="Print available models and datasets then exit")
    # ── WandB ────────────────────────────────────────────────────────────────
    p.add_argument("--wandb_project",  type=str, default="benchmark-segmentation",
                   help="W&B project name")
    p.add_argument("--wandb_entity",   type=str, default=None,
                   help="W&B entity (username or team)")
    p.add_argument("--wandb_run_name", type=str, default=None,
                   help="W&B run name (default: {model}_{dataset})")
    p.add_argument("--no_wandb",       action="store_true",
                   help="Disable W&B logging")
    # ── AMP dtype ────────────────────────────────────────────────────────────
    p.add_argument("--amp_dtype",      type=str, default="float16",
                   choices=["float16", "bfloat16"],
                   help="AMP dtype. Use bfloat16 for models prone to fp16 overflow "
                        "(e.g. SegResNet). bfloat16 has the same exponent range as "
                        "float32 so it cannot overflow; GradScaler is automatically "
                        "disabled. float16 (default) keeps the original GradScaler "
                        "path and is faster on older GPUs.")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list:
        print("\nAvailable models:")
        for k in REGISTERED_MODELS:
            print(f"  {k:<20} → {DISPLAY_NAMES[k]}")
        print("\nAvailable datasets:")
        for k, v in DATASET_META.items():
            print(f"  {k:<14} → {v['description']}")
        return

    # ── Validate ────────────────────────────────────────────────────────────
    if not args.model:
        print("ERROR: --model is required. Run with --list to see options.")
        sys.exit(1)
    if not args.dataset:
        print("ERROR: --dataset is required.")
        sys.exit(1)

    path_provided = args.data_dir or (args.image_dir and args.label_dir)
    meta_has_colab = DATASET_META[args.dataset].get("colab_image_dir")
    if not path_provided and not meta_has_colab:
        print("ERROR: provide --data_dir or --image_dir + --label_dir")
        sys.exit(1)

    if args.model not in REGISTERED_MODELS:
        print(f"ERROR: Unknown model '{args.model}'. Options: {REGISTERED_MODELS}")
        sys.exit(1)
    if args.dataset not in SUPPORTED_DATASETS:
        print(f"ERROR: Unknown dataset '{args.dataset}'. Options: {SUPPORTED_DATASETS}")
        sys.exit(1)

    # ── Resolve settings ─────────────────────────────────────────────────────
    patch_size = tuple(args.patch_size) if args.patch_size else DEFAULT_PATCH[args.dataset]
    hp         = DATASET_HP[args.dataset]
    batch_size = args.batch_size if args.batch_size else hp["batch_size"]

    print(f"\nSettings:")
    print(f"  Model       : {args.model} ({DISPLAY_NAMES[args.model]})")
    print(f"  Dataset     : {args.dataset}")
    print(f"  Patch size  : {patch_size}")
    print(f"  Batch size  : {batch_size}")
    print(f"  Epochs      : {args.epochs}")
    print(f"  Device      : {args.device}")
    print(f"  AMP dtype   : {args.amp_dtype}")

    # ── Load dataset ─────────────────────────────────────────────────────────
    train_loader, val_loader, meta = get_dataset(
        name=args.dataset,
        patch_size=patch_size,
        data_dir=args.data_dir,
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        batch_size=batch_size,
        num_samples=hp["num_samples"],
        seed=args.seed,
    )

    # ── Build model ──────────────────────────────────────────────────────────
    model = build_model(
        name=args.model,
        in_channels=1,           # always 1 channel for grayscale MRI
        num_classes=meta["num_classes"],
        patch_size=patch_size,
    )

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters  : {n_params/1e6:.2f} M")

    # ── Output directory ─────────────────────────────────────────────────────
    output_dir = Path(args.output_dir) / args.dataset / args.model
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── WandB logger ─────────────────────────────────────────────────────────
    wandb_logger = WandBLogger(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name or f"{args.model}_{args.dataset}",
        config={
            "model":       args.model,
            "dataset":     args.dataset,
            "patch_size":  patch_size,
            "batch_size":  batch_size,
            "epochs":      args.epochs,
            "lr":          hp["lr"],
            "num_samples": hp["num_samples"],
            "device":      args.device,
            "amp_dtype":   args.amp_dtype,
            "params_M":    round(n_params / 1e6, 3),
        },
        tags=["benchmark", args.model, args.dataset],
        enabled=not args.no_wandb,
    )

    # ── W&B: set epoch as x-axis for all charts ───────────────────────────────
    # Must be defined after wandb.init(). Avoids "step out of order" warnings
    # caused by wandb.watch gradient hooks auto-incrementing the internal step.
    if not args.no_wandb:
        import wandb as _wandb
        _wandb.define_metric("epoch")
        _wandb.define_metric("train/*",  step_metric="epoch")
        _wandb.define_metric("val/*",    step_metric="epoch")
        _wandb.define_metric("system/*", step_metric="epoch")
        _wandb.define_metric("epoch/*",  step_metric="epoch")

    # ── Train ────────────────────────────────────────────────────────────────
    trainer = BenchmarkTrainer(
        model=model,
        model_name=args.model,
        train_loader=train_loader,
        val_loader=val_loader,
        dataset_meta=meta,
        output_dir=output_dir,
        num_epochs=args.epochs,
        lr=hp["lr"],
        class_weights=hp["class_weights"],
        device=args.device,
        seed=args.seed,
        amp_dtype=args.amp_dtype,
        wandb_logger=wandb_logger,
    )
    result = trainer.train()

    print("\nResult summary:")
    for k, v in result.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
