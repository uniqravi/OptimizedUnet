#!/usr/bin/env python
"""
Generate Final Benchmark Comparison Report.

Reads all per-model evaluation CSVs and the params table, then produces:
    1. final_comparison.csv   — merged table (params + DSC for all datasets)
    2. dsc_bar_chart.png      — grouped bar chart per dataset
    3. params_vs_dsc.png      — scatter plot: params (x) vs mean DSC (y)

Run this AFTER evaluate_benchmark.py has been run for all model × dataset combos.

Usage:
    python -m benchmark.generate_report \
        --results_dir ./experiments/benchmark_results \
        --params_csv  ./experiments/benchmark_results/params_table.csv \
        --output_dir  ./experiments/benchmark_results
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np

# ─── Path setup ─────────────────────────────────────────────────────────────
_root = Path(__file__).resolve().parent.parent.parent
_src  = _root / "src"
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from benchmark.model_registry import REGISTERED_MODELS, DISPLAY_NAMES
from benchmark.dataset_registry import SUPPORTED_DATASETS

DATASET_LABELS = {
    "panther_t1": "PANTHER T1",
    "panther_t2": "PANTHER T2",
    "uw_madison": "UW-Madison",
}


# ─── Loader ──────────────────────────────────────────────────────────────────

def load_eval_results(results_dir: Path) -> pd.DataFrame:
    """
    Load all {dataset}_{model}_eval.csv files from results_dir.
    Returns a wide-format DataFrame: one row per model,
    columns: display_name, params_M, dsc_{dataset} for each dataset.
    """
    rows = []
    for csv_path in sorted(results_dir.glob("*_eval.csv")):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        row = df.iloc[0].to_dict()
        rows.append(row)

    if not rows:
        raise FileNotFoundError(
            f"No *_eval.csv files found in: {results_dir}\n"
            "Run evaluate_benchmark.py first."
        )

    return pd.DataFrame(rows)


def load_params_table(params_csv: Path) -> pd.DataFrame:
    """Load params_table.csv produced by count_parameters.py."""
    if not params_csv.exists():
        raise FileNotFoundError(
            f"params_table.csv not found: {params_csv}\n"
            "Run count_parameters.py first."
        )
    return pd.read_csv(params_csv)


# ─── Report builder ───────────────────────────────────────────────────────────

def build_comparison_table(eval_df: pd.DataFrame, params_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge evaluation results with parameter counts into one comparison table.

    Output columns:
        display_name | params_M | dsc_panther_t1 | dsc_panther_t2 | dsc_uw_madison | dsc_mean
    """
    # Pivot eval_df: one row per model, mean_dsc per dataset as columns
    pivot = eval_df.pivot_table(
        index="model",
        columns="dataset",
        values="mean_dsc",
        aggfunc="first",
    ).reset_index()
    pivot.columns.name = None

    # Rename dataset columns
    for ds in SUPPORTED_DATASETS:
        if ds in pivot.columns:
            pivot.rename(columns={ds: f"dsc_{ds}"}, inplace=True)

    # Add display name
    pivot["display_name"] = pivot["model"].map(DISPLAY_NAMES).fillna(pivot["model"])

    # Add params from params_df (use first dataset row per model as representative)
    params_per_model = (
        params_df[["model", "params_M"]]
        .drop_duplicates(subset="model")
        .set_index("model")
    )
    pivot = pivot.join(params_per_model, on="model")

    # Compute mean DSC across all datasets
    dsc_cols = [c for c in pivot.columns if c.startswith("dsc_")]
    pivot["dsc_mean"] = pivot[dsc_cols].mean(axis=1).round(4)

    # Efficiency metric: DSC per million parameters
    if "params_M" in pivot.columns:
        pivot["dsc_per_M_params"] = (pivot["dsc_mean"] / pivot["params_M"]).round(4)

    # Sort: our model last (for highlighting), rest by mean DSC descending
    ours = pivot[pivot["model"] == "se_with_res"]
    others = pivot[pivot["model"] != "se_with_res"].sort_values(
        "dsc_mean", ascending=False
    )
    final = pd.concat([others, ours], ignore_index=True)

    # Column order
    col_order = (
        ["display_name", "params_M"]
        + [f"dsc_{ds}" for ds in SUPPORTED_DATASETS if f"dsc_{ds}" in final.columns]
        + ["dsc_mean", "dsc_per_M_params"]
    )
    col_order = [c for c in col_order if c in final.columns]
    return final[col_order]


def print_table(df: pd.DataFrame):
    """Print formatted comparison table to console."""
    print(f"\n{'='*90}")
    print(f" FINAL BENCHMARK COMPARISON TABLE")
    print(f"{'='*90}")
    print(df.to_string(index=False))
    print(f"{'='*90}\n")


def save_bar_chart(df: pd.DataFrame, output_path: Path):
    """Grouped bar chart: one group per dataset, bars = models."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not installed. Install: pip install matplotlib")
        return

    dsc_cols = [c for c in df.columns if c.startswith("dsc_") and c != "dsc_mean"]
    if not dsc_cols:
        return

    models    = df["display_name"].tolist()
    n_models  = len(models)
    n_datasets = len(dsc_cols)

    x     = np.arange(n_datasets)
    width = 0.8 / n_models

    # Color map: our model in a distinct color
    colors = plt.cm.Set2(np.linspace(0, 1, n_models))
    our_idx = df.index[df["display_name"].str.contains("Ours")].tolist()

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (model_label, row) in enumerate(zip(models, df.itertuples())):
        vals   = [getattr(row, c, float("nan")) for c in dsc_cols]
        offset = (i - n_models / 2) * width + width / 2
        bars   = ax.bar(x + offset, vals, width, label=model_label,
                        color=colors[i], zorder=3)
        # Highlight our model
        if i in our_idx:
            for bar in bars:
                bar.set_edgecolor("black")
                bar.set_linewidth(1.5)

    xtick_labels = [DATASET_LABELS.get(c.replace("dsc_", ""), c) for c in dsc_cols]
    ax.set_xticks(x)
    ax.set_xticklabels(xtick_labels, fontsize=12)
    ax.set_ylabel("Mean DSC", fontsize=12)
    ax.set_title("Benchmark DSC Comparison", fontsize=14, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.yaxis.grid(True, linestyle="--", alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Bar chart → {output_path}")


def save_scatter_plot(df: pd.DataFrame, output_path: Path):
    """Scatter plot: parameters (x) vs mean DSC (y)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    if "params_M" not in df.columns or "dsc_mean" not in df.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    for _, row in df.iterrows():
        is_ours = "Ours" in str(row.get("display_name", ""))
        marker  = "*"  if is_ours else "o"
        size    = 200  if is_ours else 80
        color   = "red" if is_ours else "steelblue"
        ax.scatter(row["params_M"], row["dsc_mean"],
                   s=size, c=color, marker=marker, zorder=3)
        ax.annotate(
            row["display_name"].replace(" (Ours)", "").replace("(3D)", "").strip(),
            xy=(row["params_M"], row["dsc_mean"]),
            xytext=(5, 3), textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel("Parameters (M)", fontsize=12)
    ax.set_ylabel("Mean DSC (all datasets)", fontsize=12)
    ax.set_title("Efficiency: Parameters vs Segmentation Accuracy",
                 fontsize=13, fontweight="bold")
    ax.yaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
    ax.xaxis.grid(True, linestyle="--", alpha=0.6, zorder=0)
    ax.set_axisbelow(True)

    # Annotation: ideal = top-left (low params, high DSC)
    ax.annotate("← Better efficiency", xy=(0.02, 0.98),
                xycoords="axes fraction", fontsize=8,
                color="gray", ha="left", va="top")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Scatter plot → {output_path}")


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate final benchmark comparison table + plots.",
    )
    p.add_argument("--results_dir", type=str,
                   default="./experiments/benchmark_results",
                   help="Directory containing *_eval.csv files")
    p.add_argument("--params_csv",  type=str,
                   default="./experiments/benchmark_results/params_table.csv")
    p.add_argument("--output_dir",  type=str,
                   default="./experiments/benchmark_results")
    return p.parse_args()


def main():
    args = parse_args()

    results_dir = Path(args.results_dir)
    output_dir  = Path(args.output_dir)
    params_csv  = Path(args.params_csv)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading evaluation results...")
    eval_df = load_eval_results(results_dir)

    print("Loading parameter table...")
    try:
        params_df = load_params_table(params_csv)
    except FileNotFoundError as e:
        print(f"  WARNING: {e}")
        print("  Proceeding without params table (params column will be missing).")
        params_df = pd.DataFrame(columns=["model", "params_M"])

    # ── Build final comparison table ─────────────────────────────────────────
    comparison = build_comparison_table(eval_df, params_df)

    print_table(comparison)

    # ── Save CSV ──────────────────────────────────────────────────────────────
    csv_out = output_dir / "final_comparison.csv"
    comparison.to_csv(csv_out, index=False)
    print(f"  Final table → {csv_out}")

    # ── Save plots ────────────────────────────────────────────────────────────
    save_bar_chart(comparison,   output_dir / "dsc_bar_chart.png")
    save_scatter_plot(comparison, output_dir / "params_vs_dsc.png")

    print("\nDone! Files in:", output_dir)


if __name__ == "__main__":
    main()
