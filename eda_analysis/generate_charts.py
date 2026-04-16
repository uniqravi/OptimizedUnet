#!/usr/bin/env python3
"""
Chapter-4 Section 4.2 — EDA Chart Generator
============================================
Three completely independent datasets, each with its own charts.

  PANTHER Task 1  (92 cases)   → figures/panther_task1_*.png
  PANTHER Task 2  (50 cases)   → figures/panther_task2_*.png
  UW-Madison GI   (274 vols)   → figures/uw_*.png

Reads:
  eda_analysis/eda_output/panther_task1_eda.json
  eda_analysis/eda_output/panther_task2_eda.json
  eda_analysis/eda_output/uw_eda.json
  scripts/uw_eda_out/uw_eda_per_volume.csv

Usage:
  cd OptimizedUnet/eda_analysis
  python generate_charts.py
"""

from __future__ import annotations
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE     = Path(__file__).parent
EDA_DIR  = BASE / "eda_output"
CSV_PATH = BASE.parent / "scripts" / "uw_eda_out" / "uw_eda_per_volume.csv"
OUT_DIR  = BASE / "figures"
OUT_DIR.mkdir(exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
def _load(name):
    p = EDA_DIR / name
    if not p.exists():
        sys.exit(f"[ERROR] Missing: {p}")
    with open(p) as f:
        return json.load(f)

p1  = _load("panther_task1_eda.json")
p2  = _load("panther_task2_eda.json")
uw  = _load("uw_eda.json")

if not CSV_PATH.exists():
    sys.exit(f"[ERROR] Missing CSV: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)

# ── Global style ───────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "serif",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.labelsize":    11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "legend.fontsize":   10,
    "figure.dpi":        120,
    "savefig.dpi":       300,
    "savefig.bbox":      "tight",
    "savefig.pad_inches": 0.12,
})

# Dataset colour identities
C_T1  = "#1565C0"   # PANTHER Task 1 — deep blue
C_T2  = "#6A1B9A"   # PANTHER Task 2 — deep purple
C_BG  = "#9E9E9E"   # background grey
C_LB  = "#2E7D32"   # large bowel green
C_SB  = "#F57C00"   # small bowel orange
C_ST  = "#C62828"   # stomach red
C_UN  = "#00897B"   # union teal

SAVE = dict(dpi=300, bbox_inches="tight")

def _save(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, **SAVE)
    plt.close(fig)
    print(f"  Saved → figures/{name}")


# ══════════════════════════════════════════════════════════════════════════════
#  PANTHER TASK 1
# ══════════════════════════════════════════════════════════════════════════════

def panther_task1_fig1_class_imbalance():
    """Pancreas vs background voxel proportion — log scale."""
    ld     = p1["label_distribution"]
    total  = ld["total_voxels"]
    bg_pct = ld["voxel_counts_per_label"]["0"] / total * 100
    pn_pct = ld["voxel_counts_per_label"]["2"] / total * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.suptitle(
        "PANTHER Task 1  |  Class Label Distribution\n"
        "(Background vs Pancreas Organ,  n = 92 cases)",
        fontsize=13, fontweight="bold"
    )
    bars = ax.bar(["Background", "Pancreas\n(Organ)"],
                  [bg_pct, pn_pct],
                  color=[C_BG, C_T1], width=0.45, edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylabel("Voxel Proportion  (%, log scale)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3g"))
    for bar, val in zip(bars, [bg_pct, pn_pct]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()*1.4,
                f"{val:.3f}%", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.text(0.97, 0.06,
            f"Imbalance ratio\n1 : {int(bg_pct/pn_pct):,}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, color=C_T1,
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec=C_T1, alpha=0.9))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "panther_task1_fig1_class_imbalance.png")


def panther_task1_fig2_roi_sizes():
    """Pancreas bounding box D/H/W at target spacing (2×1×1 mm)."""
    roi    = p1["roi_size_analysis"]["roi_bbox_at_target_spacing"]\
               ["organ_bbox_size_voxels_stats"]
    labels = ["Depth (D)", "Height (H)", "Width (W)"]
    means  = roi["mean"];  stds = roi["std"]
    p5s    = roi["p5"];    p95s = roi["p95"]
    meds   = roi["median"];maxs = roi["max"]

    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(
        "PANTHER Task 1  |  Pancreas ROI Bounding Box Size\n"
        "at Target Spacing 2.0 × 1.0 × 1.0 mm  (n = 92 cases)",
        fontsize=13, fontweight="bold"
    )
    bars = ax.bar(x, means, width=0.5, color=C_T1, alpha=0.85,
                  edgecolor="white", zorder=3)
    ax.errorbar(x, means, yerr=stds, fmt="none",
                color="#222222", capsize=6, capthick=1.5,
                linewidth=1.5, zorder=4)
    hw = 0.18
    for i, (lo, hi, med) in enumerate(zip(p5s, p95s, meds)):
        ax.plot([x[i]-hw, x[i]+hw], [lo, lo], color="#E53935",
                linewidth=1.8, zorder=5)
        ax.plot([x[i]-hw, x[i]+hw], [hi, hi], color="#43A047",
                linewidth=1.8, zorder=5)
        ax.plot([x[i], x[i]], [lo, hi], color="#CCCCCC",
                linewidth=0.8, linestyle="--", zorder=2)
    ax.scatter(x, meds, marker="D", s=55, color="white",
               edgecolors="#222222", zorder=6)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x()+bar.get_width()/2, m+s+2,
                f"{m:.1f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=C_T1)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Bounding Box Size  (voxels)")
    ax.set_ylim(0, max(maxs)*1.3)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    legend_els = [
        mpatches.Patch(color=C_T1, alpha=0.85, label="Mean"),
        plt.Line2D([0],[0], color="#222222", lw=1.5, label="± Std"),
        plt.Line2D([0],[0], color="#E53935", lw=1.8, label="p5"),
        plt.Line2D([0],[0], color="#43A047", lw=1.8, label="p95"),
        plt.Line2D([0],[0], marker="D", color="w", mfc="white",
                   mec="#222222", ms=7, label="Median"),
    ]
    ax.legend(handles=legend_els, loc="upper left", framealpha=0.9)
    ax.text(0.98, 0.97,
            f"p95 patch needed:\n"
            f"{int(p95s[0])} × {int(p95s[1])} × {int(p95s[2])} voxels",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFF9C4",
                      ec="#F9A825", alpha=0.95))
    plt.tight_layout()
    _save(fig, "panther_task1_fig2_roi_sizes.png")


def panther_task1_fig3_spacing():
    """Depth vs in-plane spacing — shows anisotropy."""
    z_mean  = p1["spacing_zyx_stats"]["mean"][0]
    yx_mean = p1["spacing_zyx_stats"]["mean"][1]
    z_min   = p1["spacing_zyx_stats"]["min"][0]
    z_max   = p1["spacing_zyx_stats"]["max"][0]
    yx_min  = p1["spacing_zyx_stats"]["min"][1]
    yx_max  = p1["spacing_zyx_stats"]["max"][1]

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.suptitle(
        "PANTHER Task 1  |  Voxel Spacing Anisotropy\n"
        "(n = 92 cases)",
        fontsize=13, fontweight="bold"
    )
    bars = ax.bar(["Depth (Z)", "In-plane (Y, X)"],
                  [z_mean, yx_mean],
                  color=[C_T1, "#90CAF9"], width=0.45, edgecolor="white")
    # min-max range lines
    for bar, lo, hi in zip(bars, [z_min, yx_min], [z_max, yx_max]):
        cx = bar.get_x() + bar.get_width()/2
        ax.plot([cx, cx], [lo, hi], color="#333333",
                linewidth=2.0, zorder=5)
        ax.plot([cx-0.07, cx+0.07], [lo, lo], color="#333333",
                linewidth=1.5, zorder=5)
        ax.plot([cx-0.07, cx+0.07], [hi, hi], color="#333333",
                linewidth=1.5, zorder=5)
    for bar, val in zip(bars, [z_mean, yx_mean]):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.05,
                f"{val:.2f} mm", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.axhline(1.0, color="#AAAAAA", linewidth=1.2,
               linestyle=":", label="Isotropic 1.0 mm")
    ratio = z_mean / yx_mean
    ax.annotate(f"Anisotropy ratio\n{ratio:.1f}×",
                xy=(0.5, max(z_mean, yx_mean)+0.12),
                ha="center", fontsize=10, color="#333333",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9C4",
                          ec="#F9A825", alpha=0.95))
    ax.set_ylabel("Voxel Spacing  (mm)")
    ax.set_ylim(0, z_max * 1.45)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.5, 0.04,
            f"Z range: {z_min:.1f}–{z_max:.1f} mm  |  "
            f"Y,X range: {yx_min:.2f}–{yx_max:.2f} mm",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9, style="italic", color="#555555")
    plt.tight_layout()
    _save(fig, "panther_task1_fig3_spacing.png")


def panther_task1_fig4_intensity():
    """Global intensity distribution — percentile summary."""
    gs = p1["intensity_global_sampled"]
    stats_keys  = ["Min", "Mean", "Median\n(p50)", "p95", "p99", "Max"]
    stats_vals  = [gs["min"], gs["mean"], gs["median"],
                   gs["p95"], gs["p99"], gs["max"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "PANTHER Task 1  |  Voxel Intensity Distribution\n"
        "(Global sampled,  n = 92 cases)",
        fontsize=13, fontweight="bold"
    )

    # Left — percentile bar summary
    ax = axes[0]
    colors_bar = [C_BG, C_T1, "#42A5F5", "#1976D2", "#0D47A1", "#000000"]
    bars = ax.bar(stats_keys, stats_vals, color=colors_bar,
                  width=0.55, edgecolor="white", alpha=0.88)
    for bar, val in zip(bars, stats_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                f"{val:.0f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_ylabel("Intensity Value  (raw)")
    ax.set_title("Percentile Summary")
    ax.grid(axis="y", alpha=0.3)

    # Right — per-case p95 variation
    ax = axes[1]
    cases   = p1["examples"]["per_case_intensity_first10"]
    ids_    = [c["case_id"] for c in cases]
    p95_    = [c["intensity"]["p95"] for c in cases]
    mean_   = [c["intensity"]["mean"] for c in cases]
    order   = np.argsort(p95_)
    ids_s   = [ids_[i]  for i in order]
    p95_s   = [p95_[i]  for i in order]
    mean_s  = [mean_[i] for i in order]
    x = np.arange(len(ids_s))
    ax.bar(x, p95_s,  width=0.55, color=C_T1,   alpha=0.85,
           edgecolor="white", label="p95 intensity", zorder=3)
    ax.bar(x, mean_s, width=0.55, color="#90CAF9", alpha=0.65,
           edgecolor="white", label="Mean intensity", zorder=4)
    ax.axhline(gs["p95"], color="#E53935", linewidth=1.8,
               linestyle="--", label=f"Global p95 = {gs['p95']:.0f}")
    for xi, val in zip(x, p95_s):
        ax.text(xi, val+4, f"{val:.0f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=C_T1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Case\n{c}" for c in ids_s], fontsize=8)
    ax.set_ylabel("Intensity Value  (raw)")
    ax.set_title("Per-Case p95 Variability  (first 10 cases)")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    rng = max(p95_s)/max(min(p95_s),1)
    ax.text(0.98, 0.97,
            f"p95 range: {min(p95_s):.0f}–{max(p95_s):.0f}\n"
            f"({rng:.1f}× variation → per-case\nnormalisation required)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFF9C4",
                      ec="#F9A825", alpha=0.95))
    plt.tight_layout()
    _save(fig, "panther_task1_fig4_intensity.png")


# ══════════════════════════════════════════════════════════════════════════════
#  PANTHER TASK 2
# ══════════════════════════════════════════════════════════════════════════════

def panther_task2_fig1_class_imbalance():
    """Pancreas vs background — Task 2."""
    ld     = p2["label_distribution"]
    total  = ld["total_voxels"]
    bg_pct = ld["voxel_counts_per_label"]["0"] / total * 100
    pn_pct = ld["voxel_counts_per_label"]["2"] / total * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.suptitle(
        "PANTHER Task 2  |  Class Label Distribution\n"
        "(Background vs Pancreas Organ,  n = 50 cases)",
        fontsize=13, fontweight="bold"
    )
    bars = ax.bar(["Background", "Pancreas\n(Organ)"],
                  [bg_pct, pn_pct],
                  color=[C_BG, C_T2], width=0.45, edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylabel("Voxel Proportion  (%, log scale)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3g"))
    for bar, val in zip(bars, [bg_pct, pn_pct]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.4,
                f"{val:.3f}%", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.text(0.97, 0.06,
            f"Imbalance ratio\n1 : {int(bg_pct/pn_pct):,}",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=10, color=C_T2,
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec=C_T2, alpha=0.9))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save(fig, "panther_task2_fig1_class_imbalance.png")


def panther_task2_fig2_roi_sizes():
    """Pancreas bounding box — Task 2 at target spacing."""
    roi    = p2["roi_size_analysis"]["roi_bbox_at_target_spacing"]\
               ["organ_bbox_size_voxels_stats"]
    labels = ["Depth (D)", "Height (H)", "Width (W)"]
    means  = roi["mean"];  stds = roi["std"]
    p5s    = roi["p5"];    p95s = roi["p95"]
    meds   = roi["median"]; maxs = roi["max"]

    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle(
        "PANTHER Task 2  |  Pancreas ROI Bounding Box Size\n"
        "at Target Spacing 2.0 × 1.0 × 1.0 mm  (n = 50 cases)",
        fontsize=13, fontweight="bold"
    )
    bars = ax.bar(x, means, width=0.5, color=C_T2, alpha=0.85,
                  edgecolor="white", zorder=3)
    ax.errorbar(x, means, yerr=stds, fmt="none",
                color="#222222", capsize=6, capthick=1.5,
                linewidth=1.5, zorder=4)
    hw = 0.18
    for i, (lo, hi, med) in enumerate(zip(p5s, p95s, meds)):
        ax.plot([x[i]-hw, x[i]+hw], [lo, lo], color="#E53935",
                linewidth=1.8, zorder=5)
        ax.plot([x[i]-hw, x[i]+hw], [hi, hi], color="#43A047",
                linewidth=1.8, zorder=5)
        ax.plot([x[i], x[i]], [lo, hi], color="#CCCCCC",
                linewidth=0.8, linestyle="--", zorder=2)
    ax.scatter(x, meds, marker="D", s=55, color="white",
               edgecolors="#222222", zorder=6)
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x()+bar.get_width()/2, m+s+2,
                f"{m:.1f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=C_T2)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Bounding Box Size  (voxels)")
    ax.set_ylim(0, max(maxs)*1.3)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    legend_els = [
        mpatches.Patch(color=C_T2, alpha=0.85, label="Mean"),
        plt.Line2D([0],[0], color="#222222", lw=1.5, label="± Std"),
        plt.Line2D([0],[0], color="#E53935", lw=1.8, label="p5"),
        plt.Line2D([0],[0], color="#43A047", lw=1.8, label="p95"),
        plt.Line2D([0],[0], marker="D", color="w", mfc="white",
                   mec="#222222", ms=7, label="Median"),
    ]
    ax.legend(handles=legend_els, loc="upper left", framealpha=0.9)
    ax.text(0.98, 0.97,
            f"p95 patch needed:\n"
            f"{int(p95s[0])} × {int(p95s[1])} × {int(p95s[2])} voxels",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.4", fc="#FFF9C4",
                      ec="#F9A825", alpha=0.95))
    plt.tight_layout()
    _save(fig, "panther_task2_fig2_roi_sizes.png")


def panther_task2_fig3_spacing():
    """Depth vs in-plane spacing — Task 2."""
    z_mean  = p2["spacing_zyx_stats"]["mean"][0]
    yx_mean = p2["spacing_zyx_stats"]["mean"][1]
    z_min   = p2["spacing_zyx_stats"]["min"][0]
    z_max   = p2["spacing_zyx_stats"]["max"][0]
    yx_min  = p2["spacing_zyx_stats"]["min"][1]
    yx_max  = p2["spacing_zyx_stats"]["max"][1]

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.suptitle(
        "PANTHER Task 2  |  Voxel Spacing Anisotropy\n"
        "(n = 50 cases)",
        fontsize=13, fontweight="bold"
    )
    bars = ax.bar(["Depth (Z)", "In-plane (Y, X)"],
                  [z_mean, yx_mean],
                  color=[C_T2, "#CE93D8"], width=0.45, edgecolor="white")
    for bar, lo, hi in zip(bars, [z_min, yx_min], [z_max, yx_max]):
        cx = bar.get_x() + bar.get_width()/2
        ax.plot([cx, cx], [lo, hi], color="#333333", linewidth=2.0, zorder=5)
        ax.plot([cx-0.07, cx+0.07], [lo, lo], color="#333333",
                linewidth=1.5, zorder=5)
        ax.plot([cx-0.07, cx+0.07], [hi, hi], color="#333333",
                linewidth=1.5, zorder=5)
    for bar, val in zip(bars, [z_mean, yx_mean]):
        ax.text(bar.get_x()+bar.get_width()/2, val+0.03,
                f"{val:.2f} mm", ha="center", va="bottom",
                fontsize=11, fontweight="bold")
    ax.axhline(1.0, color="#AAAAAA", linewidth=1.2,
               linestyle=":", label="Isotropic 1.0 mm")
    ratio = z_mean / yx_mean
    ax.annotate(f"Anisotropy ratio\n{ratio:.1f}×",
                xy=(0.5, z_mean+0.08), ha="center", fontsize=10,
                color="#333333",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9C4",
                          ec="#F9A825", alpha=0.95))
    ax.set_ylabel("Voxel Spacing  (mm)")
    ax.set_ylim(0, z_max * 1.45)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.5, 0.04,
            f"Z range: {z_min:.2f}–{z_max:.2f} mm  |  "
            f"Y,X range: {yx_min:.3f}–{yx_max:.2f} mm",
            transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9, style="italic", color="#555555")
    plt.tight_layout()
    _save(fig, "panther_task2_fig3_spacing.png")


def panther_task2_fig4_intensity():
    """Intensity distribution + per-case p95 — Task 2."""
    gs = p2["intensity_global_sampled"]
    stats_keys = ["Min", "Mean", "Median\n(p50)", "p95", "p99", "Max"]
    stats_vals = [gs["min"], gs["mean"], gs["median"],
                  gs["p95"], gs["p99"], gs["max"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "PANTHER Task 2  |  Voxel Intensity Distribution\n"
        "(Global sampled,  n = 50 cases)",
        fontsize=13, fontweight="bold"
    )
    # Left — percentile bar summary
    ax = axes[0]
    colors_bar = [C_BG, C_T2, "#AB47BC", "#8E24AA", "#6A1B9A", "#000000"]
    bars = ax.bar(stats_keys, stats_vals, color=colors_bar,
                  width=0.55, edgecolor="white", alpha=0.88)
    for bar, val in zip(bars, stats_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+15,
                f"{val:.0f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_ylabel("Intensity Value  (raw)")
    ax.set_title("Percentile Summary")
    ax.grid(axis="y", alpha=0.3)

    # Right — per-case p95 variation
    ax = axes[1]
    cases  = p2["examples"]["per_case_intensity_first10"]
    ids_   = [c["case_id"] for c in cases]
    p95_   = [c["intensity"]["p95"] for c in cases]
    mean_  = [c["intensity"]["mean"] for c in cases]
    order  = np.argsort(p95_)
    ids_s  = [ids_[i]  for i in order]
    p95_s  = [p95_[i]  for i in order]
    mean_s = [mean_[i] for i in order]
    x = np.arange(len(ids_s))
    ax.bar(x, p95_s,  width=0.55, color=C_T2,   alpha=0.85,
           edgecolor="white", label="p95 intensity", zorder=3)
    ax.bar(x, mean_s, width=0.55, color="#CE93D8", alpha=0.65,
           edgecolor="white", label="Mean intensity", zorder=4)
    ax.axhline(gs["p95"], color="#E53935", linewidth=1.8,
               linestyle="--", label=f"Global p95 = {gs['p95']:.0f}")
    for xi, val in zip(x, p95_s):
        ax.text(xi, val+15, f"{val:.0f}", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=C_T2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Case\n{c}" for c in ids_s], fontsize=8)
    ax.set_ylabel("Intensity Value  (raw)")
    ax.set_title("Per-Case p95 Variability  (first 10 cases)")
    ax.legend(loc="upper left", framealpha=0.9, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    rng = max(p95_s) / max(min(p95_s), 1)
    ax.text(0.98, 0.97,
            f"p95 range: {min(p95_s):.0f}–{max(p95_s):.0f}\n"
            f"({rng:.1f}× variation → per-case\nnormalisation required)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FFF9C4",
                      ec="#F9A825", alpha=0.95))
    plt.tight_layout()
    _save(fig, "panther_task2_fig4_intensity.png")


def panther_task2_fig5_volume_shape():
    """Volume shape statistics — Task 2."""
    sh   = p2["image_size_analysis"]["voxel_shape_zyx_stats"]
    dims = ["Depth (D)", "Height (H)", "Width (W)"]
    means= sh["mean"]; stds = sh["std"]
    mins_= sh["min"];  maxs_= sh["max"]
    meds = sh["median"]

    x = np.arange(3)
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.suptitle(
        "PANTHER Task 2  |  Volume Shape Distribution\n"
        "(n = 50 cases)",
        fontsize=13, fontweight="bold"
    )
    bars = ax.bar(x, means, width=0.5, color=C_T2,
                  alpha=0.85, edgecolor="white", zorder=3)
    ax.errorbar(x, means, yerr=stds, fmt="none", color="#222222",
                capsize=6, capthick=1.5, linewidth=1.5, zorder=4)
    for i, (lo, hi) in enumerate(zip(mins_, maxs_)):
        ax.plot([x[i], x[i]], [lo, hi], color="#AAAAAA",
                linewidth=0.8, linestyle=":", zorder=2)
        ax.plot([x[i]-0.12, x[i]+0.12], [lo, lo],
                color="#E53935", linewidth=1.5, zorder=5)
        ax.plot([x[i]-0.12, x[i]+0.12], [hi, hi],
                color="#43A047", linewidth=1.5, zorder=5)
    ax.scatter(x, meds, marker="D", s=55, color="white",
               edgecolors="#222222", zorder=6)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x()+bar.get_width()/2, m+8,
                f"{m:.0f}", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color=C_T2)
    ax.set_xticks(x); ax.set_xticklabels(dims)
    ax.set_ylabel("Number of Voxels")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    legend_els = [
        mpatches.Patch(color=C_T2, alpha=0.85, label="Mean"),
        plt.Line2D([0],[0], color="#222222", lw=1.5, label="± Std"),
        plt.Line2D([0],[0], color="#E53935", lw=1.5, label="Min"),
        plt.Line2D([0],[0], color="#43A047", lw=1.5, label="Max"),
        plt.Line2D([0],[0], marker="D", color="w", mfc="white",
                   mec="#222222", ms=7, label="Median"),
    ]
    ax.legend(handles=legend_els, loc="lower right", framealpha=0.9)
    plt.tight_layout()
    _save(fig, "panther_task2_fig5_volume_shape.png")


# ══════════════════════════════════════════════════════════════════════════════
#  UW-MADISON GI TRACT
# ══════════════════════════════════════════════════════════════════════════════

def uw_fig1_class_imbalance():
    """Per-class positive ratio + BCE weights — UW-Madison."""
    total  = uw["dataset_total_voxels"]
    lb_pct = uw["dataset_pos_counts_per_class"][0] / total * 100
    sb_pct = uw["dataset_pos_counts_per_class"][1] / total * 100
    st_pct = uw["dataset_pos_counts_per_class"][2] / total * 100
    un_pct = uw["dataset_union_pos_voxels"]        / total * 100
    bce_w  = uw["bce_pos_weight"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "UW-Madison GI Tract  |  Class Label Distribution and BCE Positive Weights\n"
        "(n = 274 volumes)",
        fontsize=13, fontweight="bold"
    )

    # Left — foreground ratios
    ax = axes[0]
    labels = ["Large\nBowel", "Small\nBowel", "Stomach", "Union\n(any organ)"]
    vals   = [lb_pct, sb_pct, st_pct, un_pct]
    colors = [C_LB, C_SB, C_ST, C_UN]
    bars   = ax.bar(labels, vals, color=colors, width=0.5, edgecolor="white")
    ax.set_yscale("log")
    ax.set_ylabel("Voxel Proportion  (%, log scale)")
    ax.set_title("Foreground Voxel Proportion per Class")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3g"))
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.35,
                f"{val:.3f}%", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    # Right — true BCE weights vs sqrt(bce_pos)
    ax = axes[1]
    bce_labels = ["Large\nBowel", "Small\nBowel", "Stomach"]
    bce_true   = bce_w
    bce_sqrt   = [np.sqrt(w) for w in bce_w]
    x = np.arange(3); w = 0.32
    bars_true = ax.bar(x - w/2, bce_true, width=w,
                       color=[C_LB, C_SB, C_ST], alpha=0.85,
                       edgecolor="white", label="True BCE pos weight")
    bars_sqrt = ax.bar(x + w/2, bce_sqrt, width=w,
                       color=["#A5D6A7", "#FFE0B2", "#EF9A9A"], alpha=0.85,
                       edgecolor="white", label="√(BCE pos weight)")
    for bar, val in zip(bars_true, bce_true):
        ax.text(bar.get_x()+bar.get_width()/2, val+3,
                f"{val:.0f}×", ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    for bar, val in zip(bars_sqrt, bce_sqrt):
        ax.text(bar.get_x()+bar.get_width()/2, val+1,
                f"{val:.1f}×", ha="center", va="bottom",
                fontsize=10, fontweight="bold", color="#444444")
    ax.set_xticks(x); ax.set_xticklabels(bce_labels)
    ax.set_ylabel("BCE Positive Weight  (×)")
    ax.set_title("True BCE Weight vs √(BCE pos weight)")
    ax.legend(framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.5, 0.97,
            "√(BCE pos weight) compresses extreme imbalance\nfor numerically stable loss scaling",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=9, style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec="#AAAAAA", alpha=0.85))
    plt.tight_layout()
    _save(fig, "uw_fig1_class_imbalance.png")


def uw_fig2_roi_sizes():
    """Organ ROI bounding box sizes — UW-Madison."""
    roi        = uw["roi_bbox_size_voxels_stats"]
    organ_keys = ["class0_large_bowel", "class1_small_bowel", "class2_stomach"]
    organs     = ["Large Bowel", "Small Bowel", "Stomach"]
    colors     = [C_LB, C_SB, C_ST]
    dims       = ["Depth (D)", "Height (H)", "Width (W)"]

    x = np.arange(3); n = 3
    total_w = 0.72; w = total_w / n
    offsets = np.linspace(-(total_w-w)/2, (total_w-w)/2, n)

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(
        "UW-Madison GI Tract  |  Organ ROI Bounding Box Sizes\n"
        "(Mean ± Std,  n = 274 volumes)",
        fontsize=13, fontweight="bold"
    )
    for organ, key, color, offset in zip(organs, organ_keys, colors, offsets):
        r      = roi[key]
        means  = r["mean"]; stds = r["std"]; p95s = r["p95"]
        pos    = x + offset
        bars   = ax.bar(pos, means, width=w*0.88, color=color,
                        alpha=0.85, edgecolor="white",
                        label=organ, zorder=3)
        ax.errorbar(pos, means, yerr=stds, fmt="none",
                    color="#333333", capsize=4, capthick=1.2,
                    linewidth=1.2, zorder=4)
        for p, p95 in zip(pos, p95s):
            ax.plot([p-w*0.35, p+w*0.35], [p95, p95],
                    color=color, linewidth=2.0,
                    linestyle="--", alpha=0.8, zorder=5)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x()+bar.get_width()/2,
                    m + r["std"][list(means).index(m)] + 3,
                    f"{m:.0f}", ha="center", va="bottom",
                    fontsize=8.5, fontweight="bold", color=color)

    ax.set_xticks(x); ax.set_xticklabels(dims)
    ax.set_ylabel("Bounding Box Size  (voxels)")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    p95_line = plt.Line2D([0],[0], linestyle="--", color="#555555",
                          linewidth=1.5, label="p95  (dashed)")
    handles, lbls = ax.get_legend_handles_labels()
    ax.legend(handles+[p95_line], lbls+["p95  (dashed)"],
              loc="upper right", framealpha=0.9)
    ax.text(0.02, 0.97,
            "Large Bowel Height p95 ≈ 233 voxels\n"
            "→ minimum in-plane patch ≥ 192 pixels",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9, style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec="#AAAAAA", alpha=0.85))
    plt.tight_layout()
    _save(fig, "uw_fig2_roi_sizes.png")


def uw_fig3_union_ratio():
    """Per-volume foreground union ratio histogram — UW-Madison."""
    ratios = df["union_ratio"].dropna() * 100
    p5v  = np.percentile(ratios, 5)
    p50v = np.percentile(ratios, 50)
    p95v = np.percentile(ratios, 95)
    mv   = ratios.mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(
        "UW-Madison GI Tract  |  Per-Volume Foreground Union Ratio Distribution\n"
        f"(n = {len(ratios)} volumes)",
        fontsize=13, fontweight="bold"
    )
    n_arr, bins, patches = ax.hist(ratios, bins=35, color=C_UN,
                                    alpha=0.82, edgecolor="white",
                                    linewidth=0.6)
    for patch, left in zip(patches, bins[:-1]):
        right = left + (bins[1] - bins[0])
        if right <= p5v or left >= p95v:
            patch.set_facecolor("#BDBDBD")
    ax.axvline(p5v,  color="#E53935", lw=1.8, linestyle="--",
               label=f"p5  = {p5v:.2f}%")
    ax.axvline(p50v, color="#1B5E20", lw=1.8, linestyle="-",
               label=f"p50 = {p50v:.2f}%")
    ax.axvline(mv,   color="#0D47A1", lw=1.8, linestyle="-.",
               label=f"Mean = {mv:.2f}%")
    ax.axvline(p95v, color="#BF360C", lw=1.8, linestyle="--",
               label=f"p95 = {p95v:.2f}%")
    ax.set_xlabel("Foreground Union Ratio per Volume  (%)")
    ax.set_ylabel("Number of Volumes")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.02, 0.97,
            f"Range: {ratios.min():.2f}% – {ratios.max():.2f}%\n"
            f"~4× variation  (p5 to p95)\n"
            f"→ Balanced patch sampling required",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=9, style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec="#AAAAAA", alpha=0.85))
    plt.tight_layout()
    _save(fig, "uw_fig3_union_ratio.png")


def uw_fig4_class_ratio():
    """Per-volume foreground ratio per class — boxplot + jitter."""
    r0 = df["ratio_c0"].dropna() * 100
    r1 = df["ratio_c1"].dropna() * 100
    r2 = df["ratio_c2"].dropna() * 100

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle(
        "UW-Madison GI Tract  |  Per-Volume Foreground Ratio per Class\n"
        f"(n = {len(r0)} volumes per class)",
        fontsize=13, fontweight="bold"
    )
    data   = [r0, r1, r2]
    labels = ["Large Bowel\n(Class 0)", "Small Bowel\n(Class 1)",
              "Stomach\n(Class 2)"]
    colors = [C_LB, C_SB, C_ST]

    bp = ax.boxplot(data, patch_artist=True,
                    medianprops=dict(color="white", linewidth=2.5),
                    whiskerprops=dict(linewidth=1.5),
                    capprops=dict(linewidth=1.5),
                    flierprops=dict(marker="o", markersize=3,
                                    markerfacecolor="#AAAAAA",
                                    markeredgecolor="#AAAAAA", alpha=0.4),
                    widths=0.45)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.85)

    rng_gen = np.random.default_rng(42)
    for i, (series, color) in enumerate(zip(data, colors), start=1):
        jitter = rng_gen.uniform(-0.18, 0.18, size=len(series))
        ax.scatter(np.full(len(series), i)+jitter, series,
                   alpha=0.22, s=11, color=color, zorder=2)

    bce_w = uw["bce_pos_weight"]
    for i, (series, bw, color) in enumerate(
            zip(data, bce_w, colors), start=1):
        med = series.median()
        ax.text(i+0.29, med, f"{med:.3f}%",
                ha="left", va="center", fontsize=9,
                color="#333333", fontweight="bold")
        ax.text(i, ax.get_ylim()[1]*0.97,
                f"True BCE\nweight: {bw:.0f}×",
                ha="center", va="top", fontsize=8.5,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="white",
                          ec=color, alpha=0.85))

    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(labels)
    ax.set_ylabel("Foreground Voxel Ratio per Volume  (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.02, 0.03,
            "Stomach has lowest ratio and highest BCE weight (286×)",
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec="#AAAAAA", alpha=0.85))
    plt.tight_layout()
    _save(fig, "uw_fig4_class_ratio.png")


def uw_fig5_intensity():
    """Intensity distribution — UW-Madison."""
    gs = uw["intensity_global_sampled"]
    stats_keys = ["Min", "Mean", "Median\n(p50)", "p95", "p99", "Max"]
    stats_vals = [gs["min"], gs["mean"], gs["median"],
                  gs["p95"], gs["p99"], gs["max"]]

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.suptitle(
        "UW-Madison GI Tract  |  Voxel Intensity Distribution\n"
        "(Global sampled,  n = 274 volumes)",
        fontsize=13, fontweight="bold"
    )
    uw_colors = [C_BG, C_UN, "#4DB6AC", "#00796B", "#004D40", "#000000"]
    bars = ax.bar(stats_keys, stats_vals, color=uw_colors,
                  width=0.55, edgecolor="white", alpha=0.88)
    for bar, val in zip(bars, stats_vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+60,
                f"{val:.0f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_ylabel("Intensity Value  (raw)")
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.5, 0.97,
            f"Wide dynamic range (0 – {gs['max']:.0f})\n"
            f"requires percentile-based normalisation",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=9, style="italic", color="#555555",
            bbox=dict(boxstyle="round,pad=0.35", fc="white",
                      ec="#AAAAAA", alpha=0.85))
    plt.tight_layout()
    _save(fig, "uw_fig5_intensity.png")


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("\n── Chapter-4 EDA Chart Generator ────────────────────────────────")
    print(f"   Output: {OUT_DIR}\n")

    sections = [
        ("── PANTHER Task 1  (n=92) ──────────────────────────────", [
            ("Fig 1  Class imbalance",       panther_task1_fig1_class_imbalance),
            ("Fig 2  Pancreas ROI sizes",    panther_task1_fig2_roi_sizes),
            ("Fig 3  Spacing anisotropy",    panther_task1_fig3_spacing),
            ("Fig 4  Intensity distribution",panther_task1_fig4_intensity),
        ]),
        ("── PANTHER Task 2  (n=50) ──────────────────────────────", [
            ("Fig 1  Class imbalance",       panther_task2_fig1_class_imbalance),
            ("Fig 2  Pancreas ROI sizes",    panther_task2_fig2_roi_sizes),
            ("Fig 3  Spacing anisotropy",    panther_task2_fig3_spacing),
            ("Fig 4  Intensity distribution",panther_task2_fig4_intensity),
            ("Fig 5  Volume shape",          panther_task2_fig5_volume_shape),
        ]),
        ("── UW-Madison GI Tract  (n=274) ────────────────────────", [
            ("Fig 1  Class imbalance + BCE", uw_fig1_class_imbalance),
            ("Fig 2  Organ ROI sizes",       uw_fig2_roi_sizes),
            ("Fig 3  Union ratio histogram", uw_fig3_union_ratio),
            ("Fig 4  Per-class ratio boxplot",uw_fig4_class_ratio),
            ("Fig 5  Intensity distribution",uw_fig5_intensity),
        ]),
    ]

    total = 0
    for header, tasks in sections:
        print(header)
        for label, fn in tasks:
            print(f"  [{label}]")
            try:
                fn(); total += 1
            except Exception as exc:
                print(f"    [FAILED] {exc}")
        print()

    print(f"── Done. {total} figures saved to figures/\n")


if __name__ == "__main__":
    main()
