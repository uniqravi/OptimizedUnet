"""
Figure 5.X — Accuracy vs Inference Time trade-off across all ablation experiments.
Bubble size = model parameter count (M). Top-left = ideal (high DSC, low latency).
One subplot per dataset, arranged in a single row.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ── colour scheme (all circles) ───────────────────────────────────────────────
MODEL_COLOR = {
    "OptimizedUnetLarge":     "crimson",
    "OptimizedUnetSmall":     "C0",   # blue
    "OptimizedUnetMedium":    "C1",   # orange
    "ModelWithoutResBlock":   "C2",   # green
    "ModelWithoutSkipFusion": "C4",   # purple
}

# ── consolidated experiments per dataset ──────────────────────────────────────
# (params_M, dsc_pct, latency_ms, model_name)
experiments = {
    "Panther Task-1": [
        (5.47,  83.87, 1034.4, "OptimizedUnetLarge"),      # 6-stage, Res=3, Dual Fusion
        (2.448, 82.20,  566.0, "OptimizedUnetSmall"),      # 5-stage B=320 (higher of 80.25 vs 82.20)
        (2.789, 80.10, 1006.5, "OptimizedUnetMedium"),     # 5-stage B=384
        (1.225, 80.69,  548.7, "ModelWithoutResBlock"),    # Res=0 baseline
        (5.47,  82.61, 1005.5, "ModelWithoutSkipFusion"),  # Concat skip, no Dual Fusion
    ],
    "Panther Task-2": [
        (5.47,  35.55, 2563.9, "OptimizedUnetLarge"),
        (2.462, 32.35, 2407.8, "OptimizedUnetSmall"),
        (2.789, 38.15, 2417.2, "OptimizedUnetMedium"),
        (1.225, 31.31, 1299.6, "ModelWithoutResBlock"),
        (5.47,  31.31, 2408.0, "ModelWithoutSkipFusion"),
    ],
    "UW-Madison": [
        (2.448, 78.19,  600.2, "OptimizedUnetLarge"),      # 5-stage Res=3 Dual Fusion (best for UW)
        (0.547, 75.25,  273.5, "ModelWithoutResBlock"),
        (2.448, 76.48,  547.9, "ModelWithoutSkipFusion"),
        # OptimizedUnetSmall/Medium not separately tested on UW → omitted
    ],
}

DATASET_ORDER = ["Panther Task-1", "Panther Task-2", "UW-Madison"]

def bubble_size(params_m):
    return np.sqrt(params_m) * 420

# ── plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

for ax, dataset in zip(axes, DATASET_ORDER):
    for params, dsc, latency, model in experiments[dataset]:
        is_large = model == "OptimizedUnetLarge"
        ax.scatter(
            latency, dsc,
            s          = bubble_size(params),
            color      = MODEL_COLOR[model],
            marker     = "o",
            edgecolors = "darkred" if is_large else "black",
            linewidths = 2.0       if is_large else 0.8,
            alpha      = 0.88,
            zorder     = 10        if is_large else 5,
        )

    ax.set_title(dataset, fontsize=12, fontweight="bold", pad=8)
    ax.set_xlabel("Mean Inference Time / Volume (ms)", fontsize=10)
    ax.set_ylabel("Mean DSC (%)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    all_dsc     = [r[1] for r in experiments[dataset]]
    all_latency = [r[2] for r in experiments[dataset]]
    y_pad = max((max(all_dsc) - min(all_dsc)) * 0.30, 1.5)
    x_pad = max((max(all_latency) - min(all_latency)) * 0.15, 50)
    ax.set_ylim(min(all_dsc) - y_pad, max(all_dsc) + y_pad)
    ax.set_xlim(min(all_latency) - x_pad, max(all_latency) + x_pad)

# ── legend: model names ───────────────────────────────────────────────────────
legend_labels = {
    "OptimizedUnetLarge":     "OptimizedUnetLarge  (6-stage, Res=3, Dual Fusion)",
    "OptimizedUnetSmall":     "OptimizedUnetSmall  (5-stage, B=320)",
    "OptimizedUnetMedium":    "OptimizedUnetMedium (5-stage, B=384)",
    "ModelWithoutResBlock":   "ModelWithoutResBlock   (Res=0 baseline)",
    "ModelWithoutSkipFusion": "ModelWithoutSkipFusion (Concat skip, no Fusion)",
}

model_handles = [
    Line2D([0], [0],
           marker="o", linestyle="None",
           markerfacecolor=MODEL_COLOR[m],
           markeredgecolor="darkred" if m == "OptimizedUnetLarge" else "black",
           markeredgewidth=2.0 if m == "OptimizedUnetLarge" else 0.8,
           markersize=11,
           label=legend_labels[m])
    for m in MODEL_COLOR
]

# ── legend: bubble size guide ─────────────────────────────────────────────────
size_handles = [
    Line2D([0], [0],
           marker="o", linestyle="None",
           markerfacecolor="lightgrey", markeredgecolor="grey",
           markeredgewidth=0.6,
           markersize=np.sqrt(bubble_size(p)) * 0.50,
           label=lbl)
    for p, lbl in [(0.5, "~0.5M params"), (1.2, "~1.2M params"),
                   (2.5, "~2.5M params"), (5.5, "~5.5M params")]
]

fig.legend(
    handles=model_handles,
    loc="upper center", ncol=3,
    bbox_to_anchor=(0.5, 1.08),
    fontsize=9, framealpha=0.95,
    title="Model / Experiment",
    title_fontsize=9,
)

axes[2].legend(
    handles=size_handles,
    title="Bubble = Params (M)",
    title_fontsize=8,
    loc="lower right",
    fontsize=8,
    framealpha=0.9,
)


plt.tight_layout()
plt.savefig("bubble_chart_all_experiments.png", dpi=300, bbox_inches="tight")
plt.show()
print("Saved: bubble_chart_all_experiments.png")
