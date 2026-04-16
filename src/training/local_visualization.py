"""
Local Visualization Utility for Training.

Saves prediction visualizations as PNG files during training.
Works without WandB - saves directly to experiment folder.
"""

import numpy as np
from pathlib import Path
from typing import Optional
import torch

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for server/Colab
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None


def save_prediction_visualization(
    image: np.ndarray,
    label: np.ndarray,
    prediction: np.ndarray,
    output_dir: Path,
    epoch: int,
    volume_idx: int,
    num_slices: int = 5,
    dice_score: Optional[float] = None,
):
    """
    Save prediction visualization for a single volume.

    Args:
        image: Image array (D, H, W) or (C, D, H, W)
        label: Ground truth (D, H, W) or (C, D, H, W)
        prediction: Model prediction (D, H, W) or (C, D, H, W)
        output_dir: Directory to save visualizations
        epoch: Current epoch
        volume_idx: Volume index
        num_slices: Number of slices to visualize
        dice_score: Optional Dice score to display
    """
    if not MATPLOTLIB_AVAILABLE:
        print("Warning: matplotlib not available, skipping visualization")
        return

    # Handle dimensions
    if image.ndim == 4:
        image = image[0]
    if label.ndim == 4:
        label = label[0]
    if prediction.ndim == 4:
        prediction = prediction[0]

    D, H, W = image.shape

    # Sample slices evenly through the volume
    slice_indices = np.linspace(D // 4, 3 * D // 4, num_slices, dtype=int)

    # Create output directory
    epoch_dir = output_dir / f"epoch_{epoch:04d}"
    epoch_dir.mkdir(parents=True, exist_ok=True)

    for slice_idx in slice_indices:
        img_slice = image[slice_idx]
        lbl_slice = label[slice_idx]
        pred_slice = prediction[slice_idx]

        # Normalize image to [0, 1] for display
        img_norm = _normalize_for_display(img_slice)

        # Create figure with 4 panels
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # Panel 1: Original image
        axes[0].imshow(img_norm, cmap='gray')
        axes[0].set_title('MRI Image')
        axes[0].axis('off')

        # Panel 2: Ground truth overlay
        axes[1].imshow(img_norm, cmap='gray')
        if lbl_slice.max() > 0:
            axes[1].imshow(lbl_slice, cmap='Greens', alpha=0.5 * (lbl_slice > 0).astype(float))
        axes[1].set_title('Ground Truth (Green)')
        axes[1].axis('off')

        # Panel 3: Prediction overlay
        axes[2].imshow(img_norm, cmap='gray')
        if pred_slice.max() > 0:
            axes[2].imshow(pred_slice, cmap='Reds', alpha=0.5 * (pred_slice > 0).astype(float))
        axes[2].set_title('Prediction (Red)')
        axes[2].axis('off')

        # Panel 4: Comparison overlay
        axes[3].imshow(img_norm, cmap='gray')
        overlay = np.zeros((*img_slice.shape, 3))
        overlay[lbl_slice > 0, 1] = 1  # Green for GT
        overlay[pred_slice > 0, 0] = 1  # Red for Pred
        # Yellow where both overlap (R+G)
        axes[3].imshow(overlay, alpha=0.5)
        axes[3].set_title('Comparison (Green=GT, Red=Pred, Yellow=Both)')
        axes[3].axis('off')

        # Title with Dice score if available
        title = f'Volume {volume_idx}, Slice {slice_idx}/{D}'
        if dice_score is not None:
            title += f' | Dice: {dice_score:.4f}'
        plt.suptitle(title)

        plt.tight_layout()

        # Save
        output_path = epoch_dir / f"vol{volume_idx:02d}_slice{slice_idx:03d}.png"
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close(fig)


def _normalize_for_display(img: np.ndarray) -> np.ndarray:
    """Normalize image to [0, 1] for display."""
    # Clip to percentiles to handle outliers
    p2, p98 = np.percentile(img, [2, 98])
    img_clipped = np.clip(img, p2, p98)

    # Normalize to [0, 1]
    img_min = img_clipped.min()
    img_max = img_clipped.max()
    if img_max - img_min > 0:
        return (img_clipped - img_min) / (img_max - img_min)
    else:
        return np.zeros_like(img_clipped)


class LocalVisualizationLogger:
    """
    Logger for saving local visualizations during training.

    Usage:
        logger = LocalVisualizationLogger(
            output_dir=Path("./experiments/my_exp/visualizations"),
            interval=5,
            max_samples=4,
            num_slices=5,
        )

        # During validation
        if logger.should_log(epoch):
            for idx, (image, label, pred) in enumerate(validation_data):
                if idx >= logger.max_samples:
                    break
                logger.log_volume(image, label, pred, epoch, idx, dice_score)
    """

    def __init__(
        self,
        output_dir: Path,
        interval: int = 5,
        max_samples: int = 4,
        num_slices: int = 5,
        enabled: bool = True,
    ):
        self.output_dir = Path(output_dir)
        self.interval = interval
        self.max_samples = max_samples
        self.num_slices = num_slices
        self.enabled = enabled and MATPLOTLIB_AVAILABLE

        if self.enabled:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            print(f"✓ Local visualization enabled")
            print(f"  Output: {self.output_dir}")
            print(f"  Interval: every {interval} epochs")
            print(f"  Max samples: {max_samples}, Slices: {num_slices}")

    def should_log(self, epoch: int) -> bool:
        """Check if should log at this epoch."""
        return self.enabled and (epoch % self.interval == 0 or epoch == 1)

    def log_volume(
        self,
        image: np.ndarray,
        label: np.ndarray,
        prediction: np.ndarray,
        epoch: int,
        volume_idx: int,
        dice_score: Optional[float] = None,
    ):
        """Log a single volume's visualization."""
        if not self.enabled:
            return

        # Convert tensors to numpy if needed
        if isinstance(image, torch.Tensor):
            image = image.cpu().numpy()
        if isinstance(label, torch.Tensor):
            label = label.cpu().numpy()
        if isinstance(prediction, torch.Tensor):
            prediction = prediction.cpu().numpy()

        save_prediction_visualization(
            image=image,
            label=label,
            prediction=prediction,
            output_dir=self.output_dir,
            epoch=epoch,
            volume_idx=volume_idx,
            num_slices=self.num_slices,
            dice_score=dice_score,
        )

    def log_summary(self, epoch: int, dice_scores: list):
        """Log summary statistics."""
        if not self.enabled or not dice_scores:
            return

        epoch_dir = self.output_dir / f"epoch_{epoch:04d}"
        summary_path = epoch_dir / "summary.txt"

        with open(summary_path, 'w') as f:
            f.write(f"Epoch {epoch} Validation Summary\n")
            f.write("=" * 40 + "\n")
            f.write(f"Mean Dice: {np.mean(dice_scores):.4f}\n")
            f.write(f"Std Dice:  {np.std(dice_scores):.4f}\n")
            f.write(f"Min Dice:  {np.min(dice_scores):.4f}\n")
            f.write(f"Max Dice:  {np.max(dice_scores):.4f}\n")
            f.write("=" * 40 + "\n")
            f.write("Per-volume Dice:\n")
            for i, d in enumerate(dice_scores):
                f.write(f"  Volume {i}: {d:.4f}\n")
