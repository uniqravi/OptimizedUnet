"""
WandB utilities for U-Net training (3D medical image segmentation).

Provides:
- wandb logger wrapper
- 3D medical image visualization (slices with segmentation overlays)
- Metric tracking and model artifact management

NOT for NAS training - designed for standard UNet/organ-lesion training.
"""

from pathlib import Path
from typing import Optional, Dict, Any, List
import numpy as np
import torch

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None


class WandBLogger:
    """
    WandB logger for U-Net training experiments.

    Features:
    - Configuration tracking
    - Training/validation metrics logging
    - 3D medical image visualization with segmentation overlays
    - Model checkpoint artifacts
    - GPU memory tracking
    - Learning rate scheduling visualization

    Args:
        project: WandB project name
        entity: WandB entity (username or team)
        name: Run name (experiment name)
        config: Configuration dictionary
        enabled: Enable/disable logging

    Example:
        >>> config = {"model": "SE-UNet", "lr": 1e-3, "batch_size": 2}
        >>> logger = WandBLogger(
        ...     project="pancreas-segmentation",
        ...     name="se_unet_exp1",
        ...     config=config
        ... )
        >>>
        >>> # Log metrics
        >>> logger.log_metrics({"train_loss": 0.45, "val_dice": 0.82}, step=100)
        >>>
        >>> # Log images with predictions
        >>> logger.log_segmentation_images(
        ...     images=image_batch,
        ...     labels=label_batch,
        ...     predictions=pred_batch,
        ...     step=100
        ... )
        >>>
        >>> # Log model checkpoint
        >>> logger.log_model_artifact(checkpoint_path, is_best=True)
        >>>
        >>> logger.finish()
    """

    def __init__(
        self,
        project: str,
        entity: Optional[str] = None,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[List[str]] = None,
        notes: Optional[str] = None,
        enabled: bool = True,
        resume: Optional[str] = None,  # "allow", "must", "never", or run_id
    ):
        self.enabled = enabled and WANDB_AVAILABLE

        if not WANDB_AVAILABLE and enabled:
            print("⚠️  Warning: wandb not installed. Install with: pip install wandb")
            print("   WandB logging disabled.")
            self.enabled = False

        if self.enabled:
            # Initialize wandb run
            self.run = wandb.init(
                project=project,
                entity=entity,
                name=name,
                config=config,
                tags=tags,
                notes=notes,
                resume=resume,
            )

            # Define custom x-axis metric
            # Metrics will be plotted against internal step (auto-increment)
            # "epoch" is logged as a value for reference/filtering
            # Gradient charts (gradients/*) use internal step automatically

            print(f"\n✓ WandB initialized")
            print(f"  Project: {project}")
            print(f"  Run name: {self.run.name}")
            print(f"  Run URL: {self.run.url}")
        else:
            self.run = None

    def log_metrics(
        self,
        metrics: Dict[str, float],
        step: Optional[int] = None,
        commit: bool = True
    ):
        """
        Log scalar metrics to wandb.

        Args:
            metrics: Dictionary of metric_name -> value
            step: Global step (epoch or iteration)
            commit: Whether to commit the metrics immediately
        """
        if self.enabled and self.run is not None:
            wandb.log(metrics, step=step, commit=commit)

    def log_segmentation_images(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        predictions: Optional[torch.Tensor] = None,
        step: int = 0,
        max_images: int = 4,
        num_slices: int = 5,
        split: str = "val",
    ):
        """
        Log 3D medical images with segmentation overlays.

        Takes center slices from 3D volumes and creates wandb.Image objects
        with ground truth and prediction masks overlayed.

        Args:
            images: (B, C, D, H, W) - input images
            labels: (B, 1, D, H, W) - ground truth labels
            predictions: (B, num_classes, D, H, W) - model predictions (logits or probs)
            step: Current epoch/step
            max_images: Maximum number of volumes to log
            num_slices: Number of slices to sample from each volume
            split: "train" or "val" prefix for logging
        """
        if not self.enabled or self.run is None:
            return

        # Move to CPU and convert to numpy
        images = images.detach().cpu()
        labels = labels.detach().cpu()

        if predictions is not None:
            predictions = predictions.detach().cpu()
            # Convert logits/probs to class predictions
            if predictions.shape[1] > 1:  # Multi-class
                pred_labels = predictions.argmax(dim=1, keepdim=True)  # (B, 1, D, H, W)
            else:  # Binary
                pred_labels = (predictions > 0.5).long()
        else:
            pred_labels = None

        # Sample volumes
        batch_size = min(images.shape[0], max_images)

        wandb_images = []

        for b in range(batch_size):
            img_vol = images[b, 0]  # (D, H, W) - first channel
            label_vol = labels[b, 0]  # (D, H, W)

            # Sample slice indices (evenly spaced through volume)
            D = img_vol.shape[0]
            slice_indices = np.linspace(D // 4, 3 * D // 4, num_slices, dtype=int)

            for slice_idx in slice_indices:
                img_slice = img_vol[slice_idx].numpy()  # (H, W)
                label_slice = label_vol[slice_idx].numpy()  # (H, W)

                # Normalize image to [0, 255] for visualization
                img_slice = self._normalize_to_uint8(img_slice)

                # Create masks dictionary for wandb.Image
                masks = {
                    "ground_truth": {
                        "mask_data": label_slice.astype(np.uint8),
                        "class_labels": {0: "background", 1: "pancreas"}
                    }
                }

                # Add prediction mask if available
                if pred_labels is not None:
                    pred_slice = pred_labels[b, 0, slice_idx].numpy()
                    masks["prediction"] = {
                        "mask_data": pred_slice.astype(np.uint8) * 2,  # Different color
                        "class_labels": {0: "background", 2: "pancreas"}
                    }

                # Create wandb.Image with overlays
                wandb_img = wandb.Image(
                    img_slice,
                    masks=masks,
                    caption=f"Volume {b}, Slice {slice_idx}/{D}"
                )
                wandb_images.append(wandb_img)

        # Log images
        self.log_metrics({f"{split}/segmentation": wandb_images}, step=step)

    def log_model_artifact(
        self,
        checkpoint_path: Path | str,
        name: Optional[str] = None,
        aliases: Optional[List[str]] = None,
        is_best: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Log model checkpoint as wandb artifact.

        Args:
            checkpoint_path: Path to checkpoint file
            name: Artifact name (default: model_checkpoint)
            aliases: List of aliases (e.g., ["latest", "best", "epoch_50"])
            is_best: If True, adds "best" alias
            metadata: Additional metadata to attach
        """
        if not self.enabled or self.run is None:
            return

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            print(f"⚠️  Warning: Checkpoint not found: {checkpoint_path}")
            return

        # Default artifact name
        if name is None:
            name = f"{self.run.name}_checkpoint"

        # Create artifact
        artifact = wandb.Artifact(
            name=name,
            type="model",
            metadata=metadata or {}
        )

        # Add checkpoint file
        artifact.add_file(str(checkpoint_path))

        # Add aliases
        if aliases is None:
            aliases = []
        if is_best and "best" not in aliases:
            aliases.append("best")
        if "latest" not in aliases:
            aliases.append("latest")

        # Log artifact
        self.run.log_artifact(artifact, aliases=aliases)
        print(f"✓ Model checkpoint logged: {name} (aliases: {aliases})")

    def log_table(
        self,
        table_name: str,
        columns: List[str],
        data: List[List[Any]],
        step: Optional[int] = None,
    ):
        """
        Log a wandb.Table for structured data.

        Args:
            table_name: Name of the table
            columns: Column names
            data: List of rows
            step: Current step
        """
        if not self.enabled or self.run is None:
            return

        table = wandb.Table(columns=columns, data=data)
        self.log_metrics({table_name: table}, step=step)

    def log_gpu_memory(self, epoch: int):
        """Log current GPU memory usage."""
        if not self.enabled or self.run is None:
            return

        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)  # GB
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)  # GB

            self.log_metrics({
                "epoch": epoch,
                "system/gpu_memory_allocated_gb": allocated,
                "system/gpu_memory_reserved_gb": reserved,
            }, commit=True)

    def watch_model(
        self,
        model: torch.nn.Module,
        log: str = "all",  # "gradients", "parameters", "all", or None
        log_freq: int = 100,
    ):
        """
        Watch model for gradient and parameter tracking.

        Args:
            model: PyTorch model to watch
            log: What to log ("gradients", "parameters", "all", None)
            log_freq: Logging frequency
        """
        if self.enabled and self.run is not None:
            wandb.watch(model, log=log, log_freq=log_freq)

    def finish(self):
        """Finish the wandb run."""
        if self.enabled and self.run is not None:
            self.run.finish()
            print("✓ WandB run finished")

    @staticmethod
    def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 255] uint8 for visualization."""
        # Clip to percentiles to handle outliers
        p2, p98 = np.percentile(img, [2, 98])
        img_clipped = np.clip(img, p2, p98)

        # Normalize to [0, 255]
        img_norm = (img_clipped - img_clipped.min()) / (img_clipped.max() - img_clipped.min() + 1e-8)
        img_uint8 = (img_norm * 255).astype(np.uint8)

        return img_uint8

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.finish()


def log_dice_per_class(
    dice_scores: torch.Tensor,
    class_names: List[str],
    step: int,
    logger: WandBLogger,
    prefix: str = "val"
):
    """
    Log per-class Dice scores to wandb.

    Args:
        dice_scores: (num_classes,) tensor of Dice scores
        class_names: List of class names (e.g., ["background", "pancreas"])
        step: Current step/epoch
        logger: WandBLogger instance
        prefix: Metric prefix ("train" or "val")
    """
    if not logger.enabled:
        return

    dice_scores = dice_scores.detach().cpu().numpy()

    metrics = {}
    for i, (name, score) in enumerate(zip(class_names, dice_scores)):
        metrics[f"{prefix}/dice_{name}"] = float(score)

    logger.log_metrics(metrics, step=step)


def create_comparison_table(
    model_results: List[Dict[str, Any]],
    logger: WandBLogger,
    table_name: str = "model_comparison"
):
    """
    Create a comparison table for multiple model runs.

    Args:
        model_results: List of dicts with keys like:
            {"model_name": "SE-UNet", "best_dice": 0.85, "best_epoch": 120, ...}
        logger: WandBLogger instance
        table_name: Name for the table
    """
    if not logger.enabled or not model_results:
        return

    # Extract columns from first result
    columns = list(model_results[0].keys())

    # Convert to rows
    data = [[result[col] for col in columns] for result in model_results]

    logger.log_table(table_name, columns, data)


def log_predictions_into_tables(
    sample_image: np.ndarray,
    sample_label: np.ndarray,
    predicted_label: np.ndarray,
    split: str = "val",
    data_idx: int = 0,
    table: Optional[wandb.Table] = None,
    slice_indices: Optional[List[int]] = None,
    class_labels: Optional[Dict[int, str]] = None,
) -> wandb.Table:
    """
    Add prediction visualizations to wandb.Table (similar to brain tumor example).

    This function populates a wandb.Table with ground truth and prediction overlays.
    Each row represents one slice from the 3D volume.

    Args:
        sample_image: (C, D, H, W) - input image volume (C=1 for pancreas)
        sample_label: (C, D, H, W) - ground truth labels
        predicted_label: (C, D, H, W) - predicted labels (after argmax)
        split: "train" or "val"
        data_idx: Index of the data sample
        table: Existing wandb.Table to populate (creates new if None)
        slice_indices: List of slice indices to visualize (if None, auto-sample)
        class_labels: Dict mapping class IDs to names (default: {0: "bg", 1: "pancreas"})

    Returns:
        wandb.Table with added rows

    Example:
        >>> # Create table
        >>> table = wandb.Table(columns=["Split", "Data Index", "Slice Index", "Segmentation"])
        >>>
        >>> # Add predictions for multiple volumes
        >>> for idx, (img, label, pred) in enumerate(zip(images, labels, predictions)):
        ...     table = log_predictions_into_tables(
        ...         sample_image=img.cpu().numpy(),
        ...         sample_label=label.cpu().numpy(),
        ...         predicted_label=pred.cpu().numpy(),
        ...         data_idx=idx,
        ...         table=table
        ...     )
        >>>
        >>> # Log table
        >>> wandb.log({"val/predictions_table": table})
    """
    if class_labels is None:
        class_labels = {0: "background", 1: "pancreas"}

    # Create table if not provided
    if table is None:
        table = wandb.Table(columns=["Split", "Data Index", "Slice Index", "Segmentation"])

    # Extract to (D, H, W) - handle various input shapes
    # Input can be: (D, H, W), (C, D, H, W), or (B, C, D, H, W)
    if sample_image.ndim == 5:
        # (B, C, D, H, W) -> take first batch, first channel
        img_vol = sample_image[0, 0]
        label_vol = sample_label[0, 0]
        pred_vol = predicted_label[0, 0]
    elif sample_image.ndim == 4:
        # (C, D, H, W) -> take first channel
        img_vol = sample_image[0]
        label_vol = sample_label[0]
        pred_vol = predicted_label[0]
    else:
        # Already (D, H, W)
        img_vol = sample_image
        label_vol = sample_label
        pred_vol = predicted_label

    D, H, W = img_vol.shape

    # Auto-sample slice indices if not provided
    if slice_indices is None:
        num_slices = min(5, D)  # Sample up to 5 slices per volume
        slice_indices = np.linspace(D // 4, 3 * D // 4, num_slices, dtype=int).tolist()

    # Add each slice as a row in the table
    for slice_idx in slice_indices:
        img_slice = img_vol[slice_idx]  # (H, W)
        label_slice = label_vol[slice_idx]  # (H, W)
        pred_slice = pred_vol[slice_idx]  # (H, W)

        # Normalize image to [0, 255]
        img_uint8 = _normalize_to_uint8(img_slice)

        # Create wandb.Image with both ground truth and prediction overlays
        wandb_img = wandb.Image(
            img_uint8,
            masks={
                "ground-truth": {
                    "mask_data": label_slice.astype(np.uint8),
                    "class_labels": class_labels
                },
                "prediction": {
                    "mask_data": pred_slice.astype(np.uint8),
                    "class_labels": class_labels
                },
            },
        )

        # Add row to table: [Split, Data Index, Slice Index, Image]
        table.add_data(split, data_idx, slice_idx, wandb_img)

    return table


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    """Normalize image to [0, 255] uint8 for visualization."""
    # Clip to percentiles to handle outliers
    p2, p98 = np.percentile(img, [2, 98])
    img_clipped = np.clip(img, p2, p98)

    # Normalize to [0, 255]
    img_norm = (img_clipped - img_clipped.min()) / (img_clipped.max() - img_clipped.min() + 1e-8)
    img_uint8 = (img_norm * 255).astype(np.uint8)

    return img_uint8
