"""
Logging utilities for NAS training using TensorBoard.

Provides experiment tracking, metric logging, and visualization
of architecture evolution during neural architecture search.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import torch
import torch.nn as nn

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None


class NASLogger:
    """
    Logger for NAS training using TensorBoard.

    Tracks and visualizes:
    - Training and validation losses
    - Segmentation metrics (Dice, IoU)
    - Architecture parameters (alphas) evolution
    - FLOPs and computational cost
    - Learning rates
    - Gradient norms

    Args:
        log_dir (str | Path): Directory for TensorBoard logs
        experiment_name (str): Name of the experiment
        enabled (bool): Enable/disable logging. Default: True

    Example:
        >>> logger = NASLogger(log_dir="./experiments", experiment_name="nas_search")
        >>>
        >>> # Log scalar metrics
        >>> logger.log_scalar("train/loss", 0.45, step=100)
        >>>
        >>> # Log multiple metrics at once
        >>> logger.log_metrics({
        ...     "val/dice": 0.85,
        ...     "val/iou": 0.74
        ... }, step=100)
        >>>
        >>> # Log architecture parameters
        >>> logger.log_alphas(architect, step=100)
        >>>
        >>> # Close when done
        >>> logger.close()
    """

    def __init__(
        self,
        log_dir: str | Path,
        experiment_name: str = "nas_experiment",
        enabled: bool = True,
    ):
        self.log_dir = Path(log_dir) / experiment_name
        self.experiment_name = experiment_name
        self.enabled = enabled

        if not TENSORBOARD_AVAILABLE:
            print("Warning: TensorBoard not available. Install with: pip install tensorboard")
            print("Logging will be disabled.")
            self.enabled = False

        if self.enabled:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
            print(f"TensorBoard logging to: {self.log_dir}")
            print(f"  View with: tensorboard --logdir {self.log_dir.parent}")
        else:
            self.writer = None

    def log_scalar(self, tag: str, value: float, step: int):
        """
        Log a scalar value.

        Args:
            tag: Name of the metric (e.g., "train/loss", "val/dice")
            value: Scalar value
            step: Global step (iteration or epoch)
        """
        if self.enabled and self.writer is not None:
            self.writer.add_scalar(tag, value, step)

    def log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = ""):
        """
        Log multiple metrics at once.

        Args:
            metrics: Dictionary of metric_name -> value
            step: Global step
            prefix: Optional prefix for all metrics (e.g., "train/", "val/")
        """
        if self.enabled and self.writer is not None:
            for name, value in metrics.items():
                tag = f"{prefix}{name}" if prefix else name
                self.writer.add_scalar(tag, value, step)

    def log_alphas(self, architect, step: int, mode: str = "softmax"):
        """
        Log architecture parameters (alphas) from Architect.

        Args:
            architect: Architect instance with architecture parameters
            step: Global step
            mode: How to visualize alphas ("raw", "softmax", "argmax")
        """
        if not self.enabled or self.writer is None:
            return

        import torch.nn.functional as F

        for i, alpha in enumerate(architect.alphas):
            if mode == "raw":
                values = alpha.data
            elif mode == "softmax":
                values = F.softmax(alpha.data, dim=0)
            elif mode == "argmax":
                values = F.one_hot(alpha.argmax(), num_classes=len(alpha)).float()
            else:
                values = alpha.data

            # Log each alpha value
            for j, val in enumerate(values):
                self.writer.add_scalar(
                    f"alphas/mixedop_{i}/candidate_{j}",
                    val.item(),
                    step
                )

    def log_architecture_summary(self, summary: Dict[str, Any], step: int, tag: str = "architecture/summary"):
        """
        Log a JSON summary of the current architecture selections.
        """
        if not self.enabled or self.writer is None:
            return

        import json

        text = json.dumps(summary, indent=2)
        self.log_text(tag, f"```\n{text}\n```", step)

    def log_learning_rates(self, arch_lr: float, weight_lr: float, step: int):
        """
        Log learning rates for architecture and weight optimizers.

        Args:
            arch_lr: Architecture optimizer learning rate
            weight_lr: Weight optimizer learning rate
            step: Global step
        """
        if self.enabled and self.writer is not None:
            self.writer.add_scalar("lr/architecture", arch_lr, step)
            self.writer.add_scalar("lr/weight", weight_lr, step)

    def log_temperature(self, tau: float, step: int):
        """
        Log Gumbel-Softmax temperature.

        Args:
            tau: Current temperature value
            step: Global step
        """
        if self.enabled and self.writer is not None:
            self.writer.add_scalar("temperature/tau", tau, step)

    def log_gradient_norm(
        self,
        model: nn.Module,
        step: int,
        tag: str = "gradients/norm"
    ):
        """
        Log gradient norm of model parameters.

        Args:
            model: PyTorch model
            step: Global step
            tag: Tag for the metric
        """
        if not self.enabled or self.writer is None:
            return

        total_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5

        self.writer.add_scalar(tag, total_norm, step)

    def log_histogram(self, tag: str, values: torch.Tensor, step: int):
        """
        Log histogram of values.

        Args:
            tag: Name of the histogram
            values: Tensor of values
            step: Global step
        """
        if self.enabled and self.writer is not None:
            self.writer.add_histogram(tag, values, step)

    def log_text(self, tag: str, text: str, step: int):
        """
        Log text information.

        Args:
            tag: Text identifier
            text: Text content
            step: Global step
        """
        if self.enabled and self.writer is not None:
            self.writer.add_text(tag, text, step)

    def log_config(self, config: Dict[str, Any]):
        """
        Log configuration as text.

        Args:
            config: Configuration dictionary
        """
        if self.enabled and self.writer is not None:
            import json
            config_str = json.dumps(config, indent=2)
            self.writer.add_text("config", f"```\n{config_str}\n```", 0)

    def flush(self):
        """Flush pending logs to disk."""
        if self.enabled and self.writer is not None:
            self.writer.flush()

    def close(self):
        """Close the logger and flush all data."""
        if self.enabled and self.writer is not None:
            self.writer.flush()
            self.writer.close()
            print(f"TensorBoard logs saved to: {self.log_dir}")

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()

    def __del__(self):
        """Cleanup when object is deleted."""
        if hasattr(self, 'writer') and self.writer is not None:
            try:
                self.close()
            except:
                pass
