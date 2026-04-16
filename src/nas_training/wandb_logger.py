"""
Weights & Biases logger for NAS training.

Much better than TensorBoard for:
- Google Colab (no file sync issues)
- Real-time monitoring
- Better visualizations
- Hyperparameter tracking

Usage:
    >>> logger = WandBLogger(project="NAS-UNet", config=config_dict)
    >>> logger.log({"train/loss": 0.5, "val/dice": 0.8}, step=100)
    >>> logger.finish()
"""

from typing import Any, Dict, Optional
from pathlib import Path

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None


class WandBLogger:
    """
    Weights & Biases logger for experiment tracking.

    Args:
        project: W&B project name
        name: Run name (experiment name)
        config: Configuration dictionary to log
        entity: W&B team/username (optional)
        notes: Experiment notes (optional)
        tags: List of tags (optional)
        enabled: Enable/disable logging
    """

    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        entity: Optional[str] = None,
        notes: Optional[str] = None,
        tags: Optional[list] = None,
        enabled: bool = True,
    ):
        self.enabled = enabled and WANDB_AVAILABLE

        if not WANDB_AVAILABLE:
            print("⚠️  Weights & Biases not installed!")
            print("Install with: pip install wandb")
            print("Then run: wandb login")
            self.enabled = False
            return

        if self.enabled:
            # Initialize W&B run
            self.run = wandb.init(
                project=project,
                name=name,
                config=config,
                entity=entity,
                notes=notes,
                tags=tags,
                reinit=True,  # Allow multiple runs in same script
            )
            print(f"✓ W&B logging initialized")
            print(f"  Project: {project}")
            print(f"  Run: {self.run.name}")
            print(f"  URL: {self.run.url}")
        else:
            self.run = None

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None, commit: bool = True):
        """
        Log metrics to W&B.

        Args:
            metrics: Dictionary of metric_name -> value
            step: Global step (optional, W&B tracks automatically)
            commit: Whether to commit immediately (default True)
        """
        if self.enabled and self.run is not None:
            wandb.log(metrics, step=step, commit=commit)

    def log_config(self, config: Dict[str, Any]):
        """Update run configuration."""
        if self.enabled and self.run is not None:
            wandb.config.update(config)

    def log_artifact(self, artifact_path: str | Path, name: str, artifact_type: str = "model"):
        """
        Log an artifact (model checkpoint, dataset, etc.).

        Args:
            artifact_path: Path to artifact
            name: Artifact name
            artifact_type: Type of artifact ("model", "dataset", etc.)
        """
        if self.enabled and self.run is not None:
            artifact = wandb.Artifact(name, type=artifact_type)
            artifact.add_file(str(artifact_path))
            self.run.log_artifact(artifact)

    def watch_model(self, model, log: str = "gradients", log_freq: int = 100):
        """
        Watch model parameters and gradients.

        Args:
            model: PyTorch model
            log: What to log ("gradients", "parameters", "all")
            log_freq: Logging frequency
        """
        if self.enabled and self.run is not None:
            wandb.watch(model, log=log, log_freq=log_freq)

    def finish(self):
        """Finish the run."""
        if self.enabled and self.run is not None:
            self.run.finish()
            print("✓ W&B run finished")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finish()
