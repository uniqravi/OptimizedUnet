"""
NAS Training Package for OptimizedUnet.

This package provides a complete training framework for Neural Architecture Search
on 3D medical image segmentation tasks using industry-standard libraries:
- MONAI: Medical imaging metrics and utilities
- PyTorch: Deep learning framework, optimizers, schedulers
- TensorBoard: Experiment tracking and visualization

Main Components:
- NASTrainer: Main training orchestrator with bi-level optimization
- NASConfig: Configuration management
- NASLogger: TensorBoard-based experiment logging

Example:
    >>> from nas_training import NASTrainer, NASConfig
    >>>
    >>> config = NASConfig(
    ...     num_epochs=50,
    ...     batch_size=2,
    ...     lambda_flops=0.01
    ... )
    >>>
    >>> trainer = NASTrainer(config, train_loader, val_loader)
    >>> trainer.train()
"""

from nas_training.config import NASConfig
from nas_training.trainer import NASTrainer
from nas_training.logger import NASLogger
from nas_training.trainer_v2 import NASTrainerV2

__all__ = [
    "NASConfig",
    "NASTrainer",
    "NASLogger",
    "NASTrainerV2"
]

__version__ = "1.0.0"
