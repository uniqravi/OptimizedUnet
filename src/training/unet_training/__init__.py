"""
Phase 2 U-Net Training Module.

Training for discrete U-Net models discovered from NAS:
- SE-UNet
- GELAN-UNet
- ChannelDepth-UNet
- NAS-Discovered-UNet

Supports two training modes:
1. Standard training (UNetTrainer)
2. Deep supervision training (DeepSupervisionUNetTrainer)
"""

from .config import UNetTrainingConfig
from .trainer import UNetTrainer
from .deep_supervision_trainer import DeepSupervisionUNetTrainer, DeepSupervisionWrapper

__all__ = [
    "UNetTrainingConfig",
    "UNetTrainer",
    "DeepSupervisionUNetTrainer",
    "DeepSupervisionWrapper",
]
