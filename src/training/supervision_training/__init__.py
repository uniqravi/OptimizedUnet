"""
Deep Supervision Training Module.

Extends standard U-Net trainers with deep supervision capabilities
for improved gradient flow and multi-scale learning.
"""
from training.supervision_training.deep_supervision_trainer import DeepSupervisionTrainer

__all__ = ['DeepSupervisionTrainer']
