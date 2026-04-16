"""
Organ-Lesion Cascade Training Module.

Two-phase curriculum learning for detecting organs and their related lesions:

Phase 1: Organ Detection
- Train organ model (e.g., pancreas) to high Dice (≥ 0.85)
- Standard U-Net training with hybrid Dice + CE loss
- Provides reliable ROI proposals for Phase 2

Phase 2: Lesion Detection with Teacher Forcing
- Train lesion model on cropped ROIs from Phase 1
- Teacher forcing: Mix GT and predicted ROIs during training
  - Epochs 0-⅓: 100% GT ROIs (warm start with perfect crops)
  - Epochs ⅓-⅔: 50% GT, 50% predicted (gradual transition)
  - Epochs ⅔-end: 20% GT, 80% predicted (realistic scenario)
- Heavy positive sampling (pos=6, neg=1) for rare lesions
- Lesion model learns to be robust to imperfect organ predictions

Inference Pipeline:
    Input → Organ Model → Extract ROI → Lesion Model → Final Prediction

Note: Phase 3 (joint fine-tuning) is documented but not implemented yet.
See documentation/ORGAN_LESION_CASCADE.md for details.

Key Components:
- OrganTrainer: Phase 1 organ model training
- LesionROITrainer: Phase 2 lesion model with teacher forcing
- ROIProposer: Extract ROI bounding boxes from organ predictions
- TeacherForcingScheduler: Control GT/predicted ROI mixing ratio
"""

from .organ_trainer import OrganTrainer
from .lesion_trainer import LesionROITrainer, create_lesion_roi_trainer
from .roi_utils import extract_roi_with_margin, restore_roi_to_full_volume
from .teacher_forcing import TeacherForcingScheduler
from .lesion_roi_dataset import LesionROIPatchDataset, create_lesion_roi_dataloader
from .transforms_lesion_roi import OrganMaskOrPredictd, CropToOrganROId
from .build_lesion_loaders import build_lesion_roi_transforms, build_lesion_roi_loaders

__all__ = [
    # Trainers
    "OrganTrainer",
    "LesionROITrainer",
    "create_lesion_roi_trainer",
    # Dataset (legacy)
    "LesionROIPatchDataset",
    "create_lesion_roi_dataloader",
    # MONAI Transforms
    "OrganMaskOrPredictd",
    "CropToOrganROId",
    # Pipeline Builders (recommended)
    "build_lesion_roi_transforms",
    "build_lesion_roi_loaders",
    # Utilities
    "extract_roi_with_margin",
    "restore_roi_to_full_volume",
    "TeacherForcingScheduler",
]
