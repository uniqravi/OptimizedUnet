"""
LesionROIPatchDataset: MONAI-style dataset for Phase 2 lesion detection.

Follows MONAI's Dataset pattern:
- Simple data container with transform application
- All logic (ROI extraction, teacher forcing) in transforms
- Compatible with CacheDataset and standard MONAI workflows

For the recommended two-stage pipeline, use build_lesion_loaders.py instead.
"""

import torch
from typing import Optional, Callable, List, Dict, Sequence
from monai.data import Dataset as MONAIDataset
from monai.transforms import Compose


class LesionROIPatchDataset(MONAIDataset):
    """
    MONAI-compatible dataset for lesion ROI training.

    This is a simple wrapper around MONAI's Dataset that follows
    the standard pattern:
    - Holds data dictionaries
    - Applies transforms via Compose
    - Supports slicing and indexing

    For full functionality, use with:
    - OrganMaskOrPredictd (teacher forcing transform)
    - CropToOrganROId (ROI extraction transform)
    - RandCropByPosNegLabeld (patch sampling)

    Example:
        # >>> from monai.transforms import Compose
        # >>> from .transforms_lesion_roi import OrganMaskOrPredictd, CropToOrganROId
        # >>>
        # >>> transforms = Compose([
        # ...     LoadImaged(keys=["image", "organ_label", "lesion_label"]),
        # ...     OrganMaskOrPredictd(...),
        # ...     CropToOrganROId(...),
        # ...     RandCropByPosNegLabeld(...),
        # ... ])
        # >>>
        # >>> dataset = LesionROIPatchDataset(
        # ...     data_dicts=data_files,
        # ...     transform=transforms
        # ... )

    Recommended:
        Use build_lesion_roi_loaders() for automatic two-stage pipeline setup.
    """

    def __init__(
        self,
        data: Sequence,
        transform: Optional[Callable] = None,
    ):
        """
        Initialize dataset following MONAI pattern.

        Args:
            data: List of data dictionaries with keys:
                - "image": Path to image file
                - "organ_label": Path to organ segmentation
                - "lesion_label": Path to lesion segmentation
            transform: Callable or Compose of transforms

        Note:
            This is a simplified MONAI-style dataset. All complex logic
            (teacher forcing, ROI extraction) should be in transforms.
        """
        # Wrap transform in Compose if not already
        if transform is not None and not isinstance(transform, Compose):
            try:
                transform = Compose(transform)
            except Exception as e:
                raise ValueError(
                    "`transform` must be a callable or a list of callables that is Composable"
                ) from e

        super().__init__(data=data, transform=transform)


# Backward compatibility function
def create_lesion_roi_dataloader(
    data_dicts: List[Dict],
    organ_model: torch.nn.Module,
    batch_size: int,
    transform: Optional[Callable] = None,
    roi_margin: tuple[int,int,int] = (16, 32, 32),
    teacher_forcing_ratio: float = 1.0,
    num_workers: int = 4,
    device: str = "cuda",
):
    """
    Create DataLoader with LesionROIPatchDataset (legacy interface).

    DEPRECATED: Use build_lesion_roi_loaders() from build_lesion_loaders.py
    for the recommended two-stage pipeline with caching.

    This function provides backward compatibility but is less efficient
    than the two-stage pipeline approach.

    Args:
        data_dicts: List of data dictionaries
        organ_model: Trained organ detection model
        batch_size: Batch size
        transform: MONAI transform composition
        roi_margin: ROI margin (Z, H, W)
        teacher_forcing_ratio: GT ratio for teacher forcing
        positive_sample_ratio: (unused, kept for compatibility)
        use_weighted_sampling: (unused, kept for compatibility)
        num_workers: Number of DataLoader workers
        device: Device for organ model

    Returns:
        dataloader: DataLoader instance

    Example:
        # >>> from .build_lesion_loaders import build_lesion_roi_loaders
        # >>> # Recommended approach:
        # >>> train_loader, val_loader = build_lesion_roi_loaders(
        # ...     train_files, val_files, organ_model, ...
        # ... )
    """
    from torch.utils.data import DataLoader
    from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd
    from .transforms_lesion_roi import OrganMaskOrPredictd, CropToOrganROId

    print("WARNING: create_lesion_roi_dataloader() is deprecated.")
    print("Use build_lesion_roi_loaders() from build_lesion_loaders.py instead.")

    # Build basic transform pipeline if none provided
    if transform is None:
        transform = Compose([
            LoadImaged(
                keys=["image", "organ_label", "lesion_label"],
                reader="ITKReader"
            ),
            EnsureChannelFirstd(
                keys=["image", "organ_label", "lesion_label"],
                channel_dim="no_channel"
            ),
            OrganMaskOrPredictd(
                keys=["image", "organ_label"],
                organ_model=organ_model,
                teacher_forcing_ratio=teacher_forcing_ratio,
                device=device,
            ),
            CropToOrganROId(
                keys=("image", "lesion_label", "organ_mask"),
                margin=roi_margin,
            ),
        ])

    # Create dataset
    dataset = LesionROIPatchDataset(
        data=data_dicts,
        transform=transform,
    )

    # Force num_workers=0 if CUDA
    if device.startswith("cuda"):
        num_workers = 0

    # Create DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    return dataloader
