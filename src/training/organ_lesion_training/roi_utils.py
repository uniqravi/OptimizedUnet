"""
ROI utilities for extracting organ bounding boxes and cropping with margins.
"""

import torch
import numpy as np
from typing import Tuple, Optional


def extract_roi_with_margin(
    image: torch.Tensor,
    mask: torch.Tensor,
    margin: Tuple[int, int, int] = (16, 32, 32),
    min_size: Optional[Tuple[int, int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """
    Extract ROI from image based on mask with margin padding.

    Args:
        image: Input image tensor (C, D, H, W)
        mask: Binary mask tensor (1, D, H, W) or (D, H, W)
        margin: Margin to add in (Z, H, W) voxels
        min_size: Minimum ROI size (Z, H, W). If None, uses margin*2

    Returns:
        roi_image: Cropped image (C, D', H', W')
        roi_mask: Cropped mask (1, D', H', W')
        roi_info: Dictionary with bbox coordinates and original shape
    """
    # Ensure mask is (1, D, H, W)
    if mask.ndim == 3:
        mask = mask.unsqueeze(0)

    # Get mask shape
    _, D, H, W = mask.shape

    # Find bounding box of mask
    coords = torch.nonzero(mask[0] > 0.5, as_tuple=False)  # (N, 3)

    if len(coords) == 0:
        # No foreground, return empty ROI info
        return None, None, {"empty": True, "original_shape": (D, H, W)}

    # Get min/max coordinates
    d_min, h_min, w_min = coords.min(dim=0)[0].cpu().numpy()
    d_max, h_max, w_max = coords.max(dim=0)[0].cpu().numpy()

    # Add margin
    margin_d, margin_h, margin_w = margin

    d_min = max(0, d_min - margin_d)
    d_max = min(D - 1, d_max + margin_d)
    h_min = max(0, h_min - margin_h)
    h_max = min(H - 1, h_max + margin_h)
    w_min = max(0, w_min - margin_w)
    w_max = min(W - 1, w_max + margin_w)

    # Ensure minimum size
    if min_size is not None:
        min_d, min_h, min_w = min_size

        # Expand if needed
        current_d = d_max - d_min + 1
        current_h = h_max - h_min + 1
        current_w = w_max - w_min + 1

        if current_d < min_d:
            expand = (min_d - current_d) // 2
            d_min = max(0, d_min - expand)
            d_max = min(D - 1, d_max + expand)

        if current_h < min_h:
            expand = (min_h - current_h) // 2
            h_min = max(0, h_min - expand)
            h_max = min(H - 1, h_max + expand)

        if current_w < min_w:
            expand = (min_w - current_w) // 2
            w_min = max(0, w_min - expand)
            w_max = min(W - 1, w_max + expand)

    # Crop image and mask
    roi_image = image[:, d_min:d_max+1, h_min:h_max+1, w_min:w_max+1]
    roi_mask = mask[:, d_min:d_max+1, h_min:h_max+1, w_min:w_max+1]

    # ROI info for reconstruction
    roi_info = {
        "empty": False,
        "bbox": [int(d_min), int(d_max), int(h_min), int(h_max), int(w_min), int(w_max)],
        "original_shape": (D, H, W),
        "roi_shape": roi_image.shape[1:],
    }

    return roi_image, roi_mask, roi_info


def restore_roi_to_full_volume(
    roi_prediction: torch.Tensor,
    roi_info: dict,
    fill_value: float = 0.0,
) -> torch.Tensor:
    """
    Restore ROI prediction to full volume coordinates.

    Args:
        roi_prediction: ROI prediction tensor (C, D', H', W')
        roi_info: ROI metadata from extract_roi_with_margin
        fill_value: Value to fill background

    Returns:
        full_prediction: Full volume prediction (C, D, H, W)
    """
    if roi_info.get("empty", False):
        # Empty ROI, return zeros
        D, H, W = roi_info["original_shape"]
        C = roi_prediction.shape[0] if roi_prediction is not None else 2
        return torch.full((C, D, H, W), fill_value, dtype=torch.float32)

    # Get bbox
    d_min, d_max, h_min, h_max, w_min, w_max = roi_info["bbox"]
    D, H, W = roi_info["original_shape"]

    # Create full volume
    C = roi_prediction.shape[0]
    full_prediction = torch.full(
        (C, D, H, W), fill_value, dtype=roi_prediction.dtype, device=roi_prediction.device
    )

    # Place ROI prediction
    full_prediction[:, d_min:d_max+1, h_min:h_max+1, w_min:w_max+1] = roi_prediction

    return full_prediction
