"""
Custom MONAI transforms for lesion ROI extraction with teacher forcing.

Follows MONAI conventions for dictionary-based transforms.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
from monai.transforms import MapTransform
from monai.config import KeysCollection
from monai.data import MetaTensor


def _dilate_mask(mask: torch.Tensor, r: Tuple[int,int,int]=(1,3,3)) -> torch.Tensor:
    """
    Dilate binary mask using max pooling.

    Args:
        mask: (1, D, H, W) float/bool tensor
        r: Dilation radius (D, H, W)

    Returns:
        Dilated mask (1, D, H, W) float in {0,1}
    """
    if mask.ndim == 3:
        mask = mask.unsqueeze(0)
    k = (2*r[0]+1, 2*r[1]+1, 2*r[2]+1)
    pad = (r[2], r[2], r[1], r[1], r[0], r[0])
    # Use constant padding to avoid edge bleeding into dilation
    x = F.pad(mask.float(), pad, mode="constant", value=0.0)
    x = F.max_pool3d(x, kernel_size=k, stride=1)
    return (x > 0.5).float()


def _center_pad_crop_3d(
    x: torch.Tensor,
    out_size: Tuple[int, int, int],
    pad_val: float = 0.0
) -> torch.Tensor:
    """
    Center pad/crop to fixed size (no interpolation).

    Args:
        x: (C, D, H, W) tensor
        out_size: Target size (Do, Ho, Wo)
        pad_val: Value for padding

    Returns:
        Tensor with shape (C, Do, Ho, Wo)

    Strategy:
        - If input < target: symmetric pad
        - If input > target: center crop
    """
    if x.ndim != 4:
        raise ValueError(f"Expected (C,D,H,W), got shape {x.shape}")

    C, D, H, W = x.shape
    Do, Ho, Wo = out_size

    # Step 1: Pad if too small (symmetric padding)
    pd = max(0, Do - D)
    ph = max(0, Ho - H)
    pw = max(0, Wo - W)

    if pd or ph or pw:
        # F.pad format: (W_left, W_right, H_top, H_bottom, D_front, D_back)
        pad = (
            pw // 2, pw - pw // 2,  # W left, right
            ph // 2, ph - ph // 2,  # H top, bottom
            pd // 2, pd - pd // 2   # D front, back
        )
        x = F.pad(x, pad, mode="constant", value=pad_val)
        C, D, H, W = x.shape  # Update after padding

    # Step 2: Center crop if too large
    sd = max(0, (D - Do) // 2)
    sh = max(0, (H - Ho) // 2)
    sw = max(0, (W - Wo) // 2)

    ed = sd + Do
    eh = sh + Ho
    ew = sw + Wo

    x = x[:, sd:ed, sh:eh, sw:ew].contiguous()

    return x


def _compute_bbox(
    mask: torch.Tensor,
    margin: Tuple[int,int,int],
    min_size: Tuple[int,int,int],
    vol_shape: Tuple[int,int,int],
) -> Optional[Tuple[slice, slice, slice]]:
    """
    Compute bounding box from binary mask with margin and minimum size.

    Args:
        mask: (1, D, H, W) binary mask
        margin: Margin around bbox (D, H, W) in voxels
        min_size: Minimum bbox size (D, H, W)
        vol_shape: Original volume shape (D, H, W)

    Returns:
        Tuple of slices (d_slice, h_slice, w_slice) or None if empty
    """
    _, D, H, W = mask.shape
    coords = torch.nonzero(mask[0] > 0.5, as_tuple=False)
    if coords.numel() == 0:
        return None

    d0, h0, w0 = coords.min(dim=0)[0].tolist()
    d1, h1, w1 = coords.max(dim=0)[0].tolist()

    # Add margin
    md, mh, mw = margin
    d0 = max(0, d0 - md);  d1 = min(D-1, d1 + md)
    h0 = max(0, h0 - mh);  h1 = min(H-1, h1 + mh)
    w0 = max(0, w0 - mw);  w1 = min(W-1, w1 + mw)

    # Ensure minimum size
    mind, minh, minw = min_size

    def _expand(lo, hi, want, maxdim):
        """Expand bbox to meet minimum size requirement."""
        cur = hi - lo + 1
        if cur >= want:
            return lo, hi
        need = want - cur
        add_l = need // 2
        add_r = need - add_l
        lo = max(0, lo - add_l)
        hi = min(maxdim-1, hi + add_r)
        # If still short due to clamping, pad the other side
        cur2 = hi - lo + 1
        if cur2 < want:
            if lo == 0:
                hi = min(maxdim-1, lo + want - 1)
            else:
                lo = max(0, hi - want + 1)
        return lo, hi

    d0, d1 = _expand(d0, d1, mind, D)
    h0, h1 = _expand(h0, h1, minh, H)
    w0, w1 = _expand(w0, w1, minw, W)

    return slice(d0, d1 + 1), slice(h0, h1 + 1), slice(w0, w1 + 1)


class OrganMaskOrPredictd(MapTransform):
    """
    Decide GT-vs-predicted organ mask using teacher forcing, optionally dilate.

    This transform implements teacher forcing by randomly selecting between
    ground truth organ masks and predicted masks from a trained organ model.

    Expects:
        - keys[0] = "image": (C, D, H, W) float tensor
        - keys[1] = "organ_label": (1, D, H, W) int/binary tensor

    Produces/overwrites:
        - out_key (default "organ_mask"): (1, D, H, W) float in {0,1}

    Args:
        keys: Keys for image and organ_label
        organ_model: Trained organ detection model (in eval mode)
        out_key: Output key for organ mask
        teacher_forcing_ratio: Probability of using GT mask [0, 1]
        device: Device for organ model inference ("cpu" is safe with workers)
        threshold: Threshold for binarizing predictions
        dilate: Whether to dilate the mask
        dilate_r: Dilation radius (D, H, W)
    """

    def __init__(
        self,
        keys: KeysCollection,
        organ_model: torch.nn.Module,
        out_key: str = "organ_mask",
        teacher_forcing_ratio: float = 1.0,
        device: str = "cpu",
        threshold: float = 0.5,
        dilate: bool = True,
        dilate_r: Tuple[int,int,int] = (1,3,3),
    ):
        super().__init__(keys)
        assert len(self.keys) >= 2, "keys must include ['image','organ_label']"
        self.organ_model = organ_model.eval().to(device)
        self.out_key = out_key
        self.tf_ratio = float(teacher_forcing_ratio)
        self.device = device
        self.th = threshold
        self.dilate = dilate
        self.dilate_r = dilate_r

    def set_teacher_forcing_ratio(self, r: float):
        """Update teacher forcing ratio (called by trainer each epoch)."""
        self.tf_ratio = float(r)

    @torch.no_grad()
    def __call__(self, data: Dict[str, Any]):
        d = dict(data)
        img_key, gt_key = self.keys[0], self.keys[1]
        image = d[img_key]   # (C,D,H,W) tensor or MetaTensor
        gt = d[gt_key]       # (1,D,H,W)

        # Ensure tensors
        if not torch.is_tensor(image):
            image = torch.as_tensor(image)
        if not torch.is_tensor(gt):
            gt = torch.as_tensor(gt)

        # Teacher forcing decision
        use_gt = (np.random.rand() < self.tf_ratio)
        if use_gt:
            organ_mask = (gt > 0).float()
        else:
            # Predict organ mask
            x = image.unsqueeze(0).to(self.device)  # (1,C,D,H,W)
            logits = self.organ_model(x)            # (1,K,D,H,W)
            probs = logits.softmax(1)               # (1,K,D,H,W)

            # Use threshold for binary segmentation
            if probs.shape[1] == 2:
                # Binary case: use probability threshold on organ class
                organ_mask = (probs[:, 1:2] > self.th).float().cpu()
            else:
                # Multi-class: treat any non-background class as organ
                organ_mask = (probs.argmax(1, keepdim=True) > 0).float().cpu()

        # Optional dilation to expand ROI
        if self.dilate:
            organ_mask = _dilate_mask(organ_mask, self.dilate_r)

        d[self.out_key] = organ_mask.contiguous()
        return d


class CropToOrganROId(MapTransform):
    """
    Crop image & lesion label to organ ROI with margin and minimum size.

    Expects:
        - "image": (C, D, H, W) image tensor
        - "lesion_label": (1, D, H, W) lesion segmentation
        - "organ_mask": (1, D, H, W) organ mask (from OrganMaskOrPredictd)

    Produces:
        - "image": ROI image (C, D', H', W') or (C, Do, Ho, Wo) if force_size set
        - "label": ROI lesion label (1, D', H', W') - renamed for loss
        - "roi_info": dict with bbox & original size metadata

    Args:
        keys: Keys to process (image, lesion_label, organ_mask)
        margin: Margin around organ bbox (D, H, W) in voxels
        min_size: Minimum ROI size (D, H, W)
        fallback_center_crop: Use center crop if no organ detected
        force_size: If set, pad/crop all ROIs to this fixed size (enables batching)
        pad_value_image: Padding value for image (default: 0.0)
        pad_value_label: Padding value for label (default: 0 = background)
    """

    def __init__(
        self,
        keys: KeysCollection = ("image", "lesion_label", "organ_mask"),
        margin: Tuple[int,int,int] = (16,32,32),
        min_size: Tuple[int,int,int] = (64,192,192),
        fallback_center_crop: bool = True,
        force_size: Optional[Tuple[int,int,int]] = None,  # Enable batching
        pad_value_image: float = 0.0,
        pad_value_label: int = 0,
    ):
        super().__init__(keys)
        self.margin = margin
        self.min_size = min_size
        self.fallback_center_crop = fallback_center_crop
        self.force_size = force_size
        self.pad_value_image = pad_value_image
        self.pad_value_label = pad_value_label

    def __call__(self, data: Dict[str, Any]):
        d = dict(data)
        image       = d[self.keys[0]]
        lesion_lab  = d[self.keys[1]]
        organ_mask  = d[self.keys[2]]

        # Ensure tensors
        if not torch.is_tensor(image):
            image = torch.as_tensor(image)
        if not torch.is_tensor(lesion_lab):
            lesion_lab = torch.as_tensor(lesion_lab)
        if not torch.is_tensor(organ_mask):
            organ_mask = torch.as_tensor(organ_mask)

        # Preserve MetaTensor metadata if present
        meta = image.meta if isinstance(image, MetaTensor) else None

        C, D, H, W = image.shape
        bbox = _compute_bbox(organ_mask.float(), self.margin, self.min_size, (D,H,W))

        roi_info = {"empty": False, "original_shape": (D,H,W)}

        if bbox is None:
            # No organ detected
            roi_info["empty"] = True
            if not self.fallback_center_crop:
                # Return unchanged but set label key
                d["label"] = lesion_lab.long()
                d["roi_info"] = roi_info
                return d

            # Center-crop fallback
            md, mh, mw = self.min_size
            sd = max(0, (D-md)//2)
            sh = max(0, (H-mh)//2)
            sw = max(0, (W-mw)//2)
            ds = slice(sd, sd+md)
            hs = slice(sh, sh+mh)
            ws = slice(sw, sw+mw)
        else:
            # Organ detected, use computed bbox
            ds, hs, ws = bbox
            d0, d1 = ds.start, ds.stop-1
            h0, h1 = hs.start, hs.stop-1
            w0, w1 = ws.start, ws.stop-1
            roi_info.update({"bbox": [d0,d1,h0,h1,w0,w1]})

        # Crop to ROI
        img_roi   = image[:, ds, hs, ws].contiguous()
        label_roi = lesion_lab[:, ds, hs, ws].contiguous().long()

        # Enforce fixed size for batching (pad/crop to target size)
        if self.force_size is not None:
            img_roi = _center_pad_crop_3d(
                img_roi,
                out_size=self.force_size,
                pad_val=self.pad_value_image
            )
            # Convert label to float for padding, then back to long
            label_roi = _center_pad_crop_3d(
                label_roi.float(),
                out_size=self.force_size,
                pad_val=float(self.pad_value_label)
            ).long()

        # Re-wrap MetaTensor with updated metadata
        if meta is not None:
            # Update spatial_shape to reflect new size after pad/crop
            new_meta = dict(meta)
            _, Do, Ho, Wo = img_roi.shape
            # MONAI typically stores spatial_shape as (H, W, D)
            new_meta["spatial_shape"] = np.asarray([Ho, Wo, Do], dtype=np.int64)
            img_roi = MetaTensor(img_roi, meta=new_meta)
        elif not isinstance(img_roi, MetaTensor) and meta is not None:
            img_roi = MetaTensor(img_roi, meta=meta)

        d["image"] = img_roi
        d["label"] = label_roi
        d["roi_info"] = roi_info
        return d
