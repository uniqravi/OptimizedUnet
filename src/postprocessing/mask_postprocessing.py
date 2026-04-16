"""
Mask Post-processing: Remove noise and keep only main contiguous regions.

Filters out small isolated pixels and keeps the largest connected components.
"""

import numpy as np
from typing import Tuple, Optional, List
from scipy import ndimage
from dataclasses import dataclass


@dataclass
class ComponentStats:
    """Statistics for a connected component."""
    label: int
    volume: int  # Number of voxels
    centroid: Tuple[float, float, float]  # (z, y, x)
    bbox: Tuple[slice, slice, slice]  # Bounding box


class MaskPostProcessor:
    """Post-process segmentation masks using connected component analysis."""

    @staticmethod
    def keep_largest_component(
        mask: np.ndarray,
        connectivity: int = 26,  # 26-connectivity for 3D (6, 18, or 26)
    ) -> np.ndarray:
        """
        Keep only the largest connected component.

        Args:
            mask: Binary segmentation mask (D, H, W) with 0/1 or False/True
            connectivity: Connectivity for component analysis (6, 18, or 26 for 3D)

        Returns:
            Filtered mask with only the largest component

        Example:
            >>> mask = np.random.randint(0, 2, (64, 128, 128))
            >>> filtered = MaskPostProcessor.keep_largest_component(mask)
        """
        # Ensure binary mask
        binary_mask = mask > 0

        # Label connected components
        labeled_mask, num_components = ndimage.label(
            binary_mask,
            structure=MaskPostProcessor._get_connectivity_structure(connectivity)
        )

        if num_components == 0:
            # No foreground pixels
            return np.zeros_like(mask)

        # Find largest component
        component_sizes = np.bincount(labeled_mask.ravel())
        component_sizes[0] = 0  # Ignore background

        largest_component_label = component_sizes.argmax()

        # Keep only largest component
        filtered_mask = (labeled_mask == largest_component_label).astype(mask.dtype)

        return filtered_mask

    @staticmethod
    def keep_top_k_components(
        mask: np.ndarray,
        k: int = 2,
        connectivity: int = 26,
    ) -> np.ndarray:
        """
        Keep only the K largest connected components.

        Args:
            mask: Binary segmentation mask (D, H, W)
            k: Number of largest components to keep
            connectivity: Connectivity for component analysis

        Returns:
            Filtered mask with only K largest components

        Example:
            >>> # Keep 2 largest regions (e.g., left and right kidneys)
            >>> filtered = MaskPostProcessor.keep_top_k_components(mask, k=2)
        """
        binary_mask = mask > 0

        labeled_mask, num_components = ndimage.label(
            binary_mask,
            structure=MaskPostProcessor._get_connectivity_structure(connectivity)
        )

        if num_components == 0:
            return np.zeros_like(mask)

        # Find K largest components
        component_sizes = np.bincount(labeled_mask.ravel())
        component_sizes[0] = 0  # Ignore background

        # Get indices of K largest components
        k = min(k, num_components)  # Don't request more than available
        largest_labels = np.argsort(component_sizes)[-k:]

        # Keep only K largest components
        filtered_mask = np.isin(labeled_mask, largest_labels).astype(mask.dtype)

        return filtered_mask

    @staticmethod
    def remove_small_components(
        mask: np.ndarray,
        min_size: int = 100,  # Minimum voxel count
        connectivity: int = 26,
    ) -> np.ndarray:
        """
        Remove small connected components below a size threshold.

        Args:
            mask: Binary segmentation mask (D, H, W)
            min_size: Minimum number of voxels to keep a component
            connectivity: Connectivity for component analysis

        Returns:
            Filtered mask with small components removed

        Example:
            >>> # Remove components smaller than 100 voxels
            >>> filtered = MaskPostProcessor.remove_small_components(
            ...     mask, min_size=100
            ... )
        """
        binary_mask = mask > 0

        labeled_mask, num_components = ndimage.label(
            binary_mask,
            structure=MaskPostProcessor._get_connectivity_structure(connectivity)
        )

        if num_components == 0:
            return np.zeros_like(mask)

        # Calculate component sizes
        component_sizes = np.bincount(labeled_mask.ravel())

        # Find components to keep (size >= min_size)
        # Note: component_sizes[0] is background
        components_to_keep = np.where(component_sizes >= min_size)[0]
        components_to_keep = components_to_keep[components_to_keep > 0]  # Exclude background

        # Keep only large enough components
        filtered_mask = np.isin(labeled_mask, components_to_keep).astype(mask.dtype)

        return filtered_mask

    @staticmethod
    def get_component_stats(
        mask: np.ndarray,
        connectivity: int = 26,
    ) -> List[ComponentStats]:
        """
        Get statistics for all connected components.

        Args:
            mask: Binary segmentation mask (D, H, W)
            connectivity: Connectivity for component analysis

        Returns:
            List of ComponentStats for each component (sorted by volume, largest first)

        Example:
            >>> stats = MaskPostProcessor.get_component_stats(mask)
            >>> for s in stats:
            ...     print(f"Component {s.label}: {s.volume} voxels at {s.centroid}")
        """
        binary_mask = mask > 0

        labeled_mask, num_components = ndimage.label(
            binary_mask,
            structure=MaskPostProcessor._get_connectivity_structure(connectivity)
        )

        if num_components == 0:
            return []

        # Get component properties
        stats_list = []
        for label in range(1, num_components + 1):
            component_mask = (labeled_mask == label)

            # Volume (number of voxels)
            volume = np.sum(component_mask)

            # Centroid
            centroid = ndimage.center_of_mass(component_mask)

            # Bounding box
            bbox = ndimage.find_objects(labeled_mask == label)[0]

            stats_list.append(ComponentStats(
                label=label,
                volume=int(volume),
                centroid=centroid,
                bbox=bbox,
            ))

        # Sort by volume (largest first)
        stats_list.sort(key=lambda s: s.volume, reverse=True)

        return stats_list

    @staticmethod
    def fill_holes(
        mask: np.ndarray,
        max_hole_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Fill holes inside connected components.

        Args:
            mask: Binary segmentation mask (D, H, W)
            max_hole_size: Maximum hole size to fill (None = fill all holes)

        Returns:
            Mask with holes filled

        Example:
            >>> # Fill small holes inside organs
            >>> filled = MaskPostProcessor.fill_holes(mask, max_hole_size=50)
        """
        binary_mask = mask > 0

        # Fill holes
        filled_mask = ndimage.binary_fill_holes(binary_mask)

        if max_hole_size is not None:
            # Only fill holes up to max_hole_size
            # Find holes
            holes = filled_mask & ~binary_mask

            # Label holes
            labeled_holes, num_holes = ndimage.label(holes)

            # Find hole sizes
            hole_sizes = np.bincount(labeled_holes.ravel())

            # Remove large holes (keep them as holes)
            large_holes = np.where(hole_sizes > max_hole_size)[0]
            large_holes = large_holes[large_holes > 0]  # Exclude background

            if len(large_holes) > 0:
                # Restore large holes
                large_holes_mask = np.isin(labeled_holes, large_holes)
                filled_mask[large_holes_mask] = False

        return filled_mask.astype(mask.dtype)

    @staticmethod
    def _get_connectivity_structure(connectivity: int) -> np.ndarray:
        """
        Get connectivity structure for ndimage.label.

        Args:
            connectivity: 6, 18, or 26 for 3D connectivity

        Returns:
            Connectivity structure array

        Connectivity types:
            - 6: Face connectivity (shares a face)
            - 18: Face + edge connectivity (shares a face or edge)
            - 26: Full connectivity (shares a face, edge, or corner)
        """
        if connectivity == 6:
            # Face connectivity only
            structure = ndimage.generate_binary_structure(3, 1)
        elif connectivity == 18:
            # Face + edge connectivity
            structure = ndimage.generate_binary_structure(3, 2)
            # Remove corner connections
            structure[0, 0, 0] = structure[0, 0, 2] = False
            structure[0, 2, 0] = structure[0, 2, 2] = False
            structure[2, 0, 0] = structure[2, 0, 2] = False
            structure[2, 2, 0] = structure[2, 2, 2] = False
        elif connectivity == 26:
            # Full connectivity (face + edge + corner)
            structure = ndimage.generate_binary_structure(3, 3)
        else:
            raise ValueError(f"Invalid connectivity: {connectivity}. Must be 6, 18, or 26.")

        return structure

    @staticmethod
    def post_process_mask(
        mask: np.ndarray,
        keep_largest: bool = True,
        min_size: int = 100,
        fill_holes: bool = True,
        max_hole_size: Optional[int] = 50,
        connectivity: int = 26,
    ) -> np.ndarray:
        """
        Complete post-processing pipeline for segmentation masks.

        Args:
            mask: Binary segmentation mask (D, H, W)
            keep_largest: Keep only the largest connected component
            min_size: Minimum component size (voxels) to keep
            fill_holes: Fill holes inside components
            max_hole_size: Maximum hole size to fill (None = fill all)
            connectivity: Connectivity for component analysis

        Returns:
            Post-processed mask

        Example:
            >>> # Complete post-processing
            >>> clean_mask = MaskPostProcessor.post_process_mask(
            ...     mask,
            ...     keep_largest=True,
            ...     min_size=100,
            ...     fill_holes=True,
            ...     max_hole_size=50
            ... )
        """
        processed_mask = mask.copy()

        # Step 1: Remove small components
        if min_size > 0:
            processed_mask = MaskPostProcessor.remove_small_components(
                processed_mask,
                min_size=min_size,
                connectivity=connectivity
            )

        # Step 2: Keep only largest component (if requested)
        if keep_largest:
            processed_mask = MaskPostProcessor.keep_largest_component(
                processed_mask,
                connectivity=connectivity
            )

        # Step 3: Fill holes
        if fill_holes:
            processed_mask = MaskPostProcessor.fill_holes(
                processed_mask,
                max_hole_size=max_hole_size
            )

        return processed_mask


def batch_post_process(
    masks: np.ndarray,
    **kwargs
) -> np.ndarray:
    """
    Apply post-processing to a batch of masks.

    Args:
        masks: Batch of binary masks (B, D, H, W)
        **kwargs: Arguments passed to post_process_mask

    Returns:
        Batch of post-processed masks (B, D, H, W)

    Example:
        >>> masks = np.random.randint(0, 2, (10, 64, 128, 128))
        >>> clean_masks = batch_post_process(masks, keep_largest=True, min_size=50)
    """
    batch_size = masks.shape[0]
    processed_masks = np.zeros_like(masks)

    for i in range(batch_size):
        processed_masks[i] = MaskPostProcessor.post_process_mask(
            masks[i],
            **kwargs
        )

    return processed_masks
