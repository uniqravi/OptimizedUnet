from monai.data import ImageReader
from monai.data.image_reader import _copy_compatible_dict, _stack_images
import numpy as np
import SimpleITK as sitk
from typing import Any, Dict, Sequence, Tuple, Union, List
import os

from monai.utils import ensure_tuple, MetaKeys, SpaceKeys

class SimpleITKRASReader(ImageReader):
    """
    A SimpleITK-based reader that mimics MONAI's ITKReader behavior:
      * Returns image array in (H, W, D) for 3D single-component images.
      * Affine is built in LPS then converted to RAS (like ITKReader with affine_lps_to_ras=True).
      * Meta keys mirror ITKReader: ORIGINAL_AFFINE (numpy), AFFINE (numpy copy), SPACE (RAS),
        SPATIAL_SHAPE, ORIGINAL_CHANNEL_DIM, spacing, filename_or_obj (filled by LoadImaged).
    """

    def __init__(self, channel_dim: Union[str, int, None] = None, reverse_indexing: bool = False):
        """
        Args:
            channel_dim: same semantics as ITKReader (use None for default behavior).
            reverse_indexing: included for API parity; not used here (we always output HWD).
        """
        super().__init__()
        self.channel_dim = float("nan") if channel_dim == "no_channel" else channel_dim
        self.reverse_indexing = reverse_indexing

    # ---- ImageReader API ----
    def verify_suffix(self, filename: Sequence[os.PathLike] | os.PathLike) -> bool:
        def _ok(p: str) -> bool:
            p = p.lower()
            return p.endswith((".mha", ".mhd", ".nii", ".nii.gz", ".nrrd"))
        if isinstance(filename, (list, tuple)):
            return all(_ok(str(x)) for x in filename)
        return _ok(str(filename))

    def read(self, data: Sequence[os.PathLike] | os.PathLike, **kwargs) -> Sequence[sitk.Image] | sitk.Image:
        files = ensure_tuple(data)
        imgs = [sitk.ReadImage(str(f)) for f in files]
        return imgs if len(imgs) > 1 else imgs[0]

    def get_data(self, img):
        # ← avoid ensure_tuple(img) on sitk.Image
        imgs = list(img) if isinstance(img, (list, tuple)) else [img]

        arrays: List[np.ndarray] = []
        compatible_meta: Dict[str, Any] = {}

        for it in imgs:
            # hard guard
            if not isinstance(it, sitk.Image):
                raise TypeError(f"SimpleITKRASReader expected sitk.Image, got {type(it)}")
            arr = self._get_array_data(it)  # (H, W, D) numpy
            arrays.append(arr)

            header = self._get_meta_dict(it)
            header[MetaKeys.ORIGINAL_AFFINE] = self._get_affine_ras(it)  # numpy 4×4 (RAS)
            header[MetaKeys.SPACE] = SpaceKeys.RAS
            header[MetaKeys.AFFINE] = header[MetaKeys.ORIGINAL_AFFINE].copy()
            header[MetaKeys.SPATIAL_SHAPE] = self._get_spatial_shape(it)

            if self.channel_dim is None:
                header[MetaKeys.ORIGINAL_CHANNEL_DIM] = (
                    float("nan") if arrays[-1].ndim == header[MetaKeys.SPATIAL_SHAPE].size else -1
                )
            else:
                header[MetaKeys.ORIGINAL_CHANNEL_DIM] = self.channel_dim

            _copy_compatible_dict(header, compatible_meta)

        out = _stack_images(arrays, compatible_meta)  # stack along new first axis if multiple
        return out, compatible_meta

    # ---- Helpers (paralleling ITKReader) ----
    def _get_meta_dict(self, img: sitk.Image) -> Dict[str, Any]:
        md: Dict[str, Any] = {}
        # Copy over non-ITK_ keys from SimpleITK dictionary (optional; ITKReader does this for ITK)
        # Most critical fields we set explicitly below.
        # Spacing (x,y,z) as numpy array:
        md["spacing"] = np.asarray(img.GetSpacing(), dtype=np.float64)
        # (origin/direction are embedded in the affine; not strictly required as separate keys)
        return md

    def _get_affine_ras(self, img: sitk.Image) -> np.ndarray:
        # Build LPS affine from SimpleITK header
        direction = np.asarray(img.GetDirection(), dtype=np.float64).reshape(3, 3)
        spacing   = np.asarray(img.GetSpacing(),  dtype=np.float64)  # (sx, sy, sz)
        origin    = np.asarray(img.GetOrigin(),   dtype=np.float64)  # (ox, oy, oz)

        A_lps = np.eye(4, dtype=np.float64)
        A_lps[:3, :3] = direction @ np.diag(spacing)
        A_lps[:3,  3] = origin

        # Convert LPS -> RAS (flip x, y)
        M = np.diag([-1.0, -1.0, 1.0, 1.0])  # homogeneous
        A_ras = M @ A_lps
        return A_ras

    def _get_spatial_shape(self, img: sitk.Image) -> np.ndarray:
        # SimpleITK size is (x, y, z) → return (H, W, D) = (y, x, z)
        x, y, z = img.GetSize()
        return np.asarray([y, x, z], dtype=np.int64)

    def _get_array_data(self, img: sitk.Image) -> np.ndarray:
        # SimpleITK: GetArrayFromImage gives (D, H, W) for single-component images.
        np_img = sitk.GetArrayFromImage(img)  # (D, H, W)
        # Return (H, W, D) to mirror ITKReader's spatial ordering
        return np.transpose(np_img, (1, 2, 0)).copy()