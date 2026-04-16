import numpy as np
from typing import Tuple, List

from ioimage.base_image_reader import BaseImageReader
import SimpleITK as sitk


class MahKindImageReader(BaseImageReader):

    def read_image(self,img_locs:List[str])->Tuple[np.ndarray,dict]:
        metaInfo = dict()
        images_arrays = []
        for img_path in img_locs:
            img = sitk.ReadImage(img_path, sitk.sitkFloat32)  # intensities
            np_img = sitk.GetArrayFromImage(img)
            if np_img.ndim == 2:
                #
                np_img = np_img[None, None]
                #max_spacing = max(spacings[-1])
                #spacings_for_nnunet.append((max_spacing * 999, *list(spacings[-1])[::-1]))
            elif np_img.ndim == 3:
                # 3d, as in original nnunet
                np_img = np_img[None]
            images_arrays.append(np_img)
        return np.vstack(images_arrays, dtype=np.float32, casting='unsafe'), metaInfo

    def read_label_img(self, img_locs:List[str])->np.ndarray:
        images_arrays = []
        for img_path in img_locs:
            img = sitk.ReadImage(img_path, sitk.sitkUInt8)
            np_img = sitk.GetArrayFromImage(img)
            if np_img.ndim == 2:
                # 2d
                np_img = np_img[None, None]
                #max_spacing = max(spacings[-1])
                #spacings_for_nnunet.append((max_spacing * 999, *list(spacings[-1])[::-1]))
            elif np_img.ndim == 3:
                # 3d, as in original nnunet
                np_img = np_img[None]
            images_arrays.append(np_img)
        return np.vstack(images_arrays)






