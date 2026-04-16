from abc import ABC, abstractmethod
from typing import List

import numpy as np


class BaseImageReader(ABC):

    @abstractmethod
    def read_image(self,image_loc:List[str]):
        pass

    @abstractmethod
    def read_label_img(self, img_locs: List[str]):
        pass

