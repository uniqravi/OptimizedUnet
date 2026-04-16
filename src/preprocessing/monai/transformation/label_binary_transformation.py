from monai.transforms import MapTransform
import numpy as np


class BinarizeLabeld(MapTransform):
    """
    Turn a multi-class label into binary (foreground==1 else 0).
    If your labels are already {0,1} you can skip this.
    """

    def __init__(self, keys=("label",), foreground_values=(1,)):
        super().__init__(keys)
        self.foreground_values = set(int(v) for v in foreground_values)

    def __call__(self, data):
        d = dict(data)
        for k in self.keys:
            lab = d[k]
            mask = np.isin(lab, list(self.foreground_values)).astype(np.uint8)
            d[k] = mask
        return d