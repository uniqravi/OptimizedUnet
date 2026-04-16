"""
NAS Trainer V2: Uses NasSearchSuperUnetV2 (simplified search space).

Inherits from NASTrainer and only overrides the model building method
to use V2 architecture instead of V1.

Changes in V2:
- Fixed depthwise separable upsampling (not searched)
- Only fusion blocks are MixedOps
- 7 total MixedOps (vs 10 in V1)
- 27x smaller search space for reduced overfitting
"""

import torch.nn as nn

from model.nas.nas_super_unet_v2 import NasSearchSuperUnetV2
from nas_training.trainer import NASTrainer


class NASTrainerV2(NASTrainer):
    """
    NAS Trainer using V2 architecture (simplified search space).

    All training logic is inherited from NASTrainer. Only the model
    architecture is different.

    Benefits over V1:
    - 30% fewer architecture parameters (21 vs 30 alphas)
    - 27x smaller search space (2,187 vs 59,049 architectures)
    - Fixed efficient upsampling (depthwise separable)
    - Less overfitting on limited validation data
    - Faster architecture convergence
    """

    def _build_model(self) -> nn.Module:
        """Build NAS supernet V2 (simplified search space)."""
        print("  Using NasSearchSuperUnetV2 (simplified search space)")
        print("    - Decoder upsampling: Fixed DepthwiseSeparableTransposeConv3d")
        print("    - Decoder fusion: MixedOp (searched)")
        print("    - Total MixedOps: 7 (vs 10 in V1)")

        model = NasSearchSuperUnetV2(
            in_channels=self.config.in_channels,
            num_classes=self.config.num_classes,
            encoder_channels=self.config.encoder_channels,
            stem_stride=(1, 2, 2),
            stem_kernel_size=(1, 3, 3),
        )
        model = model.to(self.device)

        # Print V2 summary
        summary = model.summary(verbose=False)
        print(f"    - Total MixedOps: {summary['total_mixed_ops']}")
        print(f"    - Architecture params: {summary['arch_params']}")

        return model
