"""
Network building blocks for OptimizedUnet.

This module contains reusable building blocks for constructing neural network architectures,
including convolution layers, attention mechanisms, and specialized blocks.
"""

# Loss functions - TODO: implement these modules
# from model.network_building_block.dice_loss import (
#     DiceLoss,
#     GeneralizedDiceLoss,
# )
#
# from model.network_building_block.hybrid_loss import (
#     HybridLoss,
#     FocalDiceLoss,
#     TverskyLoss,
# )

# Convolution blocks
from model.network_building_block.normal_conv import StandardConv3DBlock
from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D
from model.network_building_block.dw_sep_conv_transpose import DepthWiseSeparableConvTranspose3D

# Attention mechanisms
from model.network_building_block.se_net import SqueezeExtensionBlock3D
from model.network_building_block.channel_depth_attention import ChannelDepthWiseSEBlock3D

# Specialized blocks
from model.network_building_block.gelan_net import (
    GLENBlock3D,
    SPPModule3D,
)

__all__ = [
    # Loss functions - TODO
    # "DiceLoss",
    # "GeneralizedDiceLoss",
    # "HybridLoss",
    # "FocalDiceLoss",
    # "TverskyLoss",
    # Convolution blocks
    "StandardConv3DBlock",
    "DepthWiseSeparableConv3D",
    "DepthWiseSeparableConvTranspose3D",
    # Attention mechanisms
    "SqueezeExtensionBlock3D",
    "ChannelDepthWiseSEBlock3D",
    # Specialized blocks
    "GLENBlock3D",
    "SPPModule3D",
]
