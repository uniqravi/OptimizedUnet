#https://github.com/tensorflow/models/tree/master/research/deeplab
import torch.nn as nn


"""
Squeeze and Extension (SE Block) - Channel Attention Mechanism

The two Conv3d network_building_block inside the self.excitation sequential network_building_block are not standard convolutions; they are Pointwise Convolutions. We know this because their kernel_size is 1.

    What a 1x1x1 Convolution Does: A convolution with a kernel size of 1 does not look at any spatial neighbors.
     Its only job is to look at all the channels at a single voxel location and compute a new set of channels.
     It is a tool for mixing and transforming channel information.
     It's mathematically equivalent to a fully connected (Linear) layer
     that is applied at every single voxel position.

    Their Role in the SE Block: In the SE block, these 1x1x1 convolutions
    form the "brain" of the attention mechanism.
    Their job is to take the summary vector (where each channel has been squeezed to a single value)
    and learn the complex relationships between the channels. They answer the question:
    "Given the overall activity of all channels, what is the importance of each individual channel?"
    For example, it might learn that "if the 'rough texture' channel is highly active,
    then the 'sharp edge' channel should also be considered very important."

TF filters ↔ PT out_channels
TF input channels inferred at build ↔ PT in_channels explicit
TF kernel_size=(kh,kw) ↔ PT same
TF strides=(sh,sw) ↔ PT stride=(sh,sw)
TF dilation_rate ↔ PT dilation
TF use_bias ↔ PT bias
TF activation='relu' in layer ↔ PT add nn.ReLU() after the conv (or inplace=True)
FOR MRI Image in_channels: int will be 1 , since each slice is gray style image
"""
class SqueezeExtensionBlock3D(nn.Module):
    def __init__(self, in_channels: int, reduction_ratio: int):
        super(SqueezeExtensionBlock3D, self).__init__()

        # Store parameters for FLOPs calculation
        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio
        self.squeezed_channels = max(1, in_channels // reduction_ratio)

        # Squeezes each channel to a single value
        self.squeeze = nn.AdaptiveAvgPool3d(1)

        self.excitation = nn.Sequential(
            # This is a Point wise Convolution. Its job is to MIX channels
            # to reduce dimensionality from in_channels -> squeezed_channels.
            nn.Conv3d(in_channels, self.squeezed_channels, kernel_size=1, padding=0),
            nn.PReLU(),
            # This is another Point wise Convolution. Its job is to MIX channels
            # to expand dimensionality from squeezed_channels -> in_channels.
            nn.Conv3d(self.squeezed_channels, in_channels, kernel_size=1, padding=0),
            nn.Sigmoid()
        )

    def forward(self, x):
        model_input = x
        x = self.squeeze(x)
        x = self.excitation(x)
        # The original input is multiplied by the learned channel weights
        return model_input * x

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for Squeeze-and-Excitation block.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. Squeeze (Global Average Pooling): C × D × H × W
               - Each channel averages D×H×W values
            2. First 1×1×1 Conv: C_in × C_squeezed × 1 × 1 × 1
               - Channel reduction
            3. Second 1×1×1 Conv: C_squeezed × C_in × 1 × 1 × 1
               - Channel expansion
            4. Element-wise multiplication: C × D × H × W
               - Scale input by attention weights

        Note: SE block operates on squeezed spatial dims (1×1×1),
              so the 1×1×1 convs have minimal spatial FLOPs.
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. Global Average Pooling (Squeeze)
        # For each channel, we sum D×H×W values and divide by D×H×W
        # Total operations: C × D × H × W (summation + division)
        squeeze_flops = c_in * d_in * h_in * w_in

        # 2. First 1×1×1 Conv (Reduction): in_channels → squeezed_channels
        # Output spatial dims after squeeze: 1×1×1
        # FLOPs: C_in × C_squeezed × D_out × H_out × W_out
        # Since D_out = H_out = W_out = 1 (after global pooling)
        reduction_flops = self.in_channels * self.squeezed_channels * 1 * 1 * 1

        # 3. Second 1×1×1 Conv (Expansion): squeezed_channels → in_channels
        # FLOPs: C_squeezed × C_in × D_out × H_out × W_out
        expansion_flops = self.squeezed_channels * self.in_channels * 1 * 1 * 1

        # 4. Element-wise multiplication (scale by attention)
        # Multiply each element of input by corresponding attention weight
        # FLOPs: C × D × H × W
        scale_flops = c_in * d_in * h_in * w_in

        total_flops = squeeze_flops + reduction_flops + expansion_flops + scale_flops

        return total_flops





