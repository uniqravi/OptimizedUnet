import torch.nn as nn
import torch

from model.network_building_block.normal_conv import StandardConv3DBlock


class SPPModule3D(nn.Module):
    """
    A 3D Spatial Pyramid Pooling module.

    This module captures multi-scale spatial information by applying
    parallel max pooling operations with different kernel sizes.

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        pool_kernels (tuple): Tuple of kernel sizes for max pooling. Default: (5, 9, 13)

    Architecture:
        1. 1×1×1 conv to reduce channels (in_ch → hidden_ch = in_ch // 2)
        2. Parallel max pooling with different scales
        3. Concatenate pooled features
        4. 1×1×1 conv to fuse (hidden_ch * (num_pools + 1) → out_ch)
    """

    def __init__(self, in_channels, out_channels, pool_kernels=(5, 9, 13)):
        super().__init__()

        # Store parameters for FLOPs calculation
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.pool_kernels = pool_kernels

        # A 1x1x1 convolution to reduce the channel dimension before pooling
        hidden_channels = in_channels // 2
        self.hidden_channels = hidden_channels
        self.conv1 = StandardConv3DBlock(in_channels, hidden_channels, kernel_size=1, padding=0)

        # The parallel MaxPool3d layers. Each has a different kernel size to capture different scales.
        # The padding is set to `k // 2` to keep the spatial dimensions the same.
        self.pools = nn.ModuleList([
            nn.MaxPool3d(kernel_size=k, stride=1, padding=k // 2) for k in pool_kernels
        ])

        # A final 1x1x1 convolution to fuse the concatenated features
        # The total number of channels will be hidden_channels * (number of pools + 1 for the original)
        self.conv2 = StandardConv3DBlock(hidden_channels * (len(pool_kernels) + 1), out_channels, kernel_size=1, padding=0)

    def forward(self, x):
        # First, pass through the initial convolution
        x1 = self.conv1(x)

        # Get the outputs from all parallel pooling layers and concatenate them with the original
        y = [x1]
        y.extend([pool(x1) for pool in self.pools])

        # Concatenate along the channel dimension and fuse with the final convolution
        return self.conv2(torch.cat(y, dim=1))

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for SPP module.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. First 1×1×1 conv: C_in × hidden_ch × D × H × W
            2. Max pooling: K³ × hidden_ch × D × H × W (per pool, num_pools times)
            3. Second 1×1×1 conv: concat_ch × C_out × D × H × W
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. First 1×1×1 conv (reduction)
        conv1_flops = self.conv1.calculate_flops(input_shape)

        # After conv1, shape is (B, hidden_ch, D, H, W)
        hidden_shape = (batch, self.hidden_channels, d_in, h_in, w_in)

        # 2. Max pooling operations
        # Each max pooling: K³ operations per output element
        # Output shape is same as input (stride=1, same padding)
        pooling_flops = 0
        for k in self.pool_kernels:
            # For each pool: K³ × hidden_ch × D × H × W comparisons
            pooling_flops += k ** 3 * self.hidden_channels * d_in * h_in * w_in

        # 3. Second 1×1×1 conv (fusion)
        # Input channels = hidden_ch * (num_pools + 1)
        concat_channels = self.hidden_channels * (len(self.pool_kernels) + 1)
        conv2_input_shape = (batch, concat_channels, d_in, h_in, w_in)
        conv2_flops = self.conv2.calculate_flops(conv2_input_shape)

        total_flops = conv1_flops + pooling_flops + conv2_flops

        return total_flops


class GLENBlock3D(nn.Module):
    """
    A G-ELAN-style block that combines the Cross Stage Partial (CSP) design + ELAN
    with a Spatial Pyramid Pooling (SPP) module.

    This block follows YOLOv9 GELAN design principles:
    - CSP split for efficient gradient flow
    - Express lane (shortcut path)
    - Processing lane with SPP for multi-scale features
    - Feature fusion with transition layer

    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        split_ratio (float): Ratio for CSP split. Default: 0.5

    Architecture:
        Input → Split → [Path1: 1×1 conv (express)] → Concat → Transition → Output
                     └→ [Path2: 1×1 conv → SPP] ────┘
    """

    def __init__(self, in_channels, out_channels, split_ratio=0.5):
        super().__init__()

        # Store parameters for FLOPs calculation
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.split_ratio = split_ratio

        # Calculate channels for the two paths
        self.part2_channels = int(in_channels * split_ratio)
        self.part1_channels = in_channels - self.part2_channels

        # --- Path 1: The Shortcut Path (Express Lane) ---
        self.part1_conv = nn.Conv3d(self.part1_channels, self.part1_channels, kernel_size=1, bias=False)

        # --- Path 2: The Processing Path (Local Lane) ---
        # This path first reduces channels with a 1x1 conv, then applies the SPP module.
        self.part2_pre_conv = StandardConv3DBlock(self.part2_channels, self.part2_channels, kernel_size=1, padding=0)
        self.spp_module = SPPModule3D(self.part2_channels, self.part2_channels)

        # --- Merging and Transition ---
        self.transition = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.PReLU()
        )

    def forward(self, x):
        # 1. Split the input
        part1, part2 = torch.split(x, [self.part1_channels, self.part2_channels], dim=1)

        # 2. Process each path
        part1_out = self.part1_conv(part1)
        part2_out = self.part2_pre_conv(part2)
        part2_out = self.spp_module(part2_out)

        # 3. Concatenate the outputs
        merged_x = torch.cat([part1_out, part2_out], dim=1)

        # 4. Fuse with the transition layer
        return self.transition(merged_x)

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for GLENBlock3D.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. Path1 (express): 1×1 conv on part1_channels
            2. Path2 (process): 1×1 conv + SPP module on part2_channels
            3. Transition: 1×1 conv on concatenated features
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. Path 1: 1×1 conv (express lane)
        # Input: (B, part1_ch, D, H, W), Output: (B, part1_ch, D, H, W)
        path1_flops = (
            1 * 1 * 1 *  # kernel size
            self.part1_channels * self.part1_channels *  # in_ch * out_ch
            d_in * h_in * w_in  # spatial dimensions
        )

        # 2. Path 2: Pre-conv + SPP module
        # 2a. Pre-conv: 1×1 conv
        part2_input_shape = (batch, self.part2_channels, d_in, h_in, w_in)
        path2_pre_conv_flops = self.part2_pre_conv.calculate_flops(part2_input_shape)

        # 2b. SPP module
        spp_flops = self.spp_module.calculate_flops(part2_input_shape)

        path2_flops = path2_pre_conv_flops + spp_flops

        # 3. Transition layer: 1×1 conv
        # Input channels = in_channels (after concat), Output channels = out_channels
        transition_flops = (
            1 * 1 * 1 *  # kernel size
            self.in_channels * self.out_channels *  # in_ch * out_ch
            d_in * h_in * w_in  # spatial dimensions
        )

        total_flops = path1_flops + path2_flops + transition_flops

        return total_flops

#TODO need to check
class ELAN(nn.Module):
    """""
      Combine CSPNet 
    """""

    def __init__(self,
                 n_in,  # Input channels
                 n_stage,  # Channels in stage
                 n_out,  # Output channels
                 n_layers_per_block=2,  # number of layers per block,
                 n_stages_to_combine=2  # number of stages before aggregating
                 ):
        super(ELAN, self).__init__()

        # CSP Layers
        self.base_layer = nn.Sequential(
            StandardConv3DBlock(n_in,
                      2 * n_in,
                      kernel_size=3,

                      padding=1,

                      ),
            StandardConv3DBlock(2 * n_in,
                      n_in,
                      kernel_size=1,

                      padding=0,

                      ),
        )

        # VoVNet layers
        n_input = n_in // 2
        self.stage_layers = []

        for _ in range(n_stages_to_combine):
            block_layers = []
            for _ in range(n_layers_per_block):
                block_layers.append(StandardConv3DBlock(n_input,
                                              n_stage,
                                              kernel_size=3,
                                              padding=1,
                                              )
                                    )
                n_input = n_stage

            # Collect feature after every stage
            block_layers = nn.Sequential(*block_layers)
            self.stage_layers.append(block_layers)

        self.stage_layers = nn.Sequential(*self.stage_layers)

        # Feature Aggregation
        n_input = n_in + n_in // 2 + (n_stages_to_combine * n_stage)

        self.feat_aggregation = StandardConv3DBlock(n_input,
                                          n_out,
                                          kernel_size=1,
                                          padding=0
                                          )

    def forward(self, x):

        output = [x]

        # Base layer
        x = self.base_layer(x)

        # Partition in 2 parts
        x1, x2 = x.chunk(2, dim=1)
        output.append(x1)

        for layer in self.stage_layers:
            x2 = layer(x2)
            output.append(x2)

        # Concat and Aggregate
        x = torch.cat(output, dim=1)
        x = self.feat_aggregation(x)

        return x