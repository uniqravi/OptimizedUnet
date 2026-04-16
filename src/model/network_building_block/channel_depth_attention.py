import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelDepthWiseSEBlock3D(nn.Module):
    """
    Channel-Depth attention gate for 3D tensors.

    Purpose: Answers "what and where to look in 3D slices"

    This module combines channel attention with depth-wise spatial attention.
    Unlike standard SE blocks that only attend to channels, this block also
    attends to depth information, making it particularly useful for 3D medical
    imaging where depth context is crucial.

    Input/Output: (B, C, D, H, W)

    Architecture:
        1) Squeeze H,W → (B, C, D, 1, 1) via adaptive pooling
        2) C-mixing: 1×1×1 conv (C → C/r) for channel reduction
        3) D-mixing: Depthwise 1D conv along D axis (kernel (kD,1,1), groups=C/r)
        4) C-expand: 1×1×1 conv (C/r → C) for channel expansion
        5) Sigmoid gate and element-wise multiplication

    Args:
        ch (int): Input channels C
        r (int): Channel reduction ratio (e.g., 8 or 16). Default: 16
        kd (int): Depth kernel size for axial mixing (must be odd: 3/5/7). Default: 3

    Key Features:
        - Combines channel and depth attention
        - Efficient parameter usage through reduction ratio
        - Depthwise convolution along D axis for spatial awareness
        - PReLU activation for learnable non-linearity
    """

    def __init__(self, ch: int, r: int = 16, kd: int = 3):
        super().__init__()
        assert kd % 2 == 1, "kd should be odd to keep depth length"

        # Store parameters for FLOPs calculation
        self.ch = ch
        self.r = r
        self.kd = kd
        self.ch_red = max(1, ch // r)

        # 1) C-mixing: linear across channels (no spatial mixing)
        self.c_reduce = nn.Conv3d(ch, self.ch_red, kernel_size=1, bias=True)

        # 2) D-mixing: depthwise conv along D only, done as a 3D conv with kernel (kD,1,1)
        #    groups = ch_red to keep each reduced channel independent (depthwise)
        self.d_mix = nn.Conv3d(
            self.ch_red, self.ch_red,
            kernel_size=(kd, 1, 1),
            padding=(kd // 2, 0, 0),
            groups=self.ch_red,  # depthwise per reduced channel
            bias=True
        )

        # 3) C-expand: project back to C
        self.c_expand = nn.Conv3d(self.ch_red, ch, kernel_size=1, bias=True)

        # a tiny nonlinear helps
        self.act = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape

        # SQUEEZE (H,W) → (B, C, D, 1, 1)
        s = F.adaptive_avg_pool3d(x, output_size=(D, 1, 1))

        # EXCITE over [C, D]
        s = self.c_reduce(s)     # (B, C/r, D, 1, 1) : mix channels
        s = self.act(s)
        s = self.d_mix(s)        # (B, C/r, D, 1, 1) : mix depth per reduced channel
        s = self.act(s)
        s = self.c_expand(s)     # (B, C,   D, 1, 1) : back to C

        g = torch.sigmoid(s)     # gate in [0,1], shape matches (B,C,D,1,1)
        return x * g             # broadcast over H,W and multiply

    def calculate_flops(self, input_shape):
        """
        Calculate FLOPs for ChannelDepthWiseSEBlock3D.

        Args:
            input_shape (tuple): Input tensor shape (B, C, D, H, W)

        Returns:
            int: Total FLOPs for this layer

        FLOPs breakdown:
            1. Squeeze (adaptive avg pool on H,W): C × D × H × W
            2. C-reduce (1×1×1 conv): C × C_red × D × 1 × 1
            3. D-mix (depthwise conv along D): kD × C_red × D × 1 × 1
            4. C-expand (1×1×1 conv): C_red × C × D × 1 × 1
            5. Element-wise scaling: C × D × H × W

        Note: This block attends to both channels and depth,
              making it more powerful than standard SE blocks for 3D data.
        """
        batch, c_in, d_in, h_in, w_in = input_shape

        # 1. Squeeze (adaptive avg pool on H,W dimensions)
        # For each of C channels and D depth slices, average over H×W
        # Operations: C × D × H × W (sum + division)
        squeeze_flops = c_in * d_in * h_in * w_in

        # After squeeze, shape is (B, C, D, 1, 1)

        # 2. C-reduce: 1×1×1 conv (C → C/r)
        # Output spatial dims: D × 1 × 1
        # FLOPs: K³ × C_in × C_out × D_out × H_out × W_out
        c_reduce_flops = 1 * 1 * 1 * self.ch * self.ch_red * d_in * 1 * 1

        # 3. D-mix: Depthwise conv along D axis with kernel (kD, 1, 1)
        # Groups = C_red (each reduced channel processed independently)
        # FLOPs per group: kD × 1 × 1 × D × 1 × 1
        # Total: kD × C_red × D × 1 × 1
        d_mix_flops = self.kd * 1 * 1 * self.ch_red * d_in * 1 * 1

        # 4. C-expand: 1×1×1 conv (C/r → C)
        # FLOPs: K³ × C_in × C_out × D_out × H_out × W_out
        c_expand_flops = 1 * 1 * 1 * self.ch_red * self.ch * d_in * 1 * 1

        # 5. Element-wise scaling (multiply input by gate)
        # Multiply each element: C × D × H × W
        scale_flops = c_in * d_in * h_in * w_in

        total_flops = (
            squeeze_flops +
            c_reduce_flops +
            d_mix_flops +
            c_expand_flops +
            scale_flops
        )

        return total_flops
