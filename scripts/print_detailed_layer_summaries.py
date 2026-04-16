"""
Print detailed layer-by-layer summaries (Keras-style) for all U-Net variants.

Uses torchinfo to show:
- Layer names and types
- Output shapes
- Number of parameters
- Kernel sizes
- MACs (Multiply-Accumulate operations)
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from torchinfo import summary
from model.nas_discovered_unet import NASDiscoveredUNet
from model.se_unet import SEUNet
from model.gelan_unet import GELANUNet
from model.channel_depth_unet import ChannelDepthUNet


def print_detailed_summary(model, model_name, input_size, batch_size=2, depth=4):
    """
    Print detailed layer-by-layer summary.

    Args:
        model: PyTorch model
        model_name: Name for display
        input_size: Input tensor size (C, D, H, W)
        batch_size: Batch size
        depth: How deep to show nested layers (4 = show 4 levels)
    """
    print("\n" + "="*120)
    print(f"{model_name:^120}")
    print("="*120)

    summary(
        model,
        input_size=(batch_size, *input_size),
        col_names=[
            "input_size",
            "output_size",
            "num_params",
            "kernel_size",
            "mult_adds"
        ],
        col_width=20,
        depth=depth,
        row_settings=["var_names"],
        verbose=1,
    )

    print("="*120)


def main():
    # Configuration
    in_channels = 1
    num_classes = 2
    encoder_channels = [64, 128, 256, 512]
    patch_size = (64, 128, 192)  # (D, H, W)
    batch_size = 2

    input_size = (in_channels, *patch_size)

    print("\n" + "="*120)
    print(f"{'KERAS-STYLE LAYER-BY-LAYER SUMMARIES':^120}")
    print("="*120)
    print(f"\nConfiguration:")
    print(f"  Input size (C,D,H,W): {input_size}")
    print(f"  Batch size:           {batch_size}")
    print(f"  Encoder channels:     {encoder_channels}")
    print(f"  Number of classes:    {num_classes}")

    # 1. NAS-Discovered U-Net
    print("\n\n")
    nas_model = NASDiscoveredUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        norm_type="batch",
    )
    print_detailed_summary(
        nas_model,
        "1. NAS-DISCOVERED U-NET (Mixed: GELAN + SE + ChannelDepth)",
        input_size,
        batch_size,
        depth=3  # Show 3 levels deep
    )

    # 2. SE U-Net
    print("\n\n")
    se_model = SEUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        reduction_ratio=8,
        norm_type="batch",
    )
    print_detailed_summary(
        se_model,
        "2. SE U-NET (All Squeeze-Excitation blocks)",
        input_size,
        batch_size,
        depth=3
    )

    # 3. GELAN U-Net
    print("\n\n")
    gelan_model = GELANUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        split_ratio=0.5,
        norm_type="batch",
    )
    print_detailed_summary(
        gelan_model,
        "3. GELAN U-NET (All GELAN blocks with CSP + SPP)",
        input_size,
        batch_size,
        depth=3
    )

    # 4. ChannelDepth U-Net
    print("\n\n")
    channel_depth_model = ChannelDepthUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        reduction_ratio=8,
        depth_kernel=3,
        norm_type="batch",
    )
    print_detailed_summary(
        channel_depth_model,
        "4. CHANNEL-DEPTH U-NET (All ChannelDepthWise attention)",
        input_size,
        batch_size,
        depth=3
    )

    print("\n" + "="*120)
    print(f"{'SUMMARY COMPLETE':^120}")
    print("="*120)
    print("\nColumn Descriptions:")
    print("  - Layer (type):     Name and type of the layer")
    print("  - Input Size:       Input tensor shape to this layer")
    print("  - Output Size:      Output tensor shape from this layer")
    print("  - Param #:          Number of parameters in this layer")
    print("  - Kernel Size:      Convolution kernel size (if applicable)")
    print("  - Mult-Adds:        Multiply-accumulate operations (MACs)")
    print("="*120)


if __name__ == "__main__":
    main()
