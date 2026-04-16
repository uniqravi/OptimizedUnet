"""
Print detailed model.summary(verbose=True) output for all U-Net variants.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from model.nas_discovered_unet import NASDiscoveredUNet
from model.se_unet import SEUNet
from model.gelan_unet import GELANUNet
from model.channel_depth_unet import ChannelDepthUNet


def main():
    # Configuration
    in_channels = 1
    num_classes = 2
    encoder_channels = [64, 128, 256, 512]

    print("\n" + "="*100)
    print(f"{'MODEL SUMMARIES WITH PATCH SIZE (64, 128, 192) AND ENCODER CHANNELS [64, 128, 256, 512]':^100}")
    print("="*100)

    # 1. NAS-Discovered U-Net
    print("\n\n")
    print("="*100)
    print(f"{'1. NAS-DISCOVERED U-NET':^100}")
    print("="*100)

    nas_model = NASDiscoveredUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        norm_type="batch",
    )
    nas_model.summary(verbose=True)

    # 2. SE U-Net
    print("\n\n")
    print("="*100)
    print(f"{'2. SE U-NET':^100}")
    print("="*100)

    se_model = SEUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        reduction_ratio=8,
        norm_type="batch",
    )
    se_model.summary(verbose=True)

    # 3. GELAN U-Net
    print("\n\n")
    print("="*100)
    print(f"{'3. GELAN U-NET':^100}")
    print("="*100)

    gelan_model = GELANUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        split_ratio=0.5,
        norm_type="batch",
    )
    gelan_model.summary(verbose=True)

    # 4. ChannelDepth U-Net
    print("\n\n")
    print("="*100)
    print(f"{'4. CHANNEL-DEPTH U-NET':^100}")
    print("="*100)

    channel_depth_model = ChannelDepthUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        reduction_ratio=8,
        depth_kernel=3,
        norm_type="batch",
    )
    channel_depth_model.summary(verbose=True)

    print("\n" + "="*100)
    print("DONE")
    print("="*100)


if __name__ == "__main__":
    main()
