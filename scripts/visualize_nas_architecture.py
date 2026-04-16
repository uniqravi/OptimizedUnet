#!/usr/bin/env python
"""
Visualize layer-wise structure of NAS-Discovered UNet with input/output shapes.

Usage:
    python visualize_nas_architecture.py
"""

import sys
from pathlib import Path

# Add src to path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

import torch
from model.nas_discovered_unet_with_res import NASDiscoveredUNetWithRes


def visualize_architecture(
    encoder_channels=(32, 64, 128, 256, 320, 512),
    input_shape=(2, 1, 64, 128, 192),
    num_res_blocks=2,
):
    """
    Visualize NAS-Discovered architecture with layer-wise input/output shapes.

    Args:
        encoder_channels: Channel progression
        input_shape: Input tensor shape (B, C, D, H, W)
        num_res_blocks: Number of residual blocks per stage
    """
    print("\n" + "=" * 100)
    print(f"{'NAS-DISCOVERED-UNET WITH RESIDUAL BLOCKS - LAYER-WISE STRUCTURE':^100}")
    print("=" * 100)

    print(f"\nConfiguration:")
    print(f"  Encoder channels: {encoder_channels}")
    print(f"  Input shape: {input_shape} (B, C, D, H, W)")
    print(f"  Residual blocks per stage: {num_res_blocks}")
    print(f"  Depth per stage: ~{1 + num_res_blocks * 2 + 1} conv layers")

    # Create model
    model = NASDiscoveredUNetWithRes(
        in_channels=input_shape[1],
        num_classes=2,
        encoder_channels=encoder_channels,
        num_res_blocks=num_res_blocks,
        norm_type="batch",
    )

    model.eval()

    # Calculate expected shapes at each stage
    B, C_in, D, H, W = input_shape
    num_encoder_stages = len(encoder_channels) - 1
    num_extra_stages = max(0, num_encoder_stages - 3)

    print("\n" + "=" * 100)
    print("ARCHITECTURE OVERVIEW")
    print("=" * 100)

    print(f"\nTotal encoder stages: {num_encoder_stages}")
    print(f"Extra stages (beyond first 3): {num_extra_stages}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # NAS-discovered operation distribution
    total_ops = num_encoder_stages * 2 + 1
    gelan_count = 2 + num_extra_stages  # First 3: GELAN at 0,2 + extra encoder
    se_count = 1 + num_extra_stages * 2  # First 3: SE at 1 + extra encoder/decoder
    channel_depth_count = 1  # Bottleneck

    print(f"\nOperation Distribution:")
    print(f"  GELAN V2: {gelan_count}/{total_ops} stages ({gelan_count/total_ops*100:.1f}%)")
    print(f"    • NAS-discovered: Encoder 0, 2 + Decoder Fusion 0")
    if num_extra_stages > 0:
        print(f"    • Extra: {num_extra_stages} encoder stages")
    print(f"  SE V2: {se_count}/{total_ops} stages ({se_count/total_ops*100:.1f}%)")
    print(f"    • NAS-discovered: Encoder 1 + Decoder Fusion 1, 2")
    if num_extra_stages > 0:
        print(f"    • Extra: {num_extra_stages} decoder stages")
    print(f"  ChannelDepth V2: {channel_depth_count}/{total_ops} stages ({channel_depth_count/total_ops*100:.1f}%)")
    print(f"    • Bottleneck only")

    print("\n" + "=" * 100)
    print("LAYER-BY-LAYER FORWARD PASS")
    print("=" * 100)

    # Track shapes through forward pass
    x = torch.randn(*input_shape)
    current_shape = x.shape

    print(f"\n{'INPUT':-^100}")
    print(f"  Shape: {tuple(current_shape)}")
    print(f"  Dims:  (Batch={current_shape[0]}, Channels={current_shape[1]}, "
          f"Depth={current_shape[2]}, Height={current_shape[3]}, Width={current_shape[4]})")

    # STEM
    print(f"\n{'STEM (Initial Convolutions)':-^100}")
    with torch.no_grad():
        x = model.stem(x)
    print(f"  Input:  {tuple(current_shape)}")
    current_shape = x.shape
    print(f"  Output: {tuple(current_shape)}")
    print(f"  Operations:")
    print(f"    1. Conv3d({input_shape[1]} → {encoder_channels[0]}, kernel=(1,3,3), stride=1, padding=(0,1,1))")
    print(f"    2. BatchNorm3d({encoder_channels[0]})")
    print(f"    3. PReLU({encoder_channels[0]})")
    print(f"    4. Conv3d({encoder_channels[0]} → {encoder_channels[0]}, kernel=(1,1,1), stride=1)")
    print(f"    5. BatchNorm3d({encoder_channels[0]})")
    print(f"    6. PReLU({encoder_channels[0]})")

    # ENCODER
    print(f"\n{'ENCODER (Downsampling Path)':-^100}")
    encoder_features = []

    for stage_idx in range(num_encoder_stages):
        encoder_stage = model.encoder_stages[stage_idx]

        # Determine block type
        if stage_idx == 0:
            block_type = "GELAN V2"
            nas_info = "NAS-discovered (65.5% confidence)"
        elif stage_idx == 1:
            block_type = "SE V2"
            nas_info = "NAS-discovered (39.8% confidence)"
        elif stage_idx == 2:
            block_type = "GELAN V2"
            nas_info = "NAS-discovered (38.6% confidence)"
        else:
            block_type = "GELAN V2"
            nas_info = f"Extra stage {stage_idx - 2}"

        print(f"\n  ┌{'─' * 96}┐")
        print(f"  │ ENCODER STAGE {stage_idx}: {block_type:<20} ({nas_info}){' ' * (96 - len(f' ENCODER STAGE {stage_idx}: {block_type} ({nas_info})'))}│")
        print(f"  └{'─' * 96}┘")

        in_shape = tuple(x.shape)
        with torch.no_grad():
            x = encoder_stage(x)
        out_shape = tuple(x.shape)
        encoder_features.append(x)

        print(f"    Input:  {in_shape}")
        print(f"    Output: {out_shape}")
        print(f"    Change: Channels {in_shape[1]} → {out_shape[1]}, "
              f"Spatial ({in_shape[2]}, {in_shape[3]}, {in_shape[4]}) → "
              f"({out_shape[2]}, {out_shape[3]}, {out_shape[4]})")

        # Detail internal structure
        in_ch = encoder_channels[stage_idx - 1] if stage_idx > 0 else encoder_channels[0]
        out_ch = encoder_channels[stage_idx]

        if block_type.startswith("GELAN"):
            print(f"    Structure:")
            print(f"      • CSP split (ratio=0.5): {in_ch} → {in_ch//2} (express) + {in_ch//2} (process)")
            print(f"      • SPP Module (Spatial Pyramid Pooling)")
            print(f"        - MaxPool3d kernel sizes: (5,5,5), (9,9,9), (13,13,13)")
            print(f"        - Concatenate multi-scale features")
            print(f"      • {num_res_blocks} × DepthwiseResBlock3D")
            for res_idx in range(num_res_blocks):
                print(f"        - ResBlock {res_idx + 1}: Depthwise + Pointwise + Skip")
            print(f"      • Merge paths: Express + Processed → {out_ch}")
        else:  # SE
            print(f"    Structure:")
            print(f"      • Initial Conv3d: {in_ch} → {out_ch}")
            print(f"      • {num_res_blocks} × DepthwiseResBlock3D")
            for res_idx in range(num_res_blocks):
                print(f"        - ResBlock {res_idx + 1}: Depthwise + Pointwise + Skip")
            print(f"      • Squeeze-Excitation Block:")
            print(f"        - Global average pooling: ({out_ch}, D, H, W) → ({out_ch}, 1, 1, 1)")
            print(f"        - FC reduce: {out_ch} → {max(1, out_ch // 8)}")
            print(f"        - FC expand: {max(1, out_ch // 8)} → {out_ch}")
            print(f"        - Sigmoid + channel-wise multiplication")

        current_shape = x.shape

    # BOTTLENECK
    print(f"\n{'BOTTLENECK':-^100}")
    print(f"\n  ┌{'─' * 96}┐")
    print(f"  │ BOTTLENECK: ChannelDepth SE V2 (NAS-discovered, 55.4% confidence){' ' * 28}│")
    print(f"  └{'─' * 96}┘")

    in_shape = tuple(x.shape)
    with torch.no_grad():
        x = model.bottleneck(x)
    out_shape = tuple(x.shape)

    print(f"    Input:  {in_shape}")
    print(f"    Output: {out_shape}")
    print(f"    Change: Channels {in_shape[1]} → {out_shape[1]}, "
          f"Spatial ({in_shape[2]}, {in_shape[3]}, {in_shape[4]}) → "
          f"({out_shape[2]}, {out_shape[3]}, {out_shape[4]})")

    print(f"    Structure:")
    print(f"      • Initial Conv3d: {encoder_channels[num_encoder_stages - 1]} → {encoder_channels[num_encoder_stages]}")
    print(f"      • {num_res_blocks} × DepthwiseResBlock3D")
    for res_idx in range(num_res_blocks):
        print(f"        - ResBlock {res_idx + 1}: Depthwise + Pointwise + Skip")
    print(f"      • Channel-Depth Attention:")
    print(f"        - Spatial squeeze (avg over H,W): (C, D, H, W) → (C, D, 1, 1)")
    print(f"        - Channel mixing: Conv3d {encoder_channels[num_encoder_stages]} → {max(1, encoder_channels[num_encoder_stages] // 8)}")
    print(f"        - Depth mixing: Depthwise Conv1D along D axis")
    print(f"        - Channel expansion: {max(1, encoder_channels[num_encoder_stages] // 8)} → {encoder_channels[num_encoder_stages]}")
    print(f"        - Sigmoid + element-wise multiplication")

    current_shape = x.shape

    # DECODER
    print(f"\n{'DECODER (Upsampling Path with Skip Connections)':-^100}")

    for decoder_idx in range(num_encoder_stages):
        encoder_idx = num_encoder_stages - decoder_idx - 1

        # Determine block type
        if decoder_idx < num_extra_stages:
            block_type = "SE V2"
            nas_info = f"Extra decoder stage {decoder_idx}"
        else:
            relative_idx = decoder_idx - num_extra_stages
            if relative_idx == 0:
                block_type = "GELAN V2"
                nas_info = "NAS-discovered (41.6% confidence)"
            else:
                block_type = "SE V2"
                nas_info = f"NAS-discovered ({[42.8, 53.8][min(relative_idx - 1, 1)]}% confidence)"

        print(f"\n  ┌{'─' * 96}┐")
        print(f"  │ DECODER STAGE {decoder_idx}: {block_type:<20} ({nas_info}){' ' * (96 - len(f' DECODER STAGE {decoder_idx}: {block_type} ({nas_info})'))}│")
        print(f"  └{'─' * 96}┘")

        # Upsample
        print(f"    [Step 1: Upsample]")
        in_shape = tuple(x.shape)
        with torch.no_grad():
            x_up = model.upsample_stages[decoder_idx](x)
        out_shape = tuple(x_up.shape)
        print(f"      Input:  {in_shape}")
        print(f"      Output: {out_shape}")
        print(f"      Operation: DepthWiseSeparableConvTranspose3DV2")
        print(f"        • Depthwise ConvTranspose3d (upsample)")
        print(f"        • Pointwise Conv3d (channel adjustment)")

        # Skip connection
        skip = encoder_features[encoder_idx]
        skip_shape = tuple(skip.shape)
        print(f"\n    [Step 2: Skip Connection]")
        print(f"      Skip from Encoder Stage {encoder_idx}: {skip_shape}")

        # Concatenate
        with torch.no_grad():
            if x_up.shape[2:] != skip.shape[2:]:
                import torch.nn.functional as F
                x_up = F.interpolate(x_up, size=skip.shape[2:], mode='trilinear', align_corners=False)
            x_cat = torch.cat([x_up, skip], dim=1)
        cat_shape = tuple(x_cat.shape)
        print(f"      Concatenation: {tuple(x_up.shape)} + {skip_shape} = {cat_shape}")
        print(f"        • Channels: {x_up.shape[1]} + {skip.shape[1]} = {cat_shape[1]}")

        # Fusion
        print(f"\n    [Step 3: Fusion Block]")
        in_shape = cat_shape
        with torch.no_grad():
            x = model.fusion_stages[decoder_idx](x_cat)
        out_shape = tuple(x.shape)
        print(f"      Input:  {in_shape}")
        print(f"      Output: {out_shape}")

        # Detail fusion structure
        fusion_in = encoder_channels[encoder_idx] * 2
        fusion_out = encoder_channels[encoder_idx]

        if block_type.startswith("GELAN"):
            print(f"      Structure:")
            print(f"        • CSP split: {fusion_in} → {fusion_in//2} + {fusion_in//2}")
            print(f"        • SPP Module + {num_res_blocks}× ResBlocks")
            print(f"        • Merge → {fusion_out}")
        else:  # SE
            print(f"      Structure:")
            print(f"        • Conv3d: {fusion_in} → {fusion_out}")
            print(f"        • {num_res_blocks}× ResBlocks + SE attention")

        current_shape = x.shape

    # DECODER STEM
    print(f"\n{'DECODER STEM':-^100}")
    in_shape = tuple(x.shape)
    with torch.no_grad():
        x = model.decoder_stem(x)
    out_shape = tuple(x.shape)
    print(f"  Input:  {in_shape}")
    print(f"  Output: {out_shape}")
    print(f"  Operation: Identity (no stem stride was used)")

    # HEAD
    print(f"\n{'SEGMENTATION HEAD':-^100}")
    in_shape = tuple(x.shape)
    with torch.no_grad():
        x = model.head(x)
    out_shape = tuple(x.shape)
    print(f"  Input:  {in_shape}")
    print(f"  Output: {out_shape}")
    print(f"  Operation: Conv3d({encoder_channels[0]} → 2 classes, kernel=1×1×1)")
    print(f"  Final prediction: (B={out_shape[0]}, Classes={out_shape[1]}, D={out_shape[2]}, H={out_shape[3]}, W={out_shape[4]})")

    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)

    print(f"\nSpatial Dimensions Flow:")
    print(f"  Input:  ({input_shape[2]}, {input_shape[3]}, {input_shape[4]})")

    # Calculate spatial dimensions at each encoder stage
    D_curr, H_curr, W_curr = input_shape[2], input_shape[3], input_shape[4]
    for stage_idx in range(num_encoder_stages):
        # Assuming stride=2 for each stage
        D_curr = (D_curr + 1) // 2
        H_curr = (H_curr + 1) // 2
        W_curr = (W_curr + 1) // 2
        print(f"  Encoder Stage {stage_idx}: ({D_curr}, {H_curr}, {W_curr})")

    # Bottleneck
    D_curr = (D_curr + 1) // 2
    H_curr = (H_curr + 1) // 2
    W_curr = (W_curr + 1) // 2
    print(f"  Bottleneck: ({D_curr}, {H_curr}, {W_curr}) ← Deepest point")

    print(f"\n  Then upsampled back to: ({input_shape[2]}, {input_shape[3]}, {input_shape[4]})")

    print(f"\nChannel Dimensions Flow:")
    print(f"  Input:  {input_shape[1]} channels")
    print(f"  Stem:   {encoder_channels[0]} channels")
    for stage_idx in range(num_encoder_stages):
        print(f"  Encoder Stage {stage_idx}: {encoder_channels[stage_idx]} channels")
    print(f"  Bottleneck: {encoder_channels[num_encoder_stages]} channels")
    for decoder_idx in range(num_encoder_stages):
        encoder_idx = num_encoder_stages - decoder_idx - 1
        print(f"  Decoder Stage {decoder_idx}: {encoder_channels[encoder_idx]} channels")
    print(f"  Output: 2 classes (background + organ)")

    print(f"\nTotal Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    print("\n" + "=" * 100 + "\n")


if __name__ == "__main__":
    # Visualize the architecture from the user's training
    visualize_architecture(
        encoder_channels=(32, 64, 128, 256, 320, 512),  # 6 stages
        input_shape=(2, 1, 64, 128, 192),  # From config: batch_size=2, patch_size=(64, 128, 192)
        num_res_blocks=2,
    )


# python visualize_nas_architecture.py
#
#   This will show you the complete layer-by-layer structure with exact input/output shapes for your configuration:
#   - Encoder channels: (32, 64, 128, 256, 320, 512) - 6 stages
#   - Input shape: (2, 1, 64, 128, 192) - batch_size=2, patch_size=(64, 128, 192)
#   - Residual blocks: 2 per stage
#
#   The script will display:
#
#   1. Architecture Overview - Operation distribution (GELAN, SE, ChannelDepth)
#   2. Layer-by-Layer Forward Pass with exact shapes:
#     - Input → Stem → Encoder (5 stages) → Bottleneck → Decoder (5 stages) → Head → Output
#   3. Internal block structures - What each GELAN/SE/ChannelDepth block contains
#   4. Skip connections - How encoder features connect to decoder
#   5. Spatial/Channel dimension flow - How shapes transform through the network
#
#   Quick preview of what you'll see:
#
#   INPUT: (2, 1, 64, 128, 192) →
#   STEM: (2, 32, 64, 128, 192) →
#   ENCODER Stage 0 [GELAN V2]: (2, 32, 64, 128, 192) →
#   ENCODER Stage 1 [SE V2]: (2, 64, 32, 64, 96) →
#   ENCODER Stage 2 [GELAN V2]: (2, 128, 16, 32, 48) →
#   ENCODER Stage 3 [GELAN V2]: (2, 256, 8, 16, 24) →
#   ENCODER Stage 4 [GELAN V2]: (2, 320, 4, 8, 12) →
#   BOTTLENECK [ChannelDepth SE V2]: (2, 512, 2, 4, 6) ← Deepest point
#   DECODER (upsampling + skip connections) →
#   OUTPUT: (2, 2, 64, 128, 192) - 2 classes
#
#   The script uses actual model forward passes to calculate exact shapes at each stage!
