"""
Investigate complete encoder AND decoder channel progression.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch
from model.nas_discovered_unet import NASDiscoveredUNet
from model.se_unet import SEUNet
from model.gelan_unet import GELANUNet
from model.channel_depth_unet import ChannelDepthUNet


def trace_full_architecture(model, model_name):
    """Trace complete architecture with encoder AND decoder."""

    print("\n" + "="*120)
    print(f"{model_name:^120}")
    print("="*120)

    # Configuration
    encoder_channels = model.encoder_channels
    print(f"\nEncoder Channels Config: {encoder_channels}")
    print(f"Number of Encoder Stages: {len(encoder_channels) - 1}")

    # Check model construction
    print("\n" + "-"*120)
    print("MODEL CONSTRUCTION (from __init__):")
    print("-"*120)

    if hasattr(model, 'encoder_0'):  # NAS-Discovered
        print("\n🔍 NAS-Discovered Architecture:")
        print(f"  Stem:         1 → {model.stem_channels}")
        print(f"  encoder_0:    in_ch={model.stem_channels}, out_ch={encoder_channels[0]}")
        print(f"  encoder_1:    in_ch={encoder_channels[0]}, out_ch={encoder_channels[1]}")
        print(f"  encoder_2:    in_ch={encoder_channels[1]}, out_ch={encoder_channels[2]}")
        print(f"  bottleneck:   in_ch={encoder_channels[2]}, out_ch={encoder_channels[3]}")
        print(f"\n  upsample_0:   in_ch={encoder_channels[3]}, out_ch={encoder_channels[2]}")
        print(f"  fusion_0:     in_ch={encoder_channels[2]*2}, out_ch={encoder_channels[2]}")
        print(f"  upsample_1:   in_ch={encoder_channels[2]}, out_ch={encoder_channels[1]}")
        print(f"  fusion_1:     in_ch={encoder_channels[1]*2}, out_ch={encoder_channels[1]}")
        print(f"  upsample_2:   in_ch={encoder_channels[1]}, out_ch={encoder_channels[0]}")
        print(f"  fusion_2:     in_ch={encoder_channels[0]*2}, out_ch={encoder_channels[0]}")
        print(f"  head:         in_ch={encoder_channels[0]}, out_ch=2")

    else:  # SE/GELAN/ChannelDepth
        print("\n🔍 Loop-based Architecture (SE/GELAN/ChannelDepth):")
        num_stages = model.num_stages
        print(f"  Stem:         1 → {model.stem_channels}")

        for idx in range(num_stages):
            in_ch = model.stem_channels if idx == 0 else encoder_channels[idx - 1]
            out_ch = encoder_channels[idx]
            print(f"  encoder[{idx}]:   in_ch={in_ch}, out_ch={out_ch}")

        print(f"  bottleneck:   in_ch={encoder_channels[num_stages-1]}, out_ch={encoder_channels[num_stages]}")

        print("\n  DECODER:")
        for idx in range(num_stages):
            enc_idx = num_stages - idx - 1
            up_in = encoder_channels[enc_idx + 1]
            up_out = encoder_channels[enc_idx]
            print(f"  upsample[{idx}]: in_ch={up_in}, out_ch={up_out}")
            print(f"  fusion[{idx}]:   in_ch={up_out*2}, out_ch={up_out}")

        print(f"  head:         in_ch={encoder_channels[0]}, out_ch=2")

    # Actual forward pass trace
    print("\n" + "-"*120)
    print("ACTUAL FORWARD PASS TRACE:")
    print("-"*120)

    model.eval()
    x = torch.randn(1, 1, 64, 128, 192)

    with torch.no_grad():
        print(f"\n{'Stage':<25} {'Input Shape':<30} {'Output Shape':<30} {'Channels':<20}")
        print("-"*120)

        # Stem
        prev_shape = x.shape
        x = model.stem(x)
        print(f"{'Stem':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

        # Encoder
        print("\n--- ENCODER ---")
        if hasattr(model, 'encoder_0'):
            prev_shape = x.shape
            skip_0 = model.encoder_0(x)
            print(f"{'encoder_0 (GELAN)':<25} {str(tuple(prev_shape)):<30} {str(tuple(skip_0.shape)):<30} {prev_shape[1]:>3} → {skip_0.shape[1]:<3}")

            prev_shape = skip_0.shape
            skip_1 = model.encoder_1(skip_0)
            print(f"{'encoder_1 (SE)':<25} {str(tuple(prev_shape)):<30} {str(tuple(skip_1.shape)):<30} {prev_shape[1]:>3} → {skip_1.shape[1]:<3}")

            prev_shape = skip_1.shape
            skip_2 = model.encoder_2(skip_1)
            print(f"{'encoder_2 (GELAN)':<25} {str(tuple(prev_shape)):<30} {str(tuple(skip_2.shape)):<30} {prev_shape[1]:>3} → {skip_2.shape[1]:<3}")

            prev_shape = skip_2.shape
            x = model.bottleneck(skip_2)
            print(f"{'bottleneck (DepthCh)':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

            # Decoder
            print("\n--- DECODER ---")
            prev_shape = x.shape
            x = model.upsample_0(x)
            print(f"{'upsample_0':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

            concat_shape = x.shape
            x = torch.cat([x, skip_2], dim=1)
            print(f"{'  concat with skip_2':<25} {str(tuple(concat_shape)):<30} {str(tuple(x.shape)):<30} {concat_shape[1]:>3} → {x.shape[1]:<3}")

            prev_shape = x.shape
            x = model.fusion_0(x)
            print(f"{'fusion_0 (GELAN)':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

            prev_shape = x.shape
            x = model.upsample_1(x)
            print(f"{'upsample_1':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

            concat_shape = x.shape
            x = torch.cat([x, skip_1], dim=1)
            print(f"{'  concat with skip_1':<25} {str(tuple(concat_shape)):<30} {str(tuple(x.shape)):<30} {concat_shape[1]:>3} → {x.shape[1]:<3}")

            prev_shape = x.shape
            x = model.fusion_1(x)
            print(f"{'fusion_1 (SE)':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

            prev_shape = x.shape
            x = model.upsample_2(x)
            print(f"{'upsample_2':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

            concat_shape = x.shape
            x = torch.cat([x, skip_0], dim=1)
            print(f"{'  concat with skip_0':<25} {str(tuple(concat_shape)):<30} {str(tuple(x.shape)):<30} {concat_shape[1]:>3} → {x.shape[1]:<3}")

            prev_shape = x.shape
            x = model.fusion_2(x)
            print(f"{'fusion_2 (SE)':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

        else:
            skips = []
            for idx, encoder in enumerate(model.encoder_stages):
                prev_shape = x.shape
                x = encoder(x)
                skips.append(x)
                print(f"{f'encoder[{idx}]':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

            prev_shape = x.shape
            x = model.bottleneck(x)
            print(f"{'bottleneck':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

            # Decoder
            print("\n--- DECODER ---")
            for idx, (upsample, fusion, skip) in enumerate(zip(model.upsample_stages, model.fusion_stages, reversed(skips))):
                prev_shape = x.shape
                x = upsample(x)
                print(f"{f'upsample[{idx}]':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

                concat_shape = x.shape
                x = torch.cat([x, skip], dim=1)
                print(f"{f'  concat with skip[{len(skips)-idx-1}]':<25} {str(tuple(concat_shape)):<30} {str(tuple(x.shape)):<30} {concat_shape[1]:>3} → {x.shape[1]:<3}")

                prev_shape = x.shape
                x = fusion(x)
                print(f"{f'fusion[{idx}]':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

        # Decoder stem
        prev_shape = x.shape
        x = model.decoder_stem(x)
        if x.shape != prev_shape:
            print(f"{'decoder_stem':<25} {str(tuple(prev_shape)):<30} {str(tuple(x.shape)):<30} {prev_shape[1]:>3} → {x.shape[1]:<3}")

        # Head
        print("\n--- OUTPUT HEAD ---")
        prev_shape = x.shape
        output = model.head(x)
        print(f"{'head (Conv3d 1x1x1)':<25} {str(tuple(prev_shape)):<30} {str(tuple(output.shape)):<30} {prev_shape[1]:>3} → {output.shape[1]:<3}")

        print("="*120)


def main():
    # Configuration
    in_channels = 1
    num_classes = 2
    encoder_channels = [64, 128, 256, 512]

    print("\n" + "="*120)
    print(f"{'FULL ARCHITECTURE INVESTIGATION: ENCODER + DECODER':^120}")
    print("="*120)
    print(f"\nConfiguration: encoder_channels = {encoder_channels}")

    # 1. NAS-Discovered
    nas_model = NASDiscoveredUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        norm_type="batch",
    )
    trace_full_architecture(nas_model, "1. NAS-DISCOVERED U-NET")

    # 2. SE U-Net
    se_model = SEUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        reduction_ratio=8,
        norm_type="batch",
    )
    trace_full_architecture(se_model, "2. SE U-NET")

    print("\n\n" + "="*120)
    print(f"{'KEY FINDINGS':^120}")
    print("="*120)

    print("\n❌ ISSUE #1: encoder_0 doesn't double channels!")
    print("  Expected: 64 → 128")
    print("  Actual:   64 → 64")

    print("\n✅ DECODER: Works correctly with skip connections")
    print("  - Upsamples and halves channels")
    print("  - Concatenates with skip (doubles channels)")
    print("  - Fusion reduces back to target channels")

    print("\n💡 ROOT CAUSE:")
    print("  The issue is in how encoder stages are constructed:")
    print("    encoder_0: in_ch=stem_channels (64), out_ch=encoder_channels[0] (64)")
    print("  This means encoder_0 receives 64 and outputs 64 - NO expansion!")
    print("="*120)


if __name__ == "__main__":
    main()
