"""
Print All U-Net Network Summaries.

Compares all U-Net variants:
1. NAS-Discovered U-Net (Mixed: GELAN + SE + ChannelDepth)
2. SE U-Net (All Squeeze-Excitation blocks)
3. GELAN U-Net (All GELAN blocks with CSP + SPP)
4. ChannelDepth U-Net (All ChannelDepthWise attention)

Configuration:
- Input patch size: (64, 128, 192)
- Encoder channels: [64, 128, 256, 512]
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

try:
    from fvcore.nn import FlopCountAnalysis
    FVCORE_AVAILABLE = True
except ImportError:
    FVCORE_AVAILABLE = False
    print("Note: Install 'fvcore' for FLOPs analysis:")
    print("  pip install fvcore\n")


def count_parameters(model):
    """Count parameters in a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_flops(model, input_tensor):
    """Get FLOPs for a model."""
    if not FVCORE_AVAILABLE:
        return None
    try:
        flops_analysis = FlopCountAnalysis(model, input_tensor)
        return flops_analysis.total()
    except:
        return None


def print_model_summary(model_name, model, input_tensor, show_detailed_summary=True):
    """Print summary for a single model."""
    print("\n" + "="*100)
    print(f"{model_name:^100}")
    print("="*100)

    # Call model's built-in summary if available
    if show_detailed_summary and hasattr(model, 'summary'):
        print("\n" + "-"*100)
        print("Built-in Model Summary:")
        print("-"*100)
        model.summary(verbose=True)

    # Parameters
    total_params, trainable_params = count_parameters(model)
    print(f"\nTotal Parameters:      {total_params:,}")
    print(f"Trainable Parameters:  {trainable_params:,}")

    # FLOPs
    flops = get_flops(model, input_tensor)
    if flops is not None:
        print(f"FLOPs (single sample): {flops:,}")
        print(f"GFLOPs:                {flops / 1e9:.2f}")
    else:
        print(f"FLOPs:                 N/A (install fvcore)")

    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)

    print(f"\nInput shape:           {tuple(input_tensor.shape)}")
    print(f"Output shape:          {tuple(output.shape)}")

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "flops": flops,
    }


def print_all_summaries():
    """Print summaries for all U-Net variants."""

    # Configuration
    in_channels = 1
    num_classes = 2
    encoder_channels = [64, 128, 256, 512]
    patch_size = (64, 128, 192)  # (D, H, W)
    batch_size = 2

    print("\n" + "="*100)
    print(f"{'ALL U-NET VARIANTS COMPARISON':^100}")
    print("="*100)

    print(f"\nConfiguration:")
    print(f"  Input channels:     {in_channels}")
    print(f"  Number of classes:  {num_classes}")
    print(f"  Encoder channels:   {encoder_channels}")
    print(f"  Patch size (D,H,W): {patch_size}")
    print(f"  Batch size:         {batch_size}")

    # Create input tensor
    input_shape = (batch_size, in_channels, *patch_size)
    dummy_input = torch.randn(input_shape)

    # For FLOPs, use single sample
    single_input = torch.randn(1, in_channels, *patch_size)

    # Dictionary to store results
    results = {}

    # 1. NAS-Discovered U-Net
    print("\n" + "="*100)
    print("Creating NAS-Discovered U-Net...")
    nas_model = NASDiscoveredUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        norm_type="batch",
    )
    results["NAS-Discovered"] = print_model_summary(
        "1. NAS-DISCOVERED U-NET (Mixed: GELAN + SE + ChannelDepth)",
        nas_model,
        single_input
    )

    # 2. SE U-Net
    print("\n" + "="*100)
    print("Creating SE U-Net...")
    se_model = SEUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        reduction_ratio=8,
        norm_type="batch",
    )
    results["SE"] = print_model_summary(
        "2. SE U-NET (All Squeeze-Excitation blocks)",
        se_model,
        single_input
    )

    # 3. GELAN U-Net
    print("\n" + "="*100)
    print("Creating GELAN U-Net...")
    gelan_model = GELANUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        split_ratio=0.5,
        norm_type="batch",
    )
    results["GELAN"] = print_model_summary(
        "3. GELAN U-NET (All GELAN blocks with CSP + SPP)",
        gelan_model,
        single_input
    )

    # 4. ChannelDepth U-Net
    print("\n" + "="*100)
    print("Creating ChannelDepth U-Net...")
    channel_depth_model = ChannelDepthUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        encoder_channels=encoder_channels,
        reduction_ratio=8,
        depth_kernel=3,
        norm_type="batch",
    )
    results["ChannelDepth"] = print_model_summary(
        "4. CHANNEL-DEPTH U-NET (All ChannelDepthWise attention)",
        channel_depth_model,
        single_input
    )

    # Comparison table
    print("\n" + "="*100)
    print(f"{'COMPARISON TABLE':^100}")
    print("="*100)

    print(f"\n{'Model':<25} {'Total Params':>20} {'GFLOPs':>15} {'Relative Params':>15}")
    print("-" * 100)

    baseline_params = results["SE"]["total_params"]

    for model_name in ["NAS-Discovered", "SE", "GELAN", "ChannelDepth"]:
        res = results[model_name]
        params = res["total_params"]
        flops = res["flops"]
        gflops = f"{flops/1e9:.2f}" if flops else "N/A"
        relative = f"{100 * params / baseline_params:.1f}%"

        print(f"{model_name:<25} {params:>20,} {gflops:>15} {relative:>15}")

    print("-" * 100)

    # Operation type distribution for NAS-Discovered
    print("\n" + "="*100)
    print(f"{'NAS-DISCOVERED ARCHITECTURE DETAILS':^100}")
    print("="*100)

    print("\nOperation Distribution:")
    print("  Encoder Stage 0:    GELAN           (65.5% confidence)")
    print("  Encoder Stage 1:    SE              (39.8% confidence)")
    print("  Encoder Stage 2:    GELAN           (38.6% confidence)")
    print("  Bottleneck:         DepthChannelSE  (55.4% confidence)")
    print("  Decoder Fusion 0:   GELAN           (41.6% confidence)")
    print("  Decoder Fusion 1:   SE              (42.8% confidence)")
    print("  Decoder Fusion 2:   SE              (53.8% confidence)")

    print("\nOverall Distribution:")
    print("  GELAN:           3/7 stages (42.9%)")
    print("  SE:              3/7 stages (42.9%)")
    print("  DepthChannelSE:  1/7 stages (14.3%)")

    # FLOPs breakdown by operation type (if available)
    if results["NAS-Discovered"]["flops"] and results["SE"]["flops"] and results["GELAN"]["flops"]:
        print("\n" + "="*100)
        print(f"{'COMPUTATIONAL EFFICIENCY':^100}")
        print("="*100)

        nas_flops = results["NAS-Discovered"]["flops"]
        se_flops = results["SE"]["flops"]
        gelan_flops = results["GELAN"]["flops"]
        cd_flops = results["ChannelDepth"]["flops"]

        print(f"\n{'Model':<25} {'GFLOPs':>15} {'vs SE':>15} {'vs GELAN':>15}")
        print("-" * 100)
        print(f"{'NAS-Discovered':<25} {nas_flops/1e9:>15.2f} {100*nas_flops/se_flops:>14.1f}% {100*nas_flops/gelan_flops:>14.1f}%")
        print(f"{'SE':<25} {se_flops/1e9:>15.2f} {'100.0%':>15} {100*se_flops/gelan_flops:>14.1f}%")
        print(f"{'GELAN':<25} {gelan_flops/1e9:>15.2f} {100*gelan_flops/se_flops:>14.1f}% {'100.0%':>15}")
        print(f"{'ChannelDepth':<25} {cd_flops/1e9:>15.2f} {100*cd_flops/se_flops:>14.1f}% {100*cd_flops/gelan_flops:>14.1f}%")
        print("-" * 100)

    print("\n" + "="*100)
    print(f"{'SUMMARY':^100}")
    print("="*100)

    print("\nModel Characteristics:")
    print("\n1. NAS-Discovered (Mixed):")
    print("   - Best balance from NAS search")
    print("   - Combines GELAN, SE, and ChannelDepth")
    print("   - 42.9% GELAN, 42.9% SE, 14.3% ChannelDepth")

    print("\n2. SE U-Net:")
    print("   - Lightweight channel attention")
    print("   - Efficient parameter usage")
    print("   - Good for limited compute")

    print("\n3. GELAN U-Net:")
    print("   - Richest features (CSP + SPP)")
    print("   - Most parameters")
    print("   - Best for large datasets")

    print("\n4. ChannelDepth U-Net:")
    print("   - 3D-specific attention")
    print("   - Combined channel + depth")
    print("   - Designed for volumetric data")

    print("\n" + "="*100)

    if not FVCORE_AVAILABLE:
        print("\n⚠️  For FLOPs analysis, install fvcore:")
        print("   pip install fvcore")
        print("="*100)


if __name__ == "__main__":
    print_all_summaries()
