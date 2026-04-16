"""
Comprehensive test suite for ChannelDepthWiseSEBlock3D.

This module tests the Channel-Depth attention mechanism which combines:
1. Channel attention (like standard SE blocks)
2. Depth attention (unique to this block for 3D medical imaging)

Tests verify:
- Output shape preservation
- FLOPs calculation accuracy
- Gradient flow through all components
- Attention gate values in [0, 1] range
- Various configurations (reduction ratios, depth kernels)
- Comparison with standard SE blocks
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.network_building_block.channel_depth_attention import ChannelDepthWiseSEBlock3D
from model.network_building_block.se_net import SqueezeExtensionBlock3D


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def device():
    """Fixture to determine device (CPU/GPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# TEST: OUTPUT SHAPE PRESERVATION
# ============================================================================

@pytest.mark.parametrize("config", [
    # (channels, D, H, W, reduction, depth_kernel)
    (32, 16, 32, 32, 16, 3),
    (64, 16, 56, 56, 16, 3),
    (128, 8, 28, 28, 8, 5),
    (256, 4, 14, 14, 16, 7),
])
def test_output_shape_preservation(config, device):
    """
    Test that ChannelDepthWiseSEBlock3D preserves input shape.
    Only applies attention, doesn't change dimensions.
    """
    channels, D, H, W, r, kd = config
    batch_size = 2

    block = ChannelDepthWiseSEBlock3D(ch=channels, r=r, kd=kd).to(device)
    x = torch.randn(batch_size, channels, D, H, W).to(device)

    with torch.no_grad():
        output = block(x)

    expected_shape = (batch_size, channels, D, H, W)
    assert output.shape == expected_shape, \
        f"Shape mismatch: expected {expected_shape}, got {output.shape}"

    print(f"✓ C={channels}, r={r}, kd={kd}: ({D},{H},{W}) → ({D},{H},{W})")


# ============================================================================
# TEST: GRADIENT FLOW
# ============================================================================

@pytest.mark.parametrize("config", [
    (64, 16, 32, 32, 16, 3),
    (128, 8, 28, 28, 8, 5),
])
def test_gradient_flow_comprehensive(config, device):
    """
    Comprehensive gradient flow test.
    Verifies gradients flow through all attention components:
    - C-reduce (channel reduction)
    - D-mix (depth mixing)
    - C-expand (channel expansion)
    """
    channels, D, H, W, r, kd = config
    batch_size = 2

    block = ChannelDepthWiseSEBlock3D(ch=channels, r=r, kd=kd).to(device)
    x = torch.randn(batch_size, channels, D, H, W, requires_grad=True).to(device)

    # Forward pass
    output = block(x)

    # Backward pass
    loss = output.sum()
    loss.backward()

    # Check input gradients
    assert x.grad is not None, "No gradient for input"
    assert not torch.isnan(x.grad).any(), "NaN in input gradients"
    assert not torch.isinf(x.grad).any(), "Inf in input gradients"

    # Check parameter gradients for all components
    for name, param in block.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN in {name}"
            assert not torch.isinf(param.grad).any(), f"Inf in {name}"

    print(f"✓ Gradient flow verified (C={channels}, r={r}, kd={kd})")


# ============================================================================
# TEST: FLOPS CALCULATION - BASIC
# ============================================================================

def test_flops_basic(device):
    """
    Test basic FLOPs calculation for ChannelDepthWiseSEBlock3D.

    Configuration:
    - Channels: 64
    - Reduction ratio: 16
    - Depth kernel: 3
    - Spatial: 16×32×32
    """
    channels = 64
    r = 16
    kd = 3
    D, H, W = 16, 32, 32

    block = ChannelDepthWiseSEBlock3D(ch=channels, r=r, kd=kd).to(device)
    input_shape = (1, channels, D, H, W)
    flops = block.calculate_flops(input_shape)

    # Manual verification
    ch_red = max(1, channels // r)  # 4

    # 1. Squeeze: C × D × H × W
    squeeze_flops = channels * D * H * W

    # 2. C-reduce: 1×1×1 conv (C → C/r)
    c_reduce_flops = 1 * channels * ch_red * D * 1 * 1

    # 3. D-mix: Depthwise conv (kd,1,1) along D
    d_mix_flops = kd * ch_red * D * 1 * 1

    # 4. C-expand: 1×1×1 conv (C/r → C)
    c_expand_flops = 1 * ch_red * channels * D * 1 * 1

    # 5. Scaling: C × D × H × W
    scale_flops = channels * D * H * W

    expected_flops = (
        squeeze_flops + c_reduce_flops + d_mix_flops +
        c_expand_flops + scale_flops
    )

    assert flops == expected_flops, \
        f"FLOPs mismatch: calculated {flops:,}, expected {expected_flops:,}"

    print(f"\n=== ChannelDepthWiseSEBlock3D FLOPs Breakdown ===")
    print(f"Squeeze (H,W):   {squeeze_flops:,}")
    print(f"C-reduce:        {c_reduce_flops:,}")
    print(f"D-mix:           {d_mix_flops:,}")
    print(f"C-expand:        {c_expand_flops:,}")
    print(f"Scaling:         {scale_flops:,}")
    print(f"Total:           {flops:,}")


# ============================================================================
# TEST: FLOPS - VARIOUS CONFIGURATIONS
# ============================================================================

@pytest.mark.parametrize("config", [
    # (channels, r, kd, D, H, W)
    (32, 16, 3, 32, 64, 64),
    (64, 16, 3, 16, 32, 32),
    (128, 8, 5, 8, 28, 28),
    (256, 16, 7, 4, 14, 14),
])
def test_flops_various_configs(config, device):
    """Test FLOPs calculation for various configurations."""
    channels, r, kd, D, H, W = config

    block = ChannelDepthWiseSEBlock3D(ch=channels, r=r, kd=kd).to(device)
    input_shape = (1, channels, D, H, W)
    flops = block.calculate_flops(input_shape)

    # Manual verification
    ch_red = max(1, channels // r)
    expected = (
        channels * D * H * W +  # squeeze
        channels * ch_red * D +  # c_reduce
        kd * ch_red * D +        # d_mix
        ch_red * channels * D +  # c_expand
        channels * D * H * W     # scaling
    )

    assert flops == expected, \
        f"Config {config}: FLOPs {flops:,} != {expected:,}"

    print(f"C={channels}, r={r}, kd={kd}: {flops:,} FLOPs")


# ============================================================================
# TEST: ATTENTION GATE VALUES
# ============================================================================

def test_attention_gate_range(device):
    """
    Test that attention gates are in [0, 1] range due to Sigmoid.
    This verifies the attention mechanism produces valid scaling factors.
    """
    block = ChannelDepthWiseSEBlock3D(ch=32, r=16, kd=3).to(device)
    block.eval()

    x = torch.randn(1, 32, 16, 32, 32).to(device)

    with torch.no_grad():
        # Get intermediate values
        B, C, D, H, W = x.shape
        s = torch.nn.functional.adaptive_avg_pool3d(x, output_size=(D, 1, 1))
        s = block.c_reduce(s)
        s = block.act(s)
        s = block.d_mix(s)
        s = block.act(s)
        s = block.c_expand(s)
        gate = torch.sigmoid(s)

    # Gate should be in [0, 1]
    assert torch.all(gate >= 0), "Gate values < 0"
    assert torch.all(gate <= 1), "Gate values > 1"

    # Shape should be (B, C, D, 1, 1)
    assert gate.shape == (1, 32, 16, 1, 1), \
        f"Gate shape mismatch: {gate.shape}"

    print(f"✓ Attention gate in [0,1], shape: {tuple(gate.shape)}")
    print(f"  Min: {gate.min():.4f}, Max: {gate.max():.4f}, Mean: {gate.mean():.4f}")


# ============================================================================
# TEST: DIFFERENT REDUCTION RATIOS
# ============================================================================

@pytest.mark.parametrize("reduction_ratio", [4, 8, 16, 32])
def test_different_reduction_ratios(reduction_ratio, device):
    """
    Test different channel reduction ratios.
    Reduction ratio controls the bottleneck size in the attention module.
    """
    channels = 64
    D, H, W = 16, 32, 32

    block = ChannelDepthWiseSEBlock3D(ch=channels, r=reduction_ratio, kd=3).to(device)
    x = torch.randn(1, channels, D, H, W).to(device)

    # Verify reduced channels
    expected_ch_red = max(1, channels // reduction_ratio)
    assert block.ch_red == expected_ch_red, \
        f"Reduced channels: expected {expected_ch_red}, got {block.ch_red}"

    # Forward pass
    with torch.no_grad():
        output = block(x)

    assert output.shape == x.shape, \
        f"Output shape mismatch with r={reduction_ratio}"

    print(f"✓ Reduction ratio {reduction_ratio}: {channels} → {expected_ch_red} → {channels}")


# ============================================================================
# TEST: DIFFERENT DEPTH KERNELS
# ============================================================================

@pytest.mark.parametrize("depth_kernel", [3, 5, 7])
def test_different_depth_kernels(depth_kernel, device):
    """
    Test different depth kernel sizes.
    Larger kernels capture longer-range depth dependencies.
    """
    channels = 64
    D, H, W = 16, 32, 32

    block = ChannelDepthWiseSEBlock3D(ch=channels, r=16, kd=depth_kernel).to(device)
    x = torch.randn(1, channels, D, H, W).to(device)

    # Verify depth kernel
    assert block.kd == depth_kernel, \
        f"Depth kernel: expected {depth_kernel}, got {block.kd}"

    # Forward pass
    with torch.no_grad():
        output = block(x)

    # Should preserve depth dimension
    assert output.shape[2] == D, \
        f"Depth dimension changed with kd={depth_kernel}"

    print(f"✓ Depth kernel {depth_kernel}: Depth {D} preserved")


# ============================================================================
# TEST: OUTPUT VALIDITY
# ============================================================================

def test_output_is_finite(device):
    """Test that output values are finite (no NaN/Inf)."""
    block = ChannelDepthWiseSEBlock3D(ch=64, r=16, kd=3).to(device)
    block.eval()

    x = torch.randn(1, 64, 16, 32, 32).to(device)

    with torch.no_grad():
        output = block(x)

    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"

    print(f"✓ Output is finite (no NaN/Inf)")


# ============================================================================
# TEST: TRAINABLE PARAMETERS
# ============================================================================

def test_trainable_parameters(device):
    """Test that the block has trainable parameters."""
    block = ChannelDepthWiseSEBlock3D(ch=64, r=16, kd=3).to(device)

    num_params = sum(p.numel() for p in block.parameters())
    trainable_params = sum(p.numel() for p in block.parameters() if p.requires_grad)

    assert num_params > 0, "Block has no parameters"
    assert trainable_params > 0, "No trainable parameters"

    # Calculate expected parameters
    ch_red = 64 // 16  # 4
    # c_reduce: 64 * 4 (weights) + 4 (bias)
    # d_mix: 3 * 4 (weights, depthwise) + 4 (bias)
    # c_expand: 4 * 64 (weights) + 64 (bias)
    # act: 1 (PReLU parameter, shared across channels)

    print(f"\nChannelDepthWiseSEBlock3D (64 channels, r=16, kd=3):")
    print(f"  Reduced channels: {ch_red}")
    print(f"  Total params:     {num_params:,}")
    print(f"  Trainable params: {trainable_params:,}")


# ============================================================================
# TEST: COMPARISON WITH STANDARD SE BLOCK
# ============================================================================

def test_comparison_with_se_block(device):
    """
    Compare ChannelDepthWiseSEBlock3D with standard SE block.

    Key Differences:
    - Standard SE: Only channel attention
    - Channel-Depth SE: Channel + Depth attention (better for 3D imaging)
    """
    channels = 64
    D, H, W = 16, 32, 32

    # Channel-Depth SE block
    cd_block = ChannelDepthWiseSEBlock3D(ch=channels, r=16, kd=3).to(device)
    cd_flops = cd_block.calculate_flops((1, channels, D, H, W))
    cd_params = sum(p.numel() for p in cd_block.parameters())

    # Standard SE block
    se_block = SqueezeExtensionBlock3D(in_channels=channels, reduction_ratio=16).to(device)
    se_flops = se_block.calculate_flops((1, channels, D, H, W))
    se_params = sum(p.numel() for p in se_block.parameters())

    print(f"\n=== SE Block Comparison (64 channels, {D}×{H}×{W}) ===")
    print(f"Standard SE:        {se_flops:,} FLOPs, {se_params:,} params")
    print(f"Channel-Depth SE:   {cd_flops:,} FLOPs, {cd_params:,} params")
    print(f"FLOPs ratio:        {cd_flops / se_flops:.2f}x")
    print(f"Params ratio:       {cd_params / se_params:.2f}x")
    print(f"\n✓ Channel-Depth SE adds depth attention for 3D medical imaging!")


# ============================================================================
# TEST: DETERMINISTIC OUTPUT
# ============================================================================

def test_deterministic_output(device):
    """Test that same input produces same output in eval mode."""
    block = ChannelDepthWiseSEBlock3D(ch=32, r=16, kd=3).to(device)
    block.eval()

    x = torch.randn(1, 32, 16, 32, 32).to(device)

    with torch.no_grad():
        output1 = block(x)
        output2 = block(x)

    assert torch.allclose(output1, output2), \
        "Non-deterministic output in eval mode"

    print(f"✓ Output is deterministic in eval mode")


# ============================================================================
# TEST: DEPTH ATTENTION MECHANISM
# ============================================================================

def test_depth_attention_mechanism(device):
    """
    Verify that depth mixing occurs along D axis.
    This is the key feature that distinguishes Channel-Depth SE from standard SE.
    """
    block = ChannelDepthWiseSEBlock3D(ch=32, r=16, kd=3).to(device)

    # Verify D-mix layer configuration
    assert block.d_mix.kernel_size == (3, 1, 1), \
        "D-mix should have kernel (kd, 1, 1)"
    assert block.d_mix.padding == (1, 0, 0), \
        "D-mix should have padding (kd//2, 0, 0)"
    assert block.d_mix.groups == block.ch_red, \
        "D-mix should be depthwise (groups = ch_red)"

    print(f"\n✓ Depth attention verified:")
    print(f"  Kernel size: {block.d_mix.kernel_size}")
    print(f"  Padding: {block.d_mix.padding}")
    print(f"  Groups (depthwise): {block.d_mix.groups}")
    print(f"  → Attends to depth axis while preserving H,W spatial structure")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
