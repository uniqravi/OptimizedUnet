"""
Comprehensive test suite for SqueezeExtensionBlock3D (SE Block).

This module tests:
1. Output shape correctness (same as input)
2. Gradient flow and trainability
3. FLOPs calculation accuracy
4. Various reduction ratios
5. Channel attention mechanism functionality
6. Edge cases (small/large channels)

Tests verify that the SE block:
- Maintains input spatial dimensions
- Provides channel-wise attention weights
- Calculates FLOPs accurately
- Works with various reduction ratios
- Has trainable parameters
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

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

@pytest.mark.parametrize("channels,reduction_ratio,spatial_size", [
    (32, 8, (16, 32, 32)),       # Standard config
    (64, 16, (16, 56, 56)),      # Typical decoder stage
    (128, 8, (8, 28, 28)),       # Deep layer
    (256, 16, (4, 14, 14)),      # Very deep layer
    (16, 4, (32, 64, 64)),       # Shallow layer
])
def test_output_shape_preservation(channels, reduction_ratio, spatial_size, device):
    """
    Test that SE block preserves input shape.

    Test Configuration:
    - Channels: {channels}
    - Reduction ratio: {reduction_ratio}
    - Spatial size: {spatial_size}
    """
    D, H, W = spatial_size
    batch_size = 2

    se_block = SqueezeExtensionBlock3D(
        in_channels=channels,
        reduction_ratio=reduction_ratio
    ).to(device)

    # Input tensor
    x = torch.randn(batch_size, channels, D, H, W).to(device)

    # Forward pass
    with torch.no_grad():
        output = se_block(x)

    # Verify output shape matches input shape
    assert output.shape == x.shape, \
        f"Shape mismatch: input {x.shape}, output {output.shape}"

    print(f"✓ C={channels}, R={reduction_ratio}, Shape: ({D}, {H}, {W}) → ({D}, {H}, {W})")


# ============================================================================
# TEST: GRADIENT FLOW
# ============================================================================

def test_gradient_flow(device):
    """
    Test that gradients flow correctly through SE block.

    Test Configuration:
    - Channels: 64
    - Reduction ratio: 8
    - Input shape: (2, 64, 16, 32, 32)
    """
    se_block = SqueezeExtensionBlock3D(
        in_channels=64,
        reduction_ratio=8
    ).to(device)

    x = torch.randn(2, 64, 16, 32, 32, requires_grad=True).to(device)

    # Forward pass
    output = se_block(x)

    # Backward pass
    loss = output.sum()
    loss.backward()

    # Check input gradients
    assert x.grad is not None, "No gradient computed for input"
    assert not torch.isnan(x.grad).any(), "NaN in input gradients"
    assert not torch.isinf(x.grad).any(), "Inf in input gradients"

    # Check parameter gradients
    for name, param in se_block.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
            assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"

    print(f"✓ Gradients flow correctly through SE block")


# ============================================================================
# TEST: TRAINABLE PARAMETERS
# ============================================================================

def test_trainable_parameters(device):
    """
    Test that SE block has trainable parameters.

    Test Configuration:
    - Channels: 128
    - Reduction ratio: 8
    """
    se_block = SqueezeExtensionBlock3D(
        in_channels=128,
        reduction_ratio=8
    ).to(device)

    num_params = sum(p.numel() for p in se_block.parameters())
    trainable_params = sum(p.numel() for p in se_block.parameters() if p.requires_grad)

    assert num_params > 0, "SE block has no parameters"
    assert trainable_params > 0, "No trainable parameters"

    # Calculate expected parameters
    # First conv: in_channels * squeezed_channels (+ bias if used)
    # Second conv: squeezed_channels * in_channels (+ bias if used)
    # PReLU: squeezed_channels (learnable parameter)
    squeezed_ch = max(1, 128 // 8)
    expected_conv1 = 128 * squeezed_ch
    expected_conv2 = squeezed_ch * 128
    expected_prelu = squeezed_ch

    print(f"\nSE Block (128 channels, reduction=8):")
    print(f"  Squeezed channels: {squeezed_ch}")
    print(f"  Conv1 params:      {expected_conv1:,}")
    print(f"  Conv2 params:      {expected_conv2:,}")
    print(f"  PReLU params:      {expected_prelu:,}")
    print(f"  Total params:      {num_params:,}")
    print(f"  Trainable params:  {trainable_params:,}")


# ============================================================================
# TEST: CHANNEL ATTENTION MECHANISM
# ============================================================================

def test_channel_attention_weights(device):
    """
    Test that SE block produces attention weights in [0, 1] range.

    Test Configuration:
    - Channels: 32
    - Reduction ratio: 4
    """
    se_block = SqueezeExtensionBlock3D(
        in_channels=32,
        reduction_ratio=4
    ).to(device)

    se_block.eval()

    x = torch.randn(1, 32, 8, 16, 16).to(device)

    with torch.no_grad():
        # Get the attention weights (before multiplication)
        squeezed = se_block.squeeze(x)
        attention = se_block.excitation(squeezed)

    # Attention weights should be in [0, 1] due to Sigmoid
    assert torch.all(attention >= 0), "Attention weights < 0"
    assert torch.all(attention <= 1), "Attention weights > 1"

    # Shape should be (B, C, 1, 1, 1)
    assert attention.shape == (1, 32, 1, 1, 1), \
        f"Attention shape mismatch: {attention.shape}"

    print(f"✓ Attention weights in [0, 1], shape: {tuple(attention.shape)}")
    print(f"  Min: {attention.min():.4f}, Max: {attention.max():.4f}, Mean: {attention.mean():.4f}")


# ============================================================================
# TEST: FLOPS CALCULATION - BASIC
# ============================================================================

def test_flops_basic(device):
    """
    Test basic FLOPs calculation for SE block.

    Test Configuration:
    - Channels: 64
    - Reduction ratio: 8
    - Input shape: (1, 64, 16, 32, 32)
    """
    in_channels = 64
    reduction_ratio = 8
    D, H, W = 16, 32, 32

    se_block = SqueezeExtensionBlock3D(
        in_channels=in_channels,
        reduction_ratio=reduction_ratio
    ).to(device)

    input_shape = (1, in_channels, D, H, W)
    flops = se_block.calculate_flops(input_shape)

    # Manual calculation
    squeezed_ch = max(1, in_channels // reduction_ratio)

    # 1. Squeeze (global average pooling)
    squeeze_flops = in_channels * D * H * W

    # 2. First 1x1x1 conv (reduction)
    reduction_flops = in_channels * squeezed_ch * 1

    # 3. Second 1x1x1 conv (expansion)
    expansion_flops = squeezed_ch * in_channels * 1

    # 4. Element-wise multiplication (scaling)
    scale_flops = in_channels * D * H * W

    expected_flops = squeeze_flops + reduction_flops + expansion_flops + scale_flops

    assert flops == expected_flops, \
        f"FLOPs mismatch: calculated {flops}, expected {expected_flops}"

    print(f"\nFLOPs Breakdown (C={in_channels}, R={reduction_ratio}, {D}×{H}×{W}):")
    print(f"  Squeeze:    {squeeze_flops:,}")
    print(f"  Reduction:  {reduction_flops:,}")
    print(f"  Expansion:  {expansion_flops:,}")
    print(f"  Scaling:    {scale_flops:,}")
    print(f"  Total:      {flops:,}")


# ============================================================================
# TEST: FLOPS - VARIOUS CONFIGURATIONS
# ============================================================================

@pytest.mark.parametrize("config", [
    # (in_channels, reduction_ratio, D, H, W)
    (32, 4, 32, 64, 64),         # Shallow layer, small reduction
    (64, 8, 16, 56, 56),         # Standard config
    (128, 16, 8, 28, 28),        # Deeper layer, larger reduction
    (256, 8, 4, 14, 14),         # Very deep layer
    (64, 4, 16, 32, 32),         # Small reduction ratio
    (128, 32, 8, 28, 28),        # Large reduction ratio
])
def test_flops_various_configs(config, device):
    """
    Test FLOPs calculation for various configurations.

    Test Configuration:
    - Channels: {config[0]}
    - Reduction ratio: {config[1]}
    - Spatial: ({config[2]}, {config[3]}, {config[4]})
    """
    in_ch, reduction, D, H, W = config

    se_block = SqueezeExtensionBlock3D(
        in_channels=in_ch,
        reduction_ratio=reduction
    ).to(device)

    input_shape = (1, in_ch, D, H, W)
    flops = se_block.calculate_flops(input_shape)

    # Manual calculation
    squeezed_ch = max(1, in_ch // reduction)
    squeeze = in_ch * D * H * W
    reduction_conv = in_ch * squeezed_ch
    expansion_conv = squeezed_ch * in_ch
    scale = in_ch * D * H * W
    expected = squeeze + reduction_conv + expansion_conv + scale

    assert flops == expected, f"Config {config}: FLOPs {flops} != {expected}"

    print(f"C={in_ch}, R={reduction}, Squeezed={squeezed_ch}: {flops:,} FLOPs")


# ============================================================================
# TEST: FLOPS - SE BLOCK OVERHEAD
# ============================================================================

def test_se_block_overhead(device):
    """
    Calculate SE block FLOPs overhead compared to identity.

    Test Configuration:
    - Channels: 64
    - Reduction ratio: 8
    - Spatial: 16×32×32
    """
    in_channels = 64
    reduction_ratio = 8
    D, H, W = 16, 32, 32

    se_block = SqueezeExtensionBlock3D(
        in_channels=in_channels,
        reduction_ratio=reduction_ratio
    ).to(device)

    input_shape = (1, in_channels, D, H, W)
    se_flops = se_block.calculate_flops(input_shape)

    # Compare to just the attention computation (excitation network)
    squeezed_ch = max(1, in_channels // reduction_ratio)
    excitation_only = in_channels * squeezed_ch + squeezed_ch * in_channels

    overhead_percentage = (excitation_only / se_flops) * 100

    print(f"\n=== SE Block FLOPs Analysis (64 channels, R=8, 16×32×32) ===")
    print(f"Total SE FLOPs:          {se_flops:,}")
    print(f"Excitation network only: {excitation_only:,}")
    print(f"Excitation overhead:     {overhead_percentage:.2f}% of total")

    # SE block should be relatively lightweight
    # Most FLOPs come from squeeze and scale operations
    assert excitation_only < se_flops, "Excitation should be a component of total"


# ============================================================================
# TEST: OUTPUT VALIDITY (NO NAN/INF)
# ============================================================================

def test_output_is_finite(device):
    """
    Test that forward pass produces finite values.

    Test Configuration:
    - Channels: 32
    - Reduction ratio: 8
    """
    se_block = SqueezeExtensionBlock3D(
        in_channels=32,
        reduction_ratio=8
    ).to(device)

    se_block.eval()

    x = torch.randn(1, 32, 16, 32, 32).to(device)

    with torch.no_grad():
        output = se_block(x)

    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"

    print(f"✓ Output contains only finite values (no NaN/Inf)")


# ============================================================================
# TEST: EDGE CASES
# ============================================================================

def test_reduction_ratio_1(device):
    """
    Test SE block with reduction_ratio=1 (no reduction).

    Test Configuration:
    - Channels: 16
    - Reduction ratio: 1
    """
    se_block = SqueezeExtensionBlock3D(
        in_channels=16,
        reduction_ratio=1
    ).to(device)

    # Should have same number of squeezed channels
    assert se_block.squeezed_channels == 16, \
        f"Expected 16 squeezed channels, got {se_block.squeezed_channels}"

    x = torch.randn(1, 16, 8, 16, 16).to(device)

    with torch.no_grad():
        output = se_block(x)

    assert output.shape == x.shape, "Output shape mismatch"

    print(f"✓ Reduction ratio=1 works correctly (squeezed_ch=16)")


def test_large_reduction_ratio(device):
    """
    Test SE block with large reduction ratio.

    Test Configuration:
    - Channels: 64
    - Reduction ratio: 64 (squeeze to 1 channel)
    """
    se_block = SqueezeExtensionBlock3D(
        in_channels=64,
        reduction_ratio=64
    ).to(device)

    # Should have at least 1 squeezed channel
    assert se_block.squeezed_channels == max(1, 64 // 64), \
        f"Expected 1 squeezed channel, got {se_block.squeezed_channels}"

    x = torch.randn(1, 64, 8, 16, 16).to(device)

    with torch.no_grad():
        output = se_block(x)

    assert output.shape == x.shape, "Output shape mismatch"

    print(f"✓ Large reduction ratio=64 works (squeezed_ch={se_block.squeezed_channels})")


def test_small_spatial_dimensions(device):
    """
    Test SE block with small spatial dimensions.

    Test Configuration:
    - Channels: 32
    - Reduction ratio: 8
    - Spatial: 2×2×2 (very small)
    """
    se_block = SqueezeExtensionBlock3D(
        in_channels=32,
        reduction_ratio=8
    ).to(device)

    x = torch.randn(1, 32, 2, 2, 2).to(device)

    with torch.no_grad():
        output = se_block(x)

    assert output.shape == x.shape, "Output shape mismatch"

    print(f"✓ Small spatial dimensions (2, 2, 2) handled correctly")


# ============================================================================
# TEST: DETERMINISTIC OUTPUT
# ============================================================================

def test_deterministic_output(device):
    """
    Test that same input produces same output in eval mode.

    Test Configuration:
    - Channels: 32
    - Reduction ratio: 4
    """
    se_block = SqueezeExtensionBlock3D(
        in_channels=32,
        reduction_ratio=4
    ).to(device)

    se_block.eval()

    x = torch.randn(1, 32, 8, 16, 16).to(device)

    with torch.no_grad():
        output1 = se_block(x)
        output2 = se_block(x)

    assert torch.allclose(output1, output2), "Non-deterministic output in eval mode"

    print(f"✓ Output is deterministic in eval mode")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
