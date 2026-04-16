"""
Comprehensive test suite for StandardConv3DBlock.

This module tests:
1. Output shape correctness (same as input for stride=1, halved for stride=2)
2. Gradient flow and trainability
3. FLOPs calculation accuracy
4. Various kernel sizes, strides, and padding configurations
5. Comparison with depthwise separable convolution
6. Edge cases (small/large channels, different spatial sizes)

Tests verify that the standard conv block:
- Produces correct output dimensions
- Provides proper gradient flow
- Calculates FLOPs accurately
- Works with various configurations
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

from model.network_building_block.normal_conv import StandardConv3DBlock
from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def device():
    """Fixture to determine device (CPU/GPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# TEST: OUTPUT SHAPE PRESERVATION (STRIDE=1)
# ============================================================================

@pytest.mark.parametrize("in_ch,out_ch,spatial_size", [
    (16, 32, (16, 32, 32)),      # Standard encoder stage
    (32, 64, (16, 56, 56)),      # Typical config
    (64, 128, (8, 28, 28)),      # Deeper layer
    (128, 256, (4, 14, 14)),     # Very deep layer
    (8, 16, (32, 64, 64)),       # Shallow layer
])
def test_stride1_shape_preservation(in_ch, out_ch, spatial_size, device):
    """
    Test that stride=1 preserves spatial dimensions.

    Test Configuration:
    - Input channels: {in_ch}
    - Output channels: {out_ch}
    - Spatial size: {spatial_size}
    """
    D, H, W = spatial_size
    batch_size = 2

    conv_block = StandardConv3DBlock(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=3,
        padding=1,
        stride=1
    ).to(device)

    x = torch.randn(batch_size, in_ch, D, H, W).to(device)

    with torch.no_grad():
        output = conv_block(x)

    expected_shape = (batch_size, out_ch, D, H, W)
    assert output.shape == expected_shape, \
        f"Shape mismatch: expected {expected_shape}, got {output.shape}"

    print(f"✓ stride=1: ({in_ch}, {D}, {H}, {W}) → ({out_ch}, {D}, {H}, {W})")


# ============================================================================
# TEST: OUTPUT SHAPE DOWNSAMPLING (STRIDE=2)
# ============================================================================

@pytest.mark.parametrize("in_ch,out_ch,input_size", [
    (16, 32, (64, 128, 128)),    # Standard downsampling
    (32, 64, (32, 64, 64)),      # Mid-level
    (64, 128, (16, 32, 32)),     # Deeper level
    (128, 256, (8, 16, 16)),     # Very deep
])
def test_stride2_downsampling(in_ch, out_ch, input_size, device):
    """
    Test that stride=2 halves spatial dimensions.

    Test Configuration:
    - Input channels: {in_ch}
    - Output channels: {out_ch}
    - Input size: {input_size}
    """
    D, H, W = input_size
    batch_size = 2

    conv_block = StandardConv3DBlock(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=3,
        padding=1,
        stride=2
    ).to(device)

    x = torch.randn(batch_size, in_ch, D, H, W).to(device)

    with torch.no_grad():
        output = conv_block(x)

    # Calculate expected output dimensions
    # Formula: floor((Input + 2*padding - kernel) / stride) + 1
    d_out = (D + 2 * 1 - 3) // 2 + 1
    h_out = (H + 2 * 1 - 3) // 2 + 1
    w_out = (W + 2 * 1 - 3) // 2 + 1

    expected_shape = (batch_size, out_ch, d_out, h_out, w_out)
    assert output.shape == expected_shape, \
        f"Shape mismatch: expected {expected_shape}, got {output.shape}"

    print(f"✓ stride=2: ({in_ch}, {D}, {H}, {W}) → ({out_ch}, {d_out}, {h_out}, {w_out})")


# ============================================================================
# TEST: GRADIENT FLOW
# ============================================================================

def test_gradient_flow(device):
    """
    Test that gradients flow correctly through standard conv block.

    Test Configuration:
    - Input channels: 64
    - Output channels: 128
    - Input shape: (2, 64, 16, 32, 32)
    """
    conv_block = StandardConv3DBlock(
        in_channels=64,
        out_channels=128,
        kernel_size=3,
        padding=1,
        stride=1
    ).to(device)

    x = torch.randn(2, 64, 16, 32, 32, requires_grad=True).to(device)

    # Forward pass
    output = conv_block(x)

    # Backward pass
    loss = output.sum()
    loss.backward()

    # Check input gradients
    assert x.grad is not None, "No gradient computed for input"
    assert not torch.isnan(x.grad).any(), "NaN in input gradients"
    assert not torch.isinf(x.grad).any(), "Inf in input gradients"

    # Check parameter gradients
    for name, param in conv_block.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
            assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"

    print(f"✓ Gradients flow correctly through StandardConv3DBlock")


# ============================================================================
# TEST: TRAINABLE PARAMETERS
# ============================================================================

def test_trainable_parameters(device):
    """
    Test that standard conv block has trainable parameters.

    Test Configuration:
    - Input channels: 64
    - Output channels: 128
    """
    conv_block = StandardConv3DBlock(
        in_channels=64,
        out_channels=128,
        kernel_size=3,
        padding=1
    ).to(device)

    num_params = sum(p.numel() for p in conv_block.parameters())
    trainable_params = sum(p.numel() for p in conv_block.parameters() if p.requires_grad)

    assert num_params > 0, "Conv block has no parameters"
    assert trainable_params > 0, "No trainable parameters"

    # Calculate expected parameters
    # Conv3d: K³ × C_in × C_out (no bias)
    # BatchNorm: 2 × C_out (gamma and beta)
    # PReLU: 1 (single learnable parameter by default)
    conv_params = 3 * 3 * 3 * 64 * 128
    bn_params = 2 * 128
    prelu_params = 1
    expected_total = conv_params + bn_params + prelu_params

    print(f"\nStandardConv3DBlock (64→128 channels, K=3):")
    print(f"  Conv3d params:     {conv_params:,}")
    print(f"  BatchNorm params:  {bn_params:,}")
    print(f"  PReLU params:      {prelu_params:,}")
    print(f"  Total params:      {num_params:,}")
    print(f"  Expected params:   {expected_total:,}")
    print(f"  Trainable params:  {trainable_params:,}")

    assert num_params == expected_total, \
        f"Parameter count mismatch: got {num_params}, expected {expected_total}"


# ============================================================================
# TEST: FLOPS CALCULATION - BASIC
# ============================================================================

def test_flops_basic(device):
    """
    Test basic FLOPs calculation for standard conv.

    Test Configuration:
    - Input channels: 64
    - Output channels: 128
    - Kernel size: 3
    - Input shape: (1, 64, 16, 32, 32)
    """
    in_channels = 64
    out_channels = 128
    kernel_size = 3
    D, H, W = 16, 32, 32

    conv_block = StandardConv3DBlock(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        padding=1,
        stride=1
    ).to(device)

    input_shape = (1, in_channels, D, H, W)
    flops = conv_block.calculate_flops(input_shape)

    # Manual calculation
    # Standard conv: K³ × C_in × C_out × D_out × H_out × W_out
    # With stride=1, padding=1, kernel=3: output dims = input dims
    d_out, h_out, w_out = D, H, W
    expected_flops = (
        kernel_size ** 3 *
        in_channels * out_channels *
        d_out * h_out * w_out
    )

    assert flops == expected_flops, \
        f"FLOPs mismatch: calculated {flops}, expected {expected_flops}"

    print(f"\nFLOPs Calculation (C_in={in_channels}, C_out={out_channels}, K={kernel_size}, {D}×{H}×{W}):")
    print(f"  Standard Conv:  {flops:,}")
    print(f"  Expected:       {expected_flops:,}")


# ============================================================================
# TEST: FLOPS - VARIOUS CONFIGURATIONS
# ============================================================================

@pytest.mark.parametrize("config", [
    # (in_ch, out_ch, kernel, stride, D, H, W)
    (32, 64, 3, 1, 32, 64, 64),      # Shallow layer
    (64, 128, 3, 1, 16, 56, 56),     # Standard config
    (128, 256, 3, 1, 8, 28, 28),     # Deeper layer
    (64, 128, 3, 2, 32, 64, 64),     # With stride=2
    (128, 256, 5, 1, 8, 16, 16),     # Larger kernel
])
def test_flops_various_configs(config, device):
    """
    Test FLOPs calculation for various configurations.

    Test Configuration:
    - Input channels: {config[0]}
    - Output channels: {config[1]}
    - Kernel size: {config[2]}
    - Stride: {config[3]}
    - Spatial: ({config[4]}, {config[5]}, {config[6]})
    """
    in_ch, out_ch, kernel, stride, D, H, W = config
    padding = kernel // 2  # Maintain size for stride=1

    conv_block = StandardConv3DBlock(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=kernel,
        padding=padding,
        stride=stride
    ).to(device)

    input_shape = (1, in_ch, D, H, W)
    flops = conv_block.calculate_flops(input_shape)

    # Manual calculation
    d_out = (D + 2 * padding - kernel) // stride + 1
    h_out = (H + 2 * padding - kernel) // stride + 1
    w_out = (W + 2 * padding - kernel) // stride + 1

    expected = kernel ** 3 * in_ch * out_ch * d_out * h_out * w_out

    assert flops == expected, f"Config {config}: FLOPs {flops} != {expected}"

    print(f"C_in={in_ch}, C_out={out_ch}, K={kernel}, stride={stride}: {flops:,} FLOPs")


# ============================================================================
# TEST: COMPARISON WITH DEPTHWISE SEPARABLE
# ============================================================================

def test_flops_comparison_with_depthwise(device):
    """
    Compare FLOPs between standard conv and depthwise separable conv.

    This test demonstrates the computational efficiency of depthwise
    separable convolutions compared to standard convolutions.

    Test Configuration:
    - Channels: 64 → 128
    - Kernel size: 3
    - Spatial: 16×32×32
    """
    in_ch = 64
    out_ch = 128
    D, H, W = 16, 32, 32

    # Standard convolution
    standard_conv = StandardConv3DBlock(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=3,
        padding=1,
        stride=1
    ).to(device)

    # Depthwise separable convolution
    dw_sep_conv = DepthWiseSeparableConv3D(
        in_channels=in_ch,
        out_channels=out_ch,
        kernel_size=3,
        padding=1,
        stride=1
    ).to(device)

    input_shape = (1, in_ch, D, H, W)

    standard_flops = standard_conv.calculate_flops(input_shape)
    dw_sep_flops = dw_sep_conv.calculate_flops(input_shape)

    reduction_factor = standard_flops / dw_sep_flops

    print(f"\n=== FLOPs Comparison (64→128, 3×3×3, 16×32×32) ===")
    print(f"Standard Conv:      {standard_flops:,}")
    print(f"Depthwise Sep Conv: {dw_sep_flops:,}")
    print(f"Reduction Factor:   {reduction_factor:.2f}x")
    print(f"\nStandard conv uses {reduction_factor:.2f}x more FLOPs!")

    # Standard conv should use significantly more FLOPs
    assert standard_flops > dw_sep_flops, \
        "Standard conv should use more FLOPs than depthwise separable"
    assert reduction_factor > 10, \
        f"Expected >10x reduction, got {reduction_factor:.2f}x"


# ============================================================================
# TEST: OUTPUT VALIDITY (NO NAN/INF)
# ============================================================================

def test_output_is_finite(device):
    """
    Test that forward pass produces finite values.

    Test Configuration:
    - Input channels: 32
    - Output channels: 64
    - Input shape: (1, 32, 16, 32, 32)
    """
    conv_block = StandardConv3DBlock(
        in_channels=32,
        out_channels=64,
        kernel_size=3,
        padding=1
    ).to(device)

    conv_block.eval()

    x = torch.randn(1, 32, 16, 32, 32).to(device)

    with torch.no_grad():
        output = conv_block(x)

    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"

    print(f"✓ Output contains only finite values (no NaN/Inf)")


# ============================================================================
# TEST: EDGE CASES
# ============================================================================

def test_kernel_size_1(device):
    """
    Test standard conv with kernel_size=1 (pointwise conv).

    Test Configuration:
    - Kernel size: 1
    - Padding: 0
    - Should behave like 1×1×1 convolution
    """
    conv_block = StandardConv3DBlock(
        in_channels=32,
        out_channels=64,
        kernel_size=1,
        padding=0,
        stride=1
    ).to(device)

    x = torch.randn(1, 32, 16, 32, 32).to(device)

    with torch.no_grad():
        output = conv_block(x)

    # Should preserve spatial dimensions
    assert output.shape == (1, 64, 16, 32, 32), \
        f"Shape mismatch for kernel=1: {output.shape}"

    print(f"✓ Kernel size=1 works correctly (pointwise convolution)")


def test_small_spatial_dimensions(device):
    """
    Test standard conv with very small spatial dimensions.

    Test Configuration:
    - Spatial: 2×2×2 (very small)
    """
    conv_block = StandardConv3DBlock(
        in_channels=16,
        out_channels=32,
        kernel_size=3,
        padding=1,
        stride=1
    ).to(device)

    x = torch.randn(1, 16, 2, 2, 2).to(device)

    with torch.no_grad():
        output = conv_block(x)

    assert output.shape == (1, 32, 2, 2, 2), \
        f"Shape mismatch for small dims: {output.shape}"

    print(f"✓ Small spatial dimensions (2, 2, 2) handled correctly")


def test_large_kernel_size(device):
    """
    Test standard conv with large kernel size.

    Test Configuration:
    - Kernel size: 5
    - Padding: 2 (to preserve dimensions)
    """
    conv_block = StandardConv3DBlock(
        in_channels=32,
        out_channels=64,
        kernel_size=5,
        padding=2,
        stride=1
    ).to(device)

    x = torch.randn(1, 32, 16, 32, 32).to(device)

    with torch.no_grad():
        output = conv_block(x)

    # Should preserve spatial dimensions with appropriate padding
    assert output.shape == (1, 64, 16, 32, 32), \
        f"Shape mismatch for kernel=5: {output.shape}"

    print(f"✓ Large kernel size=5 works correctly")


# ============================================================================
# TEST: DETERMINISTIC OUTPUT
# ============================================================================

def test_deterministic_output(device):
    """
    Test that same input produces same output in eval mode.

    Test Configuration:
    - Input channels: 32
    - Output channels: 64
    """
    conv_block = StandardConv3DBlock(
        in_channels=32,
        out_channels=64,
        kernel_size=3,
        padding=1
    ).to(device)

    conv_block.eval()

    x = torch.randn(1, 32, 8, 16, 16).to(device)

    with torch.no_grad():
        output1 = conv_block(x)
        output2 = conv_block(x)

    assert torch.allclose(output1, output2), \
        "Non-deterministic output in eval mode"

    print(f"✓ Output is deterministic in eval mode")


# ============================================================================
# TEST: DIFFERENT PADDING MODES
# ============================================================================

@pytest.mark.parametrize("padding,expected_size_change", [
    (0, -2),   # No padding: output smaller by 2 per dimension
    (1, 0),    # Same padding: output same size
    (2, 2),    # Padding=2: output larger by 2 per dimension
])
def test_different_paddings(padding, expected_size_change, device):
    """
    Test different padding values and their effect on output size.

    Test Configuration:
    - Kernel size: 3
    - Stride: 1
    - Padding: {padding}
    - Expected size change: {expected_size_change}
    """
    conv_block = StandardConv3DBlock(
        in_channels=16,
        out_channels=32,
        kernel_size=3,
        padding=padding,
        stride=1
    ).to(device)

    D, H, W = 16, 32, 32
    x = torch.randn(1, 16, D, H, W).to(device)

    with torch.no_grad():
        output = conv_block(x)

    # Calculate expected output size
    # Formula: (Input + 2*padding - kernel) / stride + 1
    expected_d = (D + 2 * padding - 3) // 1 + 1
    expected_h = (H + 2 * padding - 3) // 1 + 1
    expected_w = (W + 2 * padding - 3) // 1 + 1

    assert output.shape == (1, 32, expected_d, expected_h, expected_w), \
        f"Shape mismatch with padding={padding}: {output.shape}"

    print(f"✓ Padding={padding}: ({D},{H},{W}) → ({expected_d},{expected_h},{expected_w})")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
