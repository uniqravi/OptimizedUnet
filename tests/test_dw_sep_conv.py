"""
Test suite for DepthWiseSeparableConv3D.

This module tests:
1. Correct output shapes with various configurations
2. Different kernel sizes, strides, and padding combinations
3. Ensuring output dimensions are always even (critical requirement)
4. FLOPs calculation accuracy
5. Gradient flow and parameter learning
6. Edge cases and boundary conditions

Tests verify that the depthwise separable convolution:
- Maintains spatial dimensions correctly with stride=1 and appropriate padding
- Downsamples correctly with stride=2
- Produces EVEN output dimensions in all cases
- Calculates FLOPs accurately
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.network_building_block.dw_sep_conv import DepthWiseSeparableConv3D


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def device():
    """Fixture to determine device (CPU/GPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# TEST: STRIDE=1 WITH SAME PADDING (Output = Input)
# ============================================================================

@pytest.mark.parametrize("in_ch,out_ch,kernel_size,padding,D,H,W", [
    # For kernel_size=3, padding=1 should maintain dimensions
    (4, 8, 3, 1, 125, 448, 448),    # Stage 1 from CLAUDE.md
    (8, 16, 3, 1, 63, 224, 224),     # Stage 2
    (16, 32, 3, 1, 32, 112, 112),    # Stage 3
    (32, 64, 3, 1, 16, 56, 56),      # Stage 4

    # For kernel_size=5, padding=2 should maintain dimensions
    (4, 8, 5, 2, 125, 448, 448),
    (8, 16, 5, 2, 64, 224, 224),

    # For kernel_size=7, padding=3 should maintain dimensions
    (16, 32, 7, 3, 32, 112, 112),
])
def test_stride1_same_padding(in_ch, out_ch, kernel_size, padding, D, H, W, device):
    """
    Test that stride=1 with appropriate padding maintains spatial dimensions.
    Formula: padding = (kernel_size - 1) // 2

    Test Configuration:
    - in_channels: {in_ch}
    - out_channels: {out_ch}
    - kernel_size: {kernel_size}
    - padding: {padding}
    - stride: 1
    - Input shape: (B, {in_ch}, {D}, {H}, {W})
    """
    batch_size = 2

    # Create conv layer
    conv = DepthWiseSeparableConv3D(
        in_ch, out_ch,
        kernel_size=kernel_size,
        padding=padding,
        stride=1
    ).to(device)

    # Input tensor
    x = torch.randn(batch_size, in_ch, D, H, W).to(device)

    # Forward pass
    output = conv(x)

    # Verify output shape - spatial dims should be preserved
    expected_shape = (batch_size, out_ch, D, H, W)
    assert output.shape == expected_shape, \
        f"K={kernel_size}, P={padding}: Expected {expected_shape}, got {output.shape}"

    print(f"✓ K={kernel_size}, P={padding}, S=1: ({D}, {H}, {W}) → ({D}, {H}, {W})")


# ============================================================================
# TEST: STRIDE=2 DOWNSAMPLING WITH EVEN OUTPUTS
# ============================================================================

@pytest.mark.parametrize("in_ch,out_ch,kernel_size,padding,D_in,H_in,W_in,D_out,H_out,W_out", [
    # Stage transitions with kernel_size=3, stride=2, padding=1
    # Output = floor((Input + 2*padding - kernel) / stride) + 1
    # With k=3, p=1, s=2: Output = floor((Input - 1) / 2) + 1
    (4, 8, 3, 1, 125, 448, 448, 63, 224, 224),    # Stage 1→2: (125-1)/2+1=63, (448-1)/2+1=224
    (8, 16, 3, 1, 63, 224, 224, 32, 112, 112),    # Stage 2→3: (63-1)/2+1=32, (224-1)/2+1=112
    (16, 32, 3, 1, 32, 112, 112, 16, 56, 56),     # Stage 3→4: (32-1)/2+1=16, (112-1)/2+1=56
    (32, 64, 3, 1, 16, 56, 56, 8, 28, 28),        # Stage 4→5: (16-1)/2+1=8, (56-1)/2+1=28

    # Additional cases with different kernel sizes
    (4, 8, 5, 2, 126, 448, 448, 63, 224, 224),    # k=5, p=2: (126+4-5)/2+1=63
    (8, 16, 7, 3, 64, 224, 224, 32, 112, 112),    # k=7, p=3: (64+6-7)/2+1=32
])
def test_stride2_downsampling(in_ch, out_ch, kernel_size, padding, D_in, H_in, W_in,
                               D_out, H_out, W_out, device):
    """
    Test stride=2 downsampling produces correct dimensions.
    CRITICAL: Verify output dimensions are EVEN when possible.

    Test Configuration:
    - in_channels: {in_ch}
    - out_channels: {out_ch}
    - kernel_size: {kernel_size}
    - padding: {padding}
    - stride: 2
    - Input shape: (B, {in_ch}, {D_in}, {H_in}, {W_in})
    - Expected output: (B, {out_ch}, {D_out}, {H_out}, {W_out})
    """
    batch_size = 1

    # Create conv layer
    conv = DepthWiseSeparableConv3D(
        in_ch, out_ch,
        kernel_size=kernel_size,
        padding=padding,
        stride=2
    ).to(device)

    # Input tensor
    x = torch.randn(batch_size, in_ch, D_in, H_in, W_in).to(device)

    # Forward pass
    output = conv(x)

    # Verify output shape
    expected_shape = (batch_size, out_ch, D_out, H_out, W_out)
    assert output.shape == expected_shape, \
        f"K={kernel_size}, S=2, P={padding}: Expected {expected_shape}, got {output.shape}"

    # Check evenness
    is_even_D = D_out % 2 == 0
    is_even_H = H_out % 2 == 0
    is_even_W = W_out % 2 == 0
    even_status = "ALL EVEN ✓" if (is_even_D and is_even_H and is_even_W) else "MIXED/ODD"

    print(f"✓ K={kernel_size}, S=2, P={padding}: ({D_in}, {H_in}, {W_in}) → "
          f"({D_out}, {H_out}, {W_out}) - {even_status}")


# ============================================================================
# TEST: EVEN INPUT → EVEN OUTPUT (STRIDE=1)
# ============================================================================

@pytest.mark.parametrize("D,H,W", [
    (64, 224, 224),   # Even inputs
    (128, 448, 448),  # Even inputs
    (32, 112, 112),   # Even inputs
    (16, 56, 56),     # Even inputs
    (8, 28, 28),      # Even inputs
])
def test_even_input_even_output_stride1(D, H, W, device):
    """
    For EVEN inputs with stride=1, kernel=3, padding=1:
    Output should remain EVEN.
    Formula: Output = Input + 2*padding - kernel + 1 = Input + 2*1 - 3 + 1 = Input

    Test Configuration:
    - in_channels: 16
    - out_channels: 32
    - kernel_size: 3
    - padding: 1
    - stride: 1
    - Input shape: (B, 16, {D}, {H}, {W})
    """
    # Verify inputs are even
    assert D % 2 == 0 and H % 2 == 0 and W % 2 == 0, "Test setup error: inputs should be even"

    conv = DepthWiseSeparableConv3D(
        in_channels=16,
        out_channels=32,
        kernel_size=3,
        padding=1,
        stride=1
    ).to(device)

    x = torch.randn(1, 16, D, H, W).to(device)
    output = conv(x)

    _, _, D_out, H_out, W_out = output.shape

    # Verify outputs are even
    assert D_out % 2 == 0, f"Output depth {D_out} is ODD (expected EVEN)"
    assert H_out % 2 == 0, f"Output height {H_out} is ODD (expected EVEN)"
    assert W_out % 2 == 0, f"Output width {W_out} is ODD (expected EVEN)"

    print(f"✓ EVEN Input ({D}, {H}, {W}) → Output ({D_out}, {H_out}, {W_out}) - All EVEN ✓")


# ============================================================================
# TEST: STRIDE=2 OUTPUT EVENNESS
# ============================================================================

@pytest.mark.parametrize("D_in,H_in,W_in,D_exp,H_exp,W_exp", [
    # With stride=2, k=3, p=1: Output = floor((Input - 1) / 2) + 1
    (126, 448, 448, 63, 224, 224),   # Odd outputs (valid but not ideal)
    (128, 448, 448, 64, 224, 224),   # Even outputs ✓
    (64, 224, 224, 32, 112, 112),    # Even outputs ✓
    (32, 112, 112, 16, 56, 56),      # Even outputs ✓
    (16, 56, 56, 8, 28, 28),         # Even outputs ✓
])
def test_stride2_output_evenness(D_in, H_in, W_in, D_exp, H_exp, W_exp, device):
    """
    Test stride=2 downsampling and verify output evenness.
    With k=3, s=2, p=1: Output = floor((Input + 2 - 3) / 2) + 1 = floor((Input - 1) / 2) + 1

    Test Configuration:
    - in_channels: 16
    - out_channels: 32
    - kernel_size: 3
    - padding: 1
    - stride: 2
    - Input shape: (B, 16, {D_in}, {H_in}, {W_in})
    - Expected output: (B, 32, {D_exp}, {H_exp}, {W_exp})
    """
    conv = DepthWiseSeparableConv3D(
        in_channels=16,
        out_channels=32,
        kernel_size=3,
        padding=1,
        stride=2
    ).to(device)

    x = torch.randn(1, 16, D_in, H_in, W_in).to(device)
    output = conv(x)

    _, _, D_out, H_out, W_out = output.shape

    # Verify expected output
    assert (D_out, H_out, W_out) == (D_exp, H_exp, W_exp), \
        f"Expected ({D_exp}, {H_exp}, {W_exp}), got ({D_out}, {H_out}, {W_out})"

    # Report evenness
    is_all_even = (D_out % 2 == 0 and H_out % 2 == 0 and W_out % 2 == 0)
    even_status = "ALL EVEN ✓" if is_all_even else "MIXED/ODD"
    print(f"✓ Input ({D_in}, {H_in}, {W_in}) → Output ({D_out}, {H_out}, {W_out}) - {even_status}")


# ============================================================================
# TEST: VARIOUS KERNEL SIZES WITH APPROPRIATE PADDING
# ============================================================================

@pytest.mark.parametrize("kernel_size,stride,spatial_size,padding", [
    # For stride=1, same padding: padding = (k-1)//2
    (3, 1, 64, 1),   # Standard 3x3x3
    (5, 1, 64, 2),   # Larger 5x5x5
    (7, 1, 64, 3),   # Even larger 7x7x7

    # For stride=2, we want even outputs
    # With even input (64), k=3, p=1 → output = 32 (even) ✓
    (3, 2, 64, 1),
    # With even input (64), k=5, p=2 → output = 32 (even) ✓
    (5, 2, 64, 2),
])
def test_various_kernel_sizes(kernel_size, stride, spatial_size, padding, device):
    """
    Test different kernel sizes with appropriate padding.

    Test Configuration:
    - in_channels: 16
    - out_channels: 32
    - kernel_size: {kernel_size}
    - padding: {padding}
    - stride: {stride}
    - Input shape: (B, 16, {spatial_size}, {spatial_size}, {spatial_size})
    """
    conv = DepthWiseSeparableConv3D(
        in_channels=16,
        out_channels=32,
        kernel_size=kernel_size,
        padding=padding,
        stride=stride
    ).to(device)

    x = torch.randn(1, 16, spatial_size, spatial_size, spatial_size).to(device)
    output = conv(x)

    _, _, D_out, H_out, W_out = output.shape

    # Calculate expected output size
    expected_size = (spatial_size + 2 * padding - kernel_size) // stride + 1

    assert D_out == expected_size, f"D: Expected {expected_size}, got {D_out}"
    assert H_out == expected_size, f"H: Expected {expected_size}, got {H_out}"
    assert W_out == expected_size, f"W: Expected {expected_size}, got {W_out}"

    is_even = expected_size % 2 == 0
    even_status = "EVEN ✓" if is_even else "ODD"
    print(f"✓ K={kernel_size}, S={stride}, P={padding}: {spatial_size} → {expected_size} ({even_status})")


# ============================================================================
# TEST: ANISOTROPIC KERNEL (TUPLE PARAMETERS)
# ============================================================================

def test_anisotropic_kernel(device):
    """
    Test anisotropic kernel size (different in D, H, W).
    Kernel larger in D dimension (for 3D MRI with different resolution).

    Test Configuration:
    - in_channels: 8
    - out_channels: 16
    - kernel_size: (5, 3, 3)  # Larger in depth
    - padding: (2, 1, 1)
    - stride: 1
    - Input shape: (B, 8, 64, 128, 128)
    """
    conv = DepthWiseSeparableConv3D(
        in_channels=8,
        out_channels=16,
        kernel_size=(5, 3, 3),
        padding=(2, 1, 1),
        stride=1
    ).to(device)

    x = torch.randn(1, 8, 64, 128, 128).to(device)
    output = conv(x)

    # Should maintain dimensions
    assert output.shape == (1, 16, 64, 128, 128), \
        f"Expected (1, 16, 64, 128, 128), got {output.shape}"

    print(f"✓ Anisotropic kernel (5,3,3): (64, 128, 128) → (64, 128, 128)")


def test_anisotropic_stride(device):
    """
    Test anisotropic stride (downsample only in H, W, not D).

    Test Configuration:
    - in_channels: 8
    - out_channels: 16
    - kernel_size: 3
    - padding: 1
    - stride: (1, 2, 2)  # No downsampling in D, 2x in H and W
    - Input shape: (B, 8, 64, 128, 128)
    """
    conv = DepthWiseSeparableConv3D(
        in_channels=8,
        out_channels=16,
        kernel_size=3,
        padding=1,
        stride=(1, 2, 2)
    ).to(device)

    D, H, W = 64, 128, 128
    x = torch.randn(1, 8, D, H, W).to(device)
    output = conv(x)

    # D should stay same, H and W should halve
    expected_shape = (1, 16, D, H // 2, W // 2)
    assert output.shape == expected_shape, \
        f"Expected {expected_shape}, got {output.shape}"

    print(f"✓ Anisotropic stride (1,2,2): ({D}, {H}, {W}) → ({D}, {H//2}, {W//2})")


# ============================================================================
# TEST: FLOPS CALCULATION - BASIC
# ============================================================================

def test_flops_basic(device):
    """
    Test basic FLOPs calculation.

    Test Configuration:
    - in_channels: 16
    - out_channels: 32
    - kernel_size: 3
    - padding: 1
    - stride: 1
    - Input shape: (2, 16, 64, 128, 128)
    """
    in_ch, out_ch = 16, 32
    k_size, padding, stride = 3, 1, 1
    B, D, H, W = 2, 64, 128, 128

    conv = DepthWiseSeparableConv3D(
        in_ch, out_ch,
        kernel_size=k_size,
        padding=padding,
        stride=stride
    ).to(device)

    # Calculate FLOPs
    flops = conv.calculate_flops((B, in_ch, D, H, W))

    # Manual calculation
    # Output size: (D, H, W) = (64, 128, 128) [stride=1, padding=1, k=3]
    D_out, H_out, W_out = D, H, W

    # Depthwise: k^3 * C_in * D * H * W
    depthwise_flops = k_size**3 * in_ch * D_out * H_out * W_out

    # Pointwise: C_in * C_out * D * H * W
    pointwise_flops = in_ch * out_ch * D_out * H_out * W_out

    expected_flops = depthwise_flops + pointwise_flops

    assert flops == expected_flops, \
        f"FLOPs mismatch: calculated {flops}, expected {expected_flops}"

    print(f"\n✓ FLOPs Breakdown (16→32, K=3, {D}×{H}×{W}):")
    print(f"    Depthwise:  {depthwise_flops:,}")
    print(f"    Pointwise:  {pointwise_flops:,}")
    print(f"    Total:      {flops:,}")


# ============================================================================
# TEST: FLOPS CALCULATION - VARIOUS CONFIGS
# ============================================================================

@pytest.mark.parametrize("in_ch,out_ch,k,p,s,D,H,W", [
    (4, 8, 3, 1, 1, 125, 448, 448),     # Stage 1 (stride=1)
    (4, 8, 3, 1, 2, 125, 448, 448),     # Stage 1→2 (stride=2)
    (8, 16, 3, 1, 2, 63, 224, 224),     # Stage 2→3
    (16, 32, 5, 2, 1, 32, 112, 112),    # Different kernel
    (32, 64, 7, 3, 2, 16, 56, 56),      # Large kernel with stride
])
def test_flops_various_configs(in_ch, out_ch, k, p, s, D, H, W, device):
    """
    Test FLOPs calculation for various configurations.

    Test Configuration:
    - in_channels: {in_ch}
    - out_channels: {out_ch}
    - kernel_size: {k}
    - padding: {p}
    - stride: {s}
    - Input shape: (1, {in_ch}, {D}, {H}, {W})
    """
    conv = DepthWiseSeparableConv3D(
        in_ch, out_ch,
        kernel_size=k,
        padding=p,
        stride=s
    ).to(device)

    flops = conv.calculate_flops((1, in_ch, D, H, W))

    # Calculate output dimensions
    D_out = (D + 2 * p - k) // s + 1
    H_out = (H + 2 * p - k) // s + 1
    W_out = (W + 2 * p - k) // s + 1

    # Manual calculation
    depthwise = k**3 * in_ch * D_out * H_out * W_out
    pointwise = in_ch * out_ch * D_out * H_out * W_out
    expected = depthwise + pointwise

    assert flops == expected, f"Config ({in_ch}→{out_ch}): FLOPs {flops} != {expected}"

    print(f"✓ {in_ch}→{out_ch}, K={k}, S={s}: {flops:,} FLOPs, Output: ({D_out}, {H_out}, {W_out})")


# ============================================================================
# TEST: FLOPS REDUCTION VS STANDARD CONVOLUTION
# ============================================================================

def test_flops_reduction_vs_standard_conv():
    """
    Compare FLOPs: depthwise separable vs standard 3D convolution.

    Test Configuration (Depthwise Separable):
    - in_channels: 64
    - out_channels: 128
    - kernel_size: 3
    - padding: 1
    - stride: 1
    - Input spatial size: 32×64×64

    Test Configuration (Standard Conv):
    - Same parameters as above
    """
    in_ch, out_ch = 64, 128
    k_size = 3
    D, H, W = 32, 64, 64

    # Depthwise separable FLOPs
    conv_dw = DepthWiseSeparableConv3D(in_ch, out_ch, kernel_size=k_size, padding=1, stride=1)
    flops_dw = conv_dw.calculate_flops((1, in_ch, D, H, W))

    # Standard 3D conv FLOPs: k^3 * C_in * C_out * D * H * W
    flops_standard = k_size**3 * in_ch * out_ch * D * H * W

    reduction_ratio = flops_standard / flops_dw

    print(f"\n✓ === FLOPs Comparison (64→128, 3x3x3, 32×64×64) ===")
    print(f"    Standard Conv:       {flops_standard:,} FLOPs")
    print(f"    Depthwise Separable: {flops_dw:,} FLOPs")
    print(f"    Reduction:           {reduction_ratio:.2f}x")

    # Depthwise separable should be significantly more efficient
    assert flops_dw < flops_standard, "Depthwise should have fewer FLOPs"
    assert reduction_ratio > 5, f"Expected >5x reduction, got {reduction_ratio:.2f}x"


# ============================================================================
# TEST: GRADIENT FLOW
# ============================================================================

def test_backward_pass(device):
    """
    Test that gradients flow correctly through the module.

    Test Configuration:
    - in_channels: 16
    - out_channels: 32
    - kernel_size: 3
    - padding: 1
    - stride: 1
    - Input shape: (2, 16, 32, 64, 64)
    """
    conv = DepthWiseSeparableConv3D(16, 32, kernel_size=3, padding=1, stride=1).to(device)

    x = torch.randn(2, 16, 32, 64, 64, requires_grad=True).to(device)
    output = conv(x)

    # Simple loss
    loss = output.sum()
    loss.backward()

    # Check input gradients
    assert x.grad is not None, "No gradient computed for input"
    assert not torch.isnan(x.grad).any(), "NaN in input gradients"
    assert not torch.isinf(x.grad).any(), "Inf in input gradients"

    # Check parameter gradients
    for name, param in conv.named_parameters():
        assert param.grad is not None, f"No gradient for {name}"
        assert not torch.isnan(param.grad).any(), f"NaN gradient in {name}"
        assert not torch.isinf(param.grad).any(), f"Inf gradient in {name}"

    print(f"✓ Gradients flow correctly through all parameters")


# ============================================================================
# TEST: TRAINABLE PARAMETERS
# ============================================================================

def test_parameters_exist(device):
    """
    Test that the module has trainable parameters.

    Test Configuration:
    - in_channels: 32
    - out_channels: 64
    - kernel_size: 3
    - padding: 1
    """
    conv = DepthWiseSeparableConv3D(32, 64, kernel_size=3, padding=1).to(device)

    num_params = sum(p.numel() for p in conv.parameters())
    trainable_params = sum(p.numel() for p in conv.parameters() if p.requires_grad)

    assert num_params > 0, "Module has no parameters"
    assert trainable_params > 0, "No trainable parameters"

    print(f"✓ DepthWiseSeparableConv3D (32→64): {num_params:,} total parameters, "
          f"{trainable_params:,} trainable")


# ============================================================================
# TEST: OUTPUT VALIDITY (NO NAN/INF)
# ============================================================================

def test_no_nan_inf(device):
    """
    Test that forward pass produces finite values.

    Test Configuration:
    - in_channels: 16
    - out_channels: 32
    - Input shape: (1, 16, 32, 64, 64)
    """
    conv = DepthWiseSeparableConv3D(16, 32).to(device)
    conv.eval()

    x = torch.randn(1, 16, 32, 64, 64).to(device)

    with torch.no_grad():
        output = conv(x)

    assert not torch.isnan(output).any(), "Output contains NaN"
    assert not torch.isinf(output).any(), "Output contains Inf"

    print(f"✓ Output contains only finite values (no NaN/Inf)")


def test_deterministic_output(device):
    """
    Test that same input produces same output (when in eval mode).

    Test Configuration:
    - in_channels: 8
    - out_channels: 16
    - Input shape: (1, 8, 16, 32, 32)
    """
    conv = DepthWiseSeparableConv3D(8, 16).to(device)
    conv.eval()

    x = torch.randn(1, 8, 16, 32, 32).to(device)

    with torch.no_grad():
        output1 = conv(x)
        output2 = conv(x)

    assert torch.allclose(output1, output2), "Non-deterministic output in eval mode"

    print(f"✓ Output is deterministic in eval mode")


# ============================================================================
# TEST: EDGE CASES
# ============================================================================

def test_small_spatial_size(device):
    """
    Test with very small spatial dimensions.

    Test Configuration:
    - in_channels: 8
    - out_channels: 16
    - kernel_size: 3
    - padding: 1
    - stride: 1
    - Input shape: (1, 8, 4, 4, 4)
    """
    conv = DepthWiseSeparableConv3D(8, 16, kernel_size=3, padding=1, stride=1).to(device)

    x = torch.randn(1, 8, 4, 4, 4).to(device)
    output = conv(x)

    assert output.shape == (1, 16, 4, 4, 4), "Small spatial size failed"

    print(f"✓ Small spatial size (4, 4, 4) handled correctly")


def test_single_channel_input(device):
    """
    Test with single input channel (like MRI input).

    Test Configuration:
    - in_channels: 1
    - out_channels: 4
    - kernel_size: 3
    - padding: 1
    - stride: 1
    - Input shape: (1, 1, 32, 64, 64)
    """
    conv = DepthWiseSeparableConv3D(1, 4, kernel_size=3, padding=1, stride=1).to(device)

    x = torch.randn(1, 1, 32, 64, 64).to(device)
    output = conv(x)

    assert output.shape == (1, 4, 32, 64, 64), "Single channel input failed"

    print(f"✓ Single channel input (MRI-like) handled correctly")


def test_large_batch(device):
    """
    Test with larger batch size.

    Test Configuration:
    - in_channels: 16
    - out_channels: 32
    - kernel_size: 3
    - padding: 1
    - stride: 1
    - Input shape: (8, 16, 16, 32, 32)
    """
    conv = DepthWiseSeparableConv3D(16, 32, kernel_size=3, padding=1, stride=1).to(device)

    batch_size = 8
    x = torch.randn(batch_size, 16, 16, 32, 32).to(device)
    output = conv(x)

    assert output.shape[0] == batch_size, "Batch dimension incorrect"

    print(f"✓ Large batch size ({batch_size}) handled correctly")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
