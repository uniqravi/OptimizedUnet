"""
Test suite for Depthwise Separable Upsampling modules.

This module tests:
1. DepthWiseSeparableConvTranspose3D (learnable transposed convolution)
2. DepthWiseSeparableUpsample3D (interpolation + conv)
3. Factory method create_depthwise_upsample

Tests verify:
1. Correct output shapes with upsampling
2. Both methods work correctly
3. Factory pattern creates correct instances
4. Compatibility with decoder dimensions
5. Gradient flow
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.network_building_block.dw_sep_conv_transpose import (
    BaseDepthWiseUpsample3D,
    DepthWiseSeparableConvTranspose3D,
    DepthWiseSeparableUpsample3D
)


class TestDepthWiseSeparableConvTranspose3D:
    """Test cases for DepthWiseSeparableConvTranspose3D (transposed convolution)."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========== Test 1: Basic 2x Upsampling ==========
    def test_2x_upsampling(self, device):
        """Test that stride=2 doubles all spatial dimensions."""
        batch_size = 2
        in_channels = 64
        out_channels = 32
        depth, height, width = 16, 56, 56

        # Create upsampling layer
        upsample = DepthWiseSeparableConvTranspose3D(
            in_channels, out_channels, stride=2
        ).to(device)

        # Input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = upsample(x)

        # Verify output shape - all dimensions should double
        expected_shape = (batch_size, out_channels, depth * 2, height * 2, width * 2)
        assert output.shape == expected_shape, \
            f"Expected {expected_shape}, got {output.shape}"

    # ========== Test 2: All Decoder Stages ==========
    @pytest.mark.parametrize("stage_config", [
        # (in_ch, out_ch, D, H, W, exp_D, exp_H, exp_W)
        (64, 32, 16, 56, 56, 32, 112, 112),   # Stage 4' → 3'
        (32, 16, 32, 112, 112, 64, 224, 224),  # Stage 3' → 2'
        (16, 8, 64, 224, 224, 128, 448, 448),  # Stage 2' → 1'
    ])
    def test_decoder_stages(self, stage_config, device):
        """Test decoder upsampling for all stages."""
        in_ch, out_ch, D, H, W, exp_D, exp_H, exp_W = stage_config
        batch_size = 1

        upsample = DepthWiseSeparableConvTranspose3D(
            in_ch, out_ch, stride=2
        ).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W).to(device)
        output = upsample(x)

        expected_shape = (batch_size, out_ch, exp_D, exp_H, exp_W)
        assert output.shape == expected_shape, \
            f"Stage ({in_ch}→{out_ch}): Expected {expected_shape}, got {output.shape}"

    # ========== Test 3: Gradient Flow ==========
    def test_gradient_flow(self, device):
        """Test that gradients flow through the module."""
        batch_size = 2
        in_channels = 32
        out_channels = 16
        depth, height, width = 16, 32, 32

        upsample = DepthWiseSeparableConvTranspose3D(
            in_channels, out_channels, stride=2
        ).to(device)

        x = torch.randn(batch_size, in_channels, depth, height, width,
                       requires_grad=True).to(device)

        output = upsample(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None, "No gradient computed"
        assert not torch.isnan(x.grad).any(), "NaN in gradients"
        assert not torch.isinf(x.grad).any(), "Inf in gradients"

    # ========== Test 4: Parameters Check ==========
    def test_has_parameters(self, device):
        """Test that the module has learnable parameters."""
        upsample = DepthWiseSeparableConvTranspose3D(64, 32).to(device)

        num_params = sum(p.numel() for p in upsample.parameters())
        assert num_params > 0, "Module has no parameters"

        trainable_params = sum(p.numel() for p in upsample.parameters()
                              if p.requires_grad)
        assert trainable_params > 0, "No trainable parameters"

        print(f"\nDepthWiseSeparableConvTranspose3D (64→32): {num_params:,} parameters")

    # ========== Test 5: Output Values are Finite ==========
    def test_output_is_finite(self, device):
        """Test that output contains no NaN or Inf."""
        upsample = DepthWiseSeparableConvTranspose3D(32, 16).to(device)
        upsample.eval()

        x = torch.randn(1, 32, 16, 32, 32).to(device)

        with torch.no_grad():
            output = upsample(x)

        assert not torch.isnan(output).any(), "Output contains NaN"
        assert not torch.isinf(output).any(), "Output contains Inf"

    # ========== Test 6: FLOPs Calculation - Basic ==========
    def test_flops_basic(self, device):
        """Test basic FLOPs calculation for transposed convolution."""
        in_ch, out_ch = 64, 32
        kernel_size, stride, padding = 2, 2, 0
        D, H, W = 16, 56, 56

        upsample = DepthWiseSeparableConvTranspose3D(
            in_ch, out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        ).to(device)

        # Calculate FLOPs
        input_shape = (1, in_ch, D, H, W)
        flops = upsample.calculate_flops(input_shape)

        # Manual calculation
        # Output size for transpose conv: output = (input - 1) * stride - 2 * padding + kernel + output_padding
        D_out = (D - 1) * stride - 2 * padding + kernel_size + 0
        H_out = (H - 1) * stride - 2 * padding + kernel_size + 0
        W_out = (W - 1) * stride - 2 * padding + kernel_size + 0

        # Pointwise: C_in * C_out * D_in * H_in * W_in
        pointwise_flops = in_ch * out_ch * D * H * W

        # Depthwise transpose: K^3 * C_out * D_out * H_out * W_out
        depthwise_flops = kernel_size**3 * out_ch * D_out * H_out * W_out

        expected_flops = pointwise_flops + depthwise_flops

        assert flops == expected_flops, \
            f"FLOPs mismatch: calculated {flops}, expected {expected_flops}"

        print(f"\nFLOPs Breakdown (64→32, K=2, S=2, {D}×{H}×{W}):")
        print(f"  Input:      ({D}, {H}, {W})")
        print(f"  Output:     ({D_out}, {H_out}, {W_out})")
        print(f"  Pointwise:  {pointwise_flops:,}")
        print(f"  Depthwise:  {depthwise_flops:,}")
        print(f"  Total:      {flops:,}")

    # ========== Test 7: FLOPs - Various Configurations ==========
    @pytest.mark.parametrize("config", [
        # (in_ch, out_ch, kernel_size, stride, padding, D, H, W)
        (64, 32, 2, 2, 0, 16, 56, 56),      # Standard decoder stage
        (32, 16, 2, 2, 0, 32, 112, 112),    # Larger spatial dims
        (128, 64, 2, 2, 0, 8, 28, 28),      # Deep bottleneck
        (64, 32, 4, 2, 1, 16, 56, 56),      # Larger kernel
        (32, 16, 3, 2, 0, 32, 64, 64),      # Odd kernel size
    ])
    def test_flops_various_configs(self, config, device):
        """Test FLOPs calculation for various configurations."""
        in_ch, out_ch, k, s, p, D, H, W = config

        upsample = DepthWiseSeparableConvTranspose3D(
            in_ch, out_ch,
            kernel_size=k,
            stride=s,
            padding=p
        ).to(device)

        input_shape = (1, in_ch, D, H, W)
        flops = upsample.calculate_flops(input_shape)

        # Calculate output dimensions
        D_out = (D - 1) * s - 2 * p + k
        H_out = (H - 1) * s - 2 * p + k
        W_out = (W - 1) * s - 2 * p + k

        # Manual calculation
        pointwise = in_ch * out_ch * D * H * W
        depthwise = k**3 * out_ch * D_out * H_out * W_out
        expected = pointwise + depthwise

        assert flops == expected, f"Config {config}: FLOPs {flops} != {expected}"

        print(f"{in_ch}→{out_ch}, K={k}, S={s}: {flops:,} FLOPs, "
              f"In:({D},{H},{W}) Out:({D_out},{H_out},{W_out})")

    # ========== Test 8: FLOPs Reduction vs Standard Transpose ==========
    def test_flops_reduction_vs_standard_transpose(self):
        """Compare FLOPs: depthwise separable vs standard transposed convolution."""
        in_ch, out_ch = 64, 32
        k_size, stride = 2, 2
        D, H, W = 16, 56, 56

        # Depthwise separable FLOPs
        upsample_dw = DepthWiseSeparableConvTranspose3D(in_ch, out_ch, kernel_size=k_size, stride=stride)
        flops_dw = upsample_dw.calculate_flops((1, in_ch, D, H, W))

        # Standard transposed conv FLOPs
        # Output size: (16-1)*2+2 = 32, (56-1)*2+2 = 112
        D_out = (D - 1) * stride + k_size
        H_out = (H - 1) * stride + k_size
        W_out = (W - 1) * stride + k_size

        # Standard: K^3 * C_in * C_out * D_out * H_out * W_out
        flops_standard = k_size**3 * in_ch * out_ch * D_out * H_out * W_out

        reduction_ratio = flops_standard / flops_dw

        print(f"\n=== FLOPs Comparison (64→32, K=2, S=2, {D}×{H}×{W}) ===")
        print(f"Standard Transpose:       {flops_standard:,} FLOPs")
        print(f"Depthwise Sep Transpose:  {flops_dw:,} FLOPs")
        print(f"Reduction:                {reduction_ratio:.2f}x")

        # Depthwise separable should be more efficient
        assert flops_dw < flops_standard, "Depthwise should have fewer FLOPs"
        assert reduction_ratio > 1.5, f"Expected >1.5x reduction, got {reduction_ratio:.2f}x"

    # ========== Test 9: FLOPs with Output Padding ==========
    def test_flops_with_output_padding(self, device):
        """Test FLOPs calculation with output_padding parameter."""
        in_ch, out_ch = 64, 32
        k, s, p, op = 2, 2, 0, 1  # output_padding = 1
        D, H, W = 16, 56, 56

        upsample = DepthWiseSeparableConvTranspose3D(
            in_ch, out_ch,
            kernel_size=k,
            stride=s,
            padding=p,
            output_padding=op
        ).to(device)

        input_shape = (1, in_ch, D, H, W)
        flops = upsample.calculate_flops(input_shape)

        # Calculate output with output_padding
        D_out = (D - 1) * s - 2 * p + k + op
        H_out = (H - 1) * s - 2 * p + k + op
        W_out = (W - 1) * s - 2 * p + k + op

        # Manual calculation
        pointwise = in_ch * out_ch * D * H * W
        depthwise = k**3 * out_ch * D_out * H_out * W_out
        expected = pointwise + depthwise

        assert flops == expected, f"FLOPs {flops} != {expected} (with output_padding)"

        print(f"\nWith output_padding={op}:")
        print(f"  Output shape: ({D_out}, {H_out}, {W_out})")
        print(f"  Total FLOPs:  {flops:,}")


class TestDepthWiseSeparableUpsample3D:
    """Test cases for DepthWiseSeparableUpsample3D (interpolation)."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========== Test 1: Basic 2x Upsampling ==========
    def test_2x_upsampling(self, device):
        """Test that scale_factor=2 doubles all spatial dimensions."""
        batch_size = 2
        in_channels = 64
        out_channels = 32
        depth, height, width = 16, 56, 56

        # Create upsampling layer
        upsample = DepthWiseSeparableUpsample3D(
            in_channels, out_channels, scale_factor=2
        ).to(device)

        # Input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = upsample(x)

        # Verify output shape - all dimensions should double
        expected_shape = (batch_size, out_channels, depth * 2, height * 2, width * 2)
        assert output.shape == expected_shape, \
            f"Expected {expected_shape}, got {output.shape}"

    # ========== Test 2: All Decoder Stages ==========
    @pytest.mark.parametrize("stage_config", [
        # (in_ch, out_ch, D, H, W, exp_D, exp_H, exp_W)
        (64, 32, 16, 56, 56, 32, 112, 112),   # Stage 4' → 3'
        (32, 16, 32, 112, 112, 64, 224, 224),  # Stage 3' → 2'
        (16, 8, 64, 224, 224, 128, 448, 448),  # Stage 2' → 1'
    ])
    def test_decoder_stages(self, stage_config, device):
        """Test decoder upsampling for all stages."""
        in_ch, out_ch, D, H, W, exp_D, exp_H, exp_W = stage_config
        batch_size = 1

        upsample = DepthWiseSeparableUpsample3D(
            in_ch, out_ch, scale_factor=2
        ).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W).to(device)
        output = upsample(x)

        expected_shape = (batch_size, out_ch, exp_D, exp_H, exp_W)
        assert output.shape == expected_shape, \
            f"Stage ({in_ch}→{out_ch}): Expected {expected_shape}, got {output.shape}"

    # ========== Test 3: Gradient Flow ==========
    def test_gradient_flow(self, device):
        """Test that gradients flow through the module."""
        batch_size = 2
        in_channels = 32
        out_channels = 16
        depth, height, width = 16, 32, 32

        upsample = DepthWiseSeparableUpsample3D(
            in_channels, out_channels, scale_factor=2
        ).to(device)

        x = torch.randn(batch_size, in_channels, depth, height, width,
                       requires_grad=True).to(device)

        output = upsample(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None, "No gradient computed"
        assert not torch.isnan(x.grad).any(), "NaN in gradients"
        assert not torch.isinf(x.grad).any(), "Inf in gradients"

    # ========== Test 4: Parameters Check ==========
    def test_has_parameters(self, device):
        """Test that the module has learnable parameters."""
        upsample = DepthWiseSeparableUpsample3D(64, 32).to(device)

        num_params = sum(p.numel() for p in upsample.parameters())
        assert num_params > 0, "Module has no parameters"

        trainable_params = sum(p.numel() for p in upsample.parameters()
                              if p.requires_grad)
        assert trainable_params > 0, "No trainable parameters"

        print(f"\nDepthWiseSeparableUpsample3D (64→32): {num_params:,} parameters")


class TestFactoryMethod:
    """Test cases for factory method create_depthwise_upsample."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========== Test 1: Factory Creates Transpose Convolution ==========
    def test_factory_transpose(self, device):
        """Test factory creates DepthWiseSeparableConvTranspose3D."""
        upsample = BaseDepthWiseUpsample3D.create_depthwise_upsample(
            64, 32, method='transpose', stride=2
        ).to(device)

        assert isinstance(upsample, DepthWiseSeparableConvTranspose3D), \
            "Factory did not create DepthWiseSeparableConvTranspose3D"

        # Test forward pass
        x = torch.randn(1, 64, 16, 56, 56).to(device)
        output = upsample(x)
        assert output.shape == (1, 32, 32, 112, 112), "Incorrect output shape"

    # ========== Test 2: Factory Creates Interpolation Upsample ==========
    def test_factory_interpolate(self, device):
        """Test factory creates DepthWiseSeparableUpsample3D."""
        upsample = BaseDepthWiseUpsample3D.create_depthwise_upsample(
            64, 32, method='interpolate', scale_factor=2
        ).to(device)

        assert isinstance(upsample, DepthWiseSeparableUpsample3D), \
            "Factory did not create DepthWiseSeparableUpsample3D"

        # Test forward pass
        x = torch.randn(1, 64, 16, 56, 56).to(device)
        output = upsample(x)
        assert output.shape == (1, 32, 32, 112, 112), "Incorrect output shape"

    # ========== Test 3: Factory Raises Error for Invalid Method ==========
    def test_factory_invalid_method(self, device):
        """Test factory raises ValueError for unknown method."""
        with pytest.raises(ValueError, match="Unknown upsampling method"):
            BaseDepthWiseUpsample3D.create_depthwise_upsample(
                64, 32, method='invalid_method'
            )

    # ========== Test 4: Both Methods Produce Same Shape ==========
    def test_both_methods_same_shape(self, device):
        """Test that both methods produce the same output shape."""
        in_ch, out_ch = 64, 32
        D, H, W = 16, 56, 56

        x = torch.randn(1, in_ch, D, H, W).to(device)

        # Transpose convolution
        up_transpose = BaseDepthWiseUpsample3D.create_depthwise_upsample(
            in_ch, out_ch, method='transpose', stride=2
        ).to(device)
        out_transpose = up_transpose(x)

        # Interpolation
        up_interpolate = BaseDepthWiseUpsample3D.create_depthwise_upsample(
            in_ch, out_ch, method='interpolate', scale_factor=2
        ).to(device)
        out_interpolate = up_interpolate(x)

        assert out_transpose.shape == out_interpolate.shape, \
            f"Shape mismatch: transpose {out_transpose.shape} vs interpolate {out_interpolate.shape}"

        print(f"\nBoth methods produce shape: {out_transpose.shape}")


class TestComparisonWithStandardConvTranspose:
    """Compare depthwise separable with standard transposed convolution."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_parameter_efficiency(self, device):
        """Compare parameter count: depthwise vs standard."""
        in_ch, out_ch = 64, 32

        # Depthwise separable
        dw_upsample = DepthWiseSeparableConvTranspose3D(in_ch, out_ch).to(device)
        dw_params = sum(p.numel() for p in dw_upsample.parameters())

        # Standard transposed convolution
        standard_upsample = nn.Sequential(
            nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.PReLU()
        ).to(device)
        standard_params = sum(p.numel() for p in standard_upsample.parameters())

        ratio = standard_params / dw_params

        print(f"\n=== Parameter Comparison (64→32) ===")
        print(f"Depthwise Separable: {dw_params:,} parameters")
        print(f"Standard:            {standard_params:,} parameters")
        print(f"Ratio (Standard/DW): {ratio:.2f}x")

        assert dw_params < standard_params, "Depthwise not more efficient!"


class TestIntegration:
    """Integration tests for decoder pipeline."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_full_decoder_pipeline(self, device):
        """Test sequential upsampling through decoder stages."""
        batch_size = 1

        # Decoder stages (reverse of encoder)
        # Start from bottleneck: (B, 64, 16, 56, 56)
        stages = [
            (64, 32),  # Stage 4' → 3'
            (32, 16),  # Stage 3' → 2'
            (16, 8),   # Stage 2' → 1'
        ]

        x = torch.randn(batch_size, 64, 16, 56, 56).to(device)

        expected_shapes = [
            (batch_size, 32, 32, 112, 112),
            (batch_size, 16, 64, 224, 224),
            (batch_size, 8, 128, 448, 448),
        ]

        for idx, (in_ch, out_ch) in enumerate(stages):
            upsample = BaseDepthWiseUpsample3D.create_depthwise_upsample(
                in_ch, out_ch, method='transpose', stride=2
            ).to(device)

            x = upsample(x)

            assert x.shape == expected_shapes[idx], \
                f"Stage {idx+1}: Expected {expected_shapes[idx]}, got {x.shape}"

        print(f"\nSuccessfully upsampled through all 3 decoder stages")
        print(f"Final output shape: {x.shape}")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
