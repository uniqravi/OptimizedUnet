"""
Test suite for SeEncoderStage class.

This module tests the SeEncoderStage encoder block which combines
DepthWiseSeparableConv3D and SqueezeExtensionBlock3D.

Tests verify:
1. Correct output shapes with different input sizes
2. Stride functionality for downsampling
3. Channel transformation
4. Compatibility with MRI image dimensions (125, 448, 448)
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.unet_architecture.se_encoder_stage import SeEncoderStage


class TestSeEncoderStage:
    """Test cases for SeEncoderStage module."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========== Test 1: Basic Functionality with stride=1 ==========
    def test_output_shape_no_stride(self, device):
        """
        Test that output shape matches input shape when stride=1.
        Only channels should change.
        """
        batch_size = 2
        in_channels = 4
        out_channels = 8
        depth, height, width = 32, 64, 64

        # Create model
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        expected_shape = (batch_size, out_channels, depth, height, width)
        assert output.shape == expected_shape, \
            f"Expected shape {expected_shape}, got {output.shape}"

    # ========== Test 2: Downsampling with stride=2 ==========
    def test_output_shape_with_stride_2(self, device):
        """
        Test that spatial dimensions are halved when stride=2.
        """
        batch_size = 2
        in_channels = 8
        out_channels = 16
        depth, height, width = 64, 128, 128

        # Create model with stride=2
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=2
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape - spatial dims should be halved
        expected_shape = (batch_size, out_channels, depth // 2, height // 2, width // 2)
        assert output.shape == expected_shape, \
            f"Expected shape {expected_shape}, got {output.shape}"

    # ========== Test 3: MRI Image Dimensions (Real Use Case) ==========
    def test_mri_image_dimensions_stage1(self, device):
        """
        Test with actual MRI dimensions: (125, 448, 448)
        Stage 1: 1 channel -> 4 channels, no downsampling
        """
        batch_size = 1
        in_channels = 1
        out_channels = 4
        depth, height, width = 125, 448, 448

        # Create model
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1
        ).to(device)

        # Create input tensor (simulating MRI image)
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        expected_shape = (batch_size, out_channels, depth, height, width)
        assert output.shape == expected_shape, \
            f"Expected shape {expected_shape}, got {output.shape}"

    def test_mri_image_dimensions_stage2(self, device):
        """
        Test with MRI dimensions for Stage 2.
        Stage 2: 4 channels -> 8 channels, stride=2 for downsampling
        Input: (B, 4, 125, 448, 448)
        Output: (B, 8, 63, 224, 224)

        Note: Conv output = floor((input + 2*padding - kernel_size) / stride) + 1
        For input=125, padding=1, kernel=3, stride=2:
          (125 + 2*1 - 3) / 2 + 1 = 125/2 + 1 = 62.5 + 1 = 63
        """
        batch_size = 1
        in_channels = 4
        out_channels = 8
        depth, height, width = 125, 448, 448

        # Create model with stride=2
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=2
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        # Use the actual conv formula: floor((input + 2*padding - kernel_size) / stride) + 1
        # For kernel_size=3, padding=1, stride=2
        expected_depth = (depth + 2*1 - 3) // 2 + 1  # (125 + 2 - 3) // 2 + 1 = 63
        expected_height = (height + 2*1 - 3) // 2 + 1  # (448 + 2 - 3) // 2 + 1 = 224
        expected_width = (width + 2*1 - 3) // 2 + 1  # (448 + 2 - 3) // 2 + 1 = 224
        expected_shape = (batch_size, out_channels, expected_depth, expected_height, expected_width)

        assert output.shape == expected_shape, \
            f"Expected shape {expected_shape}, got {output.shape}"

    # ========== Test 4: All Encoder Stages (4 stages with even dimensions) ==========
    @pytest.mark.parametrize("stage_config", [
        # (in_ch, out_ch, D, H, W, stride, expected_D, expected_H, expected_W)
        # Using even dimensions so stride=2 divides cleanly
        (4, 8, 128, 448, 448, 1, 128, 448, 448),   # Stage 1: no downsampling
        (8, 16, 128, 448, 448, 2, 64, 224, 224),   # Stage 2: downsample by 2
        (16, 32, 64, 224, 224, 2, 32, 112, 112),   # Stage 3: downsample by 2
        (32, 64, 32, 112, 112, 2, 16, 56, 56),     # Stage 4: downsample by 2 (bottleneck)
    ])
    def test_all_encoder_stages(self, stage_config, device):
        """
        Test all 4 encoder stages with even dimensions for clean division.
        """
        in_ch, out_ch, D, H, W, stride, exp_D, exp_H, exp_W = stage_config
        batch_size = 1

        # Create model
        model = SeEncoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_ch, D, H, W).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        expected_shape = (batch_size, out_ch, exp_D, exp_H, exp_W)
        assert output.shape == expected_shape, \
            f"Stage ({in_ch}->{out_ch}, stride={stride}): Expected {expected_shape}, got {output.shape}"

    # ========== Test 5: Different Batch Sizes ==========
    @pytest.mark.parametrize("batch_size", [1, 2, 4, 8])
    def test_different_batch_sizes(self, batch_size, device):
        """
        Test that the model works correctly with different batch sizes.
        """
        in_channels = 8
        out_channels = 16
        depth, height, width = 32, 64, 64

        # Create model
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        expected_shape = (batch_size, out_channels, depth, height, width)
        assert output.shape == expected_shape, \
            f"Batch size {batch_size}: Expected {expected_shape}, got {output.shape}"

    # ========== Test 6: Custom Reduction Ratio ==========
    @pytest.mark.parametrize("reduction_ratio", [4, 8, 16, 32])
    def test_custom_reduction_ratio(self, reduction_ratio, device):
        """
        Test that different SE block reduction ratios work correctly.
        """
        batch_size = 2
        in_channels = 16
        out_channels = 32
        depth, height, width = 16, 32, 32

        # Create model with custom reduction ratio
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1,
            reduction_ratio=reduction_ratio
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        expected_shape = (batch_size, out_channels, depth, height, width)
        assert output.shape == expected_shape, \
            f"Reduction ratio {reduction_ratio}: Expected {expected_shape}, got {output.shape}"

    # ========== Test 7: Gradient Flow ==========
    def test_gradient_flow(self, device):
        """
        Test that gradients can flow through the module.
        """
        batch_size = 2
        in_channels = 4
        out_channels = 8
        depth, height, width = 16, 32, 32

        # Create model
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1
        ).to(device)

        # Create input tensor with gradient tracking
        x = torch.randn(batch_size, in_channels, depth, height, width, requires_grad=True).to(device)

        # Forward pass
        output = model(x)

        # Create dummy loss
        loss = output.sum()

        # Backward pass
        loss.backward()

        # Check that gradients exist
        assert x.grad is not None, "No gradient computed for input"
        assert not torch.isnan(x.grad).any(), "NaN in gradients"
        assert not torch.isinf(x.grad).any(), "Inf in gradients"

    # ========== Test 8: Model Parameters ==========
    def test_model_has_parameters(self, device):
        """
        Test that the model has learnable parameters.
        """
        model = SeEncoderStage(
            in_ch=4,
            out_ch=8,
            stride=1
        ).to(device)

        # Count parameters
        num_params = sum(p.numel() for p in model.parameters())
        assert num_params > 0, "Model has no parameters"

        # Check that parameters require gradients
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert trainable_params > 0, "Model has no trainable parameters"

    # ========== Test 9: Output Range ==========
    def test_output_values_are_finite(self, device):
        """
        Test that output values are finite (no NaN or Inf).
        """
        batch_size = 2
        in_channels = 4
        out_channels = 8
        depth, height, width = 16, 32, 32

        # Create model
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1
        ).to(device)

        # Set model to eval mode to ensure consistent behavior
        model.eval()

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        with torch.no_grad():
            output = model(x)

        # Check for NaN and Inf
        assert not torch.isnan(output).any(), "Output contains NaN values"
        assert not torch.isinf(output).any(), "Output contains Inf values"

    # ========== Test 10: Different Kernel Sizes ==========
    @pytest.mark.parametrize("kernel_size", [3, 5, 7])
    def test_different_kernel_sizes(self, kernel_size, device):
        """
        Test that different kernel sizes work correctly.
        """
        batch_size = 2
        in_channels = 4
        out_channels = 8
        depth, height, width = 32, 64, 64

        # Create model with custom kernel size
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1,
            kernel_size=kernel_size
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape (should be same as input for stride=1)
        expected_shape = (batch_size, out_channels, depth, height, width)
        assert output.shape == expected_shape, \
            f"Kernel size {kernel_size}: Expected {expected_shape}, got {output.shape}"

    # ========== Test 11: Memory Efficiency Test ==========
    def test_memory_usage_small_input(self, device):
        """
        Test with small input to ensure model can run on limited memory.
        """
        batch_size = 1
        in_channels = 1
        out_channels = 4
        # Small patch size
        depth, height, width = 32, 96, 96

        # Create model
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        expected_shape = (batch_size, out_channels, depth, height, width)
        assert output.shape == expected_shape, \
            f"Expected shape {expected_shape}, got {output.shape}"

    # ========== Test 12: Consistency Test ==========
    def test_deterministic_output_in_eval_mode(self, device):
        """
        Test that the model produces consistent output in eval mode.
        """
        batch_size = 2
        in_channels = 4
        out_channels = 8
        depth, height, width = 16, 32, 32

        # Create model
        model = SeEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1
        ).to(device)

        # Set to eval mode
        model.eval()

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Two forward passes
        with torch.no_grad():
            output1 = model(x)
            output2 = model(x)

        # Outputs should be identical in eval mode
        assert torch.allclose(output1, output2), \
            "Model produces different outputs for same input in eval mode"

    # ========== Test 13: Comprehensive Gradient Flow ==========
    @pytest.mark.parametrize("config", [
        (16, 32, 16, 32, 32, 1),   # (in_ch, out_ch, D, H, W, stride)
        (32, 64, 8, 16, 16, 2),
    ])
    def test_gradient_flow_comprehensive(self, config, device):
        """
        Comprehensive gradient flow test verifying all component gradients.
        """
        in_ch, out_ch, D, H, W, stride = config
        batch_size = 2

        stage = SeEncoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W, requires_grad=True).to(device)

        # Forward pass
        output = stage(x)
        loss = output.sum()
        loss.backward()

        # Check input gradients
        assert x.grad is not None, "No gradient for input"
        assert not torch.isnan(x.grad).any(), "NaN in input gradients"
        assert not torch.isinf(x.grad).any(), "Inf in input gradients"

        # Count parameters in each component
        dw_conv_params = sum(1 for _ in stage.dw_conv.named_parameters())
        se_block_params = sum(1 for _ in stage.se_block.named_parameters())

        # Check all parameter gradients
        for name, param in stage.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ Encoder stage gradient flow verified ({in_ch}→{out_ch}, stride={stride})")
        print(f"  DW Conv params: {dw_conv_params}, SE block params: {se_block_params}")

    # ========== Test 14: FLOPs Calculation ==========
    @pytest.mark.parametrize("config", [
        (16, 32, 16, 32, 32, 1),   # (in_ch, out_ch, D, H, W, stride)
        (32, 64, 8, 16, 16, 2),
        (64, 128, 16, 56, 56, 2),
    ])
    def test_flops_encoder_stage(self, config, device):
        """Test FLOPs calculation for encoder stage."""
        in_ch, out_ch, D, H, W, stride = config

        stage = SeEncoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        input_shape = (1, in_ch, D, H, W)
        flops = stage.calculate_flops(input_shape)

        # Get component FLOPs
        dw_conv_flops = stage.dw_conv.calculate_flops(input_shape)

        # Calculate output shape for SE block
        padding = 3 // 2
        d_out = (D + 2 * padding - 3) // stride + 1
        h_out = (H + 2 * padding - 3) // stride + 1
        w_out = (W + 2 * padding - 3) // stride + 1
        conv_output_shape = (1, out_ch, d_out, h_out, w_out)
        se_flops = stage.se_block.calculate_flops(conv_output_shape)

        expected_flops = dw_conv_flops + se_flops

        assert flops == expected_flops, \
            f"FLOPs mismatch: {flops:,} != {expected_flops:,}"

        print(f"\n=== Encoder Stage FLOPs ({in_ch}→{out_ch}, stride={stride}) ===")
        print(f"DW Conv FLOPs: {dw_conv_flops:,} ({100*dw_conv_flops/flops:.1f}%)")
        print(f"SE Block FLOPs: {se_flops:,} ({100*se_flops/flops:.1f}%)")
        print(f"Total FLOPs:    {flops:,} (100.0%)")

    # ========== Test 15: Gradient Magnitude Check ==========
    def test_gradient_magnitude(self, device):
        """Test gradient magnitudes are reasonable."""
        stage = SeEncoderStage(
            in_ch=32,
            out_ch=64,
            stride=1
        ).to(device)

        x = torch.randn(2, 32, 16, 32, 32, requires_grad=True).to(device)

        # Forward pass
        output = stage(x)
        loss = output.sum()
        loss.backward()

        # Check gradient magnitude
        grad_norm = x.grad.norm().item()

        assert grad_norm > 0, "Zero gradient detected"
        assert grad_norm < 1e6, f"Gradient too large: {grad_norm:.2e}"
        assert not torch.isnan(torch.tensor(grad_norm)), "NaN gradient norm"

        print(f"✓ Gradient magnitude check passed")
        print(f"  Input gradient norm: {grad_norm:.4f}")

        # Check all parameter gradients are finite
        for name, param in stage.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ All parameter gradients verified")


# ========== Integration Tests ==========
class TestSeEncoderStageIntegration:
    """Integration tests for SeEncoderStage in a multi-stage encoder."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_sequential_encoder_stages(self, device):
        """
        Test chaining multiple SeEncoderStage modules to simulate full encoder.
        Uses 4 stages with even dimensions for clean downsampling.
        """
        batch_size = 1

        # Define 4 encoder stages
        stages = [
            (4, 8, 1),    # Stage 1: no downsampling
            (8, 16, 2),   # Stage 2: downsample by 2
            (16, 32, 2),  # Stage 3: downsample by 2
            (32, 64, 2),  # Stage 4: downsample by 2 (bottleneck)
        ]

        # Initial input with even dimensions (stem would convert MRI 125->128)
        x = torch.randn(batch_size, 4, 128, 448, 448).to(device)

        # Expected shapes after each stage
        expected_shapes = [
            (batch_size, 8, 128, 448, 448),   # Stage 1: no downsampling
            (batch_size, 16, 64, 224, 224),   # Stage 2: /2
            (batch_size, 32, 32, 112, 112),   # Stage 3: /2
            (batch_size, 64, 16, 56, 56),     # Stage 4: /2
        ]

        # Pass through all stages
        for idx, (in_ch, out_ch, stride) in enumerate(stages):
            stage = SeEncoderStage(in_ch=in_ch, out_ch=out_ch, stride=stride).to(device)
            x = stage(x)

            assert x.shape == expected_shapes[idx], \
                f"Stage {idx+1}: Expected {expected_shapes[idx]}, got {x.shape}"

        print(f"\nSuccessfully passed through all 4 encoder stages")
        print(f"Final output shape: {x.shape}")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
