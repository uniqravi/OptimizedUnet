"""
Tests for MobileNetV3 building blocks.

Tests:
1. HardSwish activation function
2. HardSigmoid activation function
3. SqueezeExcite3D with h-sigmoid
4. InvertedResidual3D block
5. MobileNetV3Stage3D
"""

try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False
    # Mock pytest.mark.parametrize for standalone execution
    class MockPytest:
        class mark:
            @staticmethod
            def parametrize(argnames, argvalues):
                def decorator(func):
                    return func
                return decorator
    pytest = MockPytest()

import torch
import torch.nn as nn

from model.network_building_block.mobilenetv3_blocks import (
    HardSwish,
    HardSigmoid,
    SqueezeExcite3D,
    InvertedResidual3D,
    MobileNetV3Stage3D
)


class TestActivations:
    """Test h-swish and h-sigmoid activations."""

    def test_hard_swish_output_shape(self):
        """Test HardSwish preserves input shape."""
        hswish = HardSwish()
        x = torch.randn(2, 16, 8, 16, 16)
        out = hswish(x)

        assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"
        print(f"✅ HardSwish output shape: {out.shape}")

    def test_hard_swish_range(self):
        """Test HardSwish output values are in expected range."""
        hswish = HardSwish()

        # Test edge cases
        x_neg = torch.tensor([-10.0, -3.0, -1.0])
        x_pos = torch.tensor([0.0, 1.0, 3.0, 10.0])

        out_neg = hswish(x_neg)
        out_pos = hswish(x_pos)

        # h-swish(-3) should be close to 0
        assert torch.abs(out_neg[1]) < 0.01, f"h-swish(-3) should ≈ 0, got {out_neg[1]}"

        # h-swish(x) for x > 3 should ≈ x
        assert torch.abs(out_pos[-1] - 10.0) < 0.1, f"h-swish(10) should ≈ 10, got {out_pos[-1]}"

        print(f"✅ HardSwish range test passed")

    def test_hard_sigmoid_output_shape(self):
        """Test HardSigmoid preserves input shape."""
        hsigmoid = HardSigmoid()
        x = torch.randn(2, 16, 8, 16, 16)
        out = hsigmoid(x)

        assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"
        print(f"✅ HardSigmoid output shape: {out.shape}")

    def test_hard_sigmoid_range(self):
        """Test HardSigmoid output is in [0, 1] range."""
        hsigmoid = HardSigmoid()
        x = torch.randn(100, 16, 8, 16, 16)
        out = hsigmoid(x)

        assert (out >= 0).all(), "HardSigmoid output should be >= 0"
        assert (out <= 1).all(), "HardSigmoid output should be <= 1"
        print(f"✅ HardSigmoid range test passed: min={out.min():.3f}, max={out.max():.3f}")


class TestSqueezeExcite3D:
    """Test Squeeze-and-Excitation block."""

    def test_se_output_shape(self):
        """Test SE block preserves input shape."""
        se = SqueezeExcite3D(in_channels=16, reduction_ratio=4)
        x = torch.randn(2, 16, 8, 16, 16)
        out = se(x)

        assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"
        print(f"✅ SE block output shape: {out.shape}")

    def test_se_channel_attention(self):
        """Test SE block produces channel-wise scaling."""
        se = SqueezeExcite3D(in_channels=16, reduction_ratio=4)
        x = torch.randn(2, 16, 8, 16, 16)

        # Forward pass
        out = se(x)

        # Check that output is scaled version of input
        # (not just identity or zero)
        assert not torch.allclose(out, x), "SE should modulate input"
        assert not torch.allclose(out, torch.zeros_like(out)), "SE output should not be zero"
        print(f"✅ SE block channel attention test passed")

    def test_se_gradient_flow(self):
        """Test gradients flow through SE block."""
        se = SqueezeExcite3D(in_channels=16, reduction_ratio=4)
        x = torch.randn(2, 16, 8, 16, 16, requires_grad=True)

        out = se(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None, "Input should have gradients"
        assert not torch.isnan(x.grad).any(), "Gradients should not contain NaN"
        print(f"✅ SE block gradient flow test passed")


class TestInvertedResidual3D:
    """Test MobileNetV3 Inverted Residual block."""

    @pytest.mark.parametrize("stride,expected_spatial", [
        (1, (8, 16, 16)),
        (2, (4, 8, 8)),
    ])
    def test_inverted_residual_shape(self, stride, expected_spatial):
        """Test InvertedResidual3D output shape with different strides."""
        block = InvertedResidual3D(
            in_channels=16,
            out_channels=32,
            stride=stride,
            expansion_ratio=4,
            use_se=True
        )
        x = torch.randn(2, 16, 8, 16, 16)
        out = block(x)

        expected_shape = (2, 32, *expected_spatial)
        assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"
        print(f"✅ InvertedResidual3D (stride={stride}) output shape: {out.shape}")

    def test_inverted_residual_skip_connection(self):
        """Test skip connection when in_ch == out_ch and stride=1."""
        block = InvertedResidual3D(
            in_channels=32,
            out_channels=32,
            stride=1,
            expansion_ratio=4,
            use_se=True
        )

        # Check that block uses residual connection
        assert block.use_residual is True, "Should use residual when in_ch==out_ch and stride=1"

        x = torch.randn(2, 32, 8, 16, 16)
        out = block(x)

        # Output should not be identical to input (it's modified)
        assert not torch.allclose(out, x), "Output should differ from input"
        print(f"✅ InvertedResidual3D skip connection test passed")

    def test_inverted_residual_no_skip(self):
        """Test no skip connection when in_ch != out_ch or stride != 1."""
        # Case 1: Different channels
        block1 = InvertedResidual3D(
            in_channels=16,
            out_channels=32,
            stride=1
        )
        assert block1.use_residual is False, "Should NOT use residual when in_ch != out_ch"

        # Case 2: stride != 1
        block2 = InvertedResidual3D(
            in_channels=32,
            out_channels=32,
            stride=2
        )
        assert block2.use_residual is False, "Should NOT use residual when stride != 1"
        print(f"✅ InvertedResidual3D no-skip test passed")

    @pytest.mark.parametrize("activation", ['hswish', 'relu'])
    def test_inverted_residual_activations(self, activation):
        """Test different activation functions."""
        block = InvertedResidual3D(
            in_channels=16,
            out_channels=32,
            stride=2,
            activation=activation
        )
        x = torch.randn(2, 16, 8, 16, 16)
        out = block(x)

        assert out.shape == (2, 32, 4, 8, 8), f"Output shape mismatch for {activation}"
        print(f"✅ InvertedResidual3D with {activation} activation: {out.shape}")

    def test_inverted_residual_expansion_ratio(self):
        """Test different expansion ratios."""
        for ratio in [1, 3, 4, 6]:
            block = InvertedResidual3D(
                in_channels=16,
                out_channels=32,
                stride=2,
                expansion_ratio=ratio
            )
            x = torch.randn(2, 16, 8, 16, 16)
            out = block(x)

            assert out.shape == (2, 32, 4, 8, 8), f"Shape mismatch for expansion_ratio={ratio}"
            print(f"✅ InvertedResidual3D expansion_ratio={ratio}: {out.shape}")

    def test_inverted_residual_parameter_count(self):
        """Test parameter count is reasonable."""
        block = InvertedResidual3D(
            in_channels=16,
            out_channels=32,
            stride=2,
            expansion_ratio=4,
            use_se=True
        )

        total_params = sum(p.numel() for p in block.parameters())
        print(f"✅ InvertedResidual3D parameters: {total_params:,}")

        # Should be much smaller than standard conv
        # Standard conv3d(16, 32, kernel=3): 16×32×27 = 13,824 params
        # Depthwise separable should be much smaller
        assert total_params < 50000, f"Too many parameters: {total_params}"


class TestMobileNetV3Stage3D:
    """Test MobileNetV3 stage (multiple blocks)."""

    def test_stage_output_shape(self):
        """Test stage output shape."""
        stage = MobileNetV3Stage3D(
            in_channels=16,
            out_channels=32,
            num_blocks=3,
            stride=2,
            expansion_ratio=4,
            use_se=True
        )
        x = torch.randn(2, 16, 8, 16, 16)
        out = stage(x)

        expected_shape = (2, 32, 4, 8, 8)
        assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"
        print(f"✅ MobileNetV3Stage3D output shape: {out.shape}")

    def test_stage_num_blocks(self):
        """Test stage creates correct number of blocks."""
        for num_blocks in [1, 2, 3, 4]:
            stage = MobileNetV3Stage3D(
                in_channels=16,
                out_channels=32,
                num_blocks=num_blocks,
                stride=2
            )

            assert len(stage.blocks) == num_blocks, f"Expected {num_blocks} blocks, got {len(stage.blocks)}"
            print(f"✅ MobileNetV3Stage3D with {num_blocks} blocks created successfully")

    def test_stage_gradient_flow(self):
        """Test gradients flow through entire stage."""
        stage = MobileNetV3Stage3D(
            in_channels=16,
            out_channels=32,
            num_blocks=3,
            stride=2
        )
        x = torch.randn(2, 16, 8, 16, 16, requires_grad=True)

        out = stage(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None, "Input should have gradients"
        assert not torch.isnan(x.grad).any(), "Gradients should not contain NaN"
        print(f"✅ MobileNetV3Stage3D gradient flow test passed")

    def test_stage_parameter_count(self):
        """Test stage parameter count scales with num_blocks."""
        stage1 = MobileNetV3Stage3D(
            in_channels=16,
            out_channels=32,
            num_blocks=1,
            stride=2
        )
        stage3 = MobileNetV3Stage3D(
            in_channels=16,
            out_channels=32,
            num_blocks=3,
            stride=2
        )

        params1 = sum(p.numel() for p in stage1.parameters())
        params3 = sum(p.numel() for p in stage3.parameters())

        # Stage with 3 blocks should have more parameters than stage with 1 block
        assert params3 > params1, f"3-block stage ({params3}) should have more params than 1-block stage ({params1})"
        print(f"✅ MobileNetV3Stage3D parameters: 1-block={params1:,}, 3-block={params3:,}")


if __name__ == "__main__":
    print("Testing MobileNetV3 Building Blocks for 3D Medical Image Segmentation")
    print("=" * 80)

    # Test Activations
    print("\n--- Testing Activations ---")
    test_activations = TestActivations()
    test_activations.test_hard_swish_output_shape()
    test_activations.test_hard_swish_range()
    test_activations.test_hard_sigmoid_output_shape()
    test_activations.test_hard_sigmoid_range()

    # Test SE Block
    print("\n--- Testing Squeeze-and-Excitation ---")
    test_se = TestSqueezeExcite3D()
    test_se.test_se_output_shape()
    test_se.test_se_channel_attention()
    test_se.test_se_gradient_flow()

    # Test InvertedResidual
    print("\n--- Testing Inverted Residual Block ---")
    test_ir = TestInvertedResidual3D()
    test_ir.test_inverted_residual_shape(1, (8, 16, 16))
    test_ir.test_inverted_residual_shape(2, (4, 8, 8))
    test_ir.test_inverted_residual_skip_connection()
    test_ir.test_inverted_residual_no_skip()
    test_ir.test_inverted_residual_activations('hswish')
    test_ir.test_inverted_residual_activations('relu')
    test_ir.test_inverted_residual_expansion_ratio()
    test_ir.test_inverted_residual_parameter_count()

    # Test Stage
    print("\n--- Testing MobileNetV3 Stage ---")
    test_stage = TestMobileNetV3Stage3D()
    test_stage.test_stage_output_shape()
    test_stage.test_stage_num_blocks()
    test_stage.test_stage_gradient_flow()
    test_stage.test_stage_parameter_count()

    print("\n" + "=" * 80)
    print("✅ All MobileNetV3 building block tests passed!")
