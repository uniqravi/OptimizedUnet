"""
Tests for MobileNetV3-UNet.

Tests:
1. Forward pass with different input sizes
2. Skip connection shapes
3. Parameter count
4. Gradient flow
"""

try:
    import pytest
    HAS_PYTEST = True
except ImportError:
    HAS_PYTEST = False

import torch
import torch.nn as nn

from model.mobilenetv3_unet import (
    MobileNetV3UNet,
    mobilenetv3_unet_small,
    mobilenetv3_unet_large,
    LightweightDecoder3D
)


class TestLightweightDecoder:
    """Test lightweight decoder block."""

    def test_decoder_output_shape(self):
        """Test decoder output shape."""
        decoder = LightweightDecoder3D(
            in_channels=80,
            skip_channels=40,
            out_channels=40,
            upsample_stride=2
        )

        x = torch.randn(1, 80, 4, 8, 8)
        skip = torch.randn(1, 40, 8, 16, 16)

        out = decoder(x, skip)

        expected_shape = (1, 40, 8, 16, 16)
        assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"
        print(f"✅ LightweightDecoder output shape: {out.shape}")

    def test_decoder_gradient_flow(self):
        """Test gradients flow through decoder."""
        decoder = LightweightDecoder3D(
            in_channels=80,
            skip_channels=40,
            out_channels=40
        )

        x = torch.randn(1, 80, 4, 8, 8, requires_grad=True)
        skip = torch.randn(1, 40, 8, 16, 16, requires_grad=True)

        out = decoder(x, skip)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None, "Input should have gradients"
        assert skip.grad is not None, "Skip should have gradients"
        print(f"✅ LightweightDecoder gradient flow test passed")


class TestMobileNetV3UNet:
    """Test MobileNetV3-UNet model."""

    def test_small_variant_shape(self):
        """Test MobileNetV3-UNet Small forward pass."""
        model = mobilenetv3_unet_small(num_classes=2)
        x = torch.randn(1, 1, 32, 64, 64)  # Smaller input for faster test

        out = model(x)

        expected_shape = (1, 2, 32, 64, 64)
        assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"
        print(f"✅ MobileNetV3-UNet Small output shape: {out.shape}")

    def test_large_variant_shape(self):
        """Test MobileNetV3-UNet Large forward pass."""
        model = mobilenetv3_unet_large(num_classes=2)
        x = torch.randn(1, 1, 32, 64, 64)

        out = model(x)

        expected_shape = (1, 2, 32, 64, 64)
        assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"
        print(f"✅ MobileNetV3-UNet Large output shape: {out.shape}")

    def test_parameter_count(self):
        """Test parameter count for Small and Large variants."""
        model_small = mobilenetv3_unet_small(num_classes=2)
        model_large = mobilenetv3_unet_large(num_classes=2)

        params_small = sum(p.numel() for p in model_small.parameters())
        params_large = sum(p.numel() for p in model_large.parameters())

        print(f"✅ MobileNetV3-UNet Small parameters: {params_small:,}")
        print(f"✅ MobileNetV3-UNet Large parameters: {params_large:,}")

        # Large should have more parameters than Small
        assert params_large > params_small, "Large should have more params than Small"

        # Both should be relatively lightweight (< 10M params)
        assert params_small < 5_000_000, f"Small variant too large: {params_small:,} params"
        assert params_large < 10_000_000, f"Large variant too large: {params_large:,} params"

    def test_gradient_flow(self):
        """Test gradients flow through entire network."""
        model = mobilenetv3_unet_small(num_classes=2)
        x = torch.randn(1, 1, 32, 64, 64, requires_grad=True)

        out = model(x)
        loss = out.sum()
        loss.backward()

        assert x.grad is not None, "Input should have gradients"
        assert not torch.isnan(x.grad).any(), "Gradients should not contain NaN"
        print(f"✅ MobileNetV3-UNet gradient flow test passed")

    def test_custom_config(self):
        """Test custom configuration."""
        model = MobileNetV3UNet(
            in_channels=1,
            num_classes=3,  # Multi-class segmentation
            encoder_channels=(16, 24, 32),
            decoder_channels=(24, 16),
            num_blocks_per_stage=(1, 1, 2),
            expansion_ratios=(1, 3, 4),
            stem_channels=16
        )

        x = torch.randn(1, 1, 32, 64, 64)
        out = model(x)

        expected_shape = (1, 3, 32, 64, 64)
        assert out.shape == expected_shape, f"Expected {expected_shape}, got {out.shape}"
        print(f"✅ Custom MobileNetV3-UNet output shape: {out.shape}")

    def test_patch_vs_full_volume(self):
        """Test model works with both patch and full volume sizes."""
        model = mobilenetv3_unet_small(num_classes=2)

        # Patch size
        x_patch = torch.randn(1, 1, 64, 128, 128)
        out_patch = model(x_patch)
        assert out_patch.shape == (1, 2, 64, 128, 128)
        print(f"✅ Patch input: {x_patch.shape} → Output: {out_patch.shape}")

        # Note: Full volume test commented out due to memory constraints
        # x_full = torch.randn(1, 1, 125, 448, 448)
        # out_full = model(x_full)
        # assert out_full.shape == (1, 2, 125, 448, 448)


if __name__ == "__main__":
    print("Testing MobileNetV3-UNet for 3D Medical Image Segmentation")
    print("=" * 80)

    # Test Decoder
    print("\n--- Testing Lightweight Decoder ---")
    test_decoder = TestLightweightDecoder()
    test_decoder.test_decoder_output_shape()
    test_decoder.test_decoder_gradient_flow()

    # Test MobileNetV3-UNet
    print("\n--- Testing MobileNetV3-UNet ---")
    test_unet = TestMobileNetV3UNet()
    test_unet.test_small_variant_shape()
    test_unet.test_large_variant_shape()
    test_unet.test_parameter_count()
    test_unet.test_gradient_flow()
    test_unet.test_custom_config()
    test_unet.test_patch_vs_full_volume()

    print("\n" + "=" * 80)
    print("✅ All MobileNetV3-UNet tests passed!")
