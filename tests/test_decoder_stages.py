"""
Test suite for all three decoder stages:
1. SeDecoderStage (DepthWiseSeparableConvTranspose3D + SE)
2. GLENDecoderStage (DepthWiseSeparableConvTranspose3D + GELAN)
3. ChannelDepthDecoderStage (DepthWiseSeparableConvTranspose3D + ChannelDepth)

Tests verify:
1. Correct output shapes with upsampling
2. All decoder stages work correctly
3. Gradient flow
4. Parameter counts
5. Compatibility with encoder dimensions
6. Full decoder pipeline (multiple stages)
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.unet_architecture.se_decoder_stage import SeDecoderStage
from model.unet_architecture.gelan_decoder_stage import GLENDecoderStage
from model.unet_architecture.channel_depth_decoder_stage import ChannelDepthDecoderStage


class TestSeDecoderStage:
    """Test cases for SeDecoderStage."""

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

        # Create decoder stage
        decoder = SeDecoderStage(in_channels, out_channels, stride=2).to(device)

        # Input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = decoder(x)

        # Verify output shape - all dimensions should double
        expected_shape = (batch_size, out_channels, depth * 2, height * 2, width * 2)
        assert output.shape == expected_shape, \
            f"Expected {expected_shape}, got {output.shape}"

    # ========== Test 2: All Decoder Stages (reverse of encoder) ==========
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

        decoder = SeDecoderStage(in_ch, out_ch, stride=2).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W).to(device)
        output = decoder(x)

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

        decoder = SeDecoderStage(in_channels, out_channels, stride=2).to(device)

        x = torch.randn(batch_size, in_channels, depth, height, width,
                       requires_grad=True).to(device)

        output = decoder(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None, "No gradient computed"
        assert not torch.isnan(x.grad).any(), "NaN in gradients"
        assert not torch.isinf(x.grad).any(), "Inf in gradients"

    # ========== Test 4: Parameters Check ==========
    def test_has_parameters(self, device):
        """Test that the module has learnable parameters."""
        decoder = SeDecoderStage(64, 32).to(device)

        num_params = sum(p.numel() for p in decoder.parameters())
        assert num_params > 0, "Module has no parameters"

        trainable_params = sum(p.numel() for p in decoder.parameters()
                              if p.requires_grad)
        assert trainable_params > 0, "No trainable parameters"

        print(f"\nSeDecoderStage (64→32): {num_params:,} parameters")


class TestGLENDecoderStage:
    """Test cases for GLENDecoderStage."""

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

        # Create decoder stage
        decoder = GLENDecoderStage(in_channels, out_channels, stride=2).to(device)

        # Input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = decoder(x)

        # Verify output shape - all dimensions should double
        expected_shape = (batch_size, out_channels, depth * 2, height * 2, width * 2)
        assert output.shape == expected_shape, \
            f"Expected {expected_shape}, got {output.shape}"

    # ========== Test 2: All Decoder Stages ==========
    @pytest.mark.parametrize("stage_config", [
        # (in_ch, out_ch, D, H, W, exp_D, exp_H, exp_W)
        (64, 32, 16, 56, 56, 32, 112, 112),
        (32, 16, 32, 112, 112, 64, 224, 224),
        (16, 8, 64, 224, 224, 128, 448, 448),
    ])
    def test_decoder_stages(self, stage_config, device):
        """Test decoder upsampling for all stages."""
        in_ch, out_ch, D, H, W, exp_D, exp_H, exp_W = stage_config
        batch_size = 1

        decoder = GLENDecoderStage(in_ch, out_ch, stride=2).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W).to(device)
        output = decoder(x)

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

        decoder = GLENDecoderStage(in_channels, out_channels, stride=2).to(device)

        x = torch.randn(batch_size, in_channels, depth, height, width,
                       requires_grad=True).to(device)

        output = decoder(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None, "No gradient computed"
        assert not torch.isnan(x.grad).any(), "NaN in gradients"
        assert not torch.isinf(x.grad).any(), "Inf in gradients"

    # ========== Test 4: Parameters Check ==========
    def test_has_parameters(self, device):
        """Test that the module has learnable parameters."""
        decoder = GLENDecoderStage(64, 32).to(device)

        num_params = sum(p.numel() for p in decoder.parameters())
        assert num_params > 0, "Module has no parameters"

        trainable_params = sum(p.numel() for p in decoder.parameters()
                              if p.requires_grad)
        assert trainable_params > 0, "No trainable parameters"

        print(f"\nGLENDecoderStage (64→32): {num_params:,} parameters")

    # ========== Test 5: Has SPP Module ==========
    def test_has_spp(self, device):
        """Test that GELAN block contains SPP module."""
        decoder = GLENDecoderStage(64, 32).to(device)

        # Check if gelan_block has spp attribute
        assert hasattr(decoder.gelan_block, 'spp'), \
            "GLENDecoderStage should have SPP module"

        print("\nGLENDecoderStage has SPP module for multi-scale features")

    # ========== Test 6: Comprehensive Gradient Flow ==========
    @pytest.mark.parametrize("config", [
        (16, 8, 16, 32, 32, 2),   # (in_ch, out_ch, D, H, W, stride)
        (32, 16, 8, 16, 16, 2),
    ])
    def test_gradient_flow_comprehensive(self, config, device):
        """
        Comprehensive gradient flow test for GELAN decoder stage.
        Verifies gradients flow through both transpose conv and GELAN block.
        """
        in_ch, out_ch, D, H, W, stride = config
        batch_size = 2

        decoder = GLENDecoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W, requires_grad=True).to(device)

        # Forward pass
        output = decoder(x)
        loss = output.sum()
        loss.backward()

        # Check input gradients
        assert x.grad is not None, "No gradient for input"
        assert not torch.isnan(x.grad).any(), "NaN in input gradients"
        assert not torch.isinf(x.grad).any(), "Inf in input gradients"

        # Count parameters in each component
        transpose_params = sum(1 for _ in decoder.dw_transpose.named_parameters())
        gelan_params = sum(1 for _ in decoder.gelan_block.named_parameters())

        # Check all parameter gradients
        for name, param in decoder.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ Decoder stage gradient flow verified ({in_ch}→{out_ch}, stride={stride})")
        print(f"  Transpose params: {transpose_params}, GELAN params: {gelan_params}")

    # ========== Test 7: FLOPs Calculation ==========
    @pytest.mark.parametrize("config", [
        (16, 8, 16, 32, 32, 2),   # (in_ch, out_ch, D, H, W, stride)
        (32, 16, 8, 16, 16, 2),
        (64, 32, 16, 56, 56, 2),
    ])
    def test_flops_decoder_stage(self, config, device):
        """Test FLOPs calculation for GELAN decoder stage."""
        in_ch, out_ch, D, H, W, stride = config

        decoder = GLENDecoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        input_shape = (1, in_ch, D, H, W)
        flops = decoder.calculate_flops(input_shape)

        # Get component FLOPs
        transpose_flops = decoder.dw_transpose.calculate_flops(input_shape)

        # Calculate output shape for GELAN block
        d_out = (D - 1) * stride + 2
        h_out = (H - 1) * stride + 2
        w_out = (W - 1) * stride + 2
        transpose_output_shape = (1, out_ch, d_out, h_out, w_out)
        gelan_flops = decoder.gelan_block.calculate_flops(transpose_output_shape)

        expected_flops = transpose_flops + gelan_flops

        assert flops == expected_flops, \
            f"FLOPs mismatch: {flops:,} != {expected_flops:,}"

        print(f"\n=== Decoder Stage FLOPs ({in_ch}→{out_ch}, stride={stride}) ===")
        print(f"Transpose FLOPs: {transpose_flops:,} ({100*transpose_flops/flops:.1f}%)")
        print(f"GELAN FLOPs:     {gelan_flops:,} ({100*gelan_flops/flops:.1f}%)")
        print(f"Total FLOPs:     {flops:,} (100.0%)")

    # ========== Test 8: Gradient Magnitude Check ==========
    def test_gradient_magnitude(self, device):
        """Test gradient magnitudes are reasonable."""
        decoder = GLENDecoderStage(
            in_ch=32,
            out_ch=16,
            stride=2
        ).to(device)

        x = torch.randn(2, 32, 8, 16, 16, requires_grad=True).to(device)

        # Forward pass
        output = decoder(x)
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
        for name, param in decoder.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ All parameter gradients verified")


class TestChannelDepthDecoderStage:
    """Test cases for ChannelDepthDecoderStage."""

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

        # Create decoder stage
        decoder = ChannelDepthDecoderStage(in_channels, out_channels, stride=2).to(device)

        # Input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = decoder(x)

        # Verify output shape - all dimensions should double
        expected_shape = (batch_size, out_channels, depth * 2, height * 2, width * 2)
        assert output.shape == expected_shape, \
            f"Expected {expected_shape}, got {output.shape}"

    # ========== Test 2: All Decoder Stages ==========
    @pytest.mark.parametrize("stage_config", [
        # (in_ch, out_ch, D, H, W, exp_D, exp_H, exp_W)
        (64, 32, 16, 56, 56, 32, 112, 112),
        (32, 16, 32, 112, 112, 64, 224, 224),
        (16, 8, 64, 224, 224, 128, 448, 448),
    ])
    def test_decoder_stages(self, stage_config, device):
        """Test decoder upsampling for all stages."""
        in_ch, out_ch, D, H, W, exp_D, exp_H, exp_W = stage_config
        batch_size = 1

        decoder = ChannelDepthDecoderStage(in_ch, out_ch, stride=2).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W).to(device)
        output = decoder(x)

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

        decoder = ChannelDepthDecoderStage(in_channels, out_channels, stride=2).to(device)

        x = torch.randn(batch_size, in_channels, depth, height, width,
                       requires_grad=True).to(device)

        output = decoder(x)
        loss = output.sum()
        loss.backward()

        assert x.grad is not None, "No gradient computed"
        assert not torch.isnan(x.grad).any(), "NaN in gradients"
        assert not torch.isinf(x.grad).any(), "Inf in gradients"

    # ========== Test 4: Parameters Check ==========
    def test_has_parameters(self, device):
        """Test that the module has learnable parameters."""
        decoder = ChannelDepthDecoderStage(64, 32).to(device)

        num_params = sum(p.numel() for p in decoder.parameters())
        assert num_params > 0, "Module has no parameters"

        trainable_params = sum(p.numel() for p in decoder.parameters()
                              if p.requires_grad)
        assert trainable_params > 0, "No trainable parameters"

        print(f"\nChannelDepthDecoderStage (64→32): {num_params:,} parameters")

    # ========== Test 5: Gradient Flow - Attention Block ==========
    @pytest.mark.parametrize("config", [
        (64, 16, 32, 32, 16, 3),  # (channels, D, H, W, reduction, depth_kernel)
        (128, 8, 28, 28, 8, 5),
    ])
    def test_gradient_flow_attention_block(self, config, device):
        """
        Comprehensive gradient flow test for attention block.
        Verifies gradients flow through c_reduce, d_mix, c_expand.
        """
        channels, D, H, W, r, kd = config
        batch_size = 2

        # Create only the attention block
        from model.network_building_block.channel_depth_attention import ChannelDepthWiseSEBlock3D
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
        param_count = 0
        for name, param in block.named_parameters():
            if param.requires_grad:
                param_count += 1
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ Attention block gradient flow verified (C={channels}, r={r}, kd={kd})")
        print(f"  Parameters checked: {param_count}")

    # ========== Test 6: Gradient Flow - Decoder Stage ==========
    @pytest.mark.parametrize("config", [
        (16, 8, 16, 32, 32, 2),   # (in_ch, out_ch, D, H, W, stride)
        (32, 16, 8, 16, 16, 2),
    ])
    def test_gradient_flow_decoder_stage(self, config, device):
        """
        Comprehensive gradient flow test for decoder stage.
        Verifies gradients flow through both transpose conv and attention.
        """
        in_ch, out_ch, D, H, W, stride = config
        batch_size = 2

        decoder = ChannelDepthDecoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W, requires_grad=True).to(device)

        # Forward pass
        output = decoder(x)
        loss = output.sum()
        loss.backward()

        # Check input gradients
        assert x.grad is not None, "No gradient for input"
        assert not torch.isnan(x.grad).any(), "NaN in input gradients"
        assert not torch.isinf(x.grad).any(), "Inf in input gradients"

        # Count parameters in each component
        transpose_params = sum(1 for _ in decoder.dw_transpose.named_parameters())
        attention_params = sum(1 for _ in decoder.channel_depth_attention.named_parameters())

        # Check all parameter gradients
        for name, param in decoder.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ Decoder stage gradient flow verified ({in_ch}→{out_ch}, stride={stride})")
        print(f"  Transpose params: {transpose_params}, Attention params: {attention_params}")

    # ========== Test 7: FLOPs - Attention Block ==========
    @pytest.mark.parametrize("config", [
        (32, 16, 64, 64, 16, 3),  # (channels, D, H, W, r, kd)
        (64, 32, 112, 112, 16, 3),
        (128, 16, 56, 56, 8, 5),
    ])
    def test_flops_attention_block(self, config, device):
        """Test FLOPs calculation for attention block."""
        channels, D, H, W, r, kd = config

        from model.network_building_block.channel_depth_attention import ChannelDepthWiseSEBlock3D
        block = ChannelDepthWiseSEBlock3D(ch=channels, r=r, kd=kd).to(device)

        input_shape = (1, channels, D, H, W)
        flops = block.calculate_flops(input_shape)

        # Manual verification
        ch_red = max(1, channels // r)
        expected = (
            channels * D * H * W +      # squeeze
            channels * ch_red * D +      # c_reduce
            kd * ch_red * D +            # d_mix
            ch_red * channels * D +      # c_expand
            channels * D * H * W         # scaling
        )

        assert flops == expected, \
            f"FLOPs mismatch: calculated {flops:,}, expected {expected:,}"

        print(f"✓ Attention block FLOPs (C={channels}, r={r}, kd={kd}): {flops:,}")

    # ========== Test 8: FLOPs - Decoder Stage ==========
    @pytest.mark.parametrize("config", [
        (16, 8, 16, 32, 32, 2),   # (in_ch, out_ch, D, H, W, stride)
        (32, 16, 8, 16, 16, 2),
        (64, 32, 16, 56, 56, 2),
    ])
    def test_flops_decoder_stage(self, config, device):
        """Test FLOPs calculation for decoder stage."""
        in_ch, out_ch, D, H, W, stride = config

        decoder = ChannelDepthDecoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        input_shape = (1, in_ch, D, H, W)
        flops = decoder.calculate_flops(input_shape)

        # Get component FLOPs
        transpose_flops = decoder.dw_transpose.calculate_flops(input_shape)

        # Calculate output shape for attention
        d_out = (D - 1) * stride + 2
        h_out = (H - 1) * stride + 2
        w_out = (W - 1) * stride + 2
        transpose_output_shape = (1, out_ch, d_out, h_out, w_out)
        attention_flops = decoder.channel_depth_attention.calculate_flops(transpose_output_shape)

        expected_flops = transpose_flops + attention_flops

        assert flops == expected_flops, \
            f"FLOPs mismatch: {flops:,} != {expected_flops:,}"

        print(f"\n=== Decoder Stage FLOPs ({in_ch}→{out_ch}, stride={stride}) ===")
        print(f"Transpose FLOPs: {transpose_flops:,} ({100*transpose_flops/flops:.1f}%)")
        print(f"Attention FLOPs: {attention_flops:,} ({100*attention_flops/flops:.1f}%)")
        print(f"Total FLOPs:     {flops:,} (100.0%)")

    # ========== Test 9: FLOPs Detailed Breakdown ==========
    def test_flops_detailed_breakdown(self, device):
        """Detailed FLOPs breakdown for decoder stage."""
        in_ch, out_ch = 64, 32
        D, H, W = 16, 56, 56
        stride = 2

        decoder = ChannelDepthDecoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        input_shape = (1, in_ch, D, H, W)
        total_flops = decoder.calculate_flops(input_shape)

        # Component FLOPs
        transpose_flops = decoder.dw_transpose.calculate_flops(input_shape)

        # Output shape after transpose
        d_out = (D - 1) * stride + 2  # 32
        h_out = (H - 1) * stride + 2  # 112
        w_out = (W - 1) * stride + 2  # 112
        transpose_output_shape = (1, out_ch, d_out, h_out, w_out)

        attention_flops = decoder.channel_depth_attention.calculate_flops(transpose_output_shape)

        # Calculate percentages
        transpose_pct = 100 * transpose_flops / total_flops
        attention_pct = 100 * attention_flops / total_flops

        print(f"\n=== Detailed FLOPs Breakdown ===")
        print(f"Input: ({in_ch}, {D}, {H}, {W})")
        print(f"Output: ({out_ch}, {d_out}, {h_out}, {w_out})")
        print(f"")
        print(f"Depthwise Sep. Transpose: {transpose_flops:>12,} ({transpose_pct:>4.1f}%)")
        print(f"Channel-Depth Attention:  {attention_flops:>12,} ({attention_pct:>4.1f}%)")
        print(f"Total:                    {total_flops:>12,} (100.0%)")

        assert total_flops == transpose_flops + attention_flops

    # ========== Test 10: Gradient Magnitude Check ==========
    def test_gradient_magnitude(self, device):
        """
        Test that gradient magnitudes are reasonable.
        Helps detect vanishing or exploding gradients.
        """
        decoder = ChannelDepthDecoderStage(
            in_ch=32,
            out_ch=16,
            stride=2
        ).to(device)

        x = torch.randn(2, 32, 8, 16, 16, requires_grad=True).to(device)

        # Forward pass
        output = decoder(x)
        loss = output.sum()
        loss.backward()

        # Check gradient magnitude
        grad_norm = x.grad.norm().item()

        assert grad_norm > 0, "Zero gradient detected"
        assert grad_norm < 1e6, f"Gradient too large: {grad_norm:.2e}"
        assert not torch.isnan(torch.tensor(grad_norm)), "NaN gradient norm"

        print(f"✓ Gradient magnitude check passed")
        print(f"  Input gradient norm: {grad_norm:.4f}")

        # Check parameter gradient magnitudes
        param_grad_norms = []
        for name, param in decoder.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.norm().item()
                param_grad_norms.append((name, param_norm))

        print(f"  Parameter gradient norms:")
        for name, norm in param_grad_norms[:5]:  # Show first 5
            print(f"    {name}: {norm:.4f}")

        # Check input gradients
        assert x.grad is not None, "No gradient for input"
        assert not torch.isnan(x.grad).any(), "NaN in input gradients"
        assert not torch.isinf(x.grad).any(), "Inf in input gradients"

        # Check parameter gradients for all components
        for name, param in decoder.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ All parameter gradients verified")


class TestDecoderComparison:
    """Compare all three decoder stages."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_parameter_comparison(self, device):
        """Compare parameter counts across all decoder stages."""
        in_ch, out_ch = 64, 32

        se_decoder = SeDecoderStage(in_ch, out_ch).to(device)
        gelan_decoder = GLENDecoderStage(in_ch, out_ch).to(device)
        cd_decoder = ChannelDepthDecoderStage(in_ch, out_ch).to(device)

        se_params = sum(p.numel() for p in se_decoder.parameters())
        gelan_params = sum(p.numel() for p in gelan_decoder.parameters())
        cd_params = sum(p.numel() for p in cd_decoder.parameters())

        print(f"\n=== Decoder Parameter Comparison (64→32) ===")
        print(f"SE Decoder:           {se_params:,} parameters")
        print(f"GELAN Decoder:        {gelan_params:,} parameters")
        print(f"ChannelDepth Decoder: {cd_params:,} parameters")
        print(f"\nRatios:")
        print(f"GELAN/SE:        {gelan_params/se_params:.2f}x")
        print(f"ChannelDepth/SE: {cd_params/se_params:.2f}x")

    def test_all_produce_same_shape(self, device):
        """Verify all decoders produce the same output shape."""
        in_ch, out_ch = 64, 32
        D, H, W = 16, 56, 56

        x = torch.randn(1, in_ch, D, H, W).to(device)

        se_decoder = SeDecoderStage(in_ch, out_ch).to(device)
        gelan_decoder = GLENDecoderStage(in_ch, out_ch).to(device)
        cd_decoder = ChannelDepthDecoderStage(in_ch, out_ch).to(device)

        se_decoder.eval()
        gelan_decoder.eval()
        cd_decoder.eval()

        with torch.no_grad():
            out_se = se_decoder(x)
            out_gelan = gelan_decoder(x)
            out_cd = cd_decoder(x)

        expected_shape = (1, out_ch, D*2, H*2, W*2)

        assert out_se.shape == expected_shape
        assert out_gelan.shape == expected_shape
        assert out_cd.shape == expected_shape

        print(f"\nAll decoders produce shape: {expected_shape}")


class TestFullDecoderPipeline:
    """Test full decoder pipeline (multiple stages sequentially)."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_se_decoder_pipeline(self, device):
        """Test sequential upsampling through SE decoder stages."""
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
            decoder = SeDecoderStage(in_ch, out_ch, stride=2).to(device)
            x = decoder(x)

            assert x.shape == expected_shapes[idx], \
                f"Stage {idx+1}: Expected {expected_shapes[idx]}, got {x.shape}"

        print(f"\nSE Decoder: Successfully upsampled through all 3 stages")
        print(f"Final output shape: {x.shape}")

    def test_gelan_decoder_pipeline(self, device):
        """Test sequential upsampling through GELAN decoder stages."""
        batch_size = 1

        stages = [
            (64, 32),
            (32, 16),
            (16, 8),
        ]

        x = torch.randn(batch_size, 64, 16, 56, 56).to(device)

        expected_shapes = [
            (batch_size, 32, 32, 112, 112),
            (batch_size, 16, 64, 224, 224),
            (batch_size, 8, 128, 448, 448),
        ]

        for idx, (in_ch, out_ch) in enumerate(stages):
            decoder = GLENDecoderStage(in_ch, out_ch, stride=2).to(device)
            x = decoder(x)

            assert x.shape == expected_shapes[idx], \
                f"Stage {idx+1}: Expected {expected_shapes[idx]}, got {x.shape}"

        print(f"\nGELAN Decoder: Successfully upsampled through all 3 stages")
        print(f"Final output shape: {x.shape}")

    def test_channel_depth_decoder_pipeline(self, device):
        """Test sequential upsampling through ChannelDepth decoder stages."""
        batch_size = 1

        stages = [
            (64, 32),
            (32, 16),
            (16, 8),
        ]

        x = torch.randn(batch_size, 64, 16, 56, 56).to(device)

        expected_shapes = [
            (batch_size, 32, 32, 112, 112),
            (batch_size, 16, 64, 224, 224),
            (batch_size, 8, 128, 448, 448),
        ]

        for idx, (in_ch, out_ch) in enumerate(stages):
            decoder = ChannelDepthDecoderStage(in_ch, out_ch, stride=2).to(device)
            x = decoder(x)

            assert x.shape == expected_shapes[idx], \
                f"Stage {idx+1}: Expected {expected_shapes[idx]}, got {x.shape}"

        print(f"\nChannelDepth Decoder: Successfully upsampled through all 3 stages")
        print(f"Final output shape: {x.shape}")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
