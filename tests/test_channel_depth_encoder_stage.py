"""
Test suite for ChannelDepthEncoderStage class.

This module tests the ChannelDepthEncoderStage encoder block which combines
DepthWiseSeparableConv3D and ChannelDepthWiseSEBlock3D.

Tests verify:
1. Correct output shapes with different input sizes
2. Stride functionality for downsampling
3. Channel transformation
4. Compatibility with MRI image dimensions (128, 448, 448)
5. Channel and depth attention mechanism
"""

import pytest
import torch
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.unet_architecture.channel_depth_encoder_stage import ChannelDepthEncoderStage
from model.network_building_block.channel_depth_attention import ChannelDepthWiseSEBlock3D


# ============================================================================
# TEST CLASS: ChannelDepthWiseBlock3D (Direct Testing)
# ============================================================================

class TestChannelDepthWiseBlock3D:
    """
    Comprehensive tests for ChannelDepthWiseSEBlock3D attention mechanism.

    This class tests the block directly (not through the encoder stage).
    Tests verify:
    - FLOPs calculation accuracy
    - Gradient flow through all components
    - Output shape preservation
    - Attention gate values in [0,1] range
    - Various configurations (reduction ratios, depth kernels)
    """

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========== Test 1: Output Shape Preservation ==========
    @pytest.mark.parametrize("config", [
        # (channels, D, H, W, reduction, depth_kernel)
        (32, 16, 32, 32, 16, 3),
        (64, 16, 56, 56, 16, 3),
        (128, 8, 28, 28, 8, 5),
        (256, 4, 14, 14, 16, 7),
    ])
    def test_output_shape_preservation(self, config, device):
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

    # ========== Test 2: Gradient Flow - Attention Block ==========
    @pytest.mark.parametrize("config", [
        (64, 16, 32, 32, 16, 3),
        (128, 8, 28, 28, 8, 5),
    ])
    def test_gradient_flow_attention_block(self, config, device):
        """
        Comprehensive gradient flow test for ChannelDepthWiseSEBlock3D.
        Verifies gradients flow through all attention components:
        - c_reduce (channel reduction)
        - d_mix (depth mixing)
        - c_expand (channel expansion)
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

        # Check parameter gradients for all attention components
        param_count = 0
        for name, param in block.named_parameters():
            if param.requires_grad:
                param_count += 1
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        assert param_count > 0, "No trainable parameters found"
        print(f"✓ Attention block gradient flow verified (C={channels}, r={r}, kd={kd})")
        print(f"  Parameters checked: {param_count}")

    # ========== Test 3: Gradient Flow - Encoder Stage ==========
    @pytest.mark.parametrize("config", [
        # (in_ch, out_ch, D, H, W, stride)
        (16, 32, 32, 64, 64, 1),
        (32, 64, 16, 32, 32, 2),
    ])
    def test_gradient_flow_encoder_stage(self, config, device):
        """
        Test gradient flow through ChannelDepthEncoderStage.
        Verifies gradients flow through:
        1. DepthWiseSeparableConv3D
        2. ChannelDepthWiseSEBlock3D
        """
        in_ch, out_ch, D, H, W, stride = config
        batch_size = 2

        stage = ChannelDepthEncoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        x = torch.randn(batch_size, in_ch, D, H, W, requires_grad=True).to(device)

        # Forward pass
        output = stage(x)

        # Backward pass
        loss = output.sum()
        loss.backward()

        # Check input gradients
        assert x.grad is not None, "No gradient for input"
        assert not torch.isnan(x.grad).any(), "NaN in input gradients"
        assert not torch.isinf(x.grad).any(), "Inf in input gradients"

        # Check gradients for conv and attention components
        conv_params = 0
        attention_params = 0

        for name, param in stage.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

                if 'dw_conv' in name:
                    conv_params += 1
                elif 'channel_depth_attention' in name:
                    attention_params += 1

        assert conv_params > 0, "No conv parameters found"
        assert attention_params > 0, "No attention parameters found"

        print(f"✓ Encoder stage gradient flow verified ({in_ch}→{out_ch}, stride={stride})")
        print(f"  Conv parameters: {conv_params}, Attention parameters: {attention_params}")

    # ========== Test 4: FLOPs - Attention Block ==========
    @pytest.mark.parametrize("config", [
        # (channels, r, kd, D, H, W)
        (32, 16, 3, 32, 64, 64),
        (64, 16, 3, 16, 32, 32),
        (128, 8, 5, 8, 28, 28),
    ])
    def test_flops_attention_block(self, config, device):
        """Test FLOPs calculation for ChannelDepthWiseSEBlock3D."""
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
            f"Attention FLOPs mismatch: {flops:,} != {expected:,}"

        print(f"✓ Attention block FLOPs (C={channels}, r={r}, kd={kd}): {flops:,}")

    # ========== Test 5: FLOPs - Encoder Stage ==========
    @pytest.mark.parametrize("config", [
        # (in_ch, out_ch, D, H, W, stride)
        (16, 32, 32, 64, 64, 1),
        (32, 64, 16, 32, 32, 2),
        (64, 128, 8, 16, 16, 2),
    ])
    def test_flops_encoder_stage(self, config, device):
        """
        Test FLOPs calculation for ChannelDepthEncoderStage.
        Verifies correct summation of conv + attention FLOPs.
        """
        in_ch, out_ch, D, H, W, stride = config

        stage = ChannelDepthEncoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride
        ).to(device)

        input_shape = (1, in_ch, D, H, W)
        total_flops = stage.calculate_flops(input_shape)

        # Manual verification - calculate conv and attention separately
        dw_conv_flops = stage.dw_conv.calculate_flops(input_shape)

        # Calculate output shape after conv
        kernel_size = stage.kernel_size
        padding = kernel_size // 2
        d_out = (D + 2 * padding - kernel_size) // stride + 1
        h_out = (H + 2 * padding - kernel_size) // stride + 1
        w_out = (W + 2 * padding - kernel_size) // stride + 1
        conv_output_shape = (1, out_ch, d_out, h_out, w_out)

        attention_flops = stage.channel_depth_attention.calculate_flops(conv_output_shape)

        expected_total = dw_conv_flops + attention_flops

        assert total_flops == expected_total, \
            f"Stage FLOPs mismatch: {total_flops:,} != {expected_total:,}"

        print(f"\n=== Encoder Stage FLOPs ({in_ch}→{out_ch}, stride={stride}) ===")
        print(f"Conv FLOPs:      {dw_conv_flops:,}")
        print(f"Attention FLOPs: {attention_flops:,}")
        print(f"Total FLOPs:     {total_flops:,}")

    # ========== Test 6: FLOPs Breakdown - Detailed ==========
    def test_flops_detailed_breakdown(self, device):
        """
        Detailed FLOPs breakdown for ChannelDepthEncoderStage.
        Shows contribution of each component.
        """
        in_ch, out_ch = 64, 128
        D, H, W = 16, 32, 32
        stride = 2

        stage = ChannelDepthEncoderStage(
            in_ch=in_ch,
            out_ch=out_ch,
            stride=stride,
            reduction_ratio=16,
            depth_kernel=3
        ).to(device)

        input_shape = (1, in_ch, D, H, W)
        total_flops = stage.calculate_flops(input_shape)

        # Get individual components
        dw_conv_flops = stage.dw_conv.calculate_flops(input_shape)

        # Conv output shape
        d_out = (D + 2 - 3) // 2 + 1  # 8
        h_out = (H + 2 - 3) // 2 + 1  # 16
        w_out = (W + 2 - 3) // 2 + 1  # 16
        conv_output_shape = (1, out_ch, d_out, h_out, w_out)

        attention_flops = stage.channel_depth_attention.calculate_flops(conv_output_shape)

        # Calculate percentages
        conv_percent = (dw_conv_flops / total_flops) * 100
        attention_percent = (attention_flops / total_flops) * 100

        print(f"\n=== Detailed FLOPs Breakdown ===")
        print(f"Input: ({in_ch}, {D}, {H}, {W})")
        print(f"Output: ({out_ch}, {d_out}, {h_out}, {w_out})")
        print(f"\nDepthwise Separable Conv: {dw_conv_flops:,} ({conv_percent:.1f}%)")
        print(f"Channel-Depth Attention:  {attention_flops:,} ({attention_percent:.1f}%)")
        print(f"Total:                    {total_flops:,} (100.0%)")

        assert dw_conv_flops + attention_flops == total_flops, "FLOPs don't sum correctly"

    # ========== Test 7: Gradient Magnitude Check ==========
    def test_gradient_magnitude(self, device):
        """
        Test that gradient magnitudes are reasonable.
        Helps detect vanishing or exploding gradients.
        """
        stage = ChannelDepthEncoderStage(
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

        # Check parameter gradient magnitudes
        param_grad_norms = []
        for name, param in stage.named_parameters():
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
        for name, param in stage.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ All parameter gradients verified")

    # ========== Test 3: FLOPs Calculation - Basic ==========
    def test_flops_basic(self, device):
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

    # ========== Test 4: FLOPs - Various Configurations ==========
    @pytest.mark.parametrize("config", [
        # (channels, r, kd, D, H, W)
        (32, 16, 3, 32, 64, 64),
        (64, 16, 3, 16, 32, 32),
        (128, 8, 5, 8, 28, 28),
        (256, 16, 7, 4, 14, 14),
    ])
    def test_flops_various_configs(self, config, device):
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

    # ========== Test 5: Attention Gate Values ==========
    def test_attention_gate_range(self, device):
        """
        Test that attention gates are in [0, 1] range due to Sigmoid.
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

    # ========== Test 6: Different Reduction Ratios ==========
    @pytest.mark.parametrize("reduction_ratio", [4, 8, 16, 32])
    def test_different_reduction_ratios(self, reduction_ratio, device):
        """Test different channel reduction ratios."""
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

    # ========== Test 7: Different Depth Kernels ==========
    @pytest.mark.parametrize("depth_kernel", [3, 5, 7])
    def test_different_depth_kernels(self, depth_kernel, device):
        """Test different depth kernel sizes."""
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

    # ========== Test 8: Output Validity ==========
    def test_output_is_finite(self, device):
        """Test that output values are finite (no NaN/Inf)."""
        block = ChannelDepthWiseSEBlock3D(ch=64, r=16, kd=3).to(device)
        block.eval()

        x = torch.randn(1, 64, 16, 32, 32).to(device)

        with torch.no_grad():
            output = block(x)

        assert not torch.isnan(output).any(), "Output contains NaN"
        assert not torch.isinf(output).any(), "Output contains Inf"

        print(f"✓ Output is finite (no NaN/Inf)")

    # ========== Test 9: Trainable Parameters ==========
    def test_trainable_parameters(self, device):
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

    # ========== Test 10: Comparison with Standard SE Block ==========
    def test_comparison_with_se_block(self, device):
        """
        Compare ChannelDepthWiseSEBlock3D with standard SE block.
        Channel-Depth block should have additional depth attention.
        """
        from model.network_building_block.se_net import SqueezeExtensionBlock3D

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
        print(f"\nChannel-Depth SE adds depth attention for 3D medical imaging!")

    # ========== Test 11: Deterministic Output ==========
    def test_deterministic_output(self, device):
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
# TEST CLASS: ChannelDepthEncoderStage (Original Tests)
# ============================================================================

class TestChannelDepthEncoderStage:
    """Test cases for ChannelDepthEncoderStage module."""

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
        model = ChannelDepthEncoderStage(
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
        model = ChannelDepthEncoderStage(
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
        Test with actual MRI dimensions after stem: (128, 448, 448)
        Stage 1: 4 channels -> 8 channels, no downsampling
        """
        batch_size = 1
        in_channels = 4
        out_channels = 8
        depth, height, width = 128, 448, 448

        # Create model
        model = ChannelDepthEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1
        ).to(device)

        # Create input tensor (simulating MRI image after stem)
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        expected_shape = (batch_size, out_channels, depth, height, width)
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
        model = ChannelDepthEncoderStage(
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
        model = ChannelDepthEncoderStage(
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
        Test that different channel reduction ratios work correctly.
        """
        batch_size = 2
        in_channels = 16
        out_channels = 32
        depth, height, width = 16, 32, 32

        # Create model with custom reduction ratio
        model = ChannelDepthEncoderStage(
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

    # ========== Test 7: Custom Depth Kernel Size ==========
    @pytest.mark.parametrize("depth_kernel", [3, 5, 7])
    def test_custom_depth_kernel(self, depth_kernel, device):
        """
        Test that different depth kernel sizes work correctly.
        """
        batch_size = 2
        in_channels = 8
        out_channels = 16
        depth, height, width = 16, 32, 32

        # Create model with custom depth kernel
        model = ChannelDepthEncoderStage(
            in_ch=in_channels,
            out_ch=out_channels,
            stride=1,
            depth_kernel=depth_kernel
        ).to(device)

        # Create input tensor
        x = torch.randn(batch_size, in_channels, depth, height, width).to(device)

        # Forward pass
        output = model(x)

        # Verify output shape
        expected_shape = (batch_size, out_channels, depth, height, width)
        assert output.shape == expected_shape, \
            f"Depth kernel {depth_kernel}: Expected {expected_shape}, got {output.shape}"

    # ========== Test 8: Gradient Flow ==========
    def test_gradient_flow(self, device):
        """
        Test that gradients can flow through the module.
        """
        batch_size = 2
        in_channels = 4
        out_channels = 8
        depth, height, width = 16, 32, 32

        # Create model
        model = ChannelDepthEncoderStage(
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

    # ========== Test 9: Model Parameters ==========
    def test_model_has_parameters(self, device):
        """
        Test that the model has learnable parameters.
        """
        model = ChannelDepthEncoderStage(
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

        print(f"\nChannelDepthEncoderStage (4→8 channels): {num_params:,} parameters")

    # ========== Test 10: Output Range ==========
    def test_output_values_are_finite(self, device):
        """
        Test that output values are finite (no NaN or Inf).
        """
        batch_size = 2
        in_channels = 4
        out_channels = 8
        depth, height, width = 16, 32, 32

        # Create model
        model = ChannelDepthEncoderStage(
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

    # ========== Test 11: Different Kernel Sizes ==========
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
        model = ChannelDepthEncoderStage(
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
        model = ChannelDepthEncoderStage(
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

    # ========== Test 13: Verify Channel-Depth Attention ==========
    def test_channel_depth_attention_exists(self, device):
        """
        Verify that ChannelDepthEncoderStage contains channel-depth attention.
        This is the key differentiator - it attends to both channels and depth.
        """
        model = ChannelDepthEncoderStage(
            in_ch=4,
            out_ch=8,
            stride=1
        ).to(device)

        # Check that channel_depth_attention exists
        assert hasattr(model, 'channel_depth_attention'), "Missing channel_depth_attention"

        print("\n✓ ChannelDepthEncoderStage contains Channel-Depth attention mechanism")
        print("  → Attends to 'what and where' to look in 3D slices")


# ========== Integration Tests ==========
class TestChannelDepthEncoderStageIntegration:
    """Integration tests for ChannelDepthEncoderStage in a multi-stage encoder."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_sequential_encoder_stages(self, device):
        """
        Test chaining multiple ChannelDepthEncoderStage modules to simulate full encoder.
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
            stage = ChannelDepthEncoderStage(in_ch=in_ch, out_ch=out_ch, stride=stride).to(device)
            x = stage(x)

            assert x.shape == expected_shapes[idx], \
                f"Stage {idx+1}: Expected {expected_shapes[idx]}, got {x.shape}"

        print(f"\nSuccessfully passed through all 4 ChannelDepth encoder stages")
        print(f"Final output shape: {x.shape}")

    def test_comparison_with_other_encoders(self, device):
        """
        Compare ChannelDepthEncoderStage with SeEncoderStage and GLENEncoderStage.
        """
        from model.unet_architecture.se_encoder_stage import SeEncoderStage
        from model.unet_architecture.gelan_encoder_stage import GLENEncoderStage

        batch_size = 1
        in_ch, out_ch = 4, 8
        D, H, W = 32, 64, 64

        x = torch.randn(batch_size, in_ch, D, H, W).to(device)

        # Test ChannelDepthEncoderStage
        cd_stage = ChannelDepthEncoderStage(in_ch, out_ch, stride=1).to(device)
        cd_output = cd_stage(x)

        # Test SeEncoderStage
        se_stage = SeEncoderStage(in_ch, out_ch, stride=1).to(device)
        se_output = se_stage(x)

        # Test GLENEncoderStage
        gelan_stage = GLENEncoderStage(in_ch, out_ch, stride=1).to(device)
        gelan_output = gelan_stage(x)

        # All should have same output shape
        assert cd_output.shape == se_output.shape == gelan_output.shape, \
            "Shape mismatch between encoder stages"

        # Count parameters
        cd_params = sum(p.numel() for p in cd_stage.parameters())
        se_params = sum(p.numel() for p in se_stage.parameters())
        gelan_params = sum(p.numel() for p in gelan_stage.parameters())

        print(f"\n=== Encoder Stage Comparison (4→8 channels) ===")
        print(f"ChannelDepthEncoderStage: {cd_params:,} parameters")
        print(f"SeEncoderStage:           {se_params:,} parameters")
        print(f"GLENEncoderStage:         {gelan_params:,} parameters")
        print(f"\nAll produce output shape: {cd_output.shape}")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
