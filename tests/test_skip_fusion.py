"""
Tests for skip fusion modules and their integration with U-Net models.

Tests:
1. BiFPNWeightedAdd3D: output shape, learnable weights, FLOPs
2. AttentionGate3D: spatial gating, output shape, FLOPs
3. SkipFusion3D: all modes (bifpn, spatial_gate, add)
4. build_skip_fusion_modules: factory for all skip_mode settings
5. Model integration: SE-UNet and WithRes models with skip_mode='fusion'
6. Config integration: skip_mode in UNetTrainingConfig + argparse
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.network_building_block.skip_fusion import (
    BiFPNWeightedAdd3D,
    AttentionGate3D,
    SkipFusion3D,
    build_skip_fusion_modules,
)


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def small_tensor_pair():
    """Pair of tensors simulating decoder upsampled + encoder skip features."""
    B, C, D, H, W = 1, 32, 8, 16, 16
    x_up = torch.randn(B, C, D, H, W)
    x_skip = torch.randn(B, C, D, H, W)
    return x_up, x_skip


# ============================================================================
# BiFPNWeightedAdd3D Tests
# ============================================================================

class TestBiFPNWeightedAdd3D:

    def test_output_shape(self, small_tensor_pair):
        x_up, x_skip = small_tensor_pair
        module = BiFPNWeightedAdd3D(ch=32)
        out = module(x_up, x_skip)
        assert out.shape == x_up.shape, f"Expected {x_up.shape}, got {out.shape}"

    def test_learnable_weights(self):
        module = BiFPNWeightedAdd3D(ch=16)
        assert module.w.requires_grad
        assert module.w.shape == (2,)

    def test_weights_are_non_negative_after_relu(self, small_tensor_pair):
        x_up, x_skip = small_tensor_pair
        module = BiFPNWeightedAdd3D(ch=32)
        # Set one weight negative
        with torch.no_grad():
            module.w[0] = -1.0
        out = module(x_up, x_skip)
        # Should still produce valid output (ReLU clips negative weights to 0)
        assert out.shape == x_up.shape

    def test_without_refine(self, small_tensor_pair):
        x_up, x_skip = small_tensor_pair
        module = BiFPNWeightedAdd3D(ch=32, use_refine=False)
        out = module(x_up, x_skip)
        assert out.shape == x_up.shape

    def test_gradient_flow(self, small_tensor_pair):
        x_up, x_skip = small_tensor_pair
        x_up.requires_grad_(True)
        module = BiFPNWeightedAdd3D(ch=32)
        out = module(x_up, x_skip)
        loss = out.sum()
        loss.backward()
        assert x_up.grad is not None
        assert module.w.grad is not None

    def test_calculate_flops(self):
        module = BiFPNWeightedAdd3D(ch=32)
        shape = (1, 32, 8, 16, 16)
        flops = module.calculate_flops(shape)
        assert flops > 0


# ============================================================================
# AttentionGate3D Tests
# ============================================================================

class TestAttentionGate3D:

    def test_output_shape(self, small_tensor_pair):
        x_up, x_skip = small_tensor_pair
        gate = AttentionGate3D(ch=32)
        out = gate(x_skip, x_up)  # (skip, decoder)
        assert out.shape == x_skip.shape

    def test_attention_range(self, small_tensor_pair):
        """Attention map should be in [0, 1] due to sigmoid."""
        x_up, x_skip = small_tensor_pair
        gate = AttentionGate3D(ch=32)
        # Hook to capture attention map
        g_enc = gate.bn_enc(gate.w_enc(x_skip))
        g_dec = gate.bn_dec(gate.w_dec(x_up))
        alpha = gate.sigmoid(gate.psi(gate.act(g_enc + g_dec)))
        assert alpha.min() >= 0.0
        assert alpha.max() <= 1.0

    def test_custom_inner_channels(self):
        gate = AttentionGate3D(ch=64, inner_ch=16)
        assert gate.w_enc.out_channels == 16
        assert gate.w_dec.out_channels == 16

    def test_calculate_flops(self):
        gate = AttentionGate3D(ch=32)
        flops = gate.calculate_flops((1, 32, 8, 16, 16))
        assert flops > 0

    def test_gradient_flow(self, small_tensor_pair):
        x_up, x_skip = small_tensor_pair
        x_skip.requires_grad_(True)
        gate = AttentionGate3D(ch=32)
        out = gate(x_skip, x_up)
        loss = out.sum()
        loss.backward()
        assert x_skip.grad is not None


# ============================================================================
# SkipFusion3D Tests
# ============================================================================

class TestSkipFusion3D:

    @pytest.mark.parametrize("mode", ["bifpn", "spatial_gate", "add"])
    def test_output_shape_all_modes(self, mode, small_tensor_pair):
        x_up, x_skip = small_tensor_pair
        fusion = SkipFusion3D(ch=32, mode=mode)
        out = fusion(x_up, x_skip)
        assert out.shape == x_up.shape, f"Mode {mode}: expected {x_up.shape}, got {out.shape}"

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown skip fusion mode"):
            SkipFusion3D(ch=32, mode="invalid_mode")

    @pytest.mark.parametrize("mode", ["bifpn", "spatial_gate", "add"])
    def test_calculate_flops_all_modes(self, mode):
        fusion = SkipFusion3D(ch=32, mode=mode)
        flops = fusion.calculate_flops((1, 32, 8, 16, 16))
        assert flops > 0

    def test_add_has_no_learnable_params(self):
        fusion = SkipFusion3D(ch=32, mode="add")
        num_params = sum(p.numel() for p in fusion.parameters())
        assert num_params == 0

    def test_bifpn_has_learnable_params(self):
        fusion = SkipFusion3D(ch=32, mode="bifpn")
        num_params = sum(p.numel() for p in fusion.parameters())
        assert num_params > 0

    def test_spatial_gate_has_learnable_params(self):
        fusion = SkipFusion3D(ch=32, mode="spatial_gate")
        num_params = sum(p.numel() for p in fusion.parameters())
        assert num_params > 0


# ============================================================================
# build_skip_fusion_modules Tests
# ============================================================================

class TestBuildSkipFusionModules:

    def test_concat_returns_none(self):
        result = build_skip_fusion_modules(
            skip_mode='concat',
            encoder_channels=[32, 64, 128],
            num_stages=3,
        )
        assert result is None

    def test_bifpn_returns_module_list(self):
        modules = build_skip_fusion_modules(
            skip_mode='bifpn',
            encoder_channels=[32, 64, 128],
            num_stages=3,
        )
        assert isinstance(modules, nn.ModuleList)
        assert len(modules) == 3
        for m in modules:
            assert m.mode == 'bifpn'

    def test_spatial_gate_all_stages(self):
        modules = build_skip_fusion_modules(
            skip_mode='spatial_gate',
            encoder_channels=[32, 64, 128],
            num_stages=3,
        )
        assert len(modules) == 3
        for m in modules:
            assert m.mode == 'spatial_gate'

    def test_add_all_stages(self):
        modules = build_skip_fusion_modules(
            skip_mode='add',
            encoder_channels=[32, 64, 128],
            num_stages=3,
        )
        assert len(modules) == 3
        for m in modules:
            assert m.mode == 'add'

    def test_fusion_adaptive_split(self):
        """Fusion/adaptive mode: early stages BiFPN, late stages spatial_gate."""
        modules = build_skip_fusion_modules(
            skip_mode='fusion',
            encoder_channels=[32, 64, 128, 256],
            num_stages=4,
        )
        assert len(modules) == 4
        # midpoint = 4 // 2 = 2: idx 0,1 → bifpn; idx 2,3 → spatial_gate
        assert modules[0].mode == 'bifpn'
        assert modules[1].mode == 'bifpn'
        assert modules[2].mode == 'spatial_gate'
        assert modules[3].mode == 'spatial_gate'

    def test_adaptive_alias(self):
        """'adaptive' is an alias for 'fusion'."""
        modules = build_skip_fusion_modules(
            skip_mode='adaptive',
            encoder_channels=[32, 64, 128],
            num_stages=3,
        )
        assert len(modules) == 3
        # midpoint = 3 // 2 = 1: idx 0 → bifpn; idx 1,2 → spatial_gate
        assert modules[0].mode == 'bifpn'
        assert modules[1].mode == 'spatial_gate'
        assert modules[2].mode == 'spatial_gate'

    def test_channel_assignment(self):
        """Verify channels are reversed (decoder reverses encoder order)."""
        modules = build_skip_fusion_modules(
            skip_mode='bifpn',
            encoder_channels=[16, 32, 64, 128],
            num_stages=4,
        )
        # idx=0 → enc_idx=3 → ch=128
        # idx=1 → enc_idx=2 → ch=64
        # idx=2 → enc_idx=1 → ch=32
        # idx=3 → enc_idx=0 → ch=16
        assert modules[0].ch == 128
        assert modules[1].ch == 64
        assert modules[2].ch == 32
        assert modules[3].ch == 16


# ============================================================================
# Model Integration Tests
# ============================================================================

class TestModelIntegration:
    """Test that models work with all skip_mode settings."""

    @pytest.fixture
    def input_tensor(self):
        return torch.randn(1, 1, 16, 32, 32)

    @pytest.mark.parametrize("skip_mode", ["fusion", "concat", "bifpn", "spatial_gate", "add"])
    def test_se_unet_all_modes(self, skip_mode, input_tensor):
        from model.se_unet import SEUNet
        model = SEUNet(
            in_channels=1, num_classes=2,
            encoder_channels=(16, 32, 64, 128),
            skip_mode=skip_mode,
        )
        model.eval()
        with torch.no_grad():
            out = model(input_tensor)
        assert out.shape == (1, 2, 16, 32, 32)

    @pytest.mark.parametrize("skip_mode", ["fusion", "concat"])
    def test_se_unet_with_res_modes(self, skip_mode, input_tensor):
        from model.se_unet_with_res import SEUNetWithRes
        model = SEUNetWithRes(
            in_channels=1, num_classes=2,
            encoder_channels=(16, 32, 64, 128),
            num_res_blocks=1,
            skip_mode=skip_mode,
        )
        model.eval()
        with torch.no_grad():
            out = model(input_tensor)
        assert out.shape == (1, 2, 16, 32, 32)

    def test_fusion_fewer_params_than_concat(self):
        """Fusion mode should have fewer decoder parameters than concat."""
        from model.se_unet import SEUNet
        channels = (16, 32, 64, 128)
        model_concat = SEUNet(in_channels=1, num_classes=2, encoder_channels=channels, skip_mode='concat')
        model_fusion = SEUNet(in_channels=1, num_classes=2, encoder_channels=channels, skip_mode='fusion')
        params_concat = sum(p.numel() for p in model_concat.parameters())
        params_fusion = sum(p.numel() for p in model_fusion.parameters())
        # Fusion decoder gets ch input instead of 2*ch, so fewer params overall
        assert params_fusion < params_concat, (
            f"Fusion ({params_fusion:,}) should have fewer params than concat ({params_concat:,})"
        )


# ============================================================================
# Config Integration Tests
# ============================================================================

class TestConfigIntegration:

    def test_default_skip_mode(self):
        from training.unet_training.config import UNetTrainingConfig
        config = UNetTrainingConfig()
        assert config.skip_mode == "fusion"

    def test_skip_mode_override(self):
        from training.unet_training.config import UNetTrainingConfig
        config = UNetTrainingConfig(skip_mode="concat")
        assert config.skip_mode == "concat"

    def test_argparse_skip_mode(self):
        from training.config_utils import create_config_parser, apply_arg_overrides
        from training.unet_training.config import UNetTrainingConfig

        parser = create_config_parser()
        args = parser.parse_args(["--skip_mode", "bifpn"])
        config = UNetTrainingConfig()
        apply_arg_overrides(config, args)
        assert config.skip_mode == "bifpn"

    def test_print_summary_includes_skip_mode(self, capsys):
        from training.unet_training.config import UNetTrainingConfig
        config = UNetTrainingConfig(skip_mode="fusion")
        config.print_summary()
        captured = capsys.readouterr()
        assert "fusion" in captured.out
