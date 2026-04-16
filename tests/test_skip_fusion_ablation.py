"""
Ablation test: Skip fusion across ALL supported model architectures.

Tests every model that supports skip_mode with both 'fusion' and 'concat' modes:
1. Forward pass correctness (output shape matches input spatial)
2. Backward pass (gradients flow through fusion modules)
3. Parameter count comparison (fusion should have fewer params than concat)
4. Training step (1 iteration with loss.backward + optimizer.step)

Models tested:
- SE-UNet (V1)
- SE-UNet-WithRes (V2)
- GELAN-UNet-WithRes (V2)
- ChannelDepth-UNet-WithRes (V2)
- NAS-Discovered-UNet-WithRes (V2)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import torch
import torch.nn as nn


# ============================================================================
# Model factories — each returns (model_class, kwargs) for given skip_mode
# ============================================================================

def _se_unet(skip_mode):
    from model.se_unet import SEUNet
    return SEUNet(
        in_channels=1, num_classes=2,
        encoder_channels=(16, 32, 64, 128),
        skip_mode=skip_mode,
    )


def _se_unet_with_res(skip_mode):
    from model.se_unet_with_res import SEUNetWithRes
    return SEUNetWithRes(
        in_channels=1, num_classes=2,
        encoder_channels=(16, 32, 64, 128),
        num_res_blocks=1,
        skip_mode=skip_mode,
    )


def _gelan_unet_with_res(skip_mode):
    from model.gelan_unet_with_res import GELANUNetWithRes
    return GELANUNetWithRes(
        in_channels=1, num_classes=2,
        encoder_channels=(16, 32, 64, 128),
        num_res_blocks=1,
        skip_mode=skip_mode,
    )


def _channel_depth_unet_with_res(skip_mode):
    from model.channel_depth_unet_with_res import ChannelDepthUNetWithRes
    return ChannelDepthUNetWithRes(
        in_channels=1, num_classes=2,
        encoder_channels=(16, 32, 64, 128),
        num_res_blocks=1,
        skip_mode=skip_mode,
    )


def _nas_discovered_unet_with_res(skip_mode):
    from model.nas_discovered_unet_with_res import NASDiscoveredUNetWithRes
    return NASDiscoveredUNetWithRes(
        in_channels=1, num_classes=2,
        encoder_channels=(16, 32, 64, 128),
        num_res_blocks=1,
        skip_mode=skip_mode,
    )


MODEL_FACTORIES = {
    "SE-UNet": _se_unet,
    "SE-UNet-WithRes": _se_unet_with_res,
    "GELAN-UNet-WithRes": _gelan_unet_with_res,
    "ChannelDepth-UNet-WithRes": _channel_depth_unet_with_res,
    "NAS-Discovered-UNet-WithRes": _nas_discovered_unet_with_res,
}

SKIP_MODES = ["fusion", "concat", "bifpn", "spatial_gate", "add"]
INPUT_SHAPE = (1, 1, 16, 32, 32)  # (B, C, D, H, W)
EXPECTED_OUTPUT = (1, 2, 16, 32, 32)


# ============================================================================
# Ablation: Forward pass for all models x all skip modes
# ============================================================================

class TestForwardPassAblation:
    """Verify output shape for every model with every skip_mode."""

    @pytest.fixture
    def x(self):
        return torch.randn(*INPUT_SHAPE)

    @pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
    @pytest.mark.parametrize("skip_mode", SKIP_MODES)
    def test_forward_shape(self, model_name, skip_mode, x):
        factory = MODEL_FACTORIES[model_name]
        model = factory(skip_mode)
        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == EXPECTED_OUTPUT, (
            f"{model_name} skip_mode={skip_mode}: "
            f"expected {EXPECTED_OUTPUT}, got {tuple(out.shape)}"
        )


# ============================================================================
# Ablation: Gradient flow for all models with fusion mode
# ============================================================================

class TestGradientFlowAblation:
    """Verify gradients flow through skip fusion modules."""

    @pytest.fixture
    def x(self):
        return torch.randn(*INPUT_SHAPE)

    @pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
    def test_fusion_gradients(self, model_name, x):
        """All skip fusion parameters should receive gradients."""
        factory = MODEL_FACTORIES[model_name]
        model = factory("fusion")
        model.train()

        out = model(x)
        loss = out.sum()
        loss.backward()

        # Check skip fusion module gradients
        if hasattr(model, 'skip_fusion_modules') and model.skip_fusion_modules is not None:
            for i, module in enumerate(model.skip_fusion_modules):
                for name, param in module.named_parameters():
                    assert param.grad is not None, (
                        f"{model_name} skip_fusion_modules[{i}].{name}: "
                        f"no gradient received"
                    )


# ============================================================================
# Ablation: Parameter count comparison (fusion vs concat)
# ============================================================================

class TestParameterCountAblation:
    """Fusion mode should have fewer total params than concat (halved decoder input)."""

    @pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
    def test_fusion_fewer_params(self, model_name):
        factory = MODEL_FACTORIES[model_name]

        model_concat = factory("concat")
        model_fusion = factory("fusion")

        params_concat = sum(p.numel() for p in model_concat.parameters())
        params_fusion = sum(p.numel() for p in model_fusion.parameters())

        # Fusion adds BiFPN/gate params but decoder fusion stages get ch instead of 2*ch
        # Net effect: fusion should have fewer total params
        print(f"\n  {model_name}: concat={params_concat:,} | fusion={params_fusion:,} "
              f"| savings={params_concat - params_fusion:,} ({(1 - params_fusion/params_concat)*100:.1f}%)")

        assert params_fusion < params_concat, (
            f"{model_name}: fusion ({params_fusion:,}) should have fewer params "
            f"than concat ({params_concat:,})"
        )


# ============================================================================
# Ablation: Training step (forward + backward + optimizer.step)
# ============================================================================

class TestTrainingStepAblation:
    """Verify one full training step works for all models with fusion."""

    @pytest.fixture
    def x(self):
        return torch.randn(*INPUT_SHAPE)

    @pytest.fixture
    def target(self):
        # Random class labels: (B, 1, D, H, W) with values in {0, 1}
        return torch.randint(0, 2, (1, 1, 16, 32, 32)).long()

    @pytest.mark.parametrize("model_name", MODEL_FACTORIES.keys())
    def test_training_step_fusion(self, model_name, x, target):
        """One train step: forward → loss → backward → optimizer.step."""
        factory = MODEL_FACTORIES[model_name]
        model = factory("fusion")
        model.train()

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        # Forward
        out = model(x)  # (1, 2, D, H, W)

        # Loss (CrossEntropy expects target without channel dim)
        loss = criterion(out, target.squeeze(1))

        # Backward
        optimizer.zero_grad()
        loss.backward()

        # Check no NaN gradients
        for name, param in model.named_parameters():
            if param.grad is not None:
                assert not torch.isnan(param.grad).any(), (
                    f"{model_name}: NaN gradient in {name}"
                )

        # Optimizer step
        optimizer.step()

        # Verify parameters changed
        out2 = model(x)
        # Output should differ after parameter update
        assert not torch.allclose(out.detach(), out2.detach(), atol=1e-6), (
            f"{model_name}: output unchanged after optimizer step"
        )


# ============================================================================
# Summary: Print ablation table
# ============================================================================

class TestAblationSummary:
    """Print a summary table of all models x skip_modes."""

    def test_print_summary(self):
        print("\n" + "=" * 90)
        print(f"{'SKIP FUSION ABLATION SUMMARY':^90}")
        print("=" * 90)
        print(f"\n{'Model':<30} {'skip_mode':<15} {'Params':>10} {'Output Shape':>20}")
        print("-" * 90)

        x = torch.randn(*INPUT_SHAPE)

        for model_name, factory in MODEL_FACTORIES.items():
            for skip_mode in ["fusion", "concat"]:
                model = factory(skip_mode)
                model.eval()
                params = sum(p.numel() for p in model.parameters())
                with torch.no_grad():
                    out = model(x)
                status = "OK" if out.shape == EXPECTED_OUTPUT else "FAIL"
                print(f"  {model_name:<28} {skip_mode:<15} {params:>10,} {str(tuple(out.shape)):>20}  {status}")

        print("-" * 90)
        print(f"  Input shape: {INPUT_SHAPE}")
        print(f"  Expected output: {EXPECTED_OUTPUT}")
        print("=" * 90)
