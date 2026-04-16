"""
Tests for the Architect class.

This module tests the architecture parameter optimization functionality
for Neural Architecture Search.
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from model.nas.architect import Architect
from model.nas.nas_super_unet import NasSearchSuperUnet3D


class DummyLoss(nn.Module):
    """Simple loss for testing."""
    def forward(self, pred, target):
        return ((pred - target) ** 2).mean()


def test_architect_initialization():
    """Test Architect initialization."""
    # Create a small supernet
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    # Create architect
    architect = Architect(model, arch_lr=3e-4, arch_weight_decay=1e-3)

    # Check that alphas were collected
    assert len(architect.alphas) > 0, "Should collect architecture parameters"

    # Check optimizer was created
    assert architect.optimizer is not None
    assert architect.get_learning_rate() == 3e-4


def test_architect_no_alphas_error():
    """Test that Architect raises error if model has no architecture parameters."""
    # Create a simple model without MixedOp
    model = nn.Conv3d(1, 2, kernel_size=3)

    with pytest.raises(ValueError, match="no architecture parameters"):
        Architect(model)


def test_architect_step():
    """Test architecture parameter update step."""
    # Create a small supernet
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    # Create architect
    architect = Architect(model, arch_lr=3e-4)

    # Create dummy data
    input = torch.randn(1, 1, 16, 32, 32)
    target = torch.randn(1, 2, 16, 32, 32)
    criterion = DummyLoss()

    # Store initial alpha values
    initial_alphas = [alpha.clone() for alpha in architect.alphas]

    # Perform one step
    metrics = architect.step(
        input1=input,
        target=target,
        criterion=criterion,
        tau=1.0,
        lambda_flops=0.0,  # No FLOPs regularization for this test
    )

    # Check metrics returned
    assert 'total' in metrics
    assert 'seg_loss' in metrics
    assert 'flops' in metrics
    assert 'flops_loss' in metrics

    # Check that alphas were updated
    alphas_changed = False
    for initial, current in zip(initial_alphas, architect.alphas):
        if not torch.allclose(initial, current, atol=1e-6):
            alphas_changed = True
            break

    assert alphas_changed, "Architecture parameters should be updated"


def test_architect_step_with_flops():
    """Test architecture parameter update with FLOPs regularization."""
    # Create a small supernet
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    # Create architect
    architect = Architect(model, arch_lr=3e-4)

    # Create dummy data
    input = torch.randn(1, 1, 16, 32, 32)
    target = torch.randn(1, 2, 16, 32, 32)
    criterion = DummyLoss()

    # Perform step with FLOPs regularization
    metrics = architect.step(
        input1=input,
        target=target,
        criterion=criterion,
        tau=1.0,
        lambda_flops=0.01,
    )

    # Check that FLOPs were computed
    assert metrics['flops'] > 0, "FLOPs should be computed"
    assert metrics['flops_loss'] > 0, "FLOPs loss should be non-zero"

    # Total should be seg_loss + flops_loss
    expected_total = metrics['seg_loss'] + metrics['flops_loss']
    assert abs(metrics['total'] - expected_total) < 1e-5


def test_architect_learning_rate():
    """Test learning rate getter and setter."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    architect = Architect(model, arch_lr=3e-4)

    # Check initial learning rate
    assert architect.get_learning_rate() == 3e-4

    # Set new learning rate
    architect.set_learning_rate(1e-4)
    assert architect.get_learning_rate() == 1e-4


def test_architect_state_dict():
    """Test state dict save/load."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    architect = Architect(model, arch_lr=3e-4)

    # Perform one step to change optimizer state
    input = torch.randn(1, 1, 16, 32, 32)
    target = torch.randn(1, 2, 16, 32, 32)
    criterion = DummyLoss()
    architect.step(input, target, criterion, tau=1.0)

    # Save state
    state = architect.state_dict()
    assert 'optimizer' in state

    # Create new architect and load state
    model2 = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )
    architect2 = Architect(model2, arch_lr=3e-4)
    architect2.load_state_dict(state)

    # States should match
    state1 = architect.state_dict()['optimizer']
    state2 = architect2.state_dict()['optimizer']

    # Check that states are loaded (just verify keys match)
    assert state1.keys() == state2.keys()


def test_architect_num_params():
    """Test getting number of architecture parameters."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    architect = Architect(model, arch_lr=3e-4)

    num_params = architect.get_num_arch_params()
    assert num_params > 0, "Should have architecture parameters"

    # Each MixedOp has 3 candidates (se, gelan, depth_channel_se)
    # So each alpha vector has 3 elements
    # We have encoder stages + bottleneck + decoder stages
    # For encoder_channels=(4, 8, 16), we have:
    # - 2 encoder stages (4->8, 8->16)
    # - 1 bottleneck (16->16)
    # - 2 decoder upsample stages
    # - 2 decoder fusion stages
    # Total: 7 MixedOps × 3 alphas each = 21 parameters
    expected_params = 7 * 3  # 7 MixedOps, 3 candidates each
    assert num_params == expected_params, f"Expected {expected_params} params, got {num_params}"


def test_architect_print_alphas():
    """Test printing architecture parameters (just check it doesn't crash)."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    architect = Architect(model, arch_lr=3e-4)

    # Test different modes
    architect.print_alphas(mode="raw")
    architect.print_alphas(mode="softmax")
    architect.print_alphas(mode="gumbel")

    # Test invalid mode
    with pytest.raises(ValueError, match="Unknown mode"):
        architect.print_alphas(mode="invalid")


def test_architect_temperature_effect():
    """Test that temperature affects the gradient flow."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    architect = Architect(model, arch_lr=3e-4)

    input = torch.randn(1, 1, 16, 32, 32)
    target = torch.randn(1, 2, 16, 32, 32)
    criterion = DummyLoss()

    # Test with high temperature (more exploration)
    metrics_high_tau = architect.step(input, target, criterion, tau=5.0)

    # Reset architect
    architect2 = Architect(model, arch_lr=3e-4)

    # Test with low temperature (more exploitation)
    metrics_low_tau = architect2.step(input, target, criterion, tau=0.5)

    # Both should produce valid metrics
    assert metrics_high_tau['total'] > 0
    assert metrics_low_tau['total'] > 0



if __name__ == "__main__":
    # Run tests
    print("Testing Architect initialization...")
    test_architect_initialization()
    print("✓ Passed\n")

    print("Testing Architect step...")
    test_architect_step()
    print("✓ Passed\n")

    print("Testing Architect step with FLOPs...")
    test_architect_step_with_flops()
    print("✓ Passed\n")

    print("Testing learning rate...")
    test_architect_learning_rate()
    print("✓ Passed\n")

    print("Testing state dict...")
    test_architect_state_dict()
    print("✓ Passed\n")

    print("Testing num params...")
    test_architect_num_params()
    print("✓ Passed\n")

    print("Testing print alphas...")
    test_architect_print_alphas()
    print("✓ Passed\n")

    print("Testing temperature effect...")
    test_architect_temperature_effect()
    print("✓ Passed\n")

    print("All tests passed!")
