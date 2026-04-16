"""
Simple tests for the Architect class (no pytest required).
"""

import sys
from pathlib import Path

from monai.losses import DiceCELoss

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn as nn
from model.nas.architect import Architect
from model.nas.nas_super_unet import NasSearchSuperUnet3D


class DummyLoss(nn.Module):
    """Simple loss for testing."""
    def forward(self, pred, target):
        return ((pred - target) ** 2).mean()


def test_architect_initialization():
    """Test Architect initialization."""
    print("Testing Architect initialization...")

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
    print(f"  ✓ Collected {len(architect.alphas)} architecture parameter tensors")

    # Check optimizer was created
    assert architect.optimizer is not None
    assert architect.get_learning_rate() == 3e-4
    print(f"  ✓ Optimizer created with lr={architect.get_learning_rate()}")

    # Check number of parameters
    num_params = architect.get_num_arch_params()
    print(f"  ✓ Total architecture parameters: {num_params}")

    print("✓ Initialization test passed\n")


def test_architect_step():
    """Test architecture parameter update step."""
    print("Testing architecture parameter update step...")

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
    initial_alphas = [alpha.clone().detach() for alpha in architect.alphas]

    # Perform one step
    metrics = architect.step(
        input1=input,
        target=target,
        criterion=criterion,
        tau=1.0,
        lambda_flops=0.0,
    )

    # Check metrics returned
    assert 'total' in metrics
    assert 'seg_loss' in metrics
    assert 'flops' in metrics
    assert 'flops_loss' in metrics
    print(f"  ✓ Metrics returned: total={metrics['total']:.4f}, seg_loss={metrics['seg_loss']:.4f}")

    # Check that alphas were updated
    alphas_changed = False
    for initial, current in zip(initial_alphas, architect.alphas):
        if not torch.allclose(initial, current, atol=1e-6):
            alphas_changed = True
            break

    assert alphas_changed, "Architecture parameters should be updated"
    print(f"  ✓ Architecture parameters were updated")

    print("✓ Step test passed\n")


def test_architect_step_with_flops():
    """Test architecture parameter update with FLOPs regularization."""
    print("Testing architecture update with FLOPs regularization...")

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
    print(f"  ✓ FLOPs computed: {metrics['flops']:.4f} GFLOPs")
    print(f"  ✓ FLOPs loss: {metrics['flops_loss']:.6f}")

    # Total should be seg_loss + flops_loss
    expected_total = metrics['seg_loss'] + metrics['flops_loss']
    assert abs(metrics['total'] - expected_total) < 1e-5
    print(f"  ✓ Total loss = seg_loss + flops_loss: {metrics['total']:.4f}")

    print("✓ FLOPs regularization test passed\n")


def test_architect_learning_rate():
    """Test learning rate getter and setter."""
    print("Testing learning rate management...")

    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    architect = Architect(model, arch_lr=3e-4)

    # Check initial learning rate
    assert architect.get_learning_rate() == 3e-4
    print(f"  ✓ Initial learning rate: {architect.get_learning_rate()}")

    # Set new learning rate
    architect.set_learning_rate(1e-4)
    assert architect.get_learning_rate() == 1e-4
    print(f"  ✓ Updated learning rate: {architect.get_learning_rate()}")

    print("✓ Learning rate test passed\n")


def test_architect_print_alphas():
    """Test printing architecture parameters."""
    print("Testing architecture parameter printing...")

    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    architect = Architect(model, arch_lr=3e-4)

    # Test different modes (just verify they don't crash)
    print("\n  Testing 'raw' mode:")
    architect.print_alphas(mode="raw")

    print("\n  Testing 'softmax' mode:")
    architect.print_alphas(mode="softmax")

    print("\n  Testing 'gumbel' mode:")
    architect.print_alphas(mode="gumbel")

    print("✓ Print alphas test passed\n")


def test_complete_workflow():
    """Test a complete NAS workflow simulation."""
    print("Testing complete NAS workflow simulation...")

    # Create supernet
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    # Create architect for alpha optimization
    architect = Architect(model, arch_lr=3e-4)

    # Create weight optimizer
    weight_optimizer = torch.optim.SGD(model.parameters(), lr=0.025, momentum=0.9)

    # Create loss
    criterion = DummyLoss()

    # Simulate a few training iterations
    print(f"  Initial architecture parameters:")
    for i, alpha in enumerate(architect.alphas[:3]):  # Show first 3
        probs = torch.softmax(alpha, dim=0)
        print(f"    Alpha {i}: {probs.detach().cpu().numpy()}")

    for iteration in range(3):
        # Simulate training batch (for weight update)
        train_input = torch.randn(1, 1, 16, 32, 32)
        train_target = torch.randn(1, 2, 16, 32, 32)

        # Step 1: Update network weights on training set
        weight_optimizer.zero_grad()
        train_logits = model(train_input, tau=max(0.5, 1.0 - iteration * 0.1))
        train_loss = criterion(train_logits, train_target)
        train_loss.backward()
        weight_optimizer.step()

        # Simulate validation batch (for architecture update)
        val_input = torch.randn(1, 1, 16, 32, 32)
        val_target = torch.randn(1, 2, 16, 32, 32)

        # Step 2: Update architecture parameters on validation set
        arch_metrics = architect.step(
            input1=val_input,
            target=val_target,
            criterion=criterion,
            tau=max(0.5, 1.0 - iteration * 0.1),  # Temperature annealing
            lambda_flops=0.01,
        )

        print(f"\n  Iteration {iteration + 1}:")
        print(f"    Arch loss: {arch_metrics['total']:.4f} (seg={arch_metrics['seg_loss']:.4f}, flops={arch_metrics['flops']:.4f} GFLOPs)")
        print(f"    Weight loss: {train_loss.item():.4f}")

    print(f"\n  Final architecture parameters:")
    for i, alpha in enumerate(architect.alphas[:3]):  # Show first 3
        probs = torch.softmax(alpha, dim=0)
        print(f"    Alpha {i}: {probs.detach().cpu().numpy()}")

    print("\n✓ Complete workflow test passed\n")


def test_nas_with_both_steps():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Supernet with anisotropic stems ON (equalize in-plane):
    net = NasSearchSuperUnet3D(
        in_channels=1, num_classes=2,
        stem_kernel_size=(1,3,3),
        stem_stride=(1,2,2),   # anisotropic equalization
        encoder_channels=(16,24,32,48),
    ).to(device)

    criterion = DiceCELoss(
        include_background=True,
        to_onehot_y=True,  # Convert target to one-hot encoding
        softmax=True,  # Apply softmax to logits
        lambda_dice=1.0,
        lambda_ce=1.0,
        smooth_nr=1.0,
        smooth_dr=1.0,
    )

    # Two optimizers
    w_opt = torch.optim.Adam(
        net.weight_parameters(),
        lr=3e-4,
        betas=(0.5, 0.999),  # Following DARTS paper
        weight_decay=1e-5,
    )
    arch = Architect(net, arch_lr=3e-4)

    # Dummy train/val batches
    train_x = torch.randn(2, 1, 24, 64, 64, device=device)
    train_y = torch.randint(0, 2, (2, 1, 24, 64, 64), device=device)  # (B, 1, D, H, W) for MONAI

    val_x = torch.randn(2, 1, 20, 60, 60, device=device)
    val_y = torch.randint(0, 2, (2, 1, 20, 60, 60), device=device)  # (B, 1, D, H, W) for MONAI

    # --- one iteration ---
    net.train()

    # (1) w-step on training
    w_opt.zero_grad(set_to_none=True)
    logits = net(train_x, tau=1.0)
    loss = criterion(logits, train_y)
    loss.backward()
    w_opt.step()

    # (2) α-step on validation (with FLOPs)
    net.eval()  # eval is optional for norm/act; α grads come from alphas anyway
    with torch.set_grad_enabled(True):
        metrics = arch.step(
            input1=val_x, target=val_y, criterion=criterion,
            tau=1.0, lambda_flops=1e-3
        )

    print("✅ bilevel smoke test OK")
    print({k: float(v) for k, v in metrics.items()})


if __name__ == "__main__":
    print("="*70)
    print("Running Architect Class Tests")
    print("="*70 + "\n")

    test_architect_initialization()
    test_architect_step()
    test_architect_step_with_flops()
    test_architect_learning_rate()
    test_architect_print_alphas()
    test_complete_workflow()
    test_nas_with_both_steps()

    print("="*70)
    print("All tests passed! ✓")
    print("="*70)
