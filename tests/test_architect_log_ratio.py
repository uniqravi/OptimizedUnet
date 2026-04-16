"""
Test log-ratio FLOPs penalty implementation in Architect.

This verifies that the log-ratio penalty formulation is working correctly:
- penalty = lambda * log(FLOPs / baseline)
- baseline = 1.0 GigaFLOP (fixed)
"""

import torch
import torch.nn as nn
from model.nas.architect import Architect
from model.nas.nas_super_unet import NasSearchSuperUnet3D


def test_architect_baseline_initialization():
    """Test that baseline FLOPs is set to 1.0 GigaFLOP."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=[32, 64, 128],
    )

    architect = Architect(model, arch_lr=3e-4)

    assert hasattr(architect, 'baseline_flops_giga'), "Architect should have baseline_flops_giga"
    assert architect.baseline_flops_giga == 1.0, "Baseline should be 1.0 GigaFLOP"
    print(f"✓ Baseline FLOPs: {architect.baseline_flops_giga} GigaFLOPs")


def test_log_ratio_penalty_computation():
    """Test that log-ratio penalty is computed correctly."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=[32, 64],
    )

    architect = Architect(model, arch_lr=3e-4)

    # Create dummy input and target
    input_tensor = torch.randn(1, 1, 32, 64, 64)
    target = torch.randint(0, 2, (1, 1, 32, 64, 64))

    # Simple criterion
    criterion = nn.CrossEntropyLoss()

    # Test with lambda_flops > 0
    metrics = architect.step(
        input1=input_tensor,
        target=target,
        criterion=lambda logits, target: torch.tensor(0.5, requires_grad=True),
        tau=1.0,
        lambda_flops=0.01,
    )

    # Verify metrics structure
    assert 'total' in metrics, "Should return total loss"
    assert 'seg_loss' in metrics, "Should return segmentation loss"
    assert 'flops' in metrics, "Should return FLOPs"
    assert 'flops_loss' in metrics, "Should return FLOPs loss"

    print(f"\n✓ Metrics returned:")
    print(f"  Total loss: {metrics['total']:.4f}")
    print(f"  Seg loss: {metrics['seg_loss']:.4f}")
    print(f"  FLOPs: {metrics['flops']:.2f} GFLOPs")
    print(f"  FLOPs penalty: {metrics['flops_loss']:.6f}")

    # FLOPs should be positive
    assert metrics['flops'] > 0, "FLOPs should be positive"

    # With baseline=1.0, most architectures will have FLOPs > 1.0
    # So log(FLOPs/baseline) should be positive
    # And flops_loss = lambda * log(FLOPs/baseline) should be positive
    expected_log_ratio = torch.log(torch.tensor(metrics['flops']) / 1.0).item()
    expected_flops_loss = 0.01 * expected_log_ratio

    print(f"\n✓ Verification:")
    print(f"  Expected log(FLOPs/baseline): {expected_log_ratio:.6f}")
    print(f"  Expected flops_loss (0.01 * log_ratio): {expected_flops_loss:.6f}")
    print(f"  Actual flops_loss: {metrics['flops_loss']:.6f}")

    # Allow small numerical differences
    assert abs(metrics['flops_loss'] - expected_flops_loss) < 1e-5, \
        f"FLOPs loss mismatch: {metrics['flops_loss']} != {expected_flops_loss}"


def test_log_ratio_warmup_phase():
    """Test that FLOPs penalty is zero during warmup (lambda_flops=0)."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=[32, 64],
    )

    architect = Architect(model, arch_lr=3e-4)

    input_tensor = torch.randn(1, 1, 32, 64, 64)
    target = torch.randint(0, 2, (1, 1, 32, 64, 64))

    # Test with lambda_flops = 0 (warmup phase)
    metrics = architect.step(
        input1=input_tensor,
        target=target,
        criterion=lambda logits, target: torch.tensor(0.5, requires_grad=True),
        tau=1.0,
        lambda_flops=0.0,  # Warmup!
    )

    # During warmup, FLOPs should be 0 and flops_loss should be 0
    assert metrics['flops'] == 0.0, "FLOPs should be 0 during warmup"
    assert metrics['flops_loss'] == 0.0, "FLOPs loss should be 0 during warmup"
    assert metrics['total'] == metrics['seg_loss'], "Total should equal seg_loss during warmup"

    print(f"✓ Warmup phase (lambda_flops=0):")
    print(f"  Total loss: {metrics['total']:.4f}")
    print(f"  Seg loss: {metrics['seg_loss']:.4f}")
    print(f"  FLOPs: {metrics['flops']:.2f} (skipped)")
    print(f"  FLOPs penalty: {metrics['flops_loss']:.6f} (zero as expected)")


def test_log_ratio_different_lambda():
    """Test that different lambda values scale the penalty correctly."""
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=[32, 64],
    )

    architect = Architect(model, arch_lr=3e-4)

    input_tensor = torch.randn(1, 1, 32, 64, 64)
    target = torch.randint(0, 2, (1, 1, 32, 64, 64))

    # Test with different lambda values
    lambdas = [0.001, 0.01, 0.1]
    penalties = []

    for lam in lambdas:
        metrics = architect.step(
            input1=input_tensor,
            target=target,
            criterion=lambda logits, target: torch.tensor(0.5, requires_grad=True),
            tau=1.0,
            lambda_flops=lam,
        )
        penalties.append(metrics['flops_loss'])
        print(f"  λ={lam:.3f} → flops_penalty={metrics['flops_loss']:.6f}")

    # Penalties should scale linearly with lambda
    # penalty_1 / penalty_0 = lambda_1 / lambda_0
    ratio_01 = penalties[1] / penalties[0] if penalties[0] != 0 else float('inf')
    ratio_12 = penalties[2] / penalties[1] if penalties[1] != 0 else float('inf')

    expected_ratio_01 = lambdas[1] / lambdas[0]  # Should be 10
    expected_ratio_12 = lambdas[2] / lambdas[1]  # Should be 10

    print(f"\n✓ Scaling verification:")
    print(f"  Penalty ratio (0.01/0.001): {ratio_01:.2f} (expected: {expected_ratio_01:.2f})")
    print(f"  Penalty ratio (0.1/0.01): {ratio_12:.2f} (expected: {expected_ratio_12:.2f})")

    assert abs(ratio_01 - expected_ratio_01) < 0.1, "Penalties should scale linearly with lambda"
    assert abs(ratio_12 - expected_ratio_12) < 0.1, "Penalties should scale linearly with lambda"


def test_log_ratio_properties():
    """Test mathematical properties of log-ratio penalty."""
    baseline = 1.0
    eps = 1e-6

    # Test case 1: FLOPs = baseline → penalty = 0
    flops = 1.0
    penalty = torch.log(torch.tensor((flops + eps) / (baseline + eps)))
    assert abs(penalty.item()) < 1e-5, f"Penalty should be ~0 when FLOPs=baseline, got {penalty.item()}"
    print(f"✓ FLOPs={flops:.1f}, baseline={baseline:.1f} → penalty={penalty.item():.6f} (≈0)")

    # Test case 2: FLOPs > baseline → penalty > 0 (penalized)
    flops = 10.0
    penalty = torch.log(torch.tensor((flops + eps) / (baseline + eps)))
    assert penalty.item() > 0, f"Penalty should be positive when FLOPs > baseline"
    print(f"✓ FLOPs={flops:.1f}, baseline={baseline:.1f} → penalty={penalty.item():.6f} (>0, penalized)")

    # Test case 3: FLOPs < baseline → penalty < 0 (rewarded)
    flops = 0.5
    penalty = torch.log(torch.tensor((flops + eps) / (baseline + eps)))
    assert penalty.item() < 0, f"Penalty should be negative when FLOPs < baseline"
    print(f"✓ FLOPs={flops:.1f}, baseline={baseline:.1f} → penalty={penalty.item():.6f} (<0, rewarded)")

    # Test case 4: Symmetry property
    # log(2/1) = -log(0.5/1) (in magnitude)
    penalty_2x = torch.log(torch.tensor(2.0 / 1.0))
    penalty_half = torch.log(torch.tensor(0.5 / 1.0))
    assert abs(abs(penalty_2x.item()) - abs(penalty_half.item())) < 1e-5, \
        "Log-ratio should be symmetric: 2× increase ≈ 0.5× decrease"
    print(f"✓ Symmetry: log(2.0/1.0)={penalty_2x.item():.4f}, log(0.5/1.0)={penalty_half.item():.4f}")


if __name__ == "__main__":
    print("=" * 80)
    print("Testing Log-Ratio FLOPs Penalty Implementation")
    print("=" * 80)

    print("\n1. Testing baseline initialization...")
    test_architect_baseline_initialization()

    print("\n2. Testing log-ratio penalty computation...")
    test_log_ratio_penalty_computation()

    print("\n3. Testing warmup phase (lambda=0)...")
    test_log_ratio_warmup_phase()

    print("\n4. Testing different lambda values...")
    test_log_ratio_different_lambda()

    print("\n5. Testing log-ratio mathematical properties...")
    test_log_ratio_properties()

    print("\n" + "=" * 80)
    print("✅ ALL LOG-RATIO PENALTY TESTS PASSED!")
    print("=" * 80)
