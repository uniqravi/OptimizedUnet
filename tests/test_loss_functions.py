"""
Tests for loss functions (Dice Loss and Hybrid Loss).
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import torch.nn as nn

from model.network_building_block.dice_loss import DiceLoss, GeneralizedDiceLoss
from model.network_building_block.hybrid_loss import (
    HybridLoss,
    FocalDiceLoss,
    TverskyLoss,
)


def test_dice_loss_basic():
    """Test basic Dice Loss functionality."""
    print("Testing Dice Loss basic functionality...")

    loss_fn = DiceLoss()

    # 3D case
    logits = torch.randn(2, 2, 16, 32, 32)  # (B, C, D, H, W)
    target = torch.randint(0, 2, (2, 16, 32, 32))  # (B, D, H, W)

    loss = loss_fn(logits, target)
    assert loss.item() >= 0 and loss.item() <= 1, "Dice loss should be in [0, 1]"
    print(f"  ✓ 3D Dice Loss: {loss.item():.4f}")

    # 2D case
    logits_2d = torch.randn(2, 2, 128, 128)  # (B, C, H, W)
    target_2d = torch.randint(0, 2, (2, 128, 128))  # (B, H, W)

    loss_2d = loss_fn(logits_2d, target_2d)
    assert loss_2d.item() >= 0 and loss_2d.item() <= 1
    print(f"  ✓ 2D Dice Loss: {loss_2d.item():.4f}")

    print("✓ Dice Loss basic test passed\n")


def test_dice_loss_perfect_prediction():
    """Test that perfect prediction gives loss ≈ 0."""
    print("Testing Dice Loss with perfect prediction...")

    loss_fn = DiceLoss(smooth=1e-5)

    # Create perfect prediction
    batch_size = 2
    num_classes = 3
    spatial_shape = (16, 32, 32)

    target = torch.randint(0, num_classes, (batch_size, *spatial_shape))

    # Create perfect logits (one-hot with high confidence)
    logits = torch.zeros(batch_size, num_classes, *spatial_shape)
    for b in range(batch_size):
        for c in range(num_classes):
            logits[b, c] = (target[b] == c).float() * 10.0  # High confidence

    loss = loss_fn(logits, target)
    print(f"  Loss with perfect prediction: {loss.item():.6f}")
    assert loss.item() < 0.01, "Perfect prediction should give near-zero loss"

    print("✓ Perfect prediction test passed\n")


def test_dice_loss_worst_prediction():
    """Test that worst prediction gives loss ≈ 1."""
    print("Testing Dice Loss with worst prediction...")

    loss_fn = DiceLoss()

    # Create worst prediction (completely wrong)
    batch_size = 2
    num_classes = 2
    spatial_shape = (16, 32, 32)

    target = torch.zeros(batch_size, *spatial_shape, dtype=torch.long)  # All class 0

    # Predict all class 1
    logits = torch.zeros(batch_size, num_classes, *spatial_shape)
    logits[:, 1] = 10.0  # High confidence for class 1
    logits[:, 0] = -10.0  # Low confidence for class 0

    loss = loss_fn(logits, target)
    print(f"  Loss with worst prediction: {loss.item():.6f}")
    assert loss.item() > 0.9, "Worst prediction should give near-maximum loss"

    print("✓ Worst prediction test passed\n")


def test_dice_loss_multiclass():
    """Test Dice Loss with multi-class segmentation."""
    print("Testing Dice Loss with multi-class...")

    num_classes = 5
    loss_fn = DiceLoss()

    logits = torch.randn(2, num_classes, 16, 32, 32)
    target = torch.randint(0, num_classes, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    assert loss.item() >= 0 and loss.item() <= 1
    print(f"  ✓ Multi-class ({num_classes} classes) Dice Loss: {loss.item():.4f}")

    print("✓ Multi-class test passed\n")


def test_dice_loss_class_weights():
    """Test Dice Loss with class weights."""
    print("Testing Dice Loss with class weights...")

    num_classes = 3
    # Weight class 1 and 2 more heavily than class 0 (background)
    class_weights = torch.tensor([0.1, 1.0, 1.0])

    loss_fn = DiceLoss(weight=class_weights)

    logits = torch.randn(2, num_classes, 16, 32, 32)
    target = torch.randint(0, num_classes, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    print(f"  ✓ Weighted Dice Loss: {loss.item():.4f}")

    print("✓ Class weights test passed\n")


def test_dice_loss_ignore_background():
    """Test Dice Loss with background ignored."""
    print("Testing Dice Loss with ignore_background...")

    loss_fn = DiceLoss(ignore_background=True)

    logits = torch.randn(2, 3, 16, 32, 32)
    target = torch.randint(0, 3, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    print(f"  ✓ Dice Loss (ignore background): {loss.item():.4f}")

    print("✓ Ignore background test passed\n")


def test_generalized_dice_loss():
    """Test Generalized Dice Loss."""
    print("Testing Generalized Dice Loss...")

    loss_fn = GeneralizedDiceLoss(ignore_background=True)

    logits = torch.randn(2, 4, 16, 32, 32)
    target = torch.randint(0, 4, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    assert loss.item() >= 0 and loss.item() <= 1
    print(f"  ✓ Generalized Dice Loss: {loss.item():.4f}")

    print("✓ Generalized Dice Loss test passed\n")


def test_hybrid_loss_basic():
    """Test Hybrid Loss (CE + Dice)."""
    print("Testing Hybrid Loss (CE + Dice)...")

    loss_fn = HybridLoss()

    logits = torch.randn(2, 2, 16, 32, 32)
    target = torch.randint(0, 2, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    assert loss.item() >= 0
    print(f"  ✓ Hybrid Loss: {loss.item():.4f}")

    # Test component losses
    components = loss_fn.get_component_losses(logits, target)
    print(f"    - CE Loss: {components['ce']:.4f}")
    print(f"    - Dice Loss: {components['dice']:.4f}")
    print(f"    - Total: {components['total']:.4f}")

    assert abs(components['total'] - loss.item()) < 1e-5

    print("✓ Hybrid Loss basic test passed\n")


def test_hybrid_loss_custom_weights():
    """Test Hybrid Loss with custom weighting."""
    print("Testing Hybrid Loss with custom weights...")

    # Emphasize Dice loss
    loss_fn = HybridLoss(ce_weight=0.5, dice_weight=1.5)

    logits = torch.randn(2, 3, 16, 32, 32)
    target = torch.randint(0, 3, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    components = loss_fn.get_component_losses(logits, target)

    print(f"  ✓ Hybrid Loss (0.5 CE + 1.5 Dice): {loss.item():.4f}")
    print(f"    - CE: {components['ce']:.4f}, Dice: {components['dice']:.4f}")

    # Verify weighting
    expected = 0.5 * components['ce'] + 1.5 * components['dice']
    assert abs(loss.item() - expected) < 1e-5

    print("✓ Custom weights test passed\n")


def test_hybrid_loss_with_class_weights():
    """Test Hybrid Loss with class weights."""
    print("Testing Hybrid Loss with class weights...")

    num_classes = 3
    class_weights = torch.tensor([0.2, 1.0, 1.0])

    loss_fn = HybridLoss(class_weights=class_weights)

    logits = torch.randn(2, num_classes, 16, 32, 32)
    target = torch.randint(0, num_classes, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    print(f"  ✓ Hybrid Loss with class weights: {loss.item():.4f}")

    print("✓ Class weights test passed\n")


def test_hybrid_loss_gdl():
    """Test Hybrid Loss with Generalized Dice."""
    print("Testing Hybrid Loss with Generalized Dice...")

    loss_fn = HybridLoss(use_gdl=True, ignore_background=True)

    logits = torch.randn(2, 4, 16, 32, 32)
    target = torch.randint(0, 4, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    print(f"  ✓ Hybrid Loss (CE + GDL): {loss.item():.4f}")

    print("✓ Generalized Dice hybrid test passed\n")


def test_focal_dice_loss():
    """Test Focal + Dice Loss."""
    print("Testing Focal + Dice Loss...")

    loss_fn = FocalDiceLoss(focal_gamma=2.0)

    logits = torch.randn(2, 3, 16, 32, 32)
    target = torch.randint(0, 3, (2, 16, 32, 32))

    loss = loss_fn(logits, target)
    assert loss.item() >= 0
    print(f"  ✓ Focal + Dice Loss: {loss.item():.4f}")

    print("✓ Focal Dice Loss test passed\n")


def test_tversky_loss():
    """Test Tversky Loss."""
    print("Testing Tversky Loss...")

    # Standard (equivalent to Dice)
    loss_fn_dice = TverskyLoss(alpha=0.5, beta=0.5)

    # Emphasize recall
    loss_fn_recall = TverskyLoss(alpha=0.3, beta=0.7)

    logits = torch.randn(2, 2, 16, 32, 32)
    target = torch.randint(0, 2, (2, 16, 32, 32))

    loss_dice = loss_fn_dice(logits, target)
    loss_recall = loss_fn_recall(logits, target)

    print(f"  ✓ Tversky Loss (α=0.5, β=0.5): {loss_dice.item():.4f}")
    print(f"  ✓ Tversky Loss (α=0.3, β=0.7): {loss_recall.item():.4f}")

    assert loss_dice.item() >= 0 and loss_dice.item() <= 1
    assert loss_recall.item() >= 0 and loss_recall.item() <= 1

    print("✓ Tversky Loss test passed\n")


def test_gradient_flow():
    """Test that gradients flow properly through loss functions."""
    print("Testing gradient flow...")

    # Create a simple model
    model = nn.Conv3d(1, 2, kernel_size=3, padding=1)

    # Test Dice Loss
    dice_loss_fn = DiceLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    input = torch.randn(1, 1, 8, 16, 16)
    target = torch.randint(0, 2, (1, 8, 16, 16))

    # Forward
    logits = model(input)
    loss = dice_loss_fn(logits, target)

    # Backward
    optimizer.zero_grad()
    loss.backward()

    # Check gradients exist
    has_grad = False
    for param in model.parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_grad = True
            break

    assert has_grad, "Gradients should flow through Dice Loss"
    print("  ✓ Dice Loss gradients OK")

    # Test Hybrid Loss
    hybrid_loss_fn = HybridLoss()
    optimizer.zero_grad()

    logits = model(input)
    loss = hybrid_loss_fn(logits, target)
    loss.backward()

    has_grad = False
    for param in model.parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_grad = True
            break

    assert has_grad, "Gradients should flow through Hybrid Loss"
    print("  ✓ Hybrid Loss gradients OK")

    print("✓ Gradient flow test passed\n")


def test_loss_with_architect():
    """Test using loss functions with Architect class."""
    print("Testing loss functions with Architect class...")

    from model.nas.nas_super_unet import NasSearchSuperUnet3D
    from model.nas.architect import Architect

    # Create supernet
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )

    # Create loss function
    criterion = HybridLoss()

    # Create architect
    architect = Architect(model, arch_lr=3e-4)

    # Create data
    input = torch.randn(1, 1, 8, 16, 16)
    target = torch.randint(0, 2, (1, 8, 16, 16))

    # Test step with hybrid loss
    metrics = architect.step(
        input=input,
        target=target,
        criterion=criterion,
        tau=1.0,
        lambda_flops=0.01,
    )

    assert 'total' in metrics
    assert 'seg_loss' in metrics
    print(f"  ✓ Architect step with Hybrid Loss: {metrics['total']:.4f}")

    print("✓ Architect integration test passed\n")


if __name__ == "__main__":
    print("="*70)
    print("Running Loss Function Tests")
    print("="*70 + "\n")

    test_dice_loss_basic()
    test_dice_loss_perfect_prediction()
    test_dice_loss_worst_prediction()
    test_dice_loss_multiclass()
    test_dice_loss_class_weights()
    test_dice_loss_ignore_background()
    test_generalized_dice_loss()
    test_hybrid_loss_basic()
    test_hybrid_loss_custom_weights()
    test_hybrid_loss_with_class_weights()
    test_hybrid_loss_gdl()
    test_focal_dice_loss()
    test_tversky_loss()
    test_gradient_flow()
    test_loss_with_architect()

    print("="*70)
    print("All loss function tests passed! ✓")
    print("="*70)
