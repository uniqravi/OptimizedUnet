"""
Demo script showing how to use different loss functions with MONAI.

This script demonstrates:
1. Basic usage of MONAI loss functions
2. Integration with NAS training
3. Loss comparison on sample data
4. Component loss monitoring
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from monai.losses import (
    DiceLoss,
    DiceCELoss,
    FocalLoss,
    TverskyLoss,
    GeneralizedDiceLoss,
)


def demo_basic_usage():
    """Demonstrate basic usage of each loss function."""
    print("="*70)
    print("DEMO 1: Basic Usage of MONAI Loss Functions")
    print("="*70 + "\n")

    # Create sample data (binary segmentation)
    # MONAI expects target with channel dimension: (B, 1, D, H, W)
    batch_size = 2
    num_classes = 2
    spatial_shape = (16, 32, 32)  # (D, H, W)

    logits = torch.randn(batch_size, num_classes, *spatial_shape)
    target = torch.randint(0, num_classes, (batch_size, 1, *spatial_shape))

    print(f"Input shape: {logits.shape}")
    print(f"Target shape: {target.shape}\n")

    # 1. Dice Loss
    print("1. MONAI Dice Loss:")
    dice_loss = DiceLoss(
        include_background=True,
        to_onehot_y=True,  # Convert target to one-hot
        softmax=True,      # Apply softmax to logits
    )
    loss = dice_loss(logits, target)
    print(f"   Loss value: {loss.item():.4f}\n")

    # 2. Generalized Dice Loss
    print("2. MONAI Generalized Dice Loss:")
    gdl = GeneralizedDiceLoss(
        include_background=False,  # Ignore background class
        to_onehot_y=True,
        softmax=True,
    )
    loss = gdl(logits, target)
    print(f"   Loss value: {loss.item():.4f}\n")

    # 3. DiceCE Loss (Dice + Cross-Entropy - Industry Standard)
    print("3. MONAI DiceCE Loss (Dice + CE):")
    dice_ce = DiceCELoss(
        include_background=True,
        to_onehot_y=True,
        softmax=True,
        lambda_dice=1.0,  # Weight for Dice component
        lambda_ce=1.0,    # Weight for CE component
    )
    loss = dice_ce(logits, target)
    print(f"   Total loss: {loss.item():.4f}\n")

    # 4. Focal Loss
    print("4. MONAI Focal Loss:")
    focal = FocalLoss(
        include_background=True,
        to_onehot_y=True,
        gamma=2.0,  # Focusing parameter
    )
    loss = focal(logits, target)
    print(f"   Loss value: {loss.item():.4f}\n")

    # 5. Tversky Loss
    print("5. MONAI Tversky Loss (emphasize recall):")
    tversky = TverskyLoss(
        include_background=True,
        to_onehot_y=True,
        softmax=True,
        alpha=0.3,  # False positive weight
        beta=0.7,   # False negative weight (higher = emphasize recall)
    )
    loss = tversky(logits, target)
    print(f"   Loss value: {loss.item():.4f}\n")


def demo_multiclass():
    """Demonstrate multi-class segmentation."""
    print("="*70)
    print("DEMO 2: Multi-Class Segmentation")
    print("="*70 + "\n")

    # 4-class segmentation (e.g., background, liver, kidney, spleen)
    batch_size = 2
    num_classes = 4
    spatial_shape = (16, 32, 32)

    logits = torch.randn(batch_size, num_classes, *spatial_shape)
    target = torch.randint(0, num_classes, (batch_size, 1, *spatial_shape))

    print(f"Number of classes: {num_classes}")
    print(f"Input shape: {logits.shape}\n")

    # DiceCE loss (standard for multi-class segmentation)
    dice_ce = DiceCELoss(
        include_background=False,  # Ignore background in Dice
        to_onehot_y=True,
        softmax=True,
        lambda_dice=1.0,
        lambda_ce=1.0,
    )
    loss = dice_ce(logits, target)

    print(f"DiceCE Loss (ignore background):")
    print(f"  Total: {loss.item():.4f}\n")


def demo_class_imbalance():
    """Demonstrate handling severe class imbalance."""
    print("="*70)
    print("DEMO 3: Handling Severe Class Imbalance")
    print("="*70 + "\n")

    # Simulate severe imbalance (e.g., small tumor in large volume)
    batch_size = 1
    num_classes = 2
    spatial_shape = (32, 64, 64)

    # Create target with only 1% positive pixels
    target = torch.zeros(batch_size, 1, *spatial_shape, dtype=torch.long)
    # Small tumor region
    target[:, :, 10:15, 20:25, 20:25] = 1

    total_pixels = target.numel()
    positive_pixels = (target == 1).sum().item()
    imbalance_ratio = total_pixels / positive_pixels if positive_pixels > 0 else 0

    print(f"Total pixels: {total_pixels:,}")
    print(f"Positive pixels: {positive_pixels:,}")
    print(f"Imbalance ratio: {imbalance_ratio:.1f}:1\n")

    # Create predictions (random for demo)
    logits = torch.randn(batch_size, num_classes, *spatial_shape)

    # Compare different loss functions
    print("Loss comparison for imbalanced data:")

    # Standard Dice
    dice = DiceLoss(
        include_background=True,
        to_onehot_y=True,
        softmax=True,
    )
    loss_dice = dice(logits, target)
    print(f"  1. Dice Loss: {loss_dice.item():.4f}")

    # Generalized Dice (handles imbalance better)
    gdl = GeneralizedDiceLoss(
        include_background=False,
        to_onehot_y=True,
        softmax=True,
    )
    loss_gdl = gdl(logits, target)
    print(f"  2. Generalized Dice Loss: {loss_gdl.item():.4f}")

    # DiceCE
    dice_ce = DiceCELoss(
        include_background=False,
        to_onehot_y=True,
        softmax=True,
    )
    loss_dice_ce = dice_ce(logits, target)
    print(f"  3. DiceCE Loss: {loss_dice_ce.item():.4f}")

    # Tversky with recall emphasis
    tversky = TverskyLoss(
        include_background=False,
        to_onehot_y=True,
        softmax=True,
        alpha=0.3,
        beta=0.7,
    )
    loss_tversky = tversky(logits, target)
    print(f"  4. Tversky (recall): {loss_tversky.item():.4f}\n")


def demo_nas_integration():
    """Demonstrate integration with NAS training."""
    print("="*70)
    print("DEMO 4: Integration with NAS Training")
    print("="*70 + "\n")

    from model.nas.nas_super_unet import NasSearchSuperUnet3D
    from model.nas.architect import Architect

    # Create supernet
    print("Creating NAS supernet...")
    supernet = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=(4, 8, 16),
    )
    print("✓ Supernet created\n")

    # Create loss function (MONAI DiceCE - industry standard)
    print("Creating MONAI DiceCE Loss...")
    criterion = DiceCELoss(
        include_background=True,
        to_onehot_y=True,
        softmax=True,
        lambda_dice=1.0,
        lambda_ce=1.0,
    )
    print("✓ Loss function created\n")

    # Create architect
    print("Creating Architect...")
    architect = Architect(supernet, arch_lr=3e-4)
    print(f"✓ Architect created with {architect.get_num_arch_params()} architecture parameters\n")

    # Create weight optimizer
    weight_optimizer = torch.optim.SGD(supernet.weight_parameters(), lr=0.025)

    # Simulate training and validation batches
    train_images = torch.randn(1, 1, 8, 16, 16)
    train_labels = torch.randint(0, 2, (1, 1, 8, 16, 16))

    val_images = torch.randn(1, 1, 8, 16, 16)
    val_labels = torch.randint(0, 2, (1, 1, 8, 16, 16))

    print("Performing bi-level optimization:")
    print("-" * 70)

    # Step 1: Update network weights on training set
    print("\nStep 1: Update weights (w) on training set...")
    weight_optimizer.zero_grad()
    train_logits = supernet(train_images, tau=1.0)
    train_loss = criterion(train_logits, train_labels)
    train_loss.backward()
    weight_optimizer.step()
    print("✓ Weights updated")
    print(f"  Training loss: {train_loss.item():.4f}")

    # Step 2: Update architecture parameters on validation set
    print("\nStep 2: Update architecture (α) on validation set...")
    arch_metrics = architect.step(
        input1=val_images,
        target=val_labels,
        criterion=criterion,
        tau=1.0,
        lambda_flops=0.01,
    )
    print("✓ Architecture updated")
    print(f"  Total loss: {arch_metrics['total']:.4f}")
    print(f"  - Segmentation loss: {arch_metrics['seg_loss']:.4f}")
    print(f"  - FLOPs: {arch_metrics['flops']:.2f} GFLOPs")
    print(f"  - FLOPs loss: {arch_metrics['flops_loss']:.6f}\n")


def demo_loss_comparison():
    """Compare all loss functions on the same data."""
    print("="*70)
    print("DEMO 5: MONAI Loss Function Comparison")
    print("="*70 + "\n")

    # Create sample data
    batch_size = 2
    num_classes = 3
    spatial_shape = (16, 32, 32)

    logits = torch.randn(batch_size, num_classes, *spatial_shape)
    target = torch.randint(0, num_classes, (batch_size, 1, *spatial_shape))

    print(f"Comparing all loss functions on same data:")
    print(f"  Input: {logits.shape}")
    print(f"  Target: {target.shape}")
    print(f"  Classes: {num_classes}\n")

    # Define all loss functions
    losses = {
        "Dice Loss": DiceLoss(
            include_background=True,
            to_onehot_y=True,
            softmax=True,
        ),
        "Dice Loss (no bg)": DiceLoss(
            include_background=False,
            to_onehot_y=True,
            softmax=True,
        ),
        "Generalized Dice": GeneralizedDiceLoss(
            include_background=False,
            to_onehot_y=True,
            softmax=True,
        ),
        "DiceCE (1:1)": DiceCELoss(
            include_background=True,
            to_onehot_y=True,
            softmax=True,
            lambda_dice=1.0,
            lambda_ce=1.0,
        ),
        "DiceCE (2:1)": DiceCELoss(
            include_background=True,
            to_onehot_y=True,
            softmax=True,
            lambda_dice=2.0,
            lambda_ce=1.0,
        ),
        "Focal (γ=2.0)": FocalLoss(
            include_background=True,
            to_onehot_y=True,
            gamma=2.0,
        ),
        "Tversky (balanced)": TverskyLoss(
            include_background=True,
            to_onehot_y=True,
            softmax=True,
            alpha=0.5,
            beta=0.5,
        ),
        "Tversky (recall)": TverskyLoss(
            include_background=True,
            to_onehot_y=True,
            softmax=True,
            alpha=0.3,
            beta=0.7,
        ),
        "Tversky (precision)": TverskyLoss(
            include_background=True,
            to_onehot_y=True,
            softmax=True,
            alpha=0.7,
            beta=0.3,
        ),
    }

    # Compute all losses
    print("Loss values:")
    print("-" * 70)
    for name, loss_fn in losses.items():
        loss_value = loss_fn(logits, target)
        print(f"  {name:30s}: {loss_value.item():.4f}")
    print()


if __name__ == "__main__":
    print("\n" + "="*70)
    print(" MONAI Loss Functions Demo for OptimizedUnet")
    print("="*70 + "\n")

    demo_basic_usage()
    demo_multiclass()
    demo_class_imbalance()
    demo_nas_integration()
    demo_loss_comparison()

    print("="*70)
    print(" Demo Complete!")
    print("="*70 + "\n")

    print("Key Takeaways:")
    print("  - MONAI provides industry-standard loss functions")
    print("  - DiceCELoss is recommended for medical image segmentation")
    print("  - Use include_background=False to ignore background class")
    print("  - Generalized Dice handles class imbalance well")
    print("  - Tversky Loss allows fine-tuning precision/recall trade-off")
    print()

    print("Next steps:")
    print("  1. Run this demo: python examples/loss_functions_demo.py")
    print("  2. Run tests: pytest tests/test_loss_functions.py")
    print("  3. Integrate with your training loop")
    print()
