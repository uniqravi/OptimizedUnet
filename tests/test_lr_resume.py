"""
Test: Verify LR manual override works correctly when resuming from checkpoint.

Tests that:
1. lr_manual_override properly overrides BOTH lr AND initial_lr
2. Scheduler uses the new base LR after override (not the checkpoint's old LR)
3. Changing scheduler type while resuming works
"""
import torch
import torch.nn as nn
import tempfile
import os
import math


def make_simple_model():
    """Tiny model for testing."""
    return nn.Linear(4, 2)


def build_cosine_scheduler(optimizer, total_epochs=500, warmup_epochs=5, min_lr=1e-7, base_lr=1e-3):
    """Same cosine scheduler as trainer.py."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
            cosine_factor = 0.5 * (1 + math.cos(math.pi * progress))
            min_factor = min_lr / base_lr
            return min_factor + (1.0 - min_factor) * cosine_factor
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_poly_scheduler(optimizer, total_epochs=500, warmup_epochs=5, min_lr=1e-7, base_lr=3e-4, power=0.9):
    """Same poly scheduler as trainer.py."""
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            progress = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
            poly_factor = (1.0 - progress) ** power
            min_factor = min_lr / base_lr
            return max(min_factor, poly_factor)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def test_bug_lr_override_without_initial_lr_fix():
    """
    DEMONSTRATES THE BUG: lr_manual_override only sets 'lr', not 'initial_lr'.
    After scheduler.step(), the LR reverts to the checkpoint's base LR.
    """
    model = make_simple_model()

    # === Phase 1: Original training at LR=0.001, save checkpoint at epoch 142 ===
    original_lr = 0.001
    optimizer = torch.optim.AdamW(model.parameters(), lr=original_lr)
    scheduler = build_cosine_scheduler(optimizer, base_lr=original_lr)

    # Simulate 142 epochs
    for epoch in range(142):
        scheduler.step()

    lr_at_142 = optimizer.param_groups[0]['lr']
    print(f"LR at epoch 142: {lr_at_142:.6e}")

    # Save checkpoint
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": 141,
    }

    # === Phase 2: Resume with new LR=0.0003 (BUG version - only set 'lr') ===
    new_lr = 0.0003
    model2 = make_simple_model()
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=new_lr)
    scheduler2 = build_cosine_scheduler(optimizer2, base_lr=new_lr)

    # Load checkpoint (simulates load_checkpoint)
    model2.load_state_dict(checkpoint["model_state_dict"])
    optimizer2.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler2.load_state_dict(checkpoint["scheduler_state_dict"])

    # BUG: Only set 'lr', not 'initial_lr'
    for pg in optimizer2.param_groups:
        pg['lr'] = new_lr

    lr_after_override = optimizer2.param_groups[0]['lr']
    initial_lr_after_override = optimizer2.param_groups[0]['initial_lr']
    print(f"\nAfter lr_manual_override (BUG version):")
    print(f"  lr = {lr_after_override:.6e}  (correct: {new_lr:.6e})")
    print(f"  initial_lr = {initial_lr_after_override:.6e}  (WRONG! should be {new_lr:.6e}, is {original_lr:.6e})")

    # Now scheduler.step() will use initial_lr (0.001) not new_lr (0.0003)
    scheduler2.step()
    lr_after_step = optimizer2.param_groups[0]['lr']
    print(f"  lr after scheduler.step() = {lr_after_step:.6e}")
    print(f"  Expected ~{new_lr:.6e} * lambda, but got ~{original_lr:.6e} * lambda")

    # The LR is based on original 0.001, NOT 0.0003!
    assert initial_lr_after_override == original_lr, "initial_lr should still be old value (this is the bug)"
    assert lr_after_step > new_lr * 0.5, "Scheduler reverted to old base LR!"
    print("\n  >>> BUG CONFIRMED: scheduler ignores lr_manual_override <<<")


def test_fix_lr_override_with_initial_lr():
    """
    FIXED VERSION: Set both 'lr' AND 'initial_lr', and reset scheduler state.
    """
    model = make_simple_model()

    # === Phase 1: Original training at LR=0.001, save checkpoint at epoch 142 ===
    original_lr = 0.001
    optimizer = torch.optim.AdamW(model.parameters(), lr=original_lr)
    scheduler = build_cosine_scheduler(optimizer, base_lr=original_lr)

    for epoch in range(142):
        scheduler.step()

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": 141,
    }

    # === Phase 2: Resume with new LR=0.0003 (FIXED version) ===
    new_lr = 0.0003
    resume_epoch = 142
    total_epochs = 500

    model2 = make_simple_model()
    optimizer2 = torch.optim.AdamW(model2.parameters(), lr=new_lr)

    # Load optimizer state from checkpoint
    model2.load_state_dict(checkpoint["model_state_dict"])
    optimizer2.load_state_dict(checkpoint["optimizer_state_dict"])

    # FIX: Set BOTH lr and initial_lr
    for pg in optimizer2.param_groups:
        pg['lr'] = new_lr
        pg['initial_lr'] = new_lr

    # FIX: Build FRESH scheduler with new base LR (don't load old scheduler state)
    scheduler2 = build_poly_scheduler(optimizer2, total_epochs=total_epochs, base_lr=new_lr)
    # Advance scheduler to current epoch so it knows where we are
    # LambdaLR with last_epoch param:
    scheduler2 = build_poly_scheduler(optimizer2, total_epochs=total_epochs, base_lr=new_lr)
    scheduler2.last_epoch = resume_epoch

    lr_after_fix = optimizer2.param_groups[0]['lr']
    initial_lr_after_fix = optimizer2.param_groups[0]['initial_lr']
    print(f"\nAfter FIXED lr_manual_override:")
    print(f"  lr = {lr_after_fix:.6e}")
    print(f"  initial_lr = {initial_lr_after_fix:.6e}")

    # Scheduler step should use new base LR
    scheduler2.step()
    lr_after_step = optimizer2.param_groups[0]['lr']
    print(f"  lr after scheduler.step() = {lr_after_step:.6e}")

    # Compute expected: poly schedule at epoch 143 with base_lr=0.0003
    progress = (143 - 5) / max(1, (500 - 5))
    expected_factor = (1.0 - progress) ** 0.9
    expected_lr = new_lr * expected_factor
    print(f"  Expected lr ≈ {expected_lr:.6e}")

    assert initial_lr_after_fix == new_lr, f"initial_lr should be {new_lr}"
    assert abs(lr_after_step - expected_lr) / expected_lr < 0.05, \
        f"LR should be close to expected. Got {lr_after_step:.6e}, expected {expected_lr:.6e}"
    print("\n  >>> FIX VERIFIED: scheduler uses new base LR correctly <<<")


def test_resume_epoch_continuity():
    """Test that training resumes from correct epoch and doesn't re-run old epochs."""
    model = make_simple_model()
    original_lr = 0.001
    optimizer = torch.optim.AdamW(model.parameters(), lr=original_lr)

    checkpoint = {
        "epoch": 141,  # 0-indexed, means 142 epochs completed
        "global_step": 5000,
        "best_metric": 0.7961,
        "best_epoch": 142,
    }

    # Simulate load_checkpoint logic
    current_epoch = checkpoint["epoch"] + 1  # = 142
    num_epochs = 500

    epochs_run = []
    for epoch in range(current_epoch, min(current_epoch + 3, num_epochs)):
        epochs_run.append(epoch)

    print(f"\nResume test:")
    print(f"  Checkpoint epoch (0-indexed): {checkpoint['epoch']}")
    print(f"  Resume from epoch: {current_epoch}")
    print(f"  First 3 epochs that will run: {epochs_run}")

    assert epochs_run[0] == 142, f"Should resume from epoch 142, got {epochs_run[0]}"
    assert epochs_run == [142, 143, 144], f"Expected [142, 143, 144], got {epochs_run}"
    print("  >>> Epoch continuity verified <<<")


if __name__ == "__main__":
    print("=" * 70)
    print(" TEST 1: Demonstrate the BUG")
    print("=" * 70)
    test_bug_lr_override_without_initial_lr_fix()

    print("\n" + "=" * 70)
    print(" TEST 2: Verify the FIX")
    print("=" * 70)
    test_fix_lr_override_with_initial_lr()

    print("\n" + "=" * 70)
    print(" TEST 3: Epoch continuity")
    print("=" * 70)
    test_resume_epoch_continuity()

    print("\n" + "=" * 70)
    print(" ALL TESTS PASSED")
    print("=" * 70)
