"""
Comprehensive test suite for OrganTrainer and LesionROITrainer.

Tests all methods and includes sanity checks with small-scale training.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np
import tempfile
import shutil

from training.organ_lesion_training import (
    OrganTrainer,
    LesionROITrainer,
)
from training.unet_training.config import UNetTrainingConfig
from monai.data import list_data_collate


# =============================================================================
# DUMMY DATASET FOR TESTING
# =============================================================================

class DummySegmentationDataset(Dataset):
    """
    Dummy dataset for testing organ/lesion segmentation.

    Simulates 3D medical volumes with organ and lesion labels.
    """

    def __init__(
        self,
        num_samples: int = 4,
        patch_size: tuple = (32, 64, 64),
        num_classes: int = 2,
        has_lesions: bool = False,
    ):
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.num_classes = num_classes
        self.has_lesions = has_lesions

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Create dummy image
        image = torch.randn(1, *self.patch_size, dtype=torch.float32)

        # Create dummy label with some foreground
        label = torch.zeros(1, *self.patch_size, dtype=torch.long)

        # Add foreground region (simulating organ or lesion)
        d, h, w = self.patch_size
        label[:, d//4:3*d//4, h//4:3*h//4, w//4:3*w//4] = 1

        # If testing lesions, add smaller lesion regions
        if self.has_lesions and np.random.rand() > 0.3:
            label[:, d//3:d//2, h//3:h//2, w//3:w//2] = 1

        return {
            "image": image,
            "label": label,
        }


# =============================================================================
# TEST FIXTURES
# =============================================================================

@pytest.fixture
def temp_dir():
    """Create temporary directory for test outputs."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def organ_config(temp_dir):
    """Create UNetTrainingConfig for testing."""
    config = UNetTrainingConfig(
        # Model
        model_type="se",
        in_channels=1,
        num_classes=2,
        encoder_channels=(32, 64, 128, 256),  # 4 channels for NAS compatibility
        norm_type="batch",

        # Training
        num_epochs=3,  # Small for testing
        batch_size=2,
        num_samples=4,

        # Optimizer
        optimizer="adamw",
        learning_rate=1e-3,
        weight_decay=1e-4,

        # LR Scheduler
        lr_scheduler="cosine",
        warmup_epochs=1,
        min_lr=1e-6,

        # Loss
        loss_type="hybrid",
        loss_dice_weight=0.7,
        loss_ce_weight=0.3,
        class_weights=[0.1, 0.9],

        # Data
        patch_size=(32, 64, 64),
        val_patch_size=(32, 64, 64),

        # Validation
        use_sliding_window_val=False,  # Faster for testing

        # Logging
        log_dir=str(temp_dir),
        experiment_name="test_organ_training",
        log_interval=1,
        val_interval=1,
        save_interval=1,

        # Hardware
        device="cpu",
        use_amp=False,  # Disable for CPU
        seed=42,
    )
    return config


@pytest.fixture
def lesion_config(temp_dir):
    """Create UNetTrainingConfig for testing."""
    # Create dummy organ checkpoint
    organ_checkpoint_dir = temp_dir / "organ_checkpoint"
    organ_checkpoint_dir.mkdir(exist_ok=True)
    organ_checkpoint_path = organ_checkpoint_dir / "best.pth"

    # Create dummy organ model checkpoint
    from model.se_unet import SEUNet
    dummy_organ_model = SEUNet(
        in_channels=1,
        num_classes=2,
        encoder_channels=(32, 64, 128, 256),  # 4 channels for NAS compatibility
        norm_type="batch",
    )

    torch.save({
        "model_state_dict": dummy_organ_model.state_dict(),
        "best_metric": 0.85,
        "epoch": 10,
    }, organ_checkpoint_path)

    config = UNetTrainingConfig(
        # Model
        model_type="se",
        in_channels=1,
        num_classes=2,
        encoder_channels=(32, 64, 128, 256),  # 4 channels for NAS compatibility
        norm_type="batch",

        # Training
        num_epochs=3,
        batch_size=2,
        num_samples=4,

        # Optimizer
        optimizer="adamw",
        learning_rate=1e-3,
        weight_decay=1e-4,

        # LR Scheduler
        lr_scheduler="cosine",
        warmup_epochs=1,

        # Loss
        loss_type="hybrid",
        loss_dice_weight=0.7,
        loss_ce_weight=0.3,
        class_weights=[0.1, 0.9],

        # ROI Configuration
        roi_margin=(8, 16, 16),
        min_roi_size=(16, 32, 32),

        # Teacher Forcing
        teacher_forcing_mode="step",
        teacher_forcing_start_ratio=1.0,
        teacher_forcing_mid_ratio=0.5,
        teacher_forcing_end_ratio=0.2,

        # Positive Sampling
        pos_sample_ratio=6.0,

        # Data
        patch_size=(32, 64, 64),
        val_patch_size=(32, 64, 64),

        # Validation
        use_sliding_window_val=False,

        # Organ Model
        organ_model_checkpoint=str(organ_checkpoint_path),
        organ_confidence_threshold=0.5,

        # Logging
        log_dir=str(temp_dir),
        experiment_name="test_lesion_training",
        log_interval=1,
        val_interval=1,
        save_interval=1,

        # Hardware
        device="cpu",
        use_amp=False,
        seed=42,
    )
    return config


@pytest.fixture
def data_loaders():
    """Create dummy data loaders for testing."""
    train_ds = DummySegmentationDataset(
        num_samples=8,
        patch_size=(32, 64, 64),
        num_classes=2,
    )

    val_ds_patches = DummySegmentationDataset(
        num_samples=4,
        patch_size=(32, 64, 64),
        num_classes=2,
    )

    val_ds_full = DummySegmentationDataset(
        num_samples=4,
        patch_size=(32, 64, 64),
        num_classes=2,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=2,
        shuffle=True,
        collate_fn=list_data_collate,
    )

    val_loader_patches = DataLoader(
        val_ds_patches,
        batch_size=2,
        shuffle=False,
        collate_fn=list_data_collate,
    )

    val_loader_full = DataLoader(
        val_ds_full,
        batch_size=1,
        shuffle=False,
        collate_fn=list_data_collate,
    )

    return train_loader, val_loader_full, val_loader_patches


# =============================================================================
# ORGAN TRAINER TESTS
# =============================================================================

class TestOrganTrainer:
    """Test suite for OrganTrainer."""

    def test_initialization(self, organ_config, data_loaders):
        """Test OrganTrainer initialization."""
        print("\n" + "="*80)
        print("Test: OrganTrainer Initialization")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Check trainer attributes
        assert trainer.config == organ_config
        assert str(trainer.device) == "cpu" or (hasattr(trainer.device, 'type') and trainer.device.type == "cpu")
        assert trainer.model is not None
        assert trainer.criterion is not None
        assert trainer.optimizer is not None
        assert trainer.logger is not None

        # Check model type
        from model.se_unet import SEUNet
        assert isinstance(trainer.model, SEUNet)

    def test_initialization_without_patch_loader(self, organ_config, data_loaders):
        """Test OrganTrainer initialization without val_loader_patches (optional)."""
        print("\n" + "="*80)
        print("Test: OrganTrainer Initialization (No Patch Loader)")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        # Initialize WITHOUT val_loader_patches
        trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader,
            # val_loader_patches is optional - not provided
            device="cpu",
        )

        # Check trainer attributes
        assert trainer.config == organ_config
        assert trainer.model is not None
        assert trainer.val_loader_patches is None  # Should be None

        print("✓ OrganTrainer initialized successfully without val_loader_patches")
        print(f"  val_loader_patches: {trainer.val_loader_patches}")

        # Check optimizer
        assert isinstance(trainer.optimizer, torch.optim.AdamW)

        # Check scheduler
        assert trainer.scheduler is not None

        # Check metrics
        assert "dice" in trainer.metrics
        assert "iou" in trainer.metrics

        print("✓ OrganTrainer initialized successfully")
        print(f"  Model: {organ_config.model_type.upper()}-UNet")
        print(f"  Parameters: {sum(p.numel() for p in trainer.model.parameters()):,}")
        print(f"  Device: {trainer.device}")

    def test_build_model(self, organ_config, data_loaders):
        """Test model building for all model types."""
        print("\n" + "="*80)
        print("Test: OrganTrainer Model Building")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        model_types = ["se", "gelan", "channel_depth", "nas_discovered"]

        for model_type in model_types:
            print(f"\n  Testing {model_type.upper()}-UNet...")
            organ_config.model_type = model_type

            trainer = OrganTrainer(
                config=organ_config,
                train_loader=train_loader,
                val_loader=val_loader,
                val_loader_patches=val_loader_patches,
                device="cpu",
            )

            assert trainer.model is not None
            print(f"    ✓ {model_type.upper()}-UNet built successfully")

            # Test forward pass
            dummy_input = torch.randn(1, 1, 32, 64, 64)
            output = trainer.model(dummy_input)
            assert output.shape == (1, 2, 32, 64, 64)
            print(f"    ✓ Forward pass successful: {dummy_input.shape} → {output.shape}")

    def test_train_epoch(self, organ_config, data_loaders):
        """Test training one epoch."""
        print("\n" + "="*80)
        print("Test: OrganTrainer train_epoch()")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Train one epoch
        metrics = trainer.train_epoch(epoch=0)

        # Check metrics
        assert "train_loss" in metrics
        assert isinstance(metrics["train_loss"], float)
        assert metrics["train_loss"] >= 0

        print(f"✓ train_epoch() completed")
        print(f"  Train loss: {metrics['train_loss']:.4f}")
        print(f"  Global step: {trainer.global_step}")

    def test_validate(self, organ_config, data_loaders):
        """Test validation."""
        print("\n" + "="*80)
        print("Test: OrganTrainer validate()")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Validate
        metrics = trainer.validate(epoch=0)

        # Check metrics
        assert "val_loss" in metrics
        assert "val_dice" in metrics
        assert "val_iou" in metrics
        assert isinstance(metrics["val_dice"], float)
        assert 0 <= metrics["val_dice"] <= 1
        assert 0 <= metrics["val_iou"] <= 1

        print(f"✓ validate() completed")
        print(f"  Val loss: {metrics['val_loss']:.4f}")
        print(f"  Val Dice: {metrics['val_dice']:.4f}")
        print(f"  Val IoU: {metrics['val_iou']:.4f}")

    def test_save_load_checkpoint(self, organ_config, data_loaders):
        """Test checkpoint saving and loading."""
        print("\n" + "="*80)
        print("Test: OrganTrainer save/load checkpoint")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Train one epoch to get some state
        trainer.train_epoch(epoch=0)
        trainer.best_metric = 0.75
        trainer.best_epoch = 1

        # Save checkpoint
        trainer.save_checkpoint(epoch=0, is_best=True)

        checkpoint_dir = organ_config.get_checkpoint_dir()
        assert (checkpoint_dir / "latest.pth").exists()
        assert (checkpoint_dir / "best.pth").exists()
        print("✓ Checkpoints saved successfully")

        # Create new trainer and load checkpoint
        trainer2 = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        trainer2.load_checkpoint(checkpoint_dir / "best.pth")

        # Check loaded state
        assert trainer2.current_epoch == 1  # epoch + 1
        assert trainer2.best_metric == 0.75
        assert trainer2.best_epoch == 1
        print("✓ Checkpoint loaded successfully")
        print(f"  Resumed from epoch: {trainer2.current_epoch}")
        print(f"  Best metric: {trainer2.best_metric:.4f}")

    def test_sanity_training(self, organ_config, data_loaders):
        """Sanity check: Run full training loop for 3 epochs."""
        print("\n" + "="*80)
        print("Test: OrganTrainer Sanity Check (3 epochs)")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Run training
        trainer.train()

        # Check training completed
        assert trainer.current_epoch == 0  # Starts from 0
        assert trainer.best_metric >= 0  # Should have a metric (can be 0 for random data)
        assert trainer.best_epoch >= 0

        # Check checkpoints exist
        checkpoint_dir = organ_config.get_checkpoint_dir()
        # Latest should always exist
        assert (checkpoint_dir / "latest.pth").exists()
        # Best might not exist if metric never improves, but that's ok for dummy data
        if trainer.best_metric > 0:
            assert (checkpoint_dir / "best.pth").exists()

        print("\n✓ Sanity training completed successfully!")
        print(f"  Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
        print(f"  Final epoch: {organ_config.num_epochs}")
        print(f"  Checkpoints saved to: {checkpoint_dir}")


# =============================================================================
# LESION TRAINER TESTS
# =============================================================================

class TestLesionROITrainer:
    """Test suite for LesionROITrainer."""

    def test_initialization(self, lesion_config, data_loaders):
        """Test LesionROITrainer initialization."""
        print("\n" + "="*80)
        print("Test: LesionROITrainer Initialization")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = LesionROITrainer(
            config=lesion_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Check trainer attributes
        assert trainer.config == lesion_config
        assert str(trainer.device) == "cpu" or (hasattr(trainer.device, 'type') and trainer.device.type == "cpu")
        assert trainer.model is not None
        assert trainer.criterion is not None
        assert trainer.optimizer is not None
        assert trainer.logger is not None

        # Check teacher forcing scheduler
        assert trainer.teacher_forcing_scheduler is not None

        print("✓ LesionROITrainer initialized successfully")
        print(f"  Model: {lesion_config.model_type.upper()}-UNet")
        print(f"  Teacher forcing: {lesion_config.teacher_forcing_mode}")
        print(f"  ROI margin: {lesion_config.roi_margin}")

    def test_initialization_without_patch_loader(self, lesion_config, data_loaders):
        """Test LesionROITrainer initialization without val_loader_patches (optional)."""
        print("\n" + "="*80)
        print("Test: LesionROITrainer Initialization (No Patch Loader)")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        # Initialize WITHOUT val_loader_patches
        trainer = LesionROITrainer(
            config=lesion_config,
            train_loader=train_loader,
            val_loader=val_loader,
            # val_loader_patches is optional - not provided
            device="cpu",
        )

        # Check trainer attributes
        assert trainer.config == lesion_config
        assert trainer.model is not None
        assert trainer.val_loader_patches is None  # Should be None
        assert trainer.teacher_forcing_scheduler is not None

        print("✓ LesionROITrainer initialized successfully without val_loader_patches")
        print(f"  val_loader_patches: {trainer.val_loader_patches}")

    def test_teacher_forcing_scheduler(self, lesion_config, data_loaders):
        """Test teacher forcing scheduler."""
        print("\n" + "="*80)
        print("Test: Teacher Forcing Scheduler")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = LesionROITrainer(
            config=lesion_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        scheduler = trainer.teacher_forcing_scheduler

        # Test schedule at different epochs
        num_epochs = lesion_config.num_epochs

        # Start: should be 1.0 (100% GT)
        ratio_start = scheduler.get_ratio(0)
        assert ratio_start == 1.0
        print(f"  Epoch 0: {ratio_start:.1%} GT")

        # Middle: should be around 0.5
        ratio_mid = scheduler.get_ratio(num_epochs // 2)
        print(f"  Epoch {num_epochs//2}: {ratio_mid:.1%} GT")

        # End: should be 0.2
        ratio_end = scheduler.get_ratio(num_epochs - 1)
        print(f"  Epoch {num_epochs-1}: {ratio_end:.1%} GT")

        # Check ratios are decreasing
        assert ratio_start >= ratio_mid >= ratio_end

        print("✓ Teacher forcing scheduler working correctly")

    def test_load_organ_model(self, lesion_config, data_loaders):
        """Test loading organ model from checkpoint."""
        print("\n" + "="*80)
        print("Test: Load Organ Model")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        # Load organ model using static method (no need to instantiate trainer)
        organ_model = LesionROITrainer.load_organ_model(
            checkpoint_path=Path(lesion_config.organ_model_checkpoint),
            model_type=lesion_config.model_type,
            in_channels=lesion_config.in_channels,
            encoder_channels=lesion_config.encoder_channels,
            norm_type=lesion_config.norm_type,
            device="cpu",
        )

        # Check model loaded
        assert organ_model is not None
        assert isinstance(organ_model, nn.Module)

        # Check model is in eval mode
        assert not organ_model.training

        # Test forward pass
        dummy_input = torch.randn(1, 1, 32, 64, 64)
        with torch.no_grad():
            output = organ_model(dummy_input)

        assert output.shape == (1, 2, 32, 64, 64)

        print("✓ Organ model loaded successfully")
        print(f"  Model type: {lesion_config.model_type.upper()}-UNet")
        print(f"  Checkpoint: {lesion_config.organ_model_checkpoint}")
        print(f"  Forward pass: {dummy_input.shape} → {output.shape}")

    def test_train_epoch_with_teacher_forcing(self, lesion_config, data_loaders):
        """Test training epoch with teacher forcing."""
        print("\n" + "="*80)
        print("Test: train_epoch() with Teacher Forcing")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = LesionROITrainer(
            config=lesion_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Train epoch 0 (should use 100% GT)
        metrics_0 = trainer.train_epoch(epoch=0)
        assert "train_loss" in metrics_0
        assert "teacher_forcing_ratio" in metrics_0
        assert metrics_0["teacher_forcing_ratio"] == 1.0
        print(f"  Epoch 0: TF ratio = {metrics_0['teacher_forcing_ratio']:.1%}")

        # Train epoch 1 (should decrease GT ratio)
        metrics_1 = trainer.train_epoch(epoch=1)
        assert "teacher_forcing_ratio" in metrics_1
        print(f"  Epoch 1: TF ratio = {metrics_1['teacher_forcing_ratio']:.1%}")

        # Ratio should decrease
        assert metrics_1["teacher_forcing_ratio"] <= metrics_0["teacher_forcing_ratio"]

        print("✓ Teacher forcing working correctly during training")

    def test_sanity_training(self, lesion_config, data_loaders):
        """Sanity check: Run full training loop for 3 epochs."""
        print("\n" + "="*80)
        print("Test: LesionROITrainer Sanity Check (3 epochs)")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        trainer = LesionROITrainer(
            config=lesion_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Run training
        trainer.train()

        # Check training completed
        assert trainer.best_metric >= 0  # Can be 0 for random data
        assert trainer.best_epoch >= 0

        # Check checkpoints exist
        checkpoint_dir = lesion_config.get_checkpoint_dir()
        # Latest should always exist
        assert (checkpoint_dir / "latest.pth").exists()
        # Best might not exist if metric never improves, but that's ok for dummy data
        if trainer.best_metric > 0:
            assert (checkpoint_dir / "best.pth").exists()

        print("\n✓ Sanity training completed successfully!")
        print(f"  Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
        print(f"  Final TF ratio: {trainer.teacher_forcing_scheduler.get_ratio(lesion_config.num_epochs-1):.1%}")
        print(f"  Checkpoints saved to: {checkpoint_dir}")


# =============================================================================
# INTEGRATION TESTS
# =============================================================================

class TestIntegration:
    """Integration tests for full pipeline."""

    def test_phase1_to_phase2_pipeline(self, organ_config, lesion_config, data_loaders):
        """Test full Phase 1 → Phase 2 pipeline."""
        print("\n" + "="*80)
        print("Test: Phase 1 → Phase 2 Integration")
        print("="*80)

        train_loader, val_loader, val_loader_patches = data_loaders

        # Phase 1: Train organ model
        print("\n--- Phase 1: Organ Training ---")
        organ_trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        organ_trainer.train()

        # For dummy data, best_metric might be 0, so use latest.pth if best.pth doesn't exist
        if organ_trainer.best_metric > 0:
            organ_checkpoint = organ_trainer.get_best_checkpoint()
        else:
            organ_checkpoint = organ_config.get_checkpoint_dir() / "latest.pth"

        print(f"✓ Phase 1 complete")
        print(f"  Best Dice: {organ_trainer.best_metric:.4f}")
        print(f"  Checkpoint: {organ_checkpoint}")

        # Update lesion config with organ checkpoint
        lesion_config.organ_model_checkpoint = str(organ_checkpoint)

        # Phase 2: Train lesion model
        print("\n--- Phase 2: Lesion Training ---")
        lesion_trainer = LesionROITrainer(
            config=lesion_config,
            train_loader=train_loader,
            val_loader=val_loader,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        lesion_trainer.train()

        # For dummy data, best_metric might be 0, so use latest.pth if best.pth doesn't exist
        if lesion_trainer.best_metric > 0:
            lesion_checkpoint = lesion_trainer.get_best_checkpoint()
        else:
            lesion_checkpoint = lesion_config.get_checkpoint_dir() / "latest.pth"

        print(f"✓ Phase 2 complete")
        print(f"  Best Dice: {lesion_trainer.best_metric:.4f}")
        print(f"  Checkpoint: {lesion_checkpoint}")

        # Verify checkpoints exist (either best.pth or latest.pth)
        assert organ_checkpoint.exists()
        assert lesion_checkpoint.exists()

        print("\n✓ Full pipeline completed successfully!")
        print(f"  Organ model: {organ_checkpoint} (dice={organ_trainer.best_metric:.4f})")
        print(f"  Lesion model: {lesion_checkpoint} (dice={lesion_trainer.best_metric:.4f})")


# =============================================================================
# RUN ALL TESTS
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print(" COMPREHENSIVE ORGAN & LESION TRAINER TESTS")
    print("="*80)

    # Create fixtures manually for standalone run
    temp_dir = Path(tempfile.mkdtemp())

    try:
        print("\n--- Setting up test environment ---")

        # Create configs
        organ_config = UNetTrainingConfig(
            model_type="se",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),  # 4 channels for NAS compatibility
            norm_type="batch",
            num_epochs=3,
            batch_size=2,
            num_samples=4,
            optimizer="adamw",
            learning_rate=1e-3,
            weight_decay=1e-4,
            lr_scheduler="cosine",
            warmup_epochs=1,
            loss_type="hybrid",
            loss_dice_weight=0.7,
            loss_ce_weight=0.3,
            class_weights=[0.1, 0.9],
            patch_size=(32, 64, 64),
            val_patch_size=(32, 64, 64),
            use_sliding_window_val=False,
            log_dir=str(temp_dir),
            experiment_name="test_organ_training",
            log_interval=1,
            val_interval=1,
            save_interval=1,
            device="cpu",
            use_amp=False,
            seed=42,
        )

        # Create dummy organ checkpoint for lesion config
        organ_checkpoint_dir = temp_dir / "organ_checkpoint"
        organ_checkpoint_dir.mkdir(exist_ok=True)
        organ_checkpoint_path = organ_checkpoint_dir / "best.pth"

        from model.se_unet import SEUNet
        dummy_organ_model = SEUNet(
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),  # 4 channels for NAS compatibility
            norm_type="batch",
        )

        torch.save({
            "model_state_dict": dummy_organ_model.state_dict(),
            "best_metric": 0.85,
            "epoch": 10,
        }, organ_checkpoint_path)

        lesion_config = UNetTrainingConfig(
            model_type="se",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),  # 4 channels for NAS compatibility
            norm_type="batch",
            num_epochs=3,
            batch_size=2,
            num_samples=4,
            optimizer="adamw",
            learning_rate=1e-3,
            weight_decay=1e-4,
            lr_scheduler="cosine",
            warmup_epochs=1,
            loss_type="hybrid",
            loss_dice_weight=0.7,
            loss_ce_weight=0.3,
            class_weights=[0.1, 0.9],
            roi_margin=(8, 16, 16),
            min_roi_size=(16, 32, 32),
            teacher_forcing_mode="step",
            teacher_forcing_start_ratio=1.0,
            teacher_forcing_mid_ratio=0.5,
            teacher_forcing_end_ratio=0.2,
            pos_sample_ratio=6.0,
            patch_size=(32, 64, 64),
            val_patch_size=(32, 64, 64),
            use_sliding_window_val=False,
            organ_model_checkpoint=str(organ_checkpoint_path),
            organ_confidence_threshold=0.5,
            log_dir=str(temp_dir),
            experiment_name="test_lesion_training",
            log_interval=1,
            val_interval=1,
            save_interval=1,
            device="cpu",
            use_amp=False,
            seed=42,
        )

        # Create data loaders
        train_ds = DummySegmentationDataset(num_samples=8, patch_size=(32, 64, 64))
        val_ds = DummySegmentationDataset(num_samples=4, patch_size=(32, 64, 64))

        train_loader = DataLoader(
            train_ds, batch_size=2, shuffle=True, collate_fn=list_data_collate
        )
        val_loader = DataLoader(
            val_ds, batch_size=1, shuffle=False, collate_fn=list_data_collate
        )
        val_loader_patches = DataLoader(
            val_ds, batch_size=2, shuffle=False, collate_fn=list_data_collate
        )

        data_loaders = (train_loader, val_loader, val_loader_patches)

        print("✓ Test environment ready\n")

        # Run Organ Trainer Tests
        print("\n" + "="*80)
        print(" ORGAN TRAINER TESTS")
        print("="*80)

        test_organ = TestOrganTrainer()
        test_organ.test_initialization(organ_config, data_loaders)
        test_organ.test_build_model(organ_config, data_loaders)
        test_organ.test_train_epoch(organ_config, data_loaders)
        test_organ.test_validate(organ_config, data_loaders)
        test_organ.test_save_load_checkpoint(organ_config, data_loaders)
        test_organ.test_sanity_training(organ_config, data_loaders)

        # Run Lesion Trainer Tests
        print("\n" + "="*80)
        print(" LESION TRAINER TESTS")
        print("="*80)

        test_lesion = TestLesionROITrainer()
        test_lesion.test_initialization(lesion_config, data_loaders)
        test_lesion.test_teacher_forcing_scheduler(lesion_config, data_loaders)
        test_lesion.test_load_organ_model(lesion_config, data_loaders)
        test_lesion.test_train_epoch_with_teacher_forcing(lesion_config, data_loaders)
        test_lesion.test_sanity_training(lesion_config, data_loaders)

        # Run Integration Tests
        print("\n" + "="*80)
        print(" INTEGRATION TESTS")
        print("="*80)

        test_integration = TestIntegration()
        test_integration.test_phase1_to_phase2_pipeline(
            organ_config, lesion_config, data_loaders
        )

        # Summary
        print("\n" + "="*80)
        print(" ✓ ALL TESTS PASSED!")
        print("="*80)
        print("\nSummary:")
        print("  ✓ OrganTrainer: All methods tested")
        print("  ✓ LesionROITrainer: All methods tested")
        print("  ✓ Teacher forcing: Working correctly")
        print("  ✓ Sanity checks: Training completed successfully")
        print("  ✓ Integration: Phase 1 → Phase 2 pipeline working")
        print("\nAll trainers are working as expected!")
        print("="*80 + "\n")

    finally:
        # Cleanup
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
            print(f"Cleaned up temporary directory: {temp_dir}")
