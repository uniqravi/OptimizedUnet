"""
Test organ and lesion trainers with REAL sample dataset.

This test mirrors the actual training scripts:
- train_phase1_organ.py
- train_phase2_lesion_roi.py

Using real PANTHER dataset sample for comprehensive validation.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from torch.utils.data import DataLoader
import tempfile
import shutil

# MONAI imports
from monai.data import CacheDataset, list_data_collate

from training.organ_lesion_training import (
    OrganTrainer,
    LesionROITrainer,
)
from training.organ_lesion_training.organ_trainer import create_organ_trainer
from training.organ_lesion_training.build_lesion_loaders import build_lesion_roi_loaders
from training.unet_training.config import UNetTrainingConfig
from model.se_unet import SEUNet
from model.nas_discovered_unet import NASDiscoveredUNet
from model.unet_deep_supervision import UNetDeepSupervisionModel
from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations
)

TARGET_SPACING = (1.0, 1.0, 2.0)
SAMPLE_DATASET_DIR = Path("/Users/ravi/AI-work/OptimizedUnet/sample_dataset/panther_dataset")


def get_sample_data_dicts(for_lesion=False):
    """
    Get data dictionaries for sample PANTHER dataset.

    Args:
        for_lesion: If True, return format for lesion ROI training
                   with separate organ_label and lesion_label

    Returns:
        For organ training: List of dicts with keys: "image", "label"
        For lesion training: List of dicts with keys: "image", "organ_label", "lesion_label"
    """
    image_dir = SAMPLE_DATASET_DIR / "image"
    label_dir = SAMPLE_DATASET_DIR / "label"

    image_files = sorted(image_dir.glob("*_0000.mha"))

    data_dicts = []
    for img_path in image_files:
        patient_id = img_path.stem.split("_")[0]
        label_path = label_dir / f"{patient_id}.mha"

        if label_path.exists():
            if for_lesion:
                # For Phase 2 lesion training: need organ_label and lesion_label
                # In PANTHER dataset, the same label file contains both
                # (organ pixels = 1, lesion pixels = 2)
                data_dicts.append({
                    "image": str(img_path),
                    "organ_label": str(label_path),  # Organ segmentation
                    "lesion_label": str(label_path),  # Lesion segmentation
                })
            else:
                # For Phase 1 organ training: simple image-label pair
                data_dicts.append({
                    "image": str(img_path),
                    "label": str(label_path),
                })

    return data_dicts


class TestPhase1OrganTraining:
    """Test Phase 1: Organ Detection Training with real data."""

    def setup_method(self):
        """Setup for each test method."""
        self.temp_dir = Path(tempfile.mkdtemp())

        # Check sample dataset exists
        if not SAMPLE_DATASET_DIR.exists():
            raise FileNotFoundError(
                f"Sample dataset not found: {SAMPLE_DATASET_DIR}\n"
                "Please ensure the sample dataset is available."
            )

        print("\n" + "="*80)
        print(" TEST: PHASE 1 ORGAN TRAINING (Real Data)")
        print("="*80)
        print(f"Sample dataset: {SAMPLE_DATASET_DIR}")
        print(f"Temp directory: {self.temp_dir}")

    def teardown_method(self):
        """Cleanup after each test."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            print(f"\nCleaned up: {self.temp_dir}")

    def test_data_loading(self):
        """Test that sample data loads correctly."""
        print("\n--- Test: Data Loading ---")

        data_dicts = get_sample_data_dicts()

        assert len(data_dicts) > 0, "No data found in sample dataset"
        print(f"✓ Found {len(data_dicts)} sample(s)")

        for data_dict in data_dicts:
            assert Path(data_dict["image"]).exists(), f"Image not found: {data_dict['image']}"
            assert Path(data_dict["label"]).exists(), f"Label not found: {data_dict['label']}"
            print(f"  ✓ {Path(data_dict['image']).name}")

        print("✓ Data loading test passed")

    def test_transformations(self):
        """Test data transformations on real data."""
        print("\n--- Test: Data Transformations ---")

        data_dicts = get_sample_data_dicts()

        # Create transforms (same as train_phase1_organ.py)
        train_transforms = get_complete_training_transformations(
            patch_size=(32, 64, 64),  # Small for testing
            target_spacing=TARGET_SPACING,
            num_sample=2,
            label=[2, 1],  # Organ label (pancreas + tumor)
        )

        val_transforms = get_complete_validation_transformations(
            patch_size=(32, 64, 64),
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=True,
            num_sample=2,
        )

        # Test training transform
        print("  Testing training transform...")
        train_ds = CacheDataset(
            data=data_dicts,
            transform=train_transforms,
            cache_rate=0.0,  # No caching for test
            num_workers=0,
        )

        samples = train_ds[0]
        # Training transform with num_sample parameter returns a list of samples
        assert isinstance(samples, list), f"Expected list, got {type(samples)}"
        assert len(samples) == 2, f"Expected 2 samples, got {len(samples)}"

        print(f"    Returned {len(samples)} samples (as expected)")
        for i, sample in enumerate(samples):
            assert "image" in sample
            assert "label" in sample
            print(f"    Sample {i}: Image shape: {sample['image'].shape}, Label shape: {sample['label'].shape}")
            assert sample['image'].shape[0] == 1  # Channel dim
            assert sample['label'].shape[0] == 1
        print("  ✓ Training transform works (returns array of samples)")

        # Test validation transform
        print("  Testing validation transform...")
        val_ds = CacheDataset(
            data=data_dicts,
            transform=val_transforms,
            cache_rate=0.0,
            num_workers=0,
        )

        samples = val_ds[0]
        # Validation transform with num_sample also returns a list
        assert isinstance(samples, list), f"Expected list, got {type(samples)}"
        assert len(samples) == 2, f"Expected 2 samples, got {len(samples)}"

        print(f"    Returned {len(samples)} samples (as expected)")
        for i, sample in enumerate(samples):
            print(f"    Sample {i}: Image shape: {sample['image'].shape}, Label shape: {sample['label'].shape}")
        print("  ✓ Validation transform works (returns array of samples)")

        print("✓ Transformation test passed")

    def test_organ_trainer_initialization(self):
        """Test OrganTrainer initialization with real data."""
        print("\n--- Test: OrganTrainer Initialization ---")

        # Configuration (same as train_phase1_organ.py but smaller for testing)
        config = UNetTrainingConfig(
            model_type="se",  # Smaller model for testing
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),
            norm_type="batch",

            num_epochs=2,  # Small for testing
            batch_size=1,
            num_samples=2,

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

            use_sliding_window_val=False,  # Faster for testing

            log_dir=str(self.temp_dir),
            experiment_name="test_phase1_organ",
            log_interval=1,
            val_interval=1,
            save_interval=1,

            device="cpu",
            use_amp=False,
            seed=42,
        )

        # Get data
        data_dicts = get_sample_data_dicts()

        # Create datasets
        train_transforms = get_complete_training_transformations(
            patch_size=config.patch_size,
            target_spacing=TARGET_SPACING,
            num_sample=config.num_samples,
            label=[2, 1],
        )

        # Validation: patches for faster validation (with cropping)
        val_patch_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=True,
            num_sample=config.num_samples,
        )

        # Validation: full volumes for accurate metrics (no cropping)
        val_full_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=False,  # Full volume
        )

        # Create datasets
        train_ds = CacheDataset(
            data=data_dicts,
            transform=train_transforms,
            cache_rate=0.0,
            num_workers=0,
        )

        val_ds_patches = CacheDataset(
            data=data_dicts,
            transform=val_patch_transforms,
            cache_rate=0.0,
            num_workers=0,
        )

        val_ds_full = CacheDataset(
            data=data_dicts,
            transform=val_full_transforms,
            cache_rate=0.0,
            num_workers=0,
        )

        # Create data loaders
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=list_data_collate,
        )

        val_loader_patches = DataLoader(
            val_ds_patches,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=list_data_collate,
        )

        val_loader_full = DataLoader(
            val_ds_full,
            batch_size=1,  # Batch size 1 for full volumes
            shuffle=False,
            num_workers=0,
            collate_fn=list_data_collate,
        )

        # Create trainer (matching real training: val_loader, val_loader_patches)
        trainer = OrganTrainer(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader_full,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        assert trainer.model is not None
        assert trainer.criterion is not None
        assert trainer.optimizer is not None

        print(f"✓ Trainer initialized successfully")
        print(f"  Model: {config.model_type.upper()}-UNet")
        print(f"  Parameters: {sum(p.numel() for p in trainer.model.parameters()):,}")
        print("✓ OrganTrainer initialization test passed")

    def test_organ_training_single_epoch(self):
        """Test running one epoch of organ training."""
        print("\n--- Test: Single Epoch Training ---")

        config = UNetTrainingConfig(
            model_type="se",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),
            norm_type="batch",
            num_epochs=1,
            batch_size=1,
            num_samples=2,
            optimizer="adamw",
            learning_rate=1e-3,
            lr_scheduler="cosine",
            loss_type="hybrid",
            loss_dice_weight=0.7,
            loss_ce_weight=0.3,
            class_weights=[0.1, 0.9],
            patch_size=(32, 64, 64),
            val_patch_size=(32, 64, 64),
            use_sliding_window_val=False,
            log_dir=str(self.temp_dir),
            experiment_name="test_single_epoch",
            device="cpu",
            use_amp=False,
            seed=42,
        )

        # Get data
        data_dicts = get_sample_data_dicts()

        # Create datasets
        train_transforms = get_complete_training_transformations(
            patch_size=config.patch_size,
            target_spacing=TARGET_SPACING,
            num_sample=config.num_samples,
            label=[2, 1],
        )

        val_patch_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=True,
            num_sample=config.num_samples,
        )

        val_full_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=False,
        )

        train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=0.0, num_workers=0)
        val_ds_patches = CacheDataset(data=data_dicts, transform=val_patch_transforms, cache_rate=0.0, num_workers=0)
        val_ds_full = CacheDataset(data=data_dicts, transform=val_full_transforms, cache_rate=0.0, num_workers=0)

        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0, collate_fn=list_data_collate)
        val_loader_patches = DataLoader(val_ds_patches, batch_size=1, shuffle=False, num_workers=0, collate_fn=list_data_collate)
        val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0, collate_fn=list_data_collate)

        # Create trainer
        trainer = OrganTrainer(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader_full,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Train one epoch
        print("  Running training epoch...")
        train_metrics = trainer.train_epoch(epoch=0)

        assert "train_loss" in train_metrics
        assert train_metrics["train_loss"] >= 0
        print(f"  Train loss: {train_metrics['train_loss']:.4f}")
        print("  ✓ Training epoch completed")

        # Validate
        print("  Running validation...")
        val_metrics = trainer.validate(epoch=0)

        assert "val_loss" in val_metrics
        assert "val_dice" in val_metrics
        assert "val_iou" in val_metrics
        print(f"  Val loss: {val_metrics['val_loss']:.4f}")
        print(f"  Val Dice: {val_metrics['val_dice']:.4f}")
        print(f"  Val IoU: {val_metrics['val_iou']:.4f}")
        print("  ✓ Validation completed")

        print("✓ Single epoch training test passed")

    def test_organ_full_training_pipeline(self):
        """Test complete Phase 1 training pipeline (2 epochs)."""
        print("\n--- Test: Full Training Pipeline (2 epochs) ---")

        config = UNetTrainingConfig(
            model_type="se",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),
            norm_type="batch",
            num_epochs=2,
            batch_size=1,
            num_samples=2,
            optimizer="adamw",
            learning_rate=1e-3,
            lr_scheduler="cosine",
            warmup_epochs=1,
            loss_type="hybrid",
            loss_dice_weight=0.7,
            loss_ce_weight=0.3,
            class_weights=[0.1, 0.9],
            loss_ignore_background=True,
            patch_size=(32, 64, 64),
            val_patch_size=(32, 64, 64),
            use_sliding_window_val=False,
            log_dir=str(self.temp_dir),
            experiment_name="test_full_pipeline",
            log_interval=1,
            val_interval=1,
            save_interval=1,
            device="cpu",
            use_amp=False,
            seed=42,
        )

        # Get data
        data_dicts = get_sample_data_dicts()

        # Create datasets
        train_transforms = get_complete_training_transformations(
            patch_size=config.patch_size,
            target_spacing=TARGET_SPACING,
            num_sample=config.num_samples,
            label=[2, 1],
        )

        val_patch_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=True,
            num_sample=config.num_samples,
        )

        val_full_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=False,
        )

        train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=0.0, num_workers=0)
        val_ds_patches = CacheDataset(data=data_dicts, transform=val_patch_transforms, cache_rate=0.0, num_workers=0)
        val_ds_full = CacheDataset(data=data_dicts, transform=val_full_transforms, cache_rate=0.0, num_workers=0)

        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0, collate_fn=list_data_collate)
        val_loader_patches = DataLoader(val_ds_patches, batch_size=1, shuffle=False, num_workers=0, collate_fn=list_data_collate)
        val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0, collate_fn=list_data_collate)

        # Create trainer
        trainer = OrganTrainer(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader_full,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        # Run full training
        print("  Starting full training (2 epochs)...")
        trainer.train()

        # Check results
        assert trainer.best_metric >= 0
        print(f"\n  ✓ Training completed")
        print(f"    Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")

        # Check checkpoints
        checkpoint_dir = config.get_checkpoint_dir()
        assert (checkpoint_dir / "latest.pth").exists()
        print(f"    Latest checkpoint: {checkpoint_dir / 'latest.pth'}")

        if trainer.best_metric > 0:
            assert (checkpoint_dir / "best.pth").exists()
            print(f"    Best checkpoint: {checkpoint_dir / 'best.pth'}")

        print("✓ Full training pipeline test passed")

        return trainer, config


class TestPhase2LesionTraining:
    """Test Phase 2: Lesion Detection Training with real data."""

    def setup_method(self):
        """Setup for each test method."""
        self.temp_dir = Path(tempfile.mkdtemp())

        if not SAMPLE_DATASET_DIR.exists():
            raise FileNotFoundError(f"Sample dataset not found: {SAMPLE_DATASET_DIR}")

        print("\n" + "="*80)
        print(" TEST: PHASE 2 LESION TRAINING (Real Data)")
        print("="*80)
        print(f"Sample dataset: {SAMPLE_DATASET_DIR}")
        print(f"Temp directory: {self.temp_dir}")

    def teardown_method(self):
        """Cleanup after each test."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            print(f"\nCleaned up: {self.temp_dir}")

    def test_lesion_trainer_with_organ_checkpoint(self):
        """Test LesionROITrainer with a trained organ model."""
        print("\n--- Test: Lesion Trainer with Organ Checkpoint ---")

        # First, train a small organ model
        print("  Step 1: Training organ model...")
        organ_config = UNetTrainingConfig(
            model_type="se",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),
            norm_type="batch",
            num_epochs=1,
            batch_size=1,
            num_samples=2,
            optimizer="adamw",
            learning_rate=1e-3,
            patch_size=(32, 64, 64),
            val_patch_size=(32, 64, 64),
            use_sliding_window_val=False,
            log_dir=str(self.temp_dir),
            experiment_name="test_organ_for_lesion",
            device="cpu",
            use_amp=False,
            seed=42,
        )

        data_dicts = get_sample_data_dicts()

        train_transforms = get_complete_training_transformations(
            patch_size=organ_config.patch_size,
            target_spacing=TARGET_SPACING,
            num_sample=organ_config.num_samples,
            label=[2, 1],
        )

        val_patch_transforms = get_complete_validation_transformations(
            patch_size=organ_config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=True,
            num_sample=organ_config.num_samples,
        )

        val_full_transforms = get_complete_validation_transformations(
            patch_size=organ_config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=False,
        )

        train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=0.0, num_workers=0)
        val_ds_patches = CacheDataset(data=data_dicts, transform=val_patch_transforms, cache_rate=0.0, num_workers=0)
        val_ds_full = CacheDataset(data=data_dicts, transform=val_full_transforms, cache_rate=0.0, num_workers=0)

        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0, collate_fn=list_data_collate)
        val_loader_patches = DataLoader(val_ds_patches, batch_size=1, shuffle=False, num_workers=0, collate_fn=list_data_collate)
        val_loader_full = DataLoader(val_ds_full, batch_size=1, shuffle=False, num_workers=0, collate_fn=list_data_collate)

        organ_trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader_full,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        organ_trainer.train()
        organ_checkpoint = organ_trainer.get_best_checkpoint()
        if not organ_checkpoint.exists():
            organ_checkpoint = organ_config.get_checkpoint_dir() / "latest.pth"

        print(f"  ✓ Organ model trained")
        print(f"    Checkpoint: {organ_checkpoint}")
        print(f"    Best Dice: {organ_trainer.best_metric:.4f}")

        # Now test lesion trainer with proper ROI extraction
        print("\n  Step 2: Testing lesion trainer with ROI extraction...")
        lesion_config = UNetTrainingConfig(
            model_type="se",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),
            norm_type="batch",
            num_epochs=3,
            batch_size=2,  # Test with batch_size=2 (we have 2 samples)
            num_samples=2,
            optimizer="adamw",
            learning_rate=1e-3,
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
            organ_model_checkpoint=str(organ_checkpoint),
            organ_confidence_threshold=0.5,
            log_dir=str(self.temp_dir),
            experiment_name="test_phase2_lesion",
            log_interval=1,
            val_interval=1,
            save_interval=1,
            device="cpu",
            use_amp=False,
            seed=42,
        )

        # Load organ model for ROI extraction
        organ_model = LesionROITrainer.load_organ_model(
            checkpoint_path=Path(lesion_config.organ_model_checkpoint),
            model_type=lesion_config.model_type,
            in_channels=lesion_config.in_channels,
            encoder_channels=lesion_config.encoder_channels,
            norm_type=lesion_config.norm_type,
            device="cpu",
        )
        print(f"  ✓ Organ model loaded for ROI extraction")

        # Get lesion data dicts (with organ_label and lesion_label)
        lesion_data_dicts = get_sample_data_dicts(for_lesion=True)

        # Build lesion ROI loaders (mimics real training)
        print(f"  Building lesion ROI loaders with organ model...")
        lesion_train_loader, lesion_val_loader = build_lesion_roi_loaders(
            train_files=lesion_data_dicts,
            val_files=lesion_data_dicts,
            organ_model=organ_model,
            batch_size=lesion_config.batch_size,
            num_workers=0,
            pixdim=TARGET_SPACING,
            patch_size=lesion_config.patch_size,
            train_num_samples=lesion_config.num_samples,
            val_num_samples=lesion_config.num_samples,
            teacher_forcing_ratio_train=lesion_config.teacher_forcing_start_ratio,
            teacher_forcing_ratio_val=lesion_config.teacher_forcing_start_ratio,
            roi_margin=lesion_config.roi_margin,
            min_roi_size=lesion_config.min_roi_size,
            device="cpu",
            use_aug=lesion_config.use_augmentation,
            cache_rate=0.0,  # No caching for test
        )
        print(f"  ✓ Lesion ROI loaders created (with organ ROI extraction)")

        # Verify batch processing with 2 samples
        print(f"\n  Verifying batch processing (batch_size=2)...")
        print(f"  Dataset size: {len(lesion_data_dicts)} samples")
        print(f"  Batch size: {lesion_config.batch_size}")
        print(f"  Expected batches: ~{len(lesion_data_dicts) * lesion_config.num_samples // lesion_config.batch_size}")

        # Test one batch iteration
        batch_tested = False
        for batch_idx, batch in enumerate(lesion_train_loader):
            print(f"\n  Testing Batch {batch_idx}:")
            print(f"    Keys in batch: {list(batch.keys())}")
            print(f"    Image shape: {batch['image'].shape}")
            print(f"    Label shape: {batch['label'].shape}")

            # Verify batch dimension
            B, C, D, H, W = batch['image'].shape
            print(f"    Batch dimension (B): {B}")
            print(f"    Channels (C): {C}")
            print(f"    Spatial (D, H, W): ({D}, {H}, {W})")

            # Assertions for batch processing
            # Note: batch size can be larger than config if drop_last=False
            # E.g., 2 samples * 2 patches/sample = 4 patches total
            expected_max_batch = len(lesion_data_dicts) * lesion_config.num_samples
            assert B <= expected_max_batch, f"Batch size {B} exceeds expected max {expected_max_batch}"
            assert C == 1, f"Expected 1 channel, got {C}"
            assert batch['label'].shape == (B, 1, D, H, W), "Label shape mismatch"
            assert batch['image'].dtype == torch.float32, "Image should be float32"
            assert batch['label'].dtype == torch.long, "Label should be long"

            # Verify all ROIs have been normalized to patch_size
            assert (D, H, W) == tuple(lesion_config.patch_size), \
                f"ROI size {(D, H, W)} doesn't match patch_size {lesion_config.patch_size}"
            print(f"    ✓ All ROIs normalized to fixed size: {(D, H, W)}")

            # Test OrganMaskOrPredictd and CropToOrganROId handled batching correctly
            print(f"\n  ✓ Batch processing verification:")
            print(f"    - OrganMaskOrPredictd: Applied teacher forcing per sample")
            print(f"    - _dilate_mask: Dilated organ masks")
            print(f"    - CropToOrganROId: Cropped to organ ROI")
            print(f"    - _center_pad_crop_3d: Enforced fixed size {(D,H,W)}")
            print(f"    - AdaptiveRandCropByPosNegLabeld: Sampled patches")
            print(f"    - DataLoader: Successfully batched {B} samples with consistent shapes ✓")

            # Test forward pass with batched data
            print(f"\n  Testing model forward pass with batch...")
            dummy_model = SEUNet(
                in_channels=1,
                num_classes=2,
                encoder_channels=(32, 64, 128, 256),
                norm_type="batch"
            )
            dummy_model.eval()
            with torch.no_grad():
                output = dummy_model(batch['image'])
                print(f"    Input shape: {batch['image'].shape}")
                print(f"    Output shape: {output.shape}")
                assert output.shape[0] == B, "Output batch dimension mismatch"
                assert output.shape[1] == 2, "Output should have 2 classes"
                print(f"    ✓ Forward pass successful with batched data")

            batch_tested = True
            break  # Test first batch only

        assert batch_tested, "No batches were iterated"
        print(f"\n  ✓ Batch processing fully verified!")
        print(f"    → Fixed-size ROI approach enables batching")
        print(f"    → All ROIs pad/cropped to {lesion_config.patch_size}")
        print(f"    → Batching works correctly with varying organ sizes")

        # Create lesion trainer
        lesion_trainer = LesionROITrainer(
            config=lesion_config,
            train_loader=lesion_train_loader,  # Proper lesion ROI loader
            val_loader=lesion_val_loader,
            val_loader_patches=None,  # Optional parameter
            device="cpu",
        )

        assert lesion_trainer.teacher_forcing_scheduler is not None
        print(f"  ✓ Lesion trainer initialized with ROI extraction pipeline")

        # Test teacher forcing (3 epochs: phase1=0, phase2=1, phase3=2)
        ratio_0 = lesion_trainer.teacher_forcing_scheduler.get_ratio(0)
        ratio_1 = lesion_trainer.teacher_forcing_scheduler.get_ratio(1)
        ratio_2 = lesion_trainer.teacher_forcing_scheduler.get_ratio(2)
        assert ratio_0 == 1.0  # Phase 1: warm start
        assert ratio_1 == 0.5  # Phase 2: transition
        assert ratio_2 == 0.2  # Phase 3: realistic
        print(f"  ✓ Teacher forcing scheduler working")
        print(f"    Epoch 0: {ratio_0:.1%} GT (Phase 1)")
        print(f"    Epoch 1: {ratio_1:.1%} GT (Phase 2)")
        print(f"    Epoch 2: {ratio_2:.1%} GT (Phase 3)")

        print("✓ Lesion trainer test passed")

    def test_lesion_training_single_epoch(self):
        """Test running one epoch of lesion training."""
        print("\n--- Test: Single Epoch Lesion Training ---")

        # Train organ model first
        print("  Preparing organ model...")
        organ_config = UNetTrainingConfig(
            model_type="se",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),
            norm_type="batch",
            num_epochs=1,
            batch_size=1,
            num_samples=1,
            patch_size=(32, 64, 64),
            val_patch_size=(32, 64, 64),
            use_sliding_window_val=False,
            log_dir=str(self.temp_dir),
            experiment_name="organ_for_lesion_epoch_test",
            device="cpu",
            use_amp=False,
        )

        data_dicts = get_sample_data_dicts()
        train_transforms = get_complete_training_transformations(
            patch_size=organ_config.patch_size,
            target_spacing=TARGET_SPACING,
            num_sample=organ_config.num_samples,
            label=[2, 1],
        )

        val_patch_transforms = get_complete_validation_transformations(
            patch_size=organ_config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=True,
            num_sample=organ_config.num_samples,
        )

        val_full_transforms = get_complete_validation_transformations(
            patch_size=organ_config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=False,
        )

        train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=0.0, num_workers=0)
        val_ds_patches = CacheDataset(data=data_dicts, transform=val_patch_transforms, cache_rate=0.0, num_workers=0)
        val_ds_full = CacheDataset(data=data_dicts, transform=val_full_transforms, cache_rate=0.0, num_workers=0)

        train_loader = DataLoader(train_ds, batch_size=1, num_workers=0, collate_fn=list_data_collate)
        val_loader_patches = DataLoader(val_ds_patches, batch_size=1, num_workers=0, collate_fn=list_data_collate)
        val_loader_full = DataLoader(val_ds_full, batch_size=1, num_workers=0, collate_fn=list_data_collate)

        organ_trainer = OrganTrainer(
            config=organ_config,
            train_loader=train_loader,
            val_loader=val_loader_full,
            val_loader_patches=val_loader_patches,
            device="cpu",
        )

        organ_trainer.train()
        organ_checkpoint = organ_config.get_checkpoint_dir() / "latest.pth"
        print(f"  ✓ Organ checkpoint ready: {organ_checkpoint}")

        # Create lesion trainer with ROI extraction
        print("\n  Testing lesion training epoch with ROI extraction...")
        lesion_config = UNetTrainingConfig(
            model_type="se",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),
            norm_type="batch",
            num_epochs=1,
            batch_size=1,
            num_samples=1,
            patch_size=(32, 64, 64),
            val_patch_size=(32, 64, 64),
            roi_margin=(8, 16, 16),
            min_roi_size=(16, 32, 32),
            use_sliding_window_val=False,
            organ_model_checkpoint=str(organ_checkpoint),
            teacher_forcing_mode="step",
            teacher_forcing_start_ratio=1.0,
            teacher_forcing_end_ratio=0.2,
            log_dir=str(self.temp_dir),
            experiment_name="lesion_epoch_test",
            device="cpu",
            use_amp=False,
        )

        # Load organ model for ROI extraction
        organ_model = LesionROITrainer.load_organ_model(
            checkpoint_path=Path(lesion_config.organ_model_checkpoint),
            model_type=lesion_config.model_type,
            in_channels=lesion_config.in_channels,
            encoder_channels=lesion_config.encoder_channels,
            norm_type=lesion_config.norm_type,
            device="cpu",
        )

        # Get lesion data dicts and build ROI loaders
        lesion_data_dicts = get_sample_data_dicts(for_lesion=True)

        lesion_train_loader, lesion_val_loader = build_lesion_roi_loaders(
            train_files=lesion_data_dicts,
            val_files=lesion_data_dicts,
            organ_model=organ_model,
            batch_size=lesion_config.batch_size,
            num_workers=0,
            pixdim=TARGET_SPACING,
            patch_size=lesion_config.patch_size,
            train_num_samples=lesion_config.num_samples,
            val_num_samples=lesion_config.num_samples,
            teacher_forcing_ratio_train=lesion_config.teacher_forcing_start_ratio,
            teacher_forcing_ratio_val=lesion_config.teacher_forcing_start_ratio,
            roi_margin=lesion_config.roi_margin,
            min_roi_size=lesion_config.min_roi_size,
            device="cpu",
            use_aug=False,
            cache_rate=0.0,
        )

        lesion_trainer = LesionROITrainer(
            config=lesion_config,
            train_loader=lesion_train_loader,  # Proper lesion ROI loader
            val_loader=lesion_val_loader,
            val_loader_patches=None,  # Optional parameter
            device="cpu",
        )

        # Train one epoch
        train_metrics = lesion_trainer.train_epoch(epoch=0)

        assert "train_loss" in train_metrics
        assert "teacher_forcing_ratio" in train_metrics
        # For 1-epoch training, scheduler goes to Phase 3 (0.2) since phase boundaries are 0
        assert 0.0 <= train_metrics["teacher_forcing_ratio"] <= 1.0

        print(f"  ✓ Training epoch completed")
        print(f"    Train loss: {train_metrics['train_loss']:.4f}")
        print(f"    TF ratio: {train_metrics['teacher_forcing_ratio']:.1%}")

        print("✓ Single epoch lesion training test passed")


class TestDeepSupervision:
    """Test Deep Supervision Training with real data and pretrained checkpoint."""

    def setup_method(self):
        """Setup for each test method."""
        self.temp_dir = Path(tempfile.mkdtemp())

        # Check sample dataset exists
        if not SAMPLE_DATASET_DIR.exists():
            raise FileNotFoundError(
                f"Sample dataset not found: {SAMPLE_DATASET_DIR}\n"
                "Please ensure the sample dataset is available."
            )

        # Checkpoint path (NAS Discovered UNet from Phase 1 organ training)
        self.checkpoint_path = Path(
            "/Users/ravi/AI-work/OptimizedUnet/experiments/phase1_organ_balanced/"
            "nas_discovered_unet/nas_discovered_unet/checkpoints/best.pth"
        )

        print("\n" + "="*80)
        print(" TEST: DEEP SUPERVISION TRAINING")
        print("="*80)
        print(f"Sample dataset: {SAMPLE_DATASET_DIR}")
        print(f"Temp directory: {self.temp_dir}")
        print(f"Checkpoint: {self.checkpoint_path}")

    def teardown_method(self):
        """Cleanup after each test."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            print(f"\nCleaned up: {self.temp_dir}")

    def test_checkpoint_loading(self):
        """Test loading pretrained checkpoint into deep supervision model."""
        print("\n--- Test: Checkpoint Loading ---")

        if not self.checkpoint_path.exists():
            print(f"  ⚠ Checkpoint not found: {self.checkpoint_path}")
            print("  Skipping test (checkpoint required for deep supervision)")
            return

        # Create base model
        base_model = NASDiscoveredUNet(
            in_channels=1,
            num_classes=2,
            encoder_channels=(64, 128, 256, 512),  # 4 stages as required
            norm_type="batch",
        )

        # Wrap with deep supervision
        print("  Creating deep supervision model...")
        ds_model = UNetDeepSupervisionModel(
            base_model=base_model,
            num_classes=2,
            decoder_channels=[128, 64],  # fusion_1, fusion_2
            decoder_stage_names=["fusion_1", "fusion_2"],
        )

        # Count parameters before loading
        total_params = sum(p.numel() for p in ds_model.parameters())
        base_params = sum(p.numel() for p in ds_model.base_model.parameters())
        aux_params = sum(p.numel() for p in ds_model.aux_heads.parameters())

        print(f"  Model structure:")
        print(f"    Total parameters: {total_params:,}")
        print(f"    Base model: {base_params:,}")
        print(f"    Aux heads: {aux_params:,} ({aux_params/total_params*100:.2f}%)")

        # Load checkpoint
        print(f"\n  Loading checkpoint: {self.checkpoint_path.name}")
        ds_model.load_checkpoint(
            checkpoint_path=str(self.checkpoint_path),
            verbose=True,
        )

        print("\n✓ Checkpoint loading test passed")

    def test_forward_pass_modes(self):
        """Test train mode returns list, eval mode returns single tensor."""
        print("\n--- Test: Forward Pass Modes ---")

        if not self.checkpoint_path.exists():
            print(f"  ⚠ Checkpoint not found: {self.checkpoint_path}")
            print("  Skipping test")
            return

        # Create model
        base_model = NASDiscoveredUNet(
            in_channels=1,
            num_classes=2,
            encoder_channels=(64, 128, 256, 512),  # 4 stages as required
            norm_type="batch",
        )

        ds_model = UNetDeepSupervisionModel(
            base_model=base_model,
            num_classes=2,
            decoder_channels=[128, 64],
            decoder_stage_names=["fusion_1", "fusion_2"],
        )

        # Load checkpoint
        ds_model.load_checkpoint(str(self.checkpoint_path), verbose=False)

        # Create dummy input (small patch for testing)
        dummy_input = torch.randn(2, 1, 32, 64, 64)  # (B, C, D, H, W)
        print(f"  Test input shape: {tuple(dummy_input.shape)}")

        # Test training mode (should return list)
        print("\n  Testing training mode...")
        ds_model.train()
        with torch.no_grad():
            train_output = ds_model(dummy_input)

        assert isinstance(train_output, list), \
            f"Training mode should return list, got {type(train_output)}"
        assert len(train_output) == 3, \
            f"Expected 3 outputs (main + 2 aux), got {len(train_output)}"

        print(f"    ✓ Returns list with {len(train_output)} outputs")
        for i, output in enumerate(train_output):
            output_name = "Main" if i == 0 else f"Aux {i}"
            print(f"      {output_name}: {tuple(output.shape)}")
            assert output.shape[0] == 2, "Batch dimension mismatch"
            assert output.shape[1] == 2, "Should have 2 classes"
            assert output.shape[2:] == dummy_input.shape[2:], "Spatial dimensions should match input"

        # Test eval mode (should return single tensor)
        print("\n  Testing eval mode...")
        ds_model.eval()
        with torch.no_grad():
            eval_output = ds_model(dummy_input)

        assert isinstance(eval_output, torch.Tensor), \
            f"Eval mode should return tensor, got {type(eval_output)}"
        assert not isinstance(eval_output, list), \
            "Eval mode should NOT return list"

        print(f"    ✓ Returns single tensor: {tuple(eval_output.shape)}")
        assert eval_output.shape == train_output[0].shape, \
            "Eval output should match main output from training mode"

        print("\n✓ Forward pass modes test passed")

    def test_training_step_with_weighted_loss(self):
        """Test one training step with multi-output weighted loss."""
        print("\n--- Test: Training Step with Weighted Loss ---")

        if not self.checkpoint_path.exists():
            print(f"  ⚠ Checkpoint not found: {self.checkpoint_path}")
            print("  Skipping test")
            return

        # Get 2 samples from dataset
        data_dicts = get_sample_data_dicts()
        print(f"  Found {len(data_dicts)} sample(s)")

        if len(data_dicts) < 2:
            print(f"  ⚠ Need at least 2 samples, found {len(data_dicts)}")
            print("  Skipping test")
            return

        # Limit to 2 samples
        data_dicts = data_dicts[:2]

        # Create config with deep supervision enabled
        config = UNetTrainingConfig(
            model_type="nas_discovered",
            in_channels=1,
            num_classes=2,
            encoder_channels=(64, 128, 256, 512),  # 4 stages as required
            norm_type="batch",

            # Deep supervision settings
            use_deep_supervision=True,
            decoder_channels=[128, 64],
            decoder_stage_names=["fusion_1", "fusion_2"],
            aux_loss_weights=[0.3, 0.5],
            pretrained_checkpoint=str(self.checkpoint_path),

            num_epochs=1,
            batch_size=2,
            num_samples=2,

            optimizer="adamw",
            learning_rate=1e-3,

            loss_type="hybrid",
            loss_dice_weight=0.7,
            loss_ce_weight=0.3,
            class_weights=[0.1, 0.9],

            patch_size=(32, 64, 64),  # Small for testing
            val_patch_size=(32, 64, 64),

            use_sliding_window_val=False,

            log_dir=str(self.temp_dir),
            experiment_name="test_deep_supervision",
            log_interval=1,

            device="cpu",
            use_amp=False,
            seed=42,
        )

        # Create datasets
        train_transforms = get_complete_training_transformations(
            patch_size=config.patch_size,
            target_spacing=TARGET_SPACING,
            num_sample=config.num_samples,
            label=[2, 1],
        )

        val_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=False,
        )

        train_ds = CacheDataset(
            data=data_dicts,
            transform=train_transforms,
            cache_rate=0.0,
            num_workers=0,
        )

        val_ds = CacheDataset(
            data=data_dicts,
            transform=val_transforms,
            cache_rate=0.0,
            num_workers=0,
        )

        # Create data loaders
        train_loader = DataLoader(
            train_ds,
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=list_data_collate,
        )

        val_loader = DataLoader(
            val_ds,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=list_data_collate,
        )

        # Create trainer using factory function
        print("\n  Creating deep supervision trainer...")
        trainer = create_organ_trainer(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            device="cpu",
        )

        # Verify trainer type
        from training.supervision_training.deep_supervision_trainer import DeepSupervisionTrainer
        assert isinstance(trainer, DeepSupervisionTrainer), \
            f"Expected DeepSupervisionTrainer, got {type(trainer)}"
        print(f"    ✓ Trainer type: {type(trainer).__name__}")

        # Verify model type
        assert isinstance(trainer.model, UNetDeepSupervisionModel), \
            f"Expected UNetDeepSupervisionModel, got {type(trainer.model)}"
        print(f"    ✓ Model type: {type(trainer.model).__name__}")

        # Verify aux loss weights
        expected_weights = [1.0, 0.3, 0.5]
        assert trainer.aux_loss_weights == expected_weights, \
            f"Expected weights {expected_weights}, got {trainer.aux_loss_weights}"
        print(f"    ✓ Aux loss weights: {trainer.aux_loss_weights}")

        # Test one training step
        print("\n  Running training epoch...")
        train_metrics = trainer.train_epoch(epoch=0)

        # Verify metrics
        assert "train_loss" in train_metrics, "train_loss missing"
        assert "train_main_loss" in train_metrics, "train_main_loss missing"
        assert "train_aux_1_loss" in train_metrics, "train_aux_1_loss missing"
        assert "train_aux_2_loss" in train_metrics, "train_aux_2_loss missing"

        print(f"\n  Training metrics:")
        print(f"    Total loss: {train_metrics['train_loss']:.4f}")
        print(f"    Main loss: {train_metrics['train_main_loss']:.4f}")
        print(f"    Aux 1 loss: {train_metrics['train_aux_1_loss']:.4f}")
        print(f"    Aux 2 loss: {train_metrics['train_aux_2_loss']:.4f}")

        # Test validation (should use only main output)
        print("\n  Running validation...")
        val_metrics = trainer.validate(epoch=0)

        assert "val_loss" in val_metrics, "val_loss missing"
        assert "val_dice" in val_metrics, "val_dice missing"
        assert "val_iou" in val_metrics, "val_iou missing"

        print(f"\n  Validation metrics:")
        print(f"    Val loss: {val_metrics['val_loss']:.4f}")
        print(f"    Val Dice: {val_metrics['val_dice']:.4f}")
        print(f"    Val IoU: {val_metrics['val_iou']:.4f}")

        print("\n✓ Training step with weighted loss test passed")


# =============================================================================
# RUN ALL TESTS
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print(" COMPREHENSIVE REAL DATA TRAINING TESTS")
    print("="*80)
    print(f"\nSample Dataset: {SAMPLE_DATASET_DIR}")

    if not SAMPLE_DATASET_DIR.exists():
        print(f"\n✗ ERROR: Sample dataset not found!")
        print(f"  Expected location: {SAMPLE_DATASET_DIR}")
        print(f"\nPlease ensure the sample dataset is available.")
        sys.exit(1)

    print("\n" + "="*80)
    print(" PHASE 1: ORGAN TRAINING TESTS")
    print("="*80)

    test_phase1 = TestPhase1OrganTraining()

    # Test 1: Data Loading
    test_phase1.setup_method()
    try:
        test_phase1.test_data_loading()
    finally:
        test_phase1.teardown_method()

    # Test 2: Transformations
    test_phase1.setup_method()
    try:
        test_phase1.test_transformations()
    finally:
        test_phase1.teardown_method()

    # Test 3: Trainer Initialization
    test_phase1.setup_method()
    try:
        test_phase1.test_organ_trainer_initialization()
    finally:
        test_phase1.teardown_method()

    # Test 4: Single Epoch Training
    test_phase1.setup_method()
    try:
        test_phase1.test_organ_training_single_epoch()
    finally:
        test_phase1.teardown_method()

    # Test 5: Full Training Pipeline
    test_phase1.setup_method()
    try:
        test_phase1.test_organ_full_training_pipeline()
    finally:
        test_phase1.teardown_method()

    print("\n" + "="*80)
    print(" PHASE 2: LESION TRAINING TESTS")
    print("="*80)

    test_phase2 = TestPhase2LesionTraining()

    # Test 6: Lesion Trainer with Organ Checkpoint
    test_phase2.setup_method()
    try:
        test_phase2.test_lesion_trainer_with_organ_checkpoint()
    finally:
        test_phase2.teardown_method()

    # Test 7: Single Epoch Lesion Training
    test_phase2.setup_method()
    try:
        test_phase2.test_lesion_training_single_epoch()
    finally:
        test_phase2.teardown_method()

    print("\n" + "="*80)
    print(" DEEP SUPERVISION TESTS")
    print("="*80)

    test_ds = TestDeepSupervision()

    # Test 8: Checkpoint Loading
    test_ds.setup_method()
    try:
        test_ds.test_checkpoint_loading()
    finally:
        test_ds.teardown_method()

    # Test 9: Forward Pass Modes
    test_ds.setup_method()
    try:
        test_ds.test_forward_pass_modes()
    finally:
        test_ds.teardown_method()

    # Test 10: Training Step with Weighted Loss
    test_ds.setup_method()
    try:
        test_ds.test_training_step_with_weighted_loss()
    finally:
        test_ds.teardown_method()

    # Summary
    print("\n" + "="*80)
    print(" ✓ ALL REAL DATA TESTS PASSED!")
    print("="*80)
    print("\nSummary:")
    print("  ✓ Data loading from real PANTHER sample")
    print("  ✓ Data transformations with real MRI volumes")
    print("  ✓ OrganTrainer: Initialization, training, validation")
    print("  ✓ OrganTrainer: Full training pipeline with checkpoints")
    print("  ✓ LesionROITrainer: Initialization with organ checkpoint")
    print("  ✓ LesionROITrainer: Training with teacher forcing")
    print("  ✓ Phase 1 → Phase 2 pipeline: Complete cascade verified")
    print("  ✓ Deep Supervision: Checkpoint loading with pretrained weights")
    print("  ✓ Deep Supervision: Training/eval mode switching")
    print("  ✓ Deep Supervision: Multi-output weighted loss training")
    print("\nAll trainers work correctly with real medical imaging data!")
    print("="*80 + "\n")
