"""
Test WithRes Models (V2 with Residual Blocks) with REAL sample dataset.

Tests all WithRes models:
- SEUNetWithRes (se_with_res)
- GELANUNetWithRes (gelan_with_res)
- ChannelDepthUNetWithRes (channel_depth_with_res)
- NASDiscoveredUNetWithRes (nas_discovered_with_res)
- ResNetUNet (resnet) - Pure baseline with no attention

Includes tests for:
- Model initialization with configurable num_res_blocks
- Training with custom encoder channels [32, 64, 128, 256, 320]
- Deep supervision compatibility with all WithRes models
- Single epoch training
- Full training pipeline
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

from training.organ_lesion_training.organ_trainer import create_organ_trainer
from training.unet_training.config import UNetTrainingConfig
from model.se_unet_with_res import SEUNetWithRes
from model.gelan_unet_with_res import GELANUNetWithRes
from model.channel_depth_unet_with_res import ChannelDepthUNetWithRes
from model.nas_discovered_unet_with_res import NASDiscoveredUNetWithRes
from model.resnet_unet import ResNetUNet
from model.unet_deep_supervision import UNetDeepSupervisionModel
from preprocessing.pipline_tranformation import (
    get_complete_training_transformations,
    get_complete_validation_transformations
)

TARGET_SPACING = (1.0, 1.0, 2.0)
SAMPLE_DATASET_DIR = Path("/Users/ravi/AI-work/OptimizedUnet/sample_dataset/panther_dataset")


def get_sample_data_dicts():
    """
    Get data dictionaries for sample PANTHER dataset.

    Returns:
        List of dicts with keys: "image", "label"
    """
    image_dir = SAMPLE_DATASET_DIR / "image"
    label_dir = SAMPLE_DATASET_DIR / "label"

    image_files = sorted(image_dir.glob("*_0000.mha"))

    data_dicts = []
    for img_path in image_files:
        patient_id = img_path.stem.split("_")[0]
        label_path = label_dir / f"{patient_id}.mha"

        if label_path.exists():
            data_dicts.append({
                "image": str(img_path),
                "label": str(label_path),
            })

    return data_dicts


class TestWithResModels:
    """Test all WithRes models with configurable depth via residual blocks."""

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
        print(" TEST: WITHRES MODELS (V2 with Residual Blocks)")
        print("="*80)
        print(f"Sample dataset: {SAMPLE_DATASET_DIR}")
        print(f"Temp directory: {self.temp_dir}")

    def teardown_method(self):
        """Cleanup after each test."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            print(f"\nCleaned up: {self.temp_dir}")

    def test_model_initialization(self):
        """Test initialization of all WithRes models with num_res_blocks parameter."""
        print("\n--- Test: Model Initialization with num_res_blocks ---")

        model_configs = [
            ("se_with_res", SEUNetWithRes, "SE-UNet with Residual Blocks"),
            ("gelan_with_res", GELANUNetWithRes, "GELAN-UNet with Residual Blocks"),
            ("channel_depth_with_res", ChannelDepthUNetWithRes, "ChannelDepth-UNet with Residual Blocks"),
            ("nas_discovered_with_res", NASDiscoveredUNetWithRes, "NAS-Discovered-UNet with Residual Blocks"),
            ("resnet", ResNetUNet, "ResNet-UNet (Pure Baseline)"),
        ]

        for model_type, model_class, model_name in model_configs:
            print(f"\n  Testing {model_name}...")

            # Test with num_res_blocks=2 (default)
            model = model_class(
                in_channels=1,
                num_classes=2,
                encoder_channels=(32, 64, 128, 256),
                norm_type="batch",
                num_res_blocks=2,
            )

            total_params = sum(p.numel() for p in model.parameters())
            print(f"    ✓ Model type: {model_type}")
            print(f"    ✓ Num res blocks: 2")
            print(f"    ✓ Total parameters: {total_params:,}")
            print(f"    ✓ Encoder channels: (32, 64, 128, 256)")

            # Test forward pass
            dummy_input = torch.randn(1, 1, 32, 64, 64)
            model.eval()
            with torch.no_grad():
                output = model(dummy_input)

            assert output.shape == (1, 2, 32, 64, 64), \
                f"Expected shape (1, 2, 32, 64, 64), got {output.shape}"
            print(f"    ✓ Forward pass successful: {tuple(output.shape)}")

        print("\n✓ All WithRes models initialized successfully")

    def test_custom_encoder_channels(self):
        """Test WithRes models with custom encoder channels [32, 64, 128, 256, 320]."""
        print("\n--- Test: Custom Encoder Channels [32, 64, 128, 256, 320] ---")

        custom_channels_5 = (32, 64, 128, 256, 320)
        custom_channels_4 = (32, 64, 128, 256)  # For NAS-Discovered (fixed architecture)

        model_configs = [
            ("se_with_res", SEUNetWithRes, custom_channels_5),
            ("gelan_with_res", GELANUNetWithRes, custom_channels_5),
            ("channel_depth_with_res", ChannelDepthUNetWithRes, custom_channels_5),
            ("nas_discovered_with_res", NASDiscoveredUNetWithRes, custom_channels_4),  # Fixed 4-stage architecture
            ("resnet", ResNetUNet, custom_channels_5),
        ]

        for model_type, model_class, encoder_channels in model_configs:
            print(f"\n  Testing {model_type} with custom channels...")

            model = model_class(
                in_channels=1,
                num_classes=2,
                encoder_channels=encoder_channels,
                norm_type="batch",
                num_res_blocks=2,
            )

            total_params = sum(p.numel() for p in model.parameters())
            print(f"    ✓ Model: {model_type}")
            print(f"    ✓ Encoder channels: {encoder_channels}")
            print(f"    ✓ Total parameters: {total_params:,}")

            # Test forward pass
            dummy_input = torch.randn(1, 1, 32, 64, 64)
            model.eval()
            with torch.no_grad():
                output = model(dummy_input)

            assert output.shape == (1, 2, 32, 64, 64), \
                f"Expected shape (1, 2, 32, 64, 64), got {output.shape}"
            print(f"    ✓ Forward pass successful")

        print("\n✓ All WithRes models work with custom encoder channels")

    def test_configurable_depth(self):
        """Test WithRes models with different num_res_blocks values."""
        print("\n--- Test: Configurable Depth (num_res_blocks) ---")

        # Test with 1, 2, 3 residual blocks
        for num_blocks in [1, 2, 3]:
            print(f"\n  Testing with num_res_blocks={num_blocks}...")

            model = SEUNetWithRes(
                in_channels=1,
                num_classes=2,
                encoder_channels=(32, 64, 128, 256),
                norm_type="batch",
                num_res_blocks=num_blocks,
            )

            total_params = sum(p.numel() for p in model.parameters())
            expected_depth = 1 + num_blocks * 2 + 1  # Initial conv + res blocks + attention

            print(f"    ✓ Num res blocks: {num_blocks}")
            print(f"    ✓ Expected depth per stage: ~{expected_depth} conv layers")
            print(f"    ✓ Total parameters: {total_params:,}")

            # Test forward pass
            dummy_input = torch.randn(1, 1, 32, 64, 64)
            model.eval()
            with torch.no_grad():
                output = model(dummy_input)

            assert output.shape == (1, 2, 32, 64, 64)
            print(f"    ✓ Forward pass successful")

        print("\n✓ Configurable depth works correctly")

    def test_single_epoch_training(self):
        """Test single epoch training for all WithRes models."""
        print("\n--- Test: Single Epoch Training (All WithRes Models) ---")

        model_types = [
            "se_with_res",
            "gelan_with_res",
            "channel_depth_with_res",
            "nas_discovered_with_res",
            "resnet",
        ]

        for model_type in model_types:
            print(f"\n  Testing {model_type.upper()}...")

            config = UNetTrainingConfig(
                model_type=model_type,
                in_channels=1,
                num_classes=2,
                encoder_channels=(32, 64, 128, 256),
                norm_type="batch",
                num_res_blocks=2,  # Test with 2 residual blocks

                num_epochs=1,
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

                patch_size=(32, 64, 64),
                val_patch_size=(32, 64, 64),

                use_sliding_window_val=False,

                log_dir=str(self.temp_dir / model_type),
                experiment_name=f"test_{model_type}_single_epoch",
                log_interval=1,
                val_interval=1,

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
                label=[2, 1],  # Merge pancreas + tumor
            )

            val_transforms = get_complete_validation_transformations(
                patch_size=config.val_patch_size,
                target_spacing=TARGET_SPACING,
                label=[2, 1],
                enable_crop=False,
            )

            train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=0.0, num_workers=0)
            val_ds = CacheDataset(data=data_dicts, transform=val_transforms, cache_rate=0.0, num_workers=0)

            train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0, collate_fn=list_data_collate)
            val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=list_data_collate)

            # Create trainer
            trainer = create_organ_trainer(
                config=config,
                train_loader=train_loader,
                val_loader=val_loader,
                device="cpu",
            )

            # Train one epoch
            train_metrics = trainer.train_epoch(epoch=0)

            assert "train_loss" in train_metrics
            assert train_metrics["train_loss"] >= 0
            print(f"    Train loss: {train_metrics['train_loss']:.4f}")

            # Validate
            val_metrics = trainer.validate(epoch=0)

            assert "val_loss" in val_metrics
            assert "val_dice" in val_metrics
            print(f"    Val loss: {val_metrics['val_loss']:.4f}")
            print(f"    Val Dice: {val_metrics['val_dice']:.4f}")
            print(f"    ✓ Single epoch completed for {model_type}")

        print("\n✓ All WithRes models completed single epoch training")

    def test_full_training_pipeline(self):
        """Test full training pipeline (2 epochs) with SEUNetWithRes."""
        print("\n--- Test: Full Training Pipeline (2 epochs) ---")

        config = UNetTrainingConfig(
            model_type="se_with_res",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256, 320),  # Custom channels
            norm_type="batch",
            num_res_blocks=2,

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
            experiment_name="test_full_pipeline_withres",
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

        val_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=False,
        )

        train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=0.0, num_workers=0)
        val_ds = CacheDataset(data=data_dicts, transform=val_transforms, cache_rate=0.0, num_workers=0)

        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0, collate_fn=list_data_collate)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=list_data_collate)

        # Create trainer
        trainer = create_organ_trainer(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            device="cpu",
        )

        # Run full training
        print("  Starting full training (2 epochs)...")
        trainer.train()

        # Check results
        assert trainer.best_metric >= 0
        print(f"\n  ✓ Training completed")
        print(f"    Best Dice: {trainer.best_metric:.4f} at epoch {trainer.best_epoch}")
        print(f"    Model: SEUNetWithRes with custom channels (32, 64, 128, 256, 320)")
        print(f"    Num res blocks: 2")

        # Check checkpoints
        checkpoint_dir = config.get_checkpoint_dir()
        assert (checkpoint_dir / "latest.pth").exists()
        print(f"    Latest checkpoint: {checkpoint_dir / 'latest.pth'}")

        if trainer.best_metric > 0:
            assert (checkpoint_dir / "best.pth").exists()
            print(f"    Best checkpoint: {checkpoint_dir / 'best.pth'}")

        print("✓ Full training pipeline test passed")


class TestWithResDeepSupervision:
    """Test Deep Supervision with all WithRes models."""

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
        print(" TEST: DEEP SUPERVISION WITH WITHRES MODELS")
        print("="*80)
        print(f"Sample dataset: {SAMPLE_DATASET_DIR}")
        print(f"Temp directory: {self.temp_dir}")

    def teardown_method(self):
        """Cleanup after each test."""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            print(f"\nCleaned up: {self.temp_dir}")

    def test_deep_supervision_initialization(self):
        """Test deep supervision model creation for all WithRes models."""
        print("\n--- Test: Deep Supervision Initialization (All WithRes) ---")

        model_types = [
            "se_with_res",
            "gelan_with_res",
            "channel_depth_with_res",
            "nas_discovered_with_res",
            "resnet",
        ]

        for model_type in model_types:
            print(f"\n  Testing {model_type.upper()} with deep supervision...")

            config = UNetTrainingConfig(
                model_type=model_type,
                in_channels=1,
                num_classes=2,
                encoder_channels=(32, 64, 128, 256),
                norm_type="batch",
                num_res_blocks=2,

                # Deep supervision settings
                use_deep_supervision=True,
                decoder_channels=[64, 32],  # fusion_1, fusion_2
                decoder_stage_names=["fusion_1", "fusion_2"],
                aux_loss_weights=[0.3, 0.5],

                num_epochs=1,
                batch_size=1,
                num_samples=1,

                patch_size=(32, 64, 64),
                val_patch_size=(32, 64, 64),

                log_dir=str(self.temp_dir / model_type),
                experiment_name=f"test_{model_type}_ds",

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

            val_transforms = get_complete_validation_transformations(
                patch_size=config.val_patch_size,
                target_spacing=TARGET_SPACING,
                label=[2, 1],
                enable_crop=False,
            )

            train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=0.0, num_workers=0)
            val_ds = CacheDataset(data=data_dicts, transform=val_transforms, cache_rate=0.0, num_workers=0)

            train_loader = DataLoader(train_ds, batch_size=1, num_workers=0, collate_fn=list_data_collate)
            val_loader = DataLoader(val_ds, batch_size=1, num_workers=0, collate_fn=list_data_collate)

            # Create trainer (should create DeepSupervisionTrainer)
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

            # Verify supervision model type (trainer._supervision_model has aux heads)
            assert isinstance(trainer._supervision_model, UNetDeepSupervisionModel), \
                f"Expected UNetDeepSupervisionModel, got {type(trainer._supervision_model)}"
            print(f"    ✓ Supervision model type: {type(trainer._supervision_model).__name__}")

            # Verify base model is stored separately (used for validation)
            assert hasattr(trainer, 'model'), "Base model should be in trainer.model"
            print(f"    ✓ Base model type (for validation): {type(trainer.model).__name__}")

            # Verify aux loss weights
            expected_weights = [1.0, 0.3, 0.5]
            assert trainer.aux_loss_weights == expected_weights, \
                f"Expected weights {expected_weights}, got {trainer.aux_loss_weights}"
            print(f"    ✓ Aux loss weights: {trainer.aux_loss_weights}")

            # Test forward pass in train mode (should return list)
            dummy_input = torch.randn(1, 1, 32, 64, 64)
            trainer._supervision_model.train()
            with torch.no_grad():
                train_output = trainer._supervision_model(dummy_input)

            assert isinstance(train_output, list), \
                f"Training mode should return list, got {type(train_output)}"
            assert len(train_output) == 3, \
                f"Expected 3 outputs (main + 2 aux), got {len(train_output)}"
            print(f"    ✓ Train mode returns list with {len(train_output)} outputs")

            # Test forward pass in eval mode (should return single tensor)
            trainer._supervision_model.eval()
            with torch.no_grad():
                eval_output = trainer._supervision_model(dummy_input)

            assert isinstance(eval_output, torch.Tensor) and not isinstance(eval_output, list), \
                f"Eval mode should return tensor, got {type(eval_output)}"
            print(f"    ✓ Eval mode returns single tensor")

            print(f"    ✓ Deep supervision working for {model_type}")

        print("\n✓ Deep supervision works with all WithRes models")

    def test_deep_supervision_training(self):
        """Test one epoch of deep supervision training with SEUNetWithRes."""
        print("\n--- Test: Deep Supervision Training (1 epoch) ---")

        config = UNetTrainingConfig(
            model_type="se_with_res",
            in_channels=1,
            num_classes=2,
            encoder_channels=(32, 64, 128, 256),
            norm_type="batch",
            num_res_blocks=2,

            # Deep supervision settings
            use_deep_supervision=True,
            decoder_channels=[64, 32],
            decoder_stage_names=["fusion_1", "fusion_2"],
            aux_loss_weights=[0.3, 0.5],

            num_epochs=1,
            batch_size=1,
            num_samples=2,

            optimizer="adamw",
            learning_rate=1e-3,

            loss_type="hybrid",
            loss_dice_weight=0.7,
            loss_ce_weight=0.3,
            class_weights=[0.1, 0.9],

            patch_size=(32, 64, 64),
            val_patch_size=(32, 64, 64),

            use_sliding_window_val=False,

            log_dir=str(self.temp_dir),
            experiment_name="test_se_withres_ds_training",
            log_interval=1,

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

        val_transforms = get_complete_validation_transformations(
            patch_size=config.val_patch_size,
            target_spacing=TARGET_SPACING,
            label=[2, 1],
            enable_crop=False,
        )

        train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=0.0, num_workers=0)
        val_ds = CacheDataset(data=data_dicts, transform=val_transforms, cache_rate=0.0, num_workers=0)

        train_loader = DataLoader(train_ds, batch_size=1, num_workers=0, collate_fn=list_data_collate)
        val_loader = DataLoader(val_ds, batch_size=1, num_workers=0, collate_fn=list_data_collate)

        # Create trainer
        trainer = create_organ_trainer(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            device="cpu",
        )

        # Train one epoch
        print("  Running training epoch with deep supervision...")
        train_metrics = trainer.train_epoch(epoch=0)

        # Verify metrics include aux losses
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

        print(f"\n  Validation metrics:")
        print(f"    Val loss: {val_metrics['val_loss']:.4f}")
        print(f"    Val Dice: {val_metrics['val_dice']:.4f}")

        print("\n✓ Deep supervision training test passed")


# =============================================================================
# RUN ALL TESTS
# =============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print(" COMPREHENSIVE WITHRES MODELS TESTS")
    print("="*80)
    print(f"\nSample Dataset: {SAMPLE_DATASET_DIR}")

    if not SAMPLE_DATASET_DIR.exists():
        print(f"\n✗ ERROR: Sample dataset not found!")
        print(f"  Expected location: {SAMPLE_DATASET_DIR}")
        print(f"\nPlease ensure the sample dataset is available.")
        sys.exit(1)

    print("\n" + "="*80)
    print(" WITHRES MODELS TESTS")
    print("="*80)

    test_withres = TestWithResModels()

    # Test 1: Model Initialization
    test_withres.setup_method()
    try:
        test_withres.test_model_initialization()
    finally:
        test_withres.teardown_method()

    # Test 2: Custom Encoder Channels
    test_withres.setup_method()
    try:
        test_withres.test_custom_encoder_channels()
    finally:
        test_withres.teardown_method()

    # Test 3: Configurable Depth
    test_withres.setup_method()
    try:
        test_withres.test_configurable_depth()
    finally:
        test_withres.teardown_method()

    # Test 4: Single Epoch Training
    test_withres.setup_method()
    try:
        test_withres.test_single_epoch_training()
    finally:
        test_withres.teardown_method()

    # Test 5: Full Training Pipeline
    test_withres.setup_method()
    try:
        test_withres.test_full_training_pipeline()
    finally:
        test_withres.teardown_method()

    print("\n" + "="*80)
    print(" DEEP SUPERVISION WITH WITHRES MODELS TESTS")
    print("="*80)

    test_ds = TestWithResDeepSupervision()

    # Test 6: Deep Supervision Initialization
    test_ds.setup_method()
    try:
        test_ds.test_deep_supervision_initialization()
    finally:
        test_ds.teardown_method()

    # Test 7: Deep Supervision Training
    test_ds.setup_method()
    try:
        test_ds.test_deep_supervision_training()
    finally:
        test_ds.teardown_method()

    # Summary
    print("\n" + "="*80)
    print(" ✓ ALL WITHRES MODELS TESTS PASSED!")
    print("="*80)
    print("\nSummary:")
    print("  ✓ All WithRes models initialization with num_res_blocks")
    print("  ✓ Custom encoder channels [32, 64, 128, 256, 320]")
    print("  ✓ Configurable depth (1, 2, 3 residual blocks)")
    print("  ✓ Single epoch training for all models:")
    print("    - SEUNetWithRes (se_with_res)")
    print("    - GELANUNetWithRes (gelan_with_res)")
    print("    - ChannelDepthUNetWithRes (channel_depth_with_res)")
    print("    - NASDiscoveredUNetWithRes (nas_discovered_with_res)")
    print("    - ResNetUNet (resnet)")
    print("  ✓ Full training pipeline with custom channels")
    print("  ✓ Deep supervision compatibility with all WithRes models")
    print("  ✓ Deep supervision training with weighted aux losses")
    print("\nAll WithRes models work correctly with real medical imaging data!")
    print("="*80 + "\n")
