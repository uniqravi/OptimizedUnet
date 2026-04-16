"""
NAS Training Example for Pancreas Organ Segmentation.

Dataset: PANTHER Task2
- Images: /Users/ravi/Downloads/PANTHER_Task2/ImagesTr/*.mha
- Labels: /Users/ravi/Downloads/PANTHER_Task2/LabelsTr/*.mha

Label mapping:
- 0: Background
- 1: Pancreas lesion (ignored for now, future work)
- 2: Pancreas organ (our target)

Strategy:
1. Phase 1 (current): Detect pancreas organ (label 2 vs background 0)
2. Phase 2 (future): Crop pancreas region, detect lesions inside

This script:
- Tests memory footprint with real data
- Uses MONAI patch-based training
- Implements NAS with bi-level optimization
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from torch.utils.data import DataLoader

# MONAI imports
from monai.data import CacheDataset, list_data_collate #pad_list_data_collate


from monai.transforms import TransposeD

from nas_training import NASTrainer, NASConfig
from preprocessing.monai.transformation.load_with_sitk import SimpleITKRASReader
from preprocessing.pipline_tranformation import get_complete_training_transformations, \
    get_complete_validation_transformations


TARGET_SPACING = (1.0, 1.0, 2.0)


def get_data_dicts(data_dir: Path):
    """
    Get data dictionaries for PANTHER dataset.

    Args:
        data_dir: Root directory containing ImagesTr and LabelTr

    Returns:
        List of dictionaries with 'image' and 'label' keys
    """
    image_dir = data_dir / "ImagesTr"
    label_dir = data_dir / "LabelsTr"

    # Get all image files
    image_files = sorted(image_dir.glob("*_0000.mha"))

    data_dicts = []
    for img_path in image_files:
        # Extract patient ID (e.g., "10307" from "10307_0000.mha")
        patient_id = img_path.stem.split("_")[0]
        label_path = label_dir / f"{patient_id}.mha"

        if label_path.exists():
            data_dicts.append({
                "image": str(img_path),
                "label": str(label_path),
            })

    return data_dicts


def find_memory_footprint(
        image_path="/Users/ravi/Downloads/PANTHER_Task2/ImagesTr/10307_0000.mha",
        label_path="/Users/ravi/Downloads/PANTHER_Task2/LabelsTr/10307.mha",
        target_spacing=(1.0, 1.0, 2.0),  # (x,y,z) mm
        roi_list=((64, 96, 96), (64, 128, 128), (96, 160, 160)),  # (D,H,W)
        activation_multiplier=5.0,  # rough factor for activations+grads
):
    """
    Load one case with MONAI, print metadata, and estimate per-patch memory.

    activation_multiplier ~ how many times the input memory you should budget for
    model activations, gradients, etc. (rule-of-thumb 4–8x; adjust for your net).
    """
    import torch
    from monai.transforms import (
        Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
        EnsureTyped
    )

    print("\n" + "=" * 80)
    print(" Memory Footprint Sanity Check (MONAI 1.4.0)")
    print("=" * 80)
    print(f"Image: {image_path}")
    print(f"Label: {label_path}")

    # --------- transforms (dict-style) ----------
    # Keep your native spacing (1,1,2) to avoid big resampling for this check.
    tx = Compose([
        # image via ITKReader (fast path)
        LoadImaged(keys=["image"], reader="ITKReader", image_only=False),
        # label via SimpleITK (works around itk.SC)
        LoadImaged(keys=["label"], reader=SimpleITKRASReader, image_only=False),
        EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),  # -> (C,D,H,W)
        EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.uint8), track_meta=True),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=TARGET_SPACING, mode=("bilinear", "nearest")),
        # ⬇️ Finalize axis order for your model: (C, H, W, D) → (C, D, H, W)
        TransposeD(keys=["image", "label"], indices=(0, 3, 1, 2)),
    ])

    sample = tx({"image": image_path, "label": label_path})
    img: torch.Tensor = sample["image"]  # MetaTensor (C,D,H,W) on CPU
    lab: torch.Tensor = sample["label"]  # MetaTensor (C,D,H,W) on CPU

    # --------- print basic info ----------
    C, D, H, W = img.shape
    sp = sample["image"].meta.get("spacing", None)  # (x,y,z) in mm
    unique_labels = torch.unique(lab).cpu().numpy().tolist()
    print(f"\nImage shape (C,D,H,W): {tuple(img.shape)}  dtype: {img.dtype}")
    print(f"Label shape (C,D,H,W): {tuple(lab.shape)}  dtype: {lab.dtype}")
    print(f"Spacing (x,y,z) mm   : {sp}")
    print(f"Unique labels        : {unique_labels}")

    # --------- binary mask (any foreground > 0) ----------
    lab_bin = (lab > 0).to(torch.uint8)
    fg = int(lab_bin.sum().item())
    total = int(lab_bin.numel())
    print(f"Foreground voxels    : {fg:,}  ({100.0 * fg / total:.2f}%)")

    # --- Label stats (works for (C,D,H,W) torch tensor) ---
    lab: torch.Tensor = sample["label"]  # e.g. uint8, shape (1,D,H,W)
    lab_i64 = lab.to(torch.int64)  # unify dtype for comparisons
    total_vox = lab_i64.numel()

    # Unique labels & counts
    uniq = torch.unique(lab_i64).cpu()
    print(f"Unique labels        : {uniq.tolist()}")

    for v in uniq:
        cnt = int((lab_i64 == v).sum().item())
        pct = 100.0 * cnt / float(total_vox)
        print(f"  Label {int(v)}: {cnt:,} voxels ({pct:.2f}%)")

    # Binary conversion (pancreas vs background)
    # If label '2' exists, use it as pancreas; else use any >0 as foreground.
    if uniq == 2:
        binary_label = (lab_i64 == 2).to(torch.uint8)
        fg_name = "Pancreas (label=2)"
    else:
        binary_label = (lab_i64 > 0).to(torch.uint8)
        fg_name = "Foreground (label>0)"

    fg_vox = int(binary_label.sum().item())
    bg_vox = int((binary_label == 0).sum().item())
    fg_pct = 100.0 * fg_vox / float(binary_label.numel())

    print("\nBinary segmentation summary:")
    print(f"  Background: {bg_vox:,} voxels")
    print(f"  {fg_name}: {fg_vox:,} voxels ({fg_pct:.2f}%)")

    # --------- volume memory (input tensor only) ----------
    bytes_per_elem = img.element_size()  # 4 for float32
    vol_bytes = img.numel() * bytes_per_elem
    print(f"\nFull volume (image only) size: {vol_bytes / 1024 ** 2:.2f} MB")

    # --------- patch memory estimates ----------
    print("\nPatch memory estimates (image tensor only; ~multiply by activation_multiplier for training budget):")
    for (d, h, w) in roi_list:
        patch_elems = C * d * h * w
        patch_mb = patch_elems * bytes_per_elem / (1024 ** 2)
        print(f"  ROI (D,H,W) = ({d:>3},{h:>3},{w:>3}) -> {patch_mb:7.2f} MB per sample")
        print(f"     batch=2  -> ~{patch_mb * 2:7.2f} MB  (inputs)")
        print(f"     batch=4  -> ~{patch_mb * 4:7.2f} MB  (inputs)")
        print(f"     TRAIN BUDGET (incl. activations):")
        print(f"       batch=2  -> ~{patch_mb * 2 * activation_multiplier:7.2f} MB")
        print(f"       batch=4  -> ~{patch_mb * 4 * activation_multiplier:7.2f} MB")

    # --------- anisotropy hint ----------
    # Map spacing to tensor order (D,H,W) = (z,y,x)
    if sp is not None:
        sx, sy, sz = sp  # (x,y,z)
        spacing_dhw = (sz, sy, sx)
        ratio = spacing_dhw[0] / min(spacing_dhw[1], spacing_dhw[2] + 1e-8)
        print("\nAnisotropy check:")
        print(f"  spacing (D,H,W) mm = {spacing_dhw}")
        if ratio > 1.5:
            print(
                "  -> Depth spacing is much larger than in-plane; consider (1,3,3) kernels and first downsample (1,2,2).")
        else:
            print("  -> Spacing roughly isotropic; (3,3,3) kernels and (2,2,2) downsamples are fine.")

    print("\n" + "=" * 80 + "\n")


def main():
    """Main training script."""

    # First, test memory footprint
    #find_memory_footprint()

    print("\n" + "=" * 70)
    print(" Setting Up NAS Training")
    print("=" * 70)

    # Create NAS config
    patch_size = (64, 96, 96)  # Start with moderate patch size
    config = NASConfig(
        # Model
        in_channels=1,
        num_classes=2,  # Binary: background vs pancreas
        # encoder_channels=(64, 128, 256, 512),
        encoder_channels=(64, 128, 256, 512),
        patch_size=patch_size,

        # Architecture search
        arch_lr=1e-3,  # Increased from 3e-4 for faster alpha convergence
        tau_init=10.0,  # Increased from 5.0 for more exploration
        tau_min=1.0,  # Increased from 0.5 to avoid over-sharpening
        tau_decay=0.98,  # Slower decay from 0.95 for gradual convergence
        lambda_flops=0.01,
        lambda_flops_warmup_epochs=5,

        # Weight optimization (AdamW)
        weight_optimizer="adamw",  # Changed from SGD
        weight_lr=1e-3,  # AdamW uses smaller LR than SGD (was 0.025)
        weight_weight_decay=1e-2,  # AdamW uses higher weight decay (was 3e-4)
        weight_adam_betas=(0.9, 0.999),  # AdamW beta parameters
        weight_lr_scheduler="cosine",
        weight_lr_min=1e-5,  # Lower min for AdamW (was 1e-4)

        # Loss (using MONAI defaults)
        loss_ce_weight=0.3,
        loss_dice_weight=0.7,
        loss_dice_smooth=1.0,
        loss_ignore_background=True,  # Report Dice for PANCREAS only (not averaged with background)
        class_weights=[0.1,0.9],
        # Training
        num_epochs=100,  # Increased from 50 for better architecture convergence
        batch_size=1,  # Corrected from 2 (effective batch=4 with num_samples=4)
        num_samples=8,
        max_grad_norm=5.0,
        use_amp=True,  # Mixed precision

        # Logging
        log_dir="./experiments",
        experiment_name="nas_pancreas_organ",
        log_interval=10,
        val_interval=1,
        save_interval=10,
        visualize_alphas=True,
        visualize_alpha_interval=5,

        # Device
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    print("\nConfiguration:")
    config.print_summary()

    data_dir = Path("/Users/ravi/Downloads/PANTHER_Task2")
    # patch_size = (32, 64, 64)

    # Get data files
    data_dicts = get_data_dicts(data_dir)
    print(f"\nFound {len(data_dicts)} samples")

    if len(data_dicts) == 0:
        print("ERROR: No data found!")
        print(f"Please check that data exists in {data_dir}")
        return

    # Split into train/val
    train_size = int(0.8 * len(data_dicts))
    train_files = data_dicts[:train_size]
    val_files = data_dicts[train_size:]

    print(f"Training samples: {len(train_files)}")
    print(f"Validation samples: {len(val_files)}")

    # Create transforms
    train_transforms = get_complete_training_transformations(patch_size,num_sample=config.num_samples)

    # Validation transforms:
    # 1. Full volumes for validation metrics (Dice, IoU) - no crop
    val_transforms_full = get_complete_validation_transformations(
        patch_size,
        num_sample=config.num_samples,
        enable_crop=False  # ← Full volumes for sliding window inference
    )

    # 2. Patches for architecture parameter updates - with crop
    val_transforms_patches = get_complete_validation_transformations(
        patch_size,
        enable_crop=True,  # ← Patches for architect.step()
        num_sample=config.num_samples
    )

    # Create datasets
    print("\nCreating datasets...")
    train_ds = CacheDataset(data=train_files, transform=train_transforms, num_workers=4)
    val_ds_full = CacheDataset(data=val_files, transform=val_transforms_full, num_workers=4)
    val_ds_patches = CacheDataset(data=val_files, transform=val_transforms_patches, num_workers=4)

    # Create data loaders
    print("Creating data loaders...")
    # NOTE: num_workers=0 to avoid shared memory issues on macOS
    # Can be increased on Linux/Windows for faster data loading

    # Training loader: patches with augmentation
    # NOTE: Using list_data_collate to handle num_samples > 1 from RandCropByPosNegLabeld
    #       Effective batch size = batch_size * num_samples
    #       Train: 1 volume * 4 patches = 4 patches per batch
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,  # 1 volume, but 4 patches total (1 * 4 num_samples)
        shuffle=True,
        num_workers=5,  # Set to 0 to avoid macOS shared memory errors
        # pin_memory=torch.cuda.is_available(),
        collate_fn=list_data_collate,
    )

    # Validation loader 1: FULL VOLUMES for validation metrics (Dice, IoU)
    # Used in validate() with sliding window inference (called 1× per epoch)
    val_loader = DataLoader(
        val_ds_full,
        batch_size=config.batch_size,  # 1 full volume at a time
        shuffle=False,
        num_workers=5,
        # No need for list_data_collate since full volumes (no num_samples > 1)
    )

    # Validation loader 2: PATCHES for architecture parameter updates
    # Used in train_epoch() for architect.step() (called 40× per epoch)
    val_loader_patches = DataLoader(
        val_ds_patches,
        batch_size=config.batch_size,  # 1 volume * 4 patches = 4 patches
        shuffle=False,
        num_workers=5,
        collate_fn=list_data_collate,  # Handle multiple patches per volume
    )

    # Create trainer
    print("\nInitializing NAS Trainer...")
    trainer = NASTrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,  # Full volumes for validation metrics
        val_loader_patches=val_loader_patches,  # Patches for architecture updates
    )

    # Test one batch to check memory
    print("\n" + "=" * 70)
    print(" Testing One Batch (Memory Check)")
    print("=" * 70)

    try:
        # Get one batch
        batch = next(iter(train_loader))
        images = batch["image"]
        labels = batch["label"]

        print(f"\nBatch shapes:")
        print(f"  Images: {images.shape}")
        print(f"  Labels: {labels.shape}")

        if torch.cuda.is_available():
            # Move to GPU and test forward pass
            images = images.cuda()
            labels = labels.cuda()

            print(f"\nTesting forward pass...")
            with torch.no_grad():
                outputs = trainer.model(images, tau=1.0)

            #TODO print model complete architecture


            print(f"  Output shape: {outputs.shape}")

            # Check GPU memory
            allocated = torch.cuda.memory_allocated() / (1024 ** 3)
            reserved = torch.cuda.memory_reserved() / (1024 ** 3)

            print(f"\nGPU Memory:")
            print(f"  Allocated: {allocated:.2f} GB")
            print(f"  Reserved: {reserved:.2f} GB")

            if allocated > 35:
                print(f"\n⚠️  WARNING: Memory usage high ({allocated:.2f} GB > 35 GB)")
                print(f"  Consider:")
                print(f"    - Reducing batch_size to 1")
                print(f"    - Using smaller patch_size (64, 96, 96)")
                print(f"    - Reducing encoder_channels")
            else:
                print(f"\n✓ Memory usage OK ({allocated:.2f} GB < 40 GB)")

        print("\n" + "=" * 70)

    except Exception as e:
        print(f"\n❌ Error during memory test: {e}")
        print("\nTry reducing batch_size or patch_size")
        return

    # Start training
    print("\n" + "=" * 70)
    print(" Starting NAS Training")
    print("=" * 70)
    print("\nPress Ctrl+C to stop training\n")

    try:
        trainer.train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
        print(f"Checkpoint saved at: {config.get_checkpoint_dir()}/latest.pth")
    except Exception as e:
        print(f"\n\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()

    print("\nDone!")


if __name__ == "__main__":
    main()
