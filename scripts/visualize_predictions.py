"""
Local Prediction Visualization Script.

Visualize model predictions on validation data without WandB.
Saves images locally with ground truth and prediction overlays.

Usage:
    python scripts/visualize_predictions.py \
        --checkpoint experiments/.../checkpoints/best.pth \
        --image_dir /path/to/ImagesTr \
        --label_dir /path/to/LabelsTr \
        --output_dir ./prediction_visualizations \
        --num_samples 5
"""

import sys
from pathlib import Path

# Add src to path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
src_dir = project_root / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from monai.inferers import sliding_window_inference
from monai.data import CacheDataset, DataLoader
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd, EnsureTyped, TransposeD, NormalizeIntensityd

from preprocessing.monai.transformation.label_binary_transformation import BinarizeLabeld
from preprocessing.monai.transformation.load_with_sitk import SimpleITKRASReader
from monai.data.image_reader import ITKReader


def get_model(checkpoint_path: str, device: str = "cuda"):
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Try to get model config from checkpoint
    config = checkpoint.get('config', {})
    model_type = config.get('model_type', 'se_with_res')
    encoder_channels = config.get('encoder_channels', [32, 64, 128, 256, 320])
    num_classes = config.get('num_classes', 2)
    num_res_blocks = config.get('num_res_blocks', 2)

    print(f"Model type: {model_type}")
    print(f"Encoder channels: {encoder_channels}")

    # Import and create model
    if 'se_with_res' in model_type:
        from model.se_unet_with_res import SEUNetWithRes
        model = SEUNetWithRes(
            in_channels=1,
            num_classes=num_classes,
            encoder_channels=encoder_channels,
            num_res_blocks=num_res_blocks,
        )
    elif 'se' in model_type:
        from model.se_unet import SEUNet3D
        model = SEUNet3D(in_channels=1, num_classes=num_classes, encoder_channels=encoder_channels)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model


def get_val_transforms(target_spacing=(1.0, 1.0, 2.0), label=[2, 1]):
    """Get validation transforms."""
    return Compose([
        LoadImaged(keys=["image"], reader=ITKReader, image_only=False),
        LoadImaged(keys=["label"], reader=SimpleITKRASReader, image_only=False),
        EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel"),
        EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.uint8), track_meta=True),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        Spacingd(keys=["image", "label"], pixdim=target_spacing, mode=("bilinear", "nearest")),
        TransposeD(keys=["image", "label"], indices=(0, 3, 1, 2)),
        BinarizeLabeld(keys=["label"], foreground_values=label),
        NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True),
    ])


def visualize_slice(image, label, prediction, slice_idx, output_path, title=""):
    """Visualize a single slice with overlays."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # Original image
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('MRI Image')
    axes[0].axis('off')

    # Ground truth
    axes[1].imshow(image, cmap='gray')
    axes[1].imshow(label, cmap='Greens', alpha=0.5 * (label > 0))
    axes[1].set_title('Ground Truth (Green)')
    axes[1].axis('off')

    # Prediction
    axes[2].imshow(image, cmap='gray')
    axes[2].imshow(prediction, cmap='Reds', alpha=0.5 * (prediction > 0))
    axes[2].set_title('Prediction (Red)')
    axes[2].axis('off')

    # Overlay comparison
    axes[3].imshow(image, cmap='gray')
    # Green = GT only, Red = Pred only, Yellow = Both
    overlay = np.zeros((*image.shape, 3))
    overlay[label > 0, 1] = 1  # Green for GT
    overlay[prediction > 0, 0] = 1  # Red for Pred
    # Where both: Yellow (R+G)
    axes[3].imshow(overlay, alpha=0.5)
    axes[3].set_title('Overlay (Green=GT, Red=Pred, Yellow=Both)')
    axes[3].axis('off')

    plt.suptitle(f'{title} - Slice {slice_idx}')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def compute_dice(pred, label):
    """Compute Dice score."""
    pred = pred.flatten()
    label = label.flatten()
    intersection = np.sum(pred * label)
    return (2.0 * intersection) / (np.sum(pred) + np.sum(label) + 1e-8)


def main():
    parser = argparse.ArgumentParser(description="Visualize model predictions")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to image directory")
    parser.add_argument("--label_dir", type=str, required=True, help="Path to label directory")
    parser.add_argument("--output_dir", type=str, default="./prediction_visualizations", help="Output directory")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of volumes to visualize")
    parser.add_argument("--num_slices", type=int, default=5, help="Number of slices per volume")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--patch_size", type=int, nargs=3, default=[64, 128, 192], help="Patch size for sliding window")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PREDICTION VISUALIZATION")
    print("=" * 60)

    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    device = args.device if torch.cuda.is_available() else "cpu"
    model = get_model(args.checkpoint, device)
    print(f"Model loaded on {device}")

    # Get data
    image_dir = Path(args.image_dir)
    label_dir = Path(args.label_dir)

    image_files = sorted(image_dir.glob("*_0000.mha"))[:args.num_samples]

    data_dicts = []
    for img_path in image_files:
        patient_id = img_path.stem.split("_")[0]
        label_path = label_dir / f"{patient_id}.mha"
        if label_path.exists():
            data_dicts.append({"image": str(img_path), "label": str(label_path), "patient_id": patient_id})

    print(f"\nFound {len(data_dicts)} volumes to visualize")

    # Create dataset
    transforms = get_val_transforms()
    dataset = CacheDataset(data=data_dicts, transform=transforms, cache_rate=1.0, num_workers=0)

    # Process each volume
    dice_scores = []

    for idx, data in enumerate(dataset):
        patient_id = data_dicts[idx]["patient_id"]
        print(f"\nProcessing {patient_id} ({idx+1}/{len(dataset)})")

        image = data["image"].unsqueeze(0).to(device)  # (1, C, D, H, W)
        label = data["label"].numpy()[0]  # (D, H, W)

        # Run inference
        with torch.no_grad():
            pred = sliding_window_inference(
                image,
                roi_size=tuple(args.patch_size),
                sw_batch_size=4,
                predictor=model,
                overlap=0.5,
            )
            pred = torch.argmax(pred, dim=1).squeeze().cpu().numpy()  # (D, H, W)

        # Compute Dice
        dice = compute_dice(pred, label)
        dice_scores.append(dice)
        print(f"  Dice: {dice:.4f}")

        # Get image for visualization
        img_np = data["image"].numpy()[0]  # (D, H, W)

        # Sample slices
        D = img_np.shape[0]
        slice_indices = np.linspace(D // 4, 3 * D // 4, args.num_slices, dtype=int)

        # Create patient output dir
        patient_dir = output_dir / patient_id
        patient_dir.mkdir(exist_ok=True)

        # Visualize each slice
        for slice_idx in slice_indices:
            output_path = patient_dir / f"slice_{slice_idx:03d}.png"
            visualize_slice(
                image=img_np[slice_idx],
                label=label[slice_idx],
                prediction=pred[slice_idx],
                slice_idx=slice_idx,
                output_path=output_path,
                title=f"{patient_id} (Dice={dice:.4f})"
            )

        print(f"  Saved {len(slice_indices)} slices to {patient_dir}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Mean Dice: {np.mean(dice_scores):.4f}")
    print(f"Std Dice: {np.std(dice_scores):.4f}")
    print(f"Min Dice: {np.min(dice_scores):.4f}")
    print(f"Max Dice: {np.max(dice_scores):.4f}")
    print(f"\nVisualizations saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
