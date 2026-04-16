#!/usr/bin/env python
"""
Export trained model to ONNX and run inference with post-processing.

This script demonstrates the complete inference pipeline:
1. Load trained PyTorch model from checkpoint
2. Export to ONNX format for optimized inference
3. Run inference using ONNX Runtime
4. Apply post-processing to remove noise and keep main regions

Usage:
    # Export model to ONNX
    python examples/export_and_inference.py \
        --config configs/organ_with_res.yaml \
        --checkpoint experiments/organ/best.pth \
        --export_only

    # Run inference on test data
    python examples/export_and_inference.py \
        --onnx_model experiments/organ/model.onnx \
        --image_dir /path/to/test/images \
        --output_dir predictions

    # Full pipeline: export + inference
    python examples/export_and_inference.py \
        --config configs/organ_with_res.yaml \
        --checkpoint experiments/organ/best.pth \
        --image_dir /path/to/test/images \
        --output_dir predictions
"""

import sys
from pathlib import Path
import argparse
import numpy as np
import SimpleITK as sitk

# Add src to path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
src_dir = project_root / "src"

if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from training.unet_training.config import UNetTrainingConfig
from postprocessing import ModelExporter, ONNXInferenceEngine, MaskPostProcessor


def export_model_to_onnx(
    config_path: Path,
    checkpoint_path: Path,
    onnx_output_path: Path,
    input_shape: tuple = (1, 1, 64, 128, 128),
    use_gpu: bool = False,
):
    """
    Export trained PyTorch model to ONNX format.

    Args:
        config_path: Path to training config YAML
        checkpoint_path: Path to trained model checkpoint (.pth)
        onnx_output_path: Where to save ONNX model
        input_shape: Input tensor shape for export
        use_gpu: Use GPU for export
    """
    print("\n" + "="*80)
    print(" STEP 1: EXPORT MODEL TO ONNX")
    print("="*80)

    # Load config
    config = UNetTrainingConfig.load_yaml(config_path)

    # Load PyTorch model
    device = "cuda" if use_gpu else "cpu"
    model = ModelExporter.load_pytorch_checkpoint(
        checkpoint_path,
        config,
        device=device
    )

    # Export to ONNX
    ModelExporter.export_to_onnx(
        model,
        onnx_output_path,
        input_shape=input_shape,
        opset_version=17,
        simplify=True,
        verify=True,
        dynamic_axes=True,  # Support variable input sizes
    )

    print(f"\n✓ Model exported successfully to: {onnx_output_path}\n")


def run_inference(
    onnx_model_path: Path,
    image_dir: Path,
    output_dir: Path,
    use_gpu: bool = False,
    apply_postprocessing: bool = True,
    min_component_size: int = 100,
):
    """
    Run inference on test images using ONNX model.

    Args:
        onnx_model_path: Path to ONNX model
        image_dir: Directory containing test images
        output_dir: Where to save predictions
        use_gpu: Use GPU for inference
        apply_postprocessing: Apply connected component filtering
        min_component_size: Minimum component size to keep (voxels)
    """
    print("\n" + "="*80)
    print(" STEP 2: RUN INFERENCE")
    print("="*80)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize ONNX inference engine
    engine = ONNXInferenceEngine(
        onnx_model_path,
        use_gpu=use_gpu,
        num_threads=4,
    )

    # Warmup
    engine.warmup(num_iterations=5)

    # Find all images
    image_files = sorted(Path(image_dir).glob("*.mha")) + \
                  sorted(Path(image_dir).glob("*.nii.gz")) + \
                  sorted(Path(image_dir).glob("*.nii"))

    if not image_files:
        print(f"⚠ No images found in {image_dir}")
        return

    print(f"\nFound {len(image_files)} images to process\n")

    # Process each image
    for idx, image_path in enumerate(image_files, 1):
        print(f"[{idx}/{len(image_files)}] Processing: {image_path.name}")

        # Read image
        image_sitk = sitk.ReadImage(str(image_path))
        image_array = sitk.GetArrayFromImage(image_sitk)  # (D, H, W)

        # Normalize
        image_array = (image_array - image_array.mean()) / (image_array.std() + 1e-8)

        # Add batch and channel dimensions: (D, H, W) → (1, 1, D, H, W)
        image_input = image_array[np.newaxis, np.newaxis, ...].astype(np.float32)

        # Run inference
        prediction, timing = engine.predict_with_timing(image_input)
        prediction = prediction[0]  # Remove batch dimension: (1, D, H, W) → (D, H, W)

        print(f"  Inference time: {timing['inference_ms']:.2f} ms")

        # Apply post-processing
        if apply_postprocessing:
            print(f"  Applying post-processing...")

            # Get stats before filtering
            stats_before = MaskPostProcessor.get_component_stats(prediction)
            num_components_before = len(stats_before)

            # Post-process
            prediction_clean = MaskPostProcessor.post_process_mask(
                prediction,
                keep_largest=True,
                min_size=min_component_size,
                fill_holes=True,
                max_hole_size=50,
                connectivity=26,
            )

            # Get stats after filtering
            stats_after = MaskPostProcessor.get_component_stats(prediction_clean)
            num_components_after = len(stats_after)

            print(f"    Components before: {num_components_before}")
            print(f"    Components after: {num_components_after}")

            if stats_after:
                print(f"    Largest component: {stats_after[0].volume} voxels")

            prediction = prediction_clean

        # Save prediction
        output_path = output_dir / image_path.name.replace("_0000", "")
        prediction_sitk = sitk.GetImageFromArray(prediction.astype(np.uint8))
        prediction_sitk.CopyInformation(image_sitk)  # Copy spacing, origin, direction
        sitk.WriteImage(prediction_sitk, str(output_path))

        print(f"  ✓ Saved to: {output_path}\n")

    print(f"\n{'='*80}")
    print(f" ✓ INFERENCE COMPLETE")
    print(f"{'='*80}")
    print(f"  Processed: {len(image_files)} images")
    print(f"  Output dir: {output_dir}")
    print(f"{'='*80}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Export model to ONNX and run inference with post-processing"
    )

    # Export arguments
    parser.add_argument(
        "--config",
        type=str,
        help="Path to training config YAML"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        help="Path to trained model checkpoint (.pth)"
    )
    parser.add_argument(
        "--onnx_output",
        type=str,
        help="Where to save ONNX model (default: same dir as checkpoint)"
    )
    parser.add_argument(
        "--input_shape",
        type=int,
        nargs=5,
        default=[1, 1, 64, 128, 128],
        help="Input shape for ONNX export (B C D H W)"
    )

    # Inference arguments
    parser.add_argument(
        "--onnx_model",
        type=str,
        help="Path to ONNX model (for inference only)"
    )
    parser.add_argument(
        "--image_dir",
        type=str,
        help="Directory containing test images"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="predictions",
        help="Where to save predictions"
    )

    # Post-processing arguments
    parser.add_argument(
        "--no_postprocessing",
        action="store_true",
        help="Disable post-processing (keep all components)"
    )
    parser.add_argument(
        "--min_component_size",
        type=int,
        default=100,
        help="Minimum component size in voxels (default: 100)"
    )

    # Hardware
    parser.add_argument(
        "--use_gpu",
        action="store_true",
        help="Use GPU for export/inference"
    )

    # Mode selection
    parser.add_argument(
        "--export_only",
        action="store_true",
        help="Only export to ONNX, don't run inference"
    )

    args = parser.parse_args()

    # Determine mode
    if args.export_only or (args.config and args.checkpoint):
        # Export model
        if not args.config or not args.checkpoint:
            parser.error("--config and --checkpoint are required for export")

        config_path = Path(args.config)
        checkpoint_path = Path(args.checkpoint)

        # Determine ONNX output path
        if args.onnx_output:
            onnx_output_path = Path(args.onnx_output)
        else:
            onnx_output_path = checkpoint_path.parent / "model.onnx"

        export_model_to_onnx(
            config_path,
            checkpoint_path,
            onnx_output_path,
            input_shape=tuple(args.input_shape),
            use_gpu=args.use_gpu,
        )

        # Update onnx_model for inference
        if not args.export_only:
            args.onnx_model = str(onnx_output_path)

    # Run inference if requested
    if not args.export_only:
        if not args.onnx_model:
            parser.error("--onnx_model is required for inference")
        if not args.image_dir:
            parser.error("--image_dir is required for inference")

        run_inference(
            onnx_model_path=Path(args.onnx_model),
            image_dir=Path(args.image_dir),
            output_dir=Path(args.output_dir),
            use_gpu=args.use_gpu,
            apply_postprocessing=not args.no_postprocessing,
            min_component_size=args.min_component_size,
        )


if __name__ == "__main__":
    main()
