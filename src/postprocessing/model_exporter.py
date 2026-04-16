"""
Model Exporter: Convert PyTorch models to ONNX format for optimized inference.

Supports all U-Net variants with proper shape handling and verification.
"""

import torch
import torch.onnx
from pathlib import Path
from typing import Tuple, Optional
import numpy as np


class ModelExporter:
    """Export PyTorch models to ONNX format for optimized inference."""

    @staticmethod
    def export_to_onnx(
        model: torch.nn.Module,
        onnx_path: Path | str,
        input_shape: Tuple[int, int, int, int, int] = (1, 1, 64, 128, 128),
        opset_version: int = 17,
        simplify: bool = True,
        verify: bool = True,
        dynamic_axes: bool = False,
    ) -> None:
        """
        Export PyTorch model to ONNX format.

        Args:
            model: PyTorch model to export
            onnx_path: Path to save ONNX model
            input_shape: Input tensor shape (B, C, D, H, W)
            opset_version: ONNX opset version (default: 17 for compatibility)
            simplify: Whether to simplify ONNX graph (requires onnx-simplifier)
            verify: Whether to verify ONNX model after export
            dynamic_axes: Whether to use dynamic axes for batch/spatial dims

        Example:
            >>> model = SEUNet(in_channels=1, num_classes=2, ...)
            >>> ModelExporter.export_to_onnx(
            ...     model,
            ...     "model.onnx",
            ...     input_shape=(1, 1, 64, 128, 128)
            ... )
        """
        onnx_path = Path(onnx_path)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*80}")
        print(f" Exporting Model to ONNX")
        print(f"{'='*80}")
        print(f"  Model: {model.__class__.__name__}")
        print(f"  Input shape: {input_shape}")
        print(f"  Output path: {onnx_path}")
        print(f"  ONNX opset: {opset_version}")
        print(f"  Simplify: {simplify}")
        print(f"  Dynamic axes: {dynamic_axes}")

        # Set model to evaluation mode
        model.eval()

        # Create dummy input
        dummy_input = torch.randn(*input_shape, requires_grad=False)

        # Move to same device as model
        device = next(model.parameters()).device
        dummy_input = dummy_input.to(device)

        # Define dynamic axes if requested
        dynamic_axes_dict = None
        if dynamic_axes:
            dynamic_axes_dict = {
                'input': {0: 'batch', 2: 'depth', 3: 'height', 4: 'width'},
                'output': {0: 'batch', 2: 'depth', 3: 'height', 4: 'width'}
            }

        # Export to ONNX
        print(f"\n  Exporting to ONNX...")
        with torch.no_grad():
            torch.onnx.export(
                model,
                dummy_input,
                str(onnx_path),
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,  # Optimize constant folding
                input_names=['input'],
                output_names=['output'],
                dynamic_axes=dynamic_axes_dict,
                verbose=False,
            )

        print(f"  ✓ ONNX model saved: {onnx_path}")
        print(f"  Model size: {onnx_path.stat().st_size / (1024**2):.2f} MB")

        # Simplify ONNX graph
        if simplify:
            try:
                import onnxsim
                import onnx

                print(f"\n  Simplifying ONNX graph...")
                onnx_model = onnx.load(str(onnx_path))
                simplified_model, check = onnxsim.simplify(
                    onnx_model,
                    check_n=3,  # Verify with 3 random inputs
                )

                if check:
                    onnx.save(simplified_model, str(onnx_path))
                    print(f"  ✓ ONNX graph simplified")
                    print(f"  Simplified size: {onnx_path.stat().st_size / (1024**2):.2f} MB")
                else:
                    print(f"  ⚠ Simplification failed, using original model")

            except ImportError:
                print(f"  ⚠ onnx-simplifier not installed, skipping simplification")
                print(f"    Install with: pip install onnx-simplifier")

        # Verify ONNX model
        if verify:
            print(f"\n  Verifying ONNX model...")
            ModelExporter.verify_onnx_model(model, onnx_path, dummy_input)

        print(f"\n{'='*80}")
        print(f" ✓ Export Complete!")
        print(f"{'='*80}\n")

    @staticmethod
    def verify_onnx_model(
        pytorch_model: torch.nn.Module,
        onnx_path: Path | str,
        test_input: torch.Tensor,
        rtol: float = 1e-3,
        atol: float = 1e-5,
    ) -> bool:
        """
        Verify ONNX model produces same output as PyTorch model.

        Args:
            pytorch_model: Original PyTorch model
            onnx_path: Path to ONNX model
            test_input: Test input tensor
            rtol: Relative tolerance for comparison
            atol: Absolute tolerance for comparison

        Returns:
            True if verification passed

        Raises:
            RuntimeError: If verification fails
        """
        try:
            import onnxruntime as ort
        except ImportError:
            print(f"  ⚠ onnxruntime not installed, skipping verification")
            print(f"    Install with: pip install onnxruntime")
            return False

        # Get PyTorch output
        pytorch_model.eval()
        with torch.no_grad():
            pytorch_output = pytorch_model(test_input)

        # Get ONNX output
        ort_session = ort.InferenceSession(
            str(onnx_path),
            providers=['CPUExecutionProvider']
        )

        onnx_input = test_input.cpu().numpy()
        onnx_output = ort_session.run(
            None,
            {'input': onnx_input}
        )[0]

        # Compare outputs
        pytorch_output_np = pytorch_output.cpu().numpy()
        max_diff = np.abs(pytorch_output_np - onnx_output).max()
        mean_diff = np.abs(pytorch_output_np - onnx_output).mean()

        print(f"    PyTorch output shape: {pytorch_output_np.shape}")
        print(f"    ONNX output shape: {onnx_output.shape}")
        print(f"    Max difference: {max_diff:.6f}")
        print(f"    Mean difference: {mean_diff:.6f}")

        if np.allclose(pytorch_output_np, onnx_output, rtol=rtol, atol=atol):
            print(f"  ✓ Verification passed! ONNX model matches PyTorch model.")
            return True
        else:
            raise RuntimeError(
                f"Verification failed! ONNX output differs from PyTorch output.\n"
                f"Max diff: {max_diff}, Mean diff: {mean_diff}\n"
                f"Tolerance: rtol={rtol}, atol={atol}"
            )

    @staticmethod
    def load_pytorch_checkpoint(
        checkpoint_path: Path | str,
        config,
        device: str = "cpu",
    ) -> torch.nn.Module:
        """
        Load PyTorch model from checkpoint.

        Args:
            checkpoint_path: Path to checkpoint (.pth file)
            config: Training configuration (UNetTrainingConfig)
            device: Device to load model on

        Returns:
            Loaded PyTorch model in eval mode

        Example:
            >>> from training.unet_training.config import UNetTrainingConfig
            >>> config = UNetTrainingConfig.load_yaml("config.yaml")
            >>> model = ModelExporter.load_pytorch_checkpoint(
            ...     "experiments/organ/best.pth",
            ...     config,
            ...     device="cuda"
            ... )
        """
        from model.se_unet import SEUNet
        from model.gelan_unet import GELANUNet
        from model.channel_depth_unet import ChannelDepthUNet
        from model.nas_discovered_unet import NASDiscoveredUNet
        from model.se_unet_with_res import SEUNetWithRes
        from model.gelan_unet_with_res import GELANUNetWithRes
        from model.channel_depth_unet_with_res import ChannelDepthUNetWithRes
        from model.nas_discovered_unet_with_res import NASDiscoveredUNetWithRes
        from model.resnet_unet import ResNetUNet

        print(f"\n{'='*80}")
        print(f" Loading PyTorch Model")
        print(f"{'='*80}")
        print(f"  Checkpoint: {checkpoint_path}")
        print(f"  Model type: {config.model_type}")
        print(f"  Device: {device}")

        # Build model
        model_kwargs = {
            "in_channels": config.in_channels,
            "num_classes": config.num_classes,
            "encoder_channels": tuple(config.encoder_channels),
            "norm_type": config.norm_type,
        }

        # V1 models
        if config.model_type == "se":
            model = SEUNet(**model_kwargs)
        elif config.model_type == "gelan":
            model = GELANUNet(**model_kwargs)
        elif config.model_type == "channel_depth":
            model = ChannelDepthUNet(**model_kwargs)
        elif config.model_type == "nas_discovered":
            model = NASDiscoveredUNet(**model_kwargs)

        # V2 models with residual blocks
        elif config.model_type == "se_with_res":
            model = SEUNetWithRes(**model_kwargs, num_res_blocks=config.num_res_blocks)
        elif config.model_type == "gelan_with_res":
            model = GELANUNetWithRes(**model_kwargs, num_res_blocks=config.num_res_blocks)
        elif config.model_type == "channel_depth_with_res":
            model = ChannelDepthUNetWithRes(**model_kwargs, num_res_blocks=config.num_res_blocks)
        elif config.model_type == "nas_discovered_with_res":
            model = NASDiscoveredUNetWithRes(**model_kwargs, num_res_blocks=config.num_res_blocks)

        # Pure ResNet baseline
        elif config.model_type == "resnet":
            model = ResNetUNet(**model_kwargs, num_res_blocks=config.num_res_blocks)

        else:
            raise ValueError(f"Unknown model type: {config.model_type}")

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
        else:
            state_dict = checkpoint

        # Load state dict
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device)
        model.eval()

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  Model parameters: {total_params:,}")
        print(f"  ✓ Model loaded successfully")
        print(f"{'='*80}\n")

        return model
