"""
Generic Deep Supervision Wrapper for U-Net Models.

Adds auxiliary segmentation heads at intermediate decoder stages using forward hooks.
Works with ANY U-Net architecture without modifying the base model.

Key Features:
- Training mode: Returns [main_output, aux_output_1, aux_output_2, ...]
- Validation/Inference mode: Returns only main_output (no aux heads)
- Load pretrained weights from standard U-Net checkpoints
"""
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class DeepSupervisionUNet(nn.Module):
    """
    Generic deep supervision wrapper for any U-Net model.

    Adds auxiliary segmentation heads at intermediate decoder stages to:
    1. Improve gradient flow to deeper layers
    2. Learn multi-scale representations
    3. Prevent overfitting and improve generalization

    Usage:
        # Create base U-Net
        base_unet = NASDiscoveredUNet(in_channels=1, num_classes=2, encoder_channels=[64, 128, 256, 512])

        # Wrap with deep supervision
        ds_unet = DeepSupervisionUNet(
            base_model=base_unet,
            decoder_feature_hooks=['fusion_1', 'fusion_2'],
            decoder_channels=[128, 64],
            num_classes=2,
        )

        # Training: returns [main_output, aux1, aux2]
        ds_unet.train()
        outputs = ds_unet(x)  # List of 3 tensors

        # Validation: returns only main_output
        ds_unet.eval()
        output = ds_unet(x)  # Single tensor
    """

    def __init__(
        self,
        base_model: nn.Module,
        decoder_feature_hooks: list[str],
        decoder_channels: list[int],
        num_classes: int,
        upsample_mode: str = 'trilinear',
    ) -> None:
        """
        Args:
            base_model: The base U-Net model (e.g., NASDiscoveredUNet)
            decoder_feature_hooks: List of decoder layer names to hook for auxiliary outputs
                Example: ['fusion_1', 'fusion_2'] for NASDiscoveredUNet
            decoder_channels: Number of channels at each hooked layer
                Must match the length of decoder_feature_hooks
            num_classes: Number of segmentation classes
            upsample_mode: Interpolation mode ('trilinear' for 3D, 'bilinear' for 2D)
        """
        super().__init__()

        if len(decoder_feature_hooks) != len(decoder_channels):
            raise ValueError(
                f"decoder_feature_hooks ({len(decoder_feature_hooks)}) and "
                f"decoder_channels ({len(decoder_channels)}) must have same length"
            )

        self.base_model = base_model
        self.decoder_feature_hooks = decoder_feature_hooks
        self.decoder_channels = decoder_channels
        self.num_classes = num_classes
        self.upsample_mode = upsample_mode

        # Storage for hooked features (cleared each forward pass)
        self.hooked_features = {}

        # Create auxiliary heads (1x1x1 conv for each decoder stage)
        self.aux_heads = nn.ModuleDict()
        for i, (hook_name, channels) in enumerate(zip(decoder_feature_hooks, decoder_channels)):
            self.aux_heads[f'aux_head_{i}'] = nn.Conv3d(
                channels,
                num_classes,
                kernel_size=1,
                bias=True
            )

        # Register forward hooks on decoder layers
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward hooks to capture intermediate decoder features."""
        def get_hook(name: str) -> Callable:
            def hook(output: torch.Tensor) -> None:
                self.hooked_features[name] = output
            return hook

        # Find and hook the specified layers
        for hook_name in self.decoder_feature_hooks:
            # layer = self._get_layer_by_name(self.base_model, hook_name)
            module = dict(self.base_model.named_modules()).get(hook_name,None)
            if module is None:
                available = self._get_available_decoder_layers()
                raise ValueError(
                    f"Layer '{hook_name}' not found in base model.\n"
                    f"Available decoder layers: {available}"
                )
            module.register_forward_hook(get_hook(hook_name))

    # def _get_layer_by_name(self, module: nn.Module, name: str) -> nn.Module | None:
    #     """Get a layer by its name using dot notation (e.g., 'decoder.fusion_1')."""
    #     parts = name.split('.')
    #     current = module
    #     for part in parts:
    #         if hasattr(current, part):
    #             current = getattr(current, part)
    #         else:
    #             return None
    #     return current

    def _get_available_decoder_layers(self) -> list[str]:
        """Get names of decoder-related layers (for debugging)."""
        names = []
        for name, _ in self.base_model.named_modules():
            if any(keyword in name for keyword in ['fusion', 'decoder', 'upsample']):
                names.append(name)
        return names

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """
        Forward pass with optional deep supervision outputs.

        Args:
            x: Input tensor (B, C, D, H, W)

        Returns:
            Training mode: [main_output, aux_output_1, aux_output_2, ...]
            Eval mode: main_output only

            All outputs are upsampled to match input spatial dimensions.
        """
        input_spatial = x.shape[2:]

        # Clear previous hooked features
        self.hooked_features.clear()

        # Forward through base model
        main_output = self.base_model(x)

        # Ensure main output matches input spatial size
        if main_output.shape[2:] != input_spatial:
            main_output = F.interpolate(
                main_output,
                size=input_spatial,
                mode=self.upsample_mode,
                align_corners=False
            )

        # Return only main output during validation/inference
        if not self.training:
            return main_output

        # During training, compute auxiliary outputs
        outputs = [main_output]

        for i, hook_name in enumerate(self.decoder_feature_hooks):
            if hook_name not in self.hooked_features:
                raise RuntimeError(
                    f"Hook '{hook_name}' did not capture any features. "
                    f"Captured hooks: {list(self.hooked_features.keys())}"
                )

            # Get hooked feature
            feature = self.hooked_features[hook_name]

            # Apply auxiliary head (1x1x1 conv)
            aux_output = self.aux_heads[f'aux_head_{i}'](feature)

            # Upsample to match input spatial dimensions
            if aux_output.shape[2:] != input_spatial:
                aux_output = F.interpolate(
                    aux_output,
                    size=input_spatial,
                    mode=self.upsample_mode,
                    align_corners=False
                )

            outputs.append(aux_output)

        return outputs

    def load_pretrained_weights(
        self,
        checkpoint_path: str,
        strict: bool = False,
        verbose: bool = True
    ) -> None:
        """
        Load weights from a pretrained base model checkpoint.

        The auxiliary heads are randomly initialized (new components).

        Args:
            checkpoint_path: Path to checkpoint file (.pth)
            strict: If True, require exact match (should be False for deep supervision)
            verbose: Print loading information
        """
        if verbose:
            print(f"\n{'='*100}")
            print(f"Loading pretrained weights into deep supervision model")
            print(f"Checkpoint: {checkpoint_path}")
            print(f"{'='*100}")

        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Extract model state dict (handle different checkpoint formats)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # Add 'base_model.' prefix to all keys
        prefixed_state_dict = {}
        for key, value in state_dict.items():
            prefixed_state_dict[f'base_model.{key}'] = value

        # Load weights (aux heads will be randomly initialized)
        missing_keys, unexpected_keys = self.load_state_dict(prefixed_state_dict, strict=False)

        if verbose:
            # Filter out expected missing keys (aux heads)
            expected_missing = [k for k in missing_keys if k.startswith('aux_heads.')]
            unexpected_missing = [k for k in missing_keys if not k.startswith('aux_heads.')]

            base_model_params = sum(p.numel() for p in self.base_model.parameters())
            aux_params = sum(p.numel() for p in self.aux_heads.parameters())

            print(f"\n✓ Successfully loaded pretrained weights")
            print(f"  Base model parameters: {base_model_params:,}")
            print(f"  Auxiliary head parameters: {aux_params:,} ({aux_params/(base_model_params+aux_params)*100:.2f}%)")
            print(f"  Loaded layers: {len(state_dict)}")

            if unexpected_missing:
                print(f"\n⚠️  Warning: Unexpected missing keys ({len(unexpected_missing)}):")
                for key in unexpected_missing[:10]:
                    print(f"    - {key}")
                if len(unexpected_missing) > 10:
                    print(f"    ... and {len(unexpected_missing) - 10} more")

            if unexpected_keys:
                print(f"\n⚠️  Warning: Unexpected keys in checkpoint ({len(unexpected_keys)}):")
                for key in unexpected_keys[:5]:
                    print(f"    - {key}")
                if len(unexpected_keys) > 5:
                    print(f"    ... and {len(unexpected_keys) - 5} more")

            if expected_missing:
                print(f"\n📌 Randomly initialized (new auxiliary heads):")
                aux_head_names = set()
                for key in expected_missing:
                    if 'aux_heads.' in key:
                        head_name = '.'.join(key.split('.')[:2])  # e.g., 'aux_heads.aux_head_0'
                        aux_head_names.add(head_name)
                for head_name in sorted(aux_head_names):
                    print(f"    - {head_name}")

            # Print checkpoint metadata
            if 'epoch' in checkpoint:
                print(f"\nCheckpoint metadata:")
                print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
                if 'best_metric' in checkpoint:
                    print(f"  Best metric: {checkpoint['best_metric']:.4f}")
                if 'best_epoch' in checkpoint:
                    print(f"  Best epoch: {checkpoint['best_epoch']}")

            print(f"\n{'='*100}\n")

    def summary(self, verbose: bool = True) -> dict[str, Any]:
        """Print model summary including deep supervision configuration."""
        base_params = sum(p.numel() for p in self.base_model.parameters())
        aux_params = sum(p.numel() for p in self.aux_heads.parameters())
        total_params = base_params + aux_params

        info = {
            'total_params': total_params,
            'base_model_params': base_params,
            'aux_head_params': aux_params,
            'num_aux_heads': len(self.aux_heads),
            'decoder_hooks': self.decoder_feature_hooks,
        }

        if verbose:
            print("=" * 100)
            print(f"{'Deep Supervision U-Net (Generic Wrapper)':^100}")
            print("=" * 100)
            print(f"\nBase Model: {self.base_model.__class__.__name__}")
            print(f"\nDeep Supervision Configuration:")
            print(f"  Number of auxiliary heads: {len(self.aux_heads)}")
            print(f"  Hooked decoder layers:")
            for i, (hook_name, channels) in enumerate(zip(self.decoder_feature_hooks, self.decoder_channels)):
                print(f"    {i+1}. '{hook_name}': {channels} → {self.num_classes} channels")
            print(f"\nTraining mode: Returns {len(self.aux_heads) + 1} outputs (list)")
            print(f"  - Main output (full resolution)")
            for i in range(len(self.aux_heads)):
                print(f"  - Auxiliary output {i+1} (upsampled to full resolution)")
            print(f"\nValidation/Inference mode: Returns only main output (single tensor)")
            print("\n" + "=" * 100)
            print(f"Total params: {total_params:,}")
            print(f"  Base model: {base_params:,} ({base_params/total_params*100:.2f}%)")
            print(f"  Auxiliary heads: {aux_params:,} ({aux_params/total_params*100:.2f}%)")
            print("=" * 100)

        return info
