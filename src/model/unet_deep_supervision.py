"""
U-Net with Deep Supervision.

Extends any U-Net architecture by adding auxiliary segmentation heads
at intermediate decoder stages for improved gradient flow and multi-scale learning.

Compatible with: NASDiscoveredUNet, SEUNet, GELANUNet, ChannelDepthUNet
"""
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F


class UNetDeepSupervisionModel(nn.Module):
    """
    U-Net with deep supervision auxiliary heads.

    This model wraps any U-Net architecture and adds auxiliary segmentation heads
    at specified decoder stages. During training, it returns multiple outputs for
    multi-scale supervision. During validation/inference, it returns only the main output.

    Training mode: Returns [main_output, aux_output_1, aux_output_2, ...]
    Eval mode: Returns main_output only

    Checkpoint Compatibility:
    - Can load checkpoints without aux heads (from standard U-Net training)
    - Can load checkpoints with aux heads (from previous deep supervision training)
    - Aux heads are randomly initialized if missing in checkpoint
    """

    def __init__(
        self,
        base_model: nn.Module,
        num_classes: int,
        decoder_channels: list[int],
        decoder_stage_names: list[str] | None = None,
    ) -> None:
        """
        Args:
            base_model: Base U-Net model (e.g., NASDiscoveredUNet)
            num_classes: Number of segmentation classes
            decoder_channels: List of channel counts at each decoder stage to supervise
                Example: [128, 64] for fusion_1 (128 ch) and fusion_2 (64 ch)
            decoder_stage_names: Names of decoder stages (for logging/debugging)
                Example: ['fusion_1', 'fusion_2']
        """
        super().__init__()

        self.base_model = base_model
        self.num_classes = num_classes
        self.decoder_channels = decoder_channels
        self.decoder_stage_names = decoder_stage_names or [f'stage_{i}' for i in range(len(decoder_channels))]
        self.num_aux_heads = len(decoder_channels)

        # Create auxiliary segmentation heads (1x1x1 convolution)
        self.aux_heads = nn.ModuleList([
            nn.Conv3d(channels, num_classes, kernel_size=1, bias=True)
            for channels in decoder_channels
        ])

        # Storage for intermediate features (populated by forward hooks)
        self._intermediate_features = []

    def _register_forward_hooks(self) -> list[Any]:
        """
        Register forward hooks to capture intermediate decoder features.

        Supports two model architecture patterns:
        1. Named attributes: NASDiscoveredUNet (fusion_1, fusion_2, ...)
        2. ModuleList: ChannelDepthUNet, SEUNet, GELANUNet (fusion_stages[0], fusion_stages[1], ...)

        Returns:
            List of hook handles (can be removed later if needed)
        """
        hooks = []

        # Strategy 1: Try named attributes (e.g., fusion_1, fusion_2)
        for stage_name in self.decoder_stage_names:
            if hasattr(self.base_model, stage_name):
                # Use closure to capture output correctly
                def make_hook():
                    def hook_fn(module, input, output):
                        self._intermediate_features.append(output)
                    return hook_fn

                module = getattr(self.base_model, stage_name)
                handle = module.register_forward_hook(make_hook())
                hooks.append(handle)

        # Strategy 2: If no hooks registered, try ModuleList (fusion_stages)
        if not hooks and hasattr(self.base_model, 'fusion_stages'):
            fusion_stages = self.base_model.fusion_stages

            # Match decoder_channels to fusion_stages by output channels
            # decoder_channels specifies which stages to supervise (by their output channels)
            # Example: decoder_channels=[128, 64] means supervise stages with 128 and 64 output channels
            for target_channels in self.decoder_channels:
                stage_found = False
                for idx, stage in enumerate(fusion_stages):
                    # Check if this stage has the target output channels
                    if hasattr(stage, 'out_ch') and stage.out_ch == target_channels:
                        # Use closure to capture output correctly
                        def make_hook():
                            def hook_fn(module, input, output):
                                self._intermediate_features.append(output)
                            return hook_fn

                        handle = stage.register_forward_hook(make_hook())
                        hooks.append(handle)
                        stage_found = True
                        break

                if not stage_found:
                    import warnings
                    warnings.warn(
                        f"Could not find fusion stage with {target_channels} output channels. "
                        f"Available stages: {[(i, getattr(s, 'out_ch', '?')) for i, s in enumerate(fusion_stages)]}"
                    )

        # Verification: Ensure we registered the expected number of hooks
        if len(hooks) != len(self.decoder_channels):
            import warnings
            warnings.warn(
                f"\n⚠️  Deep Supervision Warning:\n"
                f"   Expected {len(self.decoder_channels)} hooks but registered {len(hooks)}.\n"
                f"   Decoder stage names: {self.decoder_stage_names}\n"
                f"   Model type: {self.base_model.__class__.__name__}\n"
                f"   Available attributes: fusion_1={hasattr(self.base_model, 'fusion_1')}, "
                f"fusion_stages={hasattr(self.base_model, 'fusion_stages')}\n"
                f"   Deep supervision may not work correctly!"
            )

        return hooks

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        """
        Forward pass with optional deep supervision.

        Args:
            x: Input tensor (B, C, D, H, W)

        Returns:
            Training mode: List of [main_output, aux_output_1, aux_output_2, ...]
            Eval mode: main_output only (single tensor)

            All outputs have shape (B, num_classes, D, H, W) at input spatial resolution.
        """
        input_spatial = x.shape[2:]

        # Clear previous features
        self._intermediate_features.clear()

        # Register hooks to capture intermediate features
        hooks = self._register_forward_hooks()

        try:
            # Forward through base model
            main_output = self.base_model(x)

            # Ensure main output matches input size
            if main_output.shape[2:] != input_spatial:
                main_output = F.interpolate(
                    main_output,
                    size=input_spatial,
                    mode='trilinear',
                    align_corners=False
                )

            # Return only main output during inference/validation
            if not self.training:
                return main_output

            # During training, compute auxiliary outputs
            outputs = [main_output]

            # Apply auxiliary heads to captured intermediate features
            # Match features to aux heads by channel dimension (features may be in different order)
            for i, (feature, aux_head, expected_channels) in enumerate(zip(
                self._intermediate_features, self.aux_heads, self.decoder_channels
            )):
                # Verify channel match (safety check)
                actual_channels = feature.shape[1]
                if actual_channels != expected_channels:
                    # Try to find the correct feature by channel size
                    matching_feature = None
                    for feat in self._intermediate_features:
                        if feat.shape[1] == expected_channels:
                            matching_feature = feat
                            break

                    if matching_feature is not None:
                        feature = matching_feature
                    else:
                        raise RuntimeError(
                            f"Auxiliary head {i} expects {expected_channels} channels, "
                            f"but no intermediate feature has {expected_channels} channels. "
                            f"Available features: {[f.shape[1] for f in self._intermediate_features]}"
                        )

                # Apply 1x1x1 conv to get segmentation map
                aux_output = aux_head(feature)

                # Upsample to match input spatial size
                if aux_output.shape[2:] != input_spatial:
                    aux_output = F.interpolate(
                        aux_output,
                        size=input_spatial,
                        mode='trilinear',
                        align_corners=False
                    )

                outputs.append(aux_output)

            return outputs

        finally:
            # Remove hooks to avoid memory leaks
            for handle in hooks:
                handle.remove()

    def load_checkpoint(
        self,
        checkpoint_path: str,
        strict: bool = False,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """
        Load model checkpoint with smart handling of auxiliary heads.

        Can load:
        1. Checkpoint without aux heads (from standard U-Net) → aux heads randomly initialized
        2. Checkpoint with aux heads (from deep supervision) → all weights loaded

        Args:
            checkpoint_path: Path to .pth checkpoint file
            strict: If True, requires exact key match (usually False for compatibility)
            verbose: Print loading information

        Returns:
            Checkpoint metadata (epoch, best_metric, etc.)
        """
        if verbose:
            print(f"\n{'='*100}")
            print(f"Loading checkpoint for Deep Supervision U-Net")
            print(f"Path: {checkpoint_path}")
            print(f"{'='*100}")

        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Extract state dict
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # Separate base model weights and aux head weights
        base_model_dict = {}
        aux_head_dict = {}

        for key, value in state_dict.items():
            if key.startswith('aux_heads.'):
                aux_head_dict[key] = value
            elif key.startswith('base_model.'):
                # Remove 'base_model.' prefix
                new_key = key[len('base_model.'):]
                base_model_dict[new_key] = value
            else:
                # Assume it's a base model weight
                base_model_dict[key] = value

        # Load base model weights
        missing_base, unexpected_base = self.base_model.load_state_dict(base_model_dict, strict=False)

        # Load aux head weights if available
        if aux_head_dict:
            missing_aux, unexpected_aux = self.aux_heads.load_state_dict(
                {k.replace('aux_heads.', ''): v for k, v in aux_head_dict.items()},
                strict=False
            )
        else:
            missing_aux = list(self.aux_heads.state_dict().keys())
            unexpected_aux = []

        if verbose:
            base_params = sum(p.numel() for p in self.base_model.parameters())
            aux_params = sum(p.numel() for p in self.aux_heads.parameters())

            print(f"\n✓ Checkpoint loaded successfully")
            print(f"\nBase Model:")
            print(f"  Parameters: {base_params:,}")
            print(f"  Loaded keys: {len(base_model_dict)}")

            if missing_base:
                print(f"  ⚠️  Missing keys: {len(missing_base)}")
                if len(missing_base) <= 5:
                    for key in missing_base:
                        print(f"      - {key}")
                else:
                    for key in missing_base[:5]:
                        print(f"      - {key}")
                    print(f"      ... and {len(missing_base) - 5} more")

            print(f"\nAuxiliary Heads:")
            print(f"  Parameters: {aux_params:,} ({aux_params/(base_params+aux_params)*100:.2f}% of total)")
            print(f"  Number of heads: {len(self.aux_heads)}")

            if aux_head_dict:
                print(f"  ✓ Loaded from checkpoint ({len(aux_head_dict)} keys)")
            else:
                print(f"  📌 Randomly initialized (no aux heads in checkpoint)")
                print(f"     This is expected when loading from standard U-Net checkpoint")

            # Print metadata
            if isinstance(checkpoint, dict):
                print(f"\nCheckpoint Metadata:")
                if 'epoch' in checkpoint:
                    print(f"  Epoch: {checkpoint['epoch']}")
                if 'best_metric' in checkpoint:
                    print(f"  Best metric: {checkpoint.get('best_metric', 'N/A')}")
                if 'best_epoch' in checkpoint:
                    print(f"  Best epoch: {checkpoint.get('best_epoch', 'N/A')}")

            print(f"\n{'='*100}\n")

        return checkpoint

    def get_aux_loss_info(self) -> dict[str, Any]:
        """Get information about auxiliary heads for logging."""
        return {
            'num_aux_heads': self.num_aux_heads,
            'decoder_stages': self.decoder_stage_names,
            'decoder_channels': self.decoder_channels,
            'total_aux_params': sum(p.numel() for p in self.aux_heads.parameters()),
        }

    def summary(self, verbose: bool = True) -> dict[str, Any]:
        """Print model summary."""
        base_params = sum(p.numel() for p in self.base_model.parameters())
        aux_params = sum(p.numel() for p in self.aux_heads.parameters())
        total_params = base_params + aux_params

        info = {
            'total_params': total_params,
            'base_model_params': base_params,
            'aux_head_params': aux_params,
            'num_aux_heads': self.num_aux_heads,
            'decoder_channels': self.decoder_channels,
        }

        if verbose:
            print("=" * 100)
            print(f"{'U-Net with Deep Supervision':^100}")
            print("=" * 100)
            print(f"\nBase Model: {self.base_model.__class__.__name__}")
            print(f"\nDeep Supervision Configuration:")
            print(f"  Number of auxiliary heads: {self.num_aux_heads}")
            print(f"  Decoder stages:")
            for i, (name, channels) in enumerate(zip(self.decoder_stage_names, self.decoder_channels)):
                print(f"    {i+1}. {name}: {channels} → {self.num_classes} channels")

            print(f"\nTraining mode: Returns {self.num_aux_heads + 1} outputs (list)")
            print(f"  - Main output (full resolution)")
            for i in range(self.num_aux_heads):
                print(f"  - Auxiliary output {i+1} (from {self.decoder_stage_names[i]})")

            print(f"\nValidation/Inference mode: Returns main output only (single tensor)")

            print("\n" + "=" * 100)
            print(f"Parameters:")
            print(f"  Base model:      {base_params:>12,} ({base_params/total_params*100:>5.2f}%)")
            print(f"  Auxiliary heads: {aux_params:>12,} ({aux_params/total_params*100:>5.2f}%)")
            print(f"  Total:           {total_params:>12,}")
            print("=" * 100)

        return info


def create_deep_supervision_model(
    model_type: str,
    in_channels: int,
    num_classes: int,
    encoder_channels: list[int],
    norm_type: str,
    decoder_channels: list[int],
    decoder_stage_names: list[str] | None = None,
    checkpoint_path: str | None = None,
    verbose: bool = True,
) -> UNetDeepSupervisionModel:
    """
    Factory function to create a deep supervision U-Net model.

    Args:
        model_type: Type of base U-Net ('nas_discovered', 'se', 'gelan', 'channel_depth')
        in_channels: Number of input channels
        num_classes: Number of output classes
        encoder_channels: Encoder channel progression
        norm_type: Normalization type ('batch' or 'instance')
        decoder_channels: Channels at decoder stages for aux heads
        decoder_stage_names: Names of decoder stages
        checkpoint_path: Path to pretrained checkpoint (optional)
        verbose: Print creation info

    Returns:
        UNetDeepSupervisionModel instance
    """
    from model.nas_discovered_unet import NASDiscoveredUNet
    from model.se_unet import SEUNet
    from model.gelan_unet import GELANUNet
    from model.channel_depth_unet import ChannelDepthUNet

    if verbose:
        print(f"\n{'='*100}")
        print(f"Creating Deep Supervision U-Net")
        print(f"{'='*100}")
        print(f"Base model type: {model_type.upper()}")
        print(f"Auxiliary heads at: {decoder_stage_names or decoder_channels}")

    # Create base model
    model_kwargs = {
        'in_channels': in_channels,
        'num_classes': num_classes,
        'encoder_channels': tuple(encoder_channels),
        'norm_type': norm_type,
    }

    if model_type == 'nas_discovered':
        base_model = NASDiscoveredUNet(**model_kwargs)
    elif model_type == 'se':
        base_model = SEUNet(**model_kwargs)
    elif model_type == 'gelan':
        base_model = GELANUNet(**model_kwargs)
    elif model_type == 'channel_depth':
        base_model = ChannelDepthUNet(**model_kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    # Wrap with deep supervision
    ds_model = UNetDeepSupervisionModel(
        base_model=base_model,
        num_classes=num_classes,
        decoder_channels=decoder_channels,
        decoder_stage_names=decoder_stage_names,
    )

    # Load checkpoint if provided
    if checkpoint_path:
        ds_model.load_checkpoint(checkpoint_path, verbose=verbose)

    if verbose:
        ds_model.summary(verbose=True)

    return ds_model
