"""
Inspect checkpoint to see layer names and structure.
"""
import torch
from pathlib import Path

checkpoint_path = "/Users/ravi/AI-work/OptimizedUnet/experiments/phase1_organ_balanced/nas_discovered_unet/nas_discovered_unet/checkpoints/best.pth"

print("="*100)
print("INSPECTING CHECKPOINT")
print("="*100)
print(f"Path: {checkpoint_path}")
print()

# Load checkpoint
checkpoint = torch.load(checkpoint_path, map_location='cpu')

print("Checkpoint keys:")
for key in checkpoint.keys():
    print(f"  - {key}")
print()

# Get model state dict
if 'model_state_dict' in checkpoint:
    state_dict = checkpoint['model_state_dict']
elif 'state_dict' in checkpoint:
    state_dict = checkpoint['state_dict']
else:
    state_dict = checkpoint

print(f"Total layers in state_dict: {len(state_dict)}")
print()

# Group layers by component
encoder_layers = []
decoder_layers = []
fusion_layers = []
upsample_layers = []
other_layers = []

for name in state_dict.keys():
    if 'encoder' in name:
        encoder_layers.append(name)
    elif 'fusion' in name:
        fusion_layers.append(name)
    elif 'upsample' in name:
        upsample_layers.append(name)
    elif 'decoder' in name:
        decoder_layers.append(name)
    else:
        other_layers.append(name)

print("="*100)
print("ENCODER LAYERS")
print("="*100)
for name in sorted(encoder_layers):
    shape = state_dict[name].shape if hasattr(state_dict[name], 'shape') else 'N/A'
    print(f"  {name:60s} {shape}")
print()

print("="*100)
print("FUSION LAYERS (Decoder feature aggregation)")
print("="*100)
for name in sorted(fusion_layers):
    shape = state_dict[name].shape if hasattr(state_dict[name], 'shape') else 'N/A'
    print(f"  {name:60s} {shape}")
print()

print("="*100)
print("UPSAMPLE LAYERS")
print("="*100)
for name in sorted(upsample_layers):
    shape = state_dict[name].shape if hasattr(state_dict[name], 'shape') else 'N/A'
    print(f"  {name:60s} {shape}")
print()

print("="*100)
print("DECODER LAYERS")
print("="*100)
for name in sorted(decoder_layers):
    shape = state_dict[name].shape if hasattr(state_dict[name], 'shape') else 'N/A'
    print(f"  {name:60s} {shape}")
print()

print("="*100)
print("OTHER LAYERS (stem, bottleneck, head)")
print("="*100)
for name in sorted(other_layers):
    shape = state_dict[name].shape if hasattr(state_dict[name], 'shape') else 'N/A'
    print(f"  {name:60s} {shape}")
print()

# Print metadata
print("="*100)
print("CHECKPOINT METADATA")
print("="*100)
if 'epoch' in checkpoint:
    print(f"Epoch: {checkpoint['epoch']}")
if 'best_dice' in checkpoint:
    print(f"Best Dice: {checkpoint['best_dice']:.4f}")
if 'val_dice' in checkpoint:
    print(f"Val Dice: {checkpoint['val_dice']:.4f}")
print()

# Identify decoder stages for deep supervision
print("="*100)
print("RECOMMENDED DECODER HOOKS FOR DEEP SUPERVISION")
print("="*100)
print("Based on the layer structure, you should hook:")
print()

# Find unique fusion layers
fusion_stages = set()
for name in fusion_layers:
    # Extract stage number (e.g., 'fusion_0', 'fusion_1', 'fusion_2')
    parts = name.split('.')
    stage = parts[0]  # e.g., 'fusion_0'
    fusion_stages.add(stage)

for stage in sorted(fusion_stages):
    # Find a weight tensor to get channel info
    for name, param in state_dict.items():
        if name.startswith(stage) and 'weight' in name and len(param.shape) >= 4:
            channels = param.shape[0]  # Output channels
            print(f"  Layer: '{stage}'")
            print(f"    Channels: {channels}")
            print(f"    Example param: {name}")
            print()
            break

print("Suggested configuration:")
print("  decoder_feature_hooks = ['fusion_1', 'fusion_2']")
print("  decoder_channels = [128, 64]  # Verify from above")
print("  aux_loss_weights = [0.3, 0.5]")
print()
