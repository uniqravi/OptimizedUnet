"""
Test deep supervision hook registration for all model architectures.

This test verifies that the fix in unet_deep_supervision.py correctly
handles both naming patterns:
1. Named attributes (nas_discovered: fusion_1, fusion_2)
2. ModuleList (channel_depth, se, gelan: fusion_stages)
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from model.unet_deep_supervision import UNetDeepSupervisionModel
from model.nas_discovered_unet import NASDiscoveredUNet
from model.se_unet import SEUNet
from model.gelan_unet import GELANUNet
from model.channel_depth_unet import ChannelDepthUNet


def test_model_architecture(model_name, base_model, decoder_channels, decoder_stage_names):
    """Test deep supervision for a specific model architecture."""
    print(f"\n{'='*80}")
    print(f" Testing: {model_name}")
    print(f"{'='*80}")

    # Create deep supervision model
    ds_model = UNetDeepSupervisionModel(
        base_model=base_model,
        num_classes=2,
        decoder_channels=decoder_channels,
        decoder_stage_names=decoder_stage_names,
    )

    # Check model structure
    print(f"\nModel Structure:")
    print(f"  Base model: {base_model.__class__.__name__}")
    print(f"  Has fusion_1: {hasattr(base_model, 'fusion_1')}")
    print(f"  Has fusion_2: {hasattr(base_model, 'fusion_2')}")
    print(f"  Has fusion_stages: {hasattr(base_model, 'fusion_stages')}")
    if hasattr(base_model, 'fusion_stages'):
        print(f"    fusion_stages length: {len(base_model.fusion_stages)}")

    # Create dummy input
    dummy_input = torch.randn(1, 1, 32, 64, 64)  # Small patch for testing
    print(f"\nTest input: {tuple(dummy_input.shape)}")

    # Test training mode (should return list with aux outputs)
    print(f"\nTesting TRAINING mode:")
    ds_model.train()

    with torch.no_grad():
        train_output = ds_model(dummy_input)

    # Verify output type and count
    if not isinstance(train_output, list):
        print(f"  ✗ FAILED: Expected list, got {type(train_output)}")
        print(f"     This means hooks were NOT registered correctly!")
        return False

    expected_outputs = len(decoder_channels) + 1  # main + aux heads
    if len(train_output) != expected_outputs:
        print(f"  ✗ FAILED: Expected {expected_outputs} outputs, got {len(train_output)}")
        print(f"     Hooks may not have captured all intermediate features!")
        return False

    print(f"  ✓ Returns list with {len(train_output)} outputs (CORRECT)")
    for i, output in enumerate(train_output):
        name = "Main" if i == 0 else f"Aux {i}"
        print(f"    {name}: {tuple(output.shape)}")

    # Test eval mode (should return single tensor)
    print(f"\nTesting EVAL mode:")
    ds_model.eval()

    with torch.no_grad():
        eval_output = ds_model(dummy_input)

    if isinstance(eval_output, list):
        print(f"  ✗ FAILED: Eval mode should return tensor, not list")
        return False

    if not isinstance(eval_output, torch.Tensor):
        print(f"  ✗ FAILED: Expected tensor, got {type(eval_output)}")
        return False

    print(f"  ✓ Returns single tensor: {tuple(eval_output.shape)} (CORRECT)")

    print(f"\n{'='*80}")
    print(f" ✓ {model_name}: PASSED")
    print(f"{'='*80}")

    return True


def main():
    """Run tests for all model architectures."""
    print("\n" + "="*80)
    print(" DEEP SUPERVISION FIX VERIFICATION")
    print("="*80)
    print("\nTesting hook registration for all U-Net architectures:")
    print("  1. NASDiscoveredUNet (named attributes: fusion_1, fusion_2)")
    print("  2. SEUNet (ModuleList: fusion_stages)")
    print("  3. GELANUNet (ModuleList: fusion_stages)")
    print("  4. ChannelDepthUNet (ModuleList: fusion_stages)")

    results = {}

    # Test 1: NAS Discovered (named attributes)
    try:
        base_model = NASDiscoveredUNet(
            in_channels=1,
            num_classes=2,
            encoder_channels=(64, 128, 256, 512),
            norm_type="batch",
        )
        results["nas_discovered"] = test_model_architecture(
            model_name="NASDiscoveredUNet",
            base_model=base_model,
            decoder_channels=[128, 64],  # fusion_1, fusion_2
            decoder_stage_names=["fusion_1", "fusion_2"],
        )
    except Exception as e:
        print(f"\n✗ NASDiscoveredUNet FAILED with error: {e}")
        results["nas_discovered"] = False

    # Test 2: SE-UNet (ModuleList)
    try:
        base_model = SEUNet(
            in_channels=1,
            num_classes=2,
            encoder_channels=(64, 128, 256, 512),
            norm_type="batch",
        )
        results["se"] = test_model_architecture(
            model_name="SEUNet",
            base_model=base_model,
            decoder_channels=[128, 64],  # fusion_stages[0], fusion_stages[1]
            decoder_stage_names=["fusion_1", "fusion_2"],  # Stage names for logging
        )
    except Exception as e:
        print(f"\n✗ SEUNet FAILED with error: {e}")
        results["se"] = False

    # Test 3: GELAN-UNet (ModuleList)
    try:
        base_model = GELANUNet(
            in_channels=1,
            num_classes=2,
            encoder_channels=(64, 128, 256, 512),
            norm_type="batch",
        )
        results["gelan"] = test_model_architecture(
            model_name="GELANUNet",
            base_model=base_model,
            decoder_channels=[128, 64],
            decoder_stage_names=["fusion_1", "fusion_2"],
        )
    except Exception as e:
        print(f"\n✗ GELANUNet FAILED with error: {e}")
        results["gelan"] = False

    # Test 4: ChannelDepth-UNet (ModuleList)
    try:
        base_model = ChannelDepthUNet(
            in_channels=1,
            num_classes=2,
            encoder_channels=(64, 128, 256, 512),
            norm_type="batch",
        )
        results["channel_depth"] = test_model_architecture(
            model_name="ChannelDepthUNet",
            base_model=base_model,
            decoder_channels=[128, 64],
            decoder_stage_names=["fusion_1", "fusion_2"],
        )
    except Exception as e:
        print(f"\n✗ ChannelDepthUNet FAILED with error: {e}")
        results["channel_depth"] = False

    # Summary
    print("\n" + "="*80)
    print(" TEST SUMMARY")
    print("="*80)

    all_passed = all(results.values())

    for model_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {model_name:20s}: {status}")

    print("="*80)

    if all_passed:
        print("\n✓ ALL TESTS PASSED!")
        print("\nThe deep supervision fix correctly handles:")
        print("  • Named attributes (fusion_1, fusion_2)")
        print("  • ModuleList (fusion_stages)")
        print("\nAll model architectures are now compatible with deep supervision!")
        return 0
    else:
        print("\n✗ SOME TESTS FAILED")
        print("\nPlease review the hook registration logic in:")
        print("  src/model/unet_deep_supervision.py:_register_forward_hooks()")
        return 1


if __name__ == "__main__":
    exit(main())
