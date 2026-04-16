#!/usr/bin/env python
"""Quick test for configurable NAS-Discovered models"""

import sys
from pathlib import Path

# Add src to path
src_dir = Path(__file__).parent / "src"
sys.path.insert(0, str(src_dir))

import torch
from model.nas_discovered_unet import NASDiscoveredUNet
from model.nas_discovered_unet_with_res import NASDiscoveredUNetWithRes

def test_nas_discovered_4_stages():
    """Test base 4-stage configuration"""
    print("\n" + "=" * 80)
    print("Test 1: NASDiscoveredUNet with 4 stages (base)")
    print("=" * 80)

    model = NASDiscoveredUNet(
        in_channels=1,
        num_classes=2,
        encoder_channels=(64, 128, 256, 512),
        norm_type="batch"
    )

    x = torch.randn(1, 1, 32, 64, 64)
    out = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected: (1, 2, 32, 64, 64)")
    assert out.shape == (1, 2, 32, 64, 64), f"Shape mismatch: {out.shape}"
    print("✓ Test passed!")

    model.summary()
    return True


def test_nas_discovered_5_stages():
    """Test 5-stage configuration"""
    print("\n" + "=" * 80)
    print("Test 2: NASDiscoveredUNet with 5 stages")
    print("=" * 80)

    model = NASDiscoveredUNet(
        in_channels=1,
        num_classes=2,
        encoder_channels=(64, 128, 256, 320, 512),
        norm_type="batch"
    )

    x = torch.randn(1, 1, 32, 64, 64)
    out = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected: (1, 2, 32, 64, 64)")
    assert out.shape == (1, 2, 32, 64, 64), f"Shape mismatch: {out.shape}"
    print("✓ Test passed!")

    model.summary()
    return True


def test_nas_discovered_6_stages():
    """Test 6-stage configuration"""
    print("\n" + "=" * 80)
    print("Test 3: NASDiscoveredUNet with 6 stages")
    print("=" * 80)

    model = NASDiscoveredUNet(
        in_channels=1,
        num_classes=2,
        encoder_channels=(32, 64, 128, 256, 320, 512),
        norm_type="batch"
    )

    x = torch.randn(1, 1, 32, 64, 64)
    out = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected: (1, 2, 32, 64, 64)")
    assert out.shape == (1, 2, 32, 64, 64), f"Shape mismatch: {out.shape}"
    print("✓ Test passed!")

    model.summary()
    return True


def test_nas_discovered_with_res_4_stages():
    """Test base 4-stage WithRes configuration"""
    print("\n" + "=" * 80)
    print("Test 4: NASDiscoveredUNetWithRes with 4 stages (base)")
    print("=" * 80)

    model = NASDiscoveredUNetWithRes(
        in_channels=1,
        num_classes=2,
        encoder_channels=(64, 128, 256, 512),
        num_res_blocks=2,
        norm_type="batch"
    )

    x = torch.randn(1, 1, 32, 64, 64)
    out = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected: (1, 2, 32, 64, 64)")
    assert out.shape == (1, 2, 32, 64, 64), f"Shape mismatch: {out.shape}"
    print("✓ Test passed!")

    model.summary()
    return True


def test_nas_discovered_with_res_6_stages():
    """Test 6-stage WithRes configuration (user's failing case)"""
    print("\n" + "=" * 80)
    print("Test 5: NASDiscoveredUNetWithRes with 6 stages (user's case)")
    print("=" * 80)

    model = NASDiscoveredUNetWithRes(
        in_channels=1,
        num_classes=2,
        encoder_channels=(32, 64, 128, 256, 320, 512),  # 6 stages - was failing before
        num_res_blocks=2,
        norm_type="batch"
    )

    x = torch.randn(1, 1, 32, 64, 64)
    out = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Expected: (1, 2, 32, 64, 64)")
    assert out.shape == (1, 2, 32, 64, 64), f"Shape mismatch: {out.shape}"
    print("✓ Test passed!")

    model.summary()
    return True


if __name__ == "__main__":
    print("\n" + "=" * 80)
    print(" TESTING CONFIGURABLE NAS-DISCOVERED ARCHITECTURES")
    print("=" * 80)

    try:
        # Test NASDiscoveredUNet (V1, no residual blocks)
        test_nas_discovered_4_stages()
        test_nas_discovered_5_stages()
        test_nas_discovered_6_stages()

        # Test NASDiscoveredUNetWithRes (V2, with residual blocks)
        test_nas_discovered_with_res_4_stages()
        test_nas_discovered_with_res_6_stages()

        print("\n" + "=" * 80)
        print(" ✓ ALL TESTS PASSED!")
        print("=" * 80)
        print("\nConfigurable NAS-Discovered architecture is working correctly:")
        print("  - Base 4-stage: All NAS-discovered operations")
        print("  - Extended 5-stage: First 3 + 1 extra + bottleneck")
        print("  - Extended 6-stage: First 3 + 2 extra + bottleneck")
        print("\nExtra stages use:")
        print("  - Encoder: GELAN blocks")
        print("  - Decoder: SE blocks")
        print("=" * 80 + "\n")

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
