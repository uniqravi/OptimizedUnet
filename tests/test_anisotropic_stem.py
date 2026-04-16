import pytest
import torch

from model.nas.nas_super_unet import NasSearchSuperUnet3D, Shape5D


@pytest.mark.parametrize(
    "input_shape",
    [
        (1, 1, 64, 128, 128),   # Patch training: (64, 128, 128)
        (1, 1, 125, 448, 448),  # Full volume: (125, 448, 448)
    ],
)
def test_anisotropic_stem_shape_propagation(input_shape: Shape5D) -> None:
    """
    Test that anisotropic stem correctly handles MRI spacing (Z, Y, X) = (2.0, 1.0, 1.0) mm.

    Key points:
    - MRI spacing follows (Z, Y, X) order, matching volume_shape (D, H, W)
    - Depth/Z = 2mm (COARSE), Height/Y = 1mm (FINE), Width/X = 1mm (FINE)
    - Stem uses stride=(1,2,2) to equalize spacing: (2,1,1) → (2,2,2) mm
    - All encoder stages use isotropic stride=(2,2,2)
    - Final upsample restores original H,W dimensions
    - Output shape should match input shape exactly
    """
    torch.manual_seed(0)
    model = NasSearchSuperUnet3D(num_classes=2)

    x = torch.randn(input_shape, dtype=torch.float32)
    logits = model(x, tau=0.75)

    _, _, depth, height, width = input_shape

    # Output should match input dimensions exactly
    assert logits.shape == (input_shape[0], 2, depth, height, width), \
        f"Expected output shape {(input_shape[0], 2, depth, height, width)}, got {logits.shape}"

    # Verify FLOPs calculation works
    flops = model.expected_flops(input_shape)
    assert flops.ndim == 0
    assert flops.item() > 0

    # Verify shape tracing
    trace = model.trace_feature_shapes(input_shape)

    # Stem should downsample H,W by 2x (keep D unchanged)
    stem_shape = trace["stem"]
    assert stem_shape[2] == depth, f"Stem should preserve depth: expected {depth}, got {stem_shape[2]}"
    assert stem_shape[3] == height // 2, f"Stem should halve height: expected {height//2}, got {stem_shape[3]}"
    assert stem_shape[4] == width // 2, f"Stem should halve width: expected {width//2}, got {stem_shape[4]}"

    # Final output should match input dimensions
    logit_shape = trace["logits"]
    assert logit_shape == (input_shape[0], 2, depth, height, width), \
        f"Final output shape mismatch: expected {(input_shape[0], 2, depth, height, width)}, got {logit_shape}"

    print(f"\n✅ Test passed for input shape {input_shape}")
    print(f"   Stem output: {stem_shape}")
    print(f"   Final output: {logit_shape}")
    print(f"   FLOPs: {flops.item():.2e}")


def test_anisotropic_stem_spacing_equalization():
    """
    Verify that after the stem, the feature map has approximately equal spacing.

    Original spacing (Z, Y, X): (2.0, 1.0, 1.0) mm → Z is 2x coarser
    After stem stride=(D, H, W)=(1, 2, 2):
    - Z/D: 2.0 mm (unchanged - preserve coarse resolution)
    - Y/H: 1.0 * 2 = 2.0 mm (downsampled by 2)
    - X/W: 1.0 * 2 = 2.0 mm (downsampled by 2)
    Result: (2.0, 2.0, 2.0) mm → isotropic! ✅
    """
    input_shape = (1, 1, 64, 128, 128)
    model = NasSearchSuperUnet3D(num_classes=2)

    trace = model.trace_feature_shapes(input_shape)
    stem_shape = trace["stem"]

    # After stem: depth unchanged, H,W halved
    assert stem_shape[2] == 64, "Depth should be unchanged"
    assert stem_shape[3] == 64, "Height should be halved: 128 → 64"
    assert stem_shape[4] == 64, "Width should be halved: 128 → 64"

    print("\n✅ Spacing equalization test passed")
    print(f"   Input (D,H,W): (64, 128, 128) with spacing (Z,Y,X) = (2.0, 1.0, 1.0) mm")
    print(f"   After stem: {stem_shape[2:]} with effective spacing (2.0, 2.0, 2.0) mm")
    print(f"   → Now isotropic! All subsequent stages can use stride=(2,2,2)")


def test_gradient_flow_with_anisotropic_stem():
    """Test that gradients flow correctly through the anisotropic stem and final upsample."""
    input_shape = (1, 1, 64, 128, 128)
    model = NasSearchSuperUnet3D(num_classes=2)

    x = torch.randn(input_shape, dtype=torch.float32, requires_grad=True)
    logits = model(x, tau=0.75)

    # Backward pass
    loss = logits.sum()
    loss.backward()

    # Check that input has gradients
    assert x.grad is not None, "Input should have gradients"
    assert not torch.isnan(x.grad).any(), "Gradients should not contain NaN"
    assert not torch.isinf(x.grad).any(), "Gradients should not contain Inf"

    # Check stem has gradients
    stem_conv = model.stem[0]
    assert stem_conv.weight.grad is not None, "Stem conv should have gradients"

    print("\n✅ Gradient flow test passed")
    print(f"   Input grad shape: {x.grad.shape}")
    print(f"   Stem weight grad shape: {stem_conv.weight.grad.shape}")


if __name__ == "__main__":
    print("Testing anisotropic stem implementation for MRI spacing (Z,Y,X) = (2.0, 1.0, 1.0) mm\n")
    print("=" * 80)

    # Test 1: Patch training size
    test_anisotropic_stem_shape_propagation((1, 1, 64, 128, 128))

    # Test 2: Full volume size (may be slow)
    # test_anisotropic_stem_shape_propagation((1, 1, 125, 448, 448))

    # Test 3: Spacing equalization
    test_anisotropic_stem_spacing_equalization()

    # Test 4: Gradient flow
    test_gradient_flow_with_anisotropic_stem()

    print("\n" + "=" * 80)
    print("✅ All anisotropic stem tests passed!")
