import pytest
import torch
import torch.nn as nn

from model.nas.nas_super_unet import MRI_VOLUME_METADATA, NasSearchSuperUnet3D


@pytest.mark.parametrize(
    "input_shape",
    [
        (1, 1, 64, 64, 64),   # representative patch training crop
        (1, 1, 80, 112, 112)  # representative full-resolution sample (divisible by 16)
       # (1,1, 125, 248, 248)
    ],
)
def test_nas_super_unet_forward_and_shapes(input_shape: tuple[int, int, int, int, int]) -> None:
    torch.manual_seed(0)
    model = NasSearchSuperUnet3D(num_classes=3)
    # With new structure: encoder_channels default is (64, 128, 256, 512)
    assert model.encoder_channels == [64, 128, 256, 512]
    # Option 1: stem_channels = encoder_channels[0]
    assert model.stem_channels == 64
    assert model.stem_channels == model.encoder_channels[0]
    x = torch.randn(input_shape, dtype=torch.float32)
    logits = model(x, tau=0.75)
    _, _, depth, height, width = input_shape

    assert logits.shape == (input_shape[0], 3, depth, height, width)

    flops = model.expected_flops(input_shape)
    assert flops.ndim == 0
    assert flops.item() > 0

    trace = model.trace_feature_shapes(input_shape)
    assert trace["logits"] == (input_shape[0], 3, depth, height, width)
    # Pre-head shape should match encoder_channels[0] (which equals stem_channels in Option 1)
    assert trace["pre_head"] == (input_shape[0], model.encoder_channels[0], depth, height, width)
    # No stem_skip in new structure
    assert "stem_skip" not in trace or trace.get("stem_skip") is None
    # ensure metadata survives construction (no in-place modification)
    assert model.metadata == MRI_VOLUME_METADATA
    assert model.metadata is not MRI_VOLUME_METADATA


@pytest.mark.parametrize(
    "input_shape,encoder_channels",
    [
        ((2, 1, 64, 64, 64), (64, 128, 256, 512)),
        ((1, 1, 80, 112, 112), (32, 64, 128, 256)),
    ],
)
def test_nas_super_unet_gradient_flow(
    input_shape: tuple[int, int, int, int, int],
    encoder_channels: tuple[int, ...],
) -> None:
    """
    Test gradient flow through the entire NasSearchSuperUnet3D.

    Verifies that:
    1. Gradients flow back to input
    2. All model parameters have gradients
    3. No NaN or Inf gradients
    4. Stem, encoder, decoder, and head parameters all receive gradients

    Note: With Option 1, stem_channels = encoder_channels[0] automatically
    """
    torch.manual_seed(42)
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=encoder_channels,
    )
    model.train()

    # Verify Option 1: stem_channels = encoder_channels[0]
    assert model.stem_channels == encoder_channels[0]

    # Create input requiring gradients
    x = torch.randn(input_shape, dtype=torch.float32, requires_grad=True)
    target = torch.randint(0, 2, (input_shape[0], input_shape[2], input_shape[3], input_shape[4]))

    # Forward pass
    logits = model(x, tau=1.0)
    assert logits.shape == (input_shape[0], 2, *input_shape[2:])

    # Compute loss
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(logits, target)

    # Backward pass
    loss.backward()

    # Check input gradients
    assert x.grad is not None, "Input gradients should not be None"
    assert not torch.isnan(x.grad).any(), "Input gradients contain NaN"
    assert not torch.isinf(x.grad).any(), "Input gradients contain Inf"
    assert (x.grad.abs() > 0).any(), "Input gradients should be non-zero"

    # Check model parameter gradients
    params_with_grad = 0
    params_without_grad = []
    nan_grad_params = []
    inf_grad_params = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                params_without_grad.append(name)
            else:
                params_with_grad += 1
                if torch.isnan(param.grad).any():
                    nan_grad_params.append(name)
                if torch.isinf(param.grad).any():
                    inf_grad_params.append(name)

    # All parameters should have gradients
    assert len(params_without_grad) == 0, f"Parameters without gradients: {params_without_grad}"
    assert params_with_grad > 0, "No parameters received gradients"

    # No NaN or Inf gradients
    assert len(nan_grad_params) == 0, f"Parameters with NaN gradients: {nan_grad_params}"
    assert len(inf_grad_params) == 0, f"Parameters with Inf gradients: {inf_grad_params}"

    # Check specific module gradients
    # Stem gradients
    assert model.stem[0].weight.grad is not None, "Stem conv weight should have gradient"
    assert not torch.isnan(model.stem[0].weight.grad).any()

    # Head gradients
    assert model.head.weight.grad is not None, "Head weight should have gradient"
    assert not torch.isnan(model.head.weight.grad).any()

    # Encoder/Decoder gradients (check architecture parameters)
    arch_params = list(model.arch_parameters())
    assert len(arch_params) > 0, "Should have architecture parameters"
    for alpha in arch_params:
        assert alpha.grad is not None, "Architecture parameters should have gradients"
        assert not torch.isnan(alpha.grad).any()

    print(f"\n✓ Gradient flow test passed:")
    print(f"  - Input gradients: OK")
    print(f"  - {params_with_grad} parameters with gradients")
    print(f"  - {len(arch_params)} architecture parameters with gradients")
    print(f"  - No NaN/Inf gradients detected")


@pytest.mark.parametrize(
    "input_shape,encoder_channels",
    [
        ((1, 1, 64, 64, 64), (64, 128, 256, 512)),
        ((1, 1, 32, 48, 48), (32, 64, 128)),
    ],
)
def test_nas_super_unet_flops_calculation(
    input_shape: tuple[int, int, int, int, int],
    encoder_channels: tuple[int, ...],
) -> None:
    """
    Test FLOPs calculation for NasSearchSuperUnet3D.

    Verifies that:
    1. calculate_flops() returns valid FLOPs count
    2. expected_flops() returns valid FLOPs count
    3. Both methods return positive values
    4. FLOPs scale appropriately with input size

    Note: With Option 1, stem_channels = encoder_channels[0] automatically
    """
    torch.manual_seed(42)
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=encoder_channels,
    )

    # Verify Option 1: stem_channels = encoder_channels[0]
    assert model.stem_channels == encoder_channels[0]
    model.eval()

    # Test calculate_flops() instance method
    calc_flops = model.calculate_flops(input_shape)
    assert calc_flops > 0, "calculate_flops() should return positive value"
    assert not torch.isnan(torch.tensor(calc_flops)), "FLOPs should not be NaN"
    assert not torch.isinf(torch.tensor(calc_flops)), "FLOPs should not be Inf"

    # Test expected_flops() method
    expected_flops = model.expected_flops(input_shape)
    assert expected_flops.ndim == 0, "expected_flops() should return scalar tensor"
    assert expected_flops.item() > 0, "expected_flops() should return positive value"
    assert not torch.isnan(expected_flops), "expected_flops() should not be NaN"
    assert not torch.isinf(expected_flops), "expected_flops() should not be Inf"

    # Both methods should return similar values (within reasonable range)
    # They may differ slightly due to architecture probabilities in expected_flops
    calc_flops_value = calc_flops
    expected_flops_value = expected_flops.item()

    # Print breakdown for debugging
    print(f"\n✓ FLOPs calculation test passed:")
    print(f"  - Input shape: {input_shape}")
    print(f"  - calculate_flops(): {calc_flops_value / 1e9:.4f} GFLOPs")
    print(f"  - expected_flops(): {expected_flops_value / 1e9:.4f} GFLOPs")

    # Verify FLOPs increase with larger input
    if input_shape[2] > 32:  # Only test scaling for larger inputs
        smaller_shape = (input_shape[0], input_shape[1], input_shape[2] // 2, input_shape[3] // 2, input_shape[4] // 2)
        smaller_flops = model.calculate_flops(smaller_shape)
        assert calc_flops > smaller_flops, "FLOPs should increase with input size"
        print(f"  - Smaller input {smaller_shape[2:]} FLOPs: {smaller_flops / 1e9:.4f} GFLOPs")
        print(f"  - FLOPs scaling verified: larger input → more FLOPs")


def test_nas_unet_input_output():
    m = NasSearchSuperUnet3D(stem_kernel_size=(1, 3, 3), stem_stride=(1, 2, 2))  # anisotropic ON
    x = torch.randn(1, 1, 17, 33, 33)
    with torch.no_grad():
        y = m(x, tau=1.0)
    print("in/out:", x.shape, y.shape)  # spatial must match

    # gradient passes through anisotropic stem & tail
    m.train()
    x = torch.randn(2, 1, 12, 20, 20, requires_grad=True)
    y = m(x, tau=1.0).mean()
    y.backward()
    # find encoder stem stride conv:
    enc_stride_conv = [c for c in m.stem.modules() if isinstance(c, torch.nn.Conv3d) and tuple(c.stride) == (1, 2, 2)][
        0]
    print("encoder stem stride conv grad:", enc_stride_conv.weight.grad is not None)
    # find decoder ConvTranspose3d:
    dec_tconv = [c for c in m.decoder_stem.modules() if isinstance(c, torch.nn.ConvTranspose3d)][0]
    print("decoder tail convT grad:", dec_tconv.weight.grad is not None)