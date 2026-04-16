"""
Comprehensive test suite for NAS SuperUnet3D stage-by-stage verification.

This module tests:
1. Each encoder stage input/output shapes
2. Each decoder stage input/output shapes
3. Skip connection shape compatibility
4. Different channel configurations
5. Architecture continues until spatial dimensions < 4
6. Detailed architecture printing

Tests verify that the NAS SuperUnet:
- Maintains proper shape transformations at each stage
- Handles skip connections correctly
- Works with various channel configurations
- Properly handles anisotropic stem
- Produces expected final output shape
"""

import pytest
import torch
import sys
from pathlib import Path
from typing import Tuple

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.nas.nas_super_unet import NasSearchSuperUnet3D, MRI_VOLUME_METADATA


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def device():
    """Fixture to determine device (CPU/GPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================================
# HELPER FUNCTIONS FOR ARCHITECTURE PRINTING
# ============================================================================

def print_architecture_header():
    """Print header for architecture visualization."""
    print("\n" + "="*100)
    print("NAS SUPERUNET 3D - ARCHITECTURE VISUALIZATION")
    print("="*100)


def print_stage_info(stage_name: str, input_shape: Tuple, output_shape: Tuple, channels_info: str = ""):
    """Print information about a single stage."""
    B_in, C_in, D_in, H_in, W_in = input_shape
    B_out, C_out, D_out, H_out, W_out = output_shape

    print(f"\n{stage_name}")
    print(f"  {'Input:':<12} (B={B_in}, C={C_in:>3}, D={D_in:>3}, H={H_in:>3}, W={W_in:>3})")
    print(f"  {'Output:':<12} (B={B_out}, C={C_out:>3}, D={D_out:>3}, H={H_out:>3}, W={W_out:>3})")
    if channels_info:
        print(f"  {'Channels:':<12} {channels_info}")

    # Check spatial dimension changes
    spatial_change = ""
    if D_out != D_in or H_out != H_in or W_out != W_in:
        if D_out < D_in or H_out < H_in or W_out < W_in:
            spatial_change = "↓ DOWNSAMPLE"
        else:
            spatial_change = "↑ UPSAMPLE"
    else:
        spatial_change = "→ SAME SIZE"

    print(f"  {'Spatial:':<12} {spatial_change}")

    # Check if any dimension is getting small
    min_dim = min(D_out, H_out, W_out)
    if min_dim < 4:
        print(f"  {'WARNING:':<12} Spatial dimension {min_dim} is < 4 (edge of valid range)")
    elif min_dim < 8:
        print(f"  {'NOTE:':<12} Spatial dimension {min_dim} is getting small")


def print_section_header(section_name: str):
    """Print section header."""
    print(f"\n{'-'*100}")
    print(f"  {section_name}")
    print(f"{'-'*100}")


# ============================================================================
# TEST: BASIC FORWARD PASS WITH ARCHITECTURE PRINTING
# ============================================================================

def test_full_architecture_with_printing(device):
    """
    Test full forward pass and print complete architecture.

    Test Configuration:
    - Input: (1, 1, 64, 64, 64)
    - Encoder channels: [32, 64, 128, 256, 512]
    - Number of classes: 2
    """
    print_architecture_header()

    # Configuration
    input_shape = (1, 1, 64, 64, 64)
    encoder_channels = [32, 64, 128, 256, 512]
    num_classes = 2

    print(f"\nConfiguration:")
    print(f"  Input shape:      {input_shape}")
    print(f"  Encoder channels: {encoder_channels}")
    print(f"  Num classes:      {num_classes}")
    print(f"  Decoder stages:   {len(encoder_channels) - 1}")

    # Create model
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=num_classes,
        encoder_channels=encoder_channels
    ).to(device)

    model.eval()

    # Forward pass
    x = torch.randn(input_shape).to(device)

    with torch.no_grad():
        output = model(x, tau=1.0)

    # Get detailed trace
    trace = model.trace_feature_shapes(input_shape)

    # Print INPUT
    print_section_header("INPUT")
    print(f"  Input tensor: (B={input_shape[0]}, C={input_shape[1]}, D={input_shape[2]}, H={input_shape[3]}, W={input_shape[4]})")

    # Print STEM
    print_section_header("STEM (Anisotropic: stride=(1,2,2))")
    print_stage_info(
        "Stem Conv",
        input_shape,
        trace["stem"],
        f"{input_shape[1]} → {trace['stem'][1]}"
    )

    # Print ENCODER
    print_section_header("ENCODER (Downsampling Path)")
    for idx, enc_shape in enumerate(trace["encoder"]):
        if idx == 0:
            prev_shape = trace["stem"]
        else:
            prev_shape = trace["encoder"][idx - 1]

        # Compute output shape after downsampling
        next_idx = idx + 1
        if next_idx < len(trace["encoder"]):
            next_shape = trace["encoder"][next_idx]
        else:
            next_shape = trace["bottleneck"]

        print_stage_info(
            f"Encoder Stage {idx}",
            enc_shape,
            next_shape,
            f"{enc_shape[1]} → {next_shape[1]}"
        )

    # Print BOTTLENECK
    print_section_header("BOTTLENECK")
    print_stage_info(
        "Bottleneck Block",
        trace["bottleneck"],
        trace["bottleneck"],
        f"{trace['bottleneck'][1]} (unchanged)"
    )

    # Print DECODER
    print_section_header("DECODER (Upsampling Path)")
    for idx, dec_shape in enumerate(trace["decoder"]):
        if idx == 0:
            prev_shape = trace["bottleneck"]
        else:
            prev_shape = trace["decoder"][idx - 1]

        print_stage_info(
            f"Decoder Stage {idx}",
            prev_shape,
            dec_shape,
            f"{prev_shape[1]} → {dec_shape[1]}"
        )

    # Print HEAD
    print_section_header("OUTPUT HEAD")
    print_stage_info(
        "Pre-head (after concat with stem skip)",
        trace["decoder"][-1],
        trace["pre_head"],
        f"Decoder {trace['decoder'][-1][1]} + Stem skip {trace['stem'][1]} = {trace['pre_head'][1]}"
    )
    print_stage_info(
        "Final Output (logits)",
        trace["pre_head"],
        trace["logits"],
        f"{trace['pre_head'][1]} → {trace['logits'][1]} (num_classes)"
    )

    # Print SUMMARY
    print_section_header("SUMMARY")
    print(f"  Total encoder stages:   {len(trace['encoder'])}")
    print(f"  Total decoder stages:   {len(trace['decoder'])}")
    print(f"  Bottleneck shape:       {trace['bottleneck']}")
    print(f"  Final output shape:     {trace['logits']}")
    print(f"  Expected output shape:  {output.shape}")

    # Verify output shape
    assert output.shape == trace["logits"], \
        f"Output shape mismatch: {output.shape} != {trace['logits']}"

    print(f"\n✓ Architecture test PASSED")
    print("="*100 + "\n")


# ============================================================================
# TEST: DIFFERENT CHANNEL CONFIGURATIONS
# ============================================================================

@pytest.mark.parametrize("encoder_channels,input_size", [
    # Small configuration (stops when size < 4)
    ([16, 32, 64], 32),                          # 3 stages: 32 → 16 → 8 (stops)

    # Medium configuration
    ([32, 64, 128], 64),                         # 3 stages: 64 → 32 → 16

    # Standard configuration
    ([32, 64, 128, 256], 64),                    # 4 stages: 64 → 32 → 16 → 8

    # Full configuration
    ([32, 64, 128, 256, 512], 64),              # 5 stages: 64 → 32 → 16 → 8 → 4

    # Deep configuration (reaches limit)
    ([16, 32, 64, 128, 256, 512], 128),         # 6 stages: 128 → 64 → 32 → 16 → 8 → 4
])
def test_different_channel_configurations(encoder_channels, input_size, device):
    """
    Test different encoder channel configurations.
    Verify that architecture works until spatial dimensions approach 4.

    Test Configuration:
    - Encoder channels: {encoder_channels}
    - Input size: {input_size}×{input_size}×{input_size}
    """
    print(f"\n{'='*80}")
    print(f"Testing configuration: channels={encoder_channels}, size={input_size}")
    print(f"{'='*80}")

    input_shape = (1, 1, input_size, input_size, input_size)

    # Create model
    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=encoder_channels
    ).to(device)

    # Get trace
    trace = model.trace_feature_shapes(input_shape)

    # Print stage progression
    print(f"\nStage Progression:")
    print(f"  Input:      (D={input_shape[2]:>3}, H={input_shape[3]:>3}, W={input_shape[4]:>3}), C={input_shape[1]}")
    print(f"  Stem:       (D={trace['stem'][2]:>3}, H={trace['stem'][3]:>3}, W={trace['stem'][4]:>3}), C={trace['stem'][1]}")

    for idx, enc_shape in enumerate(trace["encoder"]):
        print(f"  Encoder {idx}: (D={enc_shape[2]:>3}, H={enc_shape[3]:>3}, W={enc_shape[4]:>3}), C={enc_shape[1]}")

    print(f"  Bottleneck: (D={trace['bottleneck'][2]:>3}, H={trace['bottleneck'][3]:>3}, W={trace['bottleneck'][4]:>3}), C={trace['bottleneck'][1]}")

    for idx, dec_shape in enumerate(trace["decoder"]):
        print(f"  Decoder {idx}: (D={dec_shape[2]:>3}, H={dec_shape[3]:>3}, W={dec_shape[4]:>3}), C={dec_shape[1]}")

    print(f"  Pre-head:   (D={trace['pre_head'][2]:>3}, H={trace['pre_head'][3]:>3}, W={trace['pre_head'][4]:>3}), C={trace['pre_head'][1]}")
    print(f"  Output:     (D={trace['logits'][2]:>3}, H={trace['logits'][3]:>3}, W={trace['logits'][4]:>3}), C={trace['logits'][1]}")

    # Check minimum dimension
    min_dim_bottleneck = min(trace['bottleneck'][2], trace['bottleneck'][3], trace['bottleneck'][4])
    print(f"\nBottleneck minimum dimension: {min_dim_bottleneck}")

    if min_dim_bottleneck < 4:
        print(f"  WARNING: Bottleneck dimension {min_dim_bottleneck} is < 4 (approaching limit)")

    # Forward pass test
    x = torch.randn(input_shape).to(device)
    with torch.no_grad():
        output = model(x, tau=1.0)

    # Verify shapes
    assert output.shape == trace["logits"], \
        f"Output shape mismatch: {output.shape} != {trace['logits']}"

    print(f"✓ Test PASSED\n")


# ============================================================================
# TEST: STAGE-BY-STAGE FORWARD VERIFICATION
# ============================================================================

def test_stage_by_stage_forward_pass(device):
    """
    Manually trace through each stage and verify shapes.

    Test Configuration:
    - Input: (1, 1, 96, 256, 256)
    - Encoder channels: [32, 64, 128, 256]
    - Manual forward pass through each component
    """
    print(f"\n{'='*80}")
    print("STAGE-BY-STAGE FORWARD PASS VERIFICATION")
    print(f"{'='*80}")

    input_shape = (1, 1, 96, 256, 256)
    encoder_channels = [32, 64, 128, 256]

    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=encoder_channels
    ).to(device)

    model.eval()

    x = torch.randn(input_shape).to(device)

    print(f"\nInput shape: {tuple(x.shape)}")

    # Stem
    with torch.no_grad():
        stem_out = model.stem(x)
    print(f"After stem: {tuple(stem_out.shape)}")
    assert stem_out.shape[0] == input_shape[0], "Batch dimension changed"
    assert stem_out.shape[1] == encoder_channels[0], f"Expected {encoder_channels[0]} channels"
    # New design: Stem has stride=1 with anisotropic kernel (1,3,3), no downsampling
    assert stem_out.shape[2:] == input_shape[2:], "Stem should preserve spatial dimensions (stride=1)"

    # Encoder stages
    # With Option 1: encoder stage i outputs encoder_channels[i]
    # First encoder (idx=0): stem_channels (32) → encoder_channels[0] (32) [stride=2 downsampling]
    # Second encoder (idx=1): encoder_channels[0] (32) → encoder_channels[1] (64) [stride=2 downsampling]
    # etc.
    x_enc = stem_out
    skip_connections = []

    with torch.no_grad():
        for idx, down_op in enumerate(model.down_ops):
            print(f"\nEncoder stage {idx}:")
            print(f"  Input:  {tuple(x_enc.shape)}")

            x_enc = down_op(x_enc, tau=1.0)

            print(f"  Output: {tuple(x_enc.shape)}")
            # Option 1: encoder stage idx outputs encoder_channels[idx]
            assert x_enc.shape[1] == encoder_channels[idx], \
                f"Stage {idx}: Expected {encoder_channels[idx]} channels, got {x_enc.shape[1]}"

            # Collect skip AFTER encoder operation (matches actual model behavior)
            skip_connections.append(x_enc)

    # Bottleneck
    print(f"\nBottleneck:")
    print(f"  Input:  {tuple(x_enc.shape)}")

    with torch.no_grad():
        x_bottleneck = model.bottom_block(x_enc, tau=1.0)

    print(f"  Output: {tuple(x_bottleneck.shape)}")

    # Note: Bottleneck may or may not downsample depending on the selected operation
    # Some operations (like GELAN) may downsample even with stride=1 internally
    if x_bottleneck.shape != x_enc.shape:
        print(f"  NOTE: Bottleneck downsampled from {tuple(x_enc.shape)} to {tuple(x_bottleneck.shape)}")
        # Verify channels remain the same
        assert x_bottleneck.shape[1] == encoder_channels[-1], \
            f"Bottleneck channels changed: expected {encoder_channels[-1]}, got {x_bottleneck.shape[1]}"
        # Verify spatial downsampling is reasonable (each dim should be at least half)
        for dim_idx in range(2, 5):
            assert x_bottleneck.shape[dim_idx] <= x_enc.shape[dim_idx], \
                f"Bottleneck dim {dim_idx} increased unexpectedly"
    else:
        print(f"  Bottleneck maintained shape (no downsampling)")

    # Store the actual bottleneck shape for decoder verification
    bottleneck_shape = x_bottleneck.shape

    # Decoder stages
    x_dec = x_bottleneck

    with torch.no_grad():
        for idx, (up_op, dec_block) in enumerate(zip(model.up_ops, model.dec_blocks)):
            skip = skip_connections[-(idx + 1)]

            print(f"\nDecoder stage {idx}:")
            print(f"  Input:       {tuple(x_dec.shape)}")
            print(f"  Skip shape:  {tuple(skip.shape)}")

            # Upsample
            x_up = up_op(x_dec, tau=1.0)
            print(f"  After up:    {tuple(x_up.shape)}")

            # Interpolate if needed
            if x_up.shape[2:] != skip.shape[2:]:
                x_up = torch.nn.functional.interpolate(
                    x_up, size=skip.shape[2:], mode='trilinear', align_corners=False
                )
                print(f"  Interpolate: {tuple(x_up.shape)}")

            # Concatenate
            x_cat = torch.cat([x_up, skip], dim=1)
            print(f"  After cat:   {tuple(x_cat.shape)}")

            # Decoder block
            x_dec = dec_block(x_cat, tau=1.0)
            print(f"  After block: {tuple(x_dec.shape)}")

    # Final processing: decoder_stem (tail balancing) + dynamic interpolation + head
    # New architecture: decoder_stem handles tail balancing, then dynamic interpolation restores exact input size
    print(f"\nFinal processing:")
    print(f"  Decoder out: {tuple(x_dec.shape)}")

    with torch.no_grad():
        x_final = model.decoder_stem(x_dec)
        print(f"  After decoder_stem: {tuple(x_final.shape)}")

        # Dynamic interpolation: restore exact input spatial dimensions (as in forward() method)
        if x_final.shape[2:] != input_shape[2:]:
            x_final = torch.nn.functional.interpolate(
                x_final, size=input_shape[2:], mode='trilinear', align_corners=False
            )
            print(f"  After interpolation: {tuple(x_final.shape)} (restored to input size)")
        else:
            print(f"  No interpolation needed (already matches input size)")

        print(f"  NOTE: New architecture uses decoder_stem + dynamic interpolation")

        output = model.head(x_final)
        print(f"  Final output:   {tuple(output.shape)}")

    # Verify final output
    assert output.shape[0] == input_shape[0], "Batch dimension mismatch"
    assert output.shape[1] == 2, "Expected 2 classes"
    assert output.shape[2:] == input_shape[2:], "Spatial dimensions should match input"

    # Print comprehensive summary
    print(f"\n{'='*80}")
    print("SPATIAL DIMENSION PROGRESSION SUMMARY")
    print(f"{'='*80}")

    print(f"\nDOWNSAMPLING PATH:")
    print(f"  Input:          (D={input_shape[2]:>3}, H={input_shape[3]:>3}, W={input_shape[4]:>3})")
    print(f"  After Stem:     (D={stem_out.shape[2]:>3}, H={stem_out.shape[3]:>3}, W={stem_out.shape[4]:>3})")

    # Track encoder progression
    for idx, skip in enumerate(skip_connections):
        print(f"  Encoder {idx} skip: (D={skip.shape[2]:>3}, H={skip.shape[3]:>3}, W={skip.shape[4]:>3}), C={skip.shape[1]:>3}")

    print(f"  Bottleneck:     (D={bottleneck_shape[2]:>3}, H={bottleneck_shape[3]:>3}, W={bottleneck_shape[4]:>3}), C={bottleneck_shape[1]:>3}")

    print(f"\nUPSAMPLING PATH:")
    # Note: decoder outputs are stored in the loop but we can trace from skip connections
    print(f"  (Decoder reconstructs back to input dimensions)")

    print(f"\nFINAL OUTPUT:")
    print(f"  Output:         (D={output.shape[2]:>3}, H={output.shape[3]:>3}, W={output.shape[4]:>3}), C={output.shape[1]:>3}")

    # Calculate total downsampling factor
    min_bottleneck_dim = min(bottleneck_shape[2], bottleneck_shape[3], bottleneck_shape[4])
    print(f"\nBottleneck minimum dimension: {min_bottleneck_dim}")

    if min_bottleneck_dim < 4:
        print(f"  WARNING: Dimension {min_bottleneck_dim} is < 4 (approaching limit)")
    elif min_bottleneck_dim < 8:
        print(f"  NOTE: Dimension {min_bottleneck_dim} is getting small but valid")
    else:
        print(f"  ✓ Dimensions are safe for 3D convolutions")

    print(f"\n{'='*80}")
    print(f"✓ Stage-by-stage verification PASSED")
    print(f"{'='*80}")


# ============================================================================
# TEST: SKIP CONNECTION SHAPE COMPATIBILITY
# ============================================================================

def test_skip_connection_compatibility(device):
    """
    Verify that skip connections have compatible shapes with decoder.

    Test Configuration:
    - Multiple input sizes
    - Verify encoder output matches decoder input expectations
    """
    print(f"\n{'='*80}")
    print("SKIP CONNECTION SHAPE COMPATIBILITY TEST")
    print(f"{'='*80}")

    input_sizes = [32, 64, 128]
    encoder_channels = [32, 64, 128, 256]

    for input_size in input_sizes:
        print(f"\n--- Testing input size: {input_size} ---")

        input_shape = (1, 1, input_size, input_size, input_size)

        model = NasSearchSuperUnet3D(
            in_channels=1,
            num_classes=2,
            encoder_channels=encoder_channels
        ).to(device)

        trace = model.trace_feature_shapes(input_shape)

        # Verify skip connection shapes
        print(f"\nSkip connection verification:")
        encoder_shapes = trace["encoder"]
        decoder_shapes = trace["decoder"]

        # Each decoder stage should match the corresponding encoder stage spatially
        for enc_idx, enc_shape in enumerate(encoder_shapes):
            # Decoder processes in reverse order
            dec_idx = len(decoder_shapes) - enc_idx - 1
            if dec_idx >= 0:
                dec_shape = decoder_shapes[dec_idx]

                print(f"  Encoder {enc_idx}: (D={enc_shape[2]:>3}, H={enc_shape[3]:>3}, W={enc_shape[4]:>3}), C={enc_shape[1]}")
                print(f"  Decoder {dec_idx}: (D={dec_shape[2]:>3}, H={dec_shape[3]:>3}, W={dec_shape[4]:>3}), C={dec_shape[1]}")

                # After decoder processes skip connection, spatial dims should match
                # (decoder upsamples then concatenates, then processes)
                # The final decoder output should have same spatial dims as corresponding encoder
                assert dec_shape[2:] == enc_shape[2:], \
                    f"Spatial mismatch: Decoder {dec_idx} {dec_shape[2:]} != Encoder {enc_idx} {enc_shape[2:]}"

                print(f"    ✓ Compatible\n")

    print(f"✓ Skip connection test PASSED")


# ============================================================================
# TEST: ARCHITECTURE SUMMARY
# ============================================================================

def test_architecture_summary_printing(device):
    """
    Test and print architecture summary showing selected operations.

    Test Configuration:
    - Print detailed architecture choices
    - Show probabilities for each MixedOp
    """
    print(f"\n{'='*100}")
    print("ARCHITECTURE SUMMARY - OPERATION CHOICES")
    print(f"{'='*100}")

    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=[32, 64, 128, 256]
    ).to(device)

    summary = model.architecture_summary()

    # Print encoder
    print(f"\n{'ENCODER STAGES':-^100}")
    for stage in summary["encoder"]:
        print(f"\nStage {stage['stage']}:")
        print(f"  Selected operation: {stage['selected']}")
        print(f"  Available candidates:")
        for cand in stage['candidates']:
            print(f"    - {cand}")

    # Print bottleneck
    print(f"\n{'BOTTLENECK':-^100}")
    print(f"\nSelected operation: {summary['bottleneck']['selected']}")
    print(f"Available candidates:")
    for cand in summary['bottleneck']['candidates']:
        print(f"  - {cand}")

    # Print upsample
    print(f"\n{'UPSAMPLING STAGES':-^100}")
    for stage in summary["upsample"]:
        print(f"\nStage {stage['stage']}:")
        print(f"  Selected operation: {stage['selected']}")
        print(f"  Available candidates:")
        for cand in stage['candidates']:
            print(f"    - {cand}")

    # Print decoder
    print(f"\n{'DECODER STAGES':-^100}")
    for stage in summary["decoder"]:
        print(f"\nStage {stage['stage']}:")
        print(f"  Selected operation: {stage['selected']}")
        print(f"  Available candidates:")
        for cand in stage['candidates']:
            print(f"    - {cand}")

    print(f"\n{'='*100}\n")

    # Verify structure
    assert len(summary["encoder"]) == 3, "Expected 3 encoder stages"
    assert len(summary["decoder"]) == 3, "Expected 3 decoder stages"
    assert len(summary["upsample"]) == 3, "Expected 3 upsample stages"
    assert "selected" in summary["bottleneck"], "Bottleneck should have selected op"


# ============================================================================
# TEST: MINIMUM SIZE BOUNDARY
# ============================================================================

@pytest.mark.parametrize("size_config", [
    # (input_size, encoder_channels, expected_bottleneck_shape)
    # New design: Stem uses stride=1 (no downsampling), all encoders use stride=2
    # num_encoders = len(encoder_channels) - 1, plus 1 bottleneck
    # Total downsamplings = num_encoders + 1 = len(encoder_channels)
    # Bottleneck dims = input_size / (2^len(encoder_channels)) for all D,H,W

    (128, [32, 64, 128, 256, 512], (4, 4, 4)),     # 5 stages: 128/(2^5)=4
    (64, [32, 64, 128, 256], (4, 4, 4)),           # 4 stages: 64/(2^4)=4
    (128, [32, 64, 128, 256], (8, 8, 8)),          # 4 stages: 128/(2^4)=8
    (64, [32, 64, 128], (8, 8, 8)),                # 3 stages: 64/(2^3)=8
])
def test_minimum_size_boundary(size_config, device):
    """
    Test network behavior when approaching minimum spatial dimensions.

    Note: With new design, stem uses stride=1 (no downsampling) and anisotropic
    kernel (1,3,3). All downsampling is done by encoder stages with stride=2,
    resulting in isotropic downsampling (all dimensions downsample equally).

    Test Configuration:
    - Input size: {size_config[0]}
    - Encoder channels: {size_config[1]}
    - Expected bottleneck shape (D,H,W): {size_config[2]}
    """
    input_size, encoder_channels, expected_bottleneck = size_config

    print(f"\n{'='*80}")
    print(f"Testing minimum size boundary:")
    print(f"  Input size: {input_size}")
    print(f"  Encoder channels: {encoder_channels}")
    print(f"  Expected bottleneck (D,H,W): {expected_bottleneck}")
    print(f"{'='*80}")

    input_shape = (1, 1, input_size, input_size, input_size)

    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=encoder_channels
    ).to(device)

    trace = model.trace_feature_shapes(input_shape)

    # Check bottleneck
    bottleneck_D, bottleneck_H, bottleneck_W = trace['bottleneck'][2:5]
    min_bottleneck = min(bottleneck_D, bottleneck_H, bottleneck_W)

    print(f"\nBottleneck shape: (D={bottleneck_D}, H={bottleneck_H}, W={bottleneck_W})")
    print(f"Minimum dimension: {min_bottleneck}")

    # Verify expected bottleneck shape
    actual_bottleneck = (bottleneck_D, bottleneck_H, bottleneck_W)
    assert actual_bottleneck == expected_bottleneck, \
        f"Bottleneck shape mismatch: expected {expected_bottleneck}, got {actual_bottleneck}"

    # Note: We allow dimensions >= 2 because:
    # 1. Conv3d with kernel=3, padding=1 works with spatial dim=2
    # 2. The network handles this gracefully
    # 3. Dimensions < 2 would fail (kernel=3 requires at least 3 with padding, but 2 works)
    if min_bottleneck < 2:
        pytest.fail(f"Bottleneck dimension {min_bottleneck} < 2 (too small for 3D conv)")
    elif min_bottleneck < 4:
        print(f"  NOTE: Dimension {min_bottleneck} is small but valid for 3D conv")

    # Forward pass
    x = torch.randn(input_shape).to(device)
    with torch.no_grad():
        output = model(x, tau=1.0)

    assert output.shape[2:] == input_shape[2:], "Output spatial dims should match input"

    print(f"✓ Minimum size boundary test PASSED")


# ============================================================================
# TEST: FLOPS CALCULATION
# ============================================================================

def test_flops_calculation_per_stage(device):
    """
    Test FLOPs calculation and print breakdown.

    Test Configuration:
    - Calculate expected FLOPs
    - Verify FLOPs is positive and reasonable
    """
    print(f"\n{'='*80}")
    print("FLOPS CALCULATION TEST")
    print(f"{'='*80}")

    input_shape = (1, 1, 64, 128, 128)
    encoder_channels = [32, 64, 128, 256]

    model = NasSearchSuperUnet3D(
        in_channels=1,
        num_classes=2,
        encoder_channels=encoder_channels
    ).to(device)

    flops = model.expected_flops(input_shape)

    print(f"\nInput shape: {input_shape}")
    print(f"Encoder channels: {encoder_channels}")
    print(f"Total FLOPs: {flops.item():,}")
    print(f"FLOPs in GFLOPs: {flops.item() / 1e9:.2f}")

    assert flops.item() > 0, "FLOPs should be positive"
    assert flops.ndim == 0, "FLOPs should be scalar"

    print(f"\n✓ FLOPs calculation test PASSED")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
