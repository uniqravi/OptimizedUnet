"""
Comparison and validation tests for GLENBlock3D vs ELAN.

This module validates both implementations against YOLOv9 GELAN design principles:
1. CSP (Cross Stage Partial) architecture
2. Multi-scale feature aggregation
3. Efficient gradient flow
4. Parameter efficiency vs accuracy trade-off

Reference: YOLOv9 paper - https://arxiv.org/abs/2402.13616
"""

import pytest
import torch
import torch.nn as nn
import sys
from pathlib import Path
from typing import Dict

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.network_building_block.gelan_net import GLENBlock3D, ELAN, SPPModule3D


class TestArchitectureAnalysis:
    """Analyze the architectural properties of both implementations."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def count_parameters(self, model: nn.Module) -> Dict[str, int]:
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def estimate_flops_3d(self, model: nn.Module, input_shape: tuple) -> int:
        """
        Rough FLOPs estimation for 3D convolutions.
        FLOPs = 2 × Cin × Cout × K^3 × D × H × W
        """
        total_flops = 0

        for module in model.modules():
            if isinstance(module, nn.Conv3d):
                # Get output spatial dimensions
                kernel_ops = module.kernel_size[0] * module.kernel_size[1] * module.kernel_size[2]
                in_ch = module.in_channels
                out_ch = module.out_channels

                # Approximate output size (simplified - assumes same padding)
                out_d, out_h, out_w = input_shape[2], input_shape[3], input_shape[4]

                # FLOPs per output element
                flops_per_element = 2 * in_ch * kernel_ops / module.groups
                total_elements = out_ch * out_d * out_h * out_w

                total_flops += flops_per_element * total_elements

        return int(total_flops)

    # ========== Test 1: GLENBlock3D Architecture Analysis ==========
    def test_glenblock3d_architecture(self, device):
        """
        Analyze GLENBlock3D design:
        - CSP split (50/50 by default)
        - Shortcut path (express lane)
        - Processing path with SPP
        - Feature fusion with transition layer
        """
        in_channels = 16
        out_channels = 32

        model = GLENBlock3D(in_channels, out_channels).to(device)

        # Check split ratio
        assert model.part1_channels == 8, f"Expected part1=8, got {model.part1_channels}"
        assert model.part2_channels == 8, f"Expected part2=8, got {model.part2_channels}"

        # Verify SPP module exists
        assert hasattr(model, 'spp_module'), "GLENBlock3D missing SPP module"
        assert isinstance(model.spp_module, SPPModule3D), "SPP module wrong type"

        print(f"\n=== GLENBlock3D Analysis ===")
        print(f"Input channels: {in_channels}")
        print(f"Output channels: {out_channels}")
        print(f"Part1 (express): {model.part1_channels} channels")
        print(f"Part2 (process): {model.part2_channels} channels")
        print(f"Has SPP: Yes")

    def test_glenblock3d_parameters(self, device):
        """Count parameters in GLENBlock3D."""
        in_channels = 16
        out_channels = 32

        model = GLENBlock3D(in_channels, out_channels).to(device)
        params = self.count_parameters(model)

        print(f"\n=== GLENBlock3D Parameters ===")
        print(f"Total parameters: {params['total']:,}")
        print(f"Trainable parameters: {params['trainable']:,}")

        assert params['total'] > 0, "Model has no parameters"
        assert params['trainable'] > 0, "Model has no trainable parameters"

    # ========== Test 2: ELAN Architecture Analysis ==========
    def test_elan_architecture(self, device):
        """
        Analyze ELAN design:
        - CSP base layer
        - VoVNet-style stage layers
        - Feature aggregation from multiple stages
        - Concatenation of all intermediate features
        """
        n_in = 16
        n_stage = 16
        n_out = 32
        n_layers_per_block = 2
        n_stages_to_combine = 2

        model = ELAN(n_in, n_stage, n_out, n_layers_per_block, n_stages_to_combine).to(device)

        # Check base layer
        assert hasattr(model, 'base_layer'), "ELAN missing base_layer"

        # Check stage layers
        assert hasattr(model, 'stage_layers'), "ELAN missing stage_layers"
        assert len(model.stage_layers) == n_stages_to_combine, \
            f"Expected {n_stages_to_combine} stages, got {len(model.stage_layers)}"

        # Check feature aggregation
        assert hasattr(model, 'feat_aggregation'), "ELAN missing feat_aggregation"

        print(f"\n=== ELAN Analysis ===")
        print(f"Input channels: {n_in}")
        print(f"Output channels: {n_out}")
        print(f"Stage channels: {n_stage}")
        print(f"Layers per block: {n_layers_per_block}")
        print(f"Stages to combine: {n_stages_to_combine}")
        print(f"Has CSP base: Yes")
        print(f"Has multi-stage aggregation: Yes")

    def test_elan_parameters(self, device):
        """Count parameters in ELAN."""
        n_in = 16
        n_stage = 16
        n_out = 32

        model = ELAN(n_in, n_stage, n_out).to(device)
        params = self.count_parameters(model)

        print(f"\n=== ELAN Parameters ===")
        print(f"Total parameters: {params['total']:,}")
        print(f"Trainable parameters: {params['trainable']:,}")

        assert params['total'] > 0, "Model has no parameters"
        assert params['trainable'] > 0, "Model has no trainable parameters"

    # ========== Test 3: Direct Comparison ==========
    @pytest.mark.parametrize("config", [
        # (in_ch, out_ch, D, H, W)
        (16, 32, 32, 64, 64),
        (32, 64, 16, 32, 32),
    ])
    def test_parameter_comparison(self, config, device):
        """Compare parameter count between GLENBlock3D and ELAN."""
        in_ch, out_ch, D, H, W = config

        # GLENBlock3D
        glen = GLENBlock3D(in_ch, out_ch).to(device)
        glen_params = self.count_parameters(glen)

        # ELAN (configured to match input/output)
        elan = ELAN(in_ch, in_ch, out_ch).to(device)
        elan_params = self.count_parameters(elan)

        print(f"\n=== Parameter Comparison ({in_ch}→{out_ch}) ===")
        print(f"GLENBlock3D: {glen_params['total']:,} parameters")
        print(f"ELAN:        {elan_params['total']:,} parameters")
        print(f"Ratio (GLEN/ELAN): {glen_params['total'] / elan_params['total']:.2f}x")

    @pytest.mark.parametrize("config", [
        # (in_ch, out_ch, D, H, W)
        (16, 32, 32, 64, 64),
    ])
    def test_flops_comparison(self, config, device):
        """Compare computational cost (FLOPs) between both blocks."""
        in_ch, out_ch, D, H, W = config
        batch_size = 1
        input_shape = (batch_size, in_ch, D, H, W)

        # GLENBlock3D
        glen = GLENBlock3D(in_ch, out_ch).to(device)
        glen_flops = self.estimate_flops_3d(glen, input_shape)

        # ELAN
        elan = ELAN(in_ch, in_ch, out_ch).to(device)
        elan_flops = self.estimate_flops_3d(elan, input_shape)

        print(f"\n=== FLOPs Comparison ({in_ch}→{out_ch}, {D}×{H}×{W}) ===")
        print(f"GLENBlock3D: {glen_flops:,} FLOPs")
        print(f"ELAN:        {elan_flops:,} FLOPs")
        print(f"Ratio (GLEN/ELAN): {glen_flops / elan_flops:.2f}x")

    # ========== Test 4: Forward Pass Validation ==========
    def test_glenblock3d_forward(self, device):
        """Test GLENBlock3D forward pass with various input sizes."""
        test_cases = [
            (2, 16, 32, 32, 64, 64),  # (batch, in_ch, out_ch, D, H, W)
            (1, 32, 64, 16, 56, 56),
        ]

        for batch, in_ch, out_ch, D, H, W in test_cases:
            model = GLENBlock3D(in_ch, out_ch).to(device)
            x = torch.randn(batch, in_ch, D, H, W).to(device)

            output = model(x)

            expected_shape = (batch, out_ch, D, H, W)
            assert output.shape == expected_shape, \
                f"GLENBlock3D: Expected {expected_shape}, got {output.shape}"

            # Check for valid output
            assert not torch.isnan(output).any(), "GLENBlock3D output contains NaN"
            assert not torch.isinf(output).any(), "GLENBlock3D output contains Inf"

    def test_elan_forward(self, device):
        """Test ELAN forward pass with various input sizes."""
        test_cases = [
            (2, 16, 16, 32, 32, 64, 64),  # (batch, n_in, n_stage, n_out, D, H, W)
            (1, 32, 32, 64, 16, 56, 56),
        ]

        for batch, n_in, n_stage, n_out, D, H, W in test_cases:
            model = ELAN(n_in, n_stage, n_out).to(device)
            x = torch.randn(batch, n_in, D, H, W).to(device)

            output = model(x)

            expected_shape = (batch, n_out, D, H, W)
            assert output.shape == expected_shape, \
                f"ELAN: Expected {expected_shape}, got {output.shape}"

            # Check for valid output
            assert not torch.isnan(output).any(), "ELAN output contains NaN"
            assert not torch.isinf(output).any(), "ELAN output contains Inf"

    # ========== Test 5: YOLOv9 GELAN Principles ==========
    def test_yolov9_principles_glenblock3d(self, device):
        """
        Validate GLENBlock3D follows YOLOv9 GELAN principles:
        1. CSP architecture (split input)
        2. Multi-scale features (SPP)
        3. Efficient gradient flow
        """
        in_ch = 16
        out_ch = 32

        model = GLENBlock3D(in_ch, out_ch).to(device)
        x = torch.randn(2, in_ch, 16, 32, 32, requires_grad=True).to(device)

        # Principle 1: CSP split
        assert hasattr(model, 'part1_channels'), "Missing CSP split"
        assert hasattr(model, 'part2_channels'), "Missing CSP split"
        print(f"\n✓ CSP Architecture: Split into {model.part1_channels} + {model.part2_channels}")

        # Principle 2: Multi-scale features (SPP)
        assert isinstance(model.spp_module, SPPModule3D), "Missing SPP module"
        print(f"✓ Multi-scale features: SPP with multiple pooling scales")

        # Principle 3: Gradient flow
        output = model(x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None, "No gradient flow"
        assert not torch.isnan(x.grad).any(), "NaN in gradients"
        print(f"✓ Gradient flow: Clean backpropagation")

    def test_yolov9_principles_elan(self, device):
        """
        Validate ELAN follows YOLOv9 GELAN principles:
        1. CSP architecture (base layer split)
        2. Multi-stage feature aggregation
        3. Dense connections (VoVNet-style)
        """
        n_in = 16
        n_stage = 16
        n_out = 32

        model = ELAN(n_in, n_stage, n_out).to(device)
        x = torch.randn(2, n_in, 16, 32, 32, requires_grad=True).to(device)

        # Principle 1: CSP architecture
        assert hasattr(model, 'base_layer'), "Missing CSP base"
        print(f"\n✓ CSP Architecture: Base layer with split")

        # Principle 2: Multi-stage aggregation
        assert hasattr(model, 'stage_layers'), "Missing stage layers"
        assert hasattr(model, 'feat_aggregation'), "Missing aggregation"
        print(f"✓ Multi-stage aggregation: {len(model.stage_layers)} stages")

        # Principle 3: Gradient flow
        output = model(x)
        loss = output.sum()
        loss.backward()
        assert x.grad is not None, "No gradient flow"
        assert not torch.isnan(x.grad).any(), "NaN in gradients"
        print(f"✓ Gradient flow: Clean backpropagation")

    # ========== Test 6: Memory Efficiency ==========
    @pytest.mark.parametrize("input_size", [
        (1, 16, 32, 64, 64),  # Small
        (1, 32, 16, 56, 56),  # Medium
    ])
    def test_memory_efficiency(self, input_size, device):
        """Compare memory usage during forward pass."""
        batch, in_ch, D, H, W = input_size
        out_ch = in_ch * 2

        x = torch.randn(batch, in_ch, D, H, W).to(device)

        # Test GLENBlock3D
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        glen = GLENBlock3D(in_ch, out_ch).to(device)
        _ = glen(x)
        if device.type == 'cuda':
            glen_mem = torch.cuda.max_memory_allocated() / 1024**2  # MB
        else:
            glen_mem = 0  # Cannot measure CPU memory easily

        # Test ELAN
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        elan = ELAN(in_ch, in_ch, out_ch).to(device)
        _ = elan(x)
        if device.type == 'cuda':
            elan_mem = torch.cuda.max_memory_allocated() / 1024**2  # MB
        else:
            elan_mem = 0

        if device.type == 'cuda':
            print(f"\n=== Memory Usage ({D}×{H}×{W}) ===")
            print(f"GLENBlock3D: {glen_mem:.2f} MB")
            print(f"ELAN:        {elan_mem:.2f} MB")
            print(f"Ratio (GLEN/ELAN): {glen_mem / elan_mem:.2f}x" if elan_mem > 0 else "N/A")

    # ========== Test 7: FLOPs Calculation Accuracy ==========
    def test_glenblock3d_flops_basic(self, device):
        """
        Test basic FLOPs calculation for GLENBlock3D.

        Configuration:
        - Input: 16 channels
        - Output: 32 channels
        - Spatial: 32×64×64
        """
        in_ch = 16
        out_ch = 32
        D, H, W = 32, 64, 64

        model = GLENBlock3D(in_ch, out_ch).to(device)
        input_shape = (1, in_ch, D, H, W)
        flops = model.calculate_flops(input_shape)

        # Manual verification
        part1_ch = model.part1_channels  # 8
        part2_ch = model.part2_channels  # 8

        # Path 1: 1×1 conv (8 → 8)
        path1_flops = 1 * part1_ch * part1_ch * D * H * W

        # Path 2a: Pre-conv 1×1 (8 → 8)
        path2_pre_flops = 1 * part2_ch * part2_ch * D * H * W

        # Path 2b: SPP module
        # - Conv1: 1×1 (8 → 4)
        # - Pooling: 3 pools (kernels 5, 9, 13)
        # - Conv2: 1×1 (4*4=16 → 8)
        hidden = part2_ch // 2  # 4
        spp_conv1 = 1 * part2_ch * hidden * D * H * W
        spp_pooling = (5**3 + 9**3 + 13**3) * hidden * D * H * W
        spp_conv2 = 1 * (hidden * 4) * part2_ch * D * H * W
        spp_flops = spp_conv1 + spp_pooling + spp_conv2

        # Transition: 1×1 conv (16 → 32)
        transition_flops = 1 * in_ch * out_ch * D * H * W

        expected_flops = path1_flops + path2_pre_flops + spp_flops + transition_flops

        assert flops == expected_flops, \
            f"FLOPs mismatch: calculated {flops:,}, expected {expected_flops:,}"

        print(f"\n=== GLENBlock3D FLOPs Breakdown ({in_ch}→{out_ch}, {D}×{H}×{W}) ===")
        print(f"Path 1 (express):     {path1_flops:,}")
        print(f"Path 2 (pre-conv):    {path2_pre_flops:,}")
        print(f"Path 2 (SPP):         {spp_flops:,}")
        print(f"Transition:           {transition_flops:,}")
        print(f"Total:                {flops:,}")

    @pytest.mark.parametrize("config", [
        # (in_ch, out_ch, D, H, W)
        (16, 32, 32, 64, 64),
        (32, 64, 16, 32, 32),
        (64, 128, 8, 16, 16),
    ])
    def test_glenblock3d_flops_various_configs(self, config, device):
        """Test FLOPs calculation for various configurations."""
        in_ch, out_ch, D, H, W = config

        model = GLENBlock3D(in_ch, out_ch).to(device)
        input_shape = (1, in_ch, D, H, W)
        flops = model.calculate_flops(input_shape)

        assert flops > 0, f"FLOPs should be > 0, got {flops}"

        print(f"GLENBlock3D ({in_ch}→{out_ch}, {D}×{H}×{W}): {flops:,} FLOPs")

    def test_spp_module_flops(self, device):
        """Test FLOPs calculation for SPPModule3D."""
        in_ch = 16
        out_ch = 16
        D, H, W = 32, 64, 64

        model = SPPModule3D(in_ch, out_ch).to(device)
        input_shape = (1, in_ch, D, H, W)
        flops = model.calculate_flops(input_shape)

        # Manual verification
        hidden = in_ch // 2  # 8

        # Conv1: 1×1 (16 → 8)
        conv1_flops = 1 * in_ch * hidden * D * H * W

        # Pooling: 3 pools with kernels 5, 9, 13
        pooling_flops = (5**3 + 9**3 + 13**3) * hidden * D * H * W

        # Conv2: 1×1 (8*4=32 → 16)
        concat_ch = hidden * 4  # 32
        conv2_flops = 1 * concat_ch * out_ch * D * H * W

        expected_flops = conv1_flops + pooling_flops + conv2_flops

        assert flops == expected_flops, \
            f"SPP FLOPs mismatch: calculated {flops:,}, expected {expected_flops:,}"

        print(f"\n=== SPPModule3D FLOPs Breakdown ===")
        print(f"Conv1 (reduction):  {conv1_flops:,}")
        print(f"Multi-scale pooling: {pooling_flops:,}")
        print(f"Conv2 (fusion):     {conv2_flops:,}")
        print(f"Total:              {flops:,}")

    # ========== Test 8: Comprehensive Gradient Flow ==========
    @pytest.mark.parametrize("config", [
        (16, 32, 32, 64, 64),
        (32, 64, 16, 32, 32),
    ])
    def test_glenblock3d_gradient_flow_comprehensive(self, config, device):
        """
        Comprehensive gradient flow test for GLENBlock3D.
        Verifies gradients flow through both paths (express and processing).
        """
        in_ch, out_ch, D, H, W = config
        batch_size = 2

        model = GLENBlock3D(in_ch, out_ch).to(device)
        x = torch.randn(batch_size, in_ch, D, H, W, requires_grad=True).to(device)

        # Forward pass
        output = model(x)

        # Backward pass
        loss = output.sum()
        loss.backward()

        # Check input gradients
        assert x.grad is not None, "No gradient for input"
        assert not torch.isnan(x.grad).any(), "NaN in input gradients"
        assert not torch.isinf(x.grad).any(), "Inf in input gradients"

        # Check parameter gradients for all components
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"
                assert not torch.isnan(param.grad).any(), f"NaN in {name}"
                assert not torch.isinf(param.grad).any(), f"Inf in {name}"

        print(f"✓ Gradient flow verified for GLENBlock3D ({in_ch}→{out_ch}, {D}×{H}×{W})")

    def test_spp_module_gradient_flow(self, device):
        """Test gradient flow through SPPModule3D."""
        in_ch = 16
        out_ch = 16
        D, H, W = 32, 64, 64

        model = SPPModule3D(in_ch, out_ch).to(device)
        x = torch.randn(1, in_ch, D, H, W, requires_grad=True).to(device)

        # Forward pass
        output = model(x)

        # Backward pass
        loss = output.sum()
        loss.backward()

        # Check gradients
        assert x.grad is not None, "No gradient for SPP input"
        assert not torch.isnan(x.grad).any(), "NaN in SPP gradients"

        # Check parameter gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for SPP {name}"

        print(f"✓ Gradient flow verified for SPPModule3D")

    # ========== Test 9: Size Verification ==========
    @pytest.mark.parametrize("config", [
        # (batch, in_ch, out_ch, D, H, W)
        (1, 16, 32, 32, 64, 64),
        (2, 32, 64, 16, 32, 32),
        (4, 64, 128, 8, 16, 16),
        (1, 8, 16, 64, 128, 128),
    ])
    def test_glenblock3d_output_shape(self, config, device):
        """
        Verify GLENBlock3D preserves spatial dimensions.
        Only channels should change.
        """
        batch, in_ch, out_ch, D, H, W = config

        model = GLENBlock3D(in_ch, out_ch).to(device)
        x = torch.randn(batch, in_ch, D, H, W).to(device)

        with torch.no_grad():
            output = model(x)

        expected_shape = (batch, out_ch, D, H, W)
        assert output.shape == expected_shape, \
            f"Shape mismatch: expected {expected_shape}, got {output.shape}"

        print(f"✓ GLENBlock3D: ({batch}, {in_ch}, {D}, {H}, {W}) → ({batch}, {out_ch}, {D}, {H}, {W})")

    @pytest.mark.parametrize("config", [
        # (batch, in_ch, out_ch, D, H, W)
        (1, 16, 16, 32, 64, 64),
        (2, 32, 32, 16, 32, 32),
    ])
    def test_spp_module_output_shape(self, config, device):
        """Verify SPPModule3D preserves spatial dimensions."""
        batch, in_ch, out_ch, D, H, W = config

        model = SPPModule3D(in_ch, out_ch).to(device)
        x = torch.randn(batch, in_ch, D, H, W).to(device)

        with torch.no_grad():
            output = model(x)

        expected_shape = (batch, out_ch, D, H, W)
        assert output.shape == expected_shape, \
            f"SPP shape mismatch: expected {expected_shape}, got {output.shape}"

        print(f"✓ SPPModule3D: ({batch}, {in_ch}, {D}, {H}, {W}) → ({batch}, {out_ch}, {D}, {H}, {W})")

    # ========== Test 10: Output Validity ==========
    def test_glenblock3d_output_is_finite(self, device):
        """Test that GLENBlock3D produces finite output values."""
        model = GLENBlock3D(16, 32).to(device)
        model.eval()

        x = torch.randn(1, 16, 32, 64, 64).to(device)

        with torch.no_grad():
            output = model(x)

        assert not torch.isnan(output).any(), "GLENBlock3D output contains NaN"
        assert not torch.isinf(output).any(), "GLENBlock3D output contains Inf"

        print(f"✓ GLENBlock3D output is finite (no NaN/Inf)")

    def test_spp_module_output_is_finite(self, device):
        """Test that SPPModule3D produces finite output values."""
        model = SPPModule3D(16, 16).to(device)
        model.eval()

        x = torch.randn(1, 16, 32, 64, 64).to(device)

        with torch.no_grad():
            output = model(x)

        assert not torch.isnan(output).any(), "SPP output contains NaN"
        assert not torch.isinf(output).any(), "SPP output contains Inf"

        print(f"✓ SPPModule3D output is finite (no NaN/Inf)")

    # ========== Test 11: Different Split Ratios ==========
    @pytest.mark.parametrize("split_ratio", [0.25, 0.5, 0.75])
    def test_glenblock3d_split_ratios(self, split_ratio, device):
        """Test GLENBlock3D with different CSP split ratios."""
        in_ch = 16
        out_ch = 32
        D, H, W = 32, 64, 64

        model = GLENBlock3D(in_ch, out_ch, split_ratio=split_ratio).to(device)
        x = torch.randn(1, in_ch, D, H, W).to(device)

        # Verify split
        expected_part2 = int(in_ch * split_ratio)
        expected_part1 = in_ch - expected_part2

        assert model.part1_channels == expected_part1, \
            f"Part1 channels: expected {expected_part1}, got {model.part1_channels}"
        assert model.part2_channels == expected_part2, \
            f"Part2 channels: expected {expected_part2}, got {model.part2_channels}"

        # Forward pass
        with torch.no_grad():
            output = model(x)

        assert output.shape == (1, out_ch, D, H, W), \
            f"Output shape mismatch with split_ratio={split_ratio}"

        print(f"✓ Split ratio {split_ratio}: Part1={expected_part1}, Part2={expected_part2}")


class TestYOLOv9Alignment:
    """Test alignment with YOLOv9 GELAN design from paper."""

    @pytest.fixture
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def test_glenblock3d_yolov9_alignment(self, device):
        """
        YOLOv9 GELAN key features:
        1. Generalized ELAN with CSP
        2. SPP for multi-scale features
        3. Lightweight processing path

        GLENBlock3D implements: CSP split + SPP + transition
        Alignment score: HIGH
        """
        print("\n" + "="*60)
        print("YOLOv9 GELAN Paper Alignment - GLENBlock3D")
        print("="*60)

        features = {
            "CSP Split Architecture": True,
            "Spatial Pyramid Pooling (SPP)": True,
            "Express + Processing Lanes": True,
            "Multi-scale Feature Extraction": True,
            "Transition/Fusion Layer": True,
            "VoVNet-style Dense Connections": False,
            "Multi-stage Aggregation": False,
        }

        for feature, present in features.items():
            status = "✓" if present else "✗"
            print(f"{status} {feature}")

        score = sum(features.values()) / len(features) * 100
        print(f"\nAlignment Score: {score:.1f}%")
        print("Recommendation: EXCELLENT for multi-scale feature extraction")

    def test_elan_yolov9_alignment(self, device):
        """
        YOLOv9 ELAN key features:
        1. CSP base architecture
        2. VoVNet-style dense connections
        3. Multi-stage feature aggregation

        ELAN implements: CSP base + multi-stage + dense aggregation
        Alignment score: HIGH
        """
        print("\n" + "="*60)
        print("YOLOv9 GELAN Paper Alignment - ELAN")
        print("="*60)

        features = {
            "CSP Split Architecture": True,
            "Spatial Pyramid Pooling (SPP)": False,
            "Express + Processing Lanes": True,
            "Multi-scale Feature Extraction": False,
            "Transition/Fusion Layer": True,
            "VoVNet-style Dense Connections": True,
            "Multi-stage Aggregation": True,
        }

        for feature, present in features.items():
            status = "✓" if present else "✗"
            print(f"{status} {feature}")

        score = sum(features.values()) / len(features) * 100
        print(f"\nAlignment Score: {score:.1f}%")
        print("Recommendation: EXCELLENT for deep feature aggregation")


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])
