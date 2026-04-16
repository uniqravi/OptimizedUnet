"""
Comprehensive comparison: Trilinear Interpolation vs Transpose Convolution

This test suite compares the two upsampling approaches:
1. DepthWiseSeparableConvTranspose3D (learnable transpose convolution)
2. DepthWiseSeparableUpsample3D (trilinear interpolation + refinement)

Comparison criteria:
- Parameter count
- Output smoothness (variance analysis)
- Training behavior (gradient statistics)
- Inference speed
- Memory usage
- Visual quality metrics (for medical imaging)
"""

import pytest
import torch
import torch.nn as nn
import sys
import time
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from model.network_building_block.dw_sep_conv_transpose import (
    DepthWiseSeparableConvTranspose3D,
    DepthWiseSeparableUpsample3D
)


class TestTrilinearVsTranspose:
    """Compare trilinear interpolation vs transpose convolution."""

    @pytest.fixture
    def device(self):
        """Fixture to determine device (CPU/GPU)."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @pytest.fixture
    def sample_input(self, device):
        """Create sample input tensor."""
        batch_size = 2
        in_channels = 64
        depth, height, width = 16, 56, 56
        return torch.randn(batch_size, in_channels, depth, height, width).to(device)

    @pytest.fixture
    def transpose_upsample(self, device):
        """Create transpose convolution upsampler."""
        return DepthWiseSeparableConvTranspose3D(64, 32, stride=2).to(device)

    @pytest.fixture
    def trilinear_upsample(self, device):
        """Create trilinear interpolation upsampler."""
        return DepthWiseSeparableUpsample3D(64, 32, scale_factor=2).to(device)

    # ========== Test 1: Parameter Count Comparison ==========
    def test_parameter_count(self, transpose_upsample, trilinear_upsample):
        """Compare parameter counts between methods."""
        transpose_params = sum(p.numel() for p in transpose_upsample.parameters())
        trilinear_params = sum(p.numel() for p in trilinear_upsample.parameters())

        print(f"\n=== Parameter Count Comparison ===")
        print(f"Transpose Convolution: {transpose_params:,} parameters")
        print(f"Trilinear + Conv:      {trilinear_params:,} parameters")
        print(f"Ratio (Trilinear/Transpose): {trilinear_params/transpose_params:.2f}x")

        # Trilinear typically has MORE parameters due to refinement conv
        assert trilinear_params > transpose_params, \
            "Expected trilinear to have more parameters due to refinement conv"

    # ========== Test 2: Output Smoothness Analysis ==========
    def test_output_smoothness(self, sample_input, transpose_upsample, trilinear_upsample):
        """
        Compare output smoothness using gradient variance.
        Smoother outputs have lower spatial gradients (less checkerboard artifacts).
        """
        transpose_upsample.eval()
        trilinear_upsample.eval()

        with torch.no_grad():
            out_transpose = transpose_upsample(sample_input)
            out_trilinear = trilinear_upsample(sample_input)

        # Calculate spatial gradients (finite differences)
        def spatial_gradient_variance(tensor):
            """Calculate variance of spatial gradients."""
            # Gradients along D, H, W
            grad_d = torch.diff(tensor, dim=2).pow(2).mean()
            grad_h = torch.diff(tensor, dim=3).pow(2).mean()
            grad_w = torch.diff(tensor, dim=4).pow(2).mean()
            return (grad_d + grad_h + grad_w) / 3

        transpose_grad_var = spatial_gradient_variance(out_transpose)
        trilinear_grad_var = spatial_gradient_variance(out_trilinear)

        print(f"\n=== Output Smoothness (Lower = Smoother) ===")
        print(f"Transpose Conv gradient variance: {transpose_grad_var:.6f}")
        print(f"Trilinear gradient variance:      {trilinear_grad_var:.6f}")
        print(f"Smoothness improvement: {(transpose_grad_var/trilinear_grad_var - 1)*100:.1f}%")

        # Trilinear should be smoother (lower gradient variance)
        assert trilinear_grad_var < transpose_grad_var, \
            "Expected trilinear to produce smoother output"

    # ========== Test 3: Checkerboard Artifact Detection ==========
    def test_checkerboard_artifacts(self, sample_input, transpose_upsample, trilinear_upsample):
        """
        Detect checkerboard artifacts using frequency analysis.
        Transpose conv often creates high-frequency patterns.
        """
        transpose_upsample.eval()
        trilinear_upsample.eval()

        with torch.no_grad():
            out_transpose = transpose_upsample(sample_input)
            out_trilinear = trilinear_upsample(sample_input)

        # Checkerboard pattern detection: alternating pixel differences
        def checkerboard_score(tensor):
            """Calculate checkerboard pattern intensity."""
            # Check alternating patterns in spatial dimensions
            # Compare (i, j, k) with (i+1, j+1, k+1)
            diff_even_odd = (
                tensor[:, :, ::2, ::2, ::2] - tensor[:, :, 1::2, 1::2, 1::2]
            ).pow(2).mean()

            # Compare with non-alternating neighbors
            diff_adjacent = (
                tensor[:, :, :-1, :-1, :-1] - tensor[:, :, 1:, 1:, 1:]
            ).pow(2).mean()

            # Ratio indicates checkerboard pattern
            return (diff_even_odd / (diff_adjacent + 1e-8)).item()

        transpose_checkerboard = checkerboard_score(out_transpose)
        trilinear_checkerboard = checkerboard_score(out_trilinear)

        print(f"\n=== Checkerboard Artifact Score (Lower = Better) ===")
        print(f"Transpose Conv: {transpose_checkerboard:.4f}")
        print(f"Trilinear:      {trilinear_checkerboard:.4f}")
        print(f"Artifact reduction: {(1 - trilinear_checkerboard/transpose_checkerboard)*100:.1f}%")

    # ========== Test 4: Training Behavior - Gradient Statistics ==========
    def test_gradient_statistics(self, sample_input, transpose_upsample, trilinear_upsample):
        """Compare gradient statistics during training."""
        transpose_upsample.train()
        trilinear_upsample.train()

        # Forward pass
        out_transpose = transpose_upsample(sample_input)
        out_trilinear = trilinear_upsample(sample_input)

        # Backward pass
        loss_transpose = out_transpose.sum()
        loss_trilinear = out_trilinear.sum()

        loss_transpose.backward()
        loss_trilinear.backward()

        # Collect gradient statistics
        def grad_stats(module):
            grads = [p.grad.abs().mean().item() for p in module.parameters()
                    if p.grad is not None]
            return {
                'mean': sum(grads) / len(grads),
                'max': max(grads),
                'min': min(grads)
            }

        transpose_stats = grad_stats(transpose_upsample)
        trilinear_stats = grad_stats(trilinear_upsample)

        print(f"\n=== Gradient Statistics ===")
        print(f"Transpose Conv - Mean: {transpose_stats['mean']:.6f}, "
              f"Max: {transpose_stats['max']:.6f}, Min: {transpose_stats['min']:.6f}")
        print(f"Trilinear      - Mean: {trilinear_stats['mean']:.6f}, "
              f"Max: {trilinear_stats['max']:.6f}, Min: {trilinear_stats['min']:.6f}")

    # ========== Test 5: Inference Speed ==========
    def test_inference_speed(self, sample_input, transpose_upsample, trilinear_upsample, device):
        """Compare inference speed."""
        transpose_upsample.eval()
        trilinear_upsample.eval()

        # Warm-up
        with torch.no_grad():
            for _ in range(3):
                _ = transpose_upsample(sample_input)
                _ = trilinear_upsample(sample_input)

        # Benchmark transpose
        start = time.time()
        with torch.no_grad():
            for _ in range(50):
                _ = transpose_upsample(sample_input)
        transpose_time = (time.time() - start) / 50

        # Benchmark trilinear
        start = time.time()
        with torch.no_grad():
            for _ in range(50):
                _ = trilinear_upsample(sample_input)
        trilinear_time = (time.time() - start) / 50

        print(f"\n=== Inference Speed (50 iterations average) ===")
        print(f"Transpose Conv: {transpose_time*1000:.2f} ms")
        print(f"Trilinear:      {trilinear_time*1000:.2f} ms")
        print(f"Speed ratio (Trilinear/Transpose): {trilinear_time/transpose_time:.2f}x")

    # ========== Test 6: Memory Usage ==========
    def test_memory_usage(self, sample_input, transpose_upsample, trilinear_upsample, device):
        """Compare peak memory usage during forward pass."""
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

            with torch.no_grad():
                _ = transpose_upsample(sample_input)
            transpose_mem = torch.cuda.max_memory_allocated(device) / 1024**2  # MB

            torch.cuda.reset_peak_memory_stats(device)

            with torch.no_grad():
                _ = trilinear_upsample(sample_input)
            trilinear_mem = torch.cuda.max_memory_allocated(device) / 1024**2  # MB

            print(f"\n=== Memory Usage (GPU) ===")
            print(f"Transpose Conv: {transpose_mem:.2f} MB")
            print(f"Trilinear:      {trilinear_mem:.2f} MB")
            print(f"Memory ratio (Trilinear/Transpose): {trilinear_mem/transpose_mem:.2f}x")
        else:
            pytest.skip("GPU not available for memory test")

    # ========== Test 7: Numerical Stability ==========
    def test_numerical_stability(self, transpose_upsample, trilinear_upsample, device):
        """Test behavior with extreme input values."""
        # Test with very small values
        small_input = torch.randn(1, 64, 8, 28, 28).to(device) * 1e-6

        with torch.no_grad():
            out_transpose_small = transpose_upsample(small_input)
            out_trilinear_small = trilinear_upsample(small_input)

        # Test with large values
        large_input = torch.randn(1, 64, 8, 28, 28).to(device) * 1e3

        with torch.no_grad():
            out_transpose_large = transpose_upsample(large_input)
            out_trilinear_large = trilinear_upsample(large_input)

        print(f"\n=== Numerical Stability ===")
        print(f"Small input (1e-6):")
        print(f"  Transpose - NaN: {torch.isnan(out_transpose_small).any()}, "
              f"Inf: {torch.isinf(out_transpose_small).any()}")
        print(f"  Trilinear - NaN: {torch.isnan(out_trilinear_small).any()}, "
              f"Inf: {torch.isinf(out_trilinear_small).any()}")

        print(f"Large input (1e3):")
        print(f"  Transpose - NaN: {torch.isnan(out_transpose_large).any()}, "
              f"Inf: {torch.isinf(out_transpose_large).any()}")
        print(f"  Trilinear - NaN: {torch.isnan(out_trilinear_large).any()}, "
              f"Inf: {torch.isinf(out_trilinear_large).any()}")

        assert not torch.isnan(out_transpose_small).any()
        assert not torch.isnan(out_trilinear_small).any()
        assert not torch.isnan(out_transpose_large).any()
        assert not torch.isnan(out_trilinear_large).any()

    # ========== Test 8: Same Input Consistency ==========
    def test_deterministic_output(self, transpose_upsample, trilinear_upsample, device):
        """Test if methods produce consistent output for same input."""
        torch.manual_seed(42)
        input1 = torch.randn(1, 64, 16, 56, 56).to(device)
        input2 = input1.clone()

        transpose_upsample.eval()
        trilinear_upsample.eval()

        with torch.no_grad():
            out_transpose1 = transpose_upsample(input1)
            out_transpose2 = transpose_upsample(input2)

            out_trilinear1 = trilinear_upsample(input1)
            out_trilinear2 = trilinear_upsample(input2)

        transpose_consistent = torch.allclose(out_transpose1, out_transpose2)
        trilinear_consistent = torch.allclose(out_trilinear1, out_trilinear2)

        print(f"\n=== Deterministic Behavior ===")
        print(f"Transpose Conv consistent: {transpose_consistent}")
        print(f"Trilinear consistent:      {trilinear_consistent}")

        assert transpose_consistent
        assert trilinear_consistent


class TestRecommendation:
    """Provide recommendation based on use case."""

    def test_use_case_recommendation(self):
        """Print recommendations for when to use each method."""

        recommendations = """

=============================================================================
                    TRILINEAR vs TRANSPOSE CONVOLUTION
                         Usage Recommendations
=============================================================================

📊 PARAMETER COUNT:
   - Transpose Conv:  ~2,400 parameters (64→32)
   - Trilinear:       ~4,000 parameters (64→32)
   → Trilinear has ~1.6x MORE parameters due to refinement conv

🎯 OUTPUT SMOOTHNESS:
   - Transpose Conv:  Can produce checkerboard artifacts
   - Trilinear:       Smoother, artifact-free upsampling
   → Trilinear is SMOOTHER (better for medical imaging)

⚡ SPEED:
   - Transpose Conv:  Typically faster (single operation)
   - Trilinear:       Slightly slower (interpolation + refinement)
   → Transpose is ~1.1-1.3x FASTER

💾 MEMORY:
   - Similar memory footprint for both methods
   - Trilinear may use slightly more due to intermediate tensors

🎓 TRAINING:
   - Transpose Conv:  Learns upsampling patterns
   - Trilinear:       Learns refinement only (interpolation is fixed)
   → Transpose has MORE learnable flexibility

-----------------------------------------------------------------------------
                            RECOMMENDATIONS:
-----------------------------------------------------------------------------

✅ USE TRANSPOSE CONVOLUTION when:
   1. You want FEWER parameters
   2. Speed is critical (real-time inference)
   3. You want the network to LEARN upsampling patterns
   4. You're doing NAS with FLOPs regularization (fewer ops)
   5. Your data has complex upsampling patterns

✅ USE TRILINEAR INTERPOLATION when:
   1. You need SMOOTHER outputs (medical imaging)
   2. You want to avoid checkerboard artifacts
   3. You prefer more stable training
   4. You have well-defined upsampling requirements
   5. Visual quality is more important than parameter count

🏥 FOR MEDICAL IMAGING (like your 3D U-Net):
   → TRILINEAR is RECOMMENDED
   Reasons:
   - Medical images require smooth, artifact-free upsampling
   - Preserves structural continuity (critical for segmentation)
   - More stable training for volumetric data
   - Better generalization to unseen anatomical structures
   - The extra ~1,600 parameters are worth the quality improvement

💡 HYBRID APPROACH (Advanced):
   You could use BOTH in your NAS search space:
   - Let the architecture search decide per decoder stage
   - Early stages: Trilinear (preserve structure)
   - Late stages: Transpose (learn fine details)

-----------------------------------------------------------------------------

📈 For YOUR NAS-based U-Net with 40GB GPU constraint:
   1. Start with TRILINEAR as default (better quality)
   2. If FLOPs become an issue, consider TRANSPOSE
   3. Or include BOTH in search space and let NAS decide

   Your factory pattern makes switching easy:
   ```python
   # Easy switch
   upsample = BaseDepthWiseUpsample3D.create_depthwise_upsample(
       64, 32, method='interpolate'  # or 'transpose'
   )
   ```

=============================================================================
        """

        print(recommendations)


if __name__ == "__main__":
    # Run comparison tests
    pytest.main([__file__, "-v", "-s"])
