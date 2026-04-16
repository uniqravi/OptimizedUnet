"""
ONNX Runtime Inference: Fast and optimized inference using ONNX Runtime.

Provides utilities for running inference with ONNX models on CPU or GPU.
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import time


class ONNXInferenceEngine:
    """ONNX Runtime inference engine for medical image segmentation."""

    def __init__(
        self,
        onnx_path: Path | str,
        use_gpu: bool = False,
        num_threads: Optional[int] = None,
    ):
        """
        Initialize ONNX inference engine.

        Args:
            onnx_path: Path to ONNX model file
            use_gpu: Whether to use GPU for inference (requires onnxruntime-gpu)
            num_threads: Number of CPU threads for inference (None = auto)

        Example:
            >>> engine = ONNXInferenceEngine("model.onnx", use_gpu=True)
            >>> prediction = engine.predict(image_array)
        """
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime is required for ONNX inference.\n"
                "Install with: pip install onnxruntime  (CPU)\n"
                "          or: pip install onnxruntime-gpu  (GPU)"
            )

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

        print(f"\n{'='*80}")
        print(f" Initializing ONNX Inference Engine")
        print(f"{'='*80}")
        print(f"  Model: {self.onnx_path}")
        print(f"  Use GPU: {use_gpu}")

        # Set session options
        sess_options = ort.SessionOptions()
        if num_threads is not None:
            sess_options.intra_op_num_threads = num_threads
            sess_options.inter_op_num_threads = num_threads
            print(f"  CPU threads: {num_threads}")

        # Optimize for performance
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        # Set providers (GPU or CPU)
        if use_gpu:
            providers = [
                ('CUDAExecutionProvider', {
                    'device_id': 0,
                    'arena_extend_strategy': 'kSameAsRequested',
                    'gpu_mem_limit': 2 * 1024 * 1024 * 1024,  # 2GB
                    'cudnn_conv_algo_search': 'EXHAUSTIVE',
                }),
                'CPUExecutionProvider'  # Fallback
            ]
        else:
            providers = ['CPUExecutionProvider']

        # Create inference session
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=providers
        )

        # Get model info
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_shape = self.session.get_outputs()[0].shape

        print(f"  Input: {self.input_name} {self.input_shape}")
        print(f"  Output: {self.output_name} {self.output_shape}")
        print(f"  Provider: {self.session.get_providers()[0]}")
        print(f"  ✓ Engine initialized")
        print(f"{'='*80}\n")

    def predict(
        self,
        image: np.ndarray,
        return_probabilities: bool = False,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """
        Run inference on input image.

        Args:
            image: Input image array
                   - Single image: (C, D, H, W) or (1, C, D, H, W)
                   - Batch: (B, C, D, H, W)
            return_probabilities: If True, return class probabilities instead of labels
            batch_size: Process in batches if input batch is large (for memory efficiency)

        Returns:
            Segmentation mask:
                - If return_probabilities=False: (B, D, H, W) with class indices
                - If return_probabilities=True: (B, num_classes, D, H, W) with probabilities

        Example:
            >>> image = np.random.randn(1, 1, 64, 128, 128)  # (B, C, D, H, W)
            >>> mask = engine.predict(image)  # (B, D, H, W)
            >>> probs = engine.predict(image, return_probabilities=True)  # (B, 2, D, H, W)
        """
        # Ensure input has batch dimension
        if image.ndim == 4:
            image = image[np.newaxis, ...]  # (C, D, H, W) → (1, C, D, H, W)

        # Convert to float32
        image = image.astype(np.float32)

        # Run inference
        if batch_size is None or image.shape[0] <= batch_size:
            # Single batch inference
            outputs = self.session.run(
                [self.output_name],
                {self.input_name: image}
            )[0]
        else:
            # Multi-batch inference
            outputs = []
            for i in range(0, image.shape[0], batch_size):
                batch = image[i:i+batch_size]
                batch_output = self.session.run(
                    [self.output_name],
                    {self.input_name: batch}
                )[0]
                outputs.append(batch_output)
            outputs = np.concatenate(outputs, axis=0)

        # outputs shape: (B, num_classes, D, H, W)

        if return_probabilities:
            # Apply softmax to get probabilities
            outputs = self._softmax(outputs, axis=1)
            return outputs
        else:
            # Get class labels
            labels = np.argmax(outputs, axis=1)  # (B, D, H, W)
            return labels

    def predict_with_timing(
        self,
        image: np.ndarray,
        return_probabilities: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Run inference and measure timing.

        Args:
            image: Input image array
            return_probabilities: If True, return probabilities instead of labels

        Returns:
            Tuple of (prediction, timing_dict)
                timing_dict contains: preprocessing_ms, inference_ms, postprocessing_ms, total_ms

        Example:
            >>> mask, timing = engine.predict_with_timing(image)
            >>> print(f"Inference took {timing['inference_ms']:.2f} ms")
        """
        start_total = time.time()

        # Preprocessing
        start_preprocess = time.time()
        if image.ndim == 4:
            image = image[np.newaxis, ...]
        image = image.astype(np.float32)
        preprocess_time = (time.time() - start_preprocess) * 1000

        # Inference
        start_inference = time.time()
        outputs = self.session.run(
            [self.output_name],
            {self.input_name: image}
        )[0]
        inference_time = (time.time() - start_inference) * 1000

        # Postprocessing
        start_postprocess = time.time()
        if return_probabilities:
            outputs = self._softmax(outputs, axis=1)
        else:
            outputs = np.argmax(outputs, axis=1)
        postprocess_time = (time.time() - start_postprocess) * 1000

        total_time = (time.time() - start_total) * 1000

        timing = {
            'preprocessing_ms': preprocess_time,
            'inference_ms': inference_time,
            'postprocessing_ms': postprocess_time,
            'total_ms': total_time,
        }

        return outputs, timing

    @staticmethod
    def _softmax(x: np.ndarray, axis: int = 1) -> np.ndarray:
        """Compute softmax along specified axis."""
        exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
        return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

    def warmup(self, num_iterations: int = 10) -> float:
        """
        Warmup the inference engine by running dummy inputs.

        Args:
            num_iterations: Number of warmup iterations

        Returns:
            Average inference time in milliseconds

        Example:
            >>> avg_time = engine.warmup(10)
            >>> print(f"Warmup complete, avg time: {avg_time:.2f} ms")
        """
        print(f"Warming up ONNX engine ({num_iterations} iterations)...")

        # Create dummy input matching model's input shape
        dummy_shape = list(self.input_shape)
        for i, dim in enumerate(dummy_shape):
            if isinstance(dim, str) or dim is None:
                # Dynamic dimension, use a default value
                dummy_shape[i] = 1 if i == 0 else 64  # Batch=1, others=64

        dummy_input = np.random.randn(*dummy_shape).astype(np.float32)

        # Warmup iterations
        times = []
        for _ in range(num_iterations):
            start = time.time()
            self.session.run(
                [self.output_name],
                {self.input_name: dummy_input}
            )
            times.append((time.time() - start) * 1000)

        avg_time = np.mean(times)
        print(f"  ✓ Warmup complete! Avg time: {avg_time:.2f} ms")
        return avg_time

    def get_model_info(self) -> Dict[str, Any]:
        """Get detailed model information."""
        return {
            'model_path': str(self.onnx_path),
            'input_name': self.input_name,
            'output_name': self.output_name,
            'input_shape': self.input_shape,
            'output_shape': self.output_shape,
            'providers': self.session.get_providers(),
            'profiling_enabled': self.session.get_profiling_start_time_ns() > 0,
        }

    def __repr__(self) -> str:
        return (
            f"ONNXInferenceEngine(\n"
            f"  model={self.onnx_path.name},\n"
            f"  input={self.input_name}{self.input_shape},\n"
            f"  output={self.output_name}{self.output_shape},\n"
            f"  provider={self.session.get_providers()[0]}\n"
            f")"
        )
