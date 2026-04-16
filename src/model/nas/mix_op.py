# src/model/nas/mix_op.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

Shape5D = Tuple[int, int, int, int, int]
StrideType = Union[int, Tuple[int, int, int]]

# Import helper functions for shape calculation
try:
    from model.nas.nas_helper import conv3d_output_shape, convtranspose3d_output_shape, ensure_tuple3
    HAS_SHAPE_HELPERS = True
except ImportError:
    HAS_SHAPE_HELPERS = False


@dataclass(frozen=True)
class OperationChoice:
  """
  Represents a candidate operation in the search space.

  Simplified design: Only needs name, factory, and optional kwargs.
  FLOPs calculation is handled by the operation's instance method.

  Args:
      name: Human-readable name for this operation
      factory: Callable that creates the operation (e.g., SeEncoderStage)
      kwargs: Additional kwargs to pass to factory
  """
  name: str
  factory: Callable[..., nn.Module]
  kwargs: dict[str, Any] = field(default_factory=dict)

  def build(self, in_channels: int, out_channels: int, stride: StrideType) -> nn.Module:
      """Build (instantiate) the operation with given parameters."""
      return self.factory(in_channels, out_channels, stride=stride, **self.kwargs)


class MixedOp(nn.Module):
  def __init__(
      self,
      in_channels: int,
      out_channels: int,
      stride: StrideType,
      candidates: Sequence[OperationChoice],
      *,
      hard_sample: bool = False,
  ) -> None:
      super().__init__()
      if not candidates:
          raise ValueError("MixedOp requires at least one candidate operation.")
      self.in_channels = in_channels
      self.out_channels = out_channels
      self.stride = stride
      self.candidates: List[OperationChoice] = list(candidates)
      self.ops = nn.ModuleList(
          choice.build(in_channels, out_channels, stride) for choice in self.candidates
      )
      self.alphas = nn.Parameter(torch.zeros(len(self.ops)))
      self.hard_sample = hard_sample

  def forward(self, x: torch.Tensor, tau: float = 1.0, **op_kwargs: Any) -> torch.Tensor:
      weights = F.gumbel_softmax(self.alphas, tau=tau, hard=self.hard_sample)
      out: Optional[torch.Tensor] = None
      for weight, op in zip(weights, self.ops):
          candidate = op(x, **op_kwargs) if op_kwargs else op(x)
          candidate = candidate * weight
          out = candidate if out is None else out + candidate
      if out is None:
          raise RuntimeError("MixedOp produced no output tensor.")
      return out

  def expected_flops_and_output_shape(
      self,
      input_shape: Shape5D,
      **op_kwargs: Any,
  ) -> Tuple[torch.Tensor, Shape5D]:
      """
      Calculate expected FLOPs and output shape using ONLY instance methods.

      This is simpler and more consistent - each operation knows how to calculate
      its own FLOPs via its calculate_flops() instance method.

      Args:
          input_shape: Input tensor shape (B, C, D, H, W)
          **op_kwargs: Optional kwargs (e.g., target_shape for decoder)

      Returns:
          (expected_flops, output_shape): Expected FLOPs as differentiable tensor,
                                          and estimated output shape tuple
      """
      probs = F.softmax(self.alphas, dim=0)
      device = probs.device
      dtype = probs.dtype
      total = torch.zeros((), device=device, dtype=dtype)
      next_shape: Optional[Shape5D] = None

      # Simplified: Use ONLY instance methods
      for prob, op, choice in zip(probs, self.ops, self.candidates):
          # 1. Get FLOPs using instance method (required for all operations)
          if not hasattr(op, 'calculate_flops'):
              raise RuntimeError(
                  f"Operation '{choice.name}' must implement calculate_flops() method. "
                  f"All operations in NAS search space must have this method."
              )
          flops = op.calculate_flops(input_shape)

          # 2. Estimate output shape (simple stride-based estimation)
          # Check if it's a decoder/transpose operation
          is_transpose = 'decoder' in choice.name.lower() or 'transpose' in choice.name.lower()

          # Use target_shape from op_kwargs if provided (for decoder upsampling)
          if 'target_shape' in op_kwargs:
              target_shape = op_kwargs['target_shape']
              shape = (input_shape[0], self.out_channels, *target_shape)
          else:
              shape = self._estimate_output_shape(input_shape, self.stride, is_transpose)

          # 3. Accumulate weighted FLOPs
          total = total + prob * torch.as_tensor(flops, device=device, dtype=dtype)
          if next_shape is None:
              next_shape = shape

      if next_shape is None:
          raise RuntimeError("Failed to derive next tensor shape for MixedOp.")
      return total, next_shape

  def _estimate_output_shape(self, input_shape: Shape5D, stride: StrideType, is_transpose: bool = False) -> Shape5D:
      """
      Estimate output shape based on stride.

      Args:
          input_shape: Input tensor shape (B, C, D, H, W)
          stride: Stride value (int or tuple)
          is_transpose: True for transposed conv (upsampling), False for regular conv (downsampling)

      Returns:
          Estimated output shape (B, C', D', H', W')
      """
      batch, channels, d, h, w = input_shape
      stride_tuple = ensure_tuple3(stride) if HAS_SHAPE_HELPERS else (
          (stride, stride, stride) if isinstance(stride, int) else stride
      )

      if is_transpose:
          # Transposed convolution: upsampling
          # Simplified formula: output = input * stride (assuming kernel=stride, padding=0)
          d_out = d * stride_tuple[0]
          h_out = h * stride_tuple[1]
          w_out = w * stride_tuple[2]
      else:
          # Regular convolution: downsampling
          # Simplified formula: output = input // stride
          d_out = d // stride_tuple[0]
          h_out = h // stride_tuple[1]
          w_out = w // stride_tuple[2]

      return (batch, self.out_channels, d_out, h_out, w_out)

  def calculate_total_flops(self, input_shape: Shape5D, **op_kwargs: Any) -> Tuple[float, Shape5D]:
      """
      Calculate TOTAL FLOPs of ALL operations in this MixedOp.

      This sums the FLOPs of all candidate operations, representing the total
      computational cost if all operations were executed.

      Args:
          input_shape: Input tensor shape (B, C, D, H, W)
          **op_kwargs: Optional kwargs (e.g., target_shape for decoder)

      Returns:
          (total_flops, output_shape): Total FLOPs of all operations as float,
                                       and estimated output shape tuple
      """
      total_flops = 0.0
      output_shape: Optional[Shape5D] = None

      for op, choice in zip(self.ops, self.candidates):
          # Calculate FLOPs for each operation
          if not hasattr(op, 'calculate_flops'):
              raise RuntimeError(
                  f"Operation '{choice.name}' must implement calculate_flops() method."
              )
          flops = op.calculate_flops(input_shape)
          total_flops += float(flops)

          # Use first operation's output shape as representative
          if output_shape is None:
              is_transpose = 'decoder' in choice.name.lower() or 'transpose' in choice.name.lower()
              if 'target_shape' in op_kwargs:
                  target_shape = op_kwargs['target_shape']
                  output_shape = (input_shape[0], self.out_channels, *target_shape)
              else:
                  output_shape = self._estimate_output_shape(input_shape, self.stride, is_transpose)

      if output_shape is None:
          raise RuntimeError("Failed to derive output shape for MixedOp.")

      return total_flops, output_shape

  def get_probabilities(self) -> torch.Tensor:
      return F.softmax(self.alphas, dim=0)

  def get_selected_op_name(self) -> str:
      idx = int(self.alphas.argmax().item())
      return self.candidates[idx].name

  def describe_candidates(self) -> list[dict[str, float]]:
      """
      Return candidate names and current selection probabilities.
      """
      probs = self.get_probabilities()
      return [
          {
              "name": choice.name,
              "probability": float(probs[idx].item()),
          }
          for idx, choice in enumerate(self.candidates)
      ]

  def arch_parameters(self) -> Iterable[nn.Parameter]:
      yield self.alphas

  def num_candidates(self) -> int:
      return len(self.ops)
