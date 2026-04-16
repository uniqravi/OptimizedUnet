"""
Helper functions for NAS operations.

This module contains utility functions for calculating output shapes and FLOPs
for various neural network operations in the NAS supernet.
"""

import math
from typing import TypeVar


T = TypeVar('T')
Shape5D = tuple[T, T, T, T, T]
_scale_or_tuple_3t = T | tuple[T, T, T]
_tuple_3t = tuple[T, T, T]

_int_scale_or_tuple_3t = _scale_or_tuple_3t[int]
_int_tuple_3t = _tuple_3t[int]
_int_shape_5d = Shape5D[int]

def ensure_tuple3(value: _int_scale_or_tuple_3t) -> tuple[int, ...] | tuple[int, int, int]:
    """
    Convert stride value to 3-tuple format.

    Args:
        value: Stride as int or tuple of 3 ints

    Returns:
        Tuple of 3 integers (stride_d, stride_h, stride_w)

    Raises:
        ValueError: If tuple doesn't have exactly 3 elements
    """
    if isinstance(value, tuple):
        if len(value) != 3:
            raise ValueError(f"Expected triple stride, got {value}.")
        return tuple(int(v) for v in value)
    ivalue = int(value)
    return ivalue, ivalue, ivalue


def stride_to_int(value: _int_scale_or_tuple_3t) -> int:
    """
    Convert stride to single integer (requires uniform stride).

    Args:
        value: Stride as int or tuple of 3 ints

    Returns:
        Integer stride value

    Raises:
        ValueError: If tuple has non-uniform values
    """
    if isinstance(value, tuple):
        if len(set(value)) != 1:
            raise ValueError(f"Operation expects uniform stride; received {value}.")
        return int(value[0])
    return int(value)


def conv3d_output_shape(
    input_shape: Shape5D,
    out_channels: int,
    kernel: _int_tuple_3t,
    stride: _int_tuple_3t,
    padding: _int_tuple_3t,
    dilation: _int_tuple_3t = (1, 1, 1),
) -> Shape5D:
    """
    Calculate output shape of a 3D convolution operation.

    Args:
        input_shape: Input tensor shape (B, C, D, H, W)
        out_channels: Number of output channels
        kernel: Kernel size (kd, kh, kw)
        stride: Stride (sd, sh, sw)
        padding: Padding (pd, ph, pw)
        dilation: Dilation (dd, dh, dw)

    Returns:
        Output shape (B, out_channels, D_out, H_out, W_out)
    """
    _, _, d, h, w = input_shape
    kd, kh, kw = kernel
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    d_out = math.floor((d + 2 * pd - dd * (kd - 1) - 1) / sd + 1)
    h_out = math.floor((h + 2 * ph - dh * (kh - 1) - 1) / sh + 1)
    w_out = math.floor((w + 2 * pw - dw * (kw - 1) - 1) / sw + 1)
    return input_shape[0], out_channels, d_out, h_out, w_out


def convtranspose3d_output_shape(
    input_shape: _int_shape_5d,
    out_channels: int,
    kernel: _int_tuple_3t,
    stride: _int_tuple_3t,
    padding: _int_tuple_3t,
    output_padding: _int_tuple_3t = (0, 0, 0),
) -> Shape5D:
    """
    Calculate output shape of a 3D transposed convolution operation.

    Args:
        input_shape: Input tensor shape (B, C, D, H, W)
        out_channels: Number of output channels
        kernel: Kernel size (kd, kh, kw)
        stride: Stride (sd, sh, sw)
        padding: Padding (pd, ph, pw)
        output_padding: Output padding (opd, oph, opw)

    Returns:
        Output shape (B, out_channels, D_out, H_out, W_out)
    """
    _, _, d, h, w = input_shape
    kd, kh, kw = kernel
    sd, sh, sw = stride
    pd, ph, pw = padding
    opd, oph, opw = output_padding
    d_out = (d - 1) * sd - 2 * pd + kd + opd
    h_out = (h - 1) * sh - 2 * ph + kh + oph
    w_out = (w - 1) * sw - 2 * pw + kw + opw
    return input_shape[0], out_channels, d_out, h_out, w_out


def conv3d_flops(
    in_channels: int,
    out_channels: int,
    kernel: _int_tuple_3t,
    output_shape: _int_shape_5d,
    groups: int = 1,
) -> float:
    """
    Calculate FLOPs for a 3D convolution operation.

    FLOPs = 2 * (in_channels / groups) * kernel_size * out_channels * output_volume

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel: Kernel size (kd, kh, kw)
        output_shape: Output tensor shape (B, C, D, H, W)
        groups: Number of groups for grouped convolution

    Returns:
        Total FLOPs as float
    """
    kd, kh, kw = kernel
    _, _, d, h, w = output_shape
    kernel_mul = (in_channels // groups) * kd * kh * kw
    return 2.0 * kernel_mul * out_channels * d * h * w


def squeeze_excitation_flops(channels: int, reduction: int) -> float:
    """
    Calculate FLOPs for Squeeze-Excitation block.

    SE block has two 1x1x1 convolutions:
    - Squeeze: channels -> channels/reduction
    - Excitation: channels/reduction -> channels

    Args:
        channels: Number of channels
        reduction: Reduction ratio

    Returns:
        Total FLOPs as float
    """
    reduced = max(1, channels // reduction)
    return 2.0 * channels * reduced
