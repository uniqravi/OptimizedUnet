from typing import TypeVar


T = TypeVar('T')
Shape5D = tuple[int, int, int, int, int]
_scale_or_tuple_3t = int | tuple[int, int, int]
_tuple_3t = tuple[int, int, int]

int_scale_or_tuple_3t = _scale_or_tuple_3t
int_tuple_3t = _tuple_3t
int_shape_5d = Shape5D