# TypedDict lets us define a dict with specific typed keys; TypeVar defines generic type aliases
from typing import TypedDict, TypeVar
import torch

# input_t is a type alias for a tuple of 3 tensors: (x, x_q, x_s)
# x = raw input data, x_q = pre-allocated output for quantized values, x_s = pre-allocated output for scales
input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor, torch.Tensor])

# output_t is a type alias for a tuple of 2 tensors: (x_q, x_s)
# x_q = the quantized values, x_s = the per-group scaling factors used during quantization
output_t = TypeVar("output_t", bound=tuple[torch.Tensor, torch.Tensor])

# TestSpec defines the shape/config parameters for one test case
class TestSpec(TypedDict):
    num_tokens: int    # Number of rows (e.g., tokens in a sequence batch), often called N
    hidden_dim: int    # Number of columns per row (e.g., model hidden size like 7168)
    group_size: int    # How many elements share one scale factor (e.g., 128)
    seed: int          # Random seed for reproducible input generation
