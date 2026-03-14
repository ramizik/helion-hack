from typing import TypedDict, TypeVar
import torch

# Type alias for the 4 input tensors: (k, w, u, g)
# k = keys [B, T, H, K], w = WY-transformed keys [B, T, H, K],
# u = WY-transformed values [B, T, H, V], g = gating/decay values [B, T, H]
input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor])

# Type alias for the 2 output tensors: (h, v_new)
# h = accumulated hidden states per chunk [B, NT, H, K, V],
# v_new = delta-rule corrected values [B, T, H, V]
output_t = TypeVar("output_t", bound=tuple[torch.Tensor, torch.Tensor])

# TestSpec defines the shape parameters and random seed for generating test cases
class TestSpec(TypedDict):
    B: int    # Batch size (number of independent sequences)
    T: int    # Total sequence length (must be divisible by chunk size 64)
    H: int    # Number of attention heads (each head has its own hidden state)
    K: int    # Key/query dimension per head
    V: int    # Value dimension per head
    seed: int # Random seed for reproducible test input generation
