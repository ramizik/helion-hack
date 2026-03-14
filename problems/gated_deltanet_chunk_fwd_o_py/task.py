from typing import TypedDict, TypeVar
import torch

# Type alias for the 5-tensor input tuple: (q, k, v_new, h, g)
# q: query tensor [B, T, H, K] — queries for each token across batches, time steps, heads, and key dim
# k: key tensor [B, T, H, K] — keys for each token, same shape as q
# v_new: delta-rule-corrected values [B, T, H, V] — values after subtracting the state contribution (from Problem 3)
# h: accumulated hidden state per chunk [B, NT, H, K, V] — the inter-chunk recurrent state (K x V matrix per head)
# g: gating/decay values [B, T, H] — always negative so exp(g) is in (0, 1], controls how much past info decays
input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor])

# Type alias for the single output tensor: the final output [B, T, H, V]
output_t = TypeVar("output_t", bound=torch.Tensor)

# TestSpec defines the shape parameters and random seed for generating test inputs:
class TestSpec(TypedDict):
    B: int    # Batch size — number of independent sequences processed in parallel
    T: int    # Total sequence length — must be divisible by CHUNK_SIZE (64)
    H: int    # Number of attention heads — each head operates independently
    K: int    # Key/query dimension — size of each key and query vector
    V: int    # Value dimension — size of each value vector (can differ from K)
    seed: int # Random seed — ensures reproducible input generation for testing
