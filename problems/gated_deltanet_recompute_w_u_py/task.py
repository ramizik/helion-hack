# Type definitions for the Gated DeltaNet WY Transform (recompute_w_u) problem.
# This problem computes transformed keys (w) and values (u) using two batched
# matrix multiplications per chunk, as part of the WY representation from the
# Gated DeltaNet paper (Section 2.2, Equations 4-7).

from typing import TypedDict, TypeVar
import torch

# input_t: The 5 input tensors the kernel receives:
#   k     - keys tensor          [B, T, H, K]  (B=batch, T=seq_len, H=heads, K=key_dim)
#   v     - values tensor        [B, T, H, V]  (V=value_dim, may differ from K)
#   beta  - writing strength     [B, T, H]     (scalar per position, controls how much to write)
#   A     - WY transform matrix  [B, T, H, 64] (lower-triangular matrix from UT transform, 64=chunk_size)
#   g     - gating/decay values  [B, T, H]     (always negative, so exp(g) in (0,1] acts as decay)
input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor])

# output_t: The 2 output tensors the kernel produces:
#   w - transformed keys   [B, T, H, K]  (result of A @ (k * beta * exp(g)))
#   u - transformed values [B, T, H, V]  (result of A @ (v * beta))
output_t = TypeVar("output_t", bound=tuple[torch.Tensor, torch.Tensor])

# TestSpec: Describes one test case's dimensions and random seed.
class TestSpec(TypedDict):
    B: int    # Batch size (number of independent sequences)
    T: int    # Sequence length (total number of time steps, must be divisible by 64)
    H: int    # Number of attention heads
    K: int    # Key dimension (size of each key vector)
    V: int    # Value dimension (size of each value vector)
    seed: int # Random seed for reproducible input generation
