from typing import TypedDict, TypeVar
import torch

# input_t: A tuple of 3 tensors — (x, weight, bias) used as input to the convolution.
# TypeVar with 'bound' means any type that is a subtype of this tuple shape is accepted.
input_t = TypeVar("input_t", bound=tuple[torch.Tensor, torch.Tensor, torch.Tensor])

# output_t: The convolution result, a single tensor.
output_t = TypeVar("output_t", bound=torch.Tensor)


# TestSpec defines the parameters for one test case of the causal conv1d problem.
class TestSpec(TypedDict):
    B: int    # Batch size — how many independent sequences to process at once
    D: int    # Number of channels (depth) — each channel is convolved independently
    S: int    # Sequence length — the number of time steps in each input signal
    W: int    # Kernel (filter) width — how many past time steps the filter looks at
    seed: int # Random seed for reproducible input generation
