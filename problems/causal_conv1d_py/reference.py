import torch
import torch.nn.functional as F
from task import input_t, output_t
from utils import make_match_reference, DeterministicContext


def generate_input(B: int, D: int, S: int, W: int, seed: int) -> input_t:
    # Create a seeded random number generator on GPU for reproducible inputs
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    # x: the input signal tensor with shape [B, D, S]
    # B = batch size, D = number of channels, S = sequence length
    # .contiguous() ensures the tensor is stored in a single contiguous block of memory
    x = torch.randn(B, D, S, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # weight: convolution filter with shape [D, W]
    # Each of the D channels has its own filter of width W (depthwise — not shared across channels)
    weight = torch.randn(D, W, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # bias: one scalar bias per channel, shape [D]
    # Added to the output of each channel after the convolution is computed
    bias = torch.randn(D, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    return x, weight, bias


def ref_kernel(data: input_t) -> output_t:
    # DeterministicContext ensures reproducible results (e.g., disabling nondeterministic GPU algorithms)
    with DeterministicContext():
        # Unpack the three input tensors
        x, weight, bias = data
        # B = batch size, D = number of channels, S = sequence length
        B, D, S = x.shape
        # W = filter width (number of taps in the convolution kernel)
        W = weight.shape[1]

        # Causal (left) padding: prepend (W-1) zeros to the time dimension.
        # This ensures the output at time t only depends on inputs at times <= t (causal property).
        # The tuple (W-1, 0) means: pad (W-1) zeros on the left, 0 zeros on the right of the last dim.
        # After padding, x_padded has shape [B, D, S + W - 1].
        x_padded = F.pad(x, (W - 1, 0))

        # Depthwise conv1d: each channel is convolved independently (groups=D).
        # weight.unsqueeze(1) reshapes [D, W] -> [D, 1, W] so PyTorch treats it as
        # D separate filters, each with 1 input channel and W time steps.
        # With the padded input of length (S + W - 1), a "valid" convolution produces
        # output of length S, matching the original input length.
        output = F.conv1d(
            x_padded,
            weight.unsqueeze(1),  # [D, 1, W] — one filter per channel
            bias=bias,            # adds bias[d] to each channel d after convolution
            groups=D,             # groups=D means depthwise: each channel convolved independently
        )
        return output


# Build a checker function that compares a candidate implementation's output
# against ref_kernel's output, allowing relative tolerance 1e-4 and absolute tolerance 1e-4.
# If the candidate output differs by more than these tolerances, the check fails.
check_implementation = make_match_reference(ref_kernel, rtol=1e-4, atol=1e-4)
