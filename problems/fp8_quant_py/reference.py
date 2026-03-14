import torch
from task import input_t, output_t
from utils import verbose_allclose

# FP8 E4M3 format constants: the representable range is [-448, 448]
FP8_MAX = 448.0   # Largest positive value in FP8 E4M3 format
FP8_MIN = -448.0  # Largest negative value (mirror of FP8_MAX)
FP8_EPS = 1e-10   # Tiny floor value to avoid division-by-zero when absmax is 0


def generate_input(num_tokens: int, hidden_dim: int, group_size: int, seed: int) -> input_t:
    """Creates the input tensors for one test case on GPU."""
    # Create a seeded random number generator on CUDA for reproducibility
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    # x: the raw float32 input tensor of shape [num_tokens, hidden_dim]
    # Each row is one token's activations (e.g., 7168 values)
    x = torch.randn(num_tokens, hidden_dim, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # x_q: pre-allocated output buffer for the quantized values, same shape as x
    # Will be filled in by the kernel; values will be float32 representations of FP8-range numbers
    x_q = torch.empty(num_tokens, hidden_dim, dtype=torch.float32, device="cuda").contiguous()

    # x_s: pre-allocated output buffer for the per-group scale factors
    # Shape [num_tokens, num_groups] where num_groups = hidden_dim / group_size
    # Each scale maps one group of `group_size` elements into the FP8 range
    x_s = torch.empty(num_tokens, hidden_dim // group_size, dtype=torch.float32, device="cuda").contiguous()

    return x, x_q, x_s


def ref_kernel(data: input_t) -> output_t:
    """Reference (ground truth) implementation of per-group FP8 quantization."""
    # Unpack the three input tensors
    x, x_q, x_s = data

    # x has shape [num_tokens, hidden_dim]
    num_tokens, hidden_dim = x.shape

    # Number of groups per row = hidden_dim / group_size (read from x_s's second dim)
    num_groups = x_s.shape[1]

    # How many elements belong to each group (e.g., 128)
    group_size = hidden_dim // num_groups

    # Ensure we work in float32 precision (x may already be float32, but this is explicit)
    x_f32 = x.float()

    # Reshape from [num_tokens, hidden_dim] -> [num_tokens, num_groups, group_size]
    # This splits each row into `num_groups` chunks, each of length `group_size`
    x_grouped = x_f32.reshape(num_tokens, num_groups, group_size)

    # Per-group absmax: find the largest absolute value within each group
    # .abs() takes element-wise absolute value
    # .amax(dim=-1) reduces over the last axis (group_size), giving shape [num_tokens, num_groups]
    # .clamp(min=FP8_EPS) ensures we never divide by zero (floor at 1e-10)
    absmax = x_grouped.abs().amax(dim=-1).clamp(min=FP8_EPS)

    # Scale factor: how much to divide each group's values so the max fits in [-448, 448]
    # scale shape: [num_tokens, num_groups]
    scale = absmax / FP8_MAX

    # Quantize: divide each element by its group's scale, then clamp to FP8 range
    # scale.unsqueeze(-1) broadcasts scale from [N, G] to [N, G, 1] so it divides each element
    # .clamp(FP8_MIN, FP8_MAX) ensures all values are within the representable FP8 range
    quantized = (x_grouped / scale.unsqueeze(-1)).clamp(FP8_MIN, FP8_MAX)

    # Flatten back from [num_tokens, num_groups, group_size] -> [num_tokens, hidden_dim]
    quantized = quantized.reshape(num_tokens, hidden_dim)

    # Write results into the pre-allocated output buffers using in-place copy ([...] = )
    x_q[...] = quantized  # The quantized values
    x_s[...] = scale       # The per-group scale factors (needed later to dequantize)

    return x_q, x_s


def check_implementation(data, output):
    """Validates a submission's output against the reference implementation."""
    # Run the reference kernel to get the expected (correct) outputs
    expected = ref_kernel(data)
    expected_q, expected_s = expected

    # Unpack the submission's outputs
    received_q, received_s = output

    # Check quantized values: relatively loose tolerance (1e-3) since FP8 is low precision
    reasons_q = verbose_allclose(received_q, expected_q, rtol=1e-3, atol=1e-3)

    # Check scale factors: tighter tolerance (1e-4 relative, 1e-6 absolute) since scales
    # are simple float32 divisions and should be very accurate
    reasons_s = verbose_allclose(received_s, expected_s, rtol=1e-4, atol=1e-6)

    # Collect any mismatch reasons into a combined error message
    reasons = []
    if reasons_q:
        reasons.append("quantized values mismatch: " + " ".join(reasons_q))
    if reasons_s:
        reasons.append("scales mismatch: " + " ".join(reasons_s))

    # Return (pass/fail, error message string)
    if reasons:
        return False, " | ".join(reasons)
    return True, ""
