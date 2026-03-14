# Import the type aliases for input (3 tensors) and output (2 tensors)
from task import input_t, output_t

import torch
import helion                 # Helion: Python-embedded DSL for writing GPU kernels on top of Triton
import helion.language as hl  # hl contains Helion primitives like tile(), specialize(), etc.
from pathlib import Path

# Kernel launch configuration: controls how the GPU work is partitioned
# block_sizes=[1]: each GPU thread block processes 1 row at a time
# num_warps=1: use 1 warp (32 threads) per block (minimal parallelism per block)
# num_stages=1: no software pipelining (simplest scheduling)
COFIG_DICT={
    "block_sizes": [1],
    "num_warps": 1,
    "num_stages": 1,
}

# ACF = Advanced Controls File: optional file with extra tuning knobs for the kernel
ACF_FILE = "booster_pack/fp8_group_quant_0.acf"
if Path(ACF_FILE).exists():
    print(f"Using ACF file: {ACF_FILE}")
    COFIG_DICT["advanced_controls_file"] = ACF_FILE

# NOTE: This is an intentionally inefficient baseline implementation.
# It computes abs/amax and quantization 3 times each, then averages -- pure waste.
# A correct optimized version would do each operation just once.
@helion.kernel(
    static_shapes=True,                  # Tell Helion tensor shapes won't change between calls (enables optimizations)
    config=helion.Config(**COFIG_DICT),   # Pass the launch config defined above
)
def normalize_to_range(
    data: torch.Tensor,       # [N, G] input: each row is one group of `group_size` elements
    scales_out: torch.Tensor,  # [N] output: one scale factor per row/group
) -> torch.Tensor:
    # Total number of rows = total number of groups across all tokens
    nrows = data.size(0)

    # hl.specialize() tells Helion this dimension is known at compile time,
    # so it can generate optimized code with the exact column count baked in
    ncols = hl.specialize(data.size(1))

    # FP8 E4M3 max representable value -- we scale inputs so the largest fits within [-448, 448]
    MAX_VAL = 448.0

    # Allocate the output tensor for quantized values, same shape as input
    qout = torch.empty(nrows, ncols, dtype=torch.float32, device=data.device)

    # hl.tile(nrows) partitions the row indices across GPU thread blocks
    # Each iteration of this loop runs on a different block, processing a tile of rows
    for rr in hl.tile(nrows):
        # Load one tile of rows from global memory and ensure float32 precision
        row = data[rr, :].to(torch.float32)

        # --- INTENTIONALLY REDUNDANT: computes absolute values 3 separate times ---
        # Take element-wise absolute value of the row
        abs1 = torch.abs(row)
        # Find the maximum absolute value across columns (i.e., within each group)
        amax1 = torch.amax(abs1, -1)

        # Second redundant computation of the same abs + max
        abs2 = torch.abs(row)
        amax2 = torch.amax(abs2, -1)

        # Third redundant computation of the same abs + max
        abs3 = torch.abs(row)
        amax3 = torch.amax(abs3, -1)

        # Average the three identical amax values (wastes compute; result equals any single one)
        amax = (amax1 + amax2 + amax3) / 3.0

        # Clamp the max to at least 1e-10 to prevent division by zero
        amax = torch.clamp(amax, min=1e-10)

        # Compute the scale: how much to shrink values so the max maps to 448.0
        # scale = absmax / 448.0, so (value / scale) maps the max to exactly 448.0
        scale = amax / MAX_VAL

        # --- INTENTIONALLY REDUNDANT: divides by scale 3 separate times ---
        # Divide each element by its group's scale to map into FP8 range
        # scale[:, None] adds a dimension so broadcasting works: [tile] -> [tile, 1]
        q1 = row / scale[:, None]
        q2 = row / scale[:, None]  # Same computation repeated
        q3 = row / scale[:, None]  # Same computation repeated again

        # Average the three identical quantized results (wastes compute; result equals any single one)
        # Store the quantized values into the output tensor
        qout[rr, :] = (q1 + q2 + q3) / 3.0

        # Store the per-group scale factor (needed later to convert back from FP8 to float32)
        scales_out[rr] = scale

    return qout


def custom_kernel(data: input_t) -> output_t:
    """Entry point called by the evaluation harness. Reshapes, calls the GPU kernel, reshapes back."""
    # Unpack the 3 input tensors: raw data, pre-allocated quantized output, pre-allocated scales output
    x, x_q, x_s = data

    # T = num_tokens (rows), H = hidden_dim (columns per row)
    T, H = x.shape

    # G = number of groups per row (e.g., hidden_dim=7168, group_size=128 -> G=56)
    G = x_s.shape[1]

    # gsz = group_size: how many elements in each group (e.g., 128)
    gsz = H // G

    # N = total number of groups across all tokens (flatten tokens and groups into one axis)
    N = T * G

    # Reshape x from [T, H] to [N, gsz]: each row is now exactly one group of `gsz` elements
    # This lets the kernel treat each group as an independent row to quantize
    flat_in = x.reshape(N, gsz)

    # Reshape x_s from [T, G] to [N]: one scale per flattened group-row
    flat_s = x_s.reshape(N)

    # Launch the Helion GPU kernel: quantizes each group-row and computes its scale
    flat_q = normalize_to_range(flat_in, flat_s)

    # Reshape quantized output back from [N, gsz] to [T, H] and copy into pre-allocated buffer
    x_q[...] = flat_q.reshape(T, H)

    # Reshape scales back from [N] to [T, G] and copy into pre-allocated buffer
    x_s[...] = flat_s.reshape(T, G)

    # Return the filled-in output buffers
    return x_q, x_s
