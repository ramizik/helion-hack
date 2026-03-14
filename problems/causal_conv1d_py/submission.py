from task import input_t, output_t

import torch
import helion
import helion.language as hl


# NOTE: This is an intentionally inefficient baseline implementation.
# It computes the same convolution THREE times and averages the results,
# which wastes ~3x compute. This is done on purpose to give contestants
# an easy optimization target.
@helion.kernel(
    # static_shapes=True tells Helion the tensor dimensions won't change at runtime,
    # allowing it to generate more optimized GPU code (shapes baked into the kernel).
    static_shapes=True,
    # Config sets GPU execution parameters:
    #   block_sizes=[1, 8] — tile sizes for the first two tiled dimensions (B=1, D=8)
    #   num_warps=1 — use 1 warp (32 GPU threads) per thread block
    #   num_stages=1 — no software pipelining (simplest scheduling)
    config=helion.Config(block_sizes=[1, 8], num_warps=1, num_stages=1),
)
def conv1d_kernel(
    x_pad: torch.Tensor,  # (B, D, L) zero-padded input — L = S + W - 1
    w: torch.Tensor,      # (D, W) filter coefficients — one W-wide filter per channel
    b: torch.Tensor,      # (D,) additive bias — one scalar per channel
) -> torch.Tensor:
    # Extract tensor dimensions
    B = x_pad.size(0)   # Batch size — number of independent sequences
    D = x_pad.size(1)   # Number of channels — each convolved independently
    L = x_pad.size(2)   # Padded sequence length (original S + W - 1)

    # hl.specialize tells Helion to treat W as a compile-time constant,
    # so the inner loop over W can be fully unrolled by the compiler for speed.
    W = hl.specialize(w.size(1))

    # N = original (unpadded) sequence length S. After convolving a length-L
    # signal with a width-W filter, the "valid" output length is L - W + 1 = S.
    N = L - W + 1

    # Allocate output tensor with shape [B, D, N] — same as the unpadded input
    y = torch.empty(B, D, N, dtype=x_pad.dtype, device=x_pad.device)

    # hl.tile partitions the 3D iteration space [B, D, N] into blocks (tiles).
    # rb, rd, rs are tile (block) ranges for the batch, channel, and sequence dims.
    # block_size=[1, None, None] means batch tiles are always size 1;
    # D and N tile sizes come from the config (D=8 from config, N=auto).
    for rb, rd, rs in hl.tile([B, D, N], block_size=[1, None, None]):
        # bi = scalar batch index for this tile (since batch block size is 1)
        bi = rb.begin

        # Initialize three separate accumulators for the convolution sum.
        # Each has shape [tile_D, tile_N] to hold partial results for a block of channels x positions.
        # All three will compute the SAME result — this triple-computation is
        # intentionally wasteful (the baseline's built-in inefficiency to beat).
        acc1 = hl.zeros([rd, rs], dtype=torch.float32)  # Accumulator 1
        acc2 = hl.zeros([rd, rs], dtype=torch.float32)  # Accumulator 2 (redundant copy)
        acc3 = hl.zeros([rd, rs], dtype=torch.float32)  # Accumulator 3 (redundant copy)

        # Loop over each tap position j in the filter of width W.
        # This computes: out[d, s] = sum_{j=0}^{W-1} w[d, j] * x_pad[b, d, s + j]
        # which is the definition of 1D convolution (dot product of filter with input window).
        for j in range(W):
            # Load the j-th filter weight for each channel in this tile.
            # c1 shape: [tile_D] — one scalar weight per channel.
            c1 = w[rd, j].to(torch.float32)
            # Load input values at positions (s + j) for the current batch and channels.
            # rs.index gives the sequence position offsets; adding j slides the window.
            # x1 shape: [tile_D, tile_N] — a 2D block of input values.
            x1 = hl.load(x_pad, [bi, rd, rs.index + j]).to(torch.float32)
            # Multiply-accumulate: weight * input, broadcasting weight across the sequence dim.
            # c1[:, None] reshapes [tile_D] -> [tile_D, 1] so it broadcasts to [tile_D, tile_N].
            acc1 = acc1 + x1 * c1[:, None]

            # --- Redundant copy 2: exact same loads and math as above ---
            c2 = w[rd, j].to(torch.float32)
            x2 = hl.load(x_pad, [bi, rd, rs.index + j]).to(torch.float32)
            acc2 = acc2 + x2 * c2[:, None]

            # --- Redundant copy 3: exact same loads and math as above ---
            c3 = w[rd, j].to(torch.float32)
            x3 = hl.load(x_pad, [bi, rd, rs.index + j]).to(torch.float32)
            acc3 = acc3 + x3 * c3[:, None]

        # Average the three identical accumulators. Since acc1 == acc2 == acc3,
        # this is mathematically equivalent to just acc1. The triple-compute-then-average
        # pattern is pure waste — removing it is the first optimization to make.
        acc = (acc1 + acc2 + acc3) / 3.0

        # Add the per-channel bias. b[rd] has shape [tile_D], and [:, None]
        # broadcasts it to [tile_D, 1] so it adds the same bias to every sequence position.
        acc = acc + b[rd].to(torch.float32)[:, None]

        # Store the result into the output tensor.
        # acc[None, :, :] adds a leading batch dimension (size 1) to match y[rb, rd, rs]
        # which expects a [1, tile_D, tile_N] shaped write.
        y[rb, rd, rs] = acc[None, :, :].to(y.dtype)

    return y


def custom_kernel(data: input_t) -> output_t:
    """Entry point called by the evaluation harness. Prepares input and calls the GPU kernel."""
    # Unpack the input tuple into individual tensors
    x, weight, bias = data

    # W = filter width (number of taps in the convolution kernel)
    W = weight.shape[1]

    # Create a tensor of zeros for causal (left) padding.
    # Shape: [B, D, W-1] — we prepend (W-1) zeros to the time dimension.
    # This ensures output[t] only depends on input at times <= t (the "causal" property).
    pad_zeros = torch.zeros(x.shape[0], x.shape[1], W - 1, dtype=x.dtype, device=x.device)

    # Concatenate the zero-padding on the left of x along the time (last) dimension.
    # Result shape: [B, D, S + W - 1] — the padded input ready for "valid" convolution.
    padded = torch.cat([pad_zeros, x], dim=2)

    # Launch the Helion GPU kernel with the padded input, filter weights, and per-channel bias
    return conv1d_kernel(padded, weight, bias)
