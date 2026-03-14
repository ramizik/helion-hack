from task import input_t, output_t

import torch
import helion
import helion.language as hl


# NOTE: This is an intentionally inefficient baseline implementation.
# It computes the WY transform by manually looping over each column of A
# (i.e., each of the 64 positions in a chunk) and doing scalar-vector outer
# products, rather than using a single batched matrix multiply.
# It also duplicates the entire computation twice (forward + reverse loop)
# and averages the results -- purely to waste time as a baseline.
@helion.kernel(
    # static_shapes=True: tensor shapes are baked into the compiled kernel (no dynamic shapes)
    static_shapes=True,
    # dot_precision="ieee": use full IEEE float precision for dot products (no TF32 shortcuts)
    dot_precision="ieee",
    # config: minimal parallelism -- 1 warp, 1 pipeline stage, no block size auto-tuning
    config=helion.Config(block_sizes=[], num_warps=1, num_stages=1),
)
def project_kv(
    k: torch.Tensor,     # [B, T, H, K] -- key vectors
    v: torch.Tensor,     # [B, T, H, V] -- value vectors
    beta: torch.Tensor,  # [B, T, H]    -- writing strength (scalar per position)
    A: torch.Tensor,     # [B, T, H, BT] -- WY transform matrix (from UT transform)
    g: torch.Tensor,     # [B, T, H]    -- gating/decay values (negative, so exp(g) in (0,1])
) -> tuple[torch.Tensor, torch.Tensor]:
    # Extract dimensions from the key tensor
    B, T, H, K = k.shape
    # V = value dimension (may differ from K)
    V = v.shape[-1]
    # C = chunk size (last dim of A, always 64). hl.specialize bakes this as a compile-time constant.
    C = hl.specialize(A.shape[-1])
    # Also specialize K and V so the compiler can optimize for these fixed sizes
    K = hl.specialize(K)
    V = hl.specialize(V)

    # Allocate output tensors: w (transformed keys) same shape as k, u (transformed values) same shape as v
    w_out = torch.empty_like(k)
    u_out = torch.empty_like(v)

    # Flatten batch and head dimensions into one axis for parallelization.
    # Each GPU thread block handles one (batch, head) pair and one chunk of C time steps.
    BH = B * H
    # hl.tile partitions the [BH, T] iteration space into blocks.
    # block_size=[1, C] means: 1 (batch,head) pair and C=64 time steps per block.
    # flat_bh indexes into the flattened batch*head dimension, rt indexes into time.
    for flat_bh, rt in hl.tile([BH, T], block_size=[1, C]):
        # Recover the original batch index from the flattened (batch*head) index
        b_idx = flat_bh.begin // H
        # Recover the original head index from the flattened (batch*head) index
        h_idx = flat_bh.begin % H

        # Initialize four accumulators for the output of this chunk.
        # Two sets (acc1, acc2) because this baseline computes the same thing twice
        # (forward loop + reverse loop) and averages them -- intentionally wasteful.
        # w_acc: accumulates the transformed key result, shape [chunk_size, K]
        w_acc1 = hl.zeros([rt, K], dtype=torch.float32)
        # u_acc: accumulates the transformed value result, shape [chunk_size, V]
        u_acc1 = hl.zeros([rt, V], dtype=torch.float32)
        # Duplicate accumulators for the redundant reverse-order computation
        w_acc2 = hl.zeros([rt, K], dtype=torch.float32)
        u_acc2 = hl.zeros([rt, V], dtype=torch.float32)

        # --- Forward loop: iterate over columns 0..C-1 of the A matrix ---
        # This manually computes the matrix multiply A @ (k * beta * exp(g)) and A @ (v * beta)
        # by accumulating one column (outer product) at a time.
        for ci in range(C):
            # t_ci = the absolute time index for column ci within this chunk
            t_ci = rt.begin + ci

            # a_col: column ci of A for all rows in this chunk, shape [chunk_size]
            # This is the ci-th column of the 64x64 A matrix for this (batch, head) pair
            a_col = A[b_idx, rt, h_idx, ci].to(torch.float32)

            # coeff_ci: the beta (writing strength) scalar at position ci
            coeff_ci = beta[b_idx, t_ci, h_idx].to(torch.float32)

            # decay_ci: exp(g) at position ci -- the decay/gating factor.
            # Since g is always negative, this is in (0, 1], decaying the key contribution.
            decay_ci = torch.exp(g[b_idx, t_ci, h_idx].to(torch.float32))

            # k_ci: the key vector at position ci, shape [K]
            k_ci = k[b_idx, t_ci, h_idx, :].to(torch.float32)
            # v_ci: the value vector at position ci, shape [V]
            v_ci = v[b_idx, t_ci, h_idx, :].to(torch.float32)

            # Accumulate outer product: a_col[:, None] * row[None, :] broadcasts to [chunk_size, K]
            # This is one column's contribution to A @ (k * beta * exp(g)):
            #   for each output row r: w_acc1[r] += A[r, ci] * (k[ci] * beta[ci] * exp(g[ci]))
            w_acc1 = w_acc1 + a_col[:, None] * (k_ci * coeff_ci * decay_ci)[None, :]

            # Same for values but without the decay factor:
            #   for each output row r: u_acc1[r] += A[r, ci] * (v[ci] * beta[ci])
            u_acc1 = u_acc1 + a_col[:, None] * (v_ci * coeff_ci)[None, :]

        # --- Reverse loop: identical computation but iterating columns in reverse order ---
        # This produces the exact same result as the forward loop (matrix multiply is
        # order-independent). It exists purely to waste compute as an intentionally slow baseline.
        for ci in range(C - 1, -1, -1):
            # Same index calculations as the forward loop
            t_ci = rt.begin + ci
            a_col = A[b_idx, rt, h_idx, ci].to(torch.float32)
            coeff_ci = beta[b_idx, t_ci, h_idx].to(torch.float32)
            decay_ci = torch.exp(g[b_idx, t_ci, h_idx].to(torch.float32))

            k_ci = k[b_idx, t_ci, h_idx, :].to(torch.float32)
            v_ci = v[b_idx, t_ci, h_idx, :].to(torch.float32)

            # Same outer-product accumulation, just in reverse column order
            w_acc2 = w_acc2 + a_col[:, None] * (k_ci * coeff_ci * decay_ci)[None, :]
            u_acc2 = u_acc2 + a_col[:, None] * (v_ci * coeff_ci)[None, :]

        # Average the two identical results (forward + reverse). Since both loops compute
        # the same matrix multiply, (acc1 + acc2) * 0.5 = acc1 = acc2.
        # This averaging is intentional waste -- a real implementation would just use acc1.
        # Cast back to the original dtype before storing.
        w_out[b_idx, rt, h_idx, :] = ((w_acc1 + w_acc2) * 0.5).to(k.dtype)
        u_out[b_idx, rt, h_idx, :] = ((u_acc1 + u_acc2) * 0.5).to(v.dtype)

    # Return both outputs: w (transformed keys) and u (transformed values)
    return w_out, u_out


def custom_kernel(data: input_t) -> output_t:
    """Entry point called by the evaluation harness. Unpacks the input tuple
    and calls the Helion kernel."""
    k, v, beta, A, g = data
    return project_kv(k, v, beta, A, g)
