from task import input_t, output_t

import torch
import helion
import helion.language as hl


# NOTE: This is an intentionally inefficient baseline implementation.
# It deliberately duplicates every dot product and averages the results (sim1+sim2)/2, (local1+local2)/2, etc.
# This wastes ~2x compute and is meant to be replaced with an optimized version.
@helion.kernel(
    # static_shapes=True: the compiler can assume tensor shapes won't change, enabling more optimizations
    static_shapes=True,
    # dot_precision="ieee": use full IEEE float precision for matrix multiplies (no TF32 shortcuts)
    dot_precision="ieee",
    # config: block_sizes=[] means auto, num_warps=1 and num_stages=1 are minimal (intentionally slow)
    config=helion.Config(block_sizes=[], num_warps=1, num_stages=1),
)
def gated_chunk_attn(
    q: torch.Tensor,     # [B, T, H, K] — query vectors for every token
    k: torch.Tensor,     # [B, T, H, K] — key vectors for every token
    v: torch.Tensor,     # [B, T, H, V] — corrected value vectors (v_new from Problem 3)
    h: torch.Tensor,     # [B, NT, H, K, V] — hidden state at the start of each chunk
    g: torch.Tensor,     # [B, T, H] — gating/decay values (always negative, so exp(g) in (0,1])
    scale: float,        # 1/sqrt(K) — standard attention scaling factor
) -> torch.Tensor:
    # Extract dimensions from the query tensor
    B, T, H, K = q.shape
    # V = value dimension (last dim of v), may differ from K
    V = v.shape[-1]
    # C = chunk size = 64 time steps per chunk (hardcoded for Gated DeltaNet)
    C = 64
    # hl.specialize: tells the Helion compiler to treat K and V as compile-time constants
    # This allows the compiler to unroll loops and optimize memory access patterns for these dimensions
    K = hl.specialize(K)
    V = hl.specialize(V)

    # Allocate output tensor with same shape as v: [B, T, H, V]
    out = torch.empty_like(v)

    # Flatten the batch and head dimensions into one axis for parallelism
    # Each GPU thread block will handle one (batch, head) pair and one chunk of C=64 time steps
    BH = B * H
    # hl.tile: partitions the iteration space [BH, T] into tiles
    # block_size=[1, C]: each tile covers exactly 1 (batch,head) pair and C=64 time steps (one full chunk)
    for flat_bh, tile_t in hl.tile([BH, T], block_size=[1, C]):
        # Recover the original batch index from the flattened (batch*head) index
        b_idx = flat_bh.begin // H
        # Recover the original head index
        h_idx = flat_bh.begin % H
        # Compute which chunk this tile corresponds to (0, 1, 2, ...)
        c_idx = tile_t.begin // C

        # Load the gate values for this chunk: shape [C] (one scalar per time step)
        g_vals = g[b_idx, tile_t, h_idx]
        # Multiply queries by exp(g) — this applies the decay gate to the query vectors
        # exp(g) is in (0,1] since g is negative; [:, None] broadcasts across the K dimension
        q_s = q[b_idx, tile_t, h_idx, :] * torch.exp(g_vals)[:, None]
        # Multiply keys by exp(-g) — the inverse decay, so that q_s @ k_s.T = q*exp(g) @ k*exp(-g)
        # This factorization moves the gating into the q and k vectors for efficient computation
        # Note: this is a DIFFERENT formulation than the reference — it absorbs the gate into q and k
        k_s = k[b_idx, tile_t, h_idx, :] * torch.exp(-g_vals)[:, None]

        # --- Intra-chunk attention (causal attention within this chunk) ---
        # Compute attention scores: (q*exp(g)) @ (k*exp(-g))^T = q @ k^T * exp(g_i - g_j)
        # This is mathematically equivalent to the reference's attn * exp(g_diff)
        # The dot product is intentionally computed TWICE and averaged (wasteful baseline!)
        sim1 = hl.dot(q_s, k_s.T)   # [C, C] attention score matrix
        sim2 = hl.dot(q_s, k_s.T)   # [C, C] same computation again (intentionally redundant)
        sim = (sim1 + sim2) * 0.5    # Average the two identical results (no-op in theory, wastes compute)

        # Build a causal mask: token i can only attend to tokens j where j <= i
        # hl.arange creates indices [0, 1, ..., C-1] for this tile
        idx = hl.arange(tile_t.block_size)
        # mask[i, j] = True when i >= j (lower-triangular = causal)
        mask = idx[:, None] >= idx[None, :]
        # Zero out attention scores where mask is False (future tokens can't see past tokens)
        sim = torch.where(mask, sim, 0.0)

        # Multiply masked attention weights by values to get intra-chunk output
        # [C, C] @ [C, V] = [C, V] — weighted sum of values within this chunk
        # Again computed TWICE and averaged (intentionally wasteful)
        local1 = hl.dot(sim.to(v.dtype), v[b_idx, tile_t, h_idx, :])   # [C, V]
        local2 = hl.dot(sim.to(v.dtype), v[b_idx, tile_t, h_idx, :])   # [C, V] redundant
        local_out = (local1 + local2) * 0.5  # Average (wastes compute)

        # --- Inter-chunk contribution (query reads from accumulated hidden state) ---
        # q_s already has exp(g) baked in, so q_s @ h = q*exp(g) @ h — matches the reference's inter-chunk formula
        # [C, K] @ [K, V] = [C, V] — each query reads from the K x V state matrix
        # Again computed TWICE and averaged (intentionally wasteful)
        glob1 = hl.dot(q_s, h[b_idx, c_idx, h_idx, :, :])   # [C, V]
        glob2 = hl.dot(q_s, h[b_idx, c_idx, h_idx, :, :])   # [C, V] redundant
        global_out = (glob1 + glob2) * 0.5  # Average (wastes compute)

        # Combine inter-chunk + intra-chunk, multiply by scale = 1/sqrt(K), and write to output
        # .to(out.dtype) ensures the result matches the output tensor's data type (float32)
        out[b_idx, tile_t, h_idx, :] = ((global_out + local_out) * scale).to(out.dtype)

    return out


def custom_kernel(data: input_t) -> output_t:
    """Entry point called by the evaluation harness. Unpacks inputs and calls the Helion kernel."""
    # Unpack the 5 input tensors
    q, k, v_new, h, g = data
    # Compute the attention scaling factor: 1/sqrt(K) where K is the key dimension
    scale = q.shape[-1] ** -0.5
    # Call the Helion GPU kernel with all inputs and the scale factor
    return gated_chunk_attn(q, k, v_new, h, g, scale)
