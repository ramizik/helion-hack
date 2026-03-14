from task import input_t, output_t

import torch
import helion
import helion.language as hl


# NOTE: This is an intentionally inefficient baseline implementation.
# It duplicates dot products and averages them (proj1+proj2, upd1+upd2) to waste compute.
# The decorator compiles this Python function into a GPU (Triton) kernel via Helion.
@helion.kernel(
    # static_shapes=True: all tensor shapes are baked into the compiled kernel
    # (faster dispatch, but must recompile if shapes change)
    static_shapes=True,
    # dot_precision="ieee": use full IEEE float precision for matrix multiplies
    # (no TF32 shortcuts -- important for numerical accuracy)
    dot_precision="ieee",
    # config: GPU execution parameters.
    # block_sizes=[] means Helion auto-determines tile sizes.
    # num_warps=1: only 1 warp (32 threads) per block (intentionally slow).
    # num_stages=1: no software pipelining (simplest scheduling).
    config=helion.Config(block_sizes=[], num_warps=1, num_stages=1),
)
def chunk_state_pass(
    k: torch.Tensor,   # [B, T, H, K] -- keys: what to store in the hidden state
    w: torch.Tensor,   # [B, T, H, K] -- WY-transformed keys: used for delta correction
    u: torch.Tensor,   # [B, T, H, V] -- WY-transformed values: raw values before correction
    g: torch.Tensor,   # [B, T, H]    -- gate/decay values (always negative, so exp(g) in (0,1])
) -> tuple[torch.Tensor, torch.Tensor]:
    # Extract tensor dimensions
    B, T, H, K = k.shape
    V = u.shape[-1]  # Value dimension (may differ from K)
    C = 64  # Chunk size: process 64 timesteps at a time (matches paper's BT=64)

    # hl.specialize: tells Helion to treat K and V as compile-time constants,
    # enabling better optimization (loop unrolling, register allocation, etc.)
    K = hl.specialize(K)
    V = hl.specialize(V)

    # Number of chunks = ceil(T / 64). For valid inputs, T is divisible by 64.
    NT = (T + C - 1) // C

    # Allocate output tensors on GPU:
    # h_out: stores hidden state snapshot BEFORE each chunk's update [B, NT, H, K, V]
    h_out = torch.empty(B, NT, H, K, V, dtype=k.dtype, device=k.device)
    # v_out: stores delta-corrected values for every timestep [B, T, H, V]
    v_out = torch.empty_like(u)

    # Flatten batch and head dims into one axis for parallelism.
    # Each (batch, head) pair has its own independent hidden state.
    BH = B * H

    # --- Outer parallel loop: tile over (batch*head, value_dim) ---
    # hl.tile creates GPU thread blocks. block_size=[1, 8] means:
    #   - Each block handles exactly 1 (batch, head) pair
    #   - Each block handles 8 columns of the value dimension at a time
    # 'flat' iterates over BH (batch*head combos), 'tv' tiles over V (value dim)
    for flat, tv in hl.tile([BH, V], block_size=[1, 8]):
        # Recover batch index and head index from the flattened index
        b_idx = flat.begin // H   # Which batch element
        h_idx = flat.begin % H    # Which attention head

        # Initialize the hidden state as zeros for this (batch, head) pair.
        # Shape [K, tv] -- K rows (key dim), tv columns (a tile of the value dim).
        # This accumulates key-value associations across chunks like a memory matrix.
        state = hl.zeros([K, tv], dtype=torch.float32)

        # --- Inner sequential loop: iterate over chunks in order ---
        # This loop MUST be sequential because each chunk's state depends on the previous.
        # hl.tile with block_size=C (64) steps through the time dimension in chunks.
        for tc in hl.tile(T, block_size=C):
            # Which chunk number we're on (0, 1, 2, ...)
            chunk_idx = tc.begin // C
            # Index of the last timestep in this chunk (used for gating)
            t_end = min(tc.begin + C, T) - 1

            # --- Step 1: Store the current hidden state BEFORE this chunk modifies it ---
            # This snapshot is needed by Problem 4 (output computation) to compute
            # the inter-chunk contribution to the output.
            h_out[b_idx, chunk_idx, h_idx, :, tv] = state.to(k.dtype)

            # --- Step 2: Delta-rule correction: v_new = u - w @ state ---
            # Project the hidden state through WY-keys to get what the state "predicts".
            # INTENTIONAL WASTE: computes the same dot product twice and averages.
            # A real implementation would compute this once.
            proj1 = hl.dot(
                w[b_idx, tc, h_idx, :], state, out_dtype=torch.float32
            )  # w @ state: [BT, K] @ [K, tv] -> [BT, tv]
            proj2 = hl.dot(
                w[b_idx, tc, h_idx, :], state, out_dtype=torch.float32
            )  # Duplicate of proj1 (intentional waste)
            # Average the two identical results (wasteful -- both are the same)
            proj = (proj1 + proj2) * 0.5
            # Subtract the prediction from the raw values to get the "delta" (error/residual).
            # This is the delta rule: only store what the state doesn't already know.
            diff = u[b_idx, tc, h_idx, tv].to(torch.float32) - proj
            # Write the corrected values to the output
            v_out[b_idx, tc, h_idx, tv] = diff.to(u.dtype)

            # --- Step 3: Gating -- compute per-timestep decay toward chunk's end ---
            # g_end = gate value at the last timestep in this chunk
            g_end = g[b_idx, t_end, h_idx].to(torch.float32)
            # g_t = gate values for all timesteps in this chunk [BT]
            g_t = g[b_idx, tc, h_idx].to(torch.float32)
            # Mask out any timesteps beyond the sequence length (for the last chunk
            # if T is not perfectly divisible by 64, though it usually is)
            valid = tc.index < T
            # alpha = exp(g_end - g_t): how much each timestep decays toward the chunk end.
            # Earlier timesteps get more decay. If timestep is invalid, alpha = 0 (no contribution).
            alpha = torch.where(valid, torch.exp(g_end - g_t), 0.0)
            # Multiply keys by the per-timestep decay factor.
            # alpha[:, None] broadcasts the scalar decay across the K dimension.
            k_adj = k[b_idx, tc, h_idx, :] * alpha[:, None]

            # --- Step 4: Decay the existing hidden state by the chunk's total gate ---
            # exp(g_end) < 1 (since g is negative), so this shrinks old memories.
            # The more negative g_end, the more the old state is forgotten.
            state = state * torch.exp(g_end)

            # --- Step 5: Write new information into the hidden state ---
            # k_adj^T @ diff: accumulate key-value pairs into the state matrix.
            # [K, BT] @ [BT, tv] -> [K, tv] -- each key writes its corrected value.
            # INTENTIONAL WASTE: computes the same dot product twice and averages.
            upd1 = hl.dot(k_adj.T, diff, out_dtype=torch.float32)
            upd2 = hl.dot(k_adj.T, diff, out_dtype=torch.float32)  # Duplicate (intentional waste)
            # Average the two identical updates (wasteful -- both are the same)
            state = state + (upd1 + upd2) * 0.5

    # Return the hidden state snapshots and the delta-corrected values
    return h_out, v_out


def custom_kernel(data: input_t) -> output_t:
    """Entry point called by the evaluation harness. Unpacks inputs and calls the kernel."""
    k, w, u, g = data
    return chunk_state_pass(k, w, u, g)
