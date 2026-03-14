import torch
from task import input_t, output_t
from utils import verbose_allclose

# Every chunk has exactly 64 time steps. The sequence is split into T/64 chunks.
CHUNK_SIZE = 64


def generate_input(B: int, T: int, H: int, K: int, V: int, seed: int) -> input_t:
    """Create random input tensors on GPU with a fixed seed for reproducibility."""
    # Create a deterministic random number generator on CUDA so results are reproducible
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    # k: key vectors, shape [B, T, H, K] -- one K-dimensional key per (batch, time, head)
    k = torch.randn(B, T, H, K, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # v: value vectors, shape [B, T, H, V] -- one V-dimensional value per (batch, time, head)
    v = torch.randn(B, T, H, V, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # beta: writing strength (scalar), shape [B, T, H] -- controls how strongly each
    # position's key/value contributes (from the delta rule update)
    beta = torch.randn(B, T, H, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # A: the WY transform matrix, shape [B, T, H, 64] -- comes from solving the
    # lower-triangular system in the UT transform (Eq. 6 of the paper).
    # Each row of A within a chunk tells how to mix the chunk's 64 positions.
    A = torch.randn(B, T, H, CHUNK_SIZE, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # g: gating/decay values, shape [B, T, H] -- always negative so that exp(g) is
    # in (0, 1], acting as a memory decay factor. Larger magnitude = faster forgetting.
    # Use negative values for g to keep exp(g) bounded in (0, 1]
    g = -torch.abs(torch.randn(B, T, H, dtype=torch.float32, device="cuda", generator=gen)).contiguous()

    return k, v, beta, A, g


def ref_kernel(data: input_t) -> output_t:
    """Reference (naive PyTorch) implementation of the WY Transform.

    For each chunk of 64 time steps, computes:
      u = A @ (v * beta)           -- transformed values (WY-transformed V)
      w = A @ (k * beta * exp(g))  -- transformed keys   (WY-transformed K with decay)

    These are used downstream by chunk_fwd_h (Problem 3) and chunk_fwd_o (Problem 4)
    to compute the Gated DeltaNet forward pass.
    """
    # Unpack the 5 input tensors
    k, v, beta, A, g = data

    # Extract dimensions: B=batch, T=sequence length, H=heads, K=key dim
    B, T, H, K = k.shape
    # V = value dimension (last dim of v), may differ from K
    V = v.shape[-1]
    # BT = chunk size, always 64
    BT = CHUNK_SIZE

    # Allocate output tensors with the same shape/dtype as k and v
    # w will hold transformed keys [B, T, H, K], u will hold transformed values [B, T, H, V]
    w = torch.empty_like(k)
    u = torch.empty_like(v)

    # Process the sequence one chunk at a time (each chunk = 64 consecutive time steps)
    for cs in range(0, T, BT):
        # cs = chunk start index, ce = chunk end index
        ce = cs + BT

        # --- Prepare the A matrix for this chunk ---
        # A[:, cs:ce, :, :] has shape [B, 64, H, 64] (one row per time step in chunk)
        # permute to [B, H, 64, 64] so torch.matmul treats (B, H) as batch dims
        # and does a 64x64 @ 64xD matrix multiply per (batch, head) pair
        # Reshape to [B, H, BT, BT] for batched matmul
        A_bh = A[:, cs:ce, :, :].permute(0, 2, 1, 3).float()

        # --- Compute u = A @ (v * beta) ---
        # Multiply each value vector by its scalar beta (writing strength):
        #   v[B,64,H,V] * beta[B,64,H,1] -> scaled values [B,64,H,V]
        # Then permute to [B, H, 64, V] for batched matmul with A_bh [B, H, 64, 64]
        # Result: [B, H, 64, V] -- each output row is a weighted combination of all
        #         64 scaled value vectors in the chunk, with weights from A
        # u = A @ (v * beta[..., None])
        vb = (v[:, cs:ce, :, :] * beta[:, cs:ce, :, None]).permute(0, 2, 1, 3).float()
        # Perform batched matmul: [B,H,64,64] @ [B,H,64,V] -> [B,H,64,V]
        # Then permute back to [B, 64, H, V] and store in the output
        u[:, cs:ce, :, :] = torch.matmul(A_bh, vb).permute(0, 2, 1, 3)

        # --- Compute w = A @ (k * beta * exp(g)) ---
        # Same as u, but for keys, and additionally multiply by exp(g) (the decay factor).
        # exp(g) is in (0,1] since g is always negative -- this decays older keys more.
        #   k[B,64,H,K] * beta[B,64,H,1] * exp(g)[B,64,H,1] -> scaled+decayed keys [B,64,H,K]
        # Then permute to [B, H, 64, K] for batched matmul
        # w = A @ (k * beta[..., None] * exp(g)[..., None])
        kb = (k[:, cs:ce, :, :] * beta[:, cs:ce, :, None] * torch.exp(g[:, cs:ce, :, None])).permute(0, 2, 1, 3).float()
        # Perform batched matmul: [B,H,64,64] @ [B,H,64,K] -> [B,H,64,K]
        # Then permute back to [B, 64, H, K] and store in the output
        w[:, cs:ce, :, :] = torch.matmul(A_bh, kb).permute(0, 2, 1, 3)

    # Return both transformed outputs:
    #   w [B,T,H,K] - transformed keys (used in state update, Problem 3)
    #   u [B,T,H,V] - transformed values (used in state update and output, Problems 3 & 4)
    return w, u


def check_implementation(data, output):
    """Verify a submitted implementation against the reference by checking
    both output tensors (w and u) for numerical closeness."""
    # Run the reference implementation to get expected outputs
    expected = ref_kernel(data)
    exp_w, exp_u = expected
    got_w, got_u = output

    # Check w (transformed keys) with relative tolerance 1e-3 and absolute tolerance 1e-3
    reasons_w = verbose_allclose(got_w, exp_w, rtol=1e-3, atol=1e-3)
    # Check u (transformed values) with the same tolerances
    reasons_u = verbose_allclose(got_u, exp_u, rtol=1e-3, atol=1e-3)

    # Collect any mismatch reasons into a list
    reasons = []
    if reasons_w:
        reasons.append("w mismatch: " + " ".join(reasons_w))
    if reasons_u:
        reasons.append("u mismatch: " + " ".join(reasons_u))

    # Return (True, "") if both match, or (False, description) if either fails
    if reasons:
        return False, " | ".join(reasons)
    return True, ""
