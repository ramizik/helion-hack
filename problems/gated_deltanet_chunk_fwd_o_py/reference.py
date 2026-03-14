import torch
from task import input_t, output_t
from utils import make_match_reference

# Each chunk is 64 time steps. The sequence is split into T//64 non-overlapping chunks.
CHUNK_SIZE = 64


def generate_input(B: int, T: int, H: int, K: int, V: int, seed: int) -> input_t:
    """Creates random test inputs on GPU with a fixed seed for reproducibility."""
    # Create a seeded random number generator on CUDA so results are deterministic
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    # NT = number of chunks (each chunk has 64 time steps)
    NT = T // CHUNK_SIZE

    # q (queries): each token produces a query vector of dimension K — used to "ask" what info to retrieve
    q = torch.randn(B, T, H, K, dtype=torch.float32, device="cuda", generator=gen).contiguous()
    # k (keys): each token produces a key vector of dimension K — used to "advertise" what info it contains
    k = torch.randn(B, T, H, K, dtype=torch.float32, device="cuda", generator=gen).contiguous()
    # v_new (corrected values): the delta-rule adjusted values from Problem 3's chunk_fwd_h output
    # These are the values AFTER subtracting the state's contribution: v_new = u - w @ h_state
    v_new = torch.randn(B, T, H, V, dtype=torch.float32, device="cuda", generator=gen).contiguous()
    # h (hidden states): the accumulated K x V state matrix at the START of each chunk
    # This is the "memory" that carries information from all previous chunks
    h = torch.randn(B, NT, H, K, V, dtype=torch.float32, device="cuda", generator=gen).contiguous()
    # g (gates/decay): always negative, so exp(g) is in (0, 1] — controls how fast old info is forgotten
    # Generated as -|random| to ensure negativity
    g = -torch.abs(torch.randn(B, T, H, dtype=torch.float32, device="cuda", generator=gen)).contiguous()
    return q, k, v_new, h, g


def ref_kernel(data: input_t) -> output_t:
    """Reference implementation of Gated DeltaNet output computation (Eq. 9 from the paper).

    For each chunk, computes two contributions:
      1. Inter-chunk: query against the accumulated hidden state (info from PREVIOUS chunks)
      2. Intra-chunk: causal attention within the CURRENT chunk (info from current chunk only)
    The final output is the sum of both, scaled by 1/sqrt(K).
    """
    # Unpack the five input tensors
    q, k, v_new, h, g = data
    # B=batch, T=total seq len, H=num heads, K=key dim
    B, T, H, K = q.shape
    # V=value dim (may differ from K)
    V = v_new.shape[-1]
    # BT = chunk size = 64 time steps per chunk
    BT = CHUNK_SIZE
    # scale = 1/sqrt(K), the standard attention scaling factor to prevent dot products from growing too large
    scale = K ** -0.5

    # Pre-allocate output tensor with same shape as v_new: [B, T, H, V]
    o = torch.empty_like(v_new)
    # Create a lower-triangular boolean mask [BT, BT] for causal attention
    # True where row >= col, meaning each token can only attend to itself and earlier tokens in the chunk
    causal = torch.tril(torch.ones(BT, BT, device=q.device, dtype=torch.bool))

    # Process the sequence one chunk at a time (each chunk = 64 time steps)
    for cs in range(0, T, BT):
        # ce = chunk end index (exclusive)
        ce = cs + BT
        # c_idx = which chunk number we're on (0, 1, 2, ...)
        c_idx = cs // BT

        # --- Extract and reshape this chunk's data ---
        # permute from [B, BT, H, K] to [B, H, BT, K] so the H dimension is a batch dim for batched matmul
        b_q = q[:, cs:ce, :, :].permute(0, 2, 1, 3).float()   # [B, H, BT, K] — queries for this chunk
        b_k = k[:, cs:ce, :, :].permute(0, 2, 1, 3).float()   # [B, H, BT, K] — keys for this chunk
        b_v = v_new[:, cs:ce, :, :].permute(0, 2, 1, 3).float()  # [B, H, BT, V] — corrected values for this chunk
        b_h = h[:, c_idx, :, :, :].float()                     # [B, H, K, V] — hidden state at START of this chunk
        b_g = g[:, cs:ce, :].permute(0, 2, 1).float()          # [B, H, BT] — gate values for this chunk

        # --- Inter-chunk contribution (Eq. 9, first term) ---
        # Multiply queries by the hidden state: each query "reads" from the accumulated memory of past chunks
        # q @ h gives [B, H, BT, V] — for each token, a V-dimensional readout from the state
        inter = torch.matmul(b_q, b_h)  # [B, H, BT, V]
        # Apply the decay gate: exp(g) in (0,1] scales down the contribution (more negative g = more decay)
        # unsqueeze(-1) broadcasts the scalar gate across the V dimension
        inter = inter * torch.exp(b_g).unsqueeze(-1)

        # --- Intra-chunk contribution (Eq. 9, second term) ---
        # Compute attention scores: q @ k^T gives the raw similarity between all pairs of tokens in this chunk
        attn = torch.matmul(b_q, b_k.transpose(-1, -2))  # [B, H, BT, BT]
        # Compute pairwise gate differences: g[i] - g[j] for all (i, j) pairs
        # This represents the relative decay between token i and token j
        # If i > j (token i is later), g[i] - g[j] is more negative = more decay for distant past tokens
        g_diff = b_g.unsqueeze(-1) - b_g.unsqueeze(-2)    # [B, H, BT, BT]
        # Multiply attention scores by exp(g_diff) to apply the gated decay
        attn = attn * torch.exp(g_diff)
        # Zero out entries where row < col (future tokens can't attend to past — causal masking)
        attn = attn.masked_fill(~causal, 0.0)
        # Multiply the causal attention weights by the corrected values to get the intra-chunk output
        intra = torch.matmul(attn, b_v)  # [B, H, BT, V]

        # --- Combine and scale ---
        # Sum inter-chunk (state readout) and intra-chunk (local attention), then scale by 1/sqrt(K)
        b_o = (inter + intra) * scale
        # Permute back from [B, H, BT, V] to [B, BT, H, V] and store in the output tensor
        o[:, cs:ce, :, :] = b_o.permute(0, 2, 1, 3)

    return o


# Build the correctness checker: compares a candidate implementation against ref_kernel
# rtol=1e-3 (0.1% relative tolerance), atol=1e-3 (absolute tolerance) — must match within these bounds
check_implementation = make_match_reference(ref_kernel, rtol=1e-3, atol=1e-3)
