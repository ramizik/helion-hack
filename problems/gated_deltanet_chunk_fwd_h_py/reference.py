import torch
from task import input_t, output_t
from utils import verbose_allclose

# Each chunk processes 64 consecutive timesteps. The sequence is split into
# T // 64 chunks, and hidden state is carried forward sequentially across chunks.
CHUNK_SIZE = 64


def generate_input(B: int, T: int, H: int, K: int, V: int, seed: int) -> input_t:
    # Create a seeded random generator on GPU for reproducible test inputs
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    # k: keys used to write into the hidden state (like "what to store")
    # Shape [B, T, H, K] -- batch, time, head, key-dimension
    k = torch.randn(B, T, H, K, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # w: WY-transformed keys, used to project hidden state for the delta correction
    # Shape [B, T, H, K] -- same layout as k
    w = torch.randn(B, T, H, K, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # u: WY-transformed values (the "raw" values before delta-rule correction)
    # Shape [B, T, H, V] -- V is the value dimension (can differ from K)
    u = torch.randn(B, T, H, V, dtype=torch.float32, device="cuda", generator=gen).contiguous()

    # g: gating/decay signal. Always negative so exp(g) is in (0, 1].
    # This controls how much of the old hidden state is "forgotten" each timestep.
    # Shape [B, T, H] -- one scalar gate per timestep per head
    # Use negative values for g to keep exp(g) bounded in (0, 1] and prevent overflow
    g = -torch.abs(torch.randn(B, T, H, dtype=torch.float32, device="cuda", generator=gen)).contiguous()
    return k, w, u, g


def ref_kernel(data: input_t) -> output_t:
    """Reference implementation of the Gated DeltaNet inter-chunk state recurrence.

    This is a pure-Python loop that processes chunks sequentially, maintaining a
    hidden state matrix h of shape [K, V] for each (batch, head) pair.

    The recurrence per chunk is (from paper Eq. 8):
      1. Store the current hidden state (before this chunk modifies it)
      2. Compute delta-corrected values: v_new = u - w @ h  (subtract what h already "knows")
      3. Gate v_new by decaying each timestep toward the chunk's last timestep
      4. Decay the hidden state by the chunk's total gate
      5. Update hidden state: h += k^T @ v_gated  (write new info into h)
    """
    # Unpack the 4 input tensors
    k, w, u, g = data

    # Extract dimensions: B=batch, T=sequence length, H=heads, K=key dim
    B, T, H, K = k.shape
    # V = value dimension (last dim of u), may differ from K
    V = u.shape[-1]
    # BT = chunk size (64 timesteps per chunk)
    BT = CHUNK_SIZE
    # NT = number of chunks the sequence is divided into
    NT = T // BT

    # Pre-allocate output: h stores the hidden state snapshot BEFORE each chunk's update
    # Shape [B, NT, H, K, V] -- one K x V matrix per chunk per head per batch
    h = torch.empty(B, NT, H, K, V, dtype=torch.float32, device=k.device)
    # v_new stores the delta-corrected values for every timestep
    # Shape [B, T, H, V] -- same shape as u
    v_new = torch.empty_like(u)

    # Loop over each batch element
    for b in range(B):
        # Loop over each attention head (each head has independent hidden state)
        for hh in range(H):
            # Initialize the hidden state as zeros. This K x V matrix accumulates
            # key-value associations across chunks -- like a learned memory.
            b_h = torch.zeros(K, V, dtype=torch.float32, device=k.device)

            # Process chunks sequentially -- this is the sequential bottleneck.
            # Each chunk depends on the hidden state from the previous chunk.
            for c in range(NT):
                # cs, ce = start and end timestep indices for this chunk
                cs = c * BT
                ce = cs + BT

                # --- Step 1: Store current hidden state BEFORE this chunk modifies it ---
                # This snapshot is needed later by the output computation (Problem 4)
                # Store current state
                h[b, c, hh] = b_h

                # --- Step 2: Delta-rule correction ---
                # v_new = u - w @ h_state
                # The idea: subtract what the hidden state already "predicts" for each
                # timestep, so we only write the NEW information into the state.
                # This is the "delta rule" -- like error-correcting learning.
                b_w = w[b, cs:ce, hh].float()  # [BT, K] -- WY-transformed keys for this chunk
                b_u = u[b, cs:ce, hh].float()  # [BT, V] -- WY-transformed values for this chunk
                # w @ h projects each timestep's key through the current state to get
                # what h "would predict". Subtracting gives the residual/error.
                b_v = b_u - torch.matmul(b_w, b_h)  # [BT, V] -- corrected values
                # Save the corrected values (also used by Problem 4's output computation)
                v_new[b, cs:ce, hh] = b_v

                # --- Step 3: Gating -- decay each timestep toward the chunk's end ---
                # Gating
                b_g = g[b, cs:ce, hh].float()  # [BT] -- gate values for this chunk
                # The last gate value in the chunk -- all other timesteps decay toward this
                b_g_last = b_g[-1]
                # exp(g_last - g_t): timesteps earlier in the chunk get more decay
                # (because g is negative, g_last - g_t < 0 for earlier t, so exp < 1).
                # This ensures earlier timesteps contribute less than later ones.
                # The [:, None] broadcasts the scalar decay across the V dimension.
                b_v_gated = b_v * torch.exp(b_g_last - b_g)[:, None]

                # --- Step 4: Decay the existing hidden state by the chunk's total gate ---
                # Decay and update
                # exp(g_last) < 1 (since g is negative), so this shrinks old memories.
                # The more negative g_last, the more aggressively old state is forgotten.
                b_h = b_h * torch.exp(b_g_last)

                # --- Step 5: Write new information into the hidden state ---
                b_k = k[b, cs:ce, hh].float()  # [BT, K] -- keys for this chunk
                # k^T @ v_gated: outer-product-style accumulation. Each key k_t writes
                # its corresponding gated value v_t into the state. Result is [K, V].
                # This is the core "learning" step -- the state absorbs new key-value pairs.
                b_h = b_h + torch.matmul(b_k.T, b_v_gated)

    # Return: h = hidden state snapshots (before each chunk), v_new = corrected values
    return h, v_new


def check_implementation(data, output):
    """Compare a submission's output against the reference implementation.
    Uses relaxed tolerances (2% relative, 2% absolute) because the sequential
    recurrence accumulates floating-point errors across many chunks."""
    # Run the reference to get expected outputs
    expected = ref_kernel(data)
    exp_h, exp_v = expected
    got_h, got_v = output

    # Check hidden states with relaxed tolerance (error accumulates over chunks)
    reasons_h = verbose_allclose(got_h, exp_h, rtol=2e-2, atol=2e-2)
    # Check corrected values with the same relaxed tolerance
    reasons_v = verbose_allclose(got_v, exp_v, rtol=2e-2, atol=2e-2)

    # Collect any mismatch reasons into a single error message
    reasons = []
    if reasons_h:
        reasons.append("h mismatch: " + " ".join(reasons_h))
    if reasons_v:
        reasons.append("v_new mismatch: " + " ".join(reasons_v))

    # Return (pass/fail, error message)
    if reasons:
        return False, " | ".join(reasons)
    return True, ""
