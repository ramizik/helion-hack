#!/usr/bin/env python3
"""Autotune chunk_fwd_h on B200 with ACF files.
Run in tmux on B200: source ~/helion_env/bin/activate && cd ~/problems/gated_deltanet_chunk_fwd_h_py && PYTHONPATH=.. python autotune.py
"""
import sys
from pathlib import Path

import torch
import helion
import helion.language as hl

# ACF files for this kernel
acf_files = sorted(str(p) for p in Path("/opt/booster_pack").glob("chunk_fwd_h_*.acf"))
print(f"Found {len(acf_files)} ACF files: {acf_files}")

# Benchmark shapes to autotune
BENCHMARK_SHAPES = [
    (1, 64, 1, 64, 64),
    (2, 512, 3, 64, 64),
    (2, 1024, 3, 64, 64),
    (3, 1024, 4, 100, 100),
    (4, 1024, 4, 128, 128),
    (2, 1536, 4, 128, 128),
    (4, 2048, 8, 64, 64),
]

from reference import generate_input, check_implementation


def make_autotuned_kernel(effort="quick"):
    @helion.kernel(
        static_shapes=True,
        dot_precision="ieee",
        autotune_effort=effort,
        autotune_search_acf=acf_files if acf_files else None,
    )
    def kernel(
        k: torch.Tensor,
        w: torch.Tensor,
        u: torch.Tensor,
        g: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, K = k.shape
        V = u.shape[-1]
        C = 64
        K = hl.specialize(K)
        V = hl.specialize(V)
        NT = (T + C - 1) // C

        h_out = torch.empty(B, NT, H, K, V, dtype=k.dtype, device=k.device)
        v_out = torch.empty_like(u)
        BH = B * H

        for flat, tv in hl.tile([BH, V], block_size=[1, 8]):
            b_idx = flat.begin // H
            h_idx = flat.begin % H
            state = hl.zeros([K, tv], dtype=torch.float32)

            for tc in hl.tile(T, block_size=C):
                chunk_idx = tc.begin // C
                t_end = min(tc.begin + C, T) - 1

                h_out[b_idx, chunk_idx, h_idx, :, tv] = state.to(k.dtype)

                proj = hl.dot(w[b_idx, tc, h_idx, :], state, out_dtype=torch.float32)
                diff = u[b_idx, tc, h_idx, tv].to(torch.float32) - proj
                v_out[b_idx, tc, h_idx, tv] = diff.to(u.dtype)

                g_end = g[b_idx, t_end, h_idx].to(torch.float32)
                g_t = g[b_idx, tc, h_idx].to(torch.float32)
                valid = tc.index < T
                alpha = torch.where(valid, torch.exp(g_end - g_t), 0.0)

                diff_gated = diff * alpha[:, None]

                state = state * torch.exp(g_end)
                upd = hl.dot(k[b_idx, tc, h_idx, :].T, diff_gated, out_dtype=torch.float32)
                state = state + upd

        return h_out, v_out

    return kernel


effort = sys.argv[1] if len(sys.argv) > 1 else "quick"
print(f"\nAutotuning with effort={effort}")

for shape in BENCHMARK_SHAPES:
    B, T, H, K, V = shape
    print(f"\n{'='*60}")
    print(f"Shape: {shape}")
    print(f"{'='*60}")

    kernel = make_autotuned_kernel(effort)
    data = generate_input(B, T, H, K, V, seed=42)
    k, w, u, g = data

    # Run kernel (triggers autotuning, prints best config to stderr)
    result = kernel(k, w, u, g)

    # Verify correctness
    ok, msg = check_implementation(data, (result[0], result[1]))
    print(f"Correctness: {'PASS' if ok else f'FAIL: {msg}'}")
