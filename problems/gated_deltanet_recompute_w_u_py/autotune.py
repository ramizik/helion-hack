#!/usr/bin/env python3
"""Autotune recompute_w_u on B200 with ACF files.
Run in tmux on B200: source ~/helion_env/bin/activate && cd ~/problems/gated_deltanet_recompute_w_u_py && PYTHONPATH=.. python autotune.py
"""
import sys
from pathlib import Path

import torch
import helion
import helion.language as hl

# ACF files for this kernel
acf_files = sorted(str(p) for p in Path("/opt/booster_pack").glob("recompute_w_u_fwd_*.acf"))
print(f"Found {len(acf_files)} ACF files: {acf_files}")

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
        v: torch.Tensor,
        beta: torch.Tensor,
        A: torch.Tensor,
        g: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, H, K = k.shape
        V = v.shape[-1]
        C = hl.specialize(A.shape[-1])
        K = hl.specialize(K)
        V = hl.specialize(V)

        w_out = torch.empty_like(k)
        u_out = torch.empty_like(v)

        BH = B * H
        for flat_bh, rt in hl.tile([BH, T], block_size=[1, C]):
            b_idx = flat_bh.begin // H
            h_idx = flat_bh.begin % H

            beta_vals = beta[b_idx, rt, h_idx].to(torch.float32)
            g_vals = g[b_idx, rt, h_idx].to(torch.float32)
            k_chunk = k[b_idx, rt, h_idx, :].to(torch.float32)
            v_chunk = v[b_idx, rt, h_idx, :].to(torch.float32)
            A_chunk = A[b_idx, rt, h_idx, :].to(torch.float32)

            LOG2E = 1.4426950408889634
            k_scaled = k_chunk * (beta_vals * torch.exp2(g_vals * LOG2E))[:, None]
            v_scaled = v_chunk * beta_vals[:, None]

            w_result = hl.dot(A_chunk, k_scaled, out_dtype=torch.float32)
            u_result = hl.dot(A_chunk, v_scaled, out_dtype=torch.float32)

            w_out[b_idx, rt, h_idx, :] = w_result.to(k.dtype)
            u_out[b_idx, rt, h_idx, :] = u_result.to(v.dtype)

        return w_out, u_out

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
    k, v, beta, A, g = data

    result = kernel(k, v, beta, A, g)

    ok, msg = check_implementation(data, result)
    print(f"Correctness: {'PASS' if ok else f'FAIL: {msg}'}")
