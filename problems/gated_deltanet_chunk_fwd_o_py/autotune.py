#!/usr/bin/env python3
"""Autotune chunk_fwd_o on B200 with ACF files.
Run in tmux on B200: source ~/helion_env/bin/activate && cd ~/problems/gated_deltanet_chunk_fwd_o_py && PYTHONPATH=.. python autotune.py
"""
import sys
from pathlib import Path

import torch
import helion
import helion.language as hl

# ACF files for this kernel
acf_files = sorted(str(p) for p in Path("/opt/booster_pack").glob("chunk_fwd_o_*.acf"))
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
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        B, T, H, K = q.shape
        V = v.shape[-1]
        C = 64
        K = hl.specialize(K)
        V = hl.specialize(V)

        out = torch.empty_like(v)
        BH = B * H

        for flat_bh, tile_t in hl.tile([BH, T], block_size=[1, C]):
            b_idx = flat_bh.begin // H
            h_idx = flat_bh.begin % H
            c_idx = tile_t.begin // C

            g_vals = g[b_idx, tile_t, h_idx].to(torch.float32)
            q_chunk = q[b_idx, tile_t, h_idx, :].to(torch.float32)
            k_chunk = k[b_idx, tile_t, h_idx, :].to(torch.float32)
            v_chunk = v[b_idx, tile_t, h_idx, :]

            LOG2E = 1.4426950408889634

            qk = hl.dot(q_chunk, k_chunk.T)
            g_diff = g_vals[:, None] - g_vals[None, :]
            qk = qk * torch.exp2(g_diff * LOG2E)
            idx = hl.arange(tile_t.block_size)
            mask = idx[:, None] >= idx[None, :]
            qk = torch.where(mask, qk, 0.0)
            acc = hl.dot(qk.to(v.dtype), v_chunk)

            q_g = q_chunk * torch.exp2(g_vals * LOG2E)[:, None]
            acc = hl.dot(q_g, h[b_idx, c_idx, h_idx, :, :], acc=acc)

            out[b_idx, tile_t, h_idx, :] = (acc * scale).to(out.dtype)

        return out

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
    q, k, v_new, h, g = data
    scale = K ** -0.5

    result = kernel(q, k, v_new, h, g, scale)

    ok, msg = check_implementation(data, result)
    print(f"Correctness: {'PASS' if ok else f'FAIL: {msg}'}")
