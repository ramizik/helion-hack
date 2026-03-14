# Helion Kernel Challenge — Current State & Optimization Strategy

## Status: All 5 kernels on leaderboard (v1 frozen at commit d607e55)

---

## 1. causal_conv1d — Causal Depthwise 1D Convolution

### What it does

Each channel convolved independently with causal zero-padding: `out[b,d,t] = bias[d] + Σ w[d,j] * x[b,d,t-W+1+j]`

### Current approach

- Pad input with W-1 zeros on left in `custom_kernel`, then pass to Helion kernel
- 3D tiling over `[B, D, N]` with `block_size=[1, None, None]` — B fixed at 1 (all benchmarks are B=1), D and N tiled from config
- Inner `range(W)` loop (W=4 in benchmarks) is fully unrolled via `hl.specialize(W)`
- Each iteration: load filter weight `w[rd, j]`, load input window `hl.load(x_pad, [bi, rd, rs.index + j])`, multiply-accumulate
- Single float32 accumulator, bias added after loop, cast to output dtype

### Current config

- **Test shapes**: `block_sizes=[1, 256], num_warps=4, num_stages=1` (basic)
- **Benchmark shapes**: Autotuned config with `block_sizes=[1, 1024]`, `tensor_descriptor` indexing, `num_stages=7`, `num_warps=2`, L2 grouping=8, loop_order=[0,2,1]

### What makes it fast / what could improve

- **W=4 is tiny** — the inner loop is just 4 multiply-adds, so the bottleneck is memory bandwidth, not compute
- **Key bottleneck: memory loads** — each output element reads W=4 input elements + 4 filter weights. For D=2560, S=4096, that's ~40M loads
- **Current optimization**: `tensor_descriptor` indexing uses B200 TMA (Tensor Memory Accelerator) for async bulk copies. `num_stages=7` enables deep software pipelining to hide memory latency

### Potential improvements

1. **Own autotuning on B200** — our _TUNED config is borrowed from reference. Running `autotune_effort="full"` ourselves may find better configs, especially with ACF files
2. **ACF files** — `/opt/booster_pack/causal_conv_*.acf` (3 files) may improve PTXAS code generation. Need to add `autotune_search_acf` during autotuning
3. **TileIR backend** — try `ENABLE_TILE=1 HELION_BACKEND=tileir` which bypasses LLVM and compiles directly to CUBIN. May produce better code for this memory-bound kernel
4. **Padding optimization** — currently allocating a new padded tensor. Could eliminate this by handling boundary conditions in the kernel (save one memory allocation)
5. **Vectorized loads** — with W=4 and contiguous memory, could potentially load 4 elements at once using vector types

---

## 2. fp8_quant — Per-Group FP8 E4M3 Quantization (DONE — warm-up, not scored)

### Current approach

- Reshape [T, H] → [N, group_size], one row = one group
- Per-row: absmax → clamp(1e-10) → scale = absmax/448 → quantize = clamp(x/scale, -448, 448)
- Simple 1D tiling over rows

### No further work needed — warm-up problem, not scored.

---

## 3. gated_deltanet_recompute_w_u — WY Transform (Two Batched Matmuls)

### What it does

Per chunk of C=64 timesteps, two matrix multiplies:

- `u = A @ (v * beta)` — [64,64] @ [64,V] → [64,V]
- `w = A @ (k * beta * exp(g))` — [64,64] @ [64,K] → [64,K]

### Current approach

- Tile over `[B*H, T]` with `block_size=[1, C=64]` — each block handles one chunk of one (batch, head)
- Load A chunk [C,C], scale k and v by beta/exp(g) inline, then `hl.dot` for both matmuls
- `hl.specialize(K)`, `hl.specialize(V)`, `hl.specialize(C=64)` for compile-time optimization
- `dot_precision="ieee"` for numerical accuracy

### Current config

- All shapes use autotuned config: `persistent_blocked` PID, `tensor_descriptor` indexing, `num_warps=32`, `maxnreg=32`, `l2_groupings=[16]`, `num_sm_multiplier=16`
- This config is heavily optimized for occupancy and memory throughput

### What makes it fast / what could improve

- **Compute-bound**: [64,64]@[64,128] = 1M FMAs per matmul, 2 matmuls per chunk. With many chunks, this is compute-limited
- **Current strength**: persistent_blocked PID type keeps thread blocks alive across chunks, reducing launch overhead. 32 warps = 1024 threads per block for maximum occupancy
- `**maxnreg=32`** limits registers per thread, increasing occupancy (more blocks per SM)

### Potential improvements

1. **Per-shape autotuning** — different K/V sizes may benefit from different configs (K=64 vs K=128 have very different matmul shapes)
2. **ACF files** — `/opt/booster_pack/recompute_w_u_fwd_*.acf` (5 files) available
3. **TileIR backend** — could generate better CUBIN for the matmul-heavy workload
4. **Fuse scaling into matmul** — instead of `v * beta[:, None]` then dot, could scale A columns instead: `(A * beta[None, :]) @ v`. This changes which tensor gets the elementwise multiply, potentially better for memory access patterns
5. **Consider reducing dot_precision** — if tolerance allows, removing `ieee` enables TF32 matmuls which are 2x faster on B200 tensor cores. Tolerance is rtol=1e-3, atol=1e-3 — TF32 should be fine for most shapes

---

## 4. gated_deltanet_chunk_fwd_o — Output Computation (Hardest to Optimize)

### What it does

Per chunk, combines inter-chunk (state) and intra-chunk (causal attention):

1. `qk = q @ k^T` — [64,K] @ [K,64] → [64,64] attention scores
2. `qk *= exp(g_i - g_j)` — apply gating
3. Apply causal mask (zero where row < col)
4. `local_out = qk @ v` — [64,64] @ [64,V] → [64,V] intra-chunk contribution
5. `global_out = (q * exp(g)) @ h` — [64,K] @ [K,V] → [64,V] inter-chunk contribution
6. `output = (global_out + local_out) * scale`

### Current approach

- Tile over `[B*H, T]` with `block_size=[1, 64]`
- 3 `hl.dot` operations per chunk: q@k^T, qk@v, q@h
- Causal mask via `hl.arange` + comparison + `torch.where`
- Gating via `g_diff = g[:, None] - g[None, :]` then `torch.exp(g_diff)` (numerically stable: g_diff ≤ 0 for i ≥ j)

### Current config

- `num_warps=16`, `tensor_descriptor` indexing for first dim, `loop_orders=[[1, 0]]`
- Single _TUNED config for all shapes

### What makes it fast / what could improve

- **3 matmuls per chunk** — this is the most compute-intensive kernel. For K=V=128, each chunk does ~3.1M FMAs
- **All chunks independent** — embarrassingly parallel across B*H*NT chunks
- **Causal mask** is a [64,64] operation — relatively cheap vs the matmuls

### Potential improvements

1. **Per-shape autotuning** — K=64 vs K=128 have very different workloads. The matmul q@k^T is [64,K]@[K,64]—for K=64 this is a square matmul, for K=128 it's rectangular
2. **ACF files** — `/opt/booster_pack/chunk_fwd_o_*.acf` (7 files!) — most ACF files of any problem, suggesting high sensitivity to PTXAS tuning
3. **TileIR backend** — significant opportunity given 3 fused matmuls
4. **Reduce dot_precision** — tolerance is rtol=1e-3, atol=1e-3. TF32 should work. Removing `ieee` enables hardware TF32 which doubles matmul throughput
5. **Online softmax-style fusion** — instead of materializing the full [64,64] qk matrix, could compute qk and qk@v in a tiled/streamed fashion. But 64×64 is small enough to fit in registers
6. **exp2 trick** — replace `torch.exp(x)` with `torch.exp2(x * 1.4426950408889634)` — GPU exp2 is faster than exp
7. **Warp specialization** — some warps load data while others compute. The reference attention example (blackwell_attention.py) demonstrates this pattern

---

## 5. gated_deltanet_chunk_fwd_h — Inter-Chunk State Recurrence (Sequential Bottleneck)

### What it does

Sequential across chunks (can't parallelize), parallel across B*H:

1. Store state snapshot: `h_out = state`
2. Delta correction: `v_new = u - w @ state` — [64,K] @ [K,tv] → [64,tv]
3. Gate: `diff_gated = v_new * exp(g_end - g_t)` — per-timestep decay
4. Decay state: `state *= exp(g_end)`
5. Update: `state += k^T @ diff_gated` — [K,64] @ [64,tv] → [K,tv]

### Current approach

- Tile over `[B*H, V]` with `block_size=[1, 8]` — tiles V dimension into 8-wide slices
- Inner sequential loop over chunks: `hl.tile(T, block_size=C=64)`
- State is persistent `hl.zeros([K, tv])` that carries across chunks
- 2 `hl.dot` per chunk: `w @ state` and `k^T @ diff_gated`
- **B200 precision fix**: apply decay to `diff` (not to `k`) — mathematically equivalent but avoids numerical precision issue specific to B200 codegen

### Current config

- `num_stages=3`, `num_warps=4`, `tensor_descriptor` indexing, `loop_orders=[[1, 0]]`
- `block_size=[1, 8]` for V tiling — processes 8 V-columns at a time

### What makes it fast / what could improve

- **Sequential bottleneck** — chunks MUST be processed in order. Parallelism comes only from B*H heads and V tiling
- **V tiling at 8** — with V=64, that's 8 tiles per (b,h) pair. With V=128, that's 16 tiles. More tiles = more parallelism but also more overhead
- **Two small matmuls per chunk** — [64,K]@[K,8] and [K,64]@[64,8] — these are very skinny matmuls

### Potential improvements

1. **Increase V tile size** — `block_size=[1, 16]` or `[1, 32]` could improve matmul efficiency (wider tiles = better tensor core utilization). Need to verify correctness and that shared memory fits
2. **Per-shape autotuning** — critical because K=64 vs K=128 changes the matmul shapes dramatically
3. **ACF files** — `/opt/booster_pack/chunk_fwd_h_*.acf` (2 files)
4. **Reduce dot_precision** — tolerance is rtol=2e-2, atol=2e-2 (most relaxed). TF32 should be more than accurate enough. This is the kernel that benefits MOST from dropping IEEE precision since the tolerances are 20x looser
5. **Process multiple (b,h) pairs per block** — if V tile is larger, each block has more work, better hiding the sequential dependency
6. **exp2 trick** — same as fwd_o, replace `torch.exp` with `torch.exp2(x * LOG2E)`
7. **Avoid materializing diff_gated** — currently `diff_gated = diff * alpha[:, None]` creates an intermediate. Could fuse into the dot product somehow

---

## Cross-Cutting Optimization Strategies

### 1. Autotuning (Highest ROI)

**We're using borrowed configs.** Running our own autotuning on B200 SSH is the single highest-ROI activity:

```bash
# In tmux on B200:
source ~/helion_env/bin/activate
cd ~/problems/<dir>
PYTHONPATH=.. python -c '
from submission import _make_kernel
import helion
# Run kernel with autotune_effort="full" for each benchmark shape
# Copy the printed config into SHAPE_CONFIGS
'
```

### 2. ACF Files

24 ACF files available across all problems. These tune PTXAS (the NVIDIA PTX assembler) without changing kernel logic. Free performance:

```python
from pathlib import Path
acf_files = sorted(str(p) for p in Path("/opt/booster_pack").glob("<pattern>*.acf"))
@helion.kernel(autotune_search_acf=acf_files, ...)
```

### 3. TileIR Backend

Alternative compilation pipeline on B200:

```python
import os
os.environ["ENABLE_TILE"] = "1"
os.environ["HELION_BACKEND"] = "tileir"
import helion  # after env vars
```

Generates `num_ctas`, `occupancy` config fields. Try for each kernel and compare.

### 4. Precision Relaxation — TESTED, ALL FAIL

**TESTED on B200: dropping `dot_precision="ieee"` fails ALL 3 GDN kernels.**

| Kernel        | Tolerance | Can drop IEEE? | Mismatches without IEEE |
| ------------- | --------- | -------------- | ---------------------- |
| causal_conv1d | rtol=1e-4 | Not tested     | N/A (no hl.dot)        |
| recompute_w_u | rtol=1e-3 | **NO**         | 779-6904 per test      |
| chunk_fwd_o   | rtol=1e-3 | **NO**         | 4877-80528 per test    |
| chunk_fwd_h   | rtol=2e-2 | **NO**         | 147-1238 per test      |

TF32 precision is insufficient even for rtol=2e-2. **IEEE precision is mandatory for all GDN kernels.** Do not revisit.

### 5. Per-Shape Configs

Currently most kernels use one config for all shapes. Different shapes have different optimal configs:

- K=64,V=64: smaller matmuls, may prefer more warps/stages
- K=128,V=128: larger matmuls, may prefer fewer warps, more register pressure
- Large T (2048): more chunks, benefits from persistent kernels
- Large B*H: more parallelism, less need for V-tiling in fwd_h

---

## Priority Ranking for Next Improvements


| Priority | Action                                     | Kernel                     | Expected Impact            |
| -------- | ------------------------------------------ | -------------------------- | -------------------------- |
| 1        | Own autotuning with ACF on B200            | All 4 scored               | 1.2-2.4x per the reference |
| 2        | Try TileIR backend                         | All 4 scored               | Unknown, potentially large |
| 3        | Per-shape autotuning (different K/V)       | All 4 scored               | 1.1-1.5x                   |
| 4        | Increase V tile size for fwd_h             | chunk_fwd_h                | 1.1-1.3x                   |
| 5        | exp2 trick                                 | fwd_o, fwd_h               | ~5-10%                     |
| ~~X~~    | ~~Drop dot_precision="ieee"~~              | ~~All GDN~~                | ~~TESTED: FAILS ALL~~      |


---

## Questions for Advisors

1. **Autotuning strategy**: What's the fastest way to autotune on B200? `autotune_effort="full"` takes hours. Is there a smarter search strategy? Answer: Try with none first to verify that it works, then use quick, too to see performance (30% of time)
2. **Precision**: For fwd_h (rtol=2e-2), can we safely remove IEEE precision AND use half-precision accumulation? Or is float32 accumulation still needed? Answer: Negative 3 or 4. Part of eval. Do range and pick best

