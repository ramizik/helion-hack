# Helion Hackathon Kernels

https://www.gpumode.com/leaderboard/770?tab=rankings
https://www.gpumode.com/leaderboard/769?tab=rankings
https://www.gpumode.com/leaderboard/768?tab=rankings
https://www.gpumode.com/leaderboard/766?tab=rankings


High-performance GPU kernels built with [Helion](https://github.com/pytorch-labs/helion) (Python DSL on top of Triton/PyTorch) for the PyTorch Helion Hackathon.

## Goal

Write the fastest correct GPU kernels for 5 problems, scored on NVIDIA B200 GPUs via the GPU MODE leaderboard:

| Problem | Description | Points |
|---------|-------------|--------|
| `fp8_quant` | Per-group FP8 E4M3 quantization | 100 |
| `causal_conv1d` | Causal depthwise 1D convolution | 1100 |
| `gated_deltanet_chunk_fwd_h` | Inter-chunk state recurrence | 1100 |
| `gated_deltanet_chunk_fwd_o` | Chunk output computation | 1100 |
| `gated_deltanet_recompute_w_u` | WY transform for keys/values | 1100 |

## Setup

```bash
pip install -r requirements.txt
```

## Structure

- `problems/` — Problem definitions, reference implementations, and submissions
- `documentation/` — Helion API reference, examples, and research papers
- `scripts/` — Testing and benchmarking utilities
