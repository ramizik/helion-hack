#!POPCORN leaderboard fp8_quant
#!POPCORN gpu B200_Nebius

from task import input_t, output_t

import torch
import helion
import helion.language as hl

# Per-shape configs: map (num_tokens, hidden_dim, group_size)
_DEFAULT = helion.Config(block_sizes=[1], num_warps=4, num_stages=1)

SHAPE_CONFIGS: dict[tuple, helion.Config] = {
    # Test shapes
    (1, 256, 64): _DEFAULT,
    (4, 512, 128): _DEFAULT,
    (16, 1024, 64): _DEFAULT,
    (1, 4096, 128): _DEFAULT,
    (8, 4096, 128): _DEFAULT,
    # Benchmark shapes
    (1, 4096, 128): _DEFAULT,
    (16, 4096, 128): _DEFAULT,
    (256, 4096, 128): _DEFAULT,
    (256, 8192, 128): _DEFAULT,
    (4096, 7168, 128): _DEFAULT,
}


def _make_kernel(config: helion.Config):
    @helion.kernel(static_shapes=True, config=config)
    def kernel(
        data: torch.Tensor,
        scales_out: torch.Tensor,
    ) -> torch.Tensor:
        nrows = data.size(0)
        ncols = hl.specialize(data.size(1))
        MAX_VAL = 448.0
        qout = torch.empty(nrows, ncols, dtype=torch.float32, device=data.device)

        for rr in hl.tile(nrows):
            row = data[rr, :].to(torch.float32)
            amax = torch.amax(torch.abs(row), -1)
            amax = torch.clamp(amax, min=1e-10)
            scale = amax / MAX_VAL
            q = torch.clamp(row / scale[:, None], -448.0, 448.0)
            qout[rr, :] = q
            scales_out[rr] = scale

        return qout

    return kernel


_KERNELS = {shape: _make_kernel(cfg) for shape, cfg in SHAPE_CONFIGS.items()}


def custom_kernel(data: input_t) -> output_t:
    x, x_q, x_s = data
    T, H = x.shape
    G = x_s.shape[1]
    gsz = H // G
    N = T * G

    kernel = _KERNELS[(T, H, gsz)]
    flat_in = x.reshape(N, gsz)
    flat_s = x_s.reshape(N)
    flat_q = kernel(flat_in, flat_s)

    x_q[...] = flat_q.reshape(T, H)
    x_s[...] = flat_s.reshape(T, G)
    return x_q, x_s
