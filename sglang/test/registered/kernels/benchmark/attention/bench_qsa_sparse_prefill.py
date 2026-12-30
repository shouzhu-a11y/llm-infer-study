# SPDX-License-Identifier: Apache-2.0
"""QSA prefill from expanded Top-K through output, including Pair preparation."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.sparse_gqa_prefill_pair import (
    PLAN_WORDS,
    sparse_gqa_prefill_pair,
)
from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import (
    sparse_gqa_prefill_sm120,
)
from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
from sglang.srt.layers.attention.qsa.sparse_attn import (
    sparse_gqa_fwd_interface_triton_ck,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=12, stage="base-b-kernel-benchmark", runner_config="1-gpu-small"
)


@marker.parametrize(
    "rows,shared", [(12, 384), (512, 256), (2048, 416)], [(12, 384), (512, 256)]
)
@marker.benchmark("impl", ["triton", "auto", "sm120", "pair"])
def benchmark(rows: int, shared: int, impl: str):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (8, 9),
        (12, 0),
    ):
        marker.skip("requires SM89 or SM120")
    prefix = 8192
    gen = torch.Generator(device="cuda").manual_seed(42)

    def data(n, heads):
        return torch.randn(
            n, heads, 256, device="cuda", generator=gen, dtype=torch.bfloat16
        )

    q, k, v = data(rows, 16), data(prefix + rows, 2), data(prefix + rows, 2)
    cu_q = torch.tensor([0, rows], device="cuda")
    cu_k = torch.tensor([0, prefix + rows], device="cuda")
    lens = torch.tensor([prefix + rows], device="cuda", dtype=torch.int32)
    # Give each row 512 distinct prefix blocks with exactly 'shared' in common.
    perm = torch.rand(rows // 2, prefix // 4, device="cuda", generator=gen).argsort(1)
    blocks = torch.stack(
        [perm[:, :512], perm[:, 512 - shared : 1024 - shared]], dim=1
    ).reshape(rows, 512)
    idx = expand_qsa_block_indices(
        blocks.int(),
        prefix + torch.arange(rows, device="cuda"),
        lens.expand(rows),
        4,
        2048,
    )
    plan = (
        torch.empty((rows // 2, PLAN_WORDS), dtype=torch.int32, device="cuda")
        if impl == "pair"
        else None
    )

    def call(q, k, v, idx, cu_q, cu_k, lens, plan):
        if impl == "triton":
            return sparse_gqa_fwd_interface_triton_ck(
                q, k, v, idx, cu_q, cu_k, lens, 1 / 16, max_q=rows
            )
        if impl == "pair":
            return sparse_gqa_prefill_pair(
                q, k, v, idx, cu_q, cu_k, plan, 1 / 16, rows, prefix + rows
            )
        return sparse_gqa_prefill_sm120(
            q, k, v, prefix + rows, idx, cu_q, 1 / 16, cu_k, rows, tuned=impl == "sm120"
        )

    return marker.do_bench(
        call,
        input_args=(q, k, v, idx, cu_q, cu_k, lens, plan),
        warmup_iters=5,
        replay_iters=40,
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
