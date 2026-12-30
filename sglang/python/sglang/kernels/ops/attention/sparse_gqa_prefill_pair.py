# SPDX-License-Identifier: Apache-2.0
"""SM89/SM120 paired QSA prefill on packed BF16 KV."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_KV = 32768
PLAN_WORDS = 1032  # Four lengths and up to 2 * 513 block IDs, aligned.


@cache_once
def _jit_sparse_gqa_prefill_pair_module() -> Module:
    return load_jit(
        "sparse_gqa_prefill_pair",
        "v1",
        cuda_files=["attention/sparse_gqa_prefill_pair.cuh"],
        cuda_wrappers=[("run", "sglang::sparse_gqa_prefill_sm120::pair::run<6>")],
    )


def sparse_gqa_prefill_pair(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    workspace: torch.Tensor,
    scale: float,
    max_seqlen_q: int,
    max_seqlen_k: int,
) -> torch.Tensor:
    """Compute attention for adjacent queries, pairing within each request.

    Requires contiguous BF16 [Q,16,256] and [K,2,256] operands, int64 packed
    boundaries, and expanded int32 [Q,2051] QSA indices. Every row consists of
    distinct complete four-token blocks, the visible causal tail, then -1.
    Sequence lengths must satisfy 0 <= q_len <= k_len <= 32768. The caller
    supplies the true maxima and an exclusive int32 workspace of at least
    [(Q + batch_size) // 2, PLAN_WORDS]. Its contents change on every call.
    """
    out = torch.empty_like(q)
    _jit_sparse_gqa_prefill_pair_module().run(
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        workspace,
        float(scale),
        max_seqlen_q,
        max_seqlen_k,
    )
    return out
