# SPDX-License-Identifier: Apache-2.0
"""SM89/SM120 sparse GQA prefill for 16 query heads, 2 KV heads, head_dim 256."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEADS = 16
_KV_HEADS = 2
_HEAD_DIM = 256
_MAX_SEQLEN = 1 << 20
_MAX_BATCH = 65535 // _KV_HEADS
_MIN_BLOCKS = 16
_AHEAD = 0
_CACHE_L1 = True
_WARPS = 1


# Preserve the deployed specialization for auto. The explicit sm120 option
# uses the one-step lookahead measured alongside Pair V1.
@cache_once
def _jit_sparse_gqa_prefill_sm120_module(*, tuned: bool = False) -> Module:
    min_blocks, ahead = (12, 1) if tuned else (_MIN_BLOCKS, _AHEAD)
    l1 = "true" if _CACHE_L1 else "false"
    return load_jit(
        "sparse_gqa_prefill_sm120",
        f"{min_blocks}_{ahead}_{l1}_{_WARPS}",
        cuda_files=["attention/sparse_gqa_prefill_sm120.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sparse_gqa_prefill_sm120::run<{min_blocks}, {ahead}, {l1}, {_WARPS}>",
            )
        ],
    )


def _is_bf16_heads(tensor: torch.Tensor, heads: int) -> bool:
    return (
        tensor.ndim == 3
        and tensor.shape[1:] == (heads, _HEAD_DIM)
        and tensor.dtype == torch.bfloat16
        and tensor.is_contiguous()
    )


def can_use_sparse_gqa_prefill_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_k: int,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    cu_seqlens_k: torch.Tensor | None = None,
) -> bool:
    """Support packed BF16 Q/K/V, with optional separate KV boundaries for prefixes."""
    if not (
        q.is_cuda
        and (current_arch().is_sm(12, 0) or current_arch().is_sm(8, 9))
        and not torch.compiler.is_compiling()
        and _is_bf16_heads(q, _HEADS)
        and _is_bf16_heads(k, _KV_HEADS)
        and _is_bf16_heads(v, _KV_HEADS)
    ):
        return False
    if cu_seqlens_k is None:
        cu_seqlens_k = cu_seqlens
        if k.shape[0] != q.shape[0]:
            return False
    rows = q.shape[0]
    sequences = cu_seqlens.numel() - 1
    return (
        rows > 0
        and 0 < max_seqlen_k <= _MAX_SEQLEN
        and 0 < sequences <= _MAX_BATCH
        and k.shape[0] >= rows
        and v.shape[0] == k.shape[0]
        and indices.ndim == 2
        and indices.shape[0] == rows
        and 1 <= indices.shape[1] <= (1 << 31) - 1
        and indices.dtype == torch.int32
        and indices.is_contiguous()
        and cu_seqlens.ndim == 1
        and cu_seqlens.dtype == torch.int64
        and cu_seqlens.is_contiguous()
        and cu_seqlens_k.shape == cu_seqlens.shape
        and cu_seqlens_k.dtype == torch.int64
        and cu_seqlens_k.is_contiguous()
        and k.data_ptr() % 16 == 0
        and v.data_ptr() % 16 == 0
        and q.data_ptr() % 4 == 0
        and indices.data_ptr() % 4 == 0
        and cu_seqlens.data_ptr() % 8 == 0
        and cu_seqlens_k.data_ptr() % 8 == 0
        and k.device
        == v.device
        == indices.device
        == cu_seqlens.device
        == cu_seqlens_k.device
        == q.device
    )


def sparse_gqa_prefill_sm120(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    max_seqlen_k: int,
    indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    cu_seqlens_k: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    *,
    tuned: bool = False,
) -> torch.Tensor:
    """Packed sparse prefill, including prefixes; indices are sequence-local KV positions.

    Uses a fixed BLOCK_N=16 reduction regardless of batch size. Matches the Triton
    fallbacks bitwise on SM120 with >512 query rows, within BF16 tolerance otherwise.
    """
    out = torch.empty_like(q)
    _jit_sparse_gqa_prefill_sm120_module(tuned=tuned).run(
        q,
        k,
        v,
        out,
        indices,
        cu_seqlens,
        cu_seqlens if cu_seqlens_k is None else cu_seqlens_k,
        float(scale),
        int(max_seqlen_k if max_seqlen_q is None else max_seqlen_q),
    )
    return out
