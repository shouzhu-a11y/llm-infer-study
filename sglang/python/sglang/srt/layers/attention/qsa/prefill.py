# SPDX-License-Identifier: Apache-2.0
"""CUDA selection and stream-local scratch for ordinary packed QSA prefill."""

from __future__ import annotations

import logging
from collections import Counter
from typing import TYPE_CHECKING

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.layers.attention.qsa.config import QSAProfile

logger = logging.getLogger(__name__)


class QSAPrefill:
    """Per-backend dispatch state. Counters count launches at the Python boundary."""

    def __init__(self, backend: str = "auto"):
        if backend not in ("auto", "triton", "sm120", "pair"):
            raise ValueError(f"Unknown QSA prefill backend {backend!r}")
        self.backend = backend
        self._plans: dict[tuple[torch.device, int], torch.Tensor] = {}
        self.workspace_bytes = 0
        self.calls = Counter()
        self.rows = Counter()
        self.fallbacks = Counter()
        logger.info("QSA prefill requested=%s", backend)

    def _workspace(self, q: torch.Tensor, batch_size: int) -> torch.Tensor:
        from sglang.kernels.ops.attention.sparse_gqa_prefill_pair import PLAN_WORDS

        # Every sequence can have an odd final row. Consecutive layers on a
        # stream reuse storage, but must rebuild the plan from this layer's Top-K.
        records = (q.shape[0] + batch_size) // 2
        key = (q.device, torch.cuda.current_stream(q.device).cuda_stream)
        plan = self._plans.get(key)
        if plan is None or plan.shape[0] < records:
            plan = torch.empty(
                (records, PLAN_WORDS), dtype=torch.int32, device=q.device
            )
            self._plans[key] = plan
            self.workspace_bytes = sum(t.nbytes for t in self._plans.values())
            logger.info("QSA pair workspace reserved_bytes=%d", self.workspace_bytes)
        return plan

    def _record(self, path: str, rows: int, reason: str | None = None):
        self.calls[path] += 1
        self.rows[path] += rows
        if reason:
            self.fallbacks[reason] += 1
        if self.calls[path] == 1 or (reason and self.fallbacks[reason] == 1):
            logger.info(
                "QSA prefill requested=%s actual=%s rows=%d fallback=%s",
                self.backend,
                path,
                rows,
                reason or "none",
            )
        if self.calls[path] % 1024 == 0:
            logger.info(
                "QSA prefill requested=%s calls=%s rows=%s fallbacks=%s workspace_bytes=%d",
                self.backend,
                dict(self.calls),
                dict(self.rows),
                dict(self.fallbacks),
                self.workspace_bytes,
            )

    def try_cuda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        indices: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        scale: float,
        *,
        extend_lens: list[int],
        sequence_lens: list[int],
        max_q: int,
        max_k: int,
        packed: bool,
        mode: ForwardMode,
        profile: QSAProfile | None,
        expanded_blocks: bool,
    ) -> torch.Tensor | None:
        """Return None to use the caller's original fresh or chunk Triton path."""

        def triton(reason: str | None = None):
            self._record(
                "triton_chunk" if packed else "triton_fresh", q.shape[0], reason
            )
            return None

        if self.backend == "triton":
            return triton()

        from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import (
            can_use_sparse_gqa_prefill_sm120,
            sparse_gqa_prefill_sm120,
        )
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        if sum(extend_lens) != q.shape[0]:
            return triton("row_count")
        if is_batch_invariant_mode_enabled():
            return triton("batch_invariant")
        if not can_use_sparse_gqa_prefill_sm120(q, k, v, max_k, indices, cu_q, cu_k):
            return triton("unsupported_cuda_inputs")

        if self.backend == "pair" and mode == ForwardMode.EXTEND:
            from sglang.kernels.ops.attention.sparse_gqa_prefill_pair import (
                MAX_KV,
                sparse_gqa_prefill_pair,
            )

            if not expanded_blocks:
                return triton("untrusted_indices")
            if (
                profile is None
                or profile.compress_ratio != 4
                or profile.budget != 2048
                or indices.shape[1] != 2051
            ):
                return triton("qsa_layout")
            if max_k > MAX_KV:
                return triton("kv_exceeds_32768")
            if (
                len(extend_lens) != len(sequence_lens)
                or len(extend_lens) != cu_q.numel() - 1
                or sum(sequence_lens) != k.shape[0]
                or any(not 0 <= n <= m for n, m in zip(extend_lens, sequence_lens))
            ):
                return triton("sequence_lengths")
            # Breakable graph attention runs eagerly. During actual capture,
            # no growable workspace address may be retained by a replay.
            if torch.cuda.is_current_stream_capturing():
                return triton("stream_capture")
            out = sparse_gqa_prefill_pair(
                q,
                k,
                v,
                indices,
                cu_q,
                cu_k,
                self._workspace(q, len(extend_lens)),
                scale,
                max_q,
                max_k,
            )
            self._record("pair", q.shape[0])
            return out

        # Mixed batches in pair mode keep the pre-existing auto selection.
        tuned = self.backend == "sm120"
        out = sparse_gqa_prefill_sm120(
            q,
            k,
            v,
            max_k,
            indices,
            cu_q,
            scale,
            cu_seqlens_k=cu_k,
            max_seqlen_q=max_q,
            tuned=tuned,
        )
        self._record(
            "sm120_12_1" if tuned else "sm120_16_0",
            q.shape[0],
            "non_extend" if self.backend == "pair" else None,
        )
        return out
