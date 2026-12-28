# SPDX-License-Identifier: Apache-2.0
"""SM89/SM120 sparse GQA prefill parity, prefix KV packing, and dispatch tests."""

import sys
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import (
    can_use_sparse_gqa_prefill_sm120,
    sparse_gqa_prefill_sm120,
)
from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
)
from sglang.srt.layers.attention.qsa.sparse_attn import (
    pack_qsa_prefill_kv,
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

# A marker, not pytest.skip(): the suite runs this file as a script.
pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() in ((8, 9), (12, 0))
    ),
    reason="SM89 or SM120 required",
)


def _kv(total, fp4, gen):
    if not fp4:
        return (torch.randn((total, 2, 256), device="cuda", generator=gen) * 0.2).to(
            torch.bfloat16
        )
    # The FP4 KV path packs dequantized FP4 rows before prefill attention.
    codes = torch.randint(
        0, 256, (total, 2, 128), dtype=torch.uint8, device="cuda", generator=gen
    )
    scales = (
        (torch.rand(total, 2, 16, device="cuda", generator=gen) * 0.05 + 0.01)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    return dequantize_compressed_kv_fp4(codes, scales).to(torch.bfloat16).contiguous()


# The BF16 KV path falls back to sparse_gqa_fwd_interface_triton and the FP4 KV
# path to sparse_gqa_fwd_interface_triton_ck. SM120 preserves bit-exact parity
# with their BLOCK_N=16 regime; SM89's Triton lowering can differ in low bits.
@pytest.mark.parametrize("fp4", [False, True])
@pytest.mark.parametrize(
    "seqlens", [[1], [17, 33], [512], [513], [1024], [700, 900], [600] * 4, [8192]]
)
@pytest.mark.parametrize("topk", [64, 512, 2048])
@torch.inference_mode()
def test_sparse_gqa_prefill_sm120_bit_exact(seqlens: list[int], topk: int, fp4: bool):
    gen = torch.Generator(device="cuda").manual_seed(42)
    total = sum(seqlens)
    q = (torch.randn((total, 16, 256), device="cuda", generator=gen) * 0.2).to(
        torch.bfloat16
    )
    k, v = _kv(total, fp4, gen), _kv(total, fp4, gen)
    cu = torch.tensor(
        [0] + torch.tensor(seqlens).cumsum(0).tolist(),
        dtype=torch.int64,
        device="cuda",
    )
    indices = torch.full((total, topk), -1, dtype=torch.int32, device="cuda")
    offset = 0
    for length in seqlens:
        for row in range(length):
            count = min(row + 1, topk)
            picked = torch.randperm(row + 1, device="cuda", generator=gen)[:count]
            indices[offset + row, :count] = torch.sort(picked)[0].to(torch.int32)
        offset += length

    scale = 256**-0.5
    max_seqlen = max(seqlens)
    assert can_use_sparse_gqa_prefill_sm120(q, k, v, max_seqlen, indices, cu)
    actual = sparse_gqa_prefill_sm120(q, k, v, max_seqlen, indices, cu, scale)
    expected = sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen, indices, cu, scale)
    if total > 512 and torch.cuda.get_device_capability() == (12, 0):
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
    lengths = torch.tensor(seqlens, dtype=torch.int32, device="cuda")
    expected_ck = sparse_gqa_fwd_interface_triton_ck(
        q, k, v, indices, cu, cu, lengths, scale, max_q=max_seqlen
    )
    if total > 512 and torch.cuda.get_device_capability() == (12, 0):
        assert torch.equal(actual, expected_ck)
    else:
        torch.testing.assert_close(actual, expected_ck, rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn, "fp4"])
@pytest.mark.parametrize(
    "q_lens,prefix_lens,topk",
    [
        ([1], [1024], 64),
        ([17, 0, 33], [31, 65, 128], 67),
        ([0, 257, 256], [9, 127, 0], 513),
    ],
)
@torch.inference_mode()
def test_sparse_gqa_prefill_prefix(q_lens, prefix_lens, topk, cache_dtype):
    gen = torch.Generator(device="cuda").manual_seed(43)
    kv_lens = [q + p for q, p in zip(q_lens, prefix_lens)]
    total_q, total_k = sum(q_lens), sum(kv_lens)
    cu_q = torch.tensor([0, *accumulate(q_lens)], device="cuda", dtype=torch.int64)
    cu_k = torch.tensor([0, *accumulate(kv_lens)], device="cuda", dtype=torch.int64)
    q = (torch.randn(total_q, 16, 256, device="cuda", generator=gen) * 0.2).bfloat16()

    # Deliberately scrambled physical slots and request IDs: the attention kernel
    # must see packed logical KV, including the prefix and current chunk.
    req_indices = torch.tensor(
        [2, 0, 1][: len(q_lens)], device="cuda", dtype=torch.int32
    )
    slot_table = torch.zeros(3, max(kv_lens), device="cuda", dtype=torch.int32)
    slots = torch.randperm(total_k, device="cuda", generator=gen).int()
    for req, start, length in zip(req_indices, [0, *accumulate(kv_lens)], kv_lens):
        slot_table[req, :length] = slots[start : start + length]
    scales = (None, None)
    if cache_dtype == "fp4":
        k, v = [
            torch.randint(
                0,
                256,
                (total_k, 2, 128),
                device="cuda",
                dtype=torch.uint8,
                generator=gen,
            )
            for _ in range(2)
        ]
        scales = tuple(
            (torch.rand(total_k, 2, 16, device="cuda", generator=gen) * 0.05 + 0.01)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            for _ in range(2)
        )
        logical_k, logical_v = [
            dequantize_compressed_kv_fp4(x, sf).bfloat16()[slots.long()]
            for x, sf in zip((k, v), scales)
        ]
    else:
        k, v = [_kv(total_k, False, gen).to(cache_dtype) for _ in range(2)]
        logical_k, logical_v = [x.bfloat16()[slots.long()] for x in (k, v)]
    packed_k, packed_v = pack_qsa_prefill_kv(
        k=k,
        v=v,
        req_to_token=slot_table,
        req_indices=req_indices,
        cu_k=cu_k,
        total_k=total_k,
        max_k=max(kv_lens),
        output_dtype=q.dtype,
        k_scales=scales[0],
        v_scales=scales[1],
    )
    assert torch.equal(packed_k, logical_k)
    assert torch.equal(packed_v, logical_v)

    indices = torch.full((total_q, topk), -1, device="cuda", dtype=torch.int32)
    offset = 0
    for length, prefix in zip(q_lens, prefix_lens):
        for row in range(length):
            visible = prefix + row + 1
            picked = torch.randperm(visible, device="cuda", generator=gen)[:topk]
            indices[offset + row, : picked.numel()] = picked.sort()[0].int()
        offset += length
    scale = 256**-0.5
    assert not can_use_sparse_gqa_prefill_sm120(
        q, packed_k, packed_v, max(kv_lens), indices, cu_q
    )
    assert can_use_sparse_gqa_prefill_sm120(
        q, packed_k, packed_v, max(kv_lens), indices, cu_q, cu_seqlens_k=cu_k
    )
    actual = sparse_gqa_prefill_sm120(
        q,
        packed_k,
        packed_v,
        max(kv_lens),
        indices,
        cu_q,
        scale,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max(q_lens),
    )
    expected = sparse_gqa_fwd_interface_triton_ck(
        q,
        logical_k,
        logical_v,
        indices,
        cu_q,
        cu_k,
        torch.tensor(kv_lens, device="cuda", dtype=torch.int32),
        scale,
        max_q=max(q_lens),
    )
    if total_q > 512 and torch.cuda.get_device_capability() == (12, 0):
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)

    # The fixed reduction must remain batch invariant across the old 512-row
    # dispatch boundary, even when each request has a different prefix length.
    q_start, k_start = 0, 0
    for q_len, kv_len in zip(q_lens, kv_lens):
        if q_len:
            alone = sparse_gqa_prefill_sm120(
                q[q_start : q_start + q_len],
                packed_k[k_start : k_start + kv_len],
                packed_v[k_start : k_start + kv_len],
                kv_len,
                indices[q_start : q_start + q_len],
                torch.tensor([0, q_len], device="cuda", dtype=torch.int64),
                scale,
                cu_seqlens_k=torch.tensor(
                    [0, kv_len], device="cuda", dtype=torch.int64
                ),
                max_seqlen_q=q_len,
            )
            assert torch.equal(alone, actual[q_start : q_start + q_len])
        q_start += q_len
        k_start += kv_len


@pytest.mark.parametrize(
    "dtype,size", [(torch.int32, 2), (torch.int64, 1), (torch.int64, 3)]
)
def test_sparse_gqa_prefill_rejects_invalid_kv_boundaries(dtype, size):
    q = torch.empty(1, 16, 256, dtype=torch.bfloat16, device="cuda")
    k = torch.empty(2, 2, 256, dtype=torch.bfloat16, device="cuda")
    indices = torch.zeros(1, 1, dtype=torch.int32, device="cuda")
    cu_q = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    cu_k = torch.zeros(size, dtype=dtype, device="cuda")
    assert not can_use_sparse_gqa_prefill_sm120(q, k, k, 2, indices, cu_q, cu_k)


@pytest.mark.parametrize("prefix", [0, 65])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("batch_invariant", [False, True])
@torch.inference_mode()
def test_sparse_gqa_prefill_backend_dispatch(
    prefix, cache_dtype, batch_invariant, monkeypatch
):
    from sglang.kernels.ops.attention import sparse_gqa_prefill_sm120 as kernel
    from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend_module
    from sglang.srt.model_executor.forward_mode import ForwardMode

    q_lens = [17, 33]
    kv_lens = [prefix + q_lens[0], q_lens[1]]
    gen = torch.Generator(device="cuda").manual_seed(44)
    total_q, total_k = sum(q_lens), sum(kv_lens)
    # Extra Q/K/V rows exercise output padding without passing padding to attention.
    q = (
        torch.randn(total_q + 3, 16, 256, device="cuda", generator=gen) * 0.2
    ).bfloat16()
    new_k, new_v = [_kv(total_q + 3, False, gen) for _ in range(2)]
    k_cache, v_cache = [_kv(total_k, False, gen).to(cache_dtype) for _ in range(2)]
    slots = torch.randperm(total_k, device="cuda", generator=gen).int()
    slot_table = torch.zeros(2, max(kv_lens), device="cuda", dtype=torch.int32)
    slot_table[1, : kv_lens[0]] = slots[: kv_lens[0]]
    slot_table[0, : kv_lens[1]] = slots[kv_lens[0] :]
    out_cache_loc = torch.cat([slots[prefix : kv_lens[0]], slots[kv_lens[0] :]])

    def store(layer, loc, k, v):
        k_cache[loc.long()] = k[:total_q].to(cache_dtype)
        v_cache[loc.long()] = v[:total_q].to(cache_dtype)

    cache = SimpleNamespace(key=lambda: k_cache, value=lambda: v_cache)
    backend = backend_module.QwenSparseAttnBackend.__new__(
        backend_module.QwenSparseAttnBackend
    )
    backend._fused_kv_pool_eligible = False
    backend._fp4_kv = lambda _: None
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(
            read=lambda _: cache, layer=lambda _: SimpleNamespace(store=store)
        )
    )
    backend.req_to_token_pool = SimpleNamespace(req_to_token=slot_table)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=q_lens,
        seq_lens_cpu=kv_lens,
        extend_seq_lens=torch.tensor(q_lens, device="cuda", dtype=torch.int32),
        req_pool_indices=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
        out_cache_loc=out_cache_loc,
    )
    layer = SimpleNamespace(
        layer_id=0, tp_q_head_num=16, head_dim=256, scaling=256**-0.5
    )
    indices = torch.cat(
        [
            torch.where(
                torch.arange(67, device="cuda")[None, :]
                <= p + torch.arange(n, device="cuda")[:, None],
                torch.arange(67, device="cuda")[None, :],
                -1,
            )
            for n, p in zip(q_lens, [prefix, 0])
        ]
    ).int()
    dispatch = Mock(wraps=kernel.sparse_gqa_prefill_sm120)
    monkeypatch.setattr(kernel, "sparse_gqa_prefill_sm120", dispatch)
    monkeypatch.setattr(
        "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
        lambda: batch_invariant,
    )
    # The Triton fallback imports this predicate into its own module namespace.
    monkeypatch.setattr(
        "sglang.srt.layers.attention.qsa.sparse_attn.is_batch_invariant_mode_enabled",
        lambda: batch_invariant,
    )
    actual = backend._forward_extend(
        q, new_k, new_v, layer, batch, topk_indices=indices
    )
    assert dispatch.call_count == (0 if batch_invariant else 1)
    assert torch.count_nonzero(actual[total_q:]) == 0
    actual = actual.view(-1, 16, 256)

    # Independent FP32 sparse softmax reference over the stored prefix + chunk.
    logical_k, logical_v = [x.bfloat16()[slots.long()] for x in (k_cache, v_cache)]
    if prefix == 0:
        logical_k, logical_v = new_k[:total_q], new_v[:total_q]
    q_start, k_start = 0, 0
    for q_len, kv_len in zip(q_lens, kv_lens):
        selected = indices[q_start : q_start + q_len]
        keys = (
            logical_k[k_start + selected.clamp_min(0).long()]
            .repeat_interleave(8, dim=2)
            .float()
        )
        values = (
            logical_v[k_start + selected.clamp_min(0).long()]
            .repeat_interleave(8, dim=2)
            .float()
        )
        scores = (
            torch.einsum("qhd,qkhd->qhk", q[q_start : q_start + q_len].float(), keys)
            * layer.scaling
        )
        scores.masked_fill_(selected[:, None, :] < 0, -torch.inf)
        expected = torch.einsum("qhk,qkhd->qhd", scores.softmax(-1), values).bfloat16()
        torch.testing.assert_close(
            actual[q_start : q_start + q_len], expected, rtol=1e-2, atol=1e-3
        )
        q_start += q_len
        k_start += kv_len


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
