"""Run with `python -B kernel_lab/qsa/test_chunk_prefill.py` (CUDA PyTorch + Triton)."""

from argparse import ArgumentParser
from functools import partial
from statistics import median

import torch
import triton

from sparse_gqa_chunk_prefill import _sparse_gqa_chunk_prefill

# Qwen4 MoE TP=1 geometry from test/registered/unit/configs/test_qwen4_config.py.
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
GROUP_SIZE = Q_HEADS // KV_HEADS
TOKEN_BUDGET, COMPRESS_RATIO = 2048, 4
BLOCK_TOPK = TOKEN_BUDGET // COMPRESS_RATIO
TOPK_WIDTH = TOKEN_BUDGET + COMPRESS_RATIO - 1
SCALE = HEAD_DIM**-0.5


def make_indices(num_q, prefix_len):
    num_kv = prefix_len + num_q
    generator = torch.Generator().manual_seed(42)
    indices = torch.full((num_q, TOPK_WIDTH), -1, dtype=torch.int32)
    offsets = torch.arange(COMPRESS_RATIO, dtype=torch.int32)
    for row, visible in enumerate(range(prefix_len + 1, num_kv + 1)):
        complete_blocks, tail_len = divmod(visible, COMPRESS_RATIO)
        if complete_blocks <= BLOCK_TOPK:
            blocks = torch.arange(complete_blocks, dtype=torch.int32)
        else:
            blocks = torch.randperm(
                complete_blocks, dtype=torch.int32, generator=generator
            )[:BLOCK_TOPK]
        tokens = (blocks[:, None] * COMPRESS_RATIO + offsets).flatten()
        count = tokens.numel()
        indices[row, :count] = tokens
        indices[row, count : count + tail_len] = visible - tail_len + offsets[:tail_len]

    visible = torch.arange(prefix_len + 1, num_kv + 1)[:, None]
    counts = (visible // COMPRESS_RATIO).clamp(max=BLOCK_TOPK) * COMPRESS_RATIO
    counts += visible % COMPRESS_RATIO
    valid = indices >= 0
    assert torch.equal(valid, torch.arange(TOPK_WIDTH) < counts)
    assert torch.all(~valid | (indices < visible))
    return indices.cuda()


def launch_chunk_prefill(
    q, k, v, out, indices, cu_q, cu_k, kv_lens, *, block_n, num_warps, num_stages
):
    return _sparse_gqa_chunk_prefill[(q.shape[0], KV_HEADS)](
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        SCALE,
        indices.shape[1],
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *out.stride(),
        indices.stride(0),
        0,
        indices.stride(1),
        NUM_KV_HEADS=KV_HEADS,
        GROUP_SIZE=GROUP_SIZE,
        BLOCK_M=max(16, triton.next_power_of_2(GROUP_SIZE)),
        BLOCK_N=block_n,
        HEAD_DIM=HEAD_DIM,
        SLOT_INDICES=False,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def reference(q, k, v, indices):
    num_q, num_kv = q.shape[0], k.shape[0]
    q_grouped = q.float().view(num_q, KV_HEADS, GROUP_SIZE, HEAD_DIM).transpose(0, 1)
    k_t = k.float().permute(1, 2, 0).contiguous()
    v_grouped = v.float().transpose(0, 1).contiguous()
    output = torch.empty_like(q, dtype=torch.float32)

    for start in range(0, num_q, 32):
        end = min(start + 32, num_q)
        chosen = indices[start:end].long()
        rows = end - start
        # Send -1 padding to a discarded column without masking logical token 0.
        mask = torch.zeros((rows, num_kv + 1), dtype=torch.bool, device=q.device)
        mask.scatter_(1, chosen.masked_fill(chosen < 0, num_kv), True)
        query = q_grouped[:, start:end].reshape(KV_HEADS, rows * GROUP_SIZE, HEAD_DIM)
        scores = (torch.bmm(query, k_t) * SCALE).view(
            KV_HEADS, rows, GROUP_SIZE, num_kv
        )
        scores.masked_fill_(~mask[None, :, None, :num_kv], -torch.inf)
        weights = scores.softmax(dim=-1).view(KV_HEADS, rows * GROUP_SIZE, num_kv)
        context = torch.bmm(weights, v_grouped).view(
            KV_HEADS, rows, GROUP_SIZE, HEAD_DIM
        )
        output[start:end] = context.transpose(0, 1).reshape(rows, Q_HEADS, HEAD_DIM)
    return output


def median_kernel_ms(launch):
    for _ in range(5):
        launch()
    times = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(20)
    ]
    for start, end in times:
        start.record()
        launch()
        end.record()
    times[-1][1].synchronize()
    return median(start.elapsed_time(end) for start, end in times)


@torch.inference_mode()
def main():
    parser = ArgumentParser(description="Benchmark packed sparse GQA chunk prefill")
    parser.add_argument("--num-q", type=int, default=4000)
    parser.add_argument("--prefix-len", type=int, default=2000)
    parser.add_argument("--block-n", type=int, choices=(16, 32), default=32)
    parser.add_argument("--num-warps", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--num-stages", type=int, choices=(1, 2), default=1)
    parser.add_argument("--atol", type=float, default=1e-3)
    args = parser.parse_args()
    num_q, prefix_len = args.num_q, args.prefix_len
    if num_q <= 0 or prefix_len < 0:
        parser.error("--num-q must be positive and --prefix-len must be nonnegative")
    if not 0 <= args.atol < float("inf"):
        parser.error("--atol must be finite and nonnegative")
    num_kv = prefix_len + num_q

    torch.set_float32_matmul_precision("highest")
    generator = torch.Generator(device="cuda").manual_seed(42)
    tensor_options = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
    q = torch.randn((num_q, Q_HEADS, HEAD_DIM), **tensor_options)
    k = torch.randn((num_kv, KV_HEADS, HEAD_DIM), **tensor_options)
    v = torch.randn(k.shape, **tensor_options)
    indices = make_indices(num_q, prefix_len)
    cu_q = torch.tensor([0, num_q], dtype=torch.int64, device="cuda")
    cu_k = torch.tensor([0, num_kv], dtype=torch.int64, device="cuda")
    kv_lens = torch.tensor([num_kv], dtype=torch.int32, device="cuda")
    out = torch.full_like(q, torch.nan)
    launch = partial(
        launch_chunk_prefill,
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        block_n=args.block_n,
        num_warps=args.num_warps,
        num_stages=args.num_stages,
    )

    print(
        f"{torch.cuda.get_device_name()}; PyTorch {torch.__version__}; "
        f"Triton {triton.__version__}"
    )
    print(
        f"batch=1, query={num_q}, cached_prefix={prefix_len}, "
        f"kv={num_kv}, topk_width={TOPK_WIDTH}"
    )
    print(
        f"BLOCK_N={args.block_n}, num_warps={args.num_warps}, "
        f"num_stages={args.num_stages}"
    )
    launch()
    assert out.shape == q.shape and out.dtype == q.dtype
    assert out.isfinite().all(), "Non-finite chunk-prefill output"
    expected = reference(q, k, v, indices)
    actual = out.float()
    rtol = 2e-2
    torch.testing.assert_close(actual, expected, atol=args.atol, rtol=rtol)
    error = actual - expected
    max_abs = error.abs().max().item()
    rmse = error.square().mean().sqrt().item()
    print(
        f"PASS (atol={args.atol:g}, rtol={rtol:g}): "
        f"max_abs={max_abs:.6g}, rmse={rmse:.6g}"
    )
    latency_ms = median_kernel_ms(launch)
    print(f"Kernel latency (median of 20 warm launches): {latency_ms:.3f} ms")


if __name__ == "__main__":
    main()
