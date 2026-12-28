"""Run with `python -B kernel_lab/qsa/test_sparse_gqa_sm120.py` (CUDA PyTorch + nvcc)."""

from argparse import ArgumentParser, BooleanOptionalAction
import ctypes
from functools import partial
import hashlib
from pathlib import Path
import shutil
import subprocess

import torch

from test_chunk_prefill import (
    HEAD_DIM,
    KV_HEADS,
    Q_HEADS,
    SCALE,
    TOPK_WIDTH,
    launch_chunk_prefill,
    make_indices,
    median_kernel_ms,
    reference,
)

SCRIPT_DIR = Path(__file__).resolve().parent
CU_PATH = SCRIPT_DIR / "sparse_gqa_prefill_sm120.cu"
BUILD_DIR = SCRIPT_DIR / "build"


def build_and_load_library(*, min_blocks: int, ahead: int, cache_l1: bool, warps: int):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc not found in PATH")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    src_hash = hashlib.sha256(CU_PATH.read_bytes()).hexdigest()[:12]
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    so_path = (
        BUILD_DIR
        / f"sparse_gqa_prefill_sm120_{arch}_mb{min_blocks}_ah{ahead}_l1{int(cache_l1)}_w{warps}_{src_hash}.so"
    )
    if not so_path.exists():
        tmp_path = so_path.with_suffix(".tmp.so")
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            f"-arch={arch}",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            f"-DK_MIN_BLOCKS={min_blocks}",
            f"-DK_AHEAD={ahead}",
            f"-DK_CACHE_L1={int(cache_l1)}",
            f"-DK_WARPS={warps}",
            "-Xptxas",
            "-v",
            str(CU_PATH),
            "-o",
            str(tmp_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nvcc failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            )
        tmp_path.replace(so_path)
        for line in proc.stderr.splitlines():
            if "ptxas info" in line:
                print(line)

    lib = ctypes.CDLL(str(so_path))
    lib.launch_sparse_gqa_prefill.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.launch_sparse_gqa_prefill.restype = ctypes.c_int
    lib.launch_sparse_gqa_chunk_prefill.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.launch_sparse_gqa_chunk_prefill.restype = ctypes.c_int
    return lib


def launch_cuda_kernel(lib, q, k, v, out, indices, cu_q, cu_k, kv_lens, *, use_chunk):
    stream = torch.cuda.current_stream().cuda_stream
    sequences = cu_q.numel() - 1
    if use_chunk:
        err = lib.launch_sparse_gqa_chunk_prefill(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            indices.data_ptr(),
            cu_q.data_ptr(),
            cu_k.data_ptr(),
            kv_lens.data_ptr(),
            SCALE,
            indices.shape[1],
            q.shape[0],
            k.shape[0],
            sequences,
            q.shape[0],
            stream,
        )
    else:
        err = lib.launch_sparse_gqa_prefill(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            indices.data_ptr(),
            cu_q.data_ptr(),
            SCALE,
            indices.shape[1],
            q.shape[0],
            sequences,
            q.shape[0],
            stream,
        )
    if err != 0:
        raise RuntimeError(f"CUDA kernel launch failed with error code {err}")


@torch.inference_mode()
def main():
    parser = ArgumentParser(description="Benchmark standalone SM120 sparse GQA CUDA kernel")
    parser.add_argument("--num-q", type=int, default=4000)
    parser.add_argument("--prefix-len", type=int, default=2000)
    parser.add_argument("--min-blocks", type=int, default=16)
    parser.add_argument("--ahead", type=int, default=0)
    parser.add_argument("--cache-l1", action=BooleanOptionalAction, default=True)
    parser.add_argument("--warps", type=int, default=1)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--compare-triton", action=BooleanOptionalAction, default=True)
    parser.add_argument("--triton-block-n", type=int, choices=(16, 32), default=16)
    parser.add_argument("--triton-warps", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--triton-stages", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    num_q, prefix_len = args.num_q, args.prefix_len
    if num_q <= 0 or prefix_len < 0:
        parser.error("--num-q must be positive and --prefix-len must be nonnegative")
    if not 0 <= args.atol < float("inf"):
        parser.error("--atol must be finite and nonnegative")

    lib = build_and_load_library(
        min_blocks=args.min_blocks,
        ahead=args.ahead,
        cache_l1=args.cache_l1,
        warps=args.warps,
    )

    num_kv = prefix_len + num_q
    use_chunk = prefix_len > 0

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
        launch_cuda_kernel,
        lib,
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        use_chunk=use_chunk,
    )

    mode = "chunk_prefill (prefix_len > 0)" if use_chunk else "fresh_prefill (verbatim sm120)"
    print(f"{torch.cuda.get_device_name()}; PyTorch {torch.__version__}")
    print(
        f"batch=1, query={num_q}, cached_prefix={prefix_len}, "
        f"kv={num_kv}, topk_width={TOPK_WIDTH}"
    )
    print(
        f"mode={mode}, min_blocks={args.min_blocks}, ahead={args.ahead}, "
        f"cache_l1={args.cache_l1}, warps={args.warps}"
    )

    launch()
    assert out.shape == q.shape and out.dtype == q.dtype
    assert out.isfinite().all(), "Non-finite CUDA sparse GQA output"
    expected = reference(q, k, v, indices)
    actual = out.float()
    rtol = 2e-2
    torch.testing.assert_close(actual, expected, atol=args.atol, rtol=rtol)
    error = actual - expected
    max_abs = error.abs().max().item()
    rmse = error.square().mean().sqrt().item()
    print(
        f"PASS vs FP32 ref (atol={args.atol:g}, rtol={rtol:g}): "
        f"max_abs={max_abs:.6g}, rmse={rmse:.6g}"
    )

    cuda_ms = median_kernel_ms(launch)
    print(f"CUDA kernel latency (median of 20 warm launches): {cuda_ms:.3f} ms")

    if args.compare_triton:
        triton_out = torch.full_like(q, torch.nan)
        triton_launch = partial(
            launch_chunk_prefill,
            q,
            k,
            v,
            triton_out,
            indices,
            cu_q,
            cu_k,
            kv_lens,
            block_n=args.triton_block_n,
            num_warps=args.triton_warps,
            num_stages=args.triton_stages,
        )
        triton_launch()
        bit_exact = torch.equal(out.view(torch.uint16), triton_out.view(torch.uint16))
        diff_triton = (out.float() - triton_out.float()).abs().max().item()
        triton_ms = median_kernel_ms(triton_launch)
        print(
            f"vs Triton (N={args.triton_block_n}, w={args.triton_warps}, s={args.triton_stages}): "
            f"bit_identical={bit_exact}, max_abs_diff={diff_triton:.6g}, "
            f"triton_ms={triton_ms:.3f} ms, speedup={triton_ms / cuda_ms:.2f}x"
        )


if __name__ == "__main__":
    main()
