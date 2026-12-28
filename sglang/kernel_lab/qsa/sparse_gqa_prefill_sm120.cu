// Standalone snapshot of python/sglang/kernels/jit/csrc/attention/sparse_gqa_prefill_sm120.cuh
// with an optional chunk-prefill prologue (cu_q/cu_k/kv_lens) for prefix_len > 0 parity testing.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>

#ifndef K_MIN_BLOCKS
#define K_MIN_BLOCKS 16
#endif

#ifndef K_AHEAD
#define K_AHEAD 0
#endif

#ifndef K_CACHE_L1
#define K_CACHE_L1 1
#endif

#ifndef K_WARPS
#define K_WARPS 1
#endif

namespace sparse_gqa_prefill_sm120_lab {

inline constexpr int kQueryHeads = 16;
inline constexpr int kKvHeads = 2;
inline constexpr int kGroup = kQueryHeads / kKvHeads;
inline constexpr int kDim = 256;
inline constexpr int kBlock = 16;
inline constexpr int kSliceBytes = 64 * 2;
inline constexpr int kSlotBytes = kBlock * kSliceBytes;
inline constexpr int kSlices = kDim * 2 / kSliceBytes;
inline constexpr uint32_t kLog2e = 0x3FB8AA3Bu;  // matches Triton's 1.4426950408f

struct Params {
  const __nv_bfloat16* q;   // [q_rows, 16, 256]
  const uint8_t* k;         // [kv_rows, 2, 256]
  const uint8_t* v;         // [kv_rows, 2, 256]
  __nv_bfloat16* out;       // [q_rows, 16, 256]
  const int32_t* indices;   // [q_rows, topk], positions relative to sequence's KV start
  const int64_t* cu_q;      // [sequences + 1]
  const int64_t* cu_k;      // [sequences + 1] (chunk prefill only)
  const int32_t* kv_lens;   // [sequences] (chunk prefill only)
  float scale;
  int32_t topk;
  int64_t q_rows;
  int64_t kv_rows;
};

__device__ __forceinline__ float bf16_bits_to_float(uint32_t bits) {
  return __uint_as_float(bits << 16);
}

__device__ __forceinline__ uint32_t pack_bf16(float hi, float lo) {
  uint32_t packed;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
  return packed;
}

__device__ __forceinline__ float exp2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float div_full(float a, float b) {
  float y;
  asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ uint32_t warp_broadcast(uint32_t value, int src_lane) {
  return __shfl_sync(0xffffffffu, value, src_lane);
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void ldmatrix(uint32_t* a, uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(address)
               : "memory");
}

__device__ __forceinline__ void ldmatrix_transposed(uint32_t* a, uint32_t address) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(address)
               : "memory");
}

template <bool kCacheL1>
__device__ __forceinline__ void copy_async(uint32_t destination, const uint8_t* source, uint32_t bytes) {
  if constexpr (kCacheL1) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(destination), "l"(source), "r"(bytes)
                 : "memory");
  } else {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(destination), "l"(source), "r"(bytes)
                 : "memory");
  }
}

template <int kMinBlocks, int kAhead, bool kCacheL1, int kWarps, bool kChunkPrefill>
__global__ void __launch_bounds__(32 * kWarps, kMinBlocks) sparse_gqa_prefill_kernel(const Params p) {
  static_assert(kAhead >= 0 && kAhead < 2 * kSlices, "cp.async supports up to eight pending groups");
  constexpr int kRing = kAhead + 1;
  __shared__ uint4 ring_storage[kWarps * kRing * kSlotBytes / 16];

  const int warp = threadIdx.x >> 5;
  const int query_row = static_cast<int>(blockIdx.x) * kWarps + warp;
  const int group = blockIdx.y % kKvHeads;
  const int sequence = blockIdx.y / kKvHeads;
  const int64_t q_start = p.cu_q[sequence];
  const int64_t q_end = p.cu_q[sequence + 1];
  if (q_start < 0 || q_start > q_end || q_end > p.q_rows) return;
  const int64_t q_length = q_end - q_start;
  if (query_row >= q_length) return;
  const int64_t query = q_start + query_row;

  int64_t kv_start;
  int64_t kv_length;
  int row_topk;
  if constexpr (kChunkPrefill) {
    kv_start = p.cu_k[sequence];
    kv_length = static_cast<int64_t>(p.kv_lens[sequence]);
    if (kv_start < 0 || kv_length < 0 || kv_start + kv_length > p.kv_rows) return;
    const int64_t visible = static_cast<int64_t>(query_row) + kv_length - q_length + 1;
    const int64_t clamped = visible < 0 ? 0 : (visible < static_cast<int64_t>(p.topk) ? visible : static_cast<int64_t>(p.topk));
    row_topk = static_cast<int>(clamped);
  } else {
    kv_start = q_start;
    kv_length = q_length;
    row_topk = min(p.topk, query_row + 1);
  }

  const int row_limit = min(p.topk, (row_topk + kBlock - 1) / kBlock * kBlock);
  const int blocks = (row_limit + kBlock - 1) / kBlock;
  const int slices = blocks * 2 * kSlices;

  const int lane = threadIdx.x & 31;
  const int quad = lane >> 2;
  const int pair = lane & 3;

  uint32_t query_fragment[kDim / 8];
  {
    const __nv_bfloat16* row = p.q + (query * kQueryHeads + group * kGroup + quad) * kDim;
    const float log2e = __uint_as_float(kLog2e);
#pragma unroll
    for (int i = 0; i < kDim / 8; ++i) {
      uint32_t raw;
      asm("ld.global.b32 %0, [%1];" : "=r"(raw) : "l"(row + 8 * i + 2 * pair) : "memory");
      const float lo = __fmul_rn(__fmul_rn(p.scale, bf16_bits_to_float(raw & 0xffffu)), log2e);
      const float hi = __fmul_rn(__fmul_rn(p.scale, bf16_bits_to_float(raw >> 16)), log2e);
      query_fragment[i] = pack_bf16(hi, lo);
    }
  }

  const int token_group = lane >> 3;
  const int copy_chunk = lane & 7;
  const uint8_t* const k_rows = p.k + (kv_start * kKvHeads + group) * (kDim * 2);
  const uint8_t* const v_rows = p.v + (kv_start * kKvHeads + group) * (kDim * 2);
  const int32_t* const index_row = p.indices + query * p.topk;
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(ring_storage)) + warp * (kRing * kSlotBytes);
  int token[4] = {-1, -1, -1, -1};
  uint32_t valid[2] = {0, 0};
  int issued = 0;
  int write_slot = 0;

  auto issue = [&]() {
    const int slice = issued++;
    if (slice < slices) {
      const int part = slice & (2 * kSlices - 1);
      if (part == 0) {
        const int issued_block = slice / (2 * kSlices);
        const int position = issued_block * kBlock + token_group * 4;
        uint32_t mask = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          token[i] = position + i < p.topk ? index_row[position + i] : -1;
          if (token[i] >= kv_length) token[i] = -1;
          const uint32_t selected = __ballot_sync(0xffffffffu, token[i] >= 0);
          mask |=
              ((selected & 1u) | ((selected >> 4) & 0x10u) | ((selected >> 8) & 0x100u) | ((selected >> 12) & 0x1000u))
              << i;
        }
        valid[issued_block & 1] = mask;
      }
      const uint8_t* const rows =
          (part < kSlices ? k_rows : v_rows) + (part & (kSlices - 1)) * kSliceBytes + copy_chunk * 16;
      const uint32_t slot = ring + write_slot * kSlotBytes;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int row = token_group * 4 + i;
        const bool selected = token[i] >= 0;
        copy_async<kCacheL1>(
            slot + row * kSliceBytes + ((copy_chunk ^ (row & 7)) << 4),
            rows + static_cast<int64_t>(selected ? token[i] : 0) * (kKvHeads * kDim * 2),
            selected ? 16u : 0u);
      }
    }
    write_slot = write_slot == kRing - 1 ? 0 : write_slot + 1;
    asm volatile("cp.async.commit_group;" ::: "memory");
  };

  const int matrix = lane >> 3;
  const int matrix_row = lane & 7;
  const uint32_t k_row = ((matrix & 1) * 8 + matrix_row) * kSliceBytes;
  const int k_chunk = matrix >> 1;
  const uint32_t v_row = ((matrix >> 1) * 8 + matrix_row) * kSliceBytes;
  const int v_chunk = matrix & 1;

  float accumulator[kDim / 16][4];
#pragma unroll
  for (int tile = 0; tile < kDim / 16; ++tile) {
    accumulator[tile][0] = accumulator[tile][1] = accumulator[tile][2] = accumulator[tile][3] = 0.f;
  }
  float max_a = -INFINITY, max_b = -INFINITY;
  float norm_a = 0.f, norm_b = 0.f;

#pragma unroll
  for (int i = 0; i < kAhead; ++i)
    issue();
  int read_slot = 0;
  for (int block = 0; block < blocks; ++block) {
    float score[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int slice = 0; slice < kSlices; ++slice) {
      issue();
      asm volatile("cp.async.wait_group %0;" ::"n"(kAhead) : "memory");
      __syncwarp();
      const uint32_t slot = ring + read_slot * kSlotBytes;
#pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        uint32_t keys[4];
        ldmatrix(keys, slot + k_row + (((2 * tile + k_chunk) ^ matrix_row) << 4));
        const int chunk = slice * 4 + tile;
        mma_bf16(score, keys, query_fragment[2 * chunk], query_fragment[2 * chunk + 1]);
      }
      __syncwarp();
      read_slot = read_slot == kRing - 1 ? 0 : read_slot + 1;
    }

    const bool low = (valid[block & 1] >> quad) & 1u;
    const bool high = (valid[block & 1] >> (quad + 8)) & 1u;
    const float a_low = low ? score[0] : -INFINITY;
    const float b_low = low ? score[1] : -INFINITY;
    const float a_high = high ? score[2] : -INFINITY;
    const float b_high = high ? score[3] : -INFINITY;
    float block_max_a = fmaxf(a_low, a_high);
    float block_max_b = fmaxf(b_low, b_high);
#pragma unroll
    for (int distance = 4; distance < 32; distance *= 2) {
      block_max_a = fmaxf(block_max_a, __shfl_xor_sync(0xffffffffu, block_max_a, distance));
      block_max_b = fmaxf(block_max_b, __shfl_xor_sync(0xffffffffu, block_max_b, distance));
    }
    const float next_a = fmaxf(max_a, block_max_a);
    const float next_b = fmaxf(max_b, block_max_b);
    const float alpha_a = exp2_approx(__fsub_rn(max_a, next_a));
    const float alpha_b = exp2_approx(__fsub_rn(max_b, next_b));
    const float p_a_low = exp2_approx(__fsub_rn(a_low, next_a));
    const float p_b_low = exp2_approx(__fsub_rn(b_low, next_b));
    const float p_a_high = exp2_approx(__fsub_rn(a_high, next_a));
    const float p_b_high = exp2_approx(__fsub_rn(b_high, next_b));
    max_a = next_a;
    max_b = next_b;

    float sum_a = __fadd_rn(p_a_low, p_a_high);
    float sum_b = __fadd_rn(p_b_low, p_b_high);
    sum_a = __fadd_rn(sum_a, __shfl_xor_sync(0xffffffffu, sum_a, 4));
    sum_b = __fadd_rn(sum_b, __shfl_xor_sync(0xffffffffu, sum_b, 4));
    sum_a = __fadd_rn(sum_a, __shfl_xor_sync(0xffffffffu, sum_a, 16));
    sum_b = __fadd_rn(sum_b, __shfl_xor_sync(0xffffffffu, sum_b, 16));
    sum_a = __fadd_rn(sum_a, __shfl_xor_sync(0xffffffffu, sum_a, 8));
    sum_b = __fadd_rn(sum_b, __shfl_xor_sync(0xffffffffu, sum_b, 8));
    norm_a = fmaf(norm_a, alpha_a, sum_a);
    norm_b = fmaf(norm_b, alpha_b, sum_b);

    const uint32_t packed_a = pack_bf16(p_a_high, p_a_low);
    const uint32_t packed_b = pack_bf16(p_b_high, p_b_low);
    const int even_source = 8 * pair + (quad >> 1);
    const uint32_t even_a = warp_broadcast(packed_a, even_source);
    const uint32_t even_b = warp_broadcast(packed_b, even_source);
    const uint32_t odd_a = warp_broadcast(packed_a, even_source + 4);
    const uint32_t odd_b = warp_broadcast(packed_b, even_source + 4);
    const uint32_t even = (quad & 1) ? even_b : even_a;
    const uint32_t odd = (quad & 1) ? odd_b : odd_a;
    const uint32_t probability_low = (even & 0xffffu) | (odd << 16);
    const uint32_t probability_high = (even >> 16) | (odd & 0xffff0000u);

#pragma unroll
    for (int tile = 0; tile < kDim / 16; ++tile) {
      accumulator[tile][0] = __fmul_rn(accumulator[tile][0], alpha_a);
      accumulator[tile][1] = __fmul_rn(accumulator[tile][1], alpha_b);
      accumulator[tile][2] = __fmul_rn(accumulator[tile][2], alpha_a);
      accumulator[tile][3] = __fmul_rn(accumulator[tile][3], alpha_b);
    }

#pragma unroll
    for (int slice = 0; slice < kSlices; ++slice) {
      issue();
      asm volatile("cp.async.wait_group %0;" ::"n"(kAhead) : "memory");
      __syncwarp();
      const uint32_t slot = ring + read_slot * kSlotBytes;
#pragma unroll
      for (int tile = 0; tile < 4; ++tile) {
        uint32_t values[4];
        ldmatrix_transposed(values, slot + v_row + (((2 * tile + v_chunk) ^ matrix_row) << 4));
        mma_bf16(accumulator[slice * 4 + tile], values, probability_low, probability_high);
      }
      __syncwarp();
      read_slot = read_slot == kRing - 1 ? 0 : read_slot + 1;
    }
  }

  __nv_bfloat16* const out_a = p.out + (query * kQueryHeads + group * kGroup + 2 * pair) * kDim;
  __nv_bfloat16* const out_b = out_a + kDim;
#pragma unroll
  for (int tile = 0; tile < kDim / 16; ++tile) {
    const uint32_t low = pack_bf16(div_full(accumulator[tile][1], norm_b), div_full(accumulator[tile][0], norm_a));
    const uint32_t high = pack_bf16(div_full(accumulator[tile][3], norm_b), div_full(accumulator[tile][2], norm_a));
    out_a[16 * tile + quad] = __ushort_as_bfloat16(static_cast<uint16_t>(low));
    out_b[16 * tile + quad] = __ushort_as_bfloat16(static_cast<uint16_t>(low >> 16));
    out_a[16 * tile + quad + 8] = __ushort_as_bfloat16(static_cast<uint16_t>(high));
    out_b[16 * tile + quad + 8] = __ushort_as_bfloat16(static_cast<uint16_t>(high >> 16));
  }
}

template <bool kChunkPrefill>
inline int launch_impl(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    const void* indices,
    const void* cu_q,
    const void* cu_k,
    const void* kv_lens,
    float scale,
    int32_t topk,
    int64_t q_rows,
    int64_t kv_rows,
    int64_t sequences,
    int64_t max_q,
    void* stream) {
  if (q_rows == 0) return static_cast<int>(cudaSuccess);
  if (sequences <= 0 || sequences > 65535 / kKvHeads || max_q <= 0 || max_q > (1 << 20) || topk <= 0) {
    return static_cast<int>(cudaErrorInvalidValue);
  }
  const Params params{
      .q = static_cast<const __nv_bfloat16*>(q),
      .k = static_cast<const uint8_t*>(k),
      .v = static_cast<const uint8_t*>(v),
      .out = static_cast<__nv_bfloat16*>(out),
      .indices = static_cast<const int32_t*>(indices),
      .cu_q = static_cast<const int64_t*>(cu_q),
      .cu_k = static_cast<const int64_t*>(cu_k),
      .kv_lens = static_cast<const int32_t*>(kv_lens),
      .scale = scale,
      .topk = topk,
      .q_rows = q_rows,
      .kv_rows = kv_rows,
  };
  const dim3 grid(static_cast<unsigned>((max_q + K_WARPS - 1) / K_WARPS), static_cast<unsigned>(sequences * kKvHeads));
  const dim3 block(32 * K_WARPS);
  sparse_gqa_prefill_kernel<K_MIN_BLOCKS, K_AHEAD, (K_CACHE_L1 != 0), K_WARPS, kChunkPrefill>
      <<<grid, block, 0, reinterpret_cast<cudaStream_t>(stream)>>>(params);
  return static_cast<int>(cudaGetLastError());
}

}  // namespace sparse_gqa_prefill_sm120_lab

extern "C" {

int launch_sparse_gqa_prefill(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    const void* indices,
    const void* cu_seqlens,
    float scale,
    int32_t topk,
    int64_t rows,
    int64_t sequences,
    int64_t max_seqlen,
    void* stream) {
  return sparse_gqa_prefill_sm120_lab::launch_impl<false>(
      q, k, v, out, indices, cu_seqlens, nullptr, nullptr, scale, topk, rows, rows, sequences, max_seqlen, stream);
}

int launch_sparse_gqa_chunk_prefill(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    const void* indices,
    const void* cu_q,
    const void* cu_k,
    const void* kv_lens,
    float scale,
    int32_t topk,
    int64_t q_rows,
    int64_t kv_rows,
    int64_t sequences,
    int64_t max_q,
    void* stream) {
  return sparse_gqa_prefill_sm120_lab::launch_impl<true>(
      q, k, v, out, indices, cu_q, cu_k, kv_lens, scale, topk, q_rows, kv_rows, sequences, max_q, stream);
}

}  // extern "C"
