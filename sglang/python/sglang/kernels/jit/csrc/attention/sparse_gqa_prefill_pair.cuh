// SPDX-License-Identifier: Apache-2.0
// QSA pair prefill. Each CTA owns two consecutive rows of one request
// and one KV head. Two warps load the common tiles cooperatively, then
// finish their private tiles independently, keeping separate softmax states.
#pragma once

#include <cub/block/block_scan.cuh>

#include "sparse_gqa_prefill_sm120.cuh"

namespace sglang::sparse_gqa_prefill_sm120::pair {

constexpr int kTopK = 2051;
constexpr int kWords = 256;    // 32768 KV tokens per sequence.
constexpr int kStride = 1032;  // 4 counts + up to 2 * ceil(2051/4) block IDs, aligned.
static_assert(kStride >= 4 + 2 * ((kTopK + 3) / 4));

// At most floor((total_q + sequences)/2) records. Inserting one virtual row
// per sequence leaves room for an odd last query without a prefix-sum launch.
__device__ __forceinline__ int64_t record_offset(int64_t begin, int seq, unsigned pair) {
  return ((begin + seq) / 2 + pair) * kStride;
}

// Input contract: unique, complete 4-token QSA blocks in arbitrary order,
// followed by the visible 0..3 token suffix and -1 padding. IDs are local to
// the sequence. Sorting each segment puts any partial block last, so its two
// token masks are represented exactly by the two valid lengths.

// Validate before either kernel computes offsets into the plan or the bitmap.
// The caller supplies host launch bounds. Never read back GPU sequence lengths.
__device__ __forceinline__ bool valid_sequence(const Params& p, int seq) {
  const int64_t q = p.cu_seqlens[seq], q_end = p.cu_seqlens[seq + 1];
  const int64_t k = p.cu_seqlens_k[seq], k_end = p.cu_seqlens_k[seq + 1];
  return q >= 0 && q <= q_end && q_end <= p.rows && k >= 0 && k <= k_end && k_end <= p.kv_rows &&
         k_end - k >= q_end - q && k_end - k <= kWords * 128;
}

__global__ void prepare(Params p, int32_t* plan) {
  const auto* cu_q = p.cu_seqlens;
  const auto* cu_k = p.cu_seqlens_k;
  const auto* indices = p.indices;
  const int seq = blockIdx.y;
  if (!valid_sequence(p, seq)) return;
  const int64_t begin = cu_q[seq];
  const int64_t row = begin + 2 * blockIdx.x;
  const int64_t end = cu_q[seq + 1];
  if (row >= end) return;
  const int visible = static_cast<int>(cu_k[seq + 1] - cu_k[seq] - (end - row) + 1);
  int32_t* dst = plan + record_offset(begin, seq, blockIdx.x);

  __shared__ uint32_t bits[2][kWords];
  const int tid = threadIdx.x;
  bits[0][tid] = bits[1][tid] = 0;
  __syncthreads();
  for (int q = 0; q < 2 && row + q < end; ++q) {
    for (int i = 4 * tid; i < kTopK; i += 4 * kWords) {
      const int t = indices[(row + q) * kTopK + i];
      if (static_cast<unsigned>(t) < static_cast<unsigned>(visible + q)) {
        atomicOr(&bits[q][t >> 7], 1u << ((t >> 2) & 31));
      }
    }
  }
  __syncthreads();
  const uint32_t a = bits[0][tid], b = bits[1][tid];
  uint32_t sets[3] = {a & b, a & ~b, b & ~a};
  // Each segment has <= 513 blocks. Scan all three 10-bit counts at once.
  using Scan = cub::BlockScan<uint32_t, kWords>;
  __shared__ typename Scan::TempStorage temp;
  uint32_t offsets, totals;
  const uint32_t counts = __popc(sets[0]) | (__popc(sets[1]) << 10) | (__popc(sets[2]) << 20);
  Scan(temp).ExclusiveSum(counts, offsets, totals);
  const int common = totals & 1023;
  const int only0 = (totals >> 10) & 1023;
  const int only1 = totals >> 20;
  if (tid < 2) {
    const int n = row + tid < end ? visible + tid : 0;
    const int tail = n & 3;
    const bool shared_tail = tail && (bits[1 - tid][n >> 7] & (1u << ((n >> 2) & 31)));
    dst[tid] = 4 * common - (shared_tail ? 4 - tail : 0);
    dst[2 + tid] = 4 * (tid ? only1 : only0) - (tail && !shared_tail ? 4 - tail : 0);
  }
  int start = 4;
#pragma unroll
  for (int part = 0; part < 3; ++part) {
    int pos = start + ((offsets >> (10 * part)) & 1023);
    for (uint32_t x = sets[part]; x; x &= x - 1) {
      dst[pos++] = 32 * tid + __ffs(x) - 1;
    }
    start += (totals >> (10 * part)) & 1023;
  }
}

template <bool Shared>
__device__ __forceinline__ void rendezvous() {
  if constexpr (Shared) {
    __syncthreads();
  } else {
    __syncwarp();
  }
}

// Each thread issues four 16-byte copies. For common tiles each warp fills
// a different D=64 slice, then both warps consume both slices. For private
// tiles the same ring is split into disjoint per-warp rings.
struct Gather {
  int token;
  int valid;

  __device__ __forceinline__ void select(const int* ids, int count, int tile) {
    const int index = 4 * tile + ((threadIdx.x & 31) >> 3);
    valid = count - 4 * index;
    token = valid > 0 ? 4 * ids[index] : 0;
  }

  __device__ __forceinline__ void issue(uint32_t slot, const uint8_t* rows, int slice) const {
    const int chunk = threadIdx.x & 7;
    const int row = (threadIdx.x & 31) >> 3;
    const uint8_t* src = rows + slice * kSliceBytes + chunk * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 4 * row + i;
      const int t = valid > i ? token + i : 0;
      copy_async<true>(
          slot + r * kSliceBytes + ((chunk ^ (r & 7)) << 4),
          src + static_cast<int64_t>(t) * (kKvHeads * kDim * 2),
          valid > i ? 16u : 0u);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
};

struct Attention {
  uint32_t query_fragment[kDim / 8];
  float accumulator[kDim / 16][4];
  float max_a, max_b, norm_a, norm_b;

  __device__ __forceinline__ void init(const __nv_bfloat16* q, float scale) {
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* row = q + (lane >> 2) * kDim + 2 * (lane & 3);
    const float log2e = __uint_as_float(kLog2e);
#pragma unroll
    for (int i = 0; i < kDim / 8; ++i) {
      uint32_t raw;
      asm("ld.global.b32 %0, [%1];" : "=r"(raw) : "l"(row + 8 * i) : "memory");
      const float lo = __fmul_rn(__fmul_rn(scale, bf16_bits_to_float(raw & 0xffffu)), log2e);
      const float hi = __fmul_rn(__fmul_rn(scale, bf16_bits_to_float(raw >> 16)), log2e);
      query_fragment[i] = pack_bf16(hi, lo);
    }
#pragma unroll
    for (int tile = 0; tile < kDim / 16; ++tile) {
      accumulator[tile][0] = accumulator[tile][1] = accumulator[tile][2] = accumulator[tile][3] = 0.f;
    }
    max_a = max_b = -INFINITY;
    norm_a = norm_b = 0.f;
  }

  // Same online softmax and MMA layout as the original kernel. Every visited
  // tile has at least one valid token for this warp, including partial tails.
  __device__ __forceinline__ uint2 update(float* score, int valid) {
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2, pair = lane & 3;
    const bool low = quad < valid;
    const bool high = quad + 8 < valid;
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
    const uint32_t even_a = device::warp::broadcast(packed_a, even_source);
    const uint32_t even_b = device::warp::broadcast(packed_b, even_source);
    const uint32_t odd_a = device::warp::broadcast(packed_a, even_source + 4);
    const uint32_t odd_b = device::warp::broadcast(packed_b, even_source + 4);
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
    return {probability_low, probability_high};
  }

  template <bool Shared>
  __device__ __forceinline__ void
  run_tiles(const int* ids, int load_count, int my_count, uint32_t ring, const uint8_t* keys, const uint8_t* values) {
    if (!my_count) return;
    constexpr int width = Shared ? 2 : 1;
    const int producer = Shared ? (threadIdx.x >> 5) : 0;
    const int lane = threadIdx.x & 31;
    const int matrix = lane >> 3, row = lane & 7;
    const uint32_t k_row = ((matrix & 1) * 8 + row) * kSliceBytes;
    const uint32_t v_row = ((matrix >> 1) * 8 + row) * kSliceBytes;
    const int tiles = (load_count + kBlock - 1) / kBlock;
    Gather g;
    g.select(ids, load_count, 0);
    g.issue(ring + producer * kSlotBytes, keys, producer);
    for (int block = 0; block < tiles; ++block) {
      float score[4] = {};
      uint2 prob;
#pragma unroll
      for (int part = 0; part < 2 * kSlices; part += width) {
        // The wait completes this thread's copies. The barrier publishes the
        // current slot and protects the previous slot from early overwrite.
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        rendezvous<Shared>();
        const int slot = (part / width) & 1;
        const int next = part + width;
        if (next == 2 * kSlices) g.select(ids, load_count, block + 1);
        if (next < 2 * kSlices || block + 1 < tiles) {
          const uint8_t* source = next >= kSlices && next < 2 * kSlices ? values : keys;
          g.issue(ring + ((1 - slot) * width + producer) * kSlotBytes, source, next % kSlices + producer);
        }
#pragma unroll
        for (int s = 0; s < width; ++s) {
          const uint32_t base = ring + (slot * width + s) * kSlotBytes;
#pragma unroll
          for (int t = 0; t < 4; ++t) {
            uint32_t frag[4];
            const int d = (part % kSlices + s) * 4 + t;
            if (part < kSlices) {
              ldmatrix(frag, base + k_row + (((2 * t + (matrix >> 1)) ^ row) << 4));
              mma_bf16(score, frag, query_fragment[2 * d], query_fragment[2 * d + 1]);
            } else {
              ldmatrix_transposed(frag, base + v_row + (((2 * t + (matrix & 1)) ^ row) << 4));
              mma_bf16(accumulator[d], frag, prob.x, prob.y);
            }
          }
        }
        if (next == kSlices) prob = update(score, my_count - kBlock * block);
      }
    }
    rendezvous<Shared>();
  }

  __device__ __forceinline__ void store(__nv_bfloat16* out) const {
    const int lane = threadIdx.x & 31;
    const int quad = lane >> 2;
    __nv_bfloat16* out_a = out + 2 * (lane & 3) * kDim;
    __nv_bfloat16* out_b = out_a + kDim;
#pragma unroll
    for (int t = 0; t < kDim / 16; ++t) {
      const uint32_t low = pack_bf16(div_full(accumulator[t][1], norm_b), div_full(accumulator[t][0], norm_a));
      const uint32_t high = pack_bf16(div_full(accumulator[t][3], norm_b), div_full(accumulator[t][2], norm_a));
      out_a[16 * t + quad] = __ushort_as_bfloat16(static_cast<uint16_t>(low));
      out_b[16 * t + quad] = __ushort_as_bfloat16(static_cast<uint16_t>(low >> 16));
      out_a[16 * t + quad + 8] = __ushort_as_bfloat16(static_cast<uint16_t>(high));
      out_b[16 * t + quad + 8] = __ushort_as_bfloat16(static_cast<uint16_t>(high >> 16));
    }
  }
};

template <int kMinBlocks>
__global__ void __launch_bounds__(64, kMinBlocks) attention(Params p, const int32_t* plan) {
  // Two stages, each split between the two warps for the private phase.
  __shared__ uint4 storage[4 * kSlotBytes / 16];
  const int seq = blockIdx.y / kKvHeads, group = blockIdx.y % kKvHeads;
  if (!valid_sequence(p, seq)) return;
  const int64_t begin = p.cu_seqlens[seq];
  const unsigned pair = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int64_t query = begin + 2 * pair + warp;
  // A singleton has no common tiles, so it never needs its partner's barrier.
  if (query >= p.cu_seqlens[seq + 1]) return;
  const int64_t kv_base = (p.cu_seqlens_k[seq] * kKvHeads + group) * kDim * 2;
  const int64_t q_base = (query * kQueryHeads + group * kGroup) * kDim;
  const int32_t* record = plan + record_offset(begin, seq, pair);
  const uint32_t ring = static_cast<uint32_t>(__cvta_generic_to_shared(storage));
  Attention state;
  state.init(p.q + q_base, p.scale);
  const uint32_t private_ring = ring + warp * 2 * kSlotBytes;
  // A shared tail block may have different valid lengths for the two rows.
  const int common = max(record[0], record[1]);
  state.run_tiles<true>(record + 4, common, record[warp], ring, p.k + kv_base, p.v + kv_base);
  const int offset = (common + 3) / 4 + (warp ? (record[2] + 3) / 4 : 0);
  const int count = record[2 + warp];
  state.run_tiles<false>(record + 4 + offset, count, count, private_ring, p.k + kv_base, p.v + kv_base);
  state.store(p.out + q_base);
}

template <int kMinBlocks>
inline void
run(tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView cu_q,
    tvm::ffi::TensorView cu_k,
    tvm::ffi::TensorView workspace,
    double scale,
    int64_t max_q,
    int64_t max_k) {
  const Params p = checked_params(q, k, v, out, indices, cu_q, cu_k, scale, max_q);
  if (p.rows == 0) return;
  const int64_t batch = cu_q.size(0) - 1;
  host::RuntimeCheck(max_q <= max_k && max_k <= kWords * 128, "Invalid QSA pair sequence lengths");
  host::RuntimeCheck(p.topk == kTopK, "QSA pair requires 2051 token indices");
  host::SymbolicDevice device;
  device.set_value(q.device());
  host::TensorMatcher({-1, kStride}).with_dtype<int32_t>().with_device(device).ensure_alignment(4).verify(workspace);
  host::RuntimeCheck(workspace.size(0) >= (p.rows + batch) / 2, "QSA pair workspace is too small");
  auto* plan = static_cast<int32_t*>(workspace.data_ptr());
  const auto pairs = static_cast<uint32_t>((max_q + 1) / 2);
  host::LaunchKernel(dim3(pairs, static_cast<uint32_t>(batch)), dim3(kWords), q.device())
      .enable_pdl(false)(prepare, p, plan);
  host::LaunchKernel(dim3(pairs, static_cast<uint32_t>(batch * kKvHeads)), dim3(64), q.device())
      .enable_pdl(false)(attention<kMinBlocks>, p, plan);
}

}  // namespace sglang::sparse_gqa_prefill_sm120::pair
