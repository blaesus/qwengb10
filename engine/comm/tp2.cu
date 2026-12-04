// CUDA-graph-safe device collectives for Twin GB10 (TP = 2) on sm_121a:
// - `tp2_allreduce_bf16`: fixed `(rank 0 + rank 1)` FP32 sum -> BF16 RNE
// - `tp2_allgather_rows_bf16`: row-wise `[rows, half_cols] x 2 -> [rows, 2 * half_cols]` BF16 gather
//
// Both kernels use <= 32 CTAs on GB10's 48 SMs so all producer/consumer CTAs are guaranteed co-resident.
// For small decode/verify payloads (<= 16 KiB), a single 256-thread CTA executes the entire collective
// with zero inter-CTA atomics or device-memory barriers!
#include "comm/tp2.h"

#include "common/check.h"

namespace q4 {
namespace {

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const unsigned long long* p) {
  uint64_t v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_gpu_u64(unsigned long long* p, uint64_t v) {
  asm volatile("st.release.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint4 ld_cv_u4(const void* p) {
  return __ldcv(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ void post_and_wait_tp2(const DevTwinChannel& ch, uint64_t s, uint32_t nbytes) {
  const int p = static_cast<int>(s % kTpSlots);
  const unsigned total_ctas = gridDim.x;
  __syncthreads();

  if (threadIdx.x == 0) {
    bool is_last = (total_ctas == 1);
    if (!is_last) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      is_last = (atomicAdd(ch.arrive, 1u) == total_ctas - 1);
      if (is_last) {
        *ch.arrive = 0;
        asm volatile("fence.acq_rel.sys;" ::: "memory");
      }
    }
    if (is_last) {
      TpFlag* f = ch.post[p];
      st_relaxed_sys_u32(&f->nbytes, nbytes);
      st_release_sys_u64(&f->seq, s);
    }
  }

  if (blockIdx.x == 0) {
    if (threadIdx.x < 32) {
      const int lane = threadIdx.x;
      // Lanes 0..1 poll peer arrival flags (domain 0 & domain 1); lane 2 polls our own doorbell so
      // block 0 never proceeds before every CTA in our grid has finished writing `send[p]`!
      const uint64_t* fp = (lane < kNumTpWait)
                               ? &ch.wait[p][lane]->seq
                               : (lane == kNumTpWait ? &ch.post[p]->seq : nullptr);
      bool ok = (lane > kNumTpWait);
      while (!__all_sync(0xffffffffu, ok)) {
        if (!ok) ok = (ld_acquire_sys_u64(fp) == s);
      }
    }
    __syncthreads();
    if (threadIdx.x == 0 && total_ctas > 1) {
      st_release_gpu_u64(ch.ready, s);
    }
  } else {
    if (threadIdx.x == 0) {
      while (ld_acquire_gpu_u64(ch.ready) < s) {
      }
    }
    __syncthreads();
  }
}

__device__ __forceinline__ void finish_tp2(const DevTwinChannel& ch, uint64_t s) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned total_ctas = gridDim.x;
    if (total_ctas == 1 || atomicAdd(ch.depart, 1u) == total_ctas - 1) {
      if (total_ctas > 1) *ch.depart = 0;
      *(volatile unsigned long long*)ch.seq = s;
    }
  }
}

__global__ void __launch_bounds__(256, 2)
k_tp2_allreduce_bf16(DevTwinChannel ch, uint16_t* __restrict__ d_inout, size_t vec16_count) {
  const uint64_t s = *(volatile unsigned long long*)ch.seq + 1ULL;
  const int p = static_cast<int>(s % kTpSlots);
  uint4* send_u4 = reinterpret_cast<uint4*>(ch.src[p][ch.rank]);
  const uint4* in_u4 = reinterpret_cast<const uint4*>(d_inout);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (size_t i = tid; i < vec16_count; i += stride) {
    send_u4[i] = in_u4[i];
  }

  post_and_wait_tp2(ch, s, static_cast<uint32_t>(vec16_count * 16ULL));

  const uint8_t* s0 = ch.src[p][0];
  const uint8_t* s1 = ch.src[p][1];
  uint4* out_u4 = reinterpret_cast<uint4*>(d_inout);

  for (size_t i = tid; i < vec16_count; i += stride) {
    uint4 v0 = ld_cv_u4(s0 + i * 16ULL);
    uint4 v1 = ld_cv_u4(s1 + i * 16ULL);
    uint32_t a[4] = {v0.x, v0.y, v0.z, v0.w};
    uint32_t b[4] = {v1.x, v1.y, v1.z, v1.w};
    uint32_t o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float lo = bf16_lo_to_f32(a[j]) + bf16_lo_to_f32(b[j]);
      float hi = bf16_hi_to_f32(a[j]) + bf16_hi_to_f32(b[j]);
      o[j] = pack_bf16x2(lo, hi);
    }
    out_u4[i] = make_uint4(o[0], o[1], o[2], o[3]);
  }

  finish_tp2(ch, s);
}

__global__ void __launch_bounds__(256, 2)
k_tp2_allgather_rows_bf16(
    DevTwinChannel ch,
    const uint16_t* __restrict__ d_local,
    uint16_t* __restrict__ d_full,
    int rows,
    int half_vec16) {
  const uint64_t s = *(volatile unsigned long long*)ch.seq + 1ULL;
  const int p = static_cast<int>(s % kTpSlots);
  const size_t local_vec16 = static_cast<size_t>(rows) * half_vec16;
  uint4* send_u4 = reinterpret_cast<uint4*>(ch.src[p][ch.rank]);
  const uint4* in_u4 = reinterpret_cast<const uint4*>(d_local);
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  for (size_t i = tid; i < local_vec16; i += stride) {
    send_u4[i] = in_u4[i];
  }

  post_and_wait_tp2(ch, s, static_cast<uint32_t>(local_vec16 * 16ULL));

  const uint8_t* s0 = ch.src[p][0];
  const uint8_t* s1 = ch.src[p][1];
  uint4* full_u4 = reinterpret_cast<uint4*>(d_full);
  const size_t full_row_vec16 = static_cast<size_t>(half_vec16) * 2ULL;

  for (size_t i = tid; i < local_vec16; i += stride) {
    size_t r = i / static_cast<size_t>(half_vec16);
    size_t c = i % static_cast<size_t>(half_vec16);
    full_u4[r * full_row_vec16 + c] = ld_cv_u4(s0 + i * 16ULL);
    full_u4[r * full_row_vec16 + static_cast<size_t>(half_vec16) + c] = ld_cv_u4(s1 + i * 16ULL);
  }

  finish_tp2(ch, s);
}

}  // namespace

void tp2_allreduce_bf16(
    const DevTwinChannel& ch,
    uint16_t* d_inout,
    size_t count_bf16,
    cudaStream_t stream) {
  if (count_bf16 == 0) return;
  Q4_CHECK((count_bf16 & 7ULL) == 0, "tp2_allreduce_bf16 requires count_bf16 %% 8 == 0");
  size_t nbytes = count_bf16 * 2ULL;
  Q4_CHECK(nbytes <= ch.cap, "tp2_allreduce_bf16 nbytes=%zu exceeds cap=%u", nbytes, ch.cap);
  size_t vec16 = count_bf16 >> 3;
  // Use 1 CTA up to 16 KiB (decode/verify rows <= 4, H = 2048 -> zero inter-CTA sync!), up to 32 CTAs for bulk.
  int ctas = (nbytes <= 16384ULL) ? 1 : static_cast<int>(std::min<size_t>((vec16 + 255ULL) / 256ULL, 32ULL));
  k_tp2_allreduce_bf16<<<ctas, 256, 0, stream>>>(ch, d_inout, vec16);
}

void tp2_allgather_rows_bf16(
    const DevTwinChannel& ch,
    const uint16_t* d_local,
    uint16_t* d_full,
    int rows,
    int half_cols,
    cudaStream_t stream) {
  if (rows <= 0 || half_cols <= 0) return;
  Q4_CHECK((half_cols & 7) == 0, "tp2_allgather_rows_bf16 requires half_cols %% 8 == 0");
  size_t nbytes = static_cast<size_t>(rows) * static_cast<size_t>(half_cols) * 2ULL;
  Q4_CHECK(nbytes <= ch.cap, "tp2_allgather_rows_bf16 nbytes=%zu exceeds cap=%u", nbytes, ch.cap);
  int half_vec16 = half_cols >> 3;
  size_t total_vec16 = static_cast<size_t>(rows) * static_cast<size_t>(half_vec16);
  int ctas = (nbytes <= 16384ULL) ? 1 : static_cast<int>(std::min<size_t>((total_vec16 + 255ULL) / 256ULL, 32ULL));
  k_tp2_allgather_rows_bf16<<<ctas, 256, 0, stream>>>(ch, d_local, d_full, rows, half_vec16);
}

}  // namespace q4
