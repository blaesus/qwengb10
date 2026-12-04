// High-bandwidth sm_121a BF16 tensor-core GEMV (rows <= 16) and multi-stage cp.async GEMM (rows > 16)
// operating directly on the exact same 8x64 kTiledBF16 weight layout, plus raw BF16 linear helpers.
#include "kernels/kernels.h"

#include <algorithm>
#include <cmath>

#include "common/check.h"

namespace q4 {
namespace {

__device__ __forceinline__ float silu_f32(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + tanhf(inner));
}

__device__ __forceinline__ float gelu_erf_f32(float x) {
  constexpr float kInvSqrt2 = 0.7071067811865475f;
  return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
}

// ---- Tiled BF16 m16n8k16 GEMV for rows = 1..16 ------------------------------------------------
template <int MODE, int NWP>
__global__ void __launch_bounds__(NWP * 32)
k_gemv_tiled(const uint16_t* __restrict__ x, int rows, int K,
             const uint4* __restrict__ w_tiled, int N, int splitk,
             void* __restrict__ y_main,
             float* __restrict__ y_router,
             float* __restrict__ y_sh_gate,
             int shared_inter, int num_experts) {
  __shared__ float red[NWP][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tiles_per_cta = NWP / splitk;
  const int tile = blockIdx.x * tiles_per_cta + (warp / splitk);
  const int kpart = warp % splitk;
  const int n_tiles = N >> 3;
  const int J = K >> 6;
  const int j0 = (J * kpart) / splitk;
  const int j1 = (J * (kpart + 1)) / splitk;

  const bool valid = tile < n_tiles;
  const bool live0 = g < rows;
  const bool live1 = (g + 8) < rows;
  const uint16_t* x0 = x + (size_t)(live0 ? g : 0) * K + 16 * t;
  const uint16_t* x1 = x + (size_t)(live1 ? (g + 8) : 0) * K + 16 * t;
  const uint4* wt = w_tiled + (size_t)(valid ? tile : 0) * J * 64 + lane;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (valid) {
    for (int j = j0; j < j1; ++j) {
      uint4 w0 = __ldg(wt + (size_t)j * 64);
      uint4 w1 = __ldg(wt + (size_t)j * 64 + 32);
      uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64)) : make_uint4(0, 0, 0, 0);
      uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64)) : make_uint4(0, 0, 0, 0);
      uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      mma_m16n8k16_bf16(acc, xa.x, ya.x, xa.y, ya.y, w0.x, w0.y);
      mma_m16n8k16_bf16(acc, xa.z, ya.z, xa.w, ya.w, w0.z, w0.w);
      mma_m16n8k16_bf16(acc, xc.x, yc.x, xc.y, yc.y, w1.x, w1.y);
      mma_m16n8k16_bf16(acc, xc.z, yc.z, xc.w, yc.w, w1.z, w1.w);
    }
  }

  if (splitk > 1) {
    if (kpart > 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) red[warp][lane][i] = acc[i];
    }
    __syncthreads();
    if (kpart > 0) return;
    for (int p = 1; p < splitk; ++p) {
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] += red[warp + p][lane][i];
    }
  }
  if (!valid) return;

  const int n0 = tile * 8;
  const int col = n0 + 2 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int r = g + 8 * h;
    if (h == 0 ? !live0 : !live1) continue;
    float a0 = acc[2 * h], a1 = acc[2 * h + 1];
    if constexpr (MODE == (int)GemvMode::kBF16) {
      *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(y_main) + (size_t)r * N + col) = pack_bf16x2(a0, a1);
    } else if constexpr (MODE == (int)GemvMode::kF32) {
      *reinterpret_cast<float2*>(static_cast<float*>(y_main) + (size_t)r * N + col) = make_float2(a0, a1);
    } else if constexpr (MODE == (int)GemvMode::kSwiGLU) {
      float gt = bf16_to_f32(f32_to_bf16(a0));
      float up = bf16_to_f32(f32_to_bf16(a1));
      float sl = bf16_to_f32(f32_to_bf16(silu_f32(gt)));
      static_cast<uint16_t*>(y_main)[(size_t)r * (N >> 1) + (n0 >> 1) + t] = f32_to_bf16(sl * up);
    } else if constexpr (MODE == (int)GemvMode::kSharedMix) {
      int two_si = 2 * shared_inter;
      if (n0 < two_si) {
        float gt = bf16_to_f32(f32_to_bf16(a0));
        float up = bf16_to_f32(f32_to_bf16(a1));
        float sl = bf16_to_f32(f32_to_bf16(silu_f32(gt)));
        static_cast<uint16_t*>(y_main)[(size_t)r * shared_inter + (n0 >> 1) + t] = f32_to_bf16(sl * up);
      } else if (n0 < two_si + num_experts) {
        int rcol = (n0 - two_si) + 2 * t;
        // Match PyTorch F.linear BF16 rounding before fp32 softmax
        float r0 = bf16_to_f32(f32_to_bf16(a0));
        float r1 = bf16_to_f32(f32_to_bf16(a1));
        *reinterpret_cast<float2*>(y_router + (size_t)r * num_experts + rcol) = make_float2(r0, r1);
      } else if (t == 0) {
        float sg_logit = bf16_to_f32(f32_to_bf16(a0));
        y_sh_gate[r] = 1.0f / (1.0f + expf(-sg_logit));
      }
    }
  }
}

// ---- Multi-stage cp.async Tiled BF16 GEMM for prefill (any rows > 16) -------------------------
// CTA tile: BM=64, BN=64, BK=64, 8 warps (NWM=2, NWN=4 -> WM=32, WN=16 -> MI=2, NI=2), STAGES=3
// Shared memory per stage: SA = 64 * 64 * 2B = 8 KiB, SB = 8 tiles * 1024 B = 8 KiB -> 16 KiB * 3 = 48 KiB!
__device__ __forceinline__ uint32_t cvta_smem(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async_16(uint32_t dst_smem, const void* src_gmem, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst_smem), "l"(src_gmem), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int KEEP>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(KEEP) : "memory");
}

template <int MODE>
__global__ void __launch_bounds__(256, 2)
k_gemm_tiled(const uint16_t* __restrict__ x, int rows, int K,
             const uint8_t* __restrict__ w_tiled, int N,
             void* __restrict__ y_main,
             float* __restrict__ y_router,
             float* __restrict__ y_sh_gate,
             int shared_inter, int num_experts) {
  constexpr int BM = 64, BN = 64, WM = 32, NTH = 256, STAGES = 3;
  constexpr int SA = BM * 128;      // 8192 B
  constexpr int SB = (BN / 8) * 1024;  // 8192 B
  constexpr int STG = SA + SB;      // 16384 B
  extern __shared__ __align__(128) uint8_t smem[];

  // Grouped L2 raster (gm=4 row tiles share weight reads in L2)
  int bx = blockIdx.x, by = blockIdx.y;
  {
    const int gm = 4, gx = gridDim.x, gy = gridDim.y;
    int id = by * gx + bx, grp = id / (gm * gx), first = grp * gm;
    int gsz = min(gm, gy - first), in = id - grp * gm * gx;
    by = first + (in % gsz);
    bx = in / gsz;
  }

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;  // NWM=2, NWN=4
  const int m0 = by * BM, n0 = bx * BN;
  const int J = K >> 6;

  // Each of 256 threads copies 2 x 16B = 32B of A (8192B) and 2 x 16B = 32B of B (8192B) per stage
  const uint8_t* asrc[2];
  uint32_t adst[2];
  bool aok[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    int idx = tid + u * NTH;  // 0..511
    int r = idx >> 3, c = idx & 7;  // r in 0..63, c in 0..7 (8 * 16B = 128B = 64 bf16)
    int row = m0 + r;
    aok[u] = row < rows;
    asrc[u] = reinterpret_cast<const uint8_t*>(x + (size_t)(aok[u] ? row : 0) * K) + 16 * c;
    adst[u] = r * 128 + 16 * (c ^ (r & 1));  // bank-conflict-free swizzle
  }

  const uint8_t* bsrc[2];
  uint32_t bdst[2];
  bool bok[2];
#pragma unroll
  for (int u = 0; u < 2; ++u) {
    int idx = tid + u * NTH;  // 0..511 (8 tiles * 64 x 16B)
    int nt = idx >> 6, sub = idx & 63;  // nt in 0..7, sub in 0..63 (hf = sub>>5, l = sub&31)
    int n_tile = (n0 >> 3) + nt;
    bok[u] = (n_tile * 8) < N;
    bsrc[u] = w_tiled + (size_t)(bok[u] ? n_tile : 0) * J * 1024 + sub * 16;
    bdst[u] = SA + nt * 1024 + sub * 16;
  }

  const uint32_t s_base = cvta_smem(smem);
  auto issue_stage = [&](int kt, int buf) {
    uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int u = 0; u < 2; ++u) cp_async_16(s0 + adst[u], asrc[u] + (size_t)kt * 128, aok[u]);
#pragma unroll
    for (int u = 0; u < 2; ++u) cp_async_16(s0 + bdst[u], bsrc[u] + (size_t)kt * 1024, bok[u]);
  };

  float acc[2][2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < J) issue_stage(s, s);
    cp_commit();
  }

  for (int kt = 0; kt < J; ++kt) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    int nk = kt + STAGES - 1;
    if (nk < J) issue_stage(nk, nk % STAGES);
    cp_commit();

    const uint8_t* stg = smem + (kt % STAGES) * STG;
    uint4 xa[2], xc[2], ya[2], yc[2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int r0 = wm * WM + mi * 16 + g;
      int r1 = r0 + 8;
      int c0 = 2 * t, c1 = 2 * t + 1;
      xa[mi] = *reinterpret_cast<const uint4*>(stg + r0 * 128 + 16 * (c0 ^ (r0 & 1)));
      xc[mi] = *reinterpret_cast<const uint4*>(stg + r0 * 128 + 16 * (c1 ^ (r0 & 1)));
      ya[mi] = *reinterpret_cast<const uint4*>(stg + r1 * 128 + 16 * (c0 ^ (r1 & 1)));
      yc[mi] = *reinterpret_cast<const uint4*>(stg + r1 * 128 + 16 * (c1 ^ (r1 & 1)));
    }
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      int nt = wn * 2 + ni;
      const uint4* bptr = reinterpret_cast<const uint4*>(stg + SA + nt * 1024);
      uint4 w0 = bptr[lane];
      uint4 w1 = bptr[32 + lane];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        mma_m16n8k16_bf16(acc[mi][ni], xa[mi].x, ya[mi].x, xa[mi].y, ya[mi].y, w0.x, w0.y);
        mma_m16n8k16_bf16(acc[mi][ni], xa[mi].z, ya[mi].z, xa[mi].w, ya[mi].w, w0.z, w0.w);
        mma_m16n8k16_bf16(acc[mi][ni], xc[mi].x, yc[mi].x, xc[mi].y, yc[mi].y, w1.x, w1.y);
        mma_m16n8k16_bf16(acc[mi][ni], xc[mi].z, yc[mi].z, xc[mi].w, yc[mi].w, w1.z, w1.w);
      }
    }
    __syncthreads();
  }
  cp_wait<0>();

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      int tile_n0 = n0 + (wn * 2 + ni) * 8;
      if (tile_n0 >= N) continue;
      int col = tile_n0 + 2 * t;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int r = m0 + wm * WM + mi * 16 + g + 8 * h;
        if (r >= rows) continue;
        float a0 = acc[mi][ni][2 * h], a1 = acc[mi][ni][2 * h + 1];
        if constexpr (MODE == (int)GemvMode::kBF16) {
          *reinterpret_cast<uint32_t*>(static_cast<uint16_t*>(y_main) + (size_t)r * N + col) = pack_bf16x2(a0, a1);
        } else if constexpr (MODE == (int)GemvMode::kF32) {
          *reinterpret_cast<float2*>(static_cast<float*>(y_main) + (size_t)r * N + col) = make_float2(a0, a1);
        } else if constexpr (MODE == (int)GemvMode::kSwiGLU) {
          float gt = bf16_to_f32(f32_to_bf16(a0));
          float up = bf16_to_f32(f32_to_bf16(a1));
          float sl = bf16_to_f32(f32_to_bf16(silu_f32(gt)));
          static_cast<uint16_t*>(y_main)[(size_t)r * (N >> 1) + (tile_n0 >> 1) + t] = f32_to_bf16(sl * up);
        } else if constexpr (MODE == (int)GemvMode::kSharedMix) {
          int two_si = 2 * shared_inter;
          if (tile_n0 < two_si) {
            float gt = bf16_to_f32(f32_to_bf16(a0));
            float up = bf16_to_f32(f32_to_bf16(a1));
            float sl = bf16_to_f32(f32_to_bf16(silu_f32(gt)));
            static_cast<uint16_t*>(y_main)[(size_t)r * shared_inter + (tile_n0 >> 1) + t] = f32_to_bf16(sl * up);
          } else if (tile_n0 < two_si + num_experts) {
            int rcol = (tile_n0 - two_si) + 2 * t;
            float r0 = bf16_to_f32(f32_to_bf16(a0));
            float r1 = bf16_to_f32(f32_to_bf16(a1));
            *reinterpret_cast<float2*>(y_router + (size_t)r * num_experts + rcol) = make_float2(r0, r1);
          } else if (t == 0) {
            float sg_logit = bf16_to_f32(f32_to_bf16(a0));
            y_sh_gate[r] = 1.0f / (1.0f + expf(-sg_logit));
          }
        }
      }
    }
  }
}

// ---- Raw BF16 linear kernels (for Vision ViT and small K/N projections) -------------------------
__global__ void k_raw_linear_bf16(
    const uint16_t* __restrict__ x, int rows, int K,
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ bias, int N,
    uint16_t* __restrict__ y, int act_mode) {
  // Warp-per-output-column for small rows, or 2D warp-tile: each warp computes 1 output col for up to 8 rows
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = blockIdx.y * 8;
  if (warp >= N || r0 >= rows) return;
  const int nr = min(8, rows - r0);
  const uint16_t* wr = w + (size_t)warp * K;
  float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  int k_vec = K & ~7;
  for (int k = lane * 8; k < k_vec; k += 256) {
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
    uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wf[2 * j] = bf16_lo_to_f32(ww[j]);
      wf[2 * j + 1] = bf16_hi_to_f32(ww[j]);
    }
    for (int r = 0; r < nr; ++r) {
      uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * K + k));
      uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sum[r] += bf16_lo_to_f32(xw[j]) * wf[2 * j] + bf16_hi_to_f32(xw[j]) * wf[2 * j + 1];
      }
    }
  }
  for (int k = k_vec + lane; k < K; k += 32) {
    float wf = bf16_to_f32(wr[k]);
    for (int r = 0; r < nr; ++r) sum[r] += bf16_to_f32(x[(size_t)(r0 + r) * K + k]) * wf;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    for (int r = 0; r < nr; ++r) sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], off);
  }
  if (lane == 0) {
    float b = bias ? bf16_to_f32(bias[warp]) : 0.0f;
    for (int r = 0; r < nr; ++r) {
      float v = bf16_to_f32(f32_to_bf16(sum[r] + b));
      if (act_mode == 1) v = gelu_tanh_f32(v);
      else if (act_mode == 2) v = gelu_erf_f32(v);
      y[(size_t)(r0 + r) * N + warp] = f32_to_bf16(v);
    }
  }
}

__global__ void k_raw_linear_f32_out(
    const uint16_t* __restrict__ x, int rows, int K,
    const uint16_t* __restrict__ w, int N, float* __restrict__ y) {
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = blockIdx.y * 8;
  if (warp >= N || r0 >= rows) return;
  const int nr = min(8, rows - r0);
  const uint16_t* wr = w + (size_t)warp * K;
  float sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k = lane * 8; k < K; k += 256) {
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(wr + k));
    uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    float wf[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      wf[2 * j] = bf16_lo_to_f32(ww[j]);
      wf[2 * j + 1] = bf16_hi_to_f32(ww[j]);
    }
    for (int r = 0; r < nr; ++r) {
      uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(r0 + r) * K + k));
      uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        sum[r] += bf16_lo_to_f32(xw[j]) * wf[2 * j] + bf16_hi_to_f32(xw[j]) * wf[2 * j + 1];
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    for (int r = 0; r < nr; ++r) sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], off);
  }
  if (lane == 0) {
    for (int r = 0; r < nr; ++r) {
      y[(size_t)(r0 + r) * N + warp] = bf16_to_f32(f32_to_bf16(sum[r]));
    }
  }
}

template <int MODE>
void dispatch_tiled(const uint16_t* x, int rows, int K, const uint16_t* w_tiled, int N,
                    void* y_main, cudaStream_t stream, float* y_router, float* y_sh_gate,
                    int shared_inter, int num_experts) {
  if (rows == 0) return;
  if (rows <= 16) {
    constexpr int NWP = 8;
    int n_tiles = N >> 3;
    int J = K >> 6;
    // Choose splitk in {1, 2, 4, 8} so small-N matrices (e.g. N=256 -> 32 tiles) fill all 48 SMs!
    int splitk = 1;
    if (n_tiles <= 64 && J >= 8) splitk = 8;
    else if (n_tiles <= 128 && J >= 4) splitk = 4;
    else if (n_tiles <= 256 && J >= 2) splitk = 2;
    int tiles_per_cta = NWP / splitk;
    int grid = (n_tiles + tiles_per_cta - 1) / tiles_per_cta;
    k_gemv_tiled<MODE, NWP><<<grid, NWP * 32, 0, stream>>>(
        x, rows, K, reinterpret_cast<const uint4*>(w_tiled), N, splitk,
        y_main, y_router, y_sh_gate, shared_inter, num_experts);
  } else {
    constexpr int smem_bytes = 3 * 16384;
    static bool configured[4] = {false, false, false, false};
    if (!configured[MODE]) {
      Q4_CUDA(cudaFuncSetAttribute(k_gemm_tiled<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
      configured[MODE] = true;
    }
    dim3 grid((N + 63) / 64, (rows + 63) / 64);
    k_gemm_tiled<MODE><<<grid, 256, smem_bytes, stream>>>(
        x, rows, K, reinterpret_cast<const uint8_t*>(w_tiled), N,
        y_main, y_router, y_sh_gate, shared_inter, num_experts);
  }
}

}  // namespace

void launch_tiled_linear(
    const uint16_t* x, int rows, int K,
    const uint16_t* w_tiled, int N,
    void* y_main, GemvMode mode, cudaStream_t stream,
    float* y_router, float* y_sh_gate, int shared_inter, int num_experts) {
  switch (mode) {
    case GemvMode::kBF16:
      dispatch_tiled<(int)GemvMode::kBF16>(x, rows, K, w_tiled, N, y_main, stream, nullptr, nullptr, 0, 0);
      break;
    case GemvMode::kF32:
      dispatch_tiled<(int)GemvMode::kF32>(x, rows, K, w_tiled, N, y_main, stream, nullptr, nullptr, 0, 0);
      break;
    case GemvMode::kSwiGLU:
      dispatch_tiled<(int)GemvMode::kSwiGLU>(x, rows, K, w_tiled, N, y_main, stream, nullptr, nullptr, 0, 0);
      break;
    case GemvMode::kSharedMix:
      dispatch_tiled<(int)GemvMode::kSharedMix>(
          x, rows, K, w_tiled, N, y_main, stream, y_router, y_sh_gate, shared_inter, num_experts);
      break;
  }
}

void launch_raw_linear_bf16(
    const uint16_t* x, int rows, int K,
    const uint16_t* w_raw, const uint16_t* bias_bf16, int N,
    uint16_t* y, int act_mode, cudaStream_t stream) {
  if (rows == 0) return;
  dim3 grid((N + 7) / 8, (rows + 7) / 8);
  k_raw_linear_bf16<<<grid, 256, 0, stream>>>(x, rows, K, w_raw, bias_bf16, N, y, act_mode);
}

void launch_raw_linear_f32_out(
    const uint16_t* x, int rows, int K,
    const uint16_t* w_raw, int N,
    float* y, cudaStream_t stream) {
  if (rows == 0) return;
  dim3 grid((N + 7) / 8, (rows + 7) / 8);
  k_raw_linear_f32_out<<<grid, 256, 0, stream>>>(x, rows, K, w_raw, N, y);
}

}  // namespace q4
