// Sparse MoE (256 experts, top-8 + gated shared expert) on sm_121a:
// - Decode / MTP verify (rows <= 16): CUDA-graph-capturable grouped active-expert m16n8k16 GEMV
//   that reads each distinct active expert's weights AT MOST ONCE across all R verify rows!
// - Prefill (rows > 16): Parallel CSR token-bucketing + multi-row/GEMM expert execution.
#include "kernels/kernels.h"

#include <cfloat>
#include <cmath>

#include "common/check.h"

namespace q4 {
namespace {

__device__ __forceinline__ float silu_moe(float x) { return x / (1.0f + expf(-x)); }

// Exact fp32 softmax over E (<= 256) + top-8 selection + normalized BF16 weights
// 1 CTA of 256 threads per row (or 1 warp per row: let's use 1 warp per row -> 8 rows/CTA!)
__global__ void __launch_bounds__(256)
k_moe_router_topk(
    const float* __restrict__ logits,  // [rows, E]
    int32_t* __restrict__ top_idx,     // [rows, top_k]
    uint16_t* __restrict__ top_w,      // [rows, top_k]
    int rows, int E, int top_k) {
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;

  const float* rl = logits + (size_t)r * E;
  float vals[8];
  int per_lane = (E + 31) >> 5;  // <= 8 for E <= 256
  float vmax = -FLT_MAX;
  for (int i = 0; i < per_lane; ++i) {
    int e = lane + 32 * i;
    vals[i] = (e < E) ? rl[e] : -FLT_MAX;
    vmax = fmaxf(vmax, vals[i]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, off));

  float psum = 0.0f;
  for (int i = 0; i < per_lane; ++i) {
    int e = lane + 32 * i;
    vals[i] = (e < E) ? expf(vals[i] - vmax) : 0.0f;
    psum += vals[i];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) psum += __shfl_xor_sync(0xffffffffu, psum, off);
  float inv_sum = 1.0f / psum;
  for (int i = 0; i < per_lane; ++i) vals[i] *= inv_sum;

  float sel_p[8];
  int sel_e[8];
  for (int k = 0; k < top_k; ++k) {
    float best_p = -1.0f;
    int best_e = 0x7fffffff;
    for (int i = 0; i < per_lane; ++i) {
      int e = lane + 32 * i;
      if (e < E && (vals[i] > best_p || (vals[i] == best_p && e < best_e))) {
        best_p = vals[i];
        best_e = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      float op = __shfl_xor_sync(0xffffffffu, best_p, off);
      int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
      if (op > best_p || (op == best_p && oe < best_e)) {
        best_p = op;
        best_e = oe;
      }
    }
    sel_p[k] = best_p;
    sel_e[k] = best_e;
    for (int i = 0; i < per_lane; ++i) {
      if (lane + 32 * i == best_e) vals[i] = -2.0f;
    }
  }

  if (lane == 0) {
    float ksum = 0.0f;
    for (int k = 0; k < top_k; ++k) ksum += sel_p[k];
    float inv_k = 1.0f / ksum;
    for (int k = 0; k < top_k; ++k) {
      top_idx[r * top_k + k] = sel_e[k];
      top_w[r * top_k + k] = f32_to_bf16(sel_p[k] * inv_k);
    }
  }
}

// Group active experts across rows <= 16 in 1 CTA of 256 threads (CUDA-graph safe!):
// Produces d_num_active[0], active_experts[0..num_active-1], active_masks[slot], and active_kslots[slot * 16 + r].
__global__ void __launch_bounds__(256)
k_moe_group_decode(
    const int32_t* __restrict__ top_idx,
    int rows, int E, int top_k,
    int32_t* __restrict__ active_experts,
    uint32_t* __restrict__ active_masks,
    int32_t* __restrict__ active_kslots,
    int32_t* __restrict__ d_num_active) {
  __shared__ int s_cnt;
  const int tid = threadIdx.x;  // 0..255 (1 thread per expert e)
  if (tid == 0) s_cnt = 0;
  __syncthreads();

  if (tid < E) {
    uint32_t mask = 0;
    int rk[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) rk[r] = 0;

    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < top_k; ++k) {
        if (top_idx[r * top_k + k] == tid) {
          mask |= (1u << r);
          rk[r] = k;
        }
      }
    }
    if (mask != 0) {
      int slot = atomicAdd(&s_cnt, 1);
      active_experts[slot] = tid;
      active_masks[slot] = mask;
      for (int r = 0; r < rows; ++r) active_kslots[slot * 16 + r] = rk[r];
    }
  }
  __syncthreads();
  if (tid == 0) *d_num_active = s_cnt;
}

// Grouped m16n8k16 SwiGLU gate_up kernel for decode/verify (rows <= 16):
// Grid: (n_tiles / NWP, max_active); exits immediately if blockIdx.y >= *d_num_active!
template <int NWP>
__global__ void __launch_bounds__(NWP * 32)
k_moe_gate_up_grouped(
    const uint16_t* __restrict__ x,               // [rows, H]
    const uint4* __restrict__ w_exp_gu_tiled,     // [E, (2*MI)/8, H/64, 64]
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_masks,
    const int32_t* __restrict__ d_num_active,
    uint16_t* __restrict__ exp_inter,             // [max_active, 16, MI]
    int H, int MI) {
  const int slot = blockIdx.y;
  if (slot >= *d_num_active) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * NWP + warp;
  const int N = 2 * MI;
  if (tile * 8 >= N) return;

  const int e = active_experts[slot];
  const uint32_t mask = active_masks[slot];
  // Compact active row indices for this expert (1..16 rows)
  int act_rows[16];
  int nr = 0;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (mask & (1u << r)) act_rows[nr++] = r;
  }

  const bool live0 = g < nr;
  const bool live1 = (g + 8) < nr;
  const uint16_t* x0 = x + (size_t)(live0 ? act_rows[g] : 0) * H + 16 * t;
  const uint16_t* x1 = x + (size_t)(live1 ? act_rows[g + 8] : 0) * H + 16 * t;

  const int J = H >> 6;
  const size_t exp_stride_u4 = (size_t)(N >> 3) * J * 64;
  const uint4* wt = w_exp_gu_tiled + (size_t)e * exp_stride_u4 + (size_t)tile * J * 64 + lane;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < J; ++j) {
    uint4 w0 = __ldg(wt + j * 64);
    uint4 w1 = __ldg(wt + j * 64 + 32);
    uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64)) : make_uint4(0, 0, 0, 0);
    uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64)) : make_uint4(0, 0, 0, 0);
    uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    mma_m16n8k16_bf16(acc, xa.x, ya.x, xa.y, ya.y, w0.x, w0.y);
    mma_m16n8k16_bf16(acc, xa.z, ya.z, xa.w, ya.w, w0.z, w0.w);
    mma_m16n8k16_bf16(acc, xc.x, yc.x, xc.y, yc.y, w1.x, w1.y);
    mma_m16n8k16_bf16(acc, xc.z, yc.z, xc.w, yc.w, w1.z, w1.w);
  }

  int m_col = tile * 4 + t;
  uint16_t* slot_out = exp_inter + (size_t)slot * 16 * MI;
  if (live0) {
    float gt = bf16_to_f32(f32_to_bf16(acc[0]));
    float up = bf16_to_f32(f32_to_bf16(acc[1]));
    float sl = bf16_to_f32(f32_to_bf16(silu_moe(gt)));
    slot_out[g * MI + m_col] = f32_to_bf16(sl * up);
  }
  if (live1) {
    float gt = bf16_to_f32(f32_to_bf16(acc[2]));
    float up = bf16_to_f32(f32_to_bf16(acc[3]));
    float sl = bf16_to_f32(f32_to_bf16(silu_moe(gt)));
    slot_out[(g + 8) * MI + m_col] = f32_to_bf16(sl * up);
  }
}

// Grouped m16n8k16 down_proj writing deterministically to exp_down_out[(r * top_k + ks) * H + col] (zero atomics!)
template <int NWP>
__global__ void __launch_bounds__(NWP * 32)
k_moe_down_grouped(
    const uint16_t* __restrict__ exp_inter,       // [max_active, 16, MI]
    const uint4* __restrict__ w_exp_dn_tiled,     // [E, H/8, MI/64, 64]
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_masks,
    const int32_t* __restrict__ active_kslots,    // [max_active, 16]
    const int32_t* __restrict__ d_num_active,
    uint16_t* __restrict__ exp_down_out,          // [rows * top_k, H]
    int H, int MI, int top_k) {
  const int slot = blockIdx.y;
  if (slot >= *d_num_active) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * NWP + warp;
  if (tile * 8 >= H) return;

  const int e = active_experts[slot];
  const uint32_t mask = active_masks[slot];
  int act_rows[16];
  int nr = 0;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (mask & (1u << r)) act_rows[nr++] = r;
  }

  const bool live0 = g < nr;
  const bool live1 = (g + 8) < nr;
  const uint16_t* slot_in = exp_inter + (size_t)slot * 16 * MI;
  const uint16_t* x0 = slot_in + (live0 ? g : 0) * MI + 16 * t;
  const uint16_t* x1 = slot_in + (live1 ? (g + 8) : 0) * MI + 16 * t;

  const int J = MI >> 6;
  const size_t exp_stride_u4 = (size_t)(H >> 3) * J * 64;
  const uint4* wt = w_exp_dn_tiled + (size_t)e * exp_stride_u4 + (size_t)tile * J * 64 + lane;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < J; ++j) {
    uint4 w0 = __ldg(wt + j * 64);
    uint4 w1 = __ldg(wt + j * 64 + 32);
    uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64)) : make_uint4(0, 0, 0, 0);
    uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64)) : make_uint4(0, 0, 0, 0);
    uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    mma_m16n8k16_bf16(acc, xa.x, ya.x, xa.y, ya.y, w0.x, w0.y);
    mma_m16n8k16_bf16(acc, xa.z, ya.z, xa.w, ya.w, w0.z, w0.w);
    mma_m16n8k16_bf16(acc, xc.x, yc.x, xc.y, yc.y, w1.x, w1.y);
    mma_m16n8k16_bf16(acc, xc.z, yc.z, xc.w, yc.w, w1.z, w1.w);
  }

  int col = tile * 8 + 2 * t;
  if (live0) {
    int r = act_rows[g];
    int ks = active_kslots[slot * 16 + r];
    *reinterpret_cast<uint32_t*>(exp_down_out + ((size_t)r * top_k + ks) * H + col) = pack_bf16x2(acc[0], acc[1]);
  }
  if (live1) {
    int r = act_rows[g + 8];
    int ks = active_kslots[slot * 16 + r];
    *reinterpret_cast<uint32_t*>(exp_down_out + ((size_t)r * top_k + ks) * H + col) = pack_bf16x2(acc[2], acc[3]);
  }
}

// Deterministic vectorized combine over shared expert + ks = 0..top_k-1 routed experts (uint4 = 8 BF16 per thread)
__global__ void __launch_bounds__(256)
k_moe_combine(
    const uint16_t* __restrict__ sh_out,        // [rows, H]
    const float* __restrict__ sh_gate,          // [rows]
    const uint16_t* __restrict__ exp_down_out,  // [rows * top_k, H]
    const uint16_t* __restrict__ top_w,         // [rows, top_k]
    uint16_t* __restrict__ out_bf16,            // [rows, H]
    int rows, int H, int top_k) {
  int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int vecs_per_row = H >> 3;
  int total_vecs = rows * vecs_per_row;
  if (vec_idx >= total_vecs) return;

  int r = vec_idx / vecs_per_row;
  int col = (vec_idx % vecs_per_row) << 3;
  float sg = bf16_to_f32(f32_to_bf16(sh_gate[r]));
  uint4 sv = __ldg(reinterpret_cast<const uint4*>(sh_out + (size_t)r * H + col));
  uint32_t su[4] = {sv.x, sv.y, sv.z, sv.w};
  float acc[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    acc[2 * j] = bf16_to_f32(f32_to_bf16(sg * bf16_lo_to_f32(su[j])));
    acc[2 * j + 1] = bf16_to_f32(f32_to_bf16(sg * bf16_hi_to_f32(su[j])));
  }

  for (int ks = 0; ks < top_k; ++ks) {
    float w = bf16_to_f32(top_w[r * top_k + ks]);
    uint4 dv = __ldg(reinterpret_cast<const uint4*>(exp_down_out + ((size_t)r * top_k + ks) * H + col));
    uint32_t du[4] = {dv.x, dv.y, dv.z, dv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[2 * j] += bf16_to_f32(f32_to_bf16(bf16_lo_to_f32(du[j]) * w));
      acc[2 * j + 1] += bf16_to_f32(f32_to_bf16(bf16_hi_to_f32(du[j]) * w));
    }
  }

  uint32_t ou[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    ou[j] = pack_bf16x2(acc[2 * j], acc[2 * j + 1]);
  }
  *reinterpret_cast<uint4*>(out_bf16 + (size_t)r * H + col) = make_uint4(ou[0], ou[1], ou[2], ou[3]);
}

// Build CSR offsets [E + 1] and packed assignment list (tok_perm[p] = (r << 8) | k_slot)
__global__ void __launch_bounds__(256)
k_moe_prefill_bucket(
    const int32_t* __restrict__ top_idx,
    int rows, int E, int top_k,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ tok_perm) {
  __shared__ int s_counts[256];
  __shared__ int s_offs[257];
  const int tid = threadIdx.x;
  s_counts[tid] = 0;
  __syncthreads();

  int total = rows * top_k;
  for (int i = tid; i < total; i += 256) {
    atomicAdd(&s_counts[top_idx[i]], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int acc = 0;
    for (int e = 0; e < E; ++e) {
      s_offs[e] = acc;
      exp_offsets[e] = acc;
      acc += s_counts[e];
    }
    s_offs[E] = acc;
    exp_offsets[E] = acc;
  }
  __syncthreads();

  for (int i = tid; i < total; i += 256) {
    int e = top_idx[i];
    int pos = atomicAdd(&s_offs[e], 1);
    int r = i / top_k, k = i % top_k;
    tok_perm[pos] = (r << 8) | k;
  }
}

// Batched prefill expert gate_up: processes chunks of up to 16 tokens per expert using m16n8k16!
// Grid: ((2*MI)/8 / 4, max_chunks_per_expert, E) -- wait: max_chunks_per_expert = (rows + 15) / 16!
__global__ void __launch_bounds__(128)
k_moe_prefill_gate_up(
    const uint16_t* __restrict__ x,
    const uint4* __restrict__ w_exp_gu_tiled,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ tok_perm,
    uint16_t* __restrict__ exp_inter,  // [rows * top_k, MI]
    int H, int MI) {
  const int e = blockIdx.z;
  const int start = exp_offsets[e];
  const int count = exp_offsets[e + 1] - start;
  if (blockIdx.y * 16 >= count) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * 4 + warp;
  const int N = 2 * MI;
  if (tile * 8 >= N) return;

  const int J = H >> 6;
  const size_t exp_stride_u4 = (size_t)(N >> 3) * J * 64;
  const uint4* wt = w_exp_gu_tiled + (size_t)e * exp_stride_u4 + (size_t)tile * J * 64 + lane;

  for (int c0 = blockIdx.y * 16; c0 < count; c0 += gridDim.y * 16) {
    const int nr = min(16, count - c0);
    const bool live0 = g < nr, live1 = (g + 8) < nr;
    int r0 = live0 ? (tok_perm[start + c0 + g] >> 8) : 0;
    int r1 = live1 ? (tok_perm[start + c0 + g + 8] >> 8) : 0;
    const uint16_t* x0 = x + (size_t)r0 * H + 16 * t;
    const uint16_t* x1 = x + (size_t)r1 * H + 16 * t;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < J; ++j) {
      uint4 w0 = __ldg(wt + j * 64);
      uint4 w1 = __ldg(wt + j * 64 + 32);
      uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64)) : make_uint4(0, 0, 0, 0);
      uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64)) : make_uint4(0, 0, 0, 0);
      uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      mma_m16n8k16_bf16(acc, xa.x, ya.x, xa.y, ya.y, w0.x, w0.y);
      mma_m16n8k16_bf16(acc, xa.z, ya.z, xa.w, ya.w, w0.z, w0.w);
      mma_m16n8k16_bf16(acc, xc.x, yc.x, xc.y, yc.y, w1.x, w1.y);
      mma_m16n8k16_bf16(acc, xc.z, yc.z, xc.w, yc.w, w1.z, w1.w);
    }

    int m_col = tile * 4 + t;
    if (live0) {
      float gt = bf16_to_f32(f32_to_bf16(acc[0]));
      float up = bf16_to_f32(f32_to_bf16(acc[1]));
      float sl = bf16_to_f32(f32_to_bf16(silu_moe(gt)));
      exp_inter[(size_t)(start + c0 + g) * MI + m_col] = f32_to_bf16(sl * up);
    }
    if (live1) {
      float gt = bf16_to_f32(f32_to_bf16(acc[2]));
      float up = bf16_to_f32(f32_to_bf16(acc[3]));
      float sl = bf16_to_f32(f32_to_bf16(silu_moe(gt)));
      exp_inter[(size_t)(start + c0 + g + 8) * MI + m_col] = f32_to_bf16(sl * up);
    }
  }
}

__global__ void __launch_bounds__(128)
k_moe_prefill_down(
    const uint16_t* __restrict__ exp_inter,
    const uint4* __restrict__ w_exp_dn_tiled,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ tok_perm,
    uint16_t* __restrict__ exp_down_out,
    int H, int MI, int top_k) {
  const int e = blockIdx.z;
  const int start = exp_offsets[e];
  const int count = exp_offsets[e + 1] - start;
  if (blockIdx.y * 16 >= count) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * 4 + warp;
  if (tile * 8 >= H) return;

  const int J = MI >> 6;
  const size_t exp_stride_u4 = (size_t)(H >> 3) * J * 64;
  const uint4* wt = w_exp_dn_tiled + (size_t)e * exp_stride_u4 + (size_t)tile * J * 64 + lane;

  for (int c0 = blockIdx.y * 16; c0 < count; c0 += gridDim.y * 16) {
    const int nr = min(16, count - c0);
    const bool live0 = g < nr, live1 = (g + 8) < nr;
    const uint16_t* x0 = exp_inter + (size_t)(live0 ? (start + c0 + g) : 0) * MI + 16 * t;
    const uint16_t* x1 = exp_inter + (size_t)(live1 ? (start + c0 + g + 8) : 0) * MI + 16 * t;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < J; ++j) {
      uint4 w0 = __ldg(wt + j * 64);
      uint4 w1 = __ldg(wt + j * 64 + 32);
      uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64)) : make_uint4(0, 0, 0, 0);
      uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64)) : make_uint4(0, 0, 0, 0);
      uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      mma_m16n8k16_bf16(acc, xa.x, ya.x, xa.y, ya.y, w0.x, w0.y);
      mma_m16n8k16_bf16(acc, xa.z, ya.z, xa.w, ya.w, w0.z, w0.w);
      mma_m16n8k16_bf16(acc, xc.x, yc.x, xc.y, yc.y, w1.x, w1.y);
      mma_m16n8k16_bf16(acc, xc.z, yc.z, xc.w, yc.w, w1.z, w1.w);
    }

    int col = tile * 8 + 2 * t;
    if (live0) {
      int pk = tok_perm[start + c0 + g];
      int r = pk >> 8, ks = pk & 0xff;
      *reinterpret_cast<uint32_t*>(exp_down_out + ((size_t)r * top_k + ks) * H + col) = pack_bf16x2(acc[0], acc[1]);
    }
    if (live1) {
      int pk = tok_perm[start + c0 + g + 8];
      int r = pk >> 8, ks = pk & 0xff;
      *reinterpret_cast<uint32_t*>(exp_down_out + ((size_t)r * top_k + ks) * H + col) = pack_bf16x2(acc[2], acc[3]);
    }
  }
}

// ============================================================================
// Block-[128, 128] FP8 (e4m3fn) Routed MoE Kernels on sm_121a m16n8k32 Tensor Cores
// ============================================================================

// Per-[1, 128] dynamic BF16 -> e4m3fn activation quantization:
// 1 warp (32 lanes) quantizes one 128-element BF16 block (4 BF16s = 1 uint2 per lane).
// For decode/verify intermediate activations (`d_num_active != nullptr`), `exp_inter` has layout
// [max_active, 16, K] where only slots < *d_num_active and r_in_slot < valid_rows_per_slot are live.
__global__ void __launch_bounds__(256)
k_quantize_act_fp8_128(
    const uint16_t* __restrict__ x_bf16,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int total_blocks,       // num_vecs * (K / 128), where num_vecs = rows (dense) or max_active * valid_rows (slot-strided)
    int K,
    int valid_rows_per_slot,
    const int32_t* __restrict__ d_num_active) {
  const int blk_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (blk_id >= total_blocks) return;

  const int KB = K >> 7;
  const int vec_logical = blk_id / KB;
  const int kb = blk_id % KB;

  size_t vec_phys = static_cast<size_t>(vec_logical);
  if (d_num_active != nullptr) {
    int slot = vec_logical / valid_rows_per_slot;
    int r_sub = vec_logical % valid_rows_per_slot;
    if (slot >= *d_num_active) return;
    vec_phys = static_cast<size_t>(slot) * 16 + r_sub;
  }

  const uint2 v = __ldg(reinterpret_cast<const uint2*>(x_bf16 + vec_phys * K + kb * 128 + lane * 4));
  float f0 = bf16_lo_to_f32(v.x);
  float f1 = bf16_hi_to_f32(v.x);
  float f2 = bf16_lo_to_f32(v.y);
  float f3 = bf16_hi_to_f32(v.y);

  float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  }

  float scale = fmaxf(amax, 1e-12f) * (1.0f / 448.0f);
  float inv_s = 1.0f / scale;
  uint16_t q_lo = pack_e4m3x2(f0 * inv_s, f1 * inv_s);
  uint16_t q_hi = pack_e4m3x2(f2 * inv_s, f3 * inv_s);
  uint32_t packed4 = static_cast<uint32_t>(q_lo) | (static_cast<uint32_t>(q_hi) << 16);

  *reinterpret_cast<uint32_t*>(out_fp8 + vec_phys * K + kb * 128 + lane * 4) = packed4;
  if (lane == 0) {
    out_scale[vec_phys * KB + kb] = scale;
  }
}

template <int NWP>
__global__ void __launch_bounds__(NWP * 32)
k_moe_gate_up_grouped_fp8(
    const uint8_t* __restrict__ x_fp8,             // [rows, H]
    const float* __restrict__ x_scale,             // [rows, H/128]
    const uint4* __restrict__ w_exp_gu_fp8,        // [E, (2*MI)/8, H/128, 64]
    const float2* __restrict__ w_gu_scale2,        // [E, MI/128, H/128] (x=gate, y=up)
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_masks,
    const int32_t* __restrict__ d_num_active,
    uint16_t* __restrict__ exp_inter,              // [max_active, 16, MI]
    int H, int MI) {
  const int slot = blockIdx.y;
  if (slot >= *d_num_active) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * NWP + warp;
  const int N = 2 * MI;
  if (tile * 8 >= N) return;

  const int e = active_experts[slot];
  const uint32_t mask = active_masks[slot];
  int act_rows[16];
  int nr = 0;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (mask & (1u << r)) act_rows[nr++] = r;
  }

  const bool live0 = g < nr;
  const bool live1 = (g + 8) < nr;
  const int r0 = live0 ? act_rows[g] : 0;
  const int r1 = live1 ? act_rows[g + 8] : 0;
  const int JB = H >> 7;
  const int MB = MI >> 7;
  const uint8_t* x0 = x_fp8 + (size_t)r0 * H + 32 * t;
  const uint8_t* x1 = x_fp8 + (size_t)r1 * H + 32 * t;
  const float* xs0 = x_scale + (size_t)r0 * JB;
  const float* xs1 = x_scale + (size_t)r1 * JB;

  const size_t exp_stride_u4 = (size_t)(N >> 3) * JB * 64;
  const uint4* wt = w_exp_gu_fp8 + (size_t)e * exp_stride_u4 + (size_t)tile * JB * 64 + lane;
  const float2* ws_base = w_gu_scale2 + ((size_t)e * MB + (tile >> 5)) * JB;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int jb = 0; jb < JB; ++jb) {
    uint4 wb0 = __ldg(wt + jb * 64);
    uint4 wb1 = __ldg(wt + jb * 64 + 32);
    uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + jb * 128)) : make_uint4(0, 0, 0, 0);
    uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + jb * 128 + 16)) : make_uint4(0, 0, 0, 0);
    uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + jb * 128)) : make_uint4(0, 0, 0, 0);
    uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + jb * 128 + 16)) : make_uint4(0, 0, 0, 0);
    float sub[4] = {0.f, 0.f, 0.f, 0.f};
    mma_m16n8k32_e4m3(sub, xa.x, ya.x, xa.y, ya.y, wb0.x, wb0.y);
    mma_m16n8k32_e4m3(sub, xa.z, ya.z, xa.w, ya.w, wb0.z, wb0.w);
    mma_m16n8k32_e4m3(sub, xc.x, yc.x, xc.y, yc.y, wb1.x, wb1.y);
    mma_m16n8k32_e4m3(sub, xc.z, yc.z, xc.w, yc.w, wb1.z, wb1.w);
    float2 s_gu = __ldg(ws_base + jb);
    float sa0 = live0 ? __ldg(xs0 + jb) : 0.f;
    float sa1 = live1 ? __ldg(xs1 + jb) : 0.f;
    acc[0] += sub[0] * (sa0 * s_gu.x);
    acc[1] += sub[1] * (sa0 * s_gu.y);
    acc[2] += sub[2] * (sa1 * s_gu.x);
    acc[3] += sub[3] * (sa1 * s_gu.y);
  }

  int m_col = tile * 4 + t;
  uint16_t* slot_out = exp_inter + (size_t)slot * 16 * MI;
  if (live0) {
    float gt = bf16_to_f32(f32_to_bf16(acc[0]));
    float up = bf16_to_f32(f32_to_bf16(acc[1]));
    float sl = bf16_to_f32(f32_to_bf16(silu_moe(gt)));
    slot_out[g * MI + m_col] = f32_to_bf16(sl * up);
  }
  if (live1) {
    float gt = bf16_to_f32(f32_to_bf16(acc[2]));
    float up = bf16_to_f32(f32_to_bf16(acc[3]));
    float sl = bf16_to_f32(f32_to_bf16(silu_moe(gt)));
    slot_out[(g + 8) * MI + m_col] = f32_to_bf16(sl * up);
  }
}

template <int NWP>
__global__ void __launch_bounds__(NWP * 32)
k_moe_down_grouped_fp8(
    const uint8_t* __restrict__ inter_fp8,         // [max_active, 16, MI]
    const float* __restrict__ inter_scale,         // [max_active, 16, MI/128]
    const uint4* __restrict__ w_exp_dn_fp8,        // [E, H/8, MI/128, 64]
    const float* __restrict__ w_dn_scale,          // [E, H/128, MI/128]
    const int32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ active_masks,
    const int32_t* __restrict__ active_kslots,    // [max_active, 16]
    const int32_t* __restrict__ d_num_active,
    uint16_t* __restrict__ exp_down_out,          // [rows * top_k, H]
    int H, int MI, int top_k) {
  const int slot = blockIdx.y;
  if (slot >= *d_num_active) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * NWP + warp;
  if (tile * 8 >= H) return;

  const int e = active_experts[slot];
  const uint32_t mask = active_masks[slot];
  int act_rows[16];
  int nr = 0;
#pragma unroll
  for (int r = 0; r < 16; ++r) {
    if (mask & (1u << r)) act_rows[nr++] = r;
  }

  const bool live0 = g < nr;
  const bool live1 = (g + 8) < nr;
  const int JB = MI >> 7;
  const int HB = H >> 7;
  const size_t v0 = (size_t)slot * 16 + (live0 ? g : 0);
  const size_t v1 = (size_t)slot * 16 + (live1 ? (g + 8) : 0);
  const uint8_t* x0 = inter_fp8 + v0 * MI + 32 * t;
  const uint8_t* x1 = inter_fp8 + v1 * MI + 32 * t;
  const float* xs0 = inter_scale + v0 * JB;
  const float* xs1 = inter_scale + v1 * JB;

  const size_t exp_stride_u4 = (size_t)(H >> 3) * JB * 64;
  const uint4* wt = w_exp_dn_fp8 + (size_t)e * exp_stride_u4 + (size_t)tile * JB * 64 + lane;
  const float* ws_base = w_dn_scale + ((size_t)e * HB + (tile >> 4)) * JB;

  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int jb = 0; jb < JB; ++jb) {
    uint4 wb0 = __ldg(wt + jb * 64);
    uint4 wb1 = __ldg(wt + jb * 64 + 32);
    uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + jb * 128)) : make_uint4(0, 0, 0, 0);
    uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + jb * 128 + 16)) : make_uint4(0, 0, 0, 0);
    uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + jb * 128)) : make_uint4(0, 0, 0, 0);
    uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + jb * 128 + 16)) : make_uint4(0, 0, 0, 0);
    float sub[4] = {0.f, 0.f, 0.f, 0.f};
    mma_m16n8k32_e4m3(sub, xa.x, ya.x, xa.y, ya.y, wb0.x, wb0.y);
    mma_m16n8k32_e4m3(sub, xa.z, ya.z, xa.w, ya.w, wb0.z, wb0.w);
    mma_m16n8k32_e4m3(sub, xc.x, yc.x, xc.y, yc.y, wb1.x, wb1.y);
    mma_m16n8k32_e4m3(sub, xc.z, yc.z, xc.w, yc.w, wb1.z, wb1.w);
    float s_dn = __ldg(ws_base + jb);
    float sc0 = (live0 ? __ldg(xs0 + jb) : 0.f) * s_dn;
    float sc1 = (live1 ? __ldg(xs1 + jb) : 0.f) * s_dn;
    acc[0] += sub[0] * sc0;
    acc[1] += sub[1] * sc0;
    acc[2] += sub[2] * sc1;
    acc[3] += sub[3] * sc1;
  }

  int col = tile * 8 + 2 * t;
  if (live0) {
    int r = act_rows[g];
    int ks = active_kslots[slot * 16 + r];
    *reinterpret_cast<uint32_t*>(exp_down_out + ((size_t)r * top_k + ks) * H + col) = pack_bf16x2(acc[0], acc[1]);
  }
  if (live1) {
    int r = act_rows[g + 8];
    int ks = active_kslots[slot * 16 + r];
    *reinterpret_cast<uint32_t*>(exp_down_out + ((size_t)r * top_k + ks) * H + col) = pack_bf16x2(acc[2], acc[3]);
  }
}

__global__ void __launch_bounds__(128)
k_moe_prefill_gate_up_fp8(
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_scale,
    const uint4* __restrict__ w_exp_gu_fp8,
    const float2* __restrict__ w_gu_scale2,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ tok_perm,
    uint16_t* __restrict__ exp_inter,
    int H, int MI) {
  const int e = blockIdx.z;
  const int start = exp_offsets[e];
  const int count = exp_offsets[e + 1] - start;
  if (blockIdx.y * 16 >= count) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * 4 + warp;
  const int N = 2 * MI;
  if (tile * 8 >= N) return;

  const int JB = H >> 7;
  const int MB = MI >> 7;
  const size_t exp_stride_u4 = (size_t)(N >> 3) * JB * 64;
  const uint4* wt = w_exp_gu_fp8 + (size_t)e * exp_stride_u4 + (size_t)tile * JB * 64 + lane;
  const float2* ws_base = w_gu_scale2 + ((size_t)e * MB + (tile >> 5)) * JB;

  for (int c0 = blockIdx.y * 16; c0 < count; c0 += gridDim.y * 16) {
    const int nr = min(16, count - c0);
    const bool live0 = g < nr, live1 = (g + 8) < nr;
    int r0 = live0 ? (tok_perm[start + c0 + g] >> 8) : 0;
    int r1 = live1 ? (tok_perm[start + c0 + g + 8] >> 8) : 0;
    const uint8_t* x0 = x_fp8 + (size_t)r0 * H + 32 * t;
    const uint8_t* x1 = x_fp8 + (size_t)r1 * H + 32 * t;
    const float* xs0 = x_scale + (size_t)r0 * JB;
    const float* xs1 = x_scale + (size_t)r1 * JB;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int jb = 0; jb < JB; ++jb) {
      uint4 wb0 = __ldg(wt + jb * 64);
      uint4 wb1 = __ldg(wt + jb * 64 + 32);
      uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + jb * 128)) : make_uint4(0, 0, 0, 0);
      uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + jb * 128 + 16)) : make_uint4(0, 0, 0, 0);
      uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + jb * 128)) : make_uint4(0, 0, 0, 0);
      uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + jb * 128 + 16)) : make_uint4(0, 0, 0, 0);
      float sub[4] = {0.f, 0.f, 0.f, 0.f};
      mma_m16n8k32_e4m3(sub, xa.x, ya.x, xa.y, ya.y, wb0.x, wb0.y);
      mma_m16n8k32_e4m3(sub, xa.z, ya.z, xa.w, ya.w, wb0.z, wb0.w);
      mma_m16n8k32_e4m3(sub, xc.x, yc.x, xc.y, yc.y, wb1.x, wb1.y);
      mma_m16n8k32_e4m3(sub, xc.z, yc.z, xc.w, yc.w, wb1.z, wb1.w);
      float2 s_gu = __ldg(ws_base + jb);
      float sa0 = live0 ? __ldg(xs0 + jb) : 0.f;
      float sa1 = live1 ? __ldg(xs1 + jb) : 0.f;
      acc[0] += sub[0] * (sa0 * s_gu.x);
      acc[1] += sub[1] * (sa0 * s_gu.y);
      acc[2] += sub[2] * (sa1 * s_gu.x);
      acc[3] += sub[3] * (sa1 * s_gu.y);
    }

    int m_col = tile * 4 + t;
    if (live0) {
      float gt = bf16_to_f32(f32_to_bf16(acc[0]));
      float up = bf16_to_f32(f32_to_bf16(acc[1]));
      float sl = bf16_to_f32(f32_to_bf16(silu_moe(gt)));
      exp_inter[(size_t)(start + c0 + g) * MI + m_col] = f32_to_bf16(sl * up);
    }
    if (live1) {
      float gt = bf16_to_f32(f32_to_bf16(acc[2]));
      float up = bf16_to_f32(f32_to_bf16(acc[3]));
      float sl = bf16_to_f32(f32_to_bf16(silu_moe(gt)));
      exp_inter[(size_t)(start + c0 + g + 8) * MI + m_col] = f32_to_bf16(sl * up);
    }
  }
}

__global__ void __launch_bounds__(128)
k_moe_prefill_down_fp8(
    const uint8_t* __restrict__ inter_fp8,
    const float* __restrict__ inter_scale,
    const uint4* __restrict__ w_exp_dn_fp8,
    const float* __restrict__ w_dn_scale,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ tok_perm,
    uint16_t* __restrict__ exp_down_out,
    int H, int MI, int top_k) {
  const int e = blockIdx.z;
  const int start = exp_offsets[e];
  const int count = exp_offsets[e + 1] - start;
  if (blockIdx.y * 16 >= count) return;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * 4 + warp;
  if (tile * 8 >= H) return;

  const int JB = MI >> 7;
  const int HB = H >> 7;
  const size_t exp_stride_u4 = (size_t)(H >> 3) * JB * 64;
  const uint4* wt = w_exp_dn_fp8 + (size_t)e * exp_stride_u4 + (size_t)tile * JB * 64 + lane;
  const float* ws_base = w_dn_scale + ((size_t)e * HB + (tile >> 4)) * JB;

  for (int c0 = blockIdx.y * 16; c0 < count; c0 += gridDim.y * 16) {
    const int nr = min(16, count - c0);
    const bool live0 = g < nr, live1 = (g + 8) < nr;
    const size_t v0 = live0 ? (size_t)(start + c0 + g) : 0;
    const size_t v1 = live1 ? (size_t)(start + c0 + g + 8) : 0;
    const uint8_t* x0 = inter_fp8 + v0 * MI + 32 * t;
    const uint8_t* x1 = inter_fp8 + v1 * MI + 32 * t;
    const float* xs0 = inter_scale + v0 * JB;
    const float* xs1 = inter_scale + v1 * JB;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int jb = 0; jb < JB; ++jb) {
      uint4 wb0 = __ldg(wt + jb * 64);
      uint4 wb1 = __ldg(wt + jb * 64 + 32);
      uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + jb * 128)) : make_uint4(0, 0, 0, 0);
      uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + jb * 128 + 16)) : make_uint4(0, 0, 0, 0);
      uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + jb * 128)) : make_uint4(0, 0, 0, 0);
      uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + jb * 128 + 16)) : make_uint4(0, 0, 0, 0);
      float sub[4] = {0.f, 0.f, 0.f, 0.f};
      mma_m16n8k32_e4m3(sub, xa.x, ya.x, xa.y, ya.y, wb0.x, wb0.y);
      mma_m16n8k32_e4m3(sub, xa.z, ya.z, xa.w, ya.w, wb0.z, wb0.w);
      mma_m16n8k32_e4m3(sub, xc.x, yc.x, xc.y, yc.y, wb1.x, wb1.y);
      mma_m16n8k32_e4m3(sub, xc.z, yc.z, xc.w, yc.w, wb1.z, wb1.w);
      float s_dn = __ldg(ws_base + jb);
      float sc0 = (live0 ? __ldg(xs0 + jb) : 0.f) * s_dn;
      float sc1 = (live1 ? __ldg(xs1 + jb) : 0.f) * s_dn;
      acc[0] += sub[0] * sc0;
      acc[1] += sub[1] * sc0;
      acc[2] += sub[2] * sc1;
      acc[3] += sub[3] * sc1;
    }

    int col = tile * 8 + 2 * t;
    if (live0) {
      int pk = tok_perm[start + c0 + g];
      int r = pk >> 8, ks = pk & 0xff;
      *reinterpret_cast<uint32_t*>(exp_down_out + ((size_t)r * top_k + ks) * H + col) = pack_bf16x2(acc[0], acc[1]);
    }
    if (live1) {
      int pk = tok_perm[start + c0 + g + 8];
      int r = pk >> 8, ks = pk & 0xff;
      *reinterpret_cast<uint32_t*>(exp_down_out + ((size_t)r * top_k + ks) * H + col) = pack_bf16x2(acc[2], acc[3]);
    }
  }
}

}  // namespace

void run_sparse_moe(
    const uint16_t* x, int rows, int H, int E, int top_k, int MI, int SI,
    const uint16_t* w_shared_and_router_tiled,
    const uint16_t* w_shared_down_tiled,
    const uint16_t* w_exp_gate_up_tiled,
    const uint16_t* w_exp_down_tiled,
    uint16_t* out_bf16,
    MoEScratch& sc,
    cudaStream_t stream) {
  if (rows == 0) return;

  // 1. Fused shared_gate+up SwiGLU + router logits + shared_expert_gate
  int fused_N = 2 * SI + E + 8;
  launch_tiled_linear(x, rows, H, w_shared_and_router_tiled, fused_N,
                      sc.sh_inter, GemvMode::kSharedMix, stream,
                      sc.router_logits, sc.sh_gate, SI, E);

  // 2. Shared expert down_proj & router softmax+topk (run back-to-back)
  launch_tiled_linear(sc.sh_inter, rows, SI, w_shared_down_tiled, H, sc.sh_out, GemvMode::kBF16, stream);
  k_moe_router_topk<<<(rows + 7) / 8, 256, 0, stream>>>(
      sc.router_logits, sc.top_idx, sc.top_w, rows, E, top_k);

  if (rows <= 16) {
    // Decode / MTP verify path (CUDA-graph safe!)
    k_moe_group_decode<<<1, 256, 0, stream>>>(
        sc.top_idx, rows, E, top_k,
        sc.active_experts, sc.active_masks, sc.active_kslots, sc.d_num_active);

    int max_active = (rows * top_k < E) ? (rows * top_k) : E;
    constexpr int NWP = 4;
    dim3 grid_gu(((2 * MI) / 8 + NWP - 1) / NWP, max_active);
    k_moe_gate_up_grouped<NWP><<<grid_gu, NWP * 32, 0, stream>>>(
        x, reinterpret_cast<const uint4*>(w_exp_gate_up_tiled),
        sc.active_experts, sc.active_masks, sc.d_num_active,
        sc.exp_inter, H, MI);

    dim3 grid_dn((H / 8 + NWP - 1) / NWP, max_active);
    k_moe_down_grouped<NWP><<<grid_dn, NWP * 32, 0, stream>>>(
        sc.exp_inter, reinterpret_cast<const uint4*>(w_exp_down_tiled),
        sc.active_experts, sc.active_masks, sc.active_kslots, sc.d_num_active,
        sc.exp_down_out, H, MI, top_k);
  } else {
    // Prefill CSR bucketed path
    k_moe_prefill_bucket<<<1, 256, 0, stream>>>(
        sc.top_idx, rows, E, top_k, sc.exp_offsets, sc.tok_perm);

    int max_chunks = std::min((rows + 15) / 16, 4);
    dim3 grid_gu(((2 * MI) / 8 + 3) / 4, std::max(1, max_chunks), E);
    k_moe_prefill_gate_up<<<grid_gu, 128, 0, stream>>>(
        x, reinterpret_cast<const uint4*>(w_exp_gate_up_tiled),
        sc.exp_offsets, sc.tok_perm, sc.exp_inter, H, MI);

    dim3 grid_dn((H / 8 + 3) / 4, std::max(1, max_chunks), E);
    k_moe_prefill_down<<<grid_dn, 128, 0, stream>>>(
        sc.exp_inter, reinterpret_cast<const uint4*>(w_exp_down_tiled),
        sc.exp_offsets, sc.tok_perm, sc.exp_down_out, H, MI, top_k);
  }

  int total_vecs = rows * (H >> 3);
  k_moe_combine<<<(total_vecs + 255) / 256, 256, 0, stream>>>(
      sc.sh_out, sc.sh_gate, sc.exp_down_out, sc.top_w, out_bf16, rows, H, top_k);
}

void run_sparse_moe_fp8(
    const uint16_t* x, int rows, int H, int E, int top_k, int MI, int SI,
    const uint16_t* w_shared_and_router_tiled,
    const uint16_t* w_shared_down_tiled,
    const uint8_t* w_exp_gate_up_fp8,
    const float* w_exp_gate_up_scale,
    const uint8_t* w_exp_down_fp8,
    const float* w_exp_down_scale,
    uint16_t* out_bf16,
    MoEScratch& sc,
    cudaStream_t stream) {
  if (rows == 0) return;

  // 1. Fused BF16 shared_gate+up SwiGLU + router logits + shared_expert_gate
  int fused_N = 2 * SI + E + 8;
  launch_tiled_linear(x, rows, H, w_shared_and_router_tiled, fused_N,
                      sc.sh_inter, GemvMode::kSharedMix, stream,
                      sc.router_logits, sc.sh_gate, SI, E);

  // 2. Shared expert down_proj, router top-k, and [1, 128] dynamic FP8 quantization of x
  launch_tiled_linear(sc.sh_inter, rows, SI, w_shared_down_tiled, H, sc.sh_out, GemvMode::kBF16, stream);
  k_moe_router_topk<<<(rows + 7) / 8, 256, 0, stream>>>(
      sc.router_logits, sc.top_idx, sc.top_w, rows, E, top_k);

  int x_blks = rows * (H >> 7);
  k_quantize_act_fp8_128<<<(x_blks + 7) / 8, 256, 0, stream>>>(
      x, sc.x_fp8, sc.x_scale, x_blks, H, rows, nullptr);

  if (rows <= 16) {
    k_moe_group_decode<<<1, 256, 0, stream>>>(
        sc.top_idx, rows, E, top_k,
        sc.active_experts, sc.active_masks, sc.active_kslots, sc.d_num_active);

    int max_active = (rows * top_k < E) ? (rows * top_k) : E;
    constexpr int NWP = 4;
    dim3 grid_gu(((2 * MI) / 8 + NWP - 1) / NWP, max_active);
    k_moe_gate_up_grouped_fp8<NWP><<<grid_gu, NWP * 32, 0, stream>>>(
        sc.x_fp8, sc.x_scale,
        reinterpret_cast<const uint4*>(w_exp_gate_up_fp8),
        reinterpret_cast<const float2*>(w_exp_gate_up_scale),
        sc.active_experts, sc.active_masks, sc.d_num_active,
        sc.exp_inter, H, MI);

    int inter_blks = max_active * rows * (MI >> 7);
    k_quantize_act_fp8_128<<<(inter_blks + 7) / 8, 256, 0, stream>>>(
        sc.exp_inter, sc.inter_fp8, sc.inter_scale, inter_blks, MI, rows, sc.d_num_active);

    dim3 grid_dn((H / 8 + NWP - 1) / NWP, max_active);
    k_moe_down_grouped_fp8<NWP><<<grid_dn, NWP * 32, 0, stream>>>(
        sc.inter_fp8, sc.inter_scale,
        reinterpret_cast<const uint4*>(w_exp_down_fp8),
        w_exp_down_scale,
        sc.active_experts, sc.active_masks, sc.active_kslots, sc.d_num_active,
        sc.exp_down_out, H, MI, top_k);
  } else {
    k_moe_prefill_bucket<<<1, 256, 0, stream>>>(
        sc.top_idx, rows, E, top_k, sc.exp_offsets, sc.tok_perm);

    int max_chunks = std::min((rows + 15) / 16, 4);
    dim3 grid_gu(((2 * MI) / 8 + 3) / 4, std::max(1, max_chunks), E);
    k_moe_prefill_gate_up_fp8<<<grid_gu, 128, 0, stream>>>(
        sc.x_fp8, sc.x_scale,
        reinterpret_cast<const uint4*>(w_exp_gate_up_fp8),
        reinterpret_cast<const float2*>(w_exp_gate_up_scale),
        sc.exp_offsets, sc.tok_perm, sc.exp_inter, H, MI);

    int inter_blks = rows * top_k * (MI >> 7);
    k_quantize_act_fp8_128<<<(inter_blks + 7) / 8, 256, 0, stream>>>(
        sc.exp_inter, sc.inter_fp8, sc.inter_scale, inter_blks, MI, 0, nullptr);

    dim3 grid_dn((H / 8 + 3) / 4, std::max(1, max_chunks), E);
    k_moe_prefill_down_fp8<<<grid_dn, 128, 0, stream>>>(
        sc.inter_fp8, sc.inter_scale,
        reinterpret_cast<const uint4*>(w_exp_down_fp8),
        w_exp_down_scale,
        sc.exp_offsets, sc.tok_perm, sc.exp_down_out, H, MI, top_k);
  }

  int total_vecs = rows * (H >> 3);
  k_moe_combine<<<(total_vecs + 255) / 256, 256, 0, stream>>>(
      sc.sh_out, sc.sh_gate, sc.exp_down_out, sc.top_w, out_bf16, rows, H, top_k);
}

}  // namespace q4
