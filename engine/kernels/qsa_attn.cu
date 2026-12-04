// Interleaved 3D MRoPE, Qwen Sparse Attention (QSA) Block-4 Indexer, and Sparse GQA Attention.
// 100% CUDA-graph compatible for decode/verify (reads *d_start_pos from device memory).
#include "kernels/kernels.h"

#include <cfloat>
#include <cmath>

#include "common/check.h"

namespace q4 {
namespace {

// Interleaved MRoPE [11, 11, 10] for rotary_dim = 64 (32 frequency pairs)
__device__ __forceinline__ void compute_mrope_pair(
    int64_t p0, int64_t p1, int64_t p2, int pair_idx, int half_dim, float theta,
    uint32_t sec1, uint32_t sec2, uint16_t& out_c, uint16_t& out_s) {
  float inv_freq = powf(theta, -float(2 * pair_idx) / float(2 * half_dim));
  int64_t p = p0;
  if (pair_idx < int(sec1 * 3) && (pair_idx % 3) == 1) p = p1;
  else if (pair_idx < int(sec2 * 3) && (pair_idx % 3) == 2) p = p2;
  float ang = float(p) * inv_freq;
  out_c = f32_to_bf16(cosf(ang));
  out_s = f32_to_bf16(sinf(ang));
}

__global__ void k_mrope_from_start_pos(
    const int32_t* __restrict__ d_start_pos, int rows, int rotary_dim, float theta,
    uint32_t sec1, uint32_t sec2, uint16_t* __restrict__ cos_out, uint16_t* __restrict__ sin_out) {
  int r = blockIdx.x;
  int i = threadIdx.x;  // 0 .. half_dim - 1
  int half = rotary_dim >> 1;
  if (r >= rows || i >= half) return;
  int64_t p = int64_t(*d_start_pos) + r;
  uint16_t c, s;
  compute_mrope_pair(p, p, p, i, half, theta, sec1, sec2, c, s);
  cos_out[r * rotary_dim + i] = c;
  cos_out[r * rotary_dim + half + i] = c;
  sin_out[r * rotary_dim + i] = s;
  sin_out[r * rotary_dim + half + i] = s;
}

__global__ void k_mrope_3d(
    const int32_t* __restrict__ pos_3d, int rows, int rotary_dim, float theta,
    uint32_t sec1, uint32_t sec2, uint16_t* __restrict__ cos_out, uint16_t* __restrict__ sin_out) {
  int r = blockIdx.x;
  int i = threadIdx.x;
  int half = rotary_dim >> 1;
  if (r >= rows || i >= half) return;
  int64_t p0 = pos_3d[0 * rows + r];
  int64_t p1 = pos_3d[1 * rows + r];
  int64_t p2 = pos_3d[2 * rows + r];
  uint16_t c, s;
  compute_mrope_pair(p0, p1, p2, i, half, theta, sec1, sec2, c, s);
  cos_out[r * rotary_dim + i] = c;
  cos_out[r * rotary_dim + half + i] = c;
  sin_out[r * rotary_dim + i] = s;
  sin_out[r * rotary_dim + half + i] = s;
}

// Per-head RMSNorm (1 + w) + partial RoPE (first 64 dims) for Q (16x256), K (2x256->cache), IQ (4x128), V (->cache)
// in_all [rows, 9856]:
//   q_proj: 0..8192 (head h in 0..15: q_raw at 512*h + 0..255, gate at 512*h + 256..511)
//   k_proj: 8192..8704 (2x256)
//   v_proj: 8704..9216 (2x256)
//   iq:     9216..9728 (4x128)
//   ik:     9728..9856 (1x128)
__global__ void __launch_bounds__(256)
k_qsa_prep_qkv_iq(
    const uint16_t* __restrict__ in_all,
    const uint16_t* __restrict__ cos_buf,
    const uint16_t* __restrict__ sin_buf,
    const int32_t* __restrict__ d_start_pos,
    const uint16_t* __restrict__ w_qn,   // [256]
    const uint16_t* __restrict__ w_kn,   // [256]
    const uint16_t* __restrict__ w_iqn,  // [128]
    uint16_t* __restrict__ q_out,        // [rows, 16, 256]
    uint16_t* __restrict__ iq_out,       // [rows, 4, 128]
    uint16_t* __restrict__ k_cache,      // [max_seq, 2, 256]
    uint16_t* __restrict__ v_cache,      // [max_seq, 2, 256]
    float eps) {
  __shared__ float s_sq[8];
  __shared__ float s_vec[256];
  const int r = blockIdx.y;
  const int item = blockIdx.x;  // 0..15 = Q heads, 16..17 = K+V heads, 18..21 = IQ heads
  const int tid = threadIdx.x;
  const int start_pos = *d_start_pos;
  const int pos = start_pos + r;
  const uint16_t* row_in = in_all + (size_t)r * 9856;
  const uint16_t* cos_r = cos_buf + r * 64;
  const uint16_t* sin_r = sin_buf + r * 64;

  if (item < 18) {
    // D = 256 (Q head or K head)
    const bool is_q = (item < 16);
    const int h = is_q ? item : (item - 16);
    const uint16_t* src = is_q ? (row_in + h * 512) : (row_in + 8192 + h * 256);
    const uint16_t* wn = is_q ? w_qn : w_kn;

    if (!is_q) {
      // Also copy V[h, tid] into v_cache[pos, h, tid]
      v_cache[((size_t)pos * 2 + h) * 256 + tid] = row_in[8704 + h * 256 + tid];
    }

    float v = bf16_to_f32(src[tid]);
    float sq = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
      float tot = (tid < 8) ? s_sq[tid] : 0.0f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
      if (tid == 0) s_sq[0] = rsqrtf(tot / 256.0f + eps);
    }
    __syncthreads();
    float normed = bf16_to_f32(f32_to_bf16(v * s_sq[0] * (1.0f + bf16_to_f32(wn[tid]))));
    s_vec[tid] = normed;
    __syncthreads();

    uint16_t out_val;
    if (tid < 64) {
      float c = bf16_to_f32(cos_r[tid]);
      float s = bf16_to_f32(sin_r[tid]);
      float rot = (tid < 32) ? -s_vec[tid + 32] : s_vec[tid - 32];
      float res = bf16_to_f32(f32_to_bf16(normed * c)) + bf16_to_f32(f32_to_bf16(rot * s));
      out_val = f32_to_bf16(res);
    } else {
      out_val = f32_to_bf16(normed);
    }
    if (is_q) q_out[((size_t)r * 16 + h) * 256 + tid] = out_val;
    else k_cache[((size_t)pos * 2 + h) * 256 + tid] = out_val;
  } else {
    // IQ head ih in 0..3 (D = 128)
    if (tid >= 128) return;
    int ih = item - 18;
    const uint16_t* src = row_in + 9216 + ih * 128;
    float v = bf16_to_f32(src[tid]);
    float sq = v * v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
      float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
      s_sq[0] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();
    float normed = bf16_to_f32(f32_to_bf16(v * s_sq[0] * (1.0f + bf16_to_f32(w_iqn[tid]))));
    s_vec[tid] = normed;
    __syncthreads();

    uint16_t out_val;
    if (tid < 64) {
      float c = bf16_to_f32(cos_r[tid]);
      float s = bf16_to_f32(sin_r[tid]);
      float rot = (tid < 32) ? -s_vec[tid + 32] : s_vec[tid - 32];
      float res = bf16_to_f32(f32_to_bf16(normed * c)) + bf16_to_f32(f32_to_bf16(rot * s));
      out_val = f32_to_bf16(res);
    } else {
      out_val = f32_to_bf16(normed);
    }
    iq_out[((size_t)r * 4 + ih) * 128 + tid] = out_val;
  }
}

// Compress newly completed 4-token blocks into idx_k_cache, then update idx_tail buffers!
// Grid: max_possible_new_blocks = (rows / 4) + 2 CTAs; Block: 128 threads
__global__ void __launch_bounds__(128)
k_qsa_compress_blocks(
    const uint16_t* __restrict__ in_all,
    const uint16_t* __restrict__ cos_buf,
    const uint16_t* __restrict__ sin_buf,
    const int32_t* __restrict__ d_start_pos,
    const uint16_t* __restrict__ w_ikn,
    uint16_t* __restrict__ idx_k_cache,
    const uint16_t* __restrict__ tail_k,
    const uint16_t* __restrict__ tail_cos,
    const uint16_t* __restrict__ tail_sin,
    int rows, float eps) {
  __shared__ float s_sq[4];
  __shared__ float s_vec[128];
  const int start_pos = *d_start_pos;
  const int end_pos = start_pos + rows;
  const int first_blk = start_pos >> 2;
  const int end_blk = end_pos >> 2;  // exclusive: blocks [first_blk, end_blk) just completed!
  const int b = first_blk + blockIdx.x;
  if (b >= end_blk) return;

  const int tid = threadIdx.x;  // 0..127
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int p = b * 4 + j;
    uint16_t raw = (p < start_pos) ? tail_k[j * 128 + tid] : in_all[(size_t)(p - start_pos) * 9856 + 9728 + tid];
    sum += bf16_to_f32(raw);
  }
  float mean_bf = bf16_to_f32(f32_to_bf16(sum * 0.25f));
  float sq = mean_bf * mean_bf;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0) s_sq[0] = rsqrtf((s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3]) / 128.0f + eps);
  __syncthreads();

  float normed = bf16_to_f32(f32_to_bf16(mean_bf * s_sq[0] * (1.0f + bf16_to_f32(w_ikn[tid]))));
  s_vec[tid] = normed;
  __syncthreads();

  uint16_t out_val;
  if (tid < 64) {
    int p0 = b * 4;
    float c = bf16_to_f32((p0 < start_pos) ? tail_cos[tid] : cos_buf[(p0 - start_pos) * 64 + tid]);
    float s = bf16_to_f32((p0 < start_pos) ? tail_sin[tid] : sin_buf[(p0 - start_pos) * 64 + tid]);
    float rot = (tid < 32) ? -s_vec[tid + 32] : s_vec[tid - 32];
    float res = bf16_to_f32(f32_to_bf16(normed * c)) + bf16_to_f32(f32_to_bf16(rot * s));
    out_val = f32_to_bf16(res);
  } else {
    out_val = f32_to_bf16(normed);
  }
  idx_k_cache[(size_t)b * 128 + tid] = out_val;
}

// Each tail snapshot is 1024 uint16_t: [0..512) tail_k (4x128), [512..768) tail_cos (4x64), [768..1024) tail_sin (4x64)
__global__ void __launch_bounds__(128)
k_qsa_update_tail(
    const uint16_t* __restrict__ in_all,
    const uint16_t* __restrict__ cos_buf,
    const uint16_t* __restrict__ sin_buf,
    const int32_t* __restrict__ d_start_pos,
    uint16_t* __restrict__ tail_k,
    uint16_t* __restrict__ tail_cos,
    uint16_t* __restrict__ tail_sin,
    int rows,
    uint16_t* __restrict__ tail_snaps) {
  const int start_pos = *d_start_pos;
  const int end_pos = start_pos + rows;
  const int tid = threadIdx.x;  // 0..127
  if (tail_snaps != nullptr) {
    // Step through each row r = 0..rows-1 updating tail and recording exact per-row tail snapshot!
    for (int r = 0; r < rows; ++r) {
      int p = start_pos + r;
      int slot = p & 3;
      tail_k[slot * 128 + tid] = in_all[(size_t)r * 9856 + 9728 + tid];
      if (slot == 0 && tid < 64) {
        tail_cos[tid] = cos_buf[r * 64 + tid];
        tail_sin[tid] = sin_buf[r * 64 + tid];
      }
      __syncthreads();
      uint16_t* sn = tail_snaps + (size_t)r * 1024;
      for (int s = 0; s < 4; ++s) sn[s * 128 + tid] = tail_k[s * 128 + tid];
      if (tid < 64) {
        for (int s = 0; s < 4; ++s) {
          sn[512 + s * 64 + tid] = tail_cos[s * 64 + tid];
          sn[768 + s * 64 + tid] = tail_sin[s * 64 + tid];
        }
      }
      __syncthreads();
    }
    return;
  }
  const int tail_start = end_pos & ~3;
  for (int p = max(start_pos, tail_start); p < end_pos; ++p) {
    int r = p - start_pos;
    int slot = p & 3;
    tail_k[slot * 128 + tid] = in_all[(size_t)r * 9856 + 9728 + tid];
    if (slot == 0 && tid < 64) {
      tail_cos[tid] = cos_buf[r * 64 + tid];
      tail_sin[tid] = sin_buf[r * 64 + tid];
    }
  }
}

// Score compressed blocks for query row r: scores[r, b] = sum_{h=0..3} relu(dot(iq[r,h], k_blk[b])) / sqrt(128)
// Grid: (64, rows); Block: 256 threads (8 warps -> 512 warps/row striding across comp_groups; instant exit when dense!)
__global__ void __launch_bounds__(256)
k_qsa_score_blocks(
    const uint16_t* __restrict__ iq,           // [rows, 4, 128]
    const uint16_t* __restrict__ idx_k_cache,  // [max_blocks, 128]
    const int32_t* __restrict__ d_start_pos,
    float* __restrict__ scores_out,            // [rows, max_blocks_stride]
    int budget,
    int max_blocks_stride) {
  const int r = blockIdx.y;
  const int q_count = (*d_start_pos) + r + 1;
  const int comp_groups = q_count >> 2;
  if (comp_groups <= (budget >> 2)) return;  // Dense regime: select_topk takes exact 0..q_pos without scores!

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warp_stride = gridDim.x * 8;

  const uint4* q0 = reinterpret_cast<const uint4*>(iq + ((size_t)r * 4 + 0) * 128);
  const uint4* q1 = reinterpret_cast<const uint4*>(iq + ((size_t)r * 4 + 1) * 128);
  const uint4* q2 = reinterpret_cast<const uint4*>(iq + ((size_t)r * 4 + 2) * 128);
  const uint4* q3 = reinterpret_cast<const uint4*>(iq + ((size_t)r * 4 + 3) * 128);

  uint4 v0, v1, v2, v3;
  if (lane < 16) {
    v0 = __ldg(q0 + lane); v1 = __ldg(q1 + lane); v2 = __ldg(q2 + lane); v3 = __ldg(q3 + lane);
  }

  for (int b = blockIdx.x * 8 + warp; b < comp_groups; b += warp_stride) {
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    if (lane < 16) {
      const uint4* kb = reinterpret_cast<const uint4*>(idx_k_cache + (size_t)b * 128);
      uint4 kv = __ldg(kb + lane);
      uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
      uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
      uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
      uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
      uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float k_lo = bf16_lo_to_f32(ku[j]), k_hi = bf16_hi_to_f32(ku[j]);
        d0 += bf16_lo_to_f32(u0[j]) * k_lo + bf16_hi_to_f32(u0[j]) * k_hi;
        d1 += bf16_lo_to_f32(u1[j]) * k_lo + bf16_hi_to_f32(u1[j]) * k_hi;
        d2 += bf16_lo_to_f32(u2[j]) * k_lo + bf16_hi_to_f32(u2[j]) * k_hi;
        d3 += bf16_lo_to_f32(u3[j]) * k_lo + bf16_hi_to_f32(u3[j]) * k_hi;
      }
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, off);
      d1 += __shfl_xor_sync(0xffffffffu, d1, off);
      d2 += __shfl_xor_sync(0xffffffffu, d2, off);
      d3 += __shfl_xor_sync(0xffffffffu, d3, off);
    }
    if (lane == 0) {
      constexpr float kInvSqrt128 = 0.08838834764831845f;
      float s = (fmaxf(d0, 0.f) + fmaxf(d1, 0.f) + fmaxf(d2, 0.f) + fmaxf(d3, 0.f)) * kInvSqrt128;
      scores_out[(size_t)r * max_blocks_stride + b] = s;
    }
  }
}

// Select top-(budget/4) blocks per query row r and expand to token indices [rows, budget + 3],
// writing actual valid selected token count at topk_out[r * (budget + 4) + 0] and indices at +1..
// One CTA (256 threads) per query row r!
__global__ void __launch_bounds__(256)
k_qsa_select_topk(
    float* __restrict__ scores,              // [rows, max_blocks_stride]
    const int32_t* __restrict__ d_start_pos,
    int32_t* __restrict__ sel_out,           // [rows, budget + 4]: [0]=count, [1..]=sorted/selected token indices
    int budget, int max_blocks_stride) {
  __shared__ float s_val[256];
  __shared__ int s_idx[256];

  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int q_pos = (*d_start_pos) + r;
  const int q_count = q_pos + 1;
  const int comp_groups = q_count >> 2;
  const int grp_budget = budget >> 2;
  int32_t* row_out = sel_out + (size_t)r * (budget + 4);

  // Fast exact path when comp_groups <= grp_budget: ALL causal positions 0..q_pos are selected!
  if (comp_groups <= grp_budget) {
    if (tid == 0) row_out[0] = q_count;
    for (int i = tid; i < q_count; i += 256) row_out[1 + i] = i;
    return;
  }

  // Sparse top-k path: select exact top `grp_budget` blocks out of `comp_groups`
  float* row_scores = scores + (size_t)r * max_blocks_stride;
  for (int k = 0; k < grp_budget; ++k) {
    float best_v = -FLT_MAX;
    int best_i = -1;
    for (int b = tid; b < comp_groups; b += 256) {
      float v = row_scores[b];
      if (v > best_v || (v == best_v && (best_i < 0 || b < best_i))) {
        best_v = v;
        best_i = b;
      }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        float ov = s_val[tid + stride];
        int oi = s_idx[tid + stride];
        if (ov > s_val[tid] || (ov == s_val[tid] && oi >= 0 && (s_idx[tid] < 0 || oi < s_idx[tid]))) {
          s_val[tid] = ov;
          s_idx[tid] = oi;
        }
      }
      __syncthreads();
    }
    if (tid == 0) {
      int chosen = s_idx[0];
      row_scores[chosen] = -FLT_MAX;  // mask out for next iteration
      row_out[1 + k * 4 + 0] = chosen * 4 + 0;
      row_out[1 + k * 4 + 1] = chosen * 4 + 1;
      row_out[1 + k * 4 + 2] = chosen * 4 + 2;
      row_out[1 + k * 4 + 3] = chosen * 4 + 3;
    }
    __syncthreads();
  }
  if (tid == 0) {
    int cnt = grp_budget * 4;
    for (int p = comp_groups * 4; p < q_count; ++p) {
      row_out[1 + cnt++] = p;
    }
    row_out[0] = cnt;
  }
}

// Sparse GQA online-softmax attention + output sigmoid gate:
// Grid: (16 Q heads, rows); Block: 128 threads (4 warps split the <= 2051 selected KV indices,
// each thread handles 8 dims of head_dim=256: lane l in 0..31 owns dims 8*l .. 8*l + 7 -> 1 uint4 load!!).
__global__ void __launch_bounds__(128, 4)
k_qsa_sparse_attn(
    const uint16_t* __restrict__ q,          // [rows, 16, 256]
    const uint16_t* __restrict__ in_all,     // [rows, 9856] (gate for head h at 512*h + 256..511)
    const uint16_t* __restrict__ k_cache,    // [max_seq, 2, 256]
    const uint16_t* __restrict__ v_cache,    // [max_seq, 2, 256]
    const int32_t* __restrict__ sel_indices, // [rows, budget + 4]
    uint16_t* __restrict__ attn_out,         // [rows, 4096]
    int budget) {
  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float s_o[4][256];

  const int h = blockIdx.x;     // 0..15
  const int kv_h = h >> 3;      // 0..1 (GQA 8:1)
  const int r = blockIdx.y;
  const int warp = threadIdx.x >> 5;  // 0..3
  const int lane = threadIdx.x & 31;  // 0..31 -> dims 8*lane .. 8*lane+7

  const int32_t* row_sel = sel_indices + (size_t)r * (budget + 4);
  const int n_kv = row_sel[0];

  // Load query slice q[r, h, 8*lane .. +7]
  uint4 qv = __ldg(reinterpret_cast<const uint4*>(q + ((size_t)r * 16 + h) * 256 + lane * 8));
  uint32_t qu[4] = {qv.x, qv.y, qv.z, qv.w};
  float qf[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    // Match eager_attention_forward: query * scaling (1/16 is exact power of two in BF16/FP32!)
    qf[2 * j] = bf16_lo_to_f32(qu[j]) * 0.0625f;
    qf[2 * j + 1] = bf16_hi_to_f32(qu[j]) * 0.0625f;
  }

  float m_i = -FLT_MAX;
  float l_i = 0.0f;
  float o_i[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int idx = warp; idx < n_kv; idx += 4) {
    int kv_pos = row_sel[1 + idx];
    uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_cache + ((size_t)kv_pos * 2 + kv_h) * 256 + lane * 8));
    uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      dot += qf[2 * j] * bf16_lo_to_f32(ku[j]) + qf[2 * j + 1] * bf16_hi_to_f32(ku[j]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    // Match BF16 score rounding in eager_attention_forward before fp32 softmax
    float s = bf16_to_f32(f32_to_bf16(dot));

    float m_new = fmaxf(m_i, s);
    float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
    float p = expf(s - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;

    uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_cache + ((size_t)kv_pos * 2 + kv_h) * 256 + lane * 8));
    uint32_t vu[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      o_i[2 * j] = o_i[2 * j] * alpha + p * bf16_lo_to_f32(vu[j]);
      o_i[2 * j + 1] = o_i[2 * j + 1] * alpha + p * bf16_hi_to_f32(vu[j]);
    }
  }

  if (lane == 0) {
    s_m[warp] = m_i;
    s_l[warp] = l_i;
  }
#pragma unroll
  for (int d = 0; d < 8; ++d) s_o[warp][lane * 8 + d] = o_i[d];
  __syncthreads();

  if (warp == 0) {
    float m_max = -FLT_MAX;
    for (int w = 0; w < 4; ++w) m_max = fmaxf(m_max, s_m[w]);
    float l_sum = 0.0f;
    float w_scale[4];
    for (int w = 0; w < 4; ++w) {
      w_scale[w] = (s_m[w] == -FLT_MAX) ? 0.0f : expf(s_m[w] - m_max);
      l_sum += s_l[w] * w_scale[w];
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    uint4 gv = __ldg(reinterpret_cast<const uint4*>(in_all + (size_t)r * 9856 + h * 512 + 256 + lane * 8));
    uint32_t gu[4] = {gv.x, gv.y, gv.z, gv.w};
    uint32_t out_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float acc0 = 0.f, acc1 = 0.f;
      for (int w = 0; w < 4; ++w) {
        acc0 += s_o[w][lane * 8 + 2 * j] * w_scale[w];
        acc1 += s_o[w][lane * 8 + 2 * j + 1] * w_scale[w];
      }
      float a0 = bf16_to_f32(f32_to_bf16(acc0 * inv_l));
      float a1 = bf16_to_f32(f32_to_bf16(acc1 * inv_l));
      float g0 = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16_lo_to_f32(gu[j])))));
      float g1 = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-bf16_hi_to_f32(gu[j])))));
      out_u[j] = pack_bf16x2(a0 * g0, a1 * g1);
    }
    *reinterpret_cast<uint4*>(attn_out + ((size_t)r * 16 + h) * 256 + lane * 8) =
        make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
  }
}

}  // namespace

void launch_mrope_from_start_pos(
    const int32_t* d_start_pos, int rows, int rotary_dim, float theta,
    uint32_t /*sec0*/, uint32_t sec1, uint32_t sec2,
    uint16_t* cos_out, uint16_t* sin_out, cudaStream_t stream) {
  if (rows == 0) return;
  k_mrope_from_start_pos<<<rows, rotary_dim / 2, 0, stream>>>(
      d_start_pos, rows, rotary_dim, theta, sec1, sec2, cos_out, sin_out);
}

void launch_mrope_3d(
    const int32_t* d_pos_3d, int rows, int rotary_dim, float theta,
    uint32_t /*sec0*/, uint32_t sec1, uint32_t sec2,
    uint16_t* cos_out, uint16_t* sin_out, cudaStream_t stream) {
  if (rows == 0) return;
  k_mrope_3d<<<rows, rotary_dim / 2, 0, stream>>>(
      d_pos_3d, rows, rotary_dim, theta, sec1, sec2, cos_out, sin_out);
}

void run_qsa_attention(
    const uint16_t* x, const uint16_t* cos_bf16, const uint16_t* sin_bf16,
    const int32_t* d_start_pos, int rows, int H, int budget, float eps,
    const uint16_t* w_in_all_tiled, const uint16_t* w_qn, const uint16_t* w_kn,
    const uint16_t* w_iqn, const uint16_t* w_ikn, const uint16_t* w_o_tiled,
    uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
    uint16_t* idx_tail_k, uint16_t* idx_tail_cos, uint16_t* idx_tail_sin,
    uint16_t* out_bf16,
    uint16_t* scratch_in_all, uint16_t* scratch_q, uint16_t* scratch_iq,
    float* scratch_scores, int32_t* scratch_topk, float* /*scratch_attn_partial*/, uint16_t* scratch_attn_out,
    int max_seq_alloc,
    cudaStream_t stream,
    uint16_t* tail_snaps) {
  if (rows == 0) return;
  launch_tiled_linear(x, rows, H, w_in_all_tiled, 9856, scratch_in_all, GemvMode::kBF16, stream);

  dim3 grid_prep(22, rows);
  k_qsa_prep_qkv_iq<<<grid_prep, 256, 0, stream>>>(
      scratch_in_all, cos_bf16, sin_bf16, d_start_pos,
      w_qn, w_kn, w_iqn, scratch_q, scratch_iq, k_cache, v_cache, eps);

  int max_new_blks = (rows / 4) + 2;
  k_qsa_compress_blocks<<<max_new_blks, 128, 0, stream>>>(
      scratch_in_all, cos_bf16, sin_bf16, d_start_pos, w_ikn,
      idx_k_cache, idx_tail_k, idx_tail_cos, idx_tail_sin, rows, eps);
  k_qsa_update_tail<<<1, 128, 0, stream>>>(
      scratch_in_all, cos_bf16, sin_bf16, d_start_pos,
      idx_tail_k, idx_tail_cos, idx_tail_sin, rows, tail_snaps);

  int max_blocks = max_seq_alloc >> 2;
  int score_ctas = std::min((max_blocks + 7) / 8, 64);
  dim3 grid_score(std::max(1, score_ctas), rows);
  k_qsa_score_blocks<<<grid_score, 256, 0, stream>>>(
      scratch_iq, idx_k_cache, d_start_pos, scratch_scores, budget, max_blocks);

  k_qsa_select_topk<<<rows, 256, 0, stream>>>(
      scratch_scores, d_start_pos, scratch_topk, budget, max_blocks);

  dim3 grid_attn(16, rows);
  k_qsa_sparse_attn<<<grid_attn, 128, 0, stream>>>(
      scratch_q, scratch_in_all, k_cache, v_cache, scratch_topk, scratch_attn_out, budget);

  launch_tiled_linear(scratch_attn_out, rows, 4096, w_o_tiled, H, out_bf16, GemvMode::kBF16, stream);
}

}  // namespace q4
