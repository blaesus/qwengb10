// Embeddings, Gemma-style (1 + w) RMSNorm, HyperConnections (hc_count=4), PLE (layer_idx=1), and MTP fusion.
#include "kernels/kernels.h"

#include <cmath>

#include "common/check.h"

namespace q4 {
namespace {

__global__ void k_embed_lookup(
    const int32_t* __restrict__ tokens, int rows, int H,
    const uint16_t* __restrict__ table, uint16_t* __restrict__ out) {
  int r = blockIdx.x;
  if (r >= rows) return;
  int32_t tok = tokens[r];
  const uint4* src = reinterpret_cast<const uint4*>(table + (size_t)tok * H);
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)r * H);
  int vecs = H >> 3;
  for (int i = threadIdx.x; i < vecs; i += blockDim.x) dst[i] = src[i];
}

__global__ void k_hc_repeat(
    const uint16_t* __restrict__ embeds, int rows, int H, int hc_count,
    uint16_t* __restrict__ hc_out) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const uint4* src = reinterpret_cast<const uint4*>(embeds + (size_t)r * H);
  int vecs = H >> 3;
  for (int b = 0; b < hc_count; ++b) {
    uint4* dst = reinterpret_cast<uint4*>(hc_out + ((size_t)r * hc_count + b) * H);
    for (int i = threadIdx.x; i < vecs; i += blockDim.x) dst[i] = src[i];
  }
}

// One CTA (256 threads) per group instance (row, group_idx): computes (x * rsqrt(mean(x^2) + eps)) * (1 + w)
__global__ void __launch_bounds__(256)
k_rms_norm_1p(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
              uint16_t* __restrict__ y, int D, int group_size, float eps) {
  __shared__ float s_sum[8];
  const int row = blockIdx.y;
  const int grp = blockIdx.x;
  const int base_col = grp * group_size;
  const uint16_t* xr = x + (size_t)row * D + base_col;
  const uint16_t* wg = w + base_col;
  uint16_t* yr = y + (size_t)row * D + base_col;

  float sq = 0.0f;
  int vecs = group_size >> 3;
  for (int i = threadIdx.x; i < vecs; i += 256) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + i * 8));
    uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float a = bf16_lo_to_f32(u[j]), b = bf16_hi_to_f32(u[j]);
      sq += a * a + b * b;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = sq;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < 8) ? s_sum[threadIdx.x] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_sum[0] = rsqrtf(v / float(group_size) + eps);
  }
  __syncthreads();
  const float inv_rms = s_sum[0];

  for (int i = threadIdx.x; i < vecs; i += 256) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + i * 8));
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(wg + i * 8));
    uint32_t u[4] = {v.x, v.y, v.z, v.w};
    uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t out_u[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float x0 = bf16_lo_to_f32(u[j]) * inv_rms * (1.0f + bf16_lo_to_f32(wu[j]));
      float x1 = bf16_hi_to_f32(u[j]) * inv_rms * (1.0f + bf16_hi_to_f32(wu[j]));
      out_u[j] = pack_bf16x2(x0, x1);
    }
    *reinterpret_cast<uint4*>(yr + i * 8) = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
  }
}

__global__ void k_hc_scale_silu(uint16_t* __restrict__ u, int n_elem, float inv_hc) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_elem) return;
  float x = bf16_to_f32(u[idx]) * inv_hc;
  x = bf16_to_f32(f32_to_bf16(x));
  float s = x / (1.0f + expf(-x));
  u[idx] = f32_to_bf16(s);
}

// Mixes 4 branches: mixed_out[r, c] = mean_{b=0..3}(bf16(sigmoid(up[r, b, c])) * h_norm[r, b, c])
__global__ void k_hc_mix_branches(
    const uint16_t* __restrict__ up_logits,
    const uint16_t* __restrict__ h_norm,
    uint16_t* __restrict__ mixed_out,
    int rows, int H, int hc_count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * H;
  if (idx >= total) return;
  int r = idx / H, c = idx % H;
  float sum = 0.0f;
  const float inv_hc = 1.0f / float(hc_count);
  for (int b = 0; b < hc_count; ++b) {
    size_t off = ((size_t)r * hc_count + b) * H + c;
    float ul = bf16_to_f32(up_logits[off]);
    float mw = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-ul))));
    float hn = bf16_to_f32(h_norm[off]);
    // PyTorch BF16 mean: (mix_w * h_norm).mean(dim=-2) accumulates in BF16/FP32 -> match BF16 pairwise
    sum += bf16_to_f32(f32_to_bf16(mw * hn));
  }
  mixed_out[idx] = f32_to_bf16(sum * inv_hc);
}

__global__ void k_hc_finalize_inj(float* __restrict__ inj, int n_elem, float inv_hc) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_elem) return;
  float x = bf16_to_f32(f32_to_bf16(inj[i] * inv_hc));
  float s = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-x))));
  inj[i] = bf16_to_f32(f32_to_bf16(2.0f * s));
}

__global__ void k_hc_inject_add(
    const uint16_t* __restrict__ hc_base,
    const uint16_t* __restrict__ sub_out,
    const float* __restrict__ inj_w,
    uint16_t* __restrict__ hc_out,
    int rows, int H, int hc_count) {
  int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
  int vecs_per_branch = H >> 3;
  int total_vecs = rows * hc_count * vecs_per_branch;
  if (vec_idx >= total_vecs) return;
  int rem = vec_idx / vecs_per_branch;
  int v_i = vec_idx % vecs_per_branch;
  int r = rem / hc_count;
  int b = rem % hc_count;
  float w = inj_w[r * hc_count + b];
  uint4 base4 = __ldg(reinterpret_cast<const uint4*>(hc_base + ((size_t)r * hc_count + b) * H + v_i * 8));
  uint4 sub4 = __ldg(reinterpret_cast<const uint4*>(sub_out + (size_t)r * H + v_i * 8));
  uint32_t bu[4] = {base4.x, base4.y, base4.z, base4.w};
  uint32_t su[4] = {sub4.x, sub4.y, sub4.z, sub4.w};
  uint32_t ou[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float p0 = bf16_to_f32(f32_to_bf16(bf16_lo_to_f32(su[j]) * w));
    float p1 = bf16_to_f32(f32_to_bf16(bf16_hi_to_f32(su[j]) * w));
    ou[j] = pack_bf16x2(bf16_lo_to_f32(bu[j]) + p0, bf16_hi_to_f32(bu[j]) + p1);
  }
  *reinterpret_cast<uint4*>(hc_out + ((size_t)r * hc_count + b) * H + v_i * 8) =
      make_uint4(ou[0], ou[1], ou[2], ou[3]);
}

// ---- PLE Gating, Norm, and Dilated Short Conv (dilation=3, kernel=4, state_len=9) ---------------
// One CTA (256 threads) per (row, branch b in 0..3)
__global__ void __launch_bounds__(256)
k_ple_gate_and_norm_conv(
    const uint16_t* __restrict__ kv_proj_out,  // [rows, 5*H]: [0..4H) key, [4H..5H) value
    const uint16_t* __restrict__ hc_in,        // [rows, 4*H]
    const uint16_t* __restrict__ w_nk,         // [4*H]
    const uint16_t* __restrict__ w_nq,         // [4*H]
    const uint16_t* __restrict__ w_nc,         // [4*H]
    uint16_t* __restrict__ gv_out,             // [rows, 4*H]
    uint16_t* __restrict__ gvn_out,            // [rows, 4*H]
    int H, int hc_count, float eps) {
  __shared__ float s_a[8], s_b[8];
  __shared__ float s_irms_k, s_irms_q, s_sig, s_irms_gv;
  const int r = blockIdx.y;
  const int b = blockIdx.x;  // 0..3
  const size_t stride_kv = (size_t)(hc_count + 1) * H;
  const uint16_t* k_raw = kv_proj_out + (size_t)r * stride_kv + b * H;
  const uint16_t* v_raw = kv_proj_out + (size_t)r * stride_kv + hc_count * H;
  const uint16_t* q_raw = hc_in + ((size_t)r * hc_count + b) * H;
  const uint16_t* wnk = w_nk + b * H;
  const uint16_t* wnq = w_nq + b * H;
  const uint16_t* wnc = w_nc + b * H;

  // 1. Compute RMS of k_raw and q_raw simultaneously
  float sq_k = 0.0f, sq_q = 0.0f;
  int vecs = H >> 3;
  for (int i = threadIdx.x; i < vecs; i += 256) {
    uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_raw + i * 8));
    uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_raw + i * 8));
    uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
    uint32_t qu[4] = {qv.x, qv.y, qv.z, qv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float k0 = bf16_lo_to_f32(ku[j]), k1 = bf16_hi_to_f32(ku[j]);
      float q0 = bf16_lo_to_f32(qu[j]), q1 = bf16_hi_to_f32(qu[j]);
      sq_k += k0 * k0 + k1 * k1;
      sq_q += q0 * q0 + q1 * q1;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq_k += __shfl_xor_sync(0xffffffffu, sq_k, off);
    sq_q += __shfl_xor_sync(0xffffffffu, sq_q, off);
  }
  if ((threadIdx.x & 31) == 0) {
    s_a[threadIdx.x >> 5] = sq_k;
    s_b[threadIdx.x >> 5] = sq_q;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float vk = threadIdx.x < 8 ? s_a[threadIdx.x] : 0.0f;
    float vq = threadIdx.x < 8 ? s_b[threadIdx.x] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      vk += __shfl_xor_sync(0xffffffffu, vk, off);
      vq += __shfl_xor_sync(0xffffffffu, vq, off);
    }
    if (threadIdx.x == 0) {
      s_irms_k = rsqrtf(vk / float(H) + eps);
      s_irms_q = rsqrtf(vq / float(H) + eps);
    }
  }
  __syncthreads();
  const float irms_k = s_irms_k, irms_q = s_irms_q;

  // 2. Dot product of norm_key(k) and norm_query(q)
  float dot = 0.0f;
  for (int i = threadIdx.x; i < vecs; i += 256) {
    uint4 kv = __ldg(reinterpret_cast<const uint4*>(k_raw + i * 8));
    uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_raw + i * 8));
    uint4 nk = __ldg(reinterpret_cast<const uint4*>(wnk + i * 8));
    uint4 nq = __ldg(reinterpret_cast<const uint4*>(wnq + i * 8));
    uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w}, qu[4] = {qv.x, qv.y, qv.z, qv.w};
    uint32_t nku[4] = {nk.x, nk.y, nk.z, nk.w}, nqu[4] = {nq.x, nq.y, nq.z, nq.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float kn0 = bf16_to_f32(f32_to_bf16(bf16_lo_to_f32(ku[j]) * irms_k * (1.0f + bf16_lo_to_f32(nku[j]))));
      float kn1 = bf16_to_f32(f32_to_bf16(bf16_hi_to_f32(ku[j]) * irms_k * (1.0f + bf16_hi_to_f32(nku[j]))));
      float qn0 = bf16_to_f32(f32_to_bf16(bf16_lo_to_f32(qu[j]) * irms_q * (1.0f + bf16_lo_to_f32(nqu[j]))));
      float qn1 = bf16_to_f32(f32_to_bf16(bf16_hi_to_f32(qu[j]) * irms_q * (1.0f + bf16_hi_to_f32(nqu[j]))));
      dot += bf16_to_f32(f32_to_bf16(kn0 * qn0)) + bf16_to_f32(f32_to_bf16(kn1 * qn1));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    dot += __shfl_xor_sync(0xffffffffu, dot, off);
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) {
    s_a[threadIdx.x >> 5] = dot;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float vd = threadIdx.x < 8 ? s_a[threadIdx.x] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      vd += __shfl_xor_sync(0xffffffffu, vd, off);
    }
    if (threadIdx.x == 0) {
      float g = bf16_to_f32(f32_to_bf16(vd * rsqrtf(float(H))));
      float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
      float g_ss = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sgn;
      s_sig = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-g_ss))));
    }
  }
  __syncthreads();
  const float sig = s_sig;

  // 3. Materialize gv = bf16(sig * v) and compute its exact RMS for norm_conv
  uint16_t* gvr = gv_out + ((size_t)r * hc_count + b) * H;
  uint16_t* gvnr = gvn_out + ((size_t)r * hc_count + b) * H;
  float sq_gv = 0.0f;
  for (int i = threadIdx.x; i < vecs; i += 256) {
    uint4 vv = __ldg(reinterpret_cast<const uint4*>(v_raw + i * 8));
    uint32_t vu[4] = {vv.x, vv.y, vv.z, vv.w};
    uint32_t gvu[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float g0 = bf16_to_f32(f32_to_bf16(sig * bf16_lo_to_f32(vu[j])));
      float g1 = bf16_to_f32(f32_to_bf16(sig * bf16_hi_to_f32(vu[j])));
      sq_gv += g0 * g0 + g1 * g1;
      gvu[j] = pack_bf16x2(g0, g1);
    }
    *reinterpret_cast<uint4*>(gvr + i * 8) = make_uint4(gvu[0], gvu[1], gvu[2], gvu[3]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq_gv += __shfl_xor_sync(0xffffffffu, sq_gv, off);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) s_b[threadIdx.x >> 5] = sq_gv;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < 8 ? s_b[threadIdx.x] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_irms_gv = rsqrtf(v / float(H) + eps);
  }
  __syncthreads();
  const float irms_gv = s_irms_gv;

  for (int i = threadIdx.x; i < vecs; i += 256) {
    uint4 gvv = *reinterpret_cast<const uint4*>(gvr + i * 8);
    uint4 ncv = __ldg(reinterpret_cast<const uint4*>(wnc + i * 8));
    uint32_t gu[4] = {gvv.x, gvv.y, gvv.z, gvv.w};
    uint32_t nu[4] = {ncv.x, ncv.y, ncv.z, ncv.w};
    uint32_t ou[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float y0 = bf16_lo_to_f32(gu[j]) * irms_gv * (1.0f + bf16_lo_to_f32(nu[j]));
      float y1 = bf16_hi_to_f32(gu[j]) * irms_gv * (1.0f + bf16_hi_to_f32(nu[j]));
      ou[j] = pack_bf16x2(y0, y1);
    }
    *reinterpret_cast<uint4*>(gvnr + i * 8) = make_uint4(ou[0], ou[1], ou[2], ou[3]);
  }
}

// Each thread owns one channel c in 0..4*H-1 across `rows`, updating `ple_conv_state[9, 4*H]` at the end!
__global__ void k_ple_dilated_conv_add(
    uint16_t* __restrict__ hc_inout,
    const uint16_t* __restrict__ gv,
    const uint16_t* __restrict__ gvn,
    uint16_t* __restrict__ state_9,  // [9, C]
    const uint16_t* __restrict__ w_conv,  // [C, 4]
    int rows, int C,
    uint16_t* __restrict__ ple_conv_snaps) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float w0 = bf16_to_f32(w_conv[c * 4 + 0]);
  float w1 = bf16_to_f32(w_conv[c * 4 + 1]);
  float w2 = bf16_to_f32(w_conv[c * 4 + 2]);
  float w3 = bf16_to_f32(w_conv[c * 4 + 3]);

  auto get_x = [&](int t) -> float {
    if (t >= 0) return bf16_to_f32(gvn[(size_t)t * C + c]);
    return bf16_to_f32(state_9[(9 + t) * C + c]);
  };

  for (int t = 0; t < rows; ++t) {
    float acc = w0 * get_x(t - 9) + w1 * get_x(t - 6) + w2 * get_x(t - 3) + w3 * get_x(t);
    float cb = bf16_to_f32(f32_to_bf16(acc));
    float sc = bf16_to_f32(f32_to_bf16(cb / (1.0f + expf(-cb))));
    float out = bf16_to_f32(hc_inout[(size_t)t * C + c]) + bf16_to_f32(gv[(size_t)t * C + c]) + sc;
    hc_inout[(size_t)t * C + c] = f32_to_bf16(out);
    if (ple_conv_snaps != nullptr) {
      uint16_t* snap_t = ple_conv_snaps + (size_t)t * 9 * C;
      for (int s = 0; s < 9; ++s) snap_t[s * C + c] = f32_to_bf16(get_x(t + 1 - 9 + s));
    }
  }

  // Update state_9 with last 9 positions of [state_9, gvn[0..rows-1]]
  float next_s[9];
#pragma unroll
  for (int s = 0; s < 9; ++s) next_s[s] = get_x(rows - 9 + s);
#pragma unroll
  for (int s = 0; s < 9; ++s) state_9[s * C + c] = f32_to_bf16(next_s[s]);
}

__global__ void k_mtp_add_broadcast(
    const uint16_t* __restrict__ e_proj,  // [rows, H]
    const uint16_t* __restrict__ h_proj,  // [rows, hc_count, H]
    uint16_t* __restrict__ out,           // [rows, hc_count, H]
    int rows, int H, int hc_count) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = rows * hc_count * H;
  if (idx >= total) return;
  int c = idx % H;
  int r = idx / (hc_count * H);
  out[idx] = f32_to_bf16(bf16_to_f32(e_proj[(size_t)r * H + c]) + bf16_to_f32(h_proj[idx]));
}

}  // namespace

void launch_embed_lookup(
    const int32_t* d_tokens, int rows, int H,
    const uint16_t* embed_table, uint16_t* out_bf16, cudaStream_t stream) {
  if (rows == 0) return;
  k_embed_lookup<<<rows, 128, 0, stream>>>(d_tokens, rows, H, embed_table, out_bf16);
}

void launch_hc_repeat(
    const uint16_t* embeds_bf16, int rows, int H, int hc_count,
    uint16_t* hc_out_bf16, cudaStream_t stream) {
  if (rows == 0) return;
  k_hc_repeat<<<rows, 128, 0, stream>>>(embeds_bf16, rows, H, hc_count, hc_out_bf16);
}

void launch_rms_norm_1p(
    const uint16_t* x, const uint16_t* w, uint16_t* y,
    int rows, int D, int group_size, float eps, cudaStream_t stream) {
  if (rows == 0) return;
  dim3 grid(D / group_size, rows);
  k_rms_norm_1p<<<grid, 256, 0, stream>>>(x, w, y, D, group_size, eps);
}

void run_hyper_connection(
    const uint16_t* hc_in, int rows, int H, int hc_count, int lowrank, float eps,
    const uint16_t* w_norm, const uint16_t* w_down_tiled, const uint16_t* w_up_tiled, const uint16_t* w_inj_raw,
    uint16_t* mixed_out, float* inj_weights_f32,
    uint16_t* scratch_norm, uint16_t* scratch_low, uint16_t* scratch_up,
    cudaStream_t stream) {
  if (rows == 0) return;
  int hc_dim = hc_count * H;
  launch_rms_norm_1p(hc_in, w_norm, scratch_norm, rows, hc_dim, H, eps, stream);
  launch_tiled_linear(scratch_norm, rows, hc_dim, w_down_tiled, lowrank, scratch_low, GemvMode::kBF16, stream);
  int n_low = rows * lowrank;
  k_hc_scale_silu<<<(n_low + 255) / 256, 256, 0, stream>>>(scratch_low, n_low, 1.0f / float(hc_count));
  launch_tiled_linear(scratch_low, rows, lowrank, w_up_tiled, hc_dim, scratch_up, GemvMode::kBF16, stream);
  int n_mix = rows * H;
  k_hc_mix_branches<<<(n_mix + 255) / 256, 256, 0, stream>>>(scratch_up, scratch_norm, mixed_out, rows, H, hc_count);
  if (w_inj_raw != nullptr && inj_weights_f32 != nullptr) {
    launch_raw_linear_f32_out(scratch_norm, rows, hc_dim, w_inj_raw, hc_count, inj_weights_f32, stream);
    int n_inj = rows * hc_count;
    k_hc_finalize_inj<<<(n_inj + 127) / 128, 128, 0, stream>>>(inj_weights_f32, n_inj, 1.0f / float(hc_count));
  }
}

void launch_hc_inject_add(
    const uint16_t* hc_base, const uint16_t* sub_out, const float* inj_weights_f32,
    uint16_t* hc_out, int rows, int H, int hc_count, cudaStream_t stream) {
  if (rows == 0) return;
  int total_vecs = rows * hc_count * (H >> 3);
  k_hc_inject_add<<<(total_vecs + 255) / 256, 256, 0, stream>>>(
      hc_base, sub_out, inj_weights_f32, hc_out, rows, H, hc_count);
}

void run_ple_layer(
    uint16_t* hc_inout, const uint16_t* ple_emb, uint16_t* ple_conv_state,
    int rows, int H, int hc_count, int ple_dim, float eps,
    const uint16_t* w_kv_tiled, const uint16_t* w_nk, const uint16_t* w_nq,
    const uint16_t* w_nc, const uint16_t* w_conv,
    uint16_t* scratch_kv, uint16_t* scratch_gv, uint16_t* scratch_gvn,
    cudaStream_t stream,
    uint16_t* ple_conv_snaps) {
  if (rows == 0) return;
  launch_tiled_linear(ple_emb, rows, ple_dim, w_kv_tiled, (hc_count + 1) * H, scratch_kv, GemvMode::kBF16, stream);
  dim3 grid_g(hc_count, rows);
  k_ple_gate_and_norm_conv<<<grid_g, 256, 0, stream>>>(
      scratch_kv, hc_inout, w_nk, w_nq, w_nc, scratch_gv, scratch_gvn, H, hc_count, eps);
  int C = hc_count * H;
  k_ple_dilated_conv_add<<<(C + 255) / 256, 256, 0, stream>>>(
      hc_inout, scratch_gv, scratch_gvn, ple_conv_state, w_conv, rows, C, ple_conv_snaps);
}

void run_mtp_input_fusion(
    const uint16_t* embeds, const uint16_t* hc_prev,
    int rows, int H, int hc_count, float eps,
    const uint16_t* w_norm_e, const uint16_t* w_norm_h,
    const uint16_t* w_fc_e_tiled, const uint16_t* w_fc_h_tiled,
    uint16_t* hc_mtp_out,
    uint16_t* scratch_a, uint16_t* scratch_b,
    cudaStream_t stream) {
  if (rows == 0) return;
  int hc_dim = hc_count * H;
  // pre_fc_norm_embedding has group_size = H; pre_fc_norm_hidden has group_size = 4*H (full vector)!
  launch_rms_norm_1p(embeds, w_norm_e, scratch_a, rows, H, H, eps, stream);
  launch_tiled_linear(scratch_a, rows, H, w_fc_e_tiled, H, scratch_b, GemvMode::kBF16, stream);
  launch_rms_norm_1p(hc_prev, w_norm_h, scratch_a, rows, hc_dim, hc_dim, eps, stream);
  launch_tiled_linear(scratch_a, rows * hc_count, H, w_fc_h_tiled, H, hc_mtp_out, GemvMode::kBF16, stream);
  int total = rows * hc_dim;
  k_mtp_add_broadcast<<<(total + 255) / 256, 256, 0, stream>>>(
      scratch_b, hc_mtp_out, hc_mtp_out, rows, H, hc_count);
}

}  // namespace q4
