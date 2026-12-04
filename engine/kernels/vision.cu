// GPU Vision Encoder for Qwen4-35B-A3B (Qwen4MoeVisionModel):
// - 3D PatchEmbed [1152, 3*2*16*16 = 1536] + bias
// - Bilinear 48x48 learned pos_embed interpolation (align_corners=True) in 2x2 merge-block order
// - 2D Axial RoPE (theta=10000, head_dim=72 -> spatial_dim=36 -> 18 freqs for H + 18 freqs for W)
// - 27 ViT blocks: LayerNorm(1152) -> QKV -> variable-length bidirectional attention -> Proj -> LayerNorm -> MLP
// - 2x2 Spatial PatchMerger: LayerNorm(1152) -> view(4608) -> FC1(4608, GELU) -> FC2(2048)
#include "kernels/kernels.h"

#include <cfloat>
#include <cmath>
#include <string>
#include <vector>

#include "common/check.h"
#include "weights/loader.h"

namespace q4 {
namespace {

__global__ void __launch_bounds__(256)
k_layernorm_bf16(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                 const uint16_t* __restrict__ b, uint16_t* __restrict__ y,
                 int D, float eps) {
  __shared__ float s_m[8], s_v[8];
  int row = blockIdx.x, tid = threadIdx.x;
  const uint16_t* xr = x + (size_t)row * D;
  uint16_t* yr = y + (size_t)row * D;

  float sum = 0.f;
  for (int i = tid; i < D; i += 256) sum += bf16_to_f32(xr[i]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if ((tid & 31) == 0) s_m[tid >> 5] = sum;
  __syncthreads();
  if (tid < 8) {
    float v = s_m[tid];
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffu, v, off);
    if (tid == 0) s_m[0] = v / float(D);
  }
  __syncthreads();
  float mean = s_m[0];

  float vsq = 0.f;
  for (int i = tid; i < D; i += 256) {
    float d = bf16_to_f32(xr[i]) - mean;
    vsq += d * d;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) vsq += __shfl_xor_sync(0xffffffffu, vsq, off);
  if ((tid & 31) == 0) s_v[tid >> 5] = vsq;
  __syncthreads();
  if (tid < 8) {
    float v = s_v[tid];
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffu, v, off);
    if (tid == 0) s_v[0] = rsqrtf(v / float(D) + eps);
  }
  __syncthreads();
  float inv_std = s_v[0];

  for (int i = tid; i < D; i += 256) {
    float n = (bf16_to_f32(xr[i]) - mean) * inv_std;
    float out = n * bf16_to_f32(w[i]) + bf16_to_f32(b[i]);
    yr[i] = f32_to_bf16(out);
  }
}

__global__ void k_add_pos_interp(
    uint16_t* __restrict__ x,               // [N, D]
    const uint16_t* __restrict__ pos_table, // [G*G, D]
    const int32_t* __restrict__ idx4,       // [N, 4]
    const float* __restrict__ w4,           // [N, 4]
    int N, int D) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * D) return;
  int r = i / D, c = i % D;
  float p = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    p += bf16_to_f32(pos_table[(size_t)idx4[r * 4 + k] * D + c]) * w4[r * 4 + k];
  }
  x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(f32_to_bf16(p)));
}

__global__ void k_bf16_add_inplace(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(src[i]));
}

// Vision bidirectional attention + 2D axial RoPE over variable-length cu_seqlens segments
// qkv: [N, 3, num_heads=16, head_dim=72]
// Grid: (num_heads, N); Block: 128 threads (tid < 72 loads q/k/v)
__global__ void __launch_bounds__(128)
k_vision_rope_and_prep(
    uint16_t* __restrict__ qkv,       // [N, 3 * H_vis]
    const float* __restrict__ cos_f,  // [N, head_dim]
    const float* __restrict__ sin_f,  // [N, head_dim]
    int N, int num_heads, int head_dim) {
  __shared__ float sq[72], sk[72];
  int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
  if (r >= N || tid >= head_dim) return;
  int H_vis = num_heads * head_dim;
  uint16_t* row = qkv + (size_t)r * (3 * H_vis);
  sq[tid] = bf16_to_f32(row[0 * H_vis + h * head_dim + tid]);
  sk[tid] = bf16_to_f32(row[1 * H_vis + h * head_dim + tid]);
  __syncthreads();

  int half = head_dim >> 1;
  float c = cos_f[r * head_dim + tid];
  float s = sin_f[r * head_dim + tid];
  float rq = (tid < half) ? -sq[tid + half] : sq[tid - half];
  float rk = (tid < half) ? -sk[tid + half] : sk[tid - half];
  row[0 * H_vis + h * head_dim + tid] = f32_to_bf16(sq[tid] * c + rq * s);
  row[1 * H_vis + h * head_dim + tid] = f32_to_bf16(sk[tid] * c + rk * s);
}

// Online softmax bidirectional attention per (head, query token r) within its cu_seqlens segment
__global__ void __launch_bounds__(128)
k_vision_bi_attn(
    const uint16_t* __restrict__ qkv,   // [N, 3 * H_vis]
    const int32_t* __restrict__ seg_bounds,  // [N, 2]: (seg_start, seg_end) per token
    uint16_t* __restrict__ attn_out,    // [N, H_vis]
    int N, int num_heads, int head_dim) {
  int h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;  // 1 warp = 32 threads!
  if (r >= N || lane >= 32) return;

  int H_vis = num_heads * head_dim;
  int s0 = seg_bounds[r * 2 + 0], s1 = seg_bounds[r * 2 + 1];
  float scale = rsqrtf(float(head_dim));

  // Each lane holds ceil(72/32) = 3 elements: d = lane, lane+32, lane+64
  float qf[3] = {0.f, 0.f, 0.f};
  const uint16_t* q_row = qkv + (size_t)r * (3 * H_vis) + h * head_dim;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    int d = lane + u * 32;
    if (d < head_dim) qf[u] = bf16_to_f32(q_row[d]) * scale;
  }

  float m_i = -FLT_MAX, l_i = 0.f;
  float o_i[3] = {0.f, 0.f, 0.f};

  for (int j = s0; j < s1; ++j) {
    const uint16_t* kj = qkv + (size_t)j * (3 * H_vis) + H_vis + h * head_dim;
    const uint16_t* vj = qkv + (size_t)j * (3 * H_vis) + 2 * H_vis + h * head_dim;
    float dot = 0.f;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      int d = lane + u * 32;
      if (d < head_dim) dot += qf[u] * bf16_to_f32(kj[d]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    float sc = bf16_to_f32(f32_to_bf16(dot));
    float m_new = fmaxf(m_i, sc);
    float alpha = (m_i == -FLT_MAX) ? 0.f : expf(m_i - m_new);
    float p = expf(sc - m_new);
    l_i = l_i * alpha + p;
    m_i = m_new;
#pragma unroll
    for (int u = 0; u < 3; ++u) {
      int d = lane + u * 32;
      if (d < head_dim) o_i[u] = o_i[u] * alpha + p * bf16_to_f32(vj[d]);
    }
  }

  float inv_l = (l_i > 0.f) ? (1.0f / l_i) : 0.f;
  uint16_t* out_row = attn_out + (size_t)r * H_vis + h * head_dim;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    int d = lane + u * 32;
    if (d < head_dim) out_row[d] = f32_to_bf16(o_i[u] * inv_l);
  }
}

}  // namespace

void run_vision_encoder(
    const Q4Weights& weights,
    const uint16_t* d_patches_bf16,
    const int32_t* h_grid_thw,
    int num_images,
    uint16_t* d_merged_out,
    cudaStream_t stream) {
  const auto& hdr = weights.hdr();
  Q4_CHECK(hdr.has_vision != 0, "Model does not contain vision weights");
  const int D = hdr.vision_hidden;        // 1152
  const int I = hdr.vision_inter;         // 4304
  const int NH = hdr.vision_heads;        // 16
  const int HD = D / NH;                  // 72
  const int merge = hdr.vision_merge_size;  // 2
  const int G_side = static_cast<int>(std::round(std::sqrt(double(hdr.vision_pos_embeds))));  // 48
  const int patch_dim = 3 * 2 * 16 * 16;  // 1536

  // Build host interpolation weights, 2D axial RoPE cos/sin, and segment bounds
  int total_tokens = 0;
  for (int im = 0; im < num_images; ++im) {
    total_tokens += h_grid_thw[im * 3 + 0] * h_grid_thw[im * 3 + 1] * h_grid_thw[im * 3 + 2];
  }
  if (total_tokens == 0) return;

  std::vector<int32_t> h_idx4(total_tokens * 4);
  std::vector<float> h_w4(total_tokens * 4);
  std::vector<float> h_cos(total_tokens * HD), h_sin(total_tokens * HD);
  std::vector<int32_t> h_seg(total_tokens * 2);

  int spatial_dim = HD / 2;  // 36 -> 18 freqs per axis
  int n_freq = spatial_dim / 2;  // 18
  std::vector<float> inv_freq(n_freq);
  for (int f = 0; f < n_freq; ++f) inv_freq[f] = std::pow(10000.0f, -float(2 * f) / float(spatial_dim));

  int cur = 0;
  for (int im = 0; im < num_images; ++im) {
    int T = h_grid_thw[im * 3 + 0];
    int H = h_grid_thw[im * 3 + 1];
    int W = h_grid_thw[im * 3 + 2];
    for (int t = 0; t < T; ++t) {
      int seg_s = cur, seg_e = cur + H * W;
      // Block-major over merge x merge spatial blocks (matching get_vision_position_ids)
      for (int bh = 0; bh < H / merge; ++bh) {
        for (int bw = 0; bw < W / merge; ++bw) {
          for (int mh = 0; mh < merge; ++mh) {
            for (int mw = 0; mw < merge; ++mw) {
              int hp = bh * merge + mh;
              int wp = bw * merge + mw;
              float fy = (H > 1) ? (float(hp) * float(G_side - 1) / float(H - 1)) : 0.f;
              float fx = (W > 1) ? (float(wp) * float(G_side - 1) / float(W - 1)) : 0.f;
              int y0 = int(std::floor(fy)), x0 = int(std::floor(fx));
              int y1 = std::min(y0 + 1, G_side - 1), x1 = std::min(x0 + 1, G_side - 1);
              float dy = fy - float(y0), dx = fx - float(x0);
              h_idx4[cur * 4 + 0] = y0 * G_side + x0; h_w4[cur * 4 + 0] = (1.f - dy) * (1.f - dx);
              h_idx4[cur * 4 + 1] = y0 * G_side + x1; h_w4[cur * 4 + 1] = (1.f - dy) * dx;
              h_idx4[cur * 4 + 2] = y1 * G_side + x0; h_w4[cur * 4 + 2] = dy * (1.f - dx);
              h_idx4[cur * 4 + 3] = y1 * G_side + x1; h_w4[cur * 4 + 3] = dy * dx;

              // Axial RoPE: [h_freqs(18), w_freqs(18)] repeated twice -> [72]
              for (int f = 0; f < n_freq; ++f) {
                float ah = float(hp) * inv_freq[f], aw = float(wp) * inv_freq[f];
                h_cos[cur * HD + f] = h_cos[cur * HD + 2 * n_freq + f] = std::cos(ah);
                h_sin[cur * HD + f] = h_sin[cur * HD + 2 * n_freq + f] = std::sin(ah);
                h_cos[cur * HD + n_freq + f] = h_cos[cur * HD + 3 * n_freq + f] = std::cos(aw);
                h_sin[cur * HD + n_freq + f] = h_sin[cur * HD + 3 * n_freq + f] = std::sin(aw);
              }
              h_seg[cur * 2 + 0] = seg_s;
              h_seg[cur * 2 + 1] = seg_e;
              cur++;
            }
          }
        }
      }
    }
  }

  // Temporary device workspace for vision pass (freed right after encoding image)
  int32_t *d_idx4 = nullptr, *d_seg = nullptr;
  float *d_w4 = nullptr, *d_cos = nullptr, *d_sin = nullptr;
  uint16_t *d_h = nullptr, *d_norm = nullptr, *d_qkv = nullptr, *d_aout = nullptr, *d_tmp = nullptr, *d_mlp = nullptr;
  Q4_CUDA(cudaMalloc(&d_idx4, h_idx4.size() * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&d_w4, h_w4.size() * sizeof(float)));
  Q4_CUDA(cudaMalloc(&d_cos, h_cos.size() * sizeof(float)));
  Q4_CUDA(cudaMalloc(&d_sin, h_sin.size() * sizeof(float)));
  Q4_CUDA(cudaMalloc(&d_seg, h_seg.size() * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&d_h, (size_t)total_tokens * D * 2));
  Q4_CUDA(cudaMalloc(&d_norm, (size_t)total_tokens * D * 2));
  Q4_CUDA(cudaMalloc(&d_qkv, (size_t)total_tokens * 3 * D * 2));
  Q4_CUDA(cudaMalloc(&d_aout, (size_t)total_tokens * D * 2));
  Q4_CUDA(cudaMalloc(&d_tmp, (size_t)total_tokens * D * 2));
  Q4_CUDA(cudaMalloc(&d_mlp, (size_t)total_tokens * std::max(I, D * merge * merge) * 2));

  Q4_CUDA(cudaMemcpyAsync(d_idx4, h_idx4.data(), h_idx4.size() * 4, cudaMemcpyHostToDevice, stream));
  Q4_CUDA(cudaMemcpyAsync(d_w4, h_w4.data(), h_w4.size() * 4, cudaMemcpyHostToDevice, stream));
  Q4_CUDA(cudaMemcpyAsync(d_cos, h_cos.data(), h_cos.size() * 4, cudaMemcpyHostToDevice, stream));
  Q4_CUDA(cudaMemcpyAsync(d_sin, h_sin.data(), h_sin.size() * 4, cudaMemcpyHostToDevice, stream));
  Q4_CUDA(cudaMemcpyAsync(d_seg, h_seg.data(), h_seg.size() * 4, cudaMemcpyHostToDevice, stream));

  // 1. PatchEmbed (Conv3d kernel=stride is identical to Linear[1152, 1536] + bias!)
  launch_raw_linear_bf16(d_patches_bf16, total_tokens, patch_dim,
                         weights.bf16("visual.patch_embed.proj.weight"),
                         weights.bf16("visual.patch_embed.proj.bias"),
                         D, d_h, 0, stream);

  // 2. Add interpolated learned pos_embed
  int n_hd = total_tokens * D;
  k_add_pos_interp<<<(n_hd + 255) / 256, 256, 0, stream>>>(
      d_h, weights.bf16("visual.pos_embed.weight"), d_idx4, d_w4, total_tokens, D);

  // 3. 27 ViT blocks
  for (uint32_t blk = 0; blk < hdr.vision_depth; ++blk) {
    std::string bp = "visual.blocks." + std::to_string(blk);
    k_layernorm_bf16<<<total_tokens, 256, 0, stream>>>(
        d_h, weights.bf16(bp + ".norm1.weight"), weights.bf16(bp + ".norm1.bias"), d_norm, D, 1e-6f);
    launch_raw_linear_bf16(d_norm, total_tokens, D,
                           weights.bf16(bp + ".attn.qkv.weight"), weights.bf16(bp + ".attn.qkv.bias"),
                           3 * D, d_qkv, 0, stream);
    dim3 g_vis(NH, total_tokens);
    k_vision_rope_and_prep<<<g_vis, 128, 0, stream>>>(d_qkv, d_cos, d_sin, total_tokens, NH, HD);
    k_vision_bi_attn<<<g_vis, 32, 0, stream>>>(d_qkv, d_seg, d_aout, total_tokens, NH, HD);
    launch_raw_linear_bf16(d_aout, total_tokens, D,
                           weights.bf16(bp + ".attn.proj.weight"), weights.bf16(bp + ".attn.proj.bias"),
                           D, d_tmp, 0, stream);
    k_bf16_add_inplace<<<(n_hd + 255) / 256, 256, 0, stream>>>(d_h, d_tmp, n_hd);

    k_layernorm_bf16<<<total_tokens, 256, 0, stream>>>(
        d_h, weights.bf16(bp + ".norm2.weight"), weights.bf16(bp + ".norm2.bias"), d_norm, D, 1e-6f);
    launch_raw_linear_bf16(d_norm, total_tokens, D,
                           weights.bf16(bp + ".mlp.linear_fc1.weight"), weights.bf16(bp + ".mlp.linear_fc1.bias"),
                           I, d_mlp, /*gelu_pytorch_tanh=*/1, stream);
    launch_raw_linear_bf16(d_mlp, total_tokens, I,
                           weights.bf16(bp + ".mlp.linear_fc2.weight"), weights.bf16(bp + ".mlp.linear_fc2.bias"),
                           D, d_tmp, 0, stream);
    k_bf16_add_inplace<<<(n_hd + 255) / 256, 256, 0, stream>>>(d_h, d_tmp, n_hd);
  }

  // 4. PatchMerger: LayerNorm(1152) -> view(total_tokens / 4, 4608) -> fc1(4608, GELU erf) -> fc2(2048)
  k_layernorm_bf16<<<total_tokens, 256, 0, stream>>>(
      d_h, weights.bf16("visual.merger.norm.weight"), weights.bf16("visual.merger.norm.bias"), d_norm, D, 1e-6f);
  int merged_tokens = total_tokens / (merge * merge);
  int merge_dim = D * merge * merge;  // 4608
  launch_raw_linear_bf16(d_norm, merged_tokens, merge_dim,
                         weights.bf16("visual.merger.linear_fc1.weight"),
                         weights.bf16("visual.merger.linear_fc1.bias"),
                         merge_dim, d_mlp, /*gelu_erf=*/2, stream);
  launch_raw_linear_bf16(d_mlp, merged_tokens, merge_dim,
                         weights.bf16("visual.merger.linear_fc2.weight"),
                         weights.bf16("visual.merger.linear_fc2.bias"),
                         hdr.hidden_size, d_merged_out, 0, stream);

  Q4_CUDA(cudaStreamSynchronize(stream));
  cudaFree(d_idx4); cudaFree(d_w4); cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_seg);
  cudaFree(d_h); cudaFree(d_norm); cudaFree(d_qkv); cudaFree(d_aout); cudaFree(d_tmp); cudaFree(d_mlp);
}

}  // namespace q4
