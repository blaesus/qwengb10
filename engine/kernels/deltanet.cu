// Gated DeltaNet (30 layers in Qwen4-35B-A3B):
// Causal conv1d (kernel=4, SiLU), exact fp32 L2-normalized QK, register-resident 128x128 fp32 state scan
// across 128 CTAs (32 heads x 4 v-tiles), and gated RMSNorm (sigmoid gate).
#include "kernels/kernels.h"

#include <cmath>

#include "common/check.h"

namespace q4 {
namespace {

// Each thread owns one channel c in 0..8191 across `rows`, updating `conv_state[3, 8192]` BF16 at the end.
__global__ void k_deltanet_conv1d(
    const uint16_t* __restrict__ in_all,  // [rows, 12352]
    const uint16_t* __restrict__ w_conv,  // [8192, 4]
    uint16_t* __restrict__ conv_state,    // [3, 8192]
    uint16_t* __restrict__ qkv_out,       // [rows, 8192]
    int rows,
    uint16_t* __restrict__ conv_snaps) {
  constexpr int C = 8192;
  constexpr int IN_STRIDE = 12352;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;

  float w0 = bf16_to_f32(w_conv[c * 4 + 0]);
  float w1 = bf16_to_f32(w_conv[c * 4 + 1]);
  float w2 = bf16_to_f32(w_conv[c * 4 + 2]);
  float w3 = bf16_to_f32(w_conv[c * 4 + 3]);

  float s0 = bf16_to_f32(conv_state[0 * C + c]);
  float s1 = bf16_to_f32(conv_state[1 * C + c]);
  float s2 = bf16_to_f32(conv_state[2 * C + c]);

  for (int t = 0; t < rows; ++t) {
    float x = bf16_to_f32(in_all[(size_t)t * IN_STRIDE + c]);
    float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    float cb = bf16_to_f32(f32_to_bf16(acc));
    float y = cb / (1.0f + expf(-cb));
    qkv_out[(size_t)t * C + c] = f32_to_bf16(y);
    s0 = s1;
    s1 = s2;
    s2 = x;
    if (conv_snaps != nullptr) {
      uint16_t* st = conv_snaps + (size_t)t * 3 * C;
      st[0 * C + c] = f32_to_bf16(s0);
      st[1 * C + c] = f32_to_bf16(s1);
      st[2 * C + c] = f32_to_bf16(s2);
    }
  }
  conv_state[0 * C + c] = f32_to_bf16(s0);
  conv_state[1 * C + c] = f32_to_bf16(s1);
  conv_state[2 * C + c] = f32_to_bf16(s2);
}

// Compute beta [rows, 32] and g [rows, 32] in FP32
__global__ void k_deltanet_bg(
    const uint16_t* __restrict__ in_all,  // [rows, 12352]
    const uint16_t* __restrict__ dt_bias,
    const uint16_t* __restrict__ A_log,
    float* __restrict__ beta_out,         // [rows, 32]
    float* __restrict__ g_out,            // [rows, 32]
    int rows) {
  constexpr int IN_STRIDE = 12352;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * 32) return;
  int r = idx >> 5, h = idx & 31;
  const uint16_t* row_ptr = in_all + (size_t)r * IN_STRIDE;
  float b = bf16_to_f32(row_ptr[12288 + h]);
  float a = bf16_to_f32(row_ptr[12320 + h]);
  // Match PyTorch: beta = b.sigmoid() (in BF16) -> .float()
  float sig_b = bf16_to_f32(f32_to_bf16(1.0f / (1.0f + expf(-b))));
  beta_out[idx] = sig_b;

  float x = a + bf16_to_f32(dt_bias[h]);
  float sp = (x > 20.0f) ? x : log1pf(expf(x));
  float A = expf(bf16_to_f32(A_log[h]));
  g_out[idx] = -A * sp;
}

// Register-resident 128x128 FP32 state update + output projection:
// Grid: (4, 32) -> 128 CTAs; Block: 128 threads (lane = v_sub in 0..31, k_grp = warp in 0..3)
__global__ void __launch_bounds__(128, 4)
k_deltanet_recurrent(
    const uint16_t* __restrict__ qkv,   // [rows, 8192]: q[0..2048), k[2048..4096), v[4096..8192)
    const float* __restrict__ beta_buf, // [rows, 32]
    const float* __restrict__ g_buf,    // [rows, 32]
    float* __restrict__ ssm_state,      // [32, 128, 128]
    uint16_t* __restrict__ v_out,       // [rows, 4096]
    int rows,
    float* __restrict__ ssm_snaps) {
  __shared__ float sq[128];
  __shared__ float sk[128];
  __shared__ float s_norm[4];
  __shared__ float s_q2[4], s_k2[4];
  __shared__ float s_red_kv[4][32];
  __shared__ float s_red_o[4][32];

  const int vt = blockIdx.x;    // 0..3
  const int h = blockIdx.y;     // 0..31
  const int hk = h >> 1;        // 0..15 (2 value heads per QK head)
  const int tid = threadIdx.x;  // 0..127
  const int lane = tid & 31;
  const int k_grp = tid >> 5;   // 0..3
  const int iv = vt * 32 + lane;
  const int ik_base = k_grp * 32;

  float* state_h = ssm_state + (size_t)h * 16384;
  float s_reg[32];
#pragma unroll
  for (int r = 0; r < 32; ++r) {
    s_reg[r] = state_h[(ik_base + r) * 128 + iv];
  }

  constexpr float kInvSqrt128 = 0.08838834764831845f;

  for (int t = 0; t < rows; ++t) {
    const uint16_t* row_qkv = qkv + (size_t)t * 8192;
    float q_val = bf16_to_f32(row_qkv[hk * 128 + tid]);
    float k_val = bf16_to_f32(row_qkv[2048 + hk * 128 + tid]);

    // L2-normalize q and k across the 128 threads
    float q2 = q_val * q_val, k2 = k_val * k_val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      q2 += __shfl_xor_sync(0xffffffffu, q2, off);
      k2 += __shfl_xor_sync(0xffffffffu, k2, off);
    }
    if (lane == 0) {
      s_q2[k_grp] = q2;
      s_k2[k_grp] = k2;
    }
    __syncthreads();
    if (tid == 0) {
      float tq = s_q2[0] + s_q2[1] + s_q2[2] + s_q2[3];
      float tk = s_k2[0] + s_k2[1] + s_k2[2] + s_k2[3];
      s_norm[0] = rsqrtf(tq + 1e-6f) * kInvSqrt128;
      s_norm[1] = rsqrtf(tk + 1e-6f);
    }
    __syncthreads();
    sq[tid] = q_val * s_norm[0];
    sk[tid] = k_val * s_norm[1];
    __syncthreads();

    float decay = expf(g_buf[t * 32 + h]);
    float beta = beta_buf[t * 32 + h];
    float v_val = bf16_to_f32(row_qkv[4096 + h * 128 + iv]);

    float pkv = 0.0f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      s_reg[r] *= decay;
      pkv += s_reg[r] * sk[ik_base + r];
    }
    s_red_kv[k_grp][lane] = pkv;
    __syncthreads();

    float kv_mem = s_red_kv[0][lane] + s_red_kv[1][lane] + s_red_kv[2][lane] + s_red_kv[3][lane];
    float delta = (v_val - kv_mem) * beta;

    float po = 0.0f;
#pragma unroll
    for (int r = 0; r < 32; ++r) {
      s_reg[r] += sk[ik_base + r] * delta;
      po += s_reg[r] * sq[ik_base + r];
    }
    s_red_o[k_grp][lane] = po;
    __syncthreads();

    if (k_grp == 0) {
      float o_sum = s_red_o[0][lane] + s_red_o[1][lane] + s_red_o[2][lane] + s_red_o[3][lane];
      v_out[(size_t)t * 4096 + h * 128 + iv] = f32_to_bf16(o_sum);
    }
    if (ssm_snaps != nullptr) {
      float* snap_h = ssm_snaps + ((size_t)t * 32 + h) * 16384;
#pragma unroll
      for (int r = 0; r < 32; ++r) snap_h[(ik_base + r) * 128 + iv] = s_reg[r];
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 32; ++r) {
    state_h[(ik_base + r) * 128 + iv] = s_reg[r];
  }
}

// Qwen4MoeTextRMSNormGated(128, activation="sigmoid"):
// One CTA of 128 threads per (row, head h in 0..31)
__global__ void __launch_bounds__(128)
k_deltanet_rms_norm_gated(
    uint16_t* __restrict__ v_inout,       // [rows, 4096]
    const uint16_t* __restrict__ in_all,  // [rows, 12352] (z starts at 8192)
    const uint16_t* __restrict__ w_norm,  // [128]
    float eps) {
  __shared__ float s_sq[4];
  const int r = blockIdx.y;
  const int h = blockIdx.x;  // 0..31
  const int tid = threadIdx.x;  // 0..127
  const size_t off_v = (size_t)r * 4096 + h * 128 + tid;
  const size_t off_z = (size_t)r * 12352 + 8192 + h * 128 + tid;

  float x = bf16_to_f32(v_inout[off_v]);
  float sq = x * x;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
  if ((tid & 31) == 0) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = s_sq[0] + s_sq[1] + s_sq[2] + s_sq[3];
    s_sq[0] = rsqrtf(tot / 128.0f + eps);
  }
  __syncthreads();

  float xn_bf = bf16_to_f32(f32_to_bf16(x * s_sq[0]));
  float wn_bf = bf16_to_f32(f32_to_bf16(bf16_to_f32(w_norm[tid]) * xn_bf));
  float z = bf16_to_f32(in_all[off_z]);
  float gate = 1.0f / (1.0f + expf(-z));
  v_inout[off_v] = f32_to_bf16(wn_bf * gate);
}

}  // namespace

void run_gated_deltanet(
    const uint16_t* x, int rows, int H, float eps,
    const uint16_t* w_in_all_tiled, const uint16_t* w_conv,
    const uint16_t* w_dt_bias, const uint16_t* w_A_log,
    const uint16_t* w_norm, const uint16_t* w_out_tiled,
    uint16_t* conv_state, float* ssm_state,
    uint16_t* out_bf16,
    uint16_t* scratch_in_all, uint16_t* scratch_qkv, float* scratch_bg, uint16_t* scratch_vout,
    cudaStream_t stream,
    uint16_t* conv_snaps,
    float* ssm_snaps) {
  if (rows == 0) return;
  launch_tiled_linear(x, rows, H, w_in_all_tiled, 12352, scratch_in_all, GemvMode::kBF16, stream);
  k_deltanet_conv1d<<<8192 / 256, 256, 0, stream>>>(scratch_in_all, w_conv, conv_state, scratch_qkv, rows, conv_snaps);
  float* beta_buf = scratch_bg;
  float* g_buf = scratch_bg + (size_t)rows * 32;
  int bg_th = 128;
  k_deltanet_bg<<<(rows * 32 + bg_th - 1) / bg_th, bg_th, 0, stream>>>(
      scratch_in_all, w_dt_bias, w_A_log, beta_buf, g_buf, rows);
  dim3 grid_rec(4, 32);
  k_deltanet_recurrent<<<grid_rec, 128, 0, stream>>>(
      scratch_qkv, beta_buf, g_buf, ssm_state, scratch_vout, rows, ssm_snaps);
  dim3 grid_norm(32, rows);
  k_deltanet_rms_norm_gated<<<grid_norm, 128, 0, stream>>>(scratch_vout, scratch_in_all, w_norm, eps);
  launch_tiled_linear(scratch_vout, rows, 4096, w_out_tiled, H, out_bf16, GemvMode::kBF16, stream);
}

}  // namespace q4
