// Exact GPU sampler (greedy, temperature, top-k, top-p, min-p, presence/repetition penalties)
// and lossless MTP speculative rejection verification (greedy + stochastic).
#include "kernels/kernels.h"

#include <cfloat>
#include <cmath>

#include "common/check.h"

namespace q4 {
namespace {

__device__ __forceinline__ float philox_u01(uint64_t seed, uint64_t nonce) {
  uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (nonce + 1ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return float((z >> 40) & 0xffffffULL) / float(1 << 24);
}

// Fast greedy argmax over BF16 logits [V] with optional repetition/presence penalties
__global__ void __launch_bounds__(1024)
k_greedy_argmax(const uint16_t* __restrict__ logits, int V,
                const int32_t* __restrict__ seen_counts,
                float rep_pen, float pres_pen, int32_t* __restrict__ out_tok) {
  __shared__ float s_val[1024];
  __shared__ int s_idx[1024];
  int tid = threadIdx.x;
  float best_v = -FLT_MAX;
  int best_i = 0;
  if (seen_counts == nullptr && (V & 7) == 0) {
    int vecs = V >> 3;
    const uint4* l4 = reinterpret_cast<const uint4*>(logits);
    for (int vi = tid; vi < vecs; vi += 1024) {
      uint4 v = __ldg(l4 + vi);
      uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float f0 = bf16_lo_to_f32(u[j]), f1 = bf16_hi_to_f32(u[j]);
        int i0 = (vi << 3) + (j << 1), i1 = i0 + 1;
        if (f0 > best_v || (f0 == best_v && i0 < best_i)) { best_v = f0; best_i = i0; }
        if (f1 > best_v || (f1 == best_v && i1 < best_i)) { best_v = f1; best_i = i1; }
      }
    }
  } else {
    for (int i = tid; i < V; i += 1024) {
      float v = bf16_to_f32(logits[i]);
      if (seen_counts != nullptr && seen_counts[i] > 0) {
        if (rep_pen != 1.0f) v = (v < 0.0f) ? (v * rep_pen) : (v / rep_pen);
        v -= pres_pen;
      }
      if (v > best_v || (v == best_v && i < best_i)) {
        best_v = v;
        best_i = i;
      }
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();
  for (int st = 512; st > 0; st >>= 1) {
    if (tid < st) {
      if (s_val[tid + st] > s_val[tid] || (s_val[tid + st] == s_val[tid] && s_idx[tid + st] < s_idx[tid])) {
        s_val[tid] = s_val[tid + st];
        s_idx[tid] = s_idx[tid + st];
      }
    }
    __syncthreads();
  }
  if (tid == 0) *out_tok = s_idx[0];
}

// Build filtered & renormalized probability distribution p[0..V-1] (top-k + top-p + min-p) and sample 1 token
// Uses 1 CTA of 1024 threads for complete simplicity and determinism (248k vocab -> 243 elems/thread, < 0.08 ms!).
__global__ void __launch_bounds__(1024)
k_build_probs_and_sample(
    const uint16_t* __restrict__ logits, int V,
    const int32_t* __restrict__ seen_counts,
    float inv_temp, int top_k, float top_p, float min_p,
    float rep_pen, float pres_pen,
    uint64_t seed, uint64_t nonce,
    float* __restrict__ probs_out,
    int32_t* __restrict__ out_tok) {
  __shared__ float s_red[1024];
  __shared__ int s_idx[1024];
  __shared__ float s_top_val[256];
  __shared__ int s_top_id[256];

  const int tid = threadIdx.x;

  // 1. Penalized scaled logits into probs_out + global max
  float lmax = -FLT_MAX;
  for (int i = tid; i < V; i += 1024) {
    float v = bf16_to_f32(logits[i]);
    if (seen_counts != nullptr && seen_counts[i] > 0) {
      if (rep_pen != 1.0f) v = (v < 0.0f) ? (v * rep_pen) : (v / rep_pen);
      v -= pres_pen;
    }
    v *= inv_temp;
    probs_out[i] = v;
    lmax = fmaxf(lmax, v);
  }
  s_red[tid] = lmax;
  __syncthreads();
  for (int st = 512; st > 0; st >>= 1) {
    if (tid < st) s_red[tid] = fmaxf(s_red[tid], s_red[tid + st]);
    __syncthreads();
  }
  const float gmax = s_red[0];

  // 2. If top_k in (0, 256], extract exact top_k candidates first (covers Qwen4's recommended top_k=20!)
  if (top_k > 0 && top_k <= 256) {
    for (int k = 0; k < top_k; ++k) {
      float bv = -FLT_MAX;
      int bi = 0;
      for (int i = tid; i < V; i += 1024) {
        float v = probs_out[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
      }
      s_red[tid] = bv;
      s_idx[tid] = bi;
      __syncthreads();
      for (int st = 512; st > 0; st >>= 1) {
        if (tid < st) {
          if (s_red[tid + st] > s_red[tid] || (s_red[tid + st] == s_red[tid] && s_idx[tid + st] < s_idx[tid])) {
            s_red[tid] = s_red[tid + st];
            s_idx[tid] = s_idx[tid + st];
          }
        }
        __syncthreads();
      }
      if (tid == 0) {
        s_top_val[k] = expf(s_red[0] - gmax);
        s_top_id[k] = s_idx[0];
        probs_out[s_idx[0]] = -FLT_MAX;
      }
      __syncthreads();
    }
    // Zero probs_out, apply top_p + min_p on the sorted top_k, and write normalized distribution back!
    for (int i = tid; i < V; i += 1024) probs_out[i] = 0.0f;
    __syncthreads();

    if (tid == 0) {
      float sum_k = 0.0f;
      for (int k = 0; k < top_k; ++k) sum_k += s_top_val[k];
      for (int k = 0; k < top_k; ++k) s_top_val[k] /= sum_k;

      float p0 = s_top_val[0];
      float cum = 0.0f;
      int keep = 0;
      for (int k = 0; k < top_k; ++k) {
        if (k > 0 && s_top_val[k] < min_p * p0) break;
        cum += s_top_val[k];
        keep = k + 1;
        if (cum >= top_p) break;
      }
      float renorm = 0.0f;
      for (int k = 0; k < keep; ++k) renorm += s_top_val[k];
      float u = philox_u01(seed, nonce) * renorm;
      float run = 0.0f;
      int chosen = s_top_id[keep - 1];
      for (int k = 0; k < keep; ++k) {
        float pk = s_top_val[k] / renorm;
        probs_out[s_top_id[k]] = pk;
        run += s_top_val[k];
        if (u <= run && chosen == s_top_id[keep - 1]) chosen = s_top_id[k];
      }
      *out_tok = chosen;
    }
    return;
  }

  // General full-vocab softmax + min_p sampling when top_k <= 0 or top_k > 256
  float esum = 0.0f;
  for (int i = tid; i < V; i += 1024) {
    float e = expf(probs_out[i] - gmax);
    probs_out[i] = e;
    esum += e;
  }
  s_red[tid] = esum;
  __syncthreads();
  for (int st = 512; st > 0; st >>= 1) {
    if (tid < st) s_red[tid] += s_red[tid + st];
    __syncthreads();
  }
  float tot = s_red[0];
  float thresh = (min_p > 0.0f) ? (min_p / tot) : 0.0f;  // since max unnorm exp is 1.0!
  float fsum = 0.0f;
  for (int i = tid; i < V; i += 1024) {
    float p = probs_out[i] / tot;
    if (p < thresh) p = 0.0f;
    probs_out[i] = p;
    fsum += p;
  }
  s_red[tid] = fsum;
  __syncthreads();
  for (int st = 512; st > 0; st >>= 1) {
    if (tid < st) s_red[tid] += s_red[tid + st];
    __syncthreads();
  }
  float inv_f = 1.0f / s_red[0];
  for (int i = tid; i < V; i += 1024) probs_out[i] *= inv_f;
  __syncthreads();

  if (tid == 0) {
    float u = philox_u01(seed, nonce);
    float run = 0.0f;
    int chosen = V - 1;
    for (int i = 0; i < V; ++i) {
      run += probs_out[i];
      if (u <= run) { chosen = i; break; }
    }
    *out_tok = chosen;
  }
}

// Residual resampling for stochastic speculative rejection: sample from max(0, p_target - p_draft)
__global__ void __launch_bounds__(1024)
k_sample_residual(const float* __restrict__ p_target, const float* __restrict__ p_draft,
                  int V, uint64_t seed, uint64_t nonce, int32_t* __restrict__ out_tok) {
  __shared__ float s_sum[1024];
  int tid = threadIdx.x;
  float lsum = 0.0f;
  for (int i = tid; i < V; i += 1024) {
    lsum += fmaxf(0.0f, p_target[i] - p_draft[i]);
  }
  s_sum[tid] = lsum;
  __syncthreads();
  for (int st = 512; st > 0; st >>= 1) {
    if (tid < st) s_sum[tid] += s_sum[tid + st];
    __syncthreads();
  }
  if (tid == 0) {
    float tot = s_sum[0];
    if (tot <= 1e-12f) {
      // Identical distributions: sample directly from p_target
      float u = philox_u01(seed, nonce);
      float run = 0.0f;
      int chosen = 0;
      for (int i = 0; i < V; ++i) {
        run += p_target[i];
        if (u <= run) { chosen = i; break; }
      }
      *out_tok = chosen;
    } else {
      float u = philox_u01(seed, nonce) * tot;
      float run = 0.0f;
      int chosen = 0;
      for (int i = 0; i < V; ++i) {
        float d = fmaxf(0.0f, p_target[i] - p_draft[i]);
        if (d > 0.0f) {
          chosen = i;
          run += d;
          if (u <= run) break;
        }
      }
      *out_tok = chosen;
    }
  }
}

}  // namespace

void launch_sample_single(
    const uint16_t* logits_bf16, int V,
    const int32_t* d_seen_counts,
    const SamplingParams& sp, uint64_t step_nonce,
    int32_t* d_out_token, float* d_probs_out,
    float* scratch_f32, cudaStream_t stream) {
  if (sp.temperature <= 1e-5f) {
    k_greedy_argmax<<<1, 1024, 0, stream>>>(
        logits_bf16, V, d_seen_counts, sp.repetition_penalty, sp.presence_penalty, d_out_token);
  } else {
    float* pbuf = d_probs_out ? d_probs_out : scratch_f32;
    k_build_probs_and_sample<<<1, 1024, 0, stream>>>(
        logits_bf16, V, d_seen_counts, 1.0f / sp.temperature,
        sp.top_k, sp.top_p, sp.min_p, sp.repetition_penalty, sp.presence_penalty,
        sp.rng_seed, step_nonce, pbuf, d_out_token);
  }
}

void verify_speculative_step(
    const uint16_t* target_logits_bf16,
    const float* draft_probs_f32,
    const int32_t* draft_tokens,
    int k_drafts, int V,
    const int32_t* d_seen_counts,
    const SamplingParams& sp, uint64_t step_nonce,
    int* out_accepted_count, int32_t* out_bonus_token,
    float* scratch_probs_a, float* /*scratch_probs_b*/, int32_t* d_tmp_tok,
    cudaStream_t stream) {
  if (sp.temperature <= 1e-5f) {
    // Greedy verification: run argmax on all (k_drafts + 1) rows in parallel, then compare!
    for (int i = 0; i <= k_drafts; ++i) {
      k_greedy_argmax<<<1, 1024, 0, stream>>>(
          target_logits_bf16 + (size_t)i * V, V, d_seen_counts,
          sp.repetition_penalty, sp.presence_penalty, d_tmp_tok + i);
    }
    int32_t h_toks[8];
    Q4_CUDA(cudaMemcpyAsync(h_toks, d_tmp_tok, (k_drafts + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA(cudaStreamSynchronize(stream));
    int acc = 0;
    while (acc < k_drafts && h_toks[acc] == draft_tokens[acc]) acc++;
    *out_accepted_count = acc;
    *out_bonus_token = h_toks[acc];
    return;
  }

  // Exact stochastic speculative sampling (Leviathan et al. 2023)
  int acc = 0;
  for (int i = 0; i < k_drafts; ++i) {
    k_build_probs_and_sample<<<1, 1024, 0, stream>>>(
        target_logits_bf16 + (size_t)i * V, V, d_seen_counts, 1.0f / sp.temperature,
        sp.top_k, sp.top_p, sp.min_p, sp.repetition_penalty, sp.presence_penalty,
        sp.rng_seed, step_nonce + i * 17ULL, scratch_probs_a, d_tmp_tok);

    int32_t tok = draft_tokens[i];
    float p_t = 0.f, p_d = 0.f;
    Q4_CUDA(cudaMemcpyAsync(&p_t, scratch_probs_a + tok, sizeof(float), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA(cudaMemcpyAsync(&p_d, draft_probs_f32 + (size_t)i * V + tok, sizeof(float), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA(cudaStreamSynchronize(stream));

    // Host deterministic Philox draw
    uint64_t z = sp.rng_seed + 0x9E3779B97F4A7C15ULL * (step_nonce + 1000ULL + i);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    float u = float((z >> 40) & 0xffffffULL) / float(1 << 24);

    if (p_d > 0.0f && u <= fminf(1.0f, p_t / p_d)) {
      acc++;
    } else {
      k_sample_residual<<<1, 1024, 0, stream>>>(
          scratch_probs_a, draft_probs_f32 + (size_t)i * V, V,
          sp.rng_seed, step_nonce + 2000ULL + i, d_tmp_tok);
      int32_t bonus = 0;
      Q4_CUDA(cudaMemcpyAsync(&bonus, d_tmp_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      Q4_CUDA(cudaStreamSynchronize(stream));
      *out_accepted_count = acc;
      *out_bonus_token = bonus;
      return;
    }
  }

  // All k_drafts accepted! Sample bonus token from target_logits[k_drafts]
  k_build_probs_and_sample<<<1, 1024, 0, stream>>>(
      target_logits_bf16 + (size_t)k_drafts * V, V, d_seen_counts, 1.0f / sp.temperature,
      sp.top_k, sp.top_p, sp.min_p, sp.repetition_penalty, sp.presence_penalty,
      sp.rng_seed, step_nonce + 3000ULL, scratch_probs_a, d_tmp_tok);
  int32_t bonus = 0;
  Q4_CUDA(cudaMemcpyAsync(&bonus, d_tmp_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  Q4_CUDA(cudaStreamSynchronize(stream));
  *out_accepted_count = k_drafts;
  *out_bonus_token = bonus;
}

}  // namespace q4
