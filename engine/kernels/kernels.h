// Public C++/CUDA kernel interfaces for qwengb10 (sm_121a).
// Every decode/verify kernel is 100% CUDA-graph capturable (dynamic positions read from device memory).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace q4 {

enum class GemvMode : int {
  kBF16 = 0,       // Output BF16 [rows, N]
  kF32 = 1,        // Output FP32 [rows, N]
  kSwiGLU = 2,     // Interleaved [2*I, K] -> BF16 [rows, I] via silu(gate) * up
  kSharedMix = 3,  // Fused [2*SI + E + 8, H] -> sh_inter BF16 [rows, SI], router FP32 [rows, E], sh_gate FP32 [rows]
};

// 1. Tiled BF16 GEMV (rows <= 16) & GEMM (any rows) on sm_121a m16n8k16 tensor cores
void launch_tiled_linear(
    const uint16_t* x, int rows, int K,
    const uint16_t* w_tiled, int N,
    void* y_main,
    GemvMode mode,
    cudaStream_t stream,
    float* y_router = nullptr,
    float* y_sh_gate = nullptr,
    int shared_inter = 0,
    int num_experts = 0);

// Raw row-major BF16 linear (for Vision ViT & small projections where K % 64 != 0 or N < 8):
// act_mode: 0 = none, 1 = gelu_pytorch_tanh, 2 = gelu_erf
void launch_raw_linear_bf16(
    const uint16_t* x, int rows, int K,
    const uint16_t* w_raw, const uint16_t* bias_bf16, int N,
    uint16_t* y, int act_mode, cudaStream_t stream);

void launch_raw_linear_f32_out(
    const uint16_t* x, int rows, int K,
    const uint16_t* w_raw, int N,
    float* y, cudaStream_t stream);

// 2. Embeddings, Norms, HyperConnections, PLE, MTP fusion
void launch_embed_lookup(
    const int32_t* d_tokens, int rows, int H,
    const uint16_t* embed_table, uint16_t* out_bf16, cudaStream_t stream);

void launch_hc_repeat(
    const uint16_t* embeds_bf16, int rows, int H, int hc_count,
    uint16_t* hc_out_bf16, cudaStream_t stream);

void launch_rms_norm_1p(
    const uint16_t* x, const uint16_t* w, uint16_t* y,
    int rows, int D, int group_size, float eps, cudaStream_t stream);

// Runs full HyperConnection pre-sublayer (or final mixer when w_inj == nullptr):
// scratch_norm: [rows, 4*H] BF16, scratch_low: [rows, lowrank] BF16, scratch_up: [rows, 4*H] BF16
void run_hyper_connection(
    const uint16_t* hc_in, int rows, int H, int hc_count, int lowrank, float eps,
    const uint16_t* w_norm, const uint16_t* w_down_tiled, const uint16_t* w_up_tiled, const uint16_t* w_inj_raw,
    uint16_t* mixed_out, float* inj_weights_f32,
    uint16_t* scratch_norm, uint16_t* scratch_low, uint16_t* scratch_up,
    cudaStream_t stream);

void launch_hc_inject_add(
    const uint16_t* hc_base, const uint16_t* sub_out, const float* inj_weights_f32,
    uint16_t* hc_out, int rows, int H, int hc_count, cudaStream_t stream);

// Runs PLE layer (layer_idx=1) given pre-gathered ple_emb [rows, ple_dim] BF16 and updates ple_conv_state [9, 4*H]:
// scratch_kv: [rows, 5*H] BF16, scratch_gv: [rows, 4*H] BF16, scratch_gvn: [rows, 4*H] BF16
void run_ple_layer(
    uint16_t* hc_inout, const uint16_t* ple_emb, uint16_t* ple_conv_state,
    int rows, int H, int hc_count, int ple_dim, float eps,
    const uint16_t* w_kv_tiled, const uint16_t* w_nk, const uint16_t* w_nq,
    const uint16_t* w_nc, const uint16_t* w_conv,
    uint16_t* scratch_kv, uint16_t* scratch_gv, uint16_t* scratch_gvn,
    cudaStream_t stream,
    uint16_t* ple_conv_snaps = nullptr);

// MTP input fusion: combines embed(tok) [rows, H] and hc_prev [rows, 4*H] -> hc_mtp [rows, 4*H]
void run_mtp_input_fusion(
    const uint16_t* embeds, const uint16_t* hc_prev,
    int rows, int H, int hc_count, float eps,
    const uint16_t* w_norm_e, const uint16_t* w_norm_h,
    const uint16_t* w_fc_e_tiled, const uint16_t* w_fc_h_tiled,
    uint16_t* hc_mtp_out,
    uint16_t* scratch_a, uint16_t* scratch_b,
    cudaStream_t stream);

// 3. Gated DeltaNet (30 linear_attention layers)
// in_all_buf: [rows, 12352] BF16, conv_out: [rows, 8192] BF16, beta_out/g_out: [rows, 32] FP32
// ssm_state: [32, 128, 128] FP32, conv_state: [3, 8192] BF16
void run_gated_deltanet(
    const uint16_t* x, int rows, int H, float eps,
    const uint16_t* w_in_all_tiled, const uint16_t* w_conv,
    const uint16_t* w_dt_bias, const uint16_t* w_A_log,
    const uint16_t* w_norm, const uint16_t* w_out_tiled,
    uint16_t* conv_state, float* ssm_state,
    uint16_t* out_bf16,
    uint16_t* scratch_in_all, uint16_t* scratch_qkv, float* scratch_bg, uint16_t* scratch_vout,
    cudaStream_t stream,
    uint16_t* conv_snaps = nullptr,
    float* ssm_snaps = nullptr,
    int num_v_heads = 32);

// 4. Interleaved MRoPE & Qwen Sparse Attention (10 main + 1 MTP layers)
// Compute cos/sin [rows, 64] BF16 either from explicit 3D pos_ids [3, rows] (prefill/vision)
// or from scalar device start_pos *d_start_pos + [0..rows-1] (CUDA-graph decode/verify!).
void launch_mrope_from_start_pos(
    const int32_t* d_start_pos, int rows, int rotary_dim, float theta,
    uint32_t sec0, uint32_t sec1, uint32_t sec2,
    uint16_t* cos_out, uint16_t* sin_out, cudaStream_t stream);

void launch_mrope_3d(
    const int32_t* d_pos_3d, int rows, int rotary_dim, float theta,
    uint32_t sec0, uint32_t sec1, uint32_t sec2,
    uint16_t* cos_out, uint16_t* sin_out, cudaStream_t stream);

// QSA layer cache layout per layer:
// k_cache: [max_seq, 2, 256] BF16
// v_cache: [max_seq, 2, 256] BF16
// idx_k_cache: [max_seq / 4, 128] BF16 (compressed 4-token block keys)
// idx_tail_k: [4, 128] BF16, idx_tail_cos: [4, 64] BF16, idx_tail_sin: [4, 64] BF16 (stores incomplete block 0..3)
void run_qsa_attention(
    const uint16_t* x, const uint16_t* cos_bf16, const uint16_t* sin_bf16,
    const int32_t* d_start_pos, int rows, int H, int budget, float eps,
    const uint16_t* w_in_all_tiled, const uint16_t* w_qn, const uint16_t* w_kn,
    const uint16_t* w_iqn, const uint16_t* w_ikn, const uint16_t* w_o_tiled,
    uint16_t* k_cache, uint16_t* v_cache, uint16_t* idx_k_cache,
    uint16_t* idx_tail_k, uint16_t* idx_tail_cos, uint16_t* idx_tail_sin,
    uint16_t* out_bf16,
    uint16_t* scratch_in_all, uint16_t* scratch_q, uint16_t* scratch_iq,
    float* scratch_scores, int32_t* scratch_topk, float* scratch_attn_partial, uint16_t* scratch_attn_out,
    int max_seq_alloc,
    cudaStream_t stream,
    uint16_t* tail_snaps = nullptr,
    int q_heads = 16,
    int kv_heads = 2);

// 5. Sparse MoE (256 experts, top-8 + gated shared expert)
struct MoEScratch {
  uint16_t* sh_inter;      // [max_rows, SI]
  uint16_t* sh_out;        // [max_rows, H]
  float* router_logits;    // [max_rows, E]
  float* sh_gate;          // [max_rows]
  int32_t* top_idx;        // [max_rows, 8]
  uint16_t* top_w;         // [max_rows, 8] BF16
  int32_t* active_experts; // [E]
  uint32_t* active_masks;  // [E] (16-bit row mask for decode/verify)
  int32_t* active_kslots;  // [E * 16] (which k in 0..7 selected this expert for row r)
  int32_t* d_num_active;   // [1]
  uint16_t* exp_inter;     // [max(E * 16, max_rows * 8), MI] BF16
  uint16_t* exp_down_out;  // [max_rows * 8, H] BF16 (deterministic per-(r,k) down_proj output)
  int32_t* tok_perm;       // [max_rows * 8] (prefill bucketed indices)
  int32_t* exp_offsets;    // [E + 1] (prefill CSR offsets)
  uint8_t* x_fp8 = nullptr;        // [max_rows, H] e4m3 (for FP8 MoE)
  float* x_scale = nullptr;        // [max_rows, H / 128] FP32
  uint8_t* inter_fp8 = nullptr;    // [max(E * 16, max_rows * 8), MI] e4m3
  float* inter_scale = nullptr;    // [max(E * 16, max_rows * 8), MI / 128] FP32
};

void run_sparse_moe(
    const uint16_t* x, int rows, int H, int E, int top_k, int MI, int SI,
    const uint16_t* w_shared_and_router_tiled,
    const uint16_t* w_shared_down_tiled,
    const uint16_t* w_exp_gate_up_tiled,
    const uint16_t* w_exp_down_tiled,
    uint16_t* out_bf16,
    MoEScratch& sc,
    cudaStream_t stream);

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
    cudaStream_t stream);

// 6. Sampling & Speculative Verification
struct SamplingParams {
  float temperature = 0.0f;
  int top_k = 20;
  float top_p = 0.95f;
  float min_p = 0.0f;
  float presence_penalty = 0.0f;
  float repetition_penalty = 1.0f;
  uint64_t rng_seed = 12345ULL;
};

// Sample 1 token from logits_bf16 [V] into d_out_token [1] (and optional probs_out [V] FP32 for draft).
void launch_sample_single(
    const uint16_t* logits_bf16, int V,
    const int32_t* d_seen_counts,
    const SamplingParams& sp, uint64_t step_nonce,
    int32_t* d_out_token, float* d_probs_out,
    float* scratch_f32, cudaStream_t stream);

// Exact lossless verification of k_drafts (1..3) against target_logits_bf16 [k_drafts + 1, V]:
// Writes accepted count (0..k_drafts) to h_accepted_out and the k_drafts+1 output token (bonus or resampled)
// so total emitted tokens in this step = accepted + 1 (1 .. k_drafts + 1)!
void verify_speculative_step(
    const uint16_t* target_logits_bf16,  // [k_drafts + 1, V]
    const float* draft_probs_f32,        // [k_drafts, V] (only used if temperature > 0)
    const int32_t* draft_tokens,         // [k_drafts] host
    int k_drafts, int V,
    const int32_t* d_seen_counts,
    const SamplingParams& sp, uint64_t step_nonce,
    int* out_accepted_count, int32_t* out_bonus_token,
    float* scratch_probs_a, float* scratch_probs_b, int32_t* d_tmp_tok,
    cudaStream_t stream);

// 7. Vision ViT + 2x2 Spatial Merger (Qwen4MoeVisionModel)
class Q4Weights;
void run_vision_encoder(
    const Q4Weights& weights,
    const uint16_t* d_patches_bf16,  // [total_patches, 3 * 2 * 16 * 16 = 1536]
    const int32_t* h_grid_thw,       // [num_images * 3] (T, H, W)
    int num_images,
    uint16_t* d_merged_out,          // [total_patches / 4, out_hidden=2048]
    cudaStream_t stream);

}  // namespace q4
