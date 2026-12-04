// Core Qwen4-35B-A3B inference engine: 40-layer hybrid GatedDeltaNet + QSA + PLE + 256-expert MoE + MTP + Vision,
// with CUDA graphs, async O_DIRECT / RAM PLE, exact prefix snapshots, lossless MTP speculation, and Twin GB10 TP=2.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "comm/tp2.h"
#include "kernels/kernels.h"
#include "ple/ple.h"
#include "weights/loader.h"

namespace q4 {

struct EngineConfig {
  std::string q4w_path;
  std::string ple_path;
  int max_seq_len = 65536;
  int prefill_chunk_size = 2048;
  size_t ple_cache_bytes = 512ULL << 20;
  bool ple_ram_resident = false;
  bool use_cuda_graphs = true;
  bool verify_crc = true;
  TwinConfig tp_comm{};
};

struct MultimodalInput {
  // Pre-packed patches [total_patches, 3 * 2 * 16 * 16 = 1536] in BF16 (or empty if text-only)
  std::vector<uint16_t> patches_bf16;
  // [num_visuals * 3] (T, H, W)
  std::vector<int32_t> grid_thw;
  // Per-token modality type [seq_len]: 0 = text, 1 = image, 2 = video
  std::vector<uint8_t> mm_token_types;
};

struct GenerationStats {
  int prompt_tokens = 0;
  int cached_prefix_tokens = 0;
  int generated_tokens = 0;
  int decode_steps = 0;
  int drafts_proposed = 0;
  int drafts_accepted = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double ttft_ms = 0.0;
};

struct LayerWeightPtrs {
  int type = 0;  // 0 = linear_attn, 1 = qsa
  const uint16_t *ahc_norm = nullptr, *ahc_down = nullptr, *ahc_up = nullptr, *ahc_inj = nullptr;
  const uint16_t *mhc_norm = nullptr, *mhc_down = nullptr, *mhc_up = nullptr, *mhc_inj = nullptr;
  // Linear attn
  const uint16_t *lin_in_all = nullptr, *lin_conv = nullptr, *lin_dt = nullptr, *lin_A = nullptr;
  const uint16_t *lin_norm = nullptr, *lin_out = nullptr;
  // QSA
  const uint16_t *qsa_in_all = nullptr, *qsa_qn = nullptr, *qsa_kn = nullptr;
  const uint16_t *qsa_iqn = nullptr, *qsa_ikn = nullptr, *qsa_out = nullptr;
  // MoE
  const uint16_t *moe_sh_router = nullptr, *moe_sh_down = nullptr;
  const uint16_t *moe_exp_gu = nullptr, *moe_exp_dn = nullptr;
  const uint8_t *moe_exp_gu_fp8 = nullptr, *moe_exp_dn_fp8 = nullptr;
  const float *moe_exp_gu_scale = nullptr, *moe_exp_dn_scale = nullptr;
};

struct PrefixSnapshot {
  std::vector<int32_t> tokens;
  int64_t mrope_delta = 0;
  int mtp_synced_pos = 0;
  PLEContextState ple_ctx{};
  std::vector<float> host_ssm;       // [num_lin * nv_loc * 128 * 128]
  std::vector<uint16_t> host_lconv;  // [num_lin * 3 * lin_c_dim]
  std::vector<uint16_t> host_pconv;  // [9 * 4 * H]
  std::vector<uint16_t> host_qtail;  // [(num_qsa + has_mtp) * 1024]
  std::vector<uint16_t> last_hc;     // [4 * H]
  std::vector<std::vector<uint16_t>> host_k;   // per QSA(+MTP) layer: [len * nkv_loc * 256]
  std::vector<std::vector<uint16_t>> host_v;   // per QSA(+MTP) layer: [len * nkv_loc * 256]
  std::vector<std::vector<uint16_t>> host_ik;  // per QSA(+MTP) layer: [(len/4) * 128]
};

class QwenEngine {
 public:
  QwenEngine() = default;
  ~QwenEngine();
  QwenEngine(const QwenEngine&) = delete;
  QwenEngine& operator=(const QwenEngine&) = delete;

  void init(const EngineConfig& cfg);
  void reset_session(bool clear_snapshots = false);

  const Q4WHeader& hdr() const { return weights_.hdr(); }
  const Q4Weights& weights() const { return weights_; }
  bool is_tp2() const { return comm_ != nullptr; }

  void set_use_cuda_graphs(bool v);
  void set_prefill_chunk_size(int cs);

  // Rank 1 lockstep worker loop (receives RPC commands from Rank 0 until shutdown).
  void run_worker_loop();
  void shutdown_workers();

  // Run full streaming generation for a request, invoking `on_token(tok_id)` as each token is produced.
  // Reuses exact prefix snapshots automatically for text-only multi-turn conversations!
  GenerationStats generate(
      const std::vector<int32_t>& prompt_tokens,
      const SamplingParams& sampling,
      int max_new_tokens,
      int mtp_drafts,
      const std::vector<int32_t>& stop_token_ids,
      const std::function<bool(int32_t)>& on_token,
      const MultimodalInput* mm = nullptr,
      bool allow_prefix_cache = true);

  // Low-level forward entry points used by golden_verify:
  void debug_prefill_with_dumps(
      const std::vector<int32_t>& tokens,
      std::vector<std::vector<uint16_t>>* out_layer_hc,
      std::vector<std::vector<int32_t>>* out_layer_topi,
      std::vector<std::vector<int32_t>>* out_layer_qsa_topk,
      std::vector<uint16_t>* out_final_hidden,
      std::vector<uint16_t>* out_last_logits,
      std::vector<uint16_t>* out_mtp_last_logits);

 private:
  void bind_weights();
  void allocate_buffers();
  void capture_graphs();
  void sync_options_rpc();

  void launch_trunk_and_head(int rows, int ple_slot, bool save_snaps, bool run_head, cudaStream_t s);
  void launch_mtp_step(int rows, cudaStream_t s);
  void dispatch_moe(const LayerWeightPtrs& lw, int rows, cudaStream_t s);
  void run_lm_head(const uint16_t* d_x, int rows, uint16_t* d_logits_out, cudaStream_t s);

  void run_VerifyOrDecodeRows(const int32_t* h_toks, int rows, int start_pos, bool save_snaps);
  void restore_verify_snapshot(int snap_idx);
  void save_prefix_snapshot(const std::vector<int32_t>& tokens_so_far);
  int try_restore_prefix_snapshot(const std::vector<int32_t>& prompt_tokens);

  EngineConfig cfg_;
  Q4Weights weights_;
  PLEStore ple_;
  std::unique_ptr<TwinComm> comm_;
  cudaStream_t stream_ = nullptr;
  bool init_done_ = false;
  bool in_top_op_ = false;
  bool workers_stopped_ = false;

  // TP-adjusted local dimensions
  uint32_t tp_ = 1;
  uint32_t nv_loc_ = 32;
  uint32_t lin_c_dim_ = 8192;
  uint32_t nq_loc_ = 16;
  uint32_t nkv_loc_ = 2;
  uint32_t qsa_kv_elems_ = 512;
  uint32_t mi_loc_ = 512;
  uint32_t si_loc_ = 512;
  uint32_t v_loc_ = 248320;
  uint32_t ple_loc_ = 2048;

  std::vector<LayerWeightPtrs> layers_;
  LayerWeightPtrs mtp_layer_{};
  int num_lin_ = 0;
  int num_qsa_ = 0;
  std::vector<int> layer_state_idx_;  // maps layer l -> lin slot or qsa slot

  // Live session state
  int cur_pos_ = 0;
  int mtp_pos_ = 0;
  int64_t mrope_delta_ = 0;
  PLEContextState ple_ctx_{};
  std::vector<int32_t> committed_tokens_;
  std::vector<int32_t> h_seen_counts_;
  std::vector<PrefixSnapshot> snapshots_;

  // Persistent GPU KV & recurrent state buffers
  std::vector<uint16_t*> d_k_cache_;      // [num_qsa + 1][max_seq, nkv_loc, 256]
  std::vector<uint16_t*> d_v_cache_;      // [num_qsa + 1][max_seq, nkv_loc, 256]
  std::vector<uint16_t*> d_idx_k_cache_;  // [num_qsa + 1][max_seq/4, 128]
  uint16_t* d_qsa_tails_ = nullptr;       // [num_qsa + 1, 1024] (k:512, cos:256, sin:256)
  float* d_ssm_states_ = nullptr;         // [num_lin, nv_loc, 128, 128]
  uint16_t* d_lin_convs_ = nullptr;       // [num_lin, 3, lin_c_dim]
  uint16_t* d_ple_conv_ = nullptr;        // [9, 4 * H]

  // Verify per-row rollback snapshots (kMaxVerify = 4 rows)
  static constexpr int kMaxVerify = 4;
  float* d_ssm_snaps_ = nullptr;          // [num_lin, kMaxVerify, nv_loc, 128, 128]
  uint16_t* d_lconv_snaps_ = nullptr;     // [num_lin, kMaxVerify, 3, lin_c_dim]
  uint16_t* d_pconv_snaps_ = nullptr;     // [kMaxVerify, 9, 4 * H]
  uint16_t* d_qtail_snaps_ = nullptr;     // [num_qsa + 1, kMaxVerify, 1024]
  uint16_t* d_mtp_tail_backup_ = nullptr; // [1024]

  // Scratch buffers sized for max(prefill_chunk_size, 16)
  int32_t* d_tokens_in_ = nullptr;
  int32_t* d_start_pos_ = nullptr;
  int32_t* d_mtp_start_pos_ = nullptr;
  int32_t* d_pos_3d_ = nullptr;
  int32_t* d_seen_counts_ = nullptr;
  int32_t* d_sample_tok_ = nullptr;       // [8]

  uint16_t* h_ple_stage_[2] = {nullptr, nullptr};  // Double-buffered pinned PLE rows [chunk, ple_loc]
  uint16_t* d_ple_emb_local_ = nullptr;   // [chunk, ple_loc] local PLE shard on GPU (TP=2)
  uint16_t* d_ple_emb_ = nullptr;         // [chunk, ple_dim] full 16-head PLE embedding on GPU
  uint16_t* d_embeds_ = nullptr;          // [chunk, H]
  uint16_t* d_hc_ = nullptr;              // [chunk, 4 * H]
  uint16_t* d_last_hc_ = nullptr;         // [kMaxVerify, 4 * H]
  uint16_t* d_mtp_hc_in_ = nullptr;       // [chunk, 4 * H]
  uint16_t* d_mtp_hc_ = nullptr;          // [chunk, 4 * H]
  uint16_t* d_cos_ = nullptr;             // [chunk, 64]
  uint16_t* d_sin_ = nullptr;             // [chunk, 64]
  uint16_t* d_sub_in_ = nullptr;          // [chunk, H]
  uint16_t* d_sub_out_ = nullptr;         // [chunk, H]
  float* d_inj_w_ = nullptr;              // [chunk, 4]
  uint16_t* d_hc_norm_ = nullptr;         // [chunk, 4 * H]
  uint16_t* d_hc_low_ = nullptr;          // [chunk, lowrank]
  uint16_t* d_hc_up_ = nullptr;           // [chunk, 4 * H]
  uint16_t* d_ple_kv_ = nullptr;          // [chunk, 5 * H]
  uint16_t* d_ple_gv_ = nullptr;          // [chunk, 4 * H]
  uint16_t* d_ple_gvn_ = nullptr;         // [chunk, 4 * H]
  uint16_t* d_lin_in_ = nullptr;          // [chunk, lin_in_dim]
  uint16_t* d_lin_qkv_ = nullptr;         // [chunk, lin_c_dim]
  float* d_lin_bg_ = nullptr;             // [chunk, 2 * nv_loc]
  uint16_t* d_lin_vout_ = nullptr;        // [chunk, nv_loc * 128]
  uint16_t* d_qsa_in_ = nullptr;          // [chunk, qsa_in_dim]
  uint16_t* d_qsa_q_ = nullptr;           // [chunk, nq_loc * 256]
  uint16_t* d_qsa_iq_ = nullptr;          // [chunk, 512]
  float* d_qsa_scores_ = nullptr;         // [chunk, max_seq / 4]
  int32_t* d_qsa_topk_ = nullptr;         // [chunk, budget + 4]
  uint16_t* d_qsa_aout_ = nullptr;        // [chunk, nq_loc * 256]
  uint16_t* d_logits_local_ = nullptr;    // [16, v_loc] (TP=2)
  uint16_t* d_logits_ = nullptr;          // [kMaxVerify, V]
  uint16_t* d_mtp_logits_ = nullptr;      // [kMaxVerify, V]
  float* d_draft_probs_ = nullptr;        // [kMaxVerify, V]
  float* d_sample_scratch_ = nullptr;     // [V]
  MoEScratch moe_sc_{};

  // Captured CUDA graphs for rows = 1..4 (indexed by rows - 1)
  cudaGraphExec_t main_graph_plain_[kMaxVerify] = {nullptr, nullptr, nullptr, nullptr};
  cudaGraphExec_t main_graph_snaps_[kMaxVerify] = {nullptr, nullptr, nullptr, nullptr};
  cudaGraphExec_t mtp_graph_[kMaxVerify] = {nullptr, nullptr, nullptr, nullptr};
};

}  // namespace q4
