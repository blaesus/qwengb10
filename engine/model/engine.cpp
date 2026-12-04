#include "model/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common/check.h"

namespace q4 {
namespace {

enum class RpcOp : uint32_t {
  kResetSession = 1,
  kSetOptions = 2,
  kGenerate = 3,
  kDebugPrefill = 4,
  kShutdown = 99,
};

struct ScopedFlag {
  bool& flag;
  explicit ScopedFlag(bool& f) : flag(f) { flag = true; }
  ~ScopedFlag() { flag = false; }
};

template <typename T>
void send_vec(TwinComm& c, const std::vector<T>& v) {
  uint64_t n = v.size();
  c.send_bytes(&n, sizeof(n));
  if (n > 0) c.send_bytes(v.data(), n * sizeof(T));
}

template <typename T>
bool recv_vec(TwinComm& c, std::vector<T>& v) {
  uint64_t n = 0;
  if (!c.recv_bytes(&n, sizeof(n))) return false;
  v.resize(n);
  if (n > 0 && !c.recv_bytes(v.data(), n * sizeof(T))) return false;
  return true;
}

}  // namespace

QwenEngine::~QwenEngine() {
  shutdown_workers();
  if (stream_) cudaStreamSynchronize(stream_);
  for (int i = 0; i < kMaxVerify; ++i) {
    if (main_graph_plain_[i]) cudaGraphExecDestroy(main_graph_plain_[i]);
    if (main_graph_snaps_[i]) cudaGraphExecDestroy(main_graph_snaps_[i]);
    if (mtp_graph_[i]) cudaGraphExecDestroy(mtp_graph_[i]);
  }
  for (auto* p : d_k_cache_) if (p) cudaFree(p);
  for (auto* p : d_v_cache_) if (p) cudaFree(p);
  for (auto* p : d_idx_k_cache_) if (p) cudaFree(p);
  auto cf = [](void* p) { if (p) cudaFree(p); };
  cf(d_qsa_tails_); cf(d_ssm_states_); cf(d_lin_convs_); cf(d_ple_conv_);
  cf(d_ssm_snaps_); cf(d_lconv_snaps_); cf(d_pconv_snaps_); cf(d_qtail_snaps_); cf(d_mtp_tail_backup_);
  cf(d_tokens_in_); cf(d_start_pos_); cf(d_mtp_start_pos_); cf(d_pos_3d_); cf(d_seen_counts_); cf(d_sample_tok_);
  if (h_ple_stage_[0]) cudaFreeHost(h_ple_stage_[0]);
  if (h_ple_stage_[1]) cudaFreeHost(h_ple_stage_[1]);
  cf(d_ple_emb_local_); cf(d_ple_emb_);
  cf(d_embeds_); cf(d_hc_); cf(d_last_hc_); cf(d_mtp_hc_in_); cf(d_mtp_hc_);
  cf(d_cos_); cf(d_sin_); cf(d_sub_in_); cf(d_sub_out_); cf(d_inj_w_);
  cf(d_hc_norm_); cf(d_hc_low_); cf(d_hc_up_);
  cf(d_ple_kv_); cf(d_ple_gv_); cf(d_ple_gvn_);
  cf(d_lin_in_); cf(d_lin_qkv_); cf(d_lin_bg_); cf(d_lin_vout_);
  cf(d_qsa_in_); cf(d_qsa_q_); cf(d_qsa_iq_); cf(d_qsa_scores_); cf(d_qsa_topk_); cf(d_qsa_aout_);
  cf(d_logits_local_); cf(d_logits_); cf(d_mtp_logits_); cf(d_draft_probs_); cf(d_sample_scratch_);
  cf(moe_sc_.sh_inter); cf(moe_sc_.sh_out); cf(moe_sc_.router_logits); cf(moe_sc_.sh_gate);
  cf(moe_sc_.top_idx); cf(moe_sc_.top_w); cf(moe_sc_.active_experts); cf(moe_sc_.active_masks);
  cf(moe_sc_.active_kslots); cf(moe_sc_.d_num_active); cf(moe_sc_.exp_inter);
  cf(moe_sc_.exp_down_out); cf(moe_sc_.tok_perm); cf(moe_sc_.exp_offsets);
  cf(moe_sc_.x_fp8); cf(moe_sc_.x_scale); cf(moe_sc_.inter_fp8); cf(moe_sc_.inter_scale);
  comm_.reset();
  if (stream_) cudaStreamDestroy(stream_);
}

void QwenEngine::shutdown_workers() {
  if (comm_ && comm_->rank() == 0 && init_done_ && !workers_stopped_) {
    uint32_t op = static_cast<uint32_t>(RpcOp::kShutdown);
    comm_->send_bytes(&op, sizeof(op));
    workers_stopped_ = true;
  }
}

void QwenEngine::sync_options_rpc() {
  if (comm_ && comm_->rank() == 0 && init_done_ && !in_top_op_) {
    uint32_t op = static_cast<uint32_t>(RpcOp::kSetOptions);
    int32_t vals[2] = {cfg_.use_cuda_graphs ? 1 : 0, cfg_.prefill_chunk_size};
    comm_->send_bytes(&op, sizeof(op));
    comm_->send_bytes(vals, sizeof(vals));
  }
}

void QwenEngine::set_use_cuda_graphs(bool v) {
  cfg_.use_cuda_graphs = v;
  sync_options_rpc();
}

void QwenEngine::set_prefill_chunk_size(int cs) {
  cfg_.prefill_chunk_size = cs;
  sync_options_rpc();
}

void QwenEngine::run_worker_loop() {
  Q4_CHECK(comm_ && comm_->rank() == 1, "run_worker_loop() is only valid on TP=2 Rank 1");
  std::printf("[QwenEngine] Rank 1 worker entering lockstep loop...\n");
  std::fflush(stdout);
  for (;;) {
    uint32_t raw_op = 0;
    if (!comm_->recv_bytes(&raw_op, sizeof(raw_op))) break;
    RpcOp op = static_cast<RpcOp>(raw_op);
    if (op == RpcOp::kShutdown) {
      workers_stopped_ = true;
      break;
    } else if (op == RpcOp::kResetSession) {
      uint8_t clr = 0;
      if (!comm_->recv_bytes(&clr, sizeof(clr))) break;
      reset_session(clr != 0);
    } else if (op == RpcOp::kSetOptions) {
      int32_t vals[2]{};
      if (!comm_->recv_bytes(vals, sizeof(vals))) break;
      cfg_.use_cuda_graphs = (vals[0] != 0);
      cfg_.prefill_chunk_size = vals[1];
    } else if (op == RpcOp::kGenerate) {
      std::vector<int32_t> prompt, stop_ids;
      SamplingParams sp{};
      int32_t meta[4]{};  // max_new_tokens, mtp_drafts, allow_pcache, has_mm
      if (!recv_vec(*comm_, prompt)) break;
      if (!comm_->recv_bytes(&sp, sizeof(sp))) break;
      if (!comm_->recv_bytes(meta, sizeof(meta))) break;
      if (!recv_vec(*comm_, stop_ids)) break;
      MultimodalInput mm;
      const MultimodalInput* mm_ptr = nullptr;
      if (meta[3]) {
        if (!recv_vec(*comm_, mm.grid_thw)) break;
        if (!recv_vec(*comm_, mm.mm_token_types)) break;
        if (!recv_vec(*comm_, mm.patches_bf16)) break;
        mm_ptr = &mm;
      }
      generate(prompt, sp, meta[0], meta[1], stop_ids, nullptr, mm_ptr, meta[2] != 0);
    } else if (op == RpcOp::kDebugPrefill) {
      std::vector<int32_t> toks;
      uint8_t want_mtp = 0;
      if (!recv_vec(*comm_, toks)) break;
      if (!comm_->recv_bytes(&want_mtp, sizeof(want_mtp))) break;
      std::vector<uint16_t> dummy_mtp;
      debug_prefill_with_dumps(toks, nullptr, nullptr, nullptr, nullptr, nullptr,
                               want_mtp ? &dummy_mtp : nullptr);
    } else {
      die("Rank 1 received unknown RpcOp=%u", raw_op);
    }
  }
  std::printf("[QwenEngine] Rank 1 worker exiting cleanly.\n");
  std::fflush(stdout);
}

void QwenEngine::bind_weights() {
  const auto& h = weights_.hdr();
  layers_.resize(h.num_layers);
  layer_state_idx_.resize(h.num_layers);
  num_lin_ = 0;
  num_qsa_ = 0;

  auto bind_one = [&](const std::string& p, int type, LayerWeightPtrs& lw) {
    lw.type = type;
    lw.ahc_norm = weights_.bf16(p + ".attn_hc.norm");
    lw.ahc_down = weights_.bf16(p + ".attn_hc.down");
    lw.ahc_up = weights_.bf16(p + ".attn_hc.up");
    lw.ahc_inj = weights_.bf16(p + ".attn_hc.inj");
    lw.mhc_norm = weights_.bf16(p + ".mlp_hc.norm");
    lw.mhc_down = weights_.bf16(p + ".mlp_hc.down");
    lw.mhc_up = weights_.bf16(p + ".mlp_hc.up");
    lw.mhc_inj = weights_.bf16(p + ".mlp_hc.inj");
    if (type == 0) {
      lw.lin_in_all = weights_.bf16(p + ".lin.in_all");
      lw.lin_conv = weights_.bf16(p + ".lin.conv1d");
      lw.lin_dt = weights_.bf16(p + ".lin.dt_bias");
      lw.lin_A = weights_.bf16(p + ".lin.A_log");
      lw.lin_norm = weights_.bf16(p + ".lin.norm");
      lw.lin_out = weights_.bf16(p + ".lin.out_proj");
    } else {
      lw.qsa_in_all = weights_.bf16(p + ".qsa.in_all");
      lw.qsa_qn = weights_.bf16(p + ".qsa.q_norm");
      lw.qsa_kn = weights_.bf16(p + ".qsa.k_norm");
      lw.qsa_iqn = weights_.bf16(p + ".qsa.iq_norm");
      lw.qsa_ikn = weights_.bf16(p + ".qsa.ik_norm");
      lw.qsa_out = weights_.bf16(p + ".qsa.o_proj");
    }
    lw.moe_sh_router = weights_.bf16(p + ".moe.shared_and_router");
    lw.moe_sh_down = weights_.bf16(p + ".moe.shared_down");
    if (h.moe_is_fp8) {
      lw.moe_exp_gu_fp8 = weights_.fp8(p + ".moe.exp_gate_up");
      lw.moe_exp_gu_scale = weights_.fp32(p + ".moe.exp_gate_up_scale");
      lw.moe_exp_dn_fp8 = weights_.fp8(p + ".moe.exp_down");
      lw.moe_exp_dn_scale = weights_.fp32(p + ".moe.exp_down_scale");
    } else {
      lw.moe_exp_gu = weights_.bf16(p + ".moe.exp_gate_up");
      lw.moe_exp_dn = weights_.bf16(p + ".moe.exp_down");
    }
  };

  for (uint32_t l = 0; l < h.num_layers; ++l) {
    int lt = h.layer_types[l];
    layer_state_idx_[l] = (lt == 0) ? (num_lin_++) : (num_qsa_++);
    bind_one("L" + std::to_string(l), lt, layers_[l]);
  }
  if (h.has_mtp) {
    bind_one("mtp", 1, mtp_layer_);
  }
}

void QwenEngine::allocate_buffers() {
  const auto& h = weights_.hdr();
  tp_ = h.eff_tp();
  nv_loc_ = h.lin_v_heads / tp_;
  uint32_t nk_loc = h.lin_k_heads / tp_;
  uint32_t lin_q_dim = nk_loc * h.lin_k_dim;
  uint32_t lin_v_dim = nv_loc_ * h.lin_v_dim;
  lin_c_dim_ = 2 * lin_q_dim + lin_v_dim;
  uint32_t lin_in_dim = lin_c_dim_ + lin_v_dim + 2 * nv_loc_;

  nq_loc_ = h.q_heads / tp_;
  nkv_loc_ = h.kv_heads / tp_;
  qsa_kv_elems_ = nkv_loc_ * h.head_dim;
  uint32_t qsa_q_elems = nq_loc_ * h.head_dim;
  uint32_t qsa_in_dim = nq_loc_ * (2 * h.head_dim) + 2 * qsa_kv_elems_ +
                        (h.idx_q_heads + h.idx_kv_heads) * h.idx_head_dim;

  mi_loc_ = h.moe_inter / tp_;
  si_loc_ = h.shared_inter / tp_;
  v_loc_ = h.vocab_size / tp_;
  ple_loc_ = h.ple_embed_dim / tp_;

  const size_t H = h.hidden_size, HC = h.hc_count, V = h.vocab_size;
  const size_t E = h.num_experts, K_top = h.num_experts_per_tok;
  const size_t max_seq = (cfg_.max_seq_len + 3) & ~3;
  cfg_.max_seq_len = static_cast<int>(max_seq);
  const size_t max_r = std::max<size_t>(cfg_.prefill_chunk_size, 16);

  int total_qsa = num_qsa_ + (h.has_mtp ? 1 : 0);
  d_k_cache_.resize(total_qsa, nullptr);
  d_v_cache_.resize(total_qsa, nullptr);
  d_idx_k_cache_.resize(total_qsa, nullptr);
  for (int q = 0; q < total_qsa; ++q) {
    Q4_CUDA(cudaMalloc(&d_k_cache_[q], max_seq * qsa_kv_elems_ * 2));
    Q4_CUDA(cudaMalloc(&d_v_cache_[q], max_seq * qsa_kv_elems_ * 2));
    Q4_CUDA(cudaMalloc(&d_idx_k_cache_[q], (max_seq / 4) * 128 * 2));
  }
  Q4_CUDA(cudaMalloc(&d_qsa_tails_, (size_t)total_qsa * 1024 * 2));
  if (num_lin_ > 0) {
    Q4_CUDA(cudaMalloc(&d_ssm_states_, (size_t)num_lin_ * nv_loc_ * 16384 * sizeof(float)));
    Q4_CUDA(cudaMalloc(&d_lin_convs_, (size_t)num_lin_ * 3 * lin_c_dim_ * 2));
    Q4_CUDA(cudaMalloc(&d_ssm_snaps_, (size_t)num_lin_ * kMaxVerify * nv_loc_ * 16384 * sizeof(float)));
    Q4_CUDA(cudaMalloc(&d_lconv_snaps_, (size_t)num_lin_ * kMaxVerify * 3 * lin_c_dim_ * 2));
  }
  if (h.ple_layer_idx >= 0) {
    Q4_CUDA(cudaMalloc(&d_ple_conv_, 9 * HC * H * 2));
    Q4_CUDA(cudaMalloc(&d_pconv_snaps_, (size_t)kMaxVerify * 9 * HC * H * 2));
    Q4_CUDA(cudaHostAlloc(&h_ple_stage_[0], max_r * ple_loc_ * 2, cudaHostAllocDefault));
    Q4_CUDA(cudaHostAlloc(&h_ple_stage_[1], max_r * ple_loc_ * 2, cudaHostAllocDefault));
    if (tp_ > 1) {
      Q4_CUDA(cudaMalloc(&d_ple_emb_local_, max_r * ple_loc_ * 2));
    }
    Q4_CUDA(cudaMalloc(&d_ple_emb_, max_r * h.ple_embed_dim * 2));
  }
  Q4_CUDA(cudaMalloc(&d_qtail_snaps_, (size_t)total_qsa * kMaxVerify * 1024 * 2));
  Q4_CUDA(cudaMalloc(&d_mtp_tail_backup_, 1024 * 2));

  Q4_CUDA(cudaMalloc(&d_tokens_in_, max_r * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&d_start_pos_, sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&d_mtp_start_pos_, sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&d_pos_3d_, 3 * max_r * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&d_seen_counts_, V * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&d_sample_tok_, 8 * sizeof(int32_t)));

  Q4_CUDA(cudaMalloc(&d_embeds_, max_r * H * 2));
  Q4_CUDA(cudaMalloc(&d_hc_, max_r * HC * H * 2));
  Q4_CUDA(cudaMalloc(&d_last_hc_, kMaxVerify * HC * H * 2));
  Q4_CUDA(cudaMalloc(&d_mtp_hc_in_, max_r * HC * H * 2));
  Q4_CUDA(cudaMalloc(&d_mtp_hc_, max_r * HC * H * 2));
  Q4_CUDA(cudaMalloc(&d_cos_, max_r * 64 * 2));
  Q4_CUDA(cudaMalloc(&d_sin_, max_r * 64 * 2));
  Q4_CUDA(cudaMalloc(&d_sub_in_, max_r * H * 2));
  Q4_CUDA(cudaMalloc(&d_sub_out_, max_r * H * 2));
  Q4_CUDA(cudaMalloc(&d_inj_w_, max_r * HC * sizeof(float)));
  Q4_CUDA(cudaMalloc(&d_hc_norm_, max_r * HC * H * 2));
  Q4_CUDA(cudaMalloc(&d_hc_low_, max_r * h.hc_lowrank * 2));
  Q4_CUDA(cudaMalloc(&d_hc_up_, max_r * HC * H * 2));
  Q4_CUDA(cudaMalloc(&d_ple_kv_, max_r * (HC + 1) * H * 2));
  Q4_CUDA(cudaMalloc(&d_ple_gv_, max_r * HC * H * 2));
  Q4_CUDA(cudaMalloc(&d_ple_gvn_, max_r * HC * H * 2));
  Q4_CUDA(cudaMalloc(&d_lin_in_, max_r * lin_in_dim * 2));
  Q4_CUDA(cudaMalloc(&d_lin_qkv_, max_r * lin_c_dim_ * 2));
  Q4_CUDA(cudaMalloc(&d_lin_bg_, max_r * (2 * nv_loc_) * sizeof(float)));
  Q4_CUDA(cudaMalloc(&d_lin_vout_, max_r * lin_v_dim * 2));
  Q4_CUDA(cudaMalloc(&d_qsa_in_, max_r * qsa_in_dim * 2));
  Q4_CUDA(cudaMalloc(&d_qsa_q_, max_r * qsa_q_elems * 2));
  Q4_CUDA(cudaMalloc(&d_qsa_iq_, max_r * 512 * 2));
  Q4_CUDA(cudaMalloc(&d_qsa_scores_, max_r * (max_seq / 4) * sizeof(float)));
  Q4_CUDA(cudaMalloc(&d_qsa_topk_, max_r * (h.idx_budget + 4) * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&d_qsa_aout_, max_r * qsa_q_elems * 2));

  if (tp_ > 1) {
    Q4_CUDA(cudaMalloc(&d_logits_local_, 16ULL * v_loc_ * 2));
  }
  Q4_CUDA(cudaMalloc(&d_logits_, kMaxVerify * V * 2));
  Q4_CUDA(cudaMalloc(&d_mtp_logits_, kMaxVerify * V * 2));
  Q4_CUDA(cudaMalloc(&d_draft_probs_, kMaxVerify * V * sizeof(float)));
  Q4_CUDA(cudaMalloc(&d_sample_scratch_, V * sizeof(float)));

  Q4_CUDA(cudaMalloc(&moe_sc_.sh_inter, max_r * si_loc_ * 2));
  Q4_CUDA(cudaMalloc(&moe_sc_.sh_out, max_r * H * 2));
  Q4_CUDA(cudaMalloc(&moe_sc_.router_logits, max_r * E * sizeof(float)));
  Q4_CUDA(cudaMalloc(&moe_sc_.sh_gate, max_r * sizeof(float)));
  Q4_CUDA(cudaMalloc(&moe_sc_.top_idx, max_r * K_top * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&moe_sc_.top_w, max_r * K_top * 2));
  Q4_CUDA(cudaMalloc(&moe_sc_.active_experts, E * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&moe_sc_.active_masks, E * sizeof(uint32_t)));
  Q4_CUDA(cudaMalloc(&moe_sc_.active_kslots, E * 16 * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&moe_sc_.d_num_active, sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&moe_sc_.exp_inter, std::max<size_t>(E * 16, max_r * K_top) * mi_loc_ * 2));
  Q4_CUDA(cudaMalloc(&moe_sc_.exp_down_out, max_r * K_top * H * 2));
  Q4_CUDA(cudaMalloc(&moe_sc_.tok_perm, max_r * K_top * sizeof(int32_t)));
  Q4_CUDA(cudaMalloc(&moe_sc_.exp_offsets, (E + 1) * sizeof(int32_t)));
  if (h.moe_is_fp8) {
    size_t max_inter_vecs = std::max<size_t>(E * 16, max_r * K_top);
    Q4_CUDA(cudaMalloc(&moe_sc_.x_fp8, max_r * H));
    Q4_CUDA(cudaMalloc(&moe_sc_.x_scale, max_r * (H / 128) * sizeof(float)));
    Q4_CUDA(cudaMalloc(&moe_sc_.inter_fp8, max_inter_vecs * mi_loc_));
    Q4_CUDA(cudaMalloc(&moe_sc_.inter_scale, max_inter_vecs * (mi_loc_ / 128) * sizeof(float)));
  }

  h_seen_counts_.assign(V, 0);
}

void QwenEngine::dispatch_moe(const LayerWeightPtrs& lw, int rows, cudaStream_t s) {
  const auto& h = weights_.hdr();
  if (h.moe_is_fp8) {
    run_sparse_moe_fp8(
        d_sub_in_, rows, h.hidden_size, h.num_experts, h.num_experts_per_tok, mi_loc_, si_loc_,
        lw.moe_sh_router, lw.moe_sh_down,
        lw.moe_exp_gu_fp8, lw.moe_exp_gu_scale, lw.moe_exp_dn_fp8, lw.moe_exp_dn_scale,
        d_sub_out_, moe_sc_, s);
  } else {
    run_sparse_moe(
        d_sub_in_, rows, h.hidden_size, h.num_experts, h.num_experts_per_tok, mi_loc_, si_loc_,
        lw.moe_sh_router, lw.moe_sh_down, lw.moe_exp_gu, lw.moe_exp_dn,
        d_sub_out_, moe_sc_, s);
  }
  if (comm_) {
    tp2_allreduce_bf16(comm_->dev(), d_sub_out_, static_cast<size_t>(rows) * h.hidden_size, s);
  }
}

void QwenEngine::run_lm_head(const uint16_t* d_x, int rows, uint16_t* d_logits_out, cudaStream_t s) {
  const auto& h = weights_.hdr();
  if (comm_) {
    launch_tiled_linear(d_x, rows, h.hidden_size, weights_.bf16("lm_head"), v_loc_,
                        d_logits_local_, GemvMode::kBF16, s);
    tp2_allgather_rows_bf16(comm_->dev(), d_logits_local_, d_logits_out, rows, v_loc_, s);
  } else {
    launch_tiled_linear(d_x, rows, h.hidden_size, weights_.bf16("lm_head"), h.vocab_size,
                        d_logits_out, GemvMode::kBF16, s);
  }
}

void QwenEngine::launch_trunk_and_head(int rows, int ple_slot, bool save_snaps, bool run_head, cudaStream_t s) {
  const auto& h = weights_.hdr();
  const int H = h.hidden_size, HC = h.hc_count, lr = h.hc_lowrank;
  const float eps = h.rms_norm_eps;

  launch_hc_repeat(d_embeds_, rows, H, HC, d_hc_, s);

  for (uint32_t l = 0; l < h.num_layers; ++l) {
    const auto& lw = layers_[l];
    int st_i = layer_state_idx_[l];

    if ((int32_t)l == h.ple_layer_idx) {
      if (comm_) {
        Q4_CUDA(cudaMemcpyAsync(d_ple_emb_local_, h_ple_stage_[ple_slot],
                                (size_t)rows * ple_loc_ * 2, cudaMemcpyHostToDevice, s));
        tp2_allgather_rows_bf16(comm_->dev(), d_ple_emb_local_, d_ple_emb_, rows, ple_loc_, s);
      } else {
        Q4_CUDA(cudaMemcpyAsync(d_ple_emb_, h_ple_stage_[ple_slot],
                                (size_t)rows * h.ple_embed_dim * 2, cudaMemcpyHostToDevice, s));
      }
      uint16_t* psnap = save_snaps ? d_pconv_snaps_ : nullptr;
      run_ple_layer(
          d_hc_, d_ple_emb_, d_ple_conv_,
          rows, H, HC, h.ple_embed_dim, eps,
          weights_.bf16("L" + std::to_string(l) + ".ple.kv_proj"),
          weights_.bf16("L" + std::to_string(l) + ".ple.norm_key"),
          weights_.bf16("L" + std::to_string(l) + ".ple.norm_query"),
          weights_.bf16("L" + std::to_string(l) + ".ple.norm_conv"),
          weights_.bf16("L" + std::to_string(l) + ".ple.conv1d"),
          d_ple_kv_, d_ple_gv_, d_ple_gvn_, s, psnap);
    }

    run_hyper_connection(
        d_hc_, rows, H, HC, lr, eps,
        lw.ahc_norm, lw.ahc_down, lw.ahc_up, lw.ahc_inj,
        d_sub_in_, d_inj_w_, d_hc_norm_, d_hc_low_, d_hc_up_, s);

    if (lw.type == 0) {
      uint16_t* csnap = save_snaps ? (d_lconv_snaps_ + (size_t)st_i * kMaxVerify * 3 * lin_c_dim_) : nullptr;
      float* ssnap = save_snaps ? (d_ssm_snaps_ + (size_t)st_i * kMaxVerify * nv_loc_ * 16384) : nullptr;
      run_gated_deltanet(
          d_sub_in_, rows, H, eps,
          lw.lin_in_all, lw.lin_conv, lw.lin_dt, lw.lin_A, lw.lin_norm, lw.lin_out,
          d_lin_convs_ + (size_t)st_i * 3 * lin_c_dim_,
          d_ssm_states_ + (size_t)st_i * nv_loc_ * 16384,
          d_sub_out_, d_lin_in_, d_lin_qkv_, d_lin_bg_, d_lin_vout_, s, csnap, ssnap, nv_loc_);
    } else {
      uint16_t* tbase = d_qsa_tails_ + (size_t)st_i * 1024;
      uint16_t* tsnap = save_snaps ? (d_qtail_snaps_ + (size_t)st_i * kMaxVerify * 1024) : nullptr;
      run_qsa_attention(
          d_sub_in_, d_cos_, d_sin_, d_start_pos_, rows, H, h.idx_budget, eps,
          lw.qsa_in_all, lw.qsa_qn, lw.qsa_kn, lw.qsa_iqn, lw.qsa_ikn, lw.qsa_out,
          d_k_cache_[st_i], d_v_cache_[st_i], d_idx_k_cache_[st_i],
          tbase, tbase + 512, tbase + 768,
          d_sub_out_, d_qsa_in_, d_qsa_q_, d_qsa_iq_, d_qsa_scores_, d_qsa_topk_, nullptr, d_qsa_aout_,
          cfg_.max_seq_len, s, tsnap, nq_loc_, nkv_loc_);
    }
    if (comm_) {
      tp2_allreduce_bf16(comm_->dev(), d_sub_out_, static_cast<size_t>(rows) * H, s);
    }
    launch_hc_inject_add(d_hc_, d_sub_out_, d_inj_w_, d_hc_, rows, H, HC, s);

    run_hyper_connection(
        d_hc_, rows, H, HC, lr, eps,
        lw.mhc_norm, lw.mhc_down, lw.mhc_up, lw.mhc_inj,
        d_sub_in_, d_inj_w_, d_hc_norm_, d_hc_low_, d_hc_up_, s);

    dispatch_moe(lw, rows, s);

    launch_hc_inject_add(d_hc_, d_sub_out_, d_inj_w_, d_hc_, rows, H, HC, s);
  }

  if (run_head) {
    int keep = std::min(rows, (int)kMaxVerify);
    int first = rows - keep;
    Q4_CUDA(cudaMemcpyAsync(
        d_last_hc_, d_hc_ + (size_t)first * HC * H,
        (size_t)keep * HC * H * 2, cudaMemcpyDeviceToDevice, s));

    run_hyper_connection(
        d_last_hc_, keep, H, HC, lr, eps,
        weights_.bf16("hc_mixer.norm"), weights_.bf16("hc_mixer.down"), weights_.bf16("hc_mixer.up"), nullptr,
        d_sub_out_, nullptr, d_hc_norm_, d_hc_low_, d_hc_up_, s);

    run_lm_head(d_sub_out_, keep, d_logits_, s);
  }
}

void QwenEngine::launch_mtp_step(int rows, cudaStream_t s) {
  const auto& h = weights_.hdr();
  if (!h.has_mtp || rows == 0) return;
  const int H = h.hidden_size, HC = h.hc_count, lr = h.hc_lowrank;
  const float eps = h.rms_norm_eps;
  const int qsa_slot = num_qsa_;

  launch_embed_lookup(d_tokens_in_, rows, H, weights_.bf16("embed_tokens"), d_embeds_, s);
  launch_mrope_from_start_pos(
      d_mtp_start_pos_, rows, h.rotary_dim, h.rope_theta,
      h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, s);

  run_mtp_input_fusion(
      d_embeds_, d_mtp_hc_in_, rows, H, HC, eps,
      weights_.bf16("mtp.pre_norm_emb"), weights_.bf16("mtp.pre_norm_hid"),
      weights_.bf16("mtp.fc_emb"), weights_.bf16("mtp.fc_hid"),
      d_mtp_hc_, d_hc_norm_, d_sub_in_, s);

  run_hyper_connection(
      d_mtp_hc_, rows, H, HC, lr, eps,
      mtp_layer_.ahc_norm, mtp_layer_.ahc_down, mtp_layer_.ahc_up, mtp_layer_.ahc_inj,
      d_sub_in_, d_inj_w_, d_hc_norm_, d_hc_low_, d_hc_up_, s);

  uint16_t* tbase = d_qsa_tails_ + (size_t)qsa_slot * 1024;
  run_qsa_attention(
      d_sub_in_, d_cos_, d_sin_, d_mtp_start_pos_, rows, H, h.idx_budget, eps,
      mtp_layer_.qsa_in_all, mtp_layer_.qsa_qn, mtp_layer_.qsa_kn,
      mtp_layer_.qsa_iqn, mtp_layer_.qsa_ikn, mtp_layer_.qsa_out,
      d_k_cache_[qsa_slot], d_v_cache_[qsa_slot], d_idx_k_cache_[qsa_slot],
      tbase, tbase + 512, tbase + 768,
      d_sub_out_, d_qsa_in_, d_qsa_q_, d_qsa_iq_, d_qsa_scores_, d_qsa_topk_, nullptr, d_qsa_aout_,
      cfg_.max_seq_len, s, nullptr, nq_loc_, nkv_loc_);
  if (comm_) {
    tp2_allreduce_bf16(comm_->dev(), d_sub_out_, static_cast<size_t>(rows) * H, s);
  }

  launch_hc_inject_add(d_mtp_hc_, d_sub_out_, d_inj_w_, d_mtp_hc_, rows, H, HC, s);

  run_hyper_connection(
      d_mtp_hc_, rows, H, HC, lr, eps,
      mtp_layer_.mhc_norm, mtp_layer_.mhc_down, mtp_layer_.mhc_up, mtp_layer_.mhc_inj,
      d_sub_in_, d_inj_w_, d_hc_norm_, d_hc_low_, d_hc_up_, s);

  dispatch_moe(mtp_layer_, rows, s);

  launch_hc_inject_add(d_mtp_hc_, d_sub_out_, d_inj_w_, d_mtp_hc_, rows, H, HC, s);

  int keep = std::min(rows, (int)kMaxVerify);
  int first = rows - keep;
  run_hyper_connection(
      d_mtp_hc_ + (size_t)first * HC * H, keep, H, HC, lr, eps,
      weights_.bf16("mtp.hc_mixer.norm"), weights_.bf16("mtp.hc_mixer.down"), weights_.bf16("mtp.hc_mixer.up"),
      nullptr, d_sub_out_, nullptr, d_hc_norm_, d_hc_low_, d_hc_up_, s);

  run_lm_head(d_sub_out_, keep, d_mtp_logits_, s);
}

void QwenEngine::capture_graphs() {
  if (!cfg_.use_cuda_graphs) return;
  const auto& h = weights_.hdr();
  double t0 = monotonic_sec();

  reset_session(true);
  int zero = 0;
  Q4_CUDA(cudaMemcpyAsync(d_start_pos_, &zero, 4, cudaMemcpyHostToDevice, stream_));
  Q4_CUDA(cudaMemcpyAsync(d_mtp_start_pos_, &zero, 4, cudaMemcpyHostToDevice, stream_));
  Q4_CUDA(cudaMemsetAsync(d_tokens_in_, 0, kMaxVerify * sizeof(int32_t), stream_));
  if (h_ple_stage_[0]) std::memset(h_ple_stage_[0], 0, kMaxVerify * ple_loc_ * 2);
  Q4_CUDA(cudaStreamSynchronize(stream_));
  if (comm_) comm_->barrier();

  // Warmup once so lazy kernel dynamic smem attributes are set before graph capture
  launch_embed_lookup(d_tokens_in_, 1, h.hidden_size, weights_.bf16("embed_tokens"), d_embeds_, stream_);
  launch_mrope_from_start_pos(d_start_pos_, 1, h.rotary_dim, h.rope_theta,
                              h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, stream_);
  launch_trunk_and_head(1, 0, false, true, stream_);
  Q4_CUDA(cudaStreamSynchronize(stream_));
  if (comm_) comm_->barrier();

  for (int r = 1; r <= kMaxVerify; ++r) {
    for (int snap = 0; snap < 2; ++snap) {
      if (r == 1 && snap == 1) continue;
      cudaGraph_t g = nullptr;
      Q4_CUDA(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
      launch_embed_lookup(d_tokens_in_, r, h.hidden_size, weights_.bf16("embed_tokens"), d_embeds_, stream_);
      launch_mrope_from_start_pos(d_start_pos_, r, h.rotary_dim, h.rope_theta,
                                  h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, stream_);
      launch_trunk_and_head(r, 0, snap == 1, true, stream_);
      Q4_CUDA(cudaStreamEndCapture(stream_, &g));
      Q4_CUDA(cudaGraphInstantiate(snap ? &main_graph_snaps_[r - 1] : &main_graph_plain_[r - 1], g, 0));
      Q4_CUDA(cudaGraphDestroy(g));
    }
    if (h.has_mtp) {
      cudaGraph_t gm = nullptr;
      Q4_CUDA(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal));
      launch_mtp_step(r, stream_);
      Q4_CUDA(cudaStreamEndCapture(stream_, &gm));
      Q4_CUDA(cudaGraphInstantiate(&mtp_graph_[r - 1], gm, 0));
      Q4_CUDA(cudaGraphDestroy(gm));
    }
  }
  reset_session(true);
  if (comm_) comm_->barrier();
  std::printf("[QwenEngine] Captured %d CUDA graphs (rows 1..4, tp=%u/%u) in %.2f s\n",
              (2 * kMaxVerify - 1) + (h.has_mtp ? kMaxVerify : 0), h.tp_rank, h.eff_tp(), monotonic_sec() - t0);
}

void QwenEngine::init(const EngineConfig& cfg) {
  cfg_ = cfg;
  Q4_CUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
  weights_.load(cfg_.q4w_path, cfg_.verify_crc);
  const auto& h = weights_.hdr();
  if (h.eff_tp() == 2) {
    TwinConfig tc = cfg_.tp_comm;
    tc.enabled = true;
    tc.rank = static_cast<int>(h.tp_rank);
    size_t max_r = std::max<size_t>(cfg_.prefill_chunk_size, 16);
    tc.cap = std::max<size_t>(tc.cap, max_r * h.hidden_size * 2ULL);
    comm_ = std::make_unique<TwinComm>(tc);
  }
  if (h.ple_layer_idx >= 0) {
    Q4_CHECK(!cfg_.ple_path.empty(), "PLE enabled in model but --ple path is empty");
    std::string pp = "L" + std::to_string(h.ple_layer_idx) + ".ple";
    const int64_t* mult = weights_.i64(pp + ".multipliers");
    bool ple_fp8 = h.ple_is_fp8 != 0;
    uint16_t ws_bf16 = ple_fp8 ? weights_.bf16(pp + ".weight_scale")[0] : 0x3f80U;
    ple_.init(cfg_.ple_path, mult, h.ngram_vocab_base, h.eos_token_id,
              cfg_.ple_cache_bytes, ple_fp8, ws_bf16, cfg_.ple_ram_resident,
              h.eff_tp(), h.tp_rank);
  }
  bind_weights();
  allocate_buffers();
  capture_graphs();
  reset_session(true);
  init_done_ = true;
}

void QwenEngine::reset_session(bool clear_snapshots) {
  if (comm_ && comm_->rank() == 0 && init_done_ && !in_top_op_) {
    uint32_t op = static_cast<uint32_t>(RpcOp::kResetSession);
    uint8_t clr = clear_snapshots ? 1 : 0;
    comm_->send_bytes(&op, sizeof(op));
    comm_->send_bytes(&clr, sizeof(clr));
  }
  const auto& h = weights_.hdr();
  cur_pos_ = 0;
  mtp_pos_ = 0;
  mrope_delta_ = 0;
  if (h.ple_layer_idx >= 0) ple_ctx_ = ple_.initial_state();
  committed_tokens_.clear();
  std::fill(h_seen_counts_.begin(), h_seen_counts_.end(), 0);
  int total_qsa = num_qsa_ + (h.has_mtp ? 1 : 0);
  Q4_CUDA(cudaMemsetAsync(d_qsa_tails_, 0, (size_t)total_qsa * 1024 * 2, stream_));
  if (num_lin_ > 0) {
    Q4_CUDA(cudaMemsetAsync(d_ssm_states_, 0, (size_t)num_lin_ * nv_loc_ * 16384 * sizeof(float), stream_));
    Q4_CUDA(cudaMemsetAsync(d_lin_convs_, 0, (size_t)num_lin_ * 3 * lin_c_dim_ * 2, stream_));
  }
  if (h.ple_layer_idx >= 0) {
    Q4_CUDA(cudaMemsetAsync(d_ple_conv_, 0, 9 * h.hc_count * h.hidden_size * 2, stream_));
  }
  Q4_CUDA(cudaStreamSynchronize(stream_));
  if (clear_snapshots) snapshots_.clear();
}

void QwenEngine::restore_verify_snapshot(int snap_idx) {
  const auto& h = weights_.hdr();
  for (int i = 0; i < num_lin_; ++i) {
    Q4_CUDA(cudaMemcpyAsync(
        d_ssm_states_ + (size_t)i * nv_loc_ * 16384,
        d_ssm_snaps_ + ((size_t)i * kMaxVerify + snap_idx) * nv_loc_ * 16384,
        (size_t)nv_loc_ * 16384 * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
    Q4_CUDA(cudaMemcpyAsync(
        d_lin_convs_ + (size_t)i * 3 * lin_c_dim_,
        d_lconv_snaps_ + ((size_t)i * kMaxVerify + snap_idx) * 3 * lin_c_dim_,
        (size_t)3 * lin_c_dim_ * 2, cudaMemcpyDeviceToDevice, stream_));
  }
  if (h.ple_layer_idx >= 0) {
    size_t pbytes = 9 * h.hc_count * h.hidden_size * 2;
    Q4_CUDA(cudaMemcpyAsync(
        d_ple_conv_, d_pconv_snaps_ + (size_t)snap_idx * 9 * h.hc_count * h.hidden_size,
        pbytes, cudaMemcpyDeviceToDevice, stream_));
  }
  for (int q = 0; q < num_qsa_; ++q) {
    Q4_CUDA(cudaMemcpyAsync(
        d_qsa_tails_ + (size_t)q * 1024,
        d_qtail_snaps_ + ((size_t)q * kMaxVerify + snap_idx) * 1024,
        1024 * 2, cudaMemcpyDeviceToDevice, stream_));
  }
}

void QwenEngine::save_prefix_snapshot(const std::vector<int32_t>& tokens_so_far) {
  if (tokens_so_far.empty()) return;
  for (const auto& s : snapshots_) {
    if (s.tokens == tokens_so_far) return;
  }
  if (snapshots_.size() >= 8) snapshots_.erase(snapshots_.begin());

  const auto& h = weights_.hdr();
  int total_qsa = num_qsa_ + (h.has_mtp ? 1 : 0);
  PrefixSnapshot snap;
  snap.tokens = tokens_so_far;
  snap.mrope_delta = mrope_delta_;
  snap.mtp_synced_pos = mtp_pos_;
  snap.ple_ctx = ple_ctx_;
  if (num_lin_ > 0) {
    snap.host_ssm.resize((size_t)num_lin_ * nv_loc_ * 16384);
    snap.host_lconv.resize((size_t)num_lin_ * 3 * lin_c_dim_);
    Q4_CUDA(cudaMemcpyAsync(snap.host_ssm.data(), d_ssm_states_, snap.host_ssm.size() * 4, cudaMemcpyDeviceToHost, stream_));
    Q4_CUDA(cudaMemcpyAsync(snap.host_lconv.data(), d_lin_convs_, snap.host_lconv.size() * 2, cudaMemcpyDeviceToHost, stream_));
  }
  if (h.ple_layer_idx >= 0) {
    snap.host_pconv.resize(9 * h.hc_count * h.hidden_size);
    Q4_CUDA(cudaMemcpyAsync(snap.host_pconv.data(), d_ple_conv_, snap.host_pconv.size() * 2, cudaMemcpyDeviceToHost, stream_));
  }
  snap.host_qtail.resize((size_t)total_qsa * 1024);
  Q4_CUDA(cudaMemcpyAsync(snap.host_qtail.data(), d_qsa_tails_, snap.host_qtail.size() * 2, cudaMemcpyDeviceToHost, stream_));
  snap.last_hc.resize(h.hc_count * h.hidden_size);
  Q4_CUDA(cudaMemcpyAsync(snap.last_hc.data(), d_last_hc_, snap.last_hc.size() * 2, cudaMemcpyDeviceToHost, stream_));

  int n_tok = static_cast<int>(tokens_so_far.size());
  snap.host_k.resize(total_qsa);
  snap.host_v.resize(total_qsa);
  snap.host_ik.resize(total_qsa);
  for (int q = 0; q < total_qsa; ++q) {
    int qlen = (q < num_qsa_) ? n_tok : mtp_pos_;
    if (qlen <= 0) continue;
    snap.host_k[q].resize((size_t)qlen * qsa_kv_elems_);
    snap.host_v[q].resize((size_t)qlen * qsa_kv_elems_);
    Q4_CUDA(cudaMemcpyAsync(snap.host_k[q].data(), d_k_cache_[q], snap.host_k[q].size() * 2, cudaMemcpyDeviceToHost, stream_));
    Q4_CUDA(cudaMemcpyAsync(snap.host_v[q].data(), d_v_cache_[q], snap.host_v[q].size() * 2, cudaMemcpyDeviceToHost, stream_));
    int n_blk = qlen >> 2;
    if (n_blk > 0) {
      snap.host_ik[q].resize((size_t)n_blk * 128);
      Q4_CUDA(cudaMemcpyAsync(snap.host_ik[q].data(), d_idx_k_cache_[q], snap.host_ik[q].size() * 2, cudaMemcpyDeviceToHost, stream_));
    }
  }
  Q4_CUDA(cudaStreamSynchronize(stream_));
  snapshots_.push_back(std::move(snap));
}

int QwenEngine::try_restore_prefix_snapshot(const std::vector<int32_t>& prompt_tokens) {
  int best_idx = -1;
  size_t best_len = 0;
  for (int i = 0; i < static_cast<int>(snapshots_.size()); ++i) {
    const auto& s = snapshots_[i];
    if (s.tokens.size() < prompt_tokens.size() && s.tokens.size() > best_len) {
      if (std::equal(s.tokens.begin(), s.tokens.end(), prompt_tokens.begin())) {
        best_len = s.tokens.size();
        best_idx = i;
      }
    }
  }
  if (best_idx < 0) {
    reset_session(false);
    return 0;
  }

  const auto& snap = snapshots_[best_idx];
  cur_pos_ = static_cast<int>(snap.tokens.size());
  mtp_pos_ = snap.mtp_synced_pos;
  mrope_delta_ = snap.mrope_delta;
  ple_ctx_ = snap.ple_ctx;
  committed_tokens_ = snap.tokens;
  std::fill(h_seen_counts_.begin(), h_seen_counts_.end(), 0);
  for (int32_t t : committed_tokens_) h_seen_counts_[t]++;

  if (!snap.host_ssm.empty()) {
    Q4_CUDA(cudaMemcpyAsync(d_ssm_states_, snap.host_ssm.data(), snap.host_ssm.size() * 4, cudaMemcpyHostToDevice, stream_));
    Q4_CUDA(cudaMemcpyAsync(d_lin_convs_, snap.host_lconv.data(), snap.host_lconv.size() * 2, cudaMemcpyHostToDevice, stream_));
  }
  if (!snap.host_pconv.empty()) {
    Q4_CUDA(cudaMemcpyAsync(d_ple_conv_, snap.host_pconv.data(), snap.host_pconv.size() * 2, cudaMemcpyHostToDevice, stream_));
  }
  Q4_CUDA(cudaMemcpyAsync(d_qsa_tails_, snap.host_qtail.data(), snap.host_qtail.size() * 2, cudaMemcpyHostToDevice, stream_));
  Q4_CUDA(cudaMemcpyAsync(d_last_hc_, snap.last_hc.data(), snap.last_hc.size() * 2, cudaMemcpyHostToDevice, stream_));
  for (size_t q = 0; q < snap.host_k.size(); ++q) {
    if (!snap.host_k[q].empty()) {
      Q4_CUDA(cudaMemcpyAsync(d_k_cache_[q], snap.host_k[q].data(), snap.host_k[q].size() * 2, cudaMemcpyHostToDevice, stream_));
      Q4_CUDA(cudaMemcpyAsync(d_v_cache_[q], snap.host_v[q].data(), snap.host_v[q].size() * 2, cudaMemcpyHostToDevice, stream_));
    }
    if (!snap.host_ik[q].empty()) {
      Q4_CUDA(cudaMemcpyAsync(d_idx_k_cache_[q], snap.host_ik[q].data(), snap.host_ik[q].size() * 2, cudaMemcpyHostToDevice, stream_));
    }
  }
  Q4_CUDA(cudaStreamSynchronize(stream_));
  return cur_pos_;
}

void QwenEngine::run_VerifyOrDecodeRows(const int32_t* h_toks, int rows, int start_pos, bool save_snaps) {
  const auto& h = weights_.hdr();
  int eff_pos = start_pos + static_cast<int>(mrope_delta_);
  if (h.ple_layer_idx >= 0) {
    ple_.start_async(h_toks, rows, ple_ctx_, h_ple_stage_[0]);
  }
  Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, h_toks, rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
  Q4_CUDA(cudaMemcpyAsync(d_start_pos_, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

  if (h.ple_layer_idx >= 0) {
    ple_.wait();
  }

  cudaGraphExec_t g = save_snaps ? main_graph_snaps_[rows - 1] : main_graph_plain_[rows - 1];
  if (cfg_.use_cuda_graphs && g != nullptr && mrope_delta_ == 0) {
    Q4_CUDA(cudaGraphLaunch(g, stream_));
  } else {
    launch_embed_lookup(d_tokens_in_, rows, h.hidden_size, weights_.bf16("embed_tokens"), d_embeds_, stream_);
    if (mrope_delta_ == 0) {
      launch_mrope_from_start_pos(d_start_pos_, rows, h.rotary_dim, h.rope_theta,
                                  h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, stream_);
    } else {
      std::vector<int32_t> p3(3 * rows);
      for (int r = 0; r < rows; ++r) p3[r] = p3[rows + r] = p3[2 * rows + r] = eff_pos + r;
      Q4_CUDA(cudaMemcpyAsync(d_pos_3d_, p3.data(), p3.size() * 4, cudaMemcpyHostToDevice, stream_));
      launch_mrope_3d(d_pos_3d_, rows, h.rotary_dim, h.rope_theta,
                      h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, stream_);
    }
    launch_trunk_and_head(rows, 0, save_snaps, true, stream_);
  }
}

GenerationStats QwenEngine::generate(
    const std::vector<int32_t>& prompt_tokens,
    const SamplingParams& sampling,
    int max_new_tokens,
    int mtp_drafts,
    const std::vector<int32_t>& stop_token_ids,
    const std::function<bool(int32_t)>& on_token,
    const MultimodalInput* mm,
    bool allow_prefix_cache) {
  ScopedFlag top_guard(in_top_op_);
  const bool has_mm = (mm != nullptr && !mm->patches_bf16.empty());
  if (comm_ && comm_->rank() == 0) {
    uint32_t op = static_cast<uint32_t>(RpcOp::kGenerate);
    int32_t meta[4] = {max_new_tokens, mtp_drafts, allow_prefix_cache ? 1 : 0, has_mm ? 1 : 0};
    comm_->send_bytes(&op, sizeof(op));
    send_vec(*comm_, prompt_tokens);
    comm_->send_bytes(&sampling, sizeof(sampling));
    comm_->send_bytes(meta, sizeof(meta));
    send_vec(*comm_, stop_token_ids);
    if (has_mm) {
      send_vec(*comm_, mm->grid_thw);
      send_vec(*comm_, mm->mm_token_types);
      send_vec(*comm_, mm->patches_bf16);
    }
  }

  GenerationStats st{};
  const auto& h = weights_.hdr();
  Q4_CHECK(!prompt_tokens.empty(), "Prompt tokens cannot be empty");
  Q4_CHECK((int)prompt_tokens.size() + max_new_tokens <= cfg_.max_seq_len,
           "Request (%zu + %d) exceeds max_seq_len (%d)",
           prompt_tokens.size(), max_new_tokens, cfg_.max_seq_len);

  if (!h.has_mtp) mtp_drafts = 0;
  mtp_drafts = std::clamp(mtp_drafts, 0, kMaxVerify - 1);

  double t_start = monotonic_sec();

  int start_idx = 0;
  if (allow_prefix_cache && !has_mm) {
    start_idx = try_restore_prefix_snapshot(prompt_tokens);
  } else {
    reset_session(has_mm);
  }
  st.prompt_tokens = static_cast<int>(prompt_tokens.size());
  st.cached_prefix_tokens = start_idx;

  std::vector<uint16_t> h_mm_embeds;
  std::vector<int32_t> full_pos_3d;
  if (has_mm) {
    int total_patches = static_cast<int>(mm->patches_bf16.size() / (3 * 2 * 16 * 16));
    int merged_vis_toks = total_patches / (h.vision_merge_size * h.vision_merge_size);
    uint16_t *d_patches = nullptr, *d_vis_out = nullptr;
    Q4_CUDA(cudaMalloc(&d_patches, mm->patches_bf16.size() * 2));
    Q4_CUDA(cudaMalloc(&d_vis_out, (size_t)merged_vis_toks * h.hidden_size * 2));
    Q4_CUDA(cudaMemcpyAsync(d_patches, mm->patches_bf16.data(), mm->patches_bf16.size() * 2, cudaMemcpyHostToDevice, stream_));
    run_vision_encoder(weights_, d_patches, mm->grid_thw.data(),
                       static_cast<int>(mm->grid_thw.size() / 3), d_vis_out, stream_);
    h_mm_embeds.resize((size_t)merged_vis_toks * h.hidden_size);
    Q4_CUDA(cudaMemcpy(h_mm_embeds.data(), d_vis_out, h_mm_embeds.size() * 2, cudaMemcpyDeviceToHost));
    cudaFree(d_patches);
    cudaFree(d_vis_out);

    int S = static_cast<int>(prompt_tokens.size());
    full_pos_3d.resize(3 * S, 0);
    int cur_p = 0, grid_idx = 0;
    for (int i = 0; i < S;) {
      uint8_t mtype = (i < (int)mm->mm_token_types.size()) ? mm->mm_token_types[i] : 0;
      int j = i + 1;
      while (j < S && ((j < (int)mm->mm_token_types.size()) ? mm->mm_token_types[j] : 0) == mtype) j++;
      if (mtype == 0) {
        for (int k = i; k < j; ++k) {
          full_pos_3d[0 * S + k] = full_pos_3d[1 * S + k] = full_pos_3d[2 * S + k] = cur_p++;
        }
      } else {
        int gt = mm->grid_thw[grid_idx * 3 + 0];
        int gh = mm->grid_thw[grid_idx * 3 + 1] / (int)h.vision_merge_size;
        int gw = mm->grid_thw[grid_idx * 3 + 2] / (int)h.vision_merge_size;
        grid_idx++;
        int k = i;
        for (int t = 0; t < gt; ++t) {
          for (int r = 0; r < gh; ++r) {
            for (int c = 0; c < gw; ++c) {
              if (k < j) {
                full_pos_3d[0 * S + k] = cur_p + t;
                full_pos_3d[1 * S + k] = cur_p + r;
                full_pos_3d[2 * S + k] = cur_p + c;
                k++;
              }
            }
          }
        }
        cur_p += std::max(gh, gw);
      }
      i = j;
    }
    int max_p = 0;
    for (int v : full_pos_3d) max_p = std::max(max_p, v);
    mrope_delta_ = int64_t(max_p + 1) - int64_t(S);
  }

  // ---- Chunked Prefill --------------------------------------------------------------------------
  const int P = static_cast<int>(prompt_tokens.size());
  const int chunk_sz = cfg_.prefill_chunk_size;
  int vis_scatter_cursor = 0;

  int first_len = std::min(chunk_sz, P - start_idx);
  if (h.ple_layer_idx >= 0 && first_len > 0) {
    ple_.start_async(prompt_tokens.data() + start_idx, first_len, ple_ctx_, h_ple_stage_[0]);
  }

  int slot = 0;
  for (int off = start_idx; off < P; off += chunk_sz) {
    int clen = std::min(chunk_sz, P - off);
    bool is_last_chunk = (off + clen == P);

    if (h.ple_layer_idx >= 0) {
      ple_.wait();
      if (!is_last_chunk) {
        int next_off = off + clen;
        int next_len = std::min(chunk_sz, P - next_off);
        ple_.start_async(prompt_tokens.data() + next_off, next_len, ple_ctx_, h_ple_stage_[slot ^ 1]);
      }
    }

    if (mtp_drafts > 0 && off > 0 && mtp_pos_ == off - 1) {
      int mpos = off - 1;
      Q4_CUDA(cudaMemcpyAsync(d_mtp_start_pos_, &mpos, 4, cudaMemcpyHostToDevice, stream_));
      Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, &prompt_tokens[off], 4, cudaMemcpyHostToDevice, stream_));
      Q4_CUDA(cudaMemcpyAsync(d_mtp_hc_in_, d_last_hc_, h.hc_count * h.hidden_size * 2, cudaMemcpyDeviceToDevice, stream_));
      launch_mtp_step(1, stream_);
      mtp_pos_ = off;
    }

    Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, prompt_tokens.data() + off, clen * 4, cudaMemcpyHostToDevice, stream_));
    Q4_CUDA(cudaMemcpyAsync(d_start_pos_, &off, 4, cudaMemcpyHostToDevice, stream_));
    launch_embed_lookup(d_tokens_in_, clen, h.hidden_size, weights_.bf16("embed_tokens"), d_embeds_, stream_);

    if (has_mm) {
      for (int r = 0; r < clen; ++r) {
        uint32_t tid = static_cast<uint32_t>(prompt_tokens[off + r]);
        if (tid == h.image_token_id || tid == h.video_token_id) {
          Q4_CUDA(cudaMemcpyAsync(
              d_embeds_ + (size_t)r * h.hidden_size,
              h_mm_embeds.data() + (size_t)(vis_scatter_cursor++) * h.hidden_size,
              h.hidden_size * 2, cudaMemcpyHostToDevice, stream_));
        }
      }
      int S = P;
      std::vector<int32_t> chunk_p3(3 * clen);
      for (int d = 0; d < 3; ++d) {
        std::memcpy(chunk_p3.data() + d * clen, full_pos_3d.data() + d * S + off, clen * 4);
      }
      Q4_CUDA(cudaMemcpyAsync(d_pos_3d_, chunk_p3.data(), chunk_p3.size() * 4, cudaMemcpyHostToDevice, stream_));
      launch_mrope_3d(d_pos_3d_, clen, h.rotary_dim, h.rope_theta,
                      h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, stream_);
    } else {
      launch_mrope_from_start_pos(d_start_pos_, clen, h.rotary_dim, h.rope_theta,
                                  h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, stream_);
    }

    launch_trunk_and_head(clen, slot, false, is_last_chunk, stream_);

    if (!is_last_chunk) {
      Q4_CUDA(cudaMemcpyAsync(
          d_last_hc_, d_hc_ + (size_t)(clen - 1) * h.hc_count * h.hidden_size,
          h.hc_count * h.hidden_size * 2, cudaMemcpyDeviceToDevice, stream_));
    }

    if (mtp_drafts > 0 && clen > 1) {
      int m_rows = clen - 1;
      int m_start = off;
      Q4_CUDA(cudaMemcpyAsync(d_mtp_start_pos_, &m_start, 4, cudaMemcpyHostToDevice, stream_));
      Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, prompt_tokens.data() + off + 1, m_rows * 4, cudaMemcpyHostToDevice, stream_));
      Q4_CUDA(cudaMemcpyAsync(d_mtp_hc_in_, d_hc_, (size_t)m_rows * h.hc_count * h.hidden_size * 2, cudaMemcpyDeviceToDevice, stream_));
      launch_mtp_step(m_rows, stream_);
      mtp_pos_ = off + m_rows;
    }

    Q4_CUDA(cudaStreamSynchronize(stream_));
    slot ^= 1;
  }

  cur_pos_ = P;
  committed_tokens_ = prompt_tokens;
  for (int i = start_idx; i < P; ++i) h_seen_counts_[prompt_tokens[i]]++;

  bool need_penalties = (sampling.repetition_penalty != 1.0f || sampling.presence_penalty != 0.0f);
  if (need_penalties) {
    Q4_CUDA(cudaMemcpyAsync(d_seen_counts_, h_seen_counts_.data(), h.vocab_size * 4, cudaMemcpyHostToDevice, stream_));
  }

  if (allow_prefix_cache && !has_mm) {
    int last_chunk_len = P - ((P - start_idx - 1) / chunk_sz) * chunk_sz - start_idx;
    int keep = std::min(last_chunk_len, (int)kMaxVerify);
    if (keep > 1) {
      Q4_CUDA(cudaMemcpyAsync(
          d_last_hc_, d_last_hc_ + (size_t)(keep - 1) * h.hc_count * h.hidden_size,
          h.hc_count * h.hidden_size * 2, cudaMemcpyDeviceToDevice, stream_));
      Q4_CUDA(cudaStreamSynchronize(stream_));
    }
    save_prefix_snapshot(committed_tokens_);
  } else {
    int last_chunk_len = P - ((P - start_idx - 1) / chunk_sz) * chunk_sz - start_idx;
    int keep = std::min(last_chunk_len, (int)kMaxVerify);
    if (keep > 1) {
      Q4_CUDA(cudaMemcpyAsync(
          d_last_hc_, d_last_hc_ + (size_t)(keep - 1) * h.hc_count * h.hidden_size,
          h.hc_count * h.hidden_size * 2, cudaMemcpyDeviceToDevice, stream_));
    }
  }

  int last_chunk_len = P - ((P - start_idx - 1) / chunk_sz) * chunk_sz - start_idx;
  int last_logit_row = std::min(last_chunk_len, (int)kMaxVerify) - 1;
  uint64_t step_nonce = 1;
  launch_sample_single(
      d_logits_ + (size_t)last_logit_row * h.vocab_size, h.vocab_size,
      need_penalties ? d_seen_counts_ : nullptr, sampling, step_nonce++,
      d_sample_tok_, nullptr, d_sample_scratch_, stream_);
  int32_t pending_tok = 0;
  Q4_CUDA(cudaMemcpyAsync(&pending_tok, d_sample_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
  Q4_CUDA(cudaStreamSynchronize(stream_));

  double t_prefill_done = monotonic_sec();
  st.prefill_ms = (t_prefill_done - t_start) * 1e3;
  st.ttft_ms = st.prefill_ms;

  auto is_stop = [&](int32_t t) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), t) != stop_token_ids.end();
  };

  auto emit_token = [&](int32_t tok) -> bool {
    committed_tokens_.push_back(tok);
    h_seen_counts_[tok]++;
    if (need_penalties) {
      Q4_CUDA(cudaMemcpyAsync(d_seen_counts_ + tok, &h_seen_counts_[tok], 4, cudaMemcpyHostToDevice, stream_));
    }
    st.generated_tokens++;
    if (is_stop(tok)) return false;
    if (on_token && !on_token(tok)) return false;
    return st.generated_tokens < max_new_tokens;
  };

  if (max_new_tokens <= 0) return st;
  if (!emit_token(pending_tok)) {
    return st;
  }

  // ---- Autoregressive / MTP Speculative Decode Loop --------------------------------------------
  std::vector<int32_t> mtp_teacher_toks = {pending_tok};
  double t_dec_start = monotonic_sec();
  bool keep_going = true;

  while (keep_going && st.generated_tokens < max_new_tokens && cur_pos_ + mtp_drafts + 1 < cfg_.max_seq_len) {
    st.decode_steps++;

    if (mtp_drafts == 0) {
      run_VerifyOrDecodeRows(&pending_tok, 1, cur_pos_, false);
      cur_pos_ += 1;
      launch_sample_single(
          d_logits_, h.vocab_size, need_penalties ? d_seen_counts_ : nullptr,
          sampling, step_nonce++, d_sample_tok_, nullptr, d_sample_scratch_, stream_);
      Q4_CUDA(cudaMemcpyAsync(&pending_tok, d_sample_tok_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
      Q4_CUDA(cudaStreamSynchronize(stream_));
      keep_going = emit_token(pending_tok);
      continue;
    }

    int max_rem = max_new_tokens - st.generated_tokens;
    int k = std::min(mtp_drafts, max_rem);
    int32_t draft_toks[kMaxVerify];

    int n_tf = static_cast<int>(mtp_teacher_toks.size());
    Q4_CUDA(cudaMemcpyAsync(d_mtp_start_pos_, &mtp_pos_, 4, cudaMemcpyHostToDevice, stream_));
    Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, mtp_teacher_toks.data(), n_tf * 4, cudaMemcpyHostToDevice, stream_));
    Q4_CUDA(cudaMemcpyAsync(
        d_mtp_hc_in_, d_last_hc_, (size_t)n_tf * h.hc_count * h.hidden_size * 2,
        cudaMemcpyDeviceToDevice, stream_));

    if (cfg_.use_cuda_graphs && mtp_graph_[n_tf - 1] != nullptr && mrope_delta_ == 0) {
      Q4_CUDA(cudaGraphLaunch(mtp_graph_[n_tf - 1], stream_));
    } else {
      launch_mtp_step(n_tf, stream_);
    }

    int mtp_qsa_slot = num_qsa_;
    Q4_CUDA(cudaMemcpyAsync(
        d_mtp_tail_backup_, d_qsa_tails_ + (size_t)mtp_qsa_slot * 1024,
        1024 * 2, cudaMemcpyDeviceToDevice, stream_));
    int committed_mtp_pos = mtp_pos_ + n_tf;

    launch_sample_single(
        d_mtp_logits_ + (size_t)(n_tf - 1) * h.vocab_size, h.vocab_size,
        need_penalties ? d_seen_counts_ : nullptr,
        sampling, step_nonce + 500ULL, d_sample_tok_, d_draft_probs_, d_sample_scratch_, stream_);
    Q4_CUDA(cudaMemcpyAsync(&draft_toks[0], d_sample_tok_, 4, cudaMemcpyDeviceToHost, stream_));
    Q4_CUDA(cudaStreamSynchronize(stream_));

    for (int d = 1; d < k; ++d) {
      int d_pos = committed_mtp_pos + (d - 1);
      int prev_row = (d == 1) ? (n_tf - 1) : 0;
      Q4_CUDA(cudaMemcpyAsync(d_mtp_start_pos_, &d_pos, 4, cudaMemcpyHostToDevice, stream_));
      Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, &draft_toks[d - 1], 4, cudaMemcpyHostToDevice, stream_));
      Q4_CUDA(cudaMemcpyAsync(
          d_mtp_hc_in_, d_mtp_hc_ + (size_t)prev_row * h.hc_count * h.hidden_size,
          h.hc_count * h.hidden_size * 2, cudaMemcpyDeviceToDevice, stream_));
      if (cfg_.use_cuda_graphs && mtp_graph_[0] != nullptr && mrope_delta_ == 0) {
        Q4_CUDA(cudaGraphLaunch(mtp_graph_[0], stream_));
      } else {
        launch_mtp_step(1, stream_);
      }
      launch_sample_single(
          d_mtp_logits_, h.vocab_size, need_penalties ? d_seen_counts_ : nullptr,
          sampling, step_nonce + 500ULL + d, d_sample_tok_,
          d_draft_probs_ + (size_t)d * h.vocab_size, d_sample_scratch_, stream_);
      Q4_CUDA(cudaMemcpyAsync(&draft_toks[d], d_sample_tok_, 4, cudaMemcpyDeviceToHost, stream_));
      Q4_CUDA(cudaStreamSynchronize(stream_));
    }
    st.drafts_proposed += k;

    int32_t verify_in[kMaxVerify];
    verify_in[0] = pending_tok;
    for (int d = 0; d < k; ++d) verify_in[1 + d] = draft_toks[d];

    PLEContextState ple_before_verify = ple_ctx_;
    run_VerifyOrDecodeRows(verify_in, k + 1, cur_pos_, /*save_snaps=*/true);

    int acc = 0;
    int32_t bonus_tok = 0;
    verify_speculative_step(
        d_logits_, d_draft_probs_, draft_toks, k, h.vocab_size,
        need_penalties ? d_seen_counts_ : nullptr, sampling, step_nonce,
        &acc, &bonus_tok, d_sample_scratch_, nullptr, d_sample_tok_, stream_);
    step_nonce += 10000ULL;
    st.drafts_accepted += acc;

    mtp_teacher_toks.clear();
    int stopped_draft = -1;
    for (int d = 0; d < acc; ++d) {
      mtp_teacher_toks.push_back(draft_toks[d]);
      if (!emit_token(draft_toks[d])) {
        keep_going = false;
        stopped_draft = d;
        break;
      }
    }

    Q4_CUDA(cudaMemcpyAsync(
        d_qsa_tails_ + (size_t)mtp_qsa_slot * 1024, d_mtp_tail_backup_,
        1024 * 2, cudaMemcpyDeviceToDevice, stream_));
    mtp_pos_ = committed_mtp_pos;

    if (stopped_draft >= 0) {
      int snap_row = stopped_draft + 1;
      if (snap_row < k) {
        restore_verify_snapshot(snap_row);
      }
      if (h.ple_layer_idx >= 0 && snap_row < k) {
        uint64_t dummy_rows[16 * kMaxVerify];
        ple_ctx_ = ple_before_verify;
        ple_.compute_row_ids(verify_in, snap_row + 1, ple_ctx_, dummy_rows);
      }
      int n_m = static_cast<int>(mtp_teacher_toks.size());
      if (n_m > 0 && h.has_mtp) {
        Q4_CUDA(cudaMemcpyAsync(d_mtp_start_pos_, &mtp_pos_, 4, cudaMemcpyHostToDevice, stream_));
        Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, mtp_teacher_toks.data(), n_m * 4, cudaMemcpyHostToDevice, stream_));
        Q4_CUDA(cudaMemcpyAsync(d_mtp_hc_in_, d_last_hc_, (size_t)n_m * h.hc_count * h.hidden_size * 2,
                                cudaMemcpyDeviceToDevice, stream_));
        launch_mtp_step(n_m, stream_);
        mtp_pos_ += n_m;
      }
      Q4_CUDA(cudaMemcpyAsync(
          d_last_hc_, d_last_hc_ + (size_t)snap_row * h.hc_count * h.hidden_size,
          h.hc_count * h.hidden_size * 2, cudaMemcpyDeviceToDevice, stream_));
      cur_pos_ += (snap_row + 1);
      mtp_teacher_toks.clear();
    } else {
      if (acc < k) {
        restore_verify_snapshot(acc);
        if (h.ple_layer_idx >= 0) {
          uint64_t dummy_rows[16 * kMaxVerify];
          ple_ctx_ = ple_before_verify;
          ple_.compute_row_ids(verify_in, acc + 1, ple_ctx_, dummy_rows);
        }
      }
      cur_pos_ += (acc + 1);
      pending_tok = bonus_tok;
      mtp_teacher_toks.push_back(pending_tok);
      keep_going = emit_token(pending_tok);
    }
  }

  Q4_CUDA(cudaStreamSynchronize(stream_));
  st.decode_ms = (monotonic_sec() - t_dec_start) * 1e3;

  if (allow_prefix_cache && !has_mm) {
    int rem = static_cast<int>(committed_tokens_.size()) - cur_pos_;
    if (rem == 0) {
      save_prefix_snapshot(committed_tokens_);
    } else if (rem > 0 && rem <= kMaxVerify && cur_pos_ + rem < cfg_.max_seq_len) {
      if (mtp_drafts > 0 && h.has_mtp) {
        int n_tf = static_cast<int>(mtp_teacher_toks.size());
        if (n_tf > 0 && n_tf <= kMaxVerify) {
          Q4_CUDA(cudaMemcpyAsync(d_mtp_start_pos_, &mtp_pos_, 4, cudaMemcpyHostToDevice, stream_));
          Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, mtp_teacher_toks.data(), n_tf * 4, cudaMemcpyHostToDevice, stream_));
          Q4_CUDA(cudaMemcpyAsync(d_mtp_hc_in_, d_last_hc_, (size_t)n_tf * h.hc_count * h.hidden_size * 2,
                                  cudaMemcpyDeviceToDevice, stream_));
          launch_mtp_step(n_tf, stream_);
          mtp_pos_ += n_tf;
        }
      }
      run_VerifyOrDecodeRows(committed_tokens_.data() + cur_pos_, rem, cur_pos_, false);
      if (rem > 1) {
        Q4_CUDA(cudaMemcpyAsync(
            d_last_hc_, d_last_hc_ + (size_t)(rem - 1) * h.hc_count * h.hidden_size,
            h.hc_count * h.hidden_size * 2, cudaMemcpyDeviceToDevice, stream_));
      }
      cur_pos_ += rem;
      Q4_CUDA(cudaStreamSynchronize(stream_));
      save_prefix_snapshot(committed_tokens_);
    }
  }

  return st;
}

void QwenEngine::debug_prefill_with_dumps(
    const std::vector<int32_t>& tokens,
    std::vector<std::vector<uint16_t>>* out_layer_hc,
    std::vector<std::vector<int32_t>>* out_layer_topi,
    std::vector<std::vector<int32_t>>* out_layer_qsa_topk,
    std::vector<uint16_t>* out_final_hidden,
    std::vector<uint16_t>* out_last_logits,
    std::vector<uint16_t>* out_mtp_last_logits) {
  ScopedFlag top_guard(in_top_op_);
  if (comm_ && comm_->rank() == 0) {
    uint32_t op = static_cast<uint32_t>(RpcOp::kDebugPrefill);
    uint8_t want_mtp = (out_mtp_last_logits != nullptr) ? 1 : 0;
    comm_->send_bytes(&op, sizeof(op));
    send_vec(*comm_, tokens);
    comm_->send_bytes(&want_mtp, sizeof(want_mtp));
  }

  reset_session(true);
  const auto& h = weights_.hdr();
  const int rows = static_cast<int>(tokens.size());
  const int H = h.hidden_size, HC = h.hc_count, lr = h.hc_lowrank;
  const float eps = h.rms_norm_eps;

  if (h.ple_layer_idx >= 0) {
    ple_.gather_sync(tokens.data(), rows, ple_ctx_, h_ple_stage_[0]);
  }
  int zero = 0;
  Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, tokens.data(), rows * 4, cudaMemcpyHostToDevice, stream_));
  Q4_CUDA(cudaMemcpyAsync(d_start_pos_, &zero, 4, cudaMemcpyHostToDevice, stream_));
  launch_embed_lookup(d_tokens_in_, rows, H, weights_.bf16("embed_tokens"), d_embeds_, stream_);
  launch_mrope_from_start_pos(d_start_pos_, rows, h.rotary_dim, h.rope_theta,
                              h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, stream_);
  launch_hc_repeat(d_embeds_, rows, H, HC, d_hc_, stream_);

  if (out_layer_hc) out_layer_hc->resize(h.num_layers);
  if (out_layer_topi) out_layer_topi->resize(h.num_layers);
  if (out_layer_qsa_topk) out_layer_qsa_topk->resize(h.num_layers);

  for (uint32_t l = 0; l < h.num_layers; ++l) {
    const auto& lw = layers_[l];
    int st_i = layer_state_idx_[l];
    if ((int32_t)l == h.ple_layer_idx) {
      if (comm_) {
        Q4_CUDA(cudaMemcpyAsync(d_ple_emb_local_, h_ple_stage_[0],
                                (size_t)rows * ple_loc_ * 2, cudaMemcpyHostToDevice, stream_));
        tp2_allgather_rows_bf16(comm_->dev(), d_ple_emb_local_, d_ple_emb_, rows, ple_loc_, stream_);
      } else {
        Q4_CUDA(cudaMemcpyAsync(d_ple_emb_, h_ple_stage_[0],
                                (size_t)rows * h.ple_embed_dim * 2, cudaMemcpyHostToDevice, stream_));
      }
      run_ple_layer(
          d_hc_, d_ple_emb_, d_ple_conv_, rows, H, HC, h.ple_embed_dim, eps,
          weights_.bf16("L" + std::to_string(l) + ".ple.kv_proj"),
          weights_.bf16("L" + std::to_string(l) + ".ple.norm_key"),
          weights_.bf16("L" + std::to_string(l) + ".ple.norm_query"),
          weights_.bf16("L" + std::to_string(l) + ".ple.norm_conv"),
          weights_.bf16("L" + std::to_string(l) + ".ple.conv1d"),
          d_ple_kv_, d_ple_gv_, d_ple_gvn_, stream_);
    }
    run_hyper_connection(d_hc_, rows, H, HC, lr, eps, lw.ahc_norm, lw.ahc_down, lw.ahc_up, lw.ahc_inj,
                         d_sub_in_, d_inj_w_, d_hc_norm_, d_hc_low_, d_hc_up_, stream_);
    if (lw.type == 0) {
      run_gated_deltanet(d_sub_in_, rows, H, eps, lw.lin_in_all, lw.lin_conv, lw.lin_dt, lw.lin_A,
                         lw.lin_norm, lw.lin_out, d_lin_convs_ + (size_t)st_i * 3 * lin_c_dim_,
                         d_ssm_states_ + (size_t)st_i * nv_loc_ * 16384,
                         d_sub_out_, d_lin_in_, d_lin_qkv_, d_lin_bg_, d_lin_vout_, stream_,
                         nullptr, nullptr, nv_loc_);
    } else {
      uint16_t* tbase = d_qsa_tails_ + (size_t)st_i * 1024;
      run_qsa_attention(d_sub_in_, d_cos_, d_sin_, d_start_pos_, rows, H, h.idx_budget, eps,
                        lw.qsa_in_all, lw.qsa_qn, lw.qsa_kn, lw.qsa_iqn, lw.qsa_ikn, lw.qsa_out,
                        d_k_cache_[st_i], d_v_cache_[st_i], d_idx_k_cache_[st_i],
                        tbase, tbase + 512, tbase + 768,
                        d_sub_out_, d_qsa_in_, d_qsa_q_, d_qsa_iq_, d_qsa_scores_, d_qsa_topk_,
                        nullptr, d_qsa_aout_, cfg_.max_seq_len, stream_, nullptr, nq_loc_, nkv_loc_);
      if (out_layer_qsa_topk) {
        (*out_layer_qsa_topk)[l].resize((size_t)rows * (h.idx_budget + 4));
        Q4_CUDA(cudaMemcpyAsync((*out_layer_qsa_topk)[l].data(), d_qsa_topk_,
                                (*out_layer_qsa_topk)[l].size() * 4, cudaMemcpyDeviceToHost, stream_));
      }
    }
    if (comm_) {
      tp2_allreduce_bf16(comm_->dev(), d_sub_out_, static_cast<size_t>(rows) * H, stream_);
    }
    launch_hc_inject_add(d_hc_, d_sub_out_, d_inj_w_, d_hc_, rows, H, HC, stream_);
    run_hyper_connection(d_hc_, rows, H, HC, lr, eps, lw.mhc_norm, lw.mhc_down, lw.mhc_up, lw.mhc_inj,
                         d_sub_in_, d_inj_w_, d_hc_norm_, d_hc_low_, d_hc_up_, stream_);
    dispatch_moe(lw, rows, stream_);
    launch_hc_inject_add(d_hc_, d_sub_out_, d_inj_w_, d_hc_, rows, H, HC, stream_);

    if (out_layer_hc) {
      (*out_layer_hc)[l].resize((size_t)rows * HC * H);
      Q4_CUDA(cudaMemcpyAsync((*out_layer_hc)[l].data(), d_hc_, (*out_layer_hc)[l].size() * 2,
                              cudaMemcpyDeviceToHost, stream_));
    }
    if (out_layer_topi) {
      (*out_layer_topi)[l].resize((size_t)rows * h.num_experts_per_tok);
      Q4_CUDA(cudaMemcpyAsync((*out_layer_topi)[l].data(), moe_sc_.top_idx,
                              (*out_layer_topi)[l].size() * 4, cudaMemcpyDeviceToHost, stream_));
    }
  }

  run_hyper_connection(d_hc_, rows, H, HC, lr, eps,
                       weights_.bf16("hc_mixer.norm"), weights_.bf16("hc_mixer.down"), weights_.bf16("hc_mixer.up"),
                       nullptr, d_sub_out_, nullptr, d_hc_norm_, d_hc_low_, d_hc_up_, stream_);
  if (out_final_hidden) {
    out_final_hidden->resize((size_t)rows * H);
    Q4_CUDA(cudaMemcpyAsync(out_final_hidden->data(), d_sub_out_, out_final_hidden->size() * 2,
                            cudaMemcpyDeviceToHost, stream_));
  }

  int keep = std::min(rows, 16);
  uint16_t* d_log16 = nullptr;
  Q4_CUDA(cudaMalloc(&d_log16, (size_t)keep * h.vocab_size * 2));
  run_lm_head(d_sub_out_ + (size_t)(rows - keep) * H, keep, d_log16, stream_);
  if (out_last_logits) {
    out_last_logits->resize((size_t)keep * h.vocab_size);
    Q4_CUDA(cudaMemcpyAsync(out_last_logits->data(), d_log16, out_last_logits->size() * 2,
                            cudaMemcpyDeviceToHost, stream_));
  }

  if (h.has_mtp && out_mtp_last_logits) {
    int32_t next_last = 0;
    SamplingParams greedy{};
    launch_sample_single(d_log16 + (size_t)(keep - 1) * h.vocab_size, h.vocab_size,
                         nullptr, greedy, 0, d_sample_tok_, nullptr, d_sample_scratch_, stream_);
    Q4_CUDA(cudaMemcpyAsync(&next_last, d_sample_tok_, 4, cudaMemcpyDeviceToHost, stream_));
    Q4_CUDA(cudaStreamSynchronize(stream_));

    std::vector<int32_t> mtp_in(rows);
    for (int i = 0; i < rows - 1; ++i) mtp_in[i] = tokens[i + 1];
    mtp_in[rows - 1] = next_last;

    Q4_CUDA(cudaMemcpyAsync(d_mtp_start_pos_, &zero, 4, cudaMemcpyHostToDevice, stream_));
    Q4_CUDA(cudaMemcpyAsync(d_tokens_in_, mtp_in.data(), rows * 4, cudaMemcpyHostToDevice, stream_));
    Q4_CUDA(cudaMemcpyAsync(d_mtp_hc_in_, d_hc_, (size_t)rows * HC * H * 2, cudaMemcpyDeviceToDevice, stream_));

    launch_embed_lookup(d_tokens_in_, rows, H, weights_.bf16("embed_tokens"), d_embeds_, stream_);
    int start_one = 1;
    Q4_CUDA(cudaMemcpyAsync(d_pos_3d_, &start_one, 4, cudaMemcpyHostToDevice, stream_));
    launch_mrope_from_start_pos(d_pos_3d_, rows, h.rotary_dim, h.rope_theta,
                                h.mrope_sec[0], h.mrope_sec[1], h.mrope_sec[2], d_cos_, d_sin_, stream_);
    run_mtp_input_fusion(d_embeds_, d_mtp_hc_in_, rows, H, HC, eps,
                         weights_.bf16("mtp.pre_norm_emb"), weights_.bf16("mtp.pre_norm_hid"),
                         weights_.bf16("mtp.fc_emb"), weights_.bf16("mtp.fc_hid"),
                         d_mtp_hc_, d_hc_norm_, d_sub_in_, stream_);
    run_hyper_connection(d_mtp_hc_, rows, H, HC, lr, eps,
                         mtp_layer_.ahc_norm, mtp_layer_.ahc_down, mtp_layer_.ahc_up, mtp_layer_.ahc_inj,
                         d_sub_in_, d_inj_w_, d_hc_norm_, d_hc_low_, d_hc_up_, stream_);
    uint16_t* tbase = d_qsa_tails_ + (size_t)num_qsa_ * 1024;
    run_qsa_attention(d_sub_in_, d_cos_, d_sin_, d_mtp_start_pos_, rows, H, h.idx_budget, eps,
                      mtp_layer_.qsa_in_all, mtp_layer_.qsa_qn, mtp_layer_.qsa_kn,
                      mtp_layer_.qsa_iqn, mtp_layer_.qsa_ikn, mtp_layer_.qsa_out,
                      d_k_cache_[num_qsa_], d_v_cache_[num_qsa_], d_idx_k_cache_[num_qsa_],
                      tbase, tbase + 512, tbase + 768,
                      d_sub_out_, d_qsa_in_, d_qsa_q_, d_qsa_iq_, d_qsa_scores_, d_qsa_topk_,
                      nullptr, d_qsa_aout_, cfg_.max_seq_len, stream_, nullptr, nq_loc_, nkv_loc_);
    if (comm_) {
      tp2_allreduce_bf16(comm_->dev(), d_sub_out_, static_cast<size_t>(rows) * H, stream_);
    }
    launch_hc_inject_add(d_mtp_hc_, d_sub_out_, d_inj_w_, d_mtp_hc_, rows, H, HC, stream_);
    run_hyper_connection(d_mtp_hc_, rows, H, HC, lr, eps,
                         mtp_layer_.mhc_norm, mtp_layer_.mhc_down, mtp_layer_.mhc_up, mtp_layer_.mhc_inj,
                         d_sub_in_, d_inj_w_, d_hc_norm_, d_hc_low_, d_hc_up_, stream_);
    dispatch_moe(mtp_layer_, rows, stream_);
    launch_hc_inject_add(d_mtp_hc_, d_sub_out_, d_inj_w_, d_mtp_hc_, rows, H, HC, stream_);
    run_hyper_connection(d_mtp_hc_ + (size_t)(rows - keep) * HC * H, keep, H, HC, lr, eps,
                         weights_.bf16("mtp.hc_mixer.norm"), weights_.bf16("mtp.hc_mixer.down"),
                         weights_.bf16("mtp.hc_mixer.up"), nullptr,
                         d_sub_out_, nullptr, d_hc_norm_, d_hc_low_, d_hc_up_, stream_);
    run_lm_head(d_sub_out_, keep, d_log16, stream_);
    out_mtp_last_logits->resize((size_t)keep * h.vocab_size);
    Q4_CUDA(cudaMemcpyAsync(out_mtp_last_logits->data(), d_log16, out_mtp_last_logits->size() * 2,
                            cudaMemcpyDeviceToHost, stream_));
  }

  Q4_CUDA(cudaStreamSynchronize(stream_));
  cudaFree(d_log16);
}

}  // namespace q4
