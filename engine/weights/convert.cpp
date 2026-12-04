// Offline checkpoint -> Q4W (.q4w + ple_ngram.bin) converter.
// Re-tiles matrices into exact sm_121a 8x64 tensor-core blocks, fuses sibling projections,
// writes the flat 256B-row PLE n-gram file, and drops OS page cache as it streams so GB10 RAM stays free.
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "weights/q4w.h"
#include "weights/safetensors_io.h"

namespace q4 {

class Q4WWriter {
 public:
  Q4WWriter(const std::string& path, uint32_t max_entries) : path_(path), max_entries_(max_entries) {
    fd_ = open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    Q4_CHECK(fd_ >= 0, "Cannot create %s", path.c_str());
    size_t tbl_bytes = size_t(max_entries) * sizeof(Q4WTensorEntry);
    data_off_ = 4096 + ((tbl_bytes + 4095) & ~size_t(4095));
    cur_off_ = data_off_;
  }

  void add_entry(const std::string& name, Q4Fmt fmt, std::vector<uint64_t> shape,
                 const void* data, size_t nbytes, bool host_only = false) {
    Q4_CHECK(entries_.size() < max_entries_, "Exceeded max_entries (%u)", max_entries_);
    Q4WTensorEntry e{};
    Q4_CHECK(name.size() < 64, "Tensor name too long: %s", name.c_str());
    std::memcpy(e.name, name.c_str(), name.size());
    e.fmt = static_cast<uint32_t>(fmt);
    e.ndim = static_cast<uint32_t>(shape.size());
    for (size_t i = 0; i < 4; ++i) e.shape[i] = i < shape.size() ? shape[i] : 1;
    e.offset = cur_off_;
    e.nbytes = nbytes;
    e.crc32c = crc32c_compute(data, nbytes);
    e.host_only = host_only ? 1 : 0;

    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t rem = nbytes;
    uint64_t off = cur_off_;
    while (rem > 0) {
      size_t chunk = rem > (64ULL << 20) ? (64ULL << 20) : rem;
      ssize_t w = pwrite(fd_, p, chunk, off);
      Q4_CHECK(w > 0, "pwrite failed on %s", name.c_str());
      p += w;
      off += w;
      rem -= w;
    }
    posix_fadvise(fd_, cur_off_ & ~4095ULL, (nbytes + 8191ULL) & ~4095ULL, POSIX_FADV_DONTNEED);
    cur_off_ = (cur_off_ + nbytes + 4095ULL) & ~4095ULL;
    entries_.push_back(e);
  }

  void finalize(Q4WHeader hdr) {
    std::memcpy(hdr.magic, "Q4W1\0\0\0\0", 8);
    hdr.version = 1;
    hdr.num_entries = static_cast<uint32_t>(entries_.size());
    hdr.table_offset = 4096;
    hdr.data_offset = data_off_;
    hdr.total_file_bytes = cur_off_;
    Q4_CHECK(pwrite(fd_, &hdr, sizeof(hdr), 0) == sizeof(hdr), "Header write failed");
    size_t tbl_sz = entries_.size() * sizeof(Q4WTensorEntry);
    Q4_CHECK(pwrite(fd_, entries_.data(), tbl_sz, 4096) == (ssize_t)tbl_sz, "Table write failed");
    Q4_CHECK(ftruncate(fd_, cur_off_) == 0, "ftruncate failed");
    fsync(fd_);
    posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    close(fd_);
    fd_ = -1;
  }

  uint64_t bytes_written() const { return cur_off_; }
  size_t count() const { return entries_.size(); }

 private:
  std::string path_;
  int fd_ = -1;
  uint32_t max_entries_;
  uint64_t data_off_ = 0;
  uint64_t cur_off_ = 0;
  std::vector<Q4WTensorEntry> entries_;
};

static void convert_checkpoint(const std::string& ckpt_dir, const std::string& out_q4w,
                               const std::string& out_ple, bool plan_only) {
  double t0 = monotonic_sec();
  JsonVal root = read_json_file(ckpt_dir + "/config.json");
  const JsonVal& tc = root.has("text_config") ? root.at("text_config") : root;
  SafetensorCkpt ckpt(ckpt_dir);

  Q4WHeader hdr{};
  hdr.vocab_size = (uint32_t)tc.at("vocab_size").i64;
  hdr.hidden_size = (uint32_t)tc.at("hidden_size").i64;
  hdr.num_layers = (uint32_t)tc.at("num_hidden_layers").i64;
  hdr.hc_count = (uint32_t)tc.get_int("hc_count", 4);
  hdr.hc_lowrank = (uint32_t)tc.get_int("hc_lowrank", 256);
  hdr.num_experts = (uint32_t)tc.at("num_experts").i64;
  hdr.num_experts_per_tok = (uint32_t)tc.at("num_experts_per_tok").i64;
  hdr.moe_inter = (uint32_t)tc.at("moe_intermediate_size").i64;
  hdr.shared_inter = (uint32_t)tc.at("shared_expert_intermediate_size").i64;

  hdr.q_heads = (uint32_t)tc.at("num_attention_heads").i64;
  hdr.kv_heads = (uint32_t)tc.at("num_key_value_heads").i64;
  hdr.head_dim = (uint32_t)tc.get_int("head_dim", 256);
  const JsonVal& rp = tc.at("rope_parameters");
  double prf = rp.get_num("partial_rotary_factor", 0.25);
  hdr.rotary_dim = (uint32_t)(hdr.head_dim * prf);
  hdr.rope_theta = (float)rp.at("rope_theta").num;
  for (int i = 0; i < 3; ++i) hdr.mrope_sec[i] = (uint32_t)rp.at("mrope_section").arr[i].i64;

  hdr.idx_q_heads = (uint32_t)tc.at("indexer_n_heads").i64;
  hdr.idx_kv_heads = (uint32_t)tc.at("indexer_kv_heads").i64;
  hdr.idx_head_dim = (uint32_t)tc.at("indexer_head_dim").i64;
  hdr.idx_budget = (uint32_t)tc.at("indexer_budget").i64;
  hdr.idx_compress = (uint32_t)tc.at("indexer_compress_ratio").i64;

  hdr.lin_k_heads = (uint32_t)tc.at("linear_num_key_heads").i64;
  hdr.lin_v_heads = (uint32_t)tc.at("linear_num_value_heads").i64;
  hdr.lin_k_dim = (uint32_t)tc.at("linear_key_head_dim").i64;
  hdr.lin_v_dim = (uint32_t)tc.at("linear_value_head_dim").i64;
  hdr.lin_conv_k = (uint32_t)tc.at("linear_conv_kernel_dim").i64;

  hdr.ple_layer_idx = -1;
  if (tc.has("ple_layer_ids") && !tc.at("ple_layer_ids").arr.empty()) {
    hdr.ple_layer_idx = (int32_t)tc.at("ple_layer_ids").arr[0].i64 - 1;
  }
  hdr.ple_embed_dim = (uint32_t)tc.get_int("ple_embed_dim", hdr.hidden_size);
  hdr.ple_conv_k = (uint32_t)tc.get_int("ple_conv_k", tc.get_int("ple_conv_kernel_size", 4));
  hdr.ngram_size = (uint32_t)tc.get_int("ngram_size", 3);
  hdr.heads_per_ngram = (uint32_t)tc.get_int("heads_per_ngram", 8);
  hdr.ngram_vocab_base = (uint32_t)tc.get_int("ngram_vocab_size_base", 10000000);
  uint64_t ng_heads = (hdr.ngram_size - 1) * hdr.heads_per_ngram;
  uint64_t tot_ng = 0;
  for (uint64_t h = 0; h < ng_heads; ++h) tot_ng += nth_prime_after_u64(hdr.ngram_vocab_base - 1, h + 1);
  uint64_t ng_div = (uint64_t)tc.get_int("make_ngram_vocab_size_divisible_by", 512);
  hdr.ngram_padded_rows = (uint32_t)(((tot_ng + ng_div - 1) / ng_div) * ng_div);
  hdr.split_ngram_parts = (uint32_t)tc.get_int("split_ngram_parts", 128);
  const JsonVal& eos_v = tc.at("eos_token_id");
  hdr.eos_token_id = (uint32_t)(eos_v.type == JsonVal::kArr ? eos_v.arr[0].i64 : eos_v.i64);
  hdr.rms_norm_eps = (float)tc.get_num("rms_norm_eps", 1e-6);

  hdr.has_mtp = ckpt.has("mtp.fc_embedding.weight") ? 1 : 0;
  hdr.has_vision = ckpt.has("model.visual.patch_embed.proj.weight") ? 1 : 0;
  if (root.has("vision_config")) {
    const JsonVal& vc = root.at("vision_config");
    hdr.vision_depth = (uint32_t)vc.get_int("depth", 27);
    hdr.vision_hidden = (uint32_t)vc.get_int("hidden_size", 1152);
    hdr.vision_inter = (uint32_t)vc.get_int("intermediate_size", 4304);
    hdr.vision_heads = (uint32_t)vc.get_int("num_heads", 16);
    hdr.vision_pos_embeds = (uint32_t)vc.get_int("num_position_embeddings", 2304);
    hdr.vision_merge_size = (uint32_t)vc.get_int("spatial_merge_size", 2);
  }
  hdr.image_token_id = (uint32_t)root.get_int("image_token_id", 248056);
  hdr.video_token_id = (uint32_t)root.get_int("video_token_id", 248057);

  for (uint32_t i = 0; i < hdr.num_layers; ++i) {
    std::string lt = tc.at("layer_types").arr[i].str;
    hdr.layer_types[i] = (lt == "linear_attention") ? 0 : 1;
  }

  std::string lmp = ckpt.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";
  hdr.moe_is_fp8 = ckpt.has(lmp + ".layers.0.mlp.experts.0.gate_proj.weight_scale_inv") ? 1 : 0;
  hdr.ple_is_fp8 = (hdr.ple_layer_idx >= 0 &&
                    ckpt.has(lmp + ".layers." + std::to_string(hdr.ple_layer_idx) +
                             ".ple.ple_embedding.ngram_embedding.weight_scale")) ? 1 : 0;

  std::printf("Plan: %zu checkpoint tensors, layers=%u, experts=%u, vocab=%u, mtp=%u, vision=%u, ple_layer=%d, moe_fp8=%u, ple_fp8=%u\n",
              ckpt.all().size(), hdr.num_layers, hdr.num_experts, hdr.vocab_size,
              hdr.has_mtp, hdr.has_vision, hdr.ple_layer_idx, hdr.moe_is_fp8, hdr.ple_is_fp8);
  if (plan_only) return;

  Q4WWriter wr(out_q4w, 2048);
  const uint32_t H = hdr.hidden_size, HC = hdr.hc_count, E = hdr.num_experts;
  const uint32_t MI = hdr.moe_inter, SI = hdr.shared_inter;

  auto write_raw_bf16 = [&](const std::string& src_name, const std::string& dst_name, bool host_only = false) {
    const auto& inf = ckpt.info(src_name);
    std::vector<uint8_t> buf(inf.nbytes);
    ckpt.read_bytes(src_name, buf.data());
    wr.add_entry(dst_name, Q4Fmt::kRawBF16, inf.shape, buf.data(), buf.size(), host_only);
  };

  auto write_tiled_2d = [&](const std::string& src_name, const std::string& dst_name) {
    const auto& inf = ckpt.info(src_name);
    Q4_CHECK(inf.shape.size() == 2, "Expected 2D for %s", src_name.c_str());
    uint64_t N = inf.shape[0], K = inf.shape[1];
    Q4_CHECK(N % 8 == 0 && K % 64 == 0, "Bad tile dims %s [%llu, %llu]", src_name.c_str(),
             (unsigned long long)N, (unsigned long long)K);
    std::vector<uint16_t> raw(N * K), tiled(N * K);
    ckpt.read_bytes(src_name, raw.data());
    bf16_tile_2d(tiled.data(), raw.data(), N, K);
    wr.add_entry(dst_name, Q4Fmt::kTiledBF16, {N, K}, tiled.data(), inf.nbytes);
  };

  auto write_fused_tiled = [&](const std::vector<std::string>& srcs, const std::string& dst_name) {
    uint64_t total_N = 0, K = 0;
    for (const auto& s : srcs) {
      const auto& inf = ckpt.info(s);
      total_N += inf.shape[0];
      K = inf.shape[1];
    }
    Q4_CHECK(total_N % 8 == 0 && K % 64 == 0, "Bad fused dims %s [%llu, %llu]", dst_name.c_str(),
             (unsigned long long)total_N, (unsigned long long)K);
    std::vector<uint16_t> raw(total_N * K), tiled(total_N * K);
    uint64_t row_off = 0;
    for (const auto& s : srcs) {
      const auto& inf = ckpt.info(s);
      ckpt.read_bytes(s, raw.data() + row_off * K);
      row_off += inf.shape[0];
    }
    bf16_tile_2d(tiled.data(), raw.data(), total_N, K);
    wr.add_entry(dst_name, Q4Fmt::kTiledBF16, {total_N, K}, tiled.data(), raw.size() * 2);
  };

  auto convert_hc = [&](const std::string& sp, const std::string& dp, bool has_inj) {
    write_raw_bf16(sp + ".hc_norm.weight", dp + ".norm");
    write_tiled_2d(sp + ".input_mix_weight_down.weight", dp + ".down");
    write_tiled_2d(sp + ".input_mix_weight_up.weight", dp + ".up");
    if (has_inj) write_raw_bf16(sp + ".block_inject_weight.weight", dp + ".inj");
  };

  auto convert_qsa = [&](const std::string& sp, const std::string& dp) {
    write_fused_tiled({sp + ".q_proj.weight", sp + ".k_proj.weight", sp + ".v_proj.weight",
                       sp + ".indexer.index_qk_proj.weight"}, dp + ".in_all");
    write_raw_bf16(sp + ".q_norm.weight", dp + ".q_norm");
    write_raw_bf16(sp + ".k_norm.weight", dp + ".k_norm");
    write_raw_bf16(sp + ".indexer.q_layernorm.weight", dp + ".iq_norm");
    write_raw_bf16(sp + ".indexer.k_layernorm.weight", dp + ".ik_norm");
    write_tiled_2d(sp + ".o_proj.weight", dp + ".o_proj");
  };

  auto convert_moe = [&](const std::string& sp, const std::string& dp) {
    // 1. Fused shared_gate + shared_up (interleaved SwiGLU) + router gate + shared_expert_gate (padded to 8)
    uint64_t tot_N = 2 * SI + E + 8;
    std::vector<uint16_t> sg(SI * H), su(SI * H), rg(E * H), shg(H, 0);
    ckpt.read_bytes(sp + ".shared_expert.gate_proj.weight", sg.data());
    ckpt.read_bytes(sp + ".shared_expert.up_proj.weight", su.data());
    ckpt.read_bytes(sp + ".gate.weight", rg.data());
    ckpt.read_bytes(sp + ".shared_expert_gate.weight", shg.data());

    std::vector<uint16_t> raw(tot_N * H, 0), tiled(tot_N * H, 0);
    for (uint32_t m = 0; m < SI; ++m) {
      std::memcpy(raw.data() + (2 * m) * H, sg.data() + m * H, H * 2);
      std::memcpy(raw.data() + (2 * m + 1) * H, su.data() + m * H, H * 2);
    }
    std::memcpy(raw.data() + (2 * SI) * H, rg.data(), size_t(E) * H * 2);
    std::memcpy(raw.data() + (2 * SI + E) * H, shg.data(), H * 2);
    bf16_tile_2d(tiled.data(), raw.data(), tot_N, H);
    wr.add_entry(dp + ".shared_and_router", Q4Fmt::kTiledSharedMix, {tot_N, H}, tiled.data(), tiled.size() * 2);

    write_tiled_2d(sp + ".shared_expert.down_proj.weight", dp + ".shared_down");

    if (hdr.moe_is_fp8) {
      Q4_CHECK(MI % 128 == 0 && H % 128 == 0, "FP8 MoE requires dims %% 128 == 0 (MI=%u, H=%u)", MI, H);
      const uint32_t mb_cnt = MI / 128, hb_cnt = H / 128;
      size_t per_gu = size_t(2 * MI) * H;
      size_t per_dn = size_t(H) * MI;
      std::vector<uint8_t> gu_dst(size_t(E) * per_gu), dn_dst(size_t(E) * per_dn);
      std::vector<uint8_t> g_raw(size_t(MI) * H), u_raw(size_t(MI) * H), gu_tmp(per_gu), d_raw(per_dn);
      std::vector<float> gu_scales(size_t(E) * mb_cnt * hb_cnt * 2);
      std::vector<float> dn_scales(size_t(E) * hb_cnt * mb_cnt);
      std::vector<float> gs(mb_cnt * hb_cnt), us(mb_cnt * hb_cnt);

      for (uint32_t e = 0; e < E; ++e) {
        std::string ep = sp + ".experts." + std::to_string(e);
        ckpt.read_bytes(ep + ".gate_proj.weight", g_raw.data());
        ckpt.read_bytes(ep + ".up_proj.weight", u_raw.data());
        ckpt.read_bytes(ep + ".gate_proj.weight_scale_inv", gs.data());
        ckpt.read_bytes(ep + ".up_proj.weight_scale_inv", us.data());
        for (uint32_t m = 0; m < MI; ++m) {
          std::memcpy(gu_tmp.data() + size_t(2 * m) * H, g_raw.data() + size_t(m) * H, H);
          std::memcpy(gu_tmp.data() + size_t(2 * m + 1) * H, u_raw.data() + size_t(m) * H, H);
        }
        fp8_tile_2d(gu_dst.data() + size_t(e) * per_gu, gu_tmp.data(), 2 * MI, H);
        float* s_dst = gu_scales.data() + size_t(e) * mb_cnt * hb_cnt * 2;
        for (size_t idx = 0; idx < size_t(mb_cnt) * hb_cnt; ++idx) {
          s_dst[2 * idx + 0] = gs[idx];
          s_dst[2 * idx + 1] = us[idx];
        }

        ckpt.read_bytes(ep + ".down_proj.weight", d_raw.data());
        fp8_tile_2d(dn_dst.data() + size_t(e) * per_dn, d_raw.data(), H, MI);
        ckpt.read_bytes(ep + ".down_proj.weight_scale_inv", dn_scales.data() + size_t(e) * hb_cnt * mb_cnt);
      }
      wr.add_entry(dp + ".exp_gate_up", Q4Fmt::kTiledSwiGLUFP8, {E, 2 * MI, H}, gu_dst.data(), gu_dst.size());
      wr.add_entry(dp + ".exp_gate_up_scale", Q4Fmt::kRawFP32, {E, mb_cnt, hb_cnt, 2},
                   gu_scales.data(), gu_scales.size() * sizeof(float));
      wr.add_entry(dp + ".exp_down", Q4Fmt::kTiledFP8, {E, H, MI}, dn_dst.data(), dn_dst.size());
      wr.add_entry(dp + ".exp_down_scale", Q4Fmt::kRawFP32, {E, hb_cnt, mb_cnt},
                   dn_scales.data(), dn_scales.size() * sizeof(float));
    } else {
      // 2. Routed experts gate_up [E, 2*MI, H] -> SwiGLU interleaved per expert + 8x64 tiled
      {
        size_t per_e = size_t(2 * MI) * H;
        std::vector<uint16_t> src_all(size_t(E) * per_e), dst_all(size_t(E) * per_e), tmp(per_e);
        ckpt.read_bytes(sp + ".experts.gate_up_proj", src_all.data());
        for (uint32_t e = 0; e < E; ++e) {
          const uint16_t* esrc = src_all.data() + size_t(e) * per_e;
          for (uint32_t m = 0; m < MI; ++m) {
            std::memcpy(tmp.data() + (2 * m) * H, esrc + m * H, H * 2);
            std::memcpy(tmp.data() + (2 * m + 1) * H, esrc + (MI + m) * H, H * 2);
          }
          bf16_tile_2d(dst_all.data() + size_t(e) * per_e, tmp.data(), 2 * MI, H);
        }
        wr.add_entry(dp + ".exp_gate_up", Q4Fmt::kTiledSwiGLU, {E, 2 * MI, H}, dst_all.data(), dst_all.size() * 2);
      }
      // 3. Routed experts down [E, H, MI] -> 8x64 tiled per expert
      {
        size_t per_e = size_t(H) * MI;
        std::vector<uint16_t> src_all(size_t(E) * per_e), dst_all(size_t(E) * per_e);
        ckpt.read_bytes(sp + ".experts.down_proj", src_all.data());
        for (uint32_t e = 0; e < E; ++e) {
          bf16_tile_2d(dst_all.data() + size_t(e) * per_e, src_all.data() + size_t(e) * per_e, H, MI);
        }
        wr.add_entry(dp + ".exp_down", Q4Fmt::kTiledBF16, {E, H, MI}, dst_all.data(), dst_all.size() * 2);
      }
    }
  };

  // Global embeddings & final mixer & head
  write_raw_bf16(lmp + ".embed_tokens.weight", "embed_tokens", /*host_only=*/true);
  write_tiled_2d("lm_head.weight", "lm_head");
  convert_hc(lmp + ".hyper_connection_mixer", "hc_mixer", false);

  // Decoder layers 0..num_layers-1
  for (uint32_t l = 0; l < hdr.num_layers; ++l) {
    std::string sp = lmp + ".layers." + std::to_string(l);
    std::string dp = "L" + std::to_string(l);
    convert_hc(sp + ".attn_hyper_connection", dp + ".attn_hc", true);
    convert_hc(sp + ".mlp_hyper_connection", dp + ".mlp_hc", true);
    if (hdr.layer_types[l] == 0) {
      std::string lp = sp + ".linear_attn";
      write_fused_tiled({lp + ".in_proj_qkv.weight", lp + ".in_proj_z.weight",
                         lp + ".in_proj_b.weight", lp + ".in_proj_a.weight"}, dp + ".lin.in_all");
      write_raw_bf16(lp + ".conv1d.weight", dp + ".lin.conv1d");
      write_raw_bf16(lp + ".dt_bias", dp + ".lin.dt_bias");
      write_raw_bf16(lp + ".A_log", dp + ".lin.A_log");
      write_raw_bf16(lp + ".norm.weight", dp + ".lin.norm");
      write_tiled_2d(lp + ".out_proj.weight", dp + ".lin.out_proj");
    } else {
      convert_qsa(sp + ".self_attn", dp + ".qsa");
    }
    convert_moe(sp + ".mlp", dp + ".moe");

    if ((int32_t)l == hdr.ple_layer_idx) {
      std::string pp = sp + ".ple";
      write_fused_tiled({pp + ".key_proj.weight", pp + ".value_proj.weight"}, dp + ".ple.kv_proj");
      write_raw_bf16(pp + ".norm_key.weight", dp + ".ple.norm_key");
      write_raw_bf16(pp + ".norm_query.weight", dp + ".ple.norm_query");
      write_raw_bf16(pp + ".norm_conv.weight", dp + ".ple.norm_conv");
      write_raw_bf16(pp + ".conv1d.weight", dp + ".ple.conv1d");
      int64_t mult[3];
      ckpt.read_bytes(pp + ".ple_embedding.layer_multipliers", mult);
      wr.add_entry(dp + ".ple.multipliers", Q4Fmt::kRawI64, {3}, mult, sizeof(mult), /*host_only=*/true);
      if (hdr.ple_is_fp8) {
        write_raw_bf16(pp + ".ple_embedding.ngram_embedding.weight_scale", dp + ".ple.weight_scale", /*host_only=*/true);
      }

      // Write flat ple_ngram.bin
      if (!out_ple.empty()) {
        int pfd = open(out_ple.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        Q4_CHECK(pfd >= 0, "Cannot create %s", out_ple.c_str());
        uint64_t cur_poff = 0;
        for (uint32_t s = 0; s < hdr.split_ngram_parts; ++s) {
          std::string sname = pp + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
          const auto& sinf = ckpt.info(sname);
          std::vector<uint8_t> sbuf(sinf.nbytes);
          ckpt.read_bytes(sname, sbuf.data());
          size_t rem = sbuf.size();
          const uint8_t* ptr = sbuf.data();
          while (rem > 0) {
            ssize_t w = pwrite(pfd, ptr, rem, cur_poff);
            Q4_CHECK(w > 0, "PLE pwrite failed");
            ptr += w;
            cur_poff += w;
            rem -= w;
          }
          posix_fadvise(pfd, (cur_poff - sinf.nbytes) & ~4095ULL, sinf.nbytes & ~4095ULL, POSIX_FADV_DONTNEED);
        }
        fsync(pfd);
        posix_fadvise(pfd, 0, 0, POSIX_FADV_DONTNEED);
        close(pfd);
        std::printf("Wrote PLE table %s: %.3f GiB (%u rows x %u B, fp8=%u)\n",
                    out_ple.c_str(), cur_poff / (1024.0 * 1024.0 * 1024.0), hdr.ngram_padded_rows,
                    hdr.ple_is_fp8 ? 128u : 256u, hdr.ple_is_fp8);
      }
    }
    if ((l + 1) % 8 == 0 || l + 1 == hdr.num_layers) {
      std::printf("  converted layer %u/%u (%.1f s)\n", l + 1, hdr.num_layers, monotonic_sec() - t0);
    }
  }

  if (hdr.has_mtp) {
    write_raw_bf16("mtp.pre_fc_norm_embedding.weight", "mtp.pre_norm_emb");
    write_raw_bf16("mtp.pre_fc_norm_hidden.weight", "mtp.pre_norm_hid");
    write_tiled_2d("mtp.fc_embedding.weight", "mtp.fc_emb");
    write_tiled_2d("mtp.fc_hidden.weight", "mtp.fc_hid");
    convert_hc("mtp.layers.0.attn_hyper_connection", "mtp.attn_hc", true);
    convert_qsa("mtp.layers.0.self_attn", "mtp.qsa");
    convert_hc("mtp.layers.0.mlp_hyper_connection", "mtp.mlp_hc", true);
    convert_moe("mtp.layers.0.mlp", "mtp.moe");
    convert_hc("mtp.hyper_connection_mixer", "mtp.hc_mixer", false);
  }

  if (hdr.has_vision) {
    for (const auto& kv : ckpt.all()) {
      if (kv.first.rfind("model.visual.", 0) == 0) {
        std::string short_name = kv.first.substr(6);  // "visual...."
        Q4_CHECK(short_name.size() < 64, "Vision tensor name too long: %s", short_name.c_str());
        write_raw_bf16(kv.first, short_name);
      }
    }
  }

  wr.finalize(hdr);
  std::printf("Finished %s: %zu entries, %.3f GiB in %.2f s\n",
              out_q4w.c_str(), wr.count(), wr.bytes_written() / (1024.0 * 1024.0 * 1024.0),
              monotonic_sec() - t0);
}

}  // namespace q4

int main(int argc, char** argv) {
  std::string ckpt, out_q4w, out_ple;
  bool plan = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_q4w = argv[++i];
    else if ((a == "--ple-out" || a == "--ple") && i + 1 < argc) out_ple = argv[++i];
    else if (a == "--plan") plan = true;
    else q4::die("Unknown arg: %s", a.c_str());
  }
  Q4_CHECK(!ckpt.empty(), "Usage: q4w_convert --ckpt DIR [--plan | --out FILE.q4w --ple PLE.bin]");
  if (!plan) Q4_CHECK(!out_q4w.empty(), "--out required unless --plan");
  q4::convert_checkpoint(ckpt, out_q4w, out_ple, plan);
  return 0;
}
