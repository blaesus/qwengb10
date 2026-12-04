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
                               const std::string& out_ple, bool plan_only,
                               uint32_t tp_size = 1, uint32_t tp_rank = 0) {
  Q4_CHECK(tp_size == 1 || tp_size == 2, "Supported tp_size is 1 or 2 (got %u)", tp_size);
  Q4_CHECK(tp_rank < tp_size, "Invalid tp_rank=%u for tp_size=%u", tp_rank, tp_size);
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
  hdr.tp_size = tp_size;
  hdr.tp_rank = tp_rank;

  std::printf("Plan: %zu checkpoint tensors, layers=%u, experts=%u, vocab=%u, mtp=%u, vision=%u, ple_layer=%d, moe_fp8=%u, ple_fp8=%u, tp=%u/%u\n",
              ckpt.all().size(), hdr.num_layers, hdr.num_experts, hdr.vocab_size,
              hdr.has_mtp, hdr.has_vision, hdr.ple_layer_idx, hdr.moe_is_fp8, hdr.ple_is_fp8, tp_rank, tp_size);
  if (plan_only) return;

  Q4WWriter wr(out_q4w, 2048);
  const uint32_t H = hdr.hidden_size, E = hdr.num_experts;
  const uint32_t MI = hdr.moe_inter, SI = hdr.shared_inter;
  const uint32_t MI_loc = MI / tp_size, SI_loc = SI / tp_size;
  const uint32_t V_loc = hdr.vocab_size / tp_size;
  Q4_CHECK(hdr.vocab_size % tp_size == 0 && V_loc % 8 == 0, "Bad TP vocab split");
  Q4_CHECK(MI % tp_size == 0 && SI % tp_size == 0 && MI_loc % 64 == 0 && SI_loc % 64 == 0, "Bad TP MoE split");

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

  auto write_tiled_2d_slice = [&](const std::string& src_name, const std::string& dst_name,
                                  uint64_t r0, uint64_t r_cnt, uint64_t c0, uint64_t c_cnt) {
    const auto& inf = ckpt.info(src_name);
    uint64_t N = inf.shape[0], K = inf.shape[1];
    Q4_CHECK(r0 + r_cnt <= N && c0 + c_cnt <= K, "Slice out of bounds on %s", src_name.c_str());
    Q4_CHECK(r_cnt % 8 == 0 && c_cnt % 64 == 0, "Bad slice tile dims on %s [%llu, %llu]",
             dst_name.c_str(), (unsigned long long)r_cnt, (unsigned long long)c_cnt);
    std::vector<uint16_t> full(N * K), sub(r_cnt * c_cnt), tiled(r_cnt * c_cnt);
    ckpt.read_bytes(src_name, full.data());
    for (uint64_t r = 0; r < r_cnt; ++r) {
      std::memcpy(sub.data() + r * c_cnt, full.data() + (r0 + r) * K + c0, c_cnt * 2);
    }
    bf16_tile_2d(tiled.data(), sub.data(), r_cnt, c_cnt);
    wr.add_entry(dst_name, Q4Fmt::kTiledBF16, {r_cnt, c_cnt}, tiled.data(), tiled.size() * 2);
  };

  auto convert_hc = [&](const std::string& sp, const std::string& dp, bool has_inj) {
    write_raw_bf16(sp + ".hc_norm.weight", dp + ".norm");
    write_tiled_2d(sp + ".input_mix_weight_down.weight", dp + ".down");
    write_tiled_2d(sp + ".input_mix_weight_up.weight", dp + ".up");
    if (has_inj) write_raw_bf16(sp + ".block_inject_weight.weight", dp + ".inj");
  };

  auto convert_qsa = [&](const std::string& sp, const std::string& dp) {
    uint64_t q_loc = (uint64_t)(hdr.q_heads / tp_size) * (hdr.head_dim * 2);
    uint64_t kv_loc = (uint64_t)(hdr.kv_heads / tp_size) * hdr.head_dim;
    uint64_t iqk_rows = (uint64_t)(hdr.idx_q_heads + hdr.idx_kv_heads) * hdr.idx_head_dim;
    uint64_t tot_N = q_loc + 2 * kv_loc + iqk_rows;
    std::vector<uint16_t> q_full(hdr.q_heads * hdr.head_dim * 2 * H);
    std::vector<uint16_t> k_full(hdr.kv_heads * hdr.head_dim * H);
    std::vector<uint16_t> v_full(hdr.kv_heads * hdr.head_dim * H);
    std::vector<uint16_t> iqk_full(iqk_rows * H);
    ckpt.read_bytes(sp + ".q_proj.weight", q_full.data());
    ckpt.read_bytes(sp + ".k_proj.weight", k_full.data());
    ckpt.read_bytes(sp + ".v_proj.weight", v_full.data());
    ckpt.read_bytes(sp + ".indexer.index_qk_proj.weight", iqk_full.data());

    std::vector<uint16_t> raw(tot_N * H), tiled(tot_N * H);
    std::memcpy(raw.data(), q_full.data() + tp_rank * q_loc * H, q_loc * H * 2);
    std::memcpy(raw.data() + q_loc * H, k_full.data() + tp_rank * kv_loc * H, kv_loc * H * 2);
    std::memcpy(raw.data() + (q_loc + kv_loc) * H, v_full.data() + tp_rank * kv_loc * H, kv_loc * H * 2);
    std::memcpy(raw.data() + (q_loc + 2 * kv_loc) * H, iqk_full.data(), iqk_rows * H * 2);
    bf16_tile_2d(tiled.data(), raw.data(), tot_N, H);
    wr.add_entry(dp + ".in_all", Q4Fmt::kTiledBF16, {tot_N, H}, tiled.data(), tiled.size() * 2);

    write_raw_bf16(sp + ".q_norm.weight", dp + ".q_norm");
    write_raw_bf16(sp + ".k_norm.weight", dp + ".k_norm");
    write_raw_bf16(sp + ".indexer.q_layernorm.weight", dp + ".iq_norm");
    write_raw_bf16(sp + ".indexer.k_layernorm.weight", dp + ".ik_norm");
    uint64_t o_k_loc = (uint64_t)(hdr.q_heads / tp_size) * hdr.head_dim;
    write_tiled_2d_slice(sp + ".o_proj.weight", dp + ".o_proj", 0, H, tp_rank * o_k_loc, o_k_loc);
  };

  auto convert_moe = [&](const std::string& sp, const std::string& dp) {
    // 1. Fused shared_gate + shared_up (TP-sliced) + replicated router gate + shared_expert_gate
    uint64_t tot_N = 2 * SI_loc + E + 8;
    std::vector<uint16_t> sg(SI * H), su(SI * H), rg(E * H), shg(H, 0);
    ckpt.read_bytes(sp + ".shared_expert.gate_proj.weight", sg.data());
    ckpt.read_bytes(sp + ".shared_expert.up_proj.weight", su.data());
    ckpt.read_bytes(sp + ".gate.weight", rg.data());
    ckpt.read_bytes(sp + ".shared_expert_gate.weight", shg.data());

    std::vector<uint16_t> raw(tot_N * H, 0), tiled(tot_N * H, 0);
    for (uint32_t m = 0; m < SI_loc; ++m) {
      uint32_t m_src = tp_rank * SI_loc + m;
      std::memcpy(raw.data() + (2 * m) * H, sg.data() + m_src * H, H * 2);
      std::memcpy(raw.data() + (2 * m + 1) * H, su.data() + m_src * H, H * 2);
    }
    std::memcpy(raw.data() + (2 * SI_loc) * H, rg.data(), size_t(E) * H * 2);
    std::memcpy(raw.data() + (2 * SI_loc + E) * H, shg.data(), H * 2);
    bf16_tile_2d(tiled.data(), raw.data(), tot_N, H);
    wr.add_entry(dp + ".shared_and_router", Q4Fmt::kTiledSharedMix, {tot_N, H}, tiled.data(), tiled.size() * 2);

    write_tiled_2d_slice(sp + ".shared_expert.down_proj.weight", dp + ".shared_down",
                         0, H, tp_rank * SI_loc, SI_loc);

    if (hdr.moe_is_fp8) {
      Q4_CHECK(MI_loc % 128 == 0 && H % 128 == 0, "FP8 TP MoE requires MI_loc %% 128 == 0 (MI_loc=%u)", MI_loc);
      const uint32_t mb_full = MI / 128, mb_loc = MI_loc / 128, hb_cnt = H / 128;
      size_t per_gu = size_t(2 * MI_loc) * H;
      size_t per_dn = size_t(H) * MI_loc;
      std::vector<uint8_t> gu_dst(size_t(E) * per_gu), dn_dst(size_t(E) * per_dn);
      std::vector<uint8_t> g_raw(size_t(MI) * H), u_raw(size_t(MI) * H), gu_tmp(per_gu);
      std::vector<uint8_t> d_full(size_t(H) * MI), d_sub(per_dn);
      std::vector<float> gu_scales(size_t(E) * mb_loc * hb_cnt * 2);
      std::vector<float> dn_scales(size_t(E) * hb_cnt * mb_loc);
      std::vector<float> gs(mb_full * hb_cnt), us(mb_full * hb_cnt), ds_full(hb_cnt * mb_full);

      for (uint32_t e = 0; e < E; ++e) {
        std::string ep = sp + ".experts." + std::to_string(e);
        ckpt.read_bytes(ep + ".gate_proj.weight", g_raw.data());
        ckpt.read_bytes(ep + ".up_proj.weight", u_raw.data());
        ckpt.read_bytes(ep + ".gate_proj.weight_scale_inv", gs.data());
        ckpt.read_bytes(ep + ".up_proj.weight_scale_inv", us.data());
        for (uint32_t m = 0; m < MI_loc; ++m) {
          uint32_t m_src = tp_rank * MI_loc + m;
          std::memcpy(gu_tmp.data() + size_t(2 * m) * H, g_raw.data() + size_t(m_src) * H, H);
          std::memcpy(gu_tmp.data() + size_t(2 * m + 1) * H, u_raw.data() + size_t(m_src) * H, H);
        }
        fp8_tile_2d(gu_dst.data() + size_t(e) * per_gu, gu_tmp.data(), 2 * MI_loc, H);
        float* s_dst = gu_scales.data() + size_t(e) * mb_loc * hb_cnt * 2;
        for (uint32_t mb = 0; mb < mb_loc; ++mb) {
          uint32_t mb_src = tp_rank * mb_loc + mb;
          for (uint32_t hb = 0; hb < hb_cnt; ++hb) {
            size_t d_i = size_t(mb) * hb_cnt + hb;
            size_t s_i = size_t(mb_src) * hb_cnt + hb;
            s_dst[2 * d_i + 0] = gs[s_i];
            s_dst[2 * d_i + 1] = us[s_i];
          }
        }

        ckpt.read_bytes(ep + ".down_proj.weight", d_full.data());
        ckpt.read_bytes(ep + ".down_proj.weight_scale_inv", ds_full.data());
        for (uint32_t r = 0; r < H; ++r) {
          std::memcpy(d_sub.data() + size_t(r) * MI_loc, d_full.data() + size_t(r) * MI + tp_rank * MI_loc, MI_loc);
        }
        fp8_tile_2d(dn_dst.data() + size_t(e) * per_dn, d_sub.data(), H, MI_loc);
        float* ds_dst = dn_scales.data() + size_t(e) * hb_cnt * mb_loc;
        for (uint32_t hb = 0; hb < hb_cnt; ++hb) {
          for (uint32_t mb = 0; mb < mb_loc; ++mb) {
            ds_dst[hb * mb_loc + mb] = ds_full[hb * mb_full + tp_rank * mb_loc + mb];
          }
        }
      }
      wr.add_entry(dp + ".exp_gate_up", Q4Fmt::kTiledSwiGLUFP8, {E, 2 * MI_loc, H}, gu_dst.data(), gu_dst.size());
      wr.add_entry(dp + ".exp_gate_up_scale", Q4Fmt::kRawFP32, {E, mb_loc, hb_cnt, 2},
                   gu_scales.data(), gu_scales.size() * sizeof(float));
      wr.add_entry(dp + ".exp_down", Q4Fmt::kTiledFP8, {E, H, MI_loc}, dn_dst.data(), dn_dst.size());
      wr.add_entry(dp + ".exp_down_scale", Q4Fmt::kRawFP32, {E, hb_cnt, mb_loc},
                   dn_scales.data(), dn_scales.size() * sizeof(float));
    } else {
      {
        size_t per_full = size_t(2 * MI) * H;
        size_t per_loc = size_t(2 * MI_loc) * H;
        std::vector<uint16_t> src_all(size_t(E) * per_full), dst_all(size_t(E) * per_loc), tmp(per_loc);
        ckpt.read_bytes(sp + ".experts.gate_up_proj", src_all.data());
        for (uint32_t e = 0; e < E; ++e) {
          const uint16_t* esrc = src_all.data() + size_t(e) * per_full;
          for (uint32_t m = 0; m < MI_loc; ++m) {
            uint32_t m_src = tp_rank * MI_loc + m;
            std::memcpy(tmp.data() + (2 * m) * H, esrc + m_src * H, H * 2);
            std::memcpy(tmp.data() + (2 * m + 1) * H, esrc + (MI + m_src) * H, H * 2);
          }
          bf16_tile_2d(dst_all.data() + size_t(e) * per_loc, tmp.data(), 2 * MI_loc, H);
        }
        wr.add_entry(dp + ".exp_gate_up", Q4Fmt::kTiledSwiGLU, {E, 2 * MI_loc, H}, dst_all.data(), dst_all.size() * 2);
      }
      {
        size_t per_full = size_t(H) * MI;
        size_t per_loc = size_t(H) * MI_loc;
        std::vector<uint16_t> src_all(size_t(E) * per_full), dst_all(size_t(E) * per_loc), sub(per_loc);
        ckpt.read_bytes(sp + ".experts.down_proj", src_all.data());
        for (uint32_t e = 0; e < E; ++e) {
          const uint16_t* esrc = src_all.data() + size_t(e) * per_full;
          for (uint32_t r = 0; r < H; ++r) {
            std::memcpy(sub.data() + size_t(r) * MI_loc, esrc + size_t(r) * MI + tp_rank * MI_loc, MI_loc * 2);
          }
          bf16_tile_2d(dst_all.data() + size_t(e) * per_loc, sub.data(), H, MI_loc);
        }
        wr.add_entry(dp + ".exp_down", Q4Fmt::kTiledBF16, {E, H, MI_loc}, dst_all.data(), dst_all.size() * 2);
      }
    }
  };

  // Global embeddings & final mixer & head
  write_raw_bf16(lmp + ".embed_tokens.weight", "embed_tokens", /*host_only=*/true);
  write_tiled_2d_slice("lm_head.weight", "lm_head", tp_rank * V_loc, V_loc, 0, H);
  convert_hc(lmp + ".hyper_connection_mixer", "hc_mixer", false);

  // Decoder layers 0..num_layers-1
  for (uint32_t l = 0; l < hdr.num_layers; ++l) {
    std::string sp = lmp + ".layers." + std::to_string(l);
    std::string dp = "L" + std::to_string(l);
    convert_hc(sp + ".attn_hyper_connection", dp + ".attn_hc", true);
    convert_hc(sp + ".mlp_hyper_connection", dp + ".mlp_hc", true);
    if (hdr.layer_types[l] == 0) {
      std::string lp = sp + ".linear_attn";
      uint64_t q_full_r = (uint64_t)hdr.lin_k_heads * hdr.lin_k_dim;   // 2048
      uint64_t v_full_r = (uint64_t)hdr.lin_v_heads * hdr.lin_v_dim;   // 4096
      uint64_t q_loc_r = q_full_r / tp_size;                           // 1024
      uint64_t v_loc_r = v_full_r / tp_size;                           // 2048
      uint64_t nv_loc = hdr.lin_v_heads / tp_size;                     // 16
      uint64_t c_loc = 2 * q_loc_r + v_loc_r;                          // 4096
      uint64_t in_loc = c_loc + v_loc_r + 2 * nv_loc;                  // 6176

      std::vector<uint16_t> qkv_w((2 * q_full_r + v_full_r) * H);
      std::vector<uint16_t> z_w(v_full_r * H);
      std::vector<uint16_t> b_w(hdr.lin_v_heads * H), a_w(hdr.lin_v_heads * H);
      ckpt.read_bytes(lp + ".in_proj_qkv.weight", qkv_w.data());
      ckpt.read_bytes(lp + ".in_proj_z.weight", z_w.data());
      ckpt.read_bytes(lp + ".in_proj_b.weight", b_w.data());
      ckpt.read_bytes(lp + ".in_proj_a.weight", a_w.data());

      std::vector<uint16_t> in_raw(in_loc * H), in_tiled(in_loc * H);
      uint64_t ro = 0;
      std::memcpy(in_raw.data() + ro * H, qkv_w.data() + (tp_rank * q_loc_r) * H, q_loc_r * H * 2); ro += q_loc_r;
      std::memcpy(in_raw.data() + ro * H, qkv_w.data() + (q_full_r + tp_rank * q_loc_r) * H, q_loc_r * H * 2); ro += q_loc_r;
      std::memcpy(in_raw.data() + ro * H, qkv_w.data() + (2 * q_full_r + tp_rank * v_loc_r) * H, v_loc_r * H * 2); ro += v_loc_r;
      std::memcpy(in_raw.data() + ro * H, z_w.data() + (tp_rank * v_loc_r) * H, v_loc_r * H * 2); ro += v_loc_r;
      std::memcpy(in_raw.data() + ro * H, b_w.data() + (tp_rank * nv_loc) * H, nv_loc * H * 2); ro += nv_loc;
      std::memcpy(in_raw.data() + ro * H, a_w.data() + (tp_rank * nv_loc) * H, nv_loc * H * 2); ro += nv_loc;
      bf16_tile_2d(in_tiled.data(), in_raw.data(), in_loc, H);
      wr.add_entry(dp + ".lin.in_all", Q4Fmt::kTiledBF16, {in_loc, H}, in_tiled.data(), in_tiled.size() * 2);

      // Slice conv1d [2*q_full + v_full, 1, 4], dt_bias [nv], A_log [nv]
      uint32_t ck = hdr.lin_conv_k;
      std::vector<uint16_t> conv_full((2 * q_full_r + v_full_r) * ck), conv_loc(c_loc * ck);
      ckpt.read_bytes(lp + ".conv1d.weight", conv_full.data());
      std::memcpy(conv_loc.data(), conv_full.data() + (tp_rank * q_loc_r) * ck, q_loc_r * ck * 2);
      std::memcpy(conv_loc.data() + q_loc_r * ck, conv_full.data() + (q_full_r + tp_rank * q_loc_r) * ck, q_loc_r * ck * 2);
      std::memcpy(conv_loc.data() + 2 * q_loc_r * ck, conv_full.data() + (2 * q_full_r + tp_rank * v_loc_r) * ck, v_loc_r * ck * 2);
      wr.add_entry(dp + ".lin.conv1d", Q4Fmt::kRawBF16, {c_loc, 1, ck}, conv_loc.data(), conv_loc.size() * 2);

      std::vector<uint16_t> dt_full(hdr.lin_v_heads), A_full(hdr.lin_v_heads);
      ckpt.read_bytes(lp + ".dt_bias", dt_full.data());
      ckpt.read_bytes(lp + ".A_log", A_full.data());
      wr.add_entry(dp + ".lin.dt_bias", Q4Fmt::kRawBF16, {nv_loc}, dt_full.data() + tp_rank * nv_loc, nv_loc * 2);
      wr.add_entry(dp + ".lin.A_log", Q4Fmt::kRawBF16, {nv_loc}, A_full.data() + tp_rank * nv_loc, nv_loc * 2);
      write_raw_bf16(lp + ".norm.weight", dp + ".lin.norm");
      write_tiled_2d_slice(lp + ".out_proj.weight", dp + ".lin.out_proj", 0, H, tp_rank * v_loc_r, v_loc_r);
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

      // Write flat ple_ngram.bin (full 16 heads for TP=1, or 8 heads [head_start..head_end) for TP=2)
      if (!out_ple.empty()) {
        const uint64_t row_bytes = hdr.ple_is_fp8 ? 128ULL : 256ULL;
        uint64_t head_offsets[17]{};
        for (uint64_t h_i = 0; h_i < 16; ++h_i) {
          head_offsets[h_i + 1] = head_offsets[h_i] + nth_prime_after_u64(hdr.ngram_vocab_base - 1, h_i + 1);
        }
        uint64_t want_r0 = (tp_size == 1) ? 0ULL : (tp_rank == 0 ? 0ULL : head_offsets[8]);
        uint64_t want_r1 = (tp_size == 1) ? hdr.ngram_padded_rows : (tp_rank == 0 ? head_offsets[8] : hdr.ngram_padded_rows);
        uint64_t want_b0 = want_r0 * row_bytes;
        uint64_t want_b1 = want_r1 * row_bytes;

        int pfd = open(out_ple.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        Q4_CHECK(pfd >= 0, "Cannot create %s", out_ple.c_str());
        uint64_t global_b = 0, out_b = 0;
        for (uint32_t s = 0; s < hdr.split_ngram_parts; ++s) {
          std::string sname = pp + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
          const auto& sinf = ckpt.info(sname);
          uint64_t sb0 = global_b, sb1 = global_b + sinf.nbytes;
          global_b = sb1;
          uint64_t ov0 = std::max(sb0, want_b0), ov1 = std::min(sb1, want_b1);
          if (ov0 >= ov1) continue;

          std::vector<uint8_t> sbuf(sinf.nbytes);
          ckpt.read_bytes(sname, sbuf.data());
          size_t rem = ov1 - ov0;
          const uint8_t* ptr = sbuf.data() + (ov0 - sb0);
          while (rem > 0) {
            ssize_t w = pwrite(pfd, ptr, rem, out_b);
            Q4_CHECK(w > 0, "PLE pwrite failed");
            ptr += w;
            out_b += w;
            rem -= w;
          }
          posix_fadvise(pfd, (out_b - (ov1 - ov0)) & ~4095ULL, (ov1 - ov0) & ~4095ULL, POSIX_FADV_DONTNEED);
        }
        // Pad file length up to 4096B boundary so O_DIRECT 512B sector reads on the last row never hit short-read EOF!
        uint64_t aligned_out_b = (out_b + 4095ULL) & ~4095ULL;
        if (aligned_out_b > out_b) {
          Q4_CHECK(ftruncate(pfd, aligned_out_b) == 0, "PLE ftruncate pad failed");
        }
        fsync(pfd);
        posix_fadvise(pfd, 0, 0, POSIX_FADV_DONTNEED);
        close(pfd);
        std::printf("Wrote PLE table %s: %.3f GiB (%llu rows x %llu B, fp8=%u, tp=%u/%u)\n",
                    out_ple.c_str(), out_b / (1024.0 * 1024.0 * 1024.0),
                    (unsigned long long)(want_r1 - want_r0), (unsigned long long)row_bytes,
                    hdr.ple_is_fp8, tp_rank, tp_size);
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
  uint32_t tp_size = 1, tp_rank = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_q4w = argv[++i];
    else if ((a == "--ple-out" || a == "--ple") && i + 1 < argc) out_ple = argv[++i];
    else if (a == "--tp-size" && i + 1 < argc) tp_size = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--tp-rank" && i + 1 < argc) tp_rank = static_cast<uint32_t>(std::stoul(argv[++i]));
    else if (a == "--plan") plan = true;
    else q4::die("Unknown arg: %s", a.c_str());
  }
  Q4_CHECK(!ckpt.empty(), "Usage: q4w_convert --ckpt DIR [--plan | --out FILE.q4w --ple PLE.bin] [--tp-size 1|2 --tp-rank 0|1]");
  if (!plan) Q4_CHECK(!out_q4w.empty(), "--out required unless --plan");
  q4::convert_checkpoint(ckpt, out_q4w, out_ple, plan, tp_size, tp_rank);
  return 0;
}
