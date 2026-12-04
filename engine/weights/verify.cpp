// Independent byte-for-byte verifier for .q4w + ple_ngram.bin (supports TP=1 and TP=2):
// 1. Verifies every Q4WTensorEntry's CRC32C checksum.
// 2. Un-tiles and un-fuses every converted tensor (or exact TP rank slice) back to canonical
//    row-major layout and compares 100% of bytes against the original HuggingFace safetensors shards.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "weights/q4w.h"
#include "weights/safetensors_io.h"

namespace q4 {

static void pread_exact(int fd, void* dst, size_t nbytes, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t rem = nbytes;
  uint64_t start_off = off;
  while (rem > 0) {
    size_t ch = rem > (64ULL << 20) ? (64ULL << 20) : rem;
    ssize_t r = pread(fd, p, ch, off);
    Q4_CHECK(r > 0, "pread_exact failed at off=%llu", (unsigned long long)off);
    p += r;
    off += r;
    rem -= r;
  }
  posix_fadvise(fd, start_off & ~4095ULL, (nbytes + 8191ULL) & ~4095ULL, POSIX_FADV_DONTNEED);
}

static void verify_rank(SafetensorCkpt& ckpt, const std::string& q4w_path, const std::string& ple_path,
                        std::set<std::string>& touched_tensors, uint64_t& total_verified_bytes) {
  double t0 = monotonic_sec();
  int fd = open(q4w_path.c_str(), O_RDONLY);
  Q4_CHECK(fd >= 0, "Cannot open %s", q4w_path.c_str());

  Q4WHeader hdr{};
  pread_exact(fd, &hdr, sizeof(hdr), 0);
  Q4_CHECK(std::memcmp(hdr.magic, "Q4W1\0\0\0\0", 8) == 0 && hdr.version == 1, "Bad Q4W header");
  const uint32_t tp_size = hdr.eff_tp();
  const uint32_t tp_rank = hdr.tp_rank;
  Q4_CHECK((tp_size == 1 || tp_size == 2) && tp_rank < tp_size,
           "Invalid TP header tp_rank=%u tp_size=%u", tp_rank, tp_size);

  std::vector<Q4WTensorEntry> entries(hdr.num_entries);
  pread_exact(fd, entries.data(), entries.size() * sizeof(Q4WTensorEntry), hdr.table_offset);

  std::map<std::string, Q4WTensorEntry> emap;
  uint64_t total_crc_bytes = 0;
  for (const auto& e : entries) {
    std::vector<uint8_t> buf(e.nbytes);
    pread_exact(fd, buf.data(), e.nbytes, e.offset);
    uint32_t crc = crc32c_compute(buf.data(), e.nbytes);
    Q4_CHECK(crc == e.crc32c, "CRC32C mismatch on %s: got %08x expected %08x", e.name, crc, e.crc32c);
    emap[e.name] = e;
    total_crc_bytes += e.nbytes;
  }
  std::printf("[tp=%u/%u] CRC32C verified on all %u Q4W entries (%.3f GiB)\n",
              tp_rank, tp_size, hdr.num_entries, total_crc_bytes / (1024.0 * 1024.0 * 1024.0));

  uint64_t rank_verified_bytes = 0;

  auto fail_diff = [&](const std::string& ckpt_name, const uint8_t* got, const uint8_t* exp, size_t n) {
    if (std::memcmp(got, exp, n) != 0) {
      for (size_t i = 0; i < n; ++i) {
        if (got[i] != exp[i]) {
          die("Byte mismatch on %s at slice byte %zu: got 0x%02x expected 0x%02x",
              ckpt_name.c_str(), i, got[i], exp[i]);
        }
      }
    }
  };

  auto check_bytes_eq = [&](const std::string& ckpt_name, const void* got, size_t nbytes) {
    const auto& inf = ckpt.info(ckpt_name);
    Q4_CHECK(inf.nbytes == nbytes, "Size mismatch on %s: got %zu vs %llu",
             ckpt_name.c_str(), nbytes, (unsigned long long)inf.nbytes);
    std::vector<uint8_t> ref(nbytes);
    ckpt.read_bytes(ckpt_name, ref.data());
    fail_diff(ckpt_name, static_cast<const uint8_t*>(got), ref.data(), nbytes);
    touched_tensors.insert(ckpt_name);
    rank_verified_bytes += nbytes;
  };

  auto check_2d_slice_eq = [&](const std::string& ckpt_name, const void* got, size_t elem_bytes,
                               uint64_t r0, uint64_t r_cnt, uint64_t c0, uint64_t c_cnt) {
    const auto& inf = ckpt.info(ckpt_name);
    uint64_t N = inf.shape[0], K = (inf.shape.size() >= 2) ? inf.shape[1] : 1;
    if (inf.shape.size() == 3) K = inf.shape[1] * inf.shape[2];
    Q4_CHECK(r0 + r_cnt <= N && c0 + c_cnt <= K, "2D slice out of range on %s", ckpt_name.c_str());
    Q4_CHECK(inf.nbytes == N * K * elem_bytes, "Unexpected byte size on %s", ckpt_name.c_str());
    std::vector<uint8_t> ref(inf.nbytes);
    ckpt.read_bytes(ckpt_name, ref.data());
    const auto* g = static_cast<const uint8_t*>(got);
    size_t row_b = c_cnt * elem_bytes;
    for (uint64_t r = 0; r < r_cnt; ++r) {
      const uint8_t* exp_row = ref.data() + ((r0 + r) * K + c0) * elem_bytes;
      fail_diff(ckpt_name, g + r * row_b, exp_row, row_b);
    }
    touched_tensors.insert(ckpt_name);
    rank_verified_bytes += r_cnt * row_b;
  };

  auto check_raw = [&](const std::string& ckpt_name, const std::string& qname) {
    const auto& e = emap.at(qname);
    std::vector<uint8_t> buf(e.nbytes);
    pread_exact(fd, buf.data(), e.nbytes, e.offset);
    check_bytes_eq(ckpt_name, buf.data(), e.nbytes);
  };

  auto check_tiled_2d = [&](const std::string& ckpt_name, const std::string& qname) {
    const auto& e = emap.at(qname);
    uint64_t N = e.shape[0], K = e.shape[1];
    std::vector<uint16_t> tiled(N * K), untiled(N * K);
    pread_exact(fd, tiled.data(), e.nbytes, e.offset);
    bf16_untile_2d(untiled.data(), tiled.data(), N, K);
    check_bytes_eq(ckpt_name, untiled.data(), e.nbytes);
  };

  auto check_tiled_2d_slice = [&](const std::string& ckpt_name, const std::string& qname,
                                  uint64_t r0, uint64_t r_cnt, uint64_t c0, uint64_t c_cnt) {
    const auto& e = emap.at(qname);
    Q4_CHECK(e.shape[0] == r_cnt && e.shape[1] == c_cnt, "Shape mismatch on %s", qname.c_str());
    std::vector<uint16_t> tiled(r_cnt * c_cnt), untiled(r_cnt * c_cnt);
    pread_exact(fd, tiled.data(), e.nbytes, e.offset);
    bf16_untile_2d(untiled.data(), tiled.data(), r_cnt, c_cnt);
    check_2d_slice_eq(ckpt_name, untiled.data(), 2, r0, r_cnt, c0, c_cnt);
  };

  auto check_fused_tiled = [&](const std::vector<std::string>& ckpt_names, const std::string& qname) {
    const auto& e = emap.at(qname);
    uint64_t N = e.shape[0], K = e.shape[1];
    std::vector<uint16_t> tiled(N * K), untiled(N * K);
    pread_exact(fd, tiled.data(), e.nbytes, e.offset);
    bf16_untile_2d(untiled.data(), tiled.data(), N, K);
    uint64_t row_off = 0;
    for (const auto& cn : ckpt_names) {
      uint64_t rows = ckpt.info(cn).shape[0];
      check_bytes_eq(cn, untiled.data() + row_off * K, rows * K * 2);
      row_off += rows;
    }
  };

  const uint32_t H = hdr.hidden_size, E = hdr.num_experts;
  const uint32_t MI = hdr.moe_inter, SI = hdr.shared_inter;
  const uint32_t MI_loc = MI / tp_size, SI_loc = SI / tp_size;
  const uint32_t V_loc = hdr.vocab_size / tp_size;
  std::string lmp = ckpt.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";

  auto check_hc = [&](const std::string& sp, const std::string& dp, bool has_inj) {
    check_raw(sp + ".hc_norm.weight", dp + ".norm");
    check_tiled_2d(sp + ".input_mix_weight_down.weight", dp + ".down");
    check_tiled_2d(sp + ".input_mix_weight_up.weight", dp + ".up");
    if (has_inj) check_raw(sp + ".block_inject_weight.weight", dp + ".inj");
  };

  auto check_qsa = [&](const std::string& sp, const std::string& dp) {
    uint64_t q_loc = (uint64_t)(hdr.q_heads / tp_size) * (hdr.head_dim * 2);
    uint64_t kv_loc = (uint64_t)(hdr.kv_heads / tp_size) * hdr.head_dim;
    uint64_t iqk_rows = (uint64_t)(hdr.idx_q_heads + hdr.idx_kv_heads) * hdr.idx_head_dim;
    uint64_t tot_N = q_loc + 2 * kv_loc + iqk_rows;
    const auto& e = emap.at(dp + ".in_all");
    Q4_CHECK(e.shape[0] == tot_N && e.shape[1] == H, "Bad qsa.in_all shape");
    std::vector<uint16_t> tiled(tot_N * H), untiled(tot_N * H);
    pread_exact(fd, tiled.data(), e.nbytes, e.offset);
    bf16_untile_2d(untiled.data(), tiled.data(), tot_N, H);
    check_2d_slice_eq(sp + ".q_proj.weight", untiled.data(), 2, tp_rank * q_loc, q_loc, 0, H);
    check_2d_slice_eq(sp + ".k_proj.weight", untiled.data() + q_loc * H, 2, tp_rank * kv_loc, kv_loc, 0, H);
    check_2d_slice_eq(sp + ".v_proj.weight", untiled.data() + (q_loc + kv_loc) * H, 2, tp_rank * kv_loc, kv_loc, 0, H);
    check_bytes_eq(sp + ".indexer.index_qk_proj.weight", untiled.data() + (q_loc + 2 * kv_loc) * H, iqk_rows * H * 2);

    check_raw(sp + ".q_norm.weight", dp + ".q_norm");
    check_raw(sp + ".k_norm.weight", dp + ".k_norm");
    check_raw(sp + ".indexer.q_layernorm.weight", dp + ".iq_norm");
    check_raw(sp + ".indexer.k_layernorm.weight", dp + ".ik_norm");
    uint64_t o_k_loc = (uint64_t)(hdr.q_heads / tp_size) * hdr.head_dim;
    check_tiled_2d_slice(sp + ".o_proj.weight", dp + ".o_proj", 0, H, tp_rank * o_k_loc, o_k_loc);
  };

  auto check_moe = [&](const std::string& sp, const std::string& dp) {
    {
      const auto& e = emap.at(dp + ".shared_and_router");
      uint64_t tot_N = e.shape[0];
      Q4_CHECK(tot_N == 2 * SI_loc + E + 8, "Bad shared_and_router shape");
      std::vector<uint16_t> tiled(tot_N * H), untiled(tot_N * H), sg(SI_loc * H), su(SI_loc * H);
      pread_exact(fd, tiled.data(), e.nbytes, e.offset);
      bf16_untile_2d(untiled.data(), tiled.data(), tot_N, H);
      for (uint32_t m = 0; m < SI_loc; ++m) {
        std::memcpy(sg.data() + m * H, untiled.data() + (2 * m) * H, H * 2);
        std::memcpy(su.data() + m * H, untiled.data() + (2 * m + 1) * H, H * 2);
      }
      check_2d_slice_eq(sp + ".shared_expert.gate_proj.weight", sg.data(), 2, tp_rank * SI_loc, SI_loc, 0, H);
      check_2d_slice_eq(sp + ".shared_expert.up_proj.weight", su.data(), 2, tp_rank * SI_loc, SI_loc, 0, H);
      check_bytes_eq(sp + ".gate.weight", untiled.data() + (2 * SI_loc) * H, size_t(E) * H * 2);
      check_bytes_eq(sp + ".shared_expert_gate.weight", untiled.data() + (2 * SI_loc + E) * H, H * 2);
    }
    check_tiled_2d_slice(sp + ".shared_expert.down_proj.weight", dp + ".shared_down",
                         0, H, tp_rank * SI_loc, SI_loc);
    if (hdr.moe_is_fp8) {
      const uint32_t mb_loc = MI_loc / 128, hb_cnt = H / 128;
      size_t per_gu = size_t(2 * MI_loc) * H;
      size_t per_dn = size_t(H) * MI_loc;
      const auto& e_gu = emap.at(dp + ".exp_gate_up");
      const auto& e_gus = emap.at(dp + ".exp_gate_up_scale");
      const auto& e_dn = emap.at(dp + ".exp_down");
      const auto& e_dns = emap.at(dp + ".exp_down_scale");

      std::vector<uint8_t> gu_tiled(e_gu.nbytes), dn_tiled(e_dn.nbytes);
      std::vector<float> gu_scales(size_t(E) * mb_loc * hb_cnt * 2);
      std::vector<float> dn_scales(size_t(E) * hb_cnt * mb_loc);
      pread_exact(fd, gu_tiled.data(), e_gu.nbytes, e_gu.offset);
      pread_exact(fd, gu_scales.data(), e_gus.nbytes, e_gus.offset);
      pread_exact(fd, dn_tiled.data(), e_dn.nbytes, e_dn.offset);
      pread_exact(fd, dn_scales.data(), e_dns.nbytes, e_dns.offset);

      std::vector<uint8_t> gu_tmp(per_gu), g_un(size_t(MI_loc) * H), u_un(size_t(MI_loc) * H), d_un(per_dn);
      std::vector<float> gs(mb_loc * hb_cnt), us(mb_loc * hb_cnt);
      for (uint32_t ex = 0; ex < E; ++ex) {
        std::string ep = sp + ".experts." + std::to_string(ex);
        fp8_untile_2d(gu_tmp.data(), gu_tiled.data() + size_t(ex) * per_gu, 2 * MI_loc, H);
        for (uint32_t m = 0; m < MI_loc; ++m) {
          std::memcpy(g_un.data() + size_t(m) * H, gu_tmp.data() + size_t(2 * m) * H, H);
          std::memcpy(u_un.data() + size_t(m) * H, gu_tmp.data() + size_t(2 * m + 1) * H, H);
        }
        const float* s_src = gu_scales.data() + size_t(ex) * mb_loc * hb_cnt * 2;
        for (size_t idx = 0; idx < size_t(mb_loc) * hb_cnt; ++idx) {
          gs[idx] = s_src[2 * idx + 0];
          us[idx] = s_src[2 * idx + 1];
        }
        check_2d_slice_eq(ep + ".gate_proj.weight", g_un.data(), 1, tp_rank * MI_loc, MI_loc, 0, H);
        check_2d_slice_eq(ep + ".up_proj.weight", u_un.data(), 1, tp_rank * MI_loc, MI_loc, 0, H);
        check_2d_slice_eq(ep + ".gate_proj.weight_scale_inv", gs.data(), 4, tp_rank * mb_loc, mb_loc, 0, hb_cnt);
        check_2d_slice_eq(ep + ".up_proj.weight_scale_inv", us.data(), 4, tp_rank * mb_loc, mb_loc, 0, hb_cnt);

        fp8_untile_2d(d_un.data(), dn_tiled.data() + size_t(ex) * per_dn, H, MI_loc);
        check_2d_slice_eq(ep + ".down_proj.weight", d_un.data(), 1, 0, H, tp_rank * MI_loc, MI_loc);
        check_2d_slice_eq(ep + ".down_proj.weight_scale_inv",
                          dn_scales.data() + size_t(ex) * hb_cnt * mb_loc, 4,
                          0, hb_cnt, tp_rank * mb_loc, mb_loc);
      }
    } else {
      {
        const auto& e = emap.at(dp + ".exp_gate_up");
        size_t per_loc = size_t(2 * MI_loc) * H;
        size_t per_full = size_t(2 * MI) * H;
        std::vector<uint16_t> tiled(size_t(E) * per_loc), tmp(per_loc);
        pread_exact(fd, tiled.data(), e.nbytes, e.offset);
        std::string cn = sp + ".experts.gate_up_proj";
        std::vector<uint16_t> ref_all(size_t(E) * per_full);
        ckpt.read_bytes(cn, ref_all.data());
        for (uint32_t ex = 0; ex < E; ++ex) {
          bf16_untile_2d(tmp.data(), tiled.data() + size_t(ex) * per_loc, 2 * MI_loc, H);
          const uint16_t* esrc = ref_all.data() + size_t(ex) * per_full;
          for (uint32_t m = 0; m < MI_loc; ++m) {
            uint32_t m_src = tp_rank * MI_loc + m;
            fail_diff(cn, reinterpret_cast<const uint8_t*>(tmp.data() + (2 * m) * H),
                      reinterpret_cast<const uint8_t*>(esrc + m_src * H), H * 2);
            fail_diff(cn, reinterpret_cast<const uint8_t*>(tmp.data() + (2 * m + 1) * H),
                      reinterpret_cast<const uint8_t*>(esrc + (MI + m_src) * H), H * 2);
          }
        }
        touched_tensors.insert(cn);
        rank_verified_bytes += e.nbytes;
      }
      {
        const auto& e = emap.at(dp + ".exp_down");
        size_t per_loc = size_t(H) * MI_loc;
        size_t per_full = size_t(H) * MI;
        std::vector<uint16_t> tiled(size_t(E) * per_loc), un(per_loc);
        pread_exact(fd, tiled.data(), e.nbytes, e.offset);
        std::string cn = sp + ".experts.down_proj";
        std::vector<uint16_t> ref_all(size_t(E) * per_full);
        ckpt.read_bytes(cn, ref_all.data());
        for (uint32_t ex = 0; ex < E; ++ex) {
          bf16_untile_2d(un.data(), tiled.data() + size_t(ex) * per_loc, H, MI_loc);
          const uint16_t* esrc = ref_all.data() + size_t(ex) * per_full;
          for (uint32_t r = 0; r < H; ++r) {
            fail_diff(cn, reinterpret_cast<const uint8_t*>(un.data() + size_t(r) * MI_loc),
                      reinterpret_cast<const uint8_t*>(esrc + size_t(r) * MI + tp_rank * MI_loc), MI_loc * 2);
          }
        }
        touched_tensors.insert(cn);
        rank_verified_bytes += e.nbytes;
      }
    }
  };

  check_raw(lmp + ".embed_tokens.weight", "embed_tokens");
  check_tiled_2d_slice("lm_head.weight", "lm_head", tp_rank * V_loc, V_loc, 0, H);
  check_hc(lmp + ".hyper_connection_mixer", "hc_mixer", false);

  for (uint32_t l = 0; l < hdr.num_layers; ++l) {
    std::string sp = lmp + ".layers." + std::to_string(l);
    std::string dp = "L" + std::to_string(l);
    check_hc(sp + ".attn_hyper_connection", dp + ".attn_hc", true);
    check_hc(sp + ".mlp_hyper_connection", dp + ".mlp_hc", true);
    if (hdr.layer_types[l] == 0) {
      std::string lp = sp + ".linear_attn";
      uint64_t q_full_r = (uint64_t)hdr.lin_k_heads * hdr.lin_k_dim;
      uint64_t v_full_r = (uint64_t)hdr.lin_v_heads * hdr.lin_v_dim;
      uint64_t q_loc_r = q_full_r / tp_size;
      uint64_t v_loc_r = v_full_r / tp_size;
      uint64_t nv_loc = hdr.lin_v_heads / tp_size;
      uint64_t c_loc = 2 * q_loc_r + v_loc_r;
      uint64_t in_loc = c_loc + v_loc_r + 2 * nv_loc;

      {
        const auto& e = emap.at(dp + ".lin.in_all");
        Q4_CHECK(e.shape[0] == in_loc && e.shape[1] == H, "Bad lin.in_all shape");
        std::vector<uint16_t> tiled(in_loc * H), un(in_loc * H);
        pread_exact(fd, tiled.data(), e.nbytes, e.offset);
        bf16_untile_2d(un.data(), tiled.data(), in_loc, H);
        uint64_t ro = 0;
        check_2d_slice_eq(lp + ".in_proj_qkv.weight", un.data() + ro * H, 2, tp_rank * q_loc_r, q_loc_r, 0, H); ro += q_loc_r;
        check_2d_slice_eq(lp + ".in_proj_qkv.weight", un.data() + ro * H, 2, q_full_r + tp_rank * q_loc_r, q_loc_r, 0, H); ro += q_loc_r;
        check_2d_slice_eq(lp + ".in_proj_qkv.weight", un.data() + ro * H, 2, 2 * q_full_r + tp_rank * v_loc_r, v_loc_r, 0, H); ro += v_loc_r;
        check_2d_slice_eq(lp + ".in_proj_z.weight", un.data() + ro * H, 2, tp_rank * v_loc_r, v_loc_r, 0, H); ro += v_loc_r;
        check_2d_slice_eq(lp + ".in_proj_b.weight", un.data() + ro * H, 2, tp_rank * nv_loc, nv_loc, 0, H); ro += nv_loc;
        check_2d_slice_eq(lp + ".in_proj_a.weight", un.data() + ro * H, 2, tp_rank * nv_loc, nv_loc, 0, H); ro += nv_loc;
      }
      {
        uint32_t ck = hdr.lin_conv_k;
        const auto& e = emap.at(dp + ".lin.conv1d");
        std::vector<uint16_t> got(c_loc * ck);
        pread_exact(fd, got.data(), e.nbytes, e.offset);
        check_2d_slice_eq(lp + ".conv1d.weight", got.data(), 2, tp_rank * q_loc_r, q_loc_r, 0, ck);
        check_2d_slice_eq(lp + ".conv1d.weight", got.data() + q_loc_r * ck, 2, q_full_r + tp_rank * q_loc_r, q_loc_r, 0, ck);
        check_2d_slice_eq(lp + ".conv1d.weight", got.data() + 2 * q_loc_r * ck, 2, 2 * q_full_r + tp_rank * v_loc_r, v_loc_r, 0, ck);
      }
      {
        const auto& ed = emap.at(dp + ".lin.dt_bias");
        const auto& ea = emap.at(dp + ".lin.A_log");
        std::vector<uint16_t> dt(nv_loc), al(nv_loc);
        pread_exact(fd, dt.data(), ed.nbytes, ed.offset);
        pread_exact(fd, al.data(), ea.nbytes, ea.offset);
        check_2d_slice_eq(lp + ".dt_bias", dt.data(), 2, tp_rank * nv_loc, nv_loc, 0, 1);
        check_2d_slice_eq(lp + ".A_log", al.data(), 2, tp_rank * nv_loc, nv_loc, 0, 1);
      }
      check_raw(lp + ".norm.weight", dp + ".lin.norm");
      check_tiled_2d_slice(lp + ".out_proj.weight", dp + ".lin.out_proj", 0, H, tp_rank * v_loc_r, v_loc_r);
    } else {
      check_qsa(sp + ".self_attn", dp + ".qsa");
    }
    check_moe(sp + ".mlp", dp + ".moe");

    if ((int32_t)l == hdr.ple_layer_idx) {
      std::string pp = sp + ".ple";
      check_fused_tiled({pp + ".key_proj.weight", pp + ".value_proj.weight"}, dp + ".ple.kv_proj");
      check_raw(pp + ".norm_key.weight", dp + ".ple.norm_key");
      check_raw(pp + ".norm_query.weight", dp + ".ple.norm_query");
      check_raw(pp + ".norm_conv.weight", dp + ".ple.norm_conv");
      check_raw(pp + ".conv1d.weight", dp + ".ple.conv1d");
      check_raw(pp + ".ple_embedding.layer_multipliers", dp + ".ple.multipliers");
      if (hdr.ple_is_fp8) {
        check_raw(pp + ".ple_embedding.ngram_embedding.weight_scale", dp + ".ple.weight_scale");
      }
      if (ckpt.has(pp + ".ple_embedding.ngram_heads_vocab_sizes")) {
        uint64_t ng_heads = (hdr.ngram_size - 1) * hdr.heads_per_ngram;
        std::vector<int64_t> exp_sz(ng_heads), exp_off(ng_heads);
        int64_t acc = 0;
        for (uint64_t h_i = 0; h_i < ng_heads; ++h_i) {
          exp_sz[h_i] = static_cast<int64_t>(nth_prime_after_u64(hdr.ngram_vocab_base - 1, h_i + 1));
          exp_off[h_i] = acc;
          acc += exp_sz[h_i];
        }
        check_bytes_eq(pp + ".ple_embedding.ngram_heads_vocab_sizes", exp_sz.data(), exp_sz.size() * 8);
        check_bytes_eq(pp + ".ple_embedding.ngram_heads_offsets", exp_off.data(), exp_off.size() * 8);
      }

      if (!ple_path.empty()) {
        const uint64_t row_bytes = hdr.ple_is_fp8 ? 128ULL : 256ULL;
        uint64_t head_offsets[17]{};
        for (uint64_t h_i = 0; h_i < 16; ++h_i) {
          head_offsets[h_i + 1] = head_offsets[h_i] + nth_prime_after_u64(hdr.ngram_vocab_base - 1, h_i + 1);
        }
        uint64_t want_r0 = (tp_size == 1) ? 0ULL : (tp_rank == 0 ? 0ULL : head_offsets[8]);
        uint64_t want_r1 = (tp_size == 1) ? hdr.ngram_padded_rows : (tp_rank == 0 ? head_offsets[8] : hdr.ngram_padded_rows);
        uint64_t want_b0 = want_r0 * row_bytes;
        uint64_t want_b1 = want_r1 * row_bytes;

        int pfd = open(ple_path.c_str(), O_RDONLY);
        Q4_CHECK(pfd >= 0, "Cannot open PLE %s", ple_path.c_str());
        uint64_t global_b = 0, poff = 0;
        for (uint32_t s = 0; s < hdr.split_ngram_parts; ++s) {
          std::string sname = pp + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
          const auto& sinf = ckpt.info(sname);
          uint64_t sb0 = global_b, sb1 = global_b + sinf.nbytes;
          global_b = sb1;
          uint64_t ov0 = std::max(sb0, want_b0), ov1 = std::min(sb1, want_b1);
          if (ov0 >= ov1) continue;
          size_t ov_len = ov1 - ov0;
          std::vector<uint8_t> got_buf(ov_len), ref_buf(sinf.nbytes);
          pread_exact(pfd, got_buf.data(), ov_len, poff);
          ckpt.read_bytes(sname, ref_buf.data());
          fail_diff(sname, got_buf.data(), ref_buf.data() + (ov0 - sb0), ov_len);
          touched_tensors.insert(sname);
          rank_verified_bytes += ov_len;
          poff += ov_len;
        }
        Q4_CHECK(poff == want_b1 - want_b0, "PLE shard length mismatch: verified %llu vs %llu",
                 (unsigned long long)poff, (unsigned long long)(want_b1 - want_b0));
        close(pfd);
      }
    }
  }

  if (hdr.has_mtp) {
    check_raw("mtp.pre_fc_norm_embedding.weight", "mtp.pre_norm_emb");
    check_raw("mtp.pre_fc_norm_hidden.weight", "mtp.pre_norm_hid");
    check_tiled_2d("mtp.fc_embedding.weight", "mtp.fc_emb");
    check_tiled_2d("mtp.fc_hidden.weight", "mtp.fc_hid");
    check_hc("mtp.layers.0.attn_hyper_connection", "mtp.attn_hc", true);
    check_qsa("mtp.layers.0.self_attn", "mtp.qsa");
    check_hc("mtp.layers.0.mlp_hyper_connection", "mtp.mlp_hc", true);
    check_moe("mtp.layers.0.mlp", "mtp.moe");
    check_hc("mtp.hyper_connection_mixer", "mtp.hc_mixer", false);
  }

  if (hdr.has_vision) {
    for (const auto& kv : ckpt.all()) {
      if (kv.first.rfind("model.visual.", 0) == 0) {
        check_raw(kv.first, kv.first.substr(6));
      }
    }
  }

  close(fd);
  total_verified_bytes += rank_verified_bytes;
  std::printf("[tp=%u/%u] PASSED %s: verified %.3f GiB (0 bad bytes) in %.2f s\n",
              tp_rank, tp_size, q4w_path.c_str(),
              rank_verified_bytes / (1024.0 * 1024.0 * 1024.0), monotonic_sec() - t0);
}

static void verify_files(const std::string& ckpt_dir,
                         const std::string& q4w_path, const std::string& ple_path,
                         const std::string& q4w_r1_path, const std::string& ple_r1_path) {
  double t0 = monotonic_sec();
  SafetensorCkpt ckpt(ckpt_dir);
  std::set<std::string> touched;
  uint64_t total_bytes = 0;

  verify_rank(ckpt, q4w_path, ple_path, touched, total_bytes);
  if (!q4w_r1_path.empty()) {
    verify_rank(ckpt, q4w_r1_path, ple_r1_path, touched, total_bytes);
  }

  // If TP=1 (with ple) or TP=2 with both ranks provided, 100% of checkpoint tensors must be covered!
  int fd0 = open(q4w_path.c_str(), O_RDONLY);
  Q4WHeader h0{};
  pread_exact(fd0, &h0, sizeof(h0), 0);
  close(fd0);
  if ((h0.eff_tp() == 1 && !ple_path.empty()) || (!q4w_r1_path.empty() && !ple_path.empty() && !ple_r1_path.empty())) {
    Q4_CHECK(touched.size() == ckpt.all().size(),
             "Unverified checkpoint tensors remaining: verified %zu of %zu",
             touched.size(), ckpt.all().size());
  }
  std::printf("PASSED ALL: verified %zu/%zu checkpoint tensors (%.3f GiB compared, 0 bad bytes) in %.2f s\n",
              touched.size(), ckpt.all().size(),
              total_bytes / (1024.0 * 1024.0 * 1024.0), monotonic_sec() - t0);
}

}  // namespace q4

int main(int argc, char** argv) {
  std::string ckpt, q4w, ple, q4w_r1, ple_r1;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if ((a == "--file" || a == "--q4w" || a == "--weights") && i + 1 < argc) q4w = argv[++i];
    else if (a == "--ple" && i + 1 < argc) ple = argv[++i];
    else if (a == "--q4w-r1" && i + 1 < argc) q4w_r1 = argv[++i];
    else if (a == "--ple-r1" && i + 1 < argc) ple_r1 = argv[++i];
    else q4::die("Unknown arg: %s", a.c_str());
  }
  Q4_CHECK(!ckpt.empty() && !q4w.empty(),
           "Usage: q4w_verify --ckpt DIR --q4w FILE.q4w [--ple PLE.bin] [--q4w-r1 R1.q4w --ple-r1 PLE_R1.bin]");
  q4::verify_files(ckpt, q4w, ple, q4w_r1, ple_r1);
  return 0;
}
