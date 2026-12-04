// Independent byte-for-byte verifier for .q4w + ple_ngram.bin:
// 1. Verifies every Q4WTensorEntry's CRC32C checksum.
// 2. Un-tiles and un-fuses every single converted tensor back to canonical row-major layout and
//    compares 100% of bytes against the original HuggingFace safetensors shards (0 bit differences allowed).
#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "weights/q4w.h"
#include "weights/safetensors_io.h"

namespace q4 {

static void pread_exact(int fd, void* dst, size_t nbytes, uint64_t off) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  size_t rem = nbytes;
  while (rem > 0) {
    size_t ch = rem > (64ULL << 20) ? (64ULL << 20) : rem;
    ssize_t r = pread(fd, p, ch, off);
    Q4_CHECK(r > 0, "pread_exact failed at off=%llu", (unsigned long long)off);
    p += r;
    off += r;
    rem -= r;
  }
  posix_fadvise(fd, off & ~4095ULL, (nbytes + 8191ULL) & ~4095ULL, POSIX_FADV_DONTNEED);
}

static void verify_files(const std::string& ckpt_dir, const std::string& q4w_path, const std::string& ple_path) {
  double t0 = monotonic_sec();
  SafetensorCkpt ckpt(ckpt_dir);
  int fd = open(q4w_path.c_str(), O_RDONLY);
  Q4_CHECK(fd >= 0, "Cannot open %s", q4w_path.c_str());

  Q4WHeader hdr{};
  pread_exact(fd, &hdr, sizeof(hdr), 0);
  Q4_CHECK(std::memcmp(hdr.magic, "Q4W1\0\0\0\0", 8) == 0 && hdr.version == 1, "Bad Q4W header");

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
  std::printf("CRC32C verified on all %u Q4W entries (%.3f GiB)\n",
              hdr.num_entries, total_crc_bytes / (1024.0 * 1024.0 * 1024.0));

  size_t verified_ckpt_tensors = 0;
  uint64_t verified_ckpt_bytes = 0;

  auto check_bytes_eq = [&](const std::string& ckpt_name, const void* got, size_t nbytes) {
    const auto& inf = ckpt.info(ckpt_name);
    Q4_CHECK(inf.nbytes == nbytes, "Size mismatch on %s: got %zu vs %llu",
             ckpt_name.c_str(), nbytes, (unsigned long long)inf.nbytes);
    std::vector<uint8_t> ref(nbytes);
    ckpt.read_bytes(ckpt_name, ref.data());
    if (std::memcmp(got, ref.data(), nbytes) != 0) {
      for (size_t i = 0; i < nbytes; ++i) {
        if (static_cast<const uint8_t*>(got)[i] != ref[i]) {
          die("Byte mismatch on %s at byte %zu: got 0x%02x expected 0x%02x",
              ckpt_name.c_str(), i, static_cast<const uint8_t*>(got)[i], ref[i]);
        }
      }
    }
    verified_ckpt_tensors++;
    verified_ckpt_bytes += nbytes;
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

  const uint32_t H = hdr.hidden_size, E = hdr.num_experts, MI = hdr.moe_inter, SI = hdr.shared_inter;
  std::string lmp = ckpt.has("model.language_model.embed_tokens.weight") ? "model.language_model" : "model";

  auto check_hc = [&](const std::string& sp, const std::string& dp, bool has_inj) {
    check_raw(sp + ".hc_norm.weight", dp + ".norm");
    check_tiled_2d(sp + ".input_mix_weight_down.weight", dp + ".down");
    check_tiled_2d(sp + ".input_mix_weight_up.weight", dp + ".up");
    if (has_inj) check_raw(sp + ".block_inject_weight.weight", dp + ".inj");
  };

  auto check_qsa = [&](const std::string& sp, const std::string& dp) {
    check_fused_tiled({sp + ".q_proj.weight", sp + ".k_proj.weight", sp + ".v_proj.weight",
                       sp + ".indexer.index_qk_proj.weight"}, dp + ".in_all");
    check_raw(sp + ".q_norm.weight", dp + ".q_norm");
    check_raw(sp + ".k_norm.weight", dp + ".k_norm");
    check_raw(sp + ".indexer.q_layernorm.weight", dp + ".iq_norm");
    check_raw(sp + ".indexer.k_layernorm.weight", dp + ".ik_norm");
    check_tiled_2d(sp + ".o_proj.weight", dp + ".o_proj");
  };

  auto check_moe = [&](const std::string& sp, const std::string& dp) {
    {
      const auto& e = emap.at(dp + ".shared_and_router");
      uint64_t tot_N = e.shape[0];
      std::vector<uint16_t> tiled(tot_N * H), untiled(tot_N * H), sg(SI * H), su(SI * H);
      pread_exact(fd, tiled.data(), e.nbytes, e.offset);
      bf16_untile_2d(untiled.data(), tiled.data(), tot_N, H);
      for (uint32_t m = 0; m < SI; ++m) {
        std::memcpy(sg.data() + m * H, untiled.data() + (2 * m) * H, H * 2);
        std::memcpy(su.data() + m * H, untiled.data() + (2 * m + 1) * H, H * 2);
      }
      check_bytes_eq(sp + ".shared_expert.gate_proj.weight", sg.data(), sg.size() * 2);
      check_bytes_eq(sp + ".shared_expert.up_proj.weight", su.data(), su.size() * 2);
      check_bytes_eq(sp + ".gate.weight", untiled.data() + (2 * SI) * H, size_t(E) * H * 2);
      check_bytes_eq(sp + ".shared_expert_gate.weight", untiled.data() + (2 * SI + E) * H, H * 2);
    }
    check_tiled_2d(sp + ".shared_expert.down_proj.weight", dp + ".shared_down");
    if (hdr.moe_is_fp8) {
      const uint32_t mb_cnt = MI / 128, hb_cnt = H / 128;
      size_t per_gu = size_t(2 * MI) * H;
      size_t per_dn = size_t(H) * MI;
      const auto& e_gu = emap.at(dp + ".exp_gate_up");
      const auto& e_gus = emap.at(dp + ".exp_gate_up_scale");
      const auto& e_dn = emap.at(dp + ".exp_down");
      const auto& e_dns = emap.at(dp + ".exp_down_scale");

      std::vector<uint8_t> gu_tiled(e_gu.nbytes), dn_tiled(e_dn.nbytes);
      std::vector<float> gu_scales(size_t(E) * mb_cnt * hb_cnt * 2);
      std::vector<float> dn_scales(size_t(E) * hb_cnt * mb_cnt);
      pread_exact(fd, gu_tiled.data(), e_gu.nbytes, e_gu.offset);
      pread_exact(fd, gu_scales.data(), e_gus.nbytes, e_gus.offset);
      pread_exact(fd, dn_tiled.data(), e_dn.nbytes, e_dn.offset);
      pread_exact(fd, dn_scales.data(), e_dns.nbytes, e_dns.offset);

      std::vector<uint8_t> gu_tmp(per_gu), g_un(size_t(MI) * H), u_un(size_t(MI) * H), d_un(per_dn);
      std::vector<float> gs(mb_cnt * hb_cnt), us(mb_cnt * hb_cnt);
      for (uint32_t ex = 0; ex < E; ++ex) {
        std::string ep = sp + ".experts." + std::to_string(ex);
        fp8_untile_2d(gu_tmp.data(), gu_tiled.data() + size_t(ex) * per_gu, 2 * MI, H);
        for (uint32_t m = 0; m < MI; ++m) {
          std::memcpy(g_un.data() + size_t(m) * H, gu_tmp.data() + size_t(2 * m) * H, H);
          std::memcpy(u_un.data() + size_t(m) * H, gu_tmp.data() + size_t(2 * m + 1) * H, H);
        }
        const float* s_src = gu_scales.data() + size_t(ex) * mb_cnt * hb_cnt * 2;
        for (size_t idx = 0; idx < size_t(mb_cnt) * hb_cnt; ++idx) {
          gs[idx] = s_src[2 * idx + 0];
          us[idx] = s_src[2 * idx + 1];
        }
        check_bytes_eq(ep + ".gate_proj.weight", g_un.data(), g_un.size());
        check_bytes_eq(ep + ".up_proj.weight", u_un.data(), u_un.size());
        check_bytes_eq(ep + ".gate_proj.weight_scale_inv", gs.data(), gs.size() * sizeof(float));
        check_bytes_eq(ep + ".up_proj.weight_scale_inv", us.data(), us.size() * sizeof(float));

        fp8_untile_2d(d_un.data(), dn_tiled.data() + size_t(ex) * per_dn, H, MI);
        check_bytes_eq(ep + ".down_proj.weight", d_un.data(), d_un.size());
        check_bytes_eq(ep + ".down_proj.weight_scale_inv",
                       dn_scales.data() + size_t(ex) * hb_cnt * mb_cnt,
                       size_t(hb_cnt) * mb_cnt * sizeof(float));
      }
    } else {
      {
        const auto& e = emap.at(dp + ".exp_gate_up");
        size_t per_e = size_t(2 * MI) * H;
        std::vector<uint16_t> tiled(size_t(E) * per_e), un(size_t(E) * per_e), tmp(per_e);
        pread_exact(fd, tiled.data(), e.nbytes, e.offset);
        for (uint32_t ex = 0; ex < E; ++ex) {
          bf16_untile_2d(tmp.data(), tiled.data() + size_t(ex) * per_e, 2 * MI, H);
          uint16_t* dst_e = un.data() + size_t(ex) * per_e;
          for (uint32_t m = 0; m < MI; ++m) {
            std::memcpy(dst_e + m * H, tmp.data() + (2 * m) * H, H * 2);
            std::memcpy(dst_e + (MI + m) * H, tmp.data() + (2 * m + 1) * H, H * 2);
          }
        }
        check_bytes_eq(sp + ".experts.gate_up_proj", un.data(), un.size() * 2);
      }
      {
        const auto& e = emap.at(dp + ".exp_down");
        size_t per_e = size_t(H) * MI;
        std::vector<uint16_t> tiled(size_t(E) * per_e), un(size_t(E) * per_e);
        pread_exact(fd, tiled.data(), e.nbytes, e.offset);
        for (uint32_t ex = 0; ex < E; ++ex) {
          bf16_untile_2d(un.data() + size_t(ex) * per_e, tiled.data() + size_t(ex) * per_e, H, MI);
        }
        check_bytes_eq(sp + ".experts.down_proj", un.data(), un.size() * 2);
      }
    }
  };

  check_raw(lmp + ".embed_tokens.weight", "embed_tokens");
  check_tiled_2d("lm_head.weight", "lm_head");
  check_hc(lmp + ".hyper_connection_mixer", "hc_mixer", false);

  for (uint32_t l = 0; l < hdr.num_layers; ++l) {
    std::string sp = lmp + ".layers." + std::to_string(l);
    std::string dp = "L" + std::to_string(l);
    check_hc(sp + ".attn_hyper_connection", dp + ".attn_hc", true);
    check_hc(sp + ".mlp_hyper_connection", dp + ".mlp_hc", true);
    if (hdr.layer_types[l] == 0) {
      std::string lp = sp + ".linear_attn";
      check_fused_tiled({lp + ".in_proj_qkv.weight", lp + ".in_proj_z.weight",
                         lp + ".in_proj_b.weight", lp + ".in_proj_a.weight"}, dp + ".lin.in_all");
      check_raw(lp + ".conv1d.weight", dp + ".lin.conv1d");
      check_raw(lp + ".dt_bias", dp + ".lin.dt_bias");
      check_raw(lp + ".A_log", dp + ".lin.A_log");
      check_raw(lp + ".norm.weight", dp + ".lin.norm");
      check_tiled_2d(lp + ".out_proj.weight", dp + ".lin.out_proj");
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
        int pfd = open(ple_path.c_str(), O_RDONLY);
        Q4_CHECK(pfd >= 0, "Cannot open PLE %s", ple_path.c_str());
        uint64_t poff = 0;
        for (uint32_t s = 0; s < hdr.split_ngram_parts; ++s) {
          std::string sname = pp + ".ple_embedding.ngram_embedding.shard_" + std::to_string(s) + ".weight";
          const auto& sinf = ckpt.info(sname);
          std::vector<uint8_t> sbuf(sinf.nbytes);
          pread_exact(pfd, sbuf.data(), sinf.nbytes, poff);
          check_bytes_eq(sname, sbuf.data(), sinf.nbytes);
          poff += sinf.nbytes;
        }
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
  Q4_CHECK(verified_ckpt_tensors == ckpt.all().size(),
           "Unverified checkpoint tensors remaining: verified %zu of %zu",
           verified_ckpt_tensors, ckpt.all().size());
  std::printf("PASSED: un-tiled and verified %zu/%zu checkpoint tensors (%.3f GiB, 0 bad bytes) in %.2f s\n",
              verified_ckpt_tensors, ckpt.all().size(),
              verified_ckpt_bytes / (1024.0 * 1024.0 * 1024.0), monotonic_sec() - t0);
}

}  // namespace q4

int main(int argc, char** argv) {
  std::string ckpt, q4w, ple;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if ((a == "--file" || a == "--q4w" || a == "--weights") && i + 1 < argc) q4w = argv[++i];
    else if (a == "--ple" && i + 1 < argc) ple = argv[++i];
    else q4::die("Unknown arg: %s", a.c_str());
  }
  Q4_CHECK(!ckpt.empty() && !q4w.empty(), "Usage: q4w_verify --ckpt DIR --q4w FILE.q4w [--ple PLE.bin]");
  q4::verify_files(ckpt, q4w, ple);
  return 0;
}
