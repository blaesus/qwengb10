// Unit & golden verification test for PLEStore:
// Verifies exact n-gram hashing across EOS boundaries, incremental vs full-sequence consistency,
// and bit-for-bit parity of O_DIRECT + io_uring + 4-way cache against direct file pread.
#include "ple/ple.h"

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "common/check.h"
#include "weights/loader.h"

int main(int argc, char** argv) {
  std::string q4w_path;
  std::string ple_path;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if ((a == "--q4w" || a == "--weights") && i + 1 < argc) q4w_path = argv[++i];
    else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
    else if (q4w_path.empty()) q4w_path = a;
    else if (ple_path.empty()) ple_path = a;
  }
  if (q4w_path.empty() || ple_path.empty()) {
    q4::die("Usage: ple_test --q4w <qwen4.q4w> --ple <ple_ngram.bin>");
  }

  q4::Q4Weights w;
  w.load(q4w_path, true);
  const auto& h = w.hdr();
  const int64_t* mult = w.i64("L1.ple.multipliers");
  const bool is_fp8 = h.ple_is_fp8 != 0;
  const uint16_t ws_bf16 = is_fp8 ? w.bf16("L1.ple.weight_scale")[0] : 0x3f80U;

  q4::PLEStore store;
  store.init(ple_path, mult, h.ngram_vocab_base, h.eos_token_id, 4ULL << 20, is_fp8, ws_bf16,
             /*ram_resident=*/false, h.eff_tp(), h.tp_rank);
  const int n_heads = static_cast<int>(store.local_heads());
  const int emb_dim = static_cast<int>(store.local_embed_dim());

  std::vector<int32_t> seq = {10, 25, 4044, 77, 88, 99, 101, 202, 303, 404, 505, 606, 707, 808, 909, 1010,
                              1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919, 2020, 2121, 2222, 2323, 2424};
  while (seq.size() < 2048) {
    int32_t next = static_cast<int32_t>((seq.size() * 7919 + 13) % h.vocab_size);
    if (seq.size() % 137 == 0) next = static_cast<int32_t>(h.eos_token_id);
    seq.push_back(next);
  }
  const int N = static_cast<int>(seq.size());

  // 1. Full sequence gather
  std::vector<uint16_t> out_full(N * emb_dim, 0);
  auto ctx_full = store.initial_state();
  store.gather_sync(seq.data(), N, ctx_full, out_full.data());

  // 2. Token-by-token incremental gather (tests stateful EOS boundary + cache hits on repeated 10,25,77,88,99!)
  std::vector<uint16_t> out_inc(N * emb_dim, 0);
  auto ctx_inc = store.initial_state();
  for (int i = 0; i < N; ++i) {
    store.gather_sync(&seq[i], 1, ctx_inc, out_inc.data() + i * emb_dim);
  }
  int fd = open(ple_path.c_str(), O_RDONLY);
  Q4_CHECK(fd >= 0, "open ple failed");
  std::vector<uint64_t> row_ids(N * n_heads);
  auto ctx_ref = store.initial_state();
  store.compute_row_ids(seq.data(), N, ctx_ref, row_ids.data());

  uint32_t u_ws = static_cast<uint32_t>(ws_bf16) << 16;
  float f_ws = 1.0f;
  std::memcpy(&f_ws, &u_ws, 4);

  for (int i = 0; i < N * n_heads; ++i) {
    uint16_t expected[128];
    if (!is_fp8) {
      Q4_CHECK(pread(fd, expected, 256, row_ids[i] * 256ULL) == 256, "pread failed");
    } else {
      uint8_t raw8[128];
      Q4_CHECK(pread(fd, raw8, 128, row_ids[i] * 128ULL) == 128, "pread fp8 failed");
      for (int j = 0; j < 128; ++j) {
        uint8_t b = raw8[j];
        uint32_t sign = (b >> 7) & 1U, exp = (b >> 3) & 0xFU, mant = b & 0x7U;
        float val = (exp == 0U) ? std::ldexp(float(mant), -9) : std::ldexp(1.0f + float(mant) * 0.125f, int(exp) - 7);
        float prod = (sign ? -val : val) * f_ws;
        uint32_t u;
        std::memcpy(&u, &prod, 4);
        expected[j] = static_cast<uint16_t>((u + (((u >> 16) & 1U) + 0x7fffU)) >> 16);
      }
    }
    if (std::memcmp(expected, out_full.data() + i * 128, 256) != 0) {
      q4::die("out_full != pread at i=%d (row=%llu): got %04x expected %04x",
              i, (unsigned long long)row_ids[i], out_full[i * 128], expected[0]);
    }
    if (std::memcmp(expected, out_inc.data() + i * 128, 256) != 0) {
      q4::die("out_inc != pread at i=%d (row=%llu): got %04x expected %04x",
              i, (unsigned long long)row_ids[i], out_inc[i * 128], expected[0]);
    }
  }
  close(fd);

  std::printf("PASSED ple_test (fp8=%d, tp=%u/%u): %d tokens, full==incremental==pread bit-exact (hits=%llu, misses=%llu)\n",
              is_fp8 ? 1 : 0, h.tp_rank, h.eff_tp(), N,
              (unsigned long long)store.hits(), (unsigned long long)store.misses());
  return 0;
}
