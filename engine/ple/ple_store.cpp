#include "ple/ple.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

#include "common/check.h"
#include "ple/uring.h"
#include "weights/safetensors_io.h"

namespace q4 {

PLEStore::~PLEStore() {
  if (worker_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_req_.notify_one();
    worker_.join();
  }
  delete ring_;
  if (io_buf_) free(io_buf_);
  if (cache_data_) free(cache_data_);
  if (ram_table_) free(ram_table_);
  if (fd_ >= 0) close(fd_);
}

namespace {

inline float bf16_to_f32_host(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline uint16_t f32_to_bf16_rne_host(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
  uint32_t bias = ((u >> 16) & 1U) + 0x7fffU;
  return static_cast<uint16_t>((u + bias) >> 16);
}

inline float fp8_e4m3fn_to_f32_host(uint8_t b) {
  uint32_t sign = (b >> 7) & 1U;
  uint32_t exp = (b >> 3) & 0xFU;
  uint32_t mant = b & 0x7U;
  if (exp == 15U && mant == 7U) return std::nanf("");
  float val = (exp == 0U)
                  ? std::ldexp(static_cast<float>(mant), -9)
                  : std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
  return sign ? -val : val;
}

}  // namespace

void PLEStore::unpack_row_to_bf16(const uint8_t* src_row, uint16_t* dst_bf16) const {
  if (!is_fp8_) {
    std::memcpy(dst_bf16, src_row, 256);
  } else {
    for (int j = 0; j < 128; ++j) {
      dst_bf16[j] = fp8_lut_[src_row[j]];
    }
  }
}

void PLEStore::init(const std::string& ple_bin_path, const int64_t multipliers[3],
                    uint32_t ngram_vocab_base, uint32_t eos_token_id, size_t cache_bytes,
                    bool is_fp8, uint16_t weight_scale_bf16, bool ram_resident,
                    uint32_t tp_size, uint32_t tp_rank) {
  Q4_CHECK(tp_size == 1 || tp_size == 2, "PLEStore supports tp_size 1 or 2");
  is_fp8_ = is_fp8;
  ram_resident_ = ram_resident;
  if (is_fp8_) {
    float ws = bf16_to_f32_host(weight_scale_bf16);
    for (int b = 0; b < 256; ++b) {
      fp8_lut_[b] = f32_to_bf16_rne_host(fp8_e4m3fn_to_f32_host(static_cast<uint8_t>(b)) * ws);
    }
  }

  for (int i = 0; i < 3; ++i) mult_[i] = multipliers[i];
  eos_id_ = eos_token_id;

  uint64_t off = 0;
  for (int h = 0; h < 16; ++h) {
    head_sizes_[h] = nth_prime_after_u64(ngram_vocab_base - 1, h + 1);
    head_offsets_[h] = off;
    off += head_sizes_[h];
  }
  head_begin_ = (tp_size == 1) ? 0u : (tp_rank * 8u);
  head_end_ = (tp_size == 1) ? 16u : ((tp_rank + 1u) * 8u);
  row_base_offset_ = head_offsets_[head_begin_];

  if (ram_resident_) {
    double t0 = monotonic_sec();
    int rfd = open(ple_bin_path.c_str(), O_RDONLY);
    Q4_CHECK(rfd >= 0, "Cannot open PLE file %s: %s", ple_bin_path.c_str(), strerror(errno));
    struct stat st{};
    Q4_CHECK(fstat(rfd, &st) == 0, "fstat failed on %s", ple_bin_path.c_str());
    ram_table_bytes_ = static_cast<size_t>(st.st_size);
    Q4_CHECK(posix_memalign(reinterpret_cast<void**>(&ram_table_), 4096, ram_table_bytes_) == 0,
             "PLE RAM table alloc failed (%.2f GiB)", ram_table_bytes_ / (1024.0 * 1024.0 * 1024.0));
    size_t rem = ram_table_bytes_, cur = 0;
    while (rem > 0) {
      size_t ch = rem > (64ULL << 20) ? (64ULL << 20) : rem;
      ssize_t got = pread(rfd, ram_table_ + cur, ch, cur);
      Q4_CHECK(got > 0, "Short pread loading PLE RAM table");
      posix_fadvise(rfd, cur & ~4095ULL, (got + 8191ULL) & ~4095ULL, POSIX_FADV_DONTNEED);
      cur += got;
      rem -= got;
    }
    posix_fadvise(rfd, 0, 0, POSIX_FADV_DONTNEED);
    close(rfd);
    std::printf("[PLEStore] Loaded RAM-resident PLE table (%.2f GiB, fp8=%d) in %.2f s\n",
                ram_table_bytes_ / (1024.0 * 1024.0 * 1024.0), is_fp8_ ? 1 : 0, monotonic_sec() - t0);
  } else {
    fd_ = open(ple_bin_path.c_str(), O_RDONLY | O_DIRECT);
    Q4_CHECK(fd_ >= 0, "Cannot open PLE file O_DIRECT %s: %s", ple_bin_path.c_str(), strerror(errno));

    // Power-of-two sets of 4 x 512B sectors (2048 B per set)
    size_t target_sets = std::max<size_t>(64, cache_bytes / (kWays * 512));
    num_sets_ = 1;
    while (num_sets_ * 2 <= target_sets) num_sets_ *= 2;
    tags_.assign(num_sets_ * kWays, ~uint64_t(0));
    clock_.assign(num_sets_, 0);
    Q4_CHECK(posix_memalign(reinterpret_cast<void**>(&cache_data_), 4096, num_sets_ * kWays * 512) == 0,
             "PLE cache alloc failed");
    // Allocate one full 4096B page per in-flight slot so concurrent USB4/IOMMU O_DIRECT DMAs never share a page.
    Q4_CHECK(posix_memalign(reinterpret_cast<void**>(&io_buf_), 4096, 256 * 4096) == 0, "PLE io_buf alloc failed");
    ring_ = new RawUring(256);
  }

  worker_ = std::thread(&PLEStore::worker_loop, this);
}

void PLEStore::compute_row_ids(const int32_t* token_ids, int num_tokens,
                               PLEContextState& ctx, uint64_t* out_rows_16) const {
  // Exact match to Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos & forward:
  // History = [ctx.prev_tokens[0], ctx.prev_tokens[1], token_ids[0..num_tokens-1]]
  // At history index p (for output i = 0..num_tokens-1, p = i + 2):
  // shift=0 -> hist[p]
  // shift=1 -> hist[p-1] unless hist[p-1] == eos_id, in which case eos_id (same value! Wait: if hist[p-1]==eos_id,
  //            segment_start = p, pos_in_seg = 0 < 1 -> eos_id, which equals hist[p-1]!)
  // shift=2 -> hist[p-2] UNLESS hist[p-1] == eos_id OR hist[p-2] == eos_id -> eos_id!
  const int64_t eos = static_cast<int64_t>(eos_id_);
  int64_t t_prev2 = ctx.prev_tokens[0];
  int64_t t_prev1 = ctx.prev_tokens[1];

  for (int i = 0; i < num_tokens; ++i) {
    int64_t t0 = token_ids[i];
    int64_t s0 = t0;
    int64_t s1 = (t_prev1 == eos) ? eos : t_prev1;
    int64_t s2 = (t_prev1 == eos || t_prev2 == eos) ? eos : t_prev2;

    uint64_t mix2 = static_cast<uint64_t>(s0 * mult_[0]) ^ static_cast<uint64_t>(s1 * mult_[1]);
    uint64_t mix3 = mix2 ^ static_cast<uint64_t>(s2 * mult_[2]);

    const uint32_t n_loc = head_end_ - head_begin_;
    uint64_t* dst = out_rows_16 + static_cast<size_t>(i) * n_loc;
    for (uint32_t h = head_begin_; h < head_end_; ++h) {
      uint64_t mix = (h < 8u) ? mix2 : mix3;
      dst[h - head_begin_] = (head_offsets_[h] + (mix % head_sizes_[h])) - row_base_offset_;
    }

    t_prev2 = t_prev1;
    t_prev1 = t0;
  }
  ctx.prev_tokens[0] = static_cast<int32_t>(t_prev2);
  ctx.prev_tokens[1] = static_cast<int32_t>(t_prev1);
}

void PLEStore::execute_gather(const uint64_t* row_ids, int total_rows, uint16_t* dst_bf16) {
  const uint32_t row_bytes = is_fp8_ ? 128u : 256u;
  if (ram_resident_) {
    for (int i = 0; i < total_rows; ++i) {
      uint64_t r = row_ids[i];
      cache_hits_++;
      unpack_row_to_bf16(ram_table_ + r * row_bytes, dst_bf16 + static_cast<size_t>(i) * 128);
    }
    return;
  }

  struct Miss {
    uint64_t sector;
    int out_idx;
  };
  std::vector<Miss> misses;
  misses.reserve(total_rows);

  const size_t set_mask = num_sets_ - 1;
  const uint32_t rows_per_sec_shift = is_fp8_ ? 2u : 1u;  // 4 rows (128B) or 2 rows (256B) per 512B sector
  const uint64_t row_in_sec_mask = is_fp8_ ? 3ULL : 1ULL;

  for (int i = 0; i < total_rows; ++i) {
    uint64_t r = row_ids[i];
    uint64_t sec = r >> rows_per_sec_shift;
    size_t set = (sec * 0x9E3779B97F4A7C15ULL >> 16) & set_mask;
    const uint64_t* stags = &tags_[set * kWays];
    int hit_way = -1;
    for (size_t w = 0; w < kWays; ++w) {
      if (stags[w] == sec) { hit_way = static_cast<int>(w); break; }
    }
    if (hit_way >= 0) {
      cache_hits_++;
      const uint8_t* src = cache_data_ + (set * kWays + hit_way) * 512 + (r & row_in_sec_mask) * row_bytes;
      unpack_row_to_bf16(src, dst_bf16 + static_cast<size_t>(i) * 128);
    } else {
      cache_misses_++;
      misses.push_back({sec, i});
    }
  }

  if (misses.empty()) return;

  // Deduplicate misses by sector within the batch so prefill chunks never read the same 512B sector twice!
  std::sort(misses.begin(), misses.end(), [](const Miss& a, const Miss& b) { return a.sector < b.sector; });
  struct UniqueSector {
    uint64_t sector;
    int first_miss_idx;
    int count;
  };
  std::vector<UniqueSector> uniq;
  uniq.reserve(misses.size());
  for (int m = 0; m < static_cast<int>(misses.size());) {
    int j = m + 1;
    while (j < static_cast<int>(misses.size()) && misses[j].sector == misses[m].sector) j++;
    uniq.push_back({misses[m].sector, m, j - m});
    m = j;
  }

  constexpr int kQD = 128;
  int total_u = static_cast<int>(uniq.size());
  int submitted = 0, completed = 0;
  bool slot_free[kQD];
  std::fill(std::begin(slot_free), std::end(slot_free), true);

  while (completed < total_u) {
    int queued_now = 0;
    while (submitted < total_u && (submitted - completed) < kQD) {
      int slot = -1;
      for (int s = 0; s < kQD; ++s) {
        if (slot_free[s]) { slot = s; break; }
      }
      if (slot < 0) break;
      io_uring_sqe* sqe = ring_->alloc_sqe();
      if (!sqe) break;
      slot_free[slot] = false;
      sqe->opcode = IORING_OP_READ;
      sqe->fd = fd_;
      sqe->addr = reinterpret_cast<uint64_t>(io_buf_ + static_cast<size_t>(slot) * 4096);
      sqe->len = 512;
      sqe->off = uniq[submitted].sector * 512ULL;
      sqe->user_data = (static_cast<uint64_t>(submitted) << 8) | static_cast<uint64_t>(slot);
      submitted++;
      queued_now++;
    }
    ring_->submit_and_wait(1);
    unsigned ready = ring_->cq_ready();
    for (unsigned c = 0; c < ready; ++c) {
      const auto& cqe = ring_->cqe(c);
      Q4_CHECK(cqe.res == 512, "PLE O_DIRECT read error: res=%d", cqe.res);
      int u_idx = static_cast<int>(cqe.user_data >> 8);
      int slot = static_cast<int>(cqe.user_data & 0xff);
      const uint8_t* sec_data = io_buf_ + static_cast<size_t>(slot) * 4096;
      uint64_t sec = uniq[u_idx].sector;

      // Insert into 4-way cache
      size_t set = (sec * 0x9E3779B97F4A7C15ULL >> 16) & set_mask;
      uint32_t way = clock_[set] & (kWays - 1);
      clock_[set]++;
      tags_[set * kWays + way] = sec;
      std::memcpy(cache_data_ + (set * kWays + way) * 512, sec_data, 512);

      // Scatter to all requested row slots sharing this sector
      for (int k = 0; k < uniq[u_idx].count; ++k) {
        int out_i = misses[uniq[u_idx].first_miss_idx + k].out_idx;
        uint64_t r = row_ids[out_i];
        unpack_row_to_bf16(sec_data + (r & row_in_sec_mask) * row_bytes,
                           dst_bf16 + static_cast<size_t>(out_i) * 128);
      }
      slot_free[slot] = true;
      completed++;
    }
    ring_->cq_advance(ready);
  }
}

void PLEStore::start_async(const int32_t* token_ids, int num_tokens, PLEContextState& ctx, uint16_t* dst_bf16) {
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&] { return !busy_; });
  req_rows_.resize(static_cast<size_t>(num_tokens) * local_heads());
  compute_row_ids(token_ids, num_tokens, ctx, req_rows_.data());
  req_dst_ = dst_bf16;
  busy_ = true;
  lk.unlock();
  cv_req_.notify_one();
}

void PLEStore::wait() {
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&] { return !busy_; });
}

void PLEStore::gather_sync(const int32_t* token_ids, int num_tokens, PLEContextState& ctx, uint16_t* dst_bf16) {
  start_async(token_ids, num_tokens, ctx, dst_bf16);
  wait();
}

void PLEStore::worker_loop() {
  for (;;) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_req_.wait(lk, [&] { return busy_ || stop_; });
    if (stop_ && !busy_) return;
    execute_gather(req_rows_.data(), static_cast<int>(req_rows_.size()), req_dst_);
    busy_ = false;
    lk.unlock();
    cv_done_.notify_all();
  }
}

}  // namespace q4
