// Asynchronous O_DIRECT + io_uring PLE n-gram table store with 4-way set-associative hot-sector cache.
// Each PLE row is 128 BF16 = 256 bytes; each 512B O_DIRECT sector holds 2 consecutive rows (even, odd).
// Zero OS page-cache usage on GB10; lookups overlap asynchronously with Layer 0 GPU execution.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace q4 {

struct PLEContextState {
  int32_t prev_tokens[2];  // Last 2 tokens before next step; initialized to {eos_id, eos_id}
};

class PLEStore {
 public:
  PLEStore() = default;
  ~PLEStore();
  PLEStore(const PLEStore&) = delete;
  PLEStore& operator=(const PLEStore&) = delete;

  void init(const std::string& ple_bin_path,
            const int64_t multipliers[3],
            uint32_t ngram_vocab_base,
            uint32_t eos_token_id,
            size_t cache_bytes = 512ULL << 20,
            bool is_fp8 = false,
            uint16_t weight_scale_bf16 = 0x3f80U,
            bool ram_resident = false,
            uint32_t tp_size = 1,
            uint32_t tp_rank = 0);

  uint32_t local_heads() const { return head_end_ - head_begin_; }
  uint32_t local_embed_dim() const { return (head_end_ - head_begin_) * 128u; }

  PLEContextState initial_state() const {
    return PLEContextState{{static_cast<int32_t>(eos_id_), static_cast<int32_t>(eos_id_)}};
  }

  // Compute exact 16 PLE row IDs per token and update `ctx` in place.
  void compute_row_ids(const int32_t* token_ids, int num_tokens, PLEContextState& ctx, uint64_t* out_rows_16) const;

  // Kick off async PLE gather into GPU-mapped `dst_bf16` [num_tokens, 2048] on the worker thread.
  void start_async(const int32_t* token_ids, int num_tokens, PLEContextState& ctx, uint16_t* dst_bf16);

  // Wait for the in-flight async PLE gather to complete.
  void wait();

  // Synchronous gather (for testing or direct calls).
  void gather_sync(const int32_t* token_ids, int num_tokens, PLEContextState& ctx, uint16_t* dst_bf16);

  uint64_t hits() const { return cache_hits_; }
  uint64_t misses() const { return cache_misses_; }

 private:
  void worker_loop();
  void execute_gather(const uint64_t* row_ids, int total_rows, uint16_t* dst_bf16);
  void unpack_row_to_bf16(const uint8_t* src_row, uint16_t* dst_bf16) const;

  int fd_ = -1;
  bool is_fp8_ = false;
  bool ram_resident_ = false;
  uint32_t head_begin_ = 0;
  uint32_t head_end_ = 16;
  uint64_t row_base_offset_ = 0;
  uint16_t fp8_lut_[256]{};
  uint8_t* ram_table_ = nullptr;
  size_t ram_table_bytes_ = 0;
  int64_t mult_[3]{};
  uint64_t head_sizes_[16]{};
  uint64_t head_offsets_[16]{};
  uint32_t eos_id_ = 248044;

  // 4-way set-associative 512-byte sector cache
  static constexpr size_t kWays = 4;
  size_t num_sets_ = 0;
  std::vector<uint64_t> tags_;   // [num_sets * 4], UINT64_MAX = empty
  std::vector<uint32_t> clock_;  // [num_sets], round-robin victim hand
  uint8_t* cache_data_ = nullptr;

  // io_uring bounce buffer (256 * 512B = 128 KiB, 4096-aligned)
  uint8_t* io_buf_ = nullptr;
  class RawUring* ring_ = nullptr;

  uint64_t cache_hits_ = 0;
  uint64_t cache_misses_ = 0;

  // Worker thread state
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_req_, cv_done_;
  bool stop_ = false;
  bool busy_ = false;
  std::vector<uint64_t> req_rows_;
  uint16_t* req_dst_ = nullptr;
};

}  // namespace q4
