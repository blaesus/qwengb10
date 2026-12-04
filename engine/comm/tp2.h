// Point-to-point dual-domain ConnectX-7 RoCE v2 RDMA collectives for Twin GB10 (TP = 2).
//
// Design:
// - Host-NUMA pinned memory region allocated via CUDA Driver API `cuMemCreate` (`CU_MEM_LOCATION_TYPE_HOST_NUMA`),
//   mapped into both GPU and CPU address spaces at one VA (`236 GB/s` GPU read bandwidth on GB10) and registered
//   with both PCIe domains of the ConnectX-7 NIC (`ibv_reg_mr` without relaxed ordering).
// - Triple-buffered (`kTpSlots = 3`) zero-relay 1-hop exchange: GPU kernels write `send[s % 3]` and ring a
//   cache-line doorbell (`st.release.sys.global.u64`); a pinned Cortex-X925 proxy thread issues `dmb osh` and
//   posts RDMA WRITE + inline 16B flag WRITE across one (< 4 KiB) or both (>= 4 KiB) PCIe domains in parallel;
//   GPU kernels wait on arrival flags and read `src[0], src[1]` with `ld.global.cv`, summing in fixed `(0, 1)`
//   FP32 order so Rank 0 and Rank 1 stay 100% bit-identical and 100% CUDA-graph capturable.
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace q4 {

constexpr int kTpSlots = 3;
enum TpWaitIdx : int { kWaitPeerA = 0, kWaitPeerB = 1, kNumTpWait = 2 };

struct alignas(64) TpFlag {
  uint64_t seq;
  uint32_t nbytes;
  uint32_t pad[13];
};
static_assert(sizeof(TpFlag) == 64, "TpFlag must be one 64-byte cache line");

// Plain-old-data handle passed by value into CUDA-graph-capturable collective kernels.
struct DevTwinChannel {
  int rank;                              // 0 or 1
  uint32_t cap;                          // max bytes per rank contribution
  uint8_t* src[kTpSlots][2];             // [slot][r]: rank r's buffer (own = send[slot], peer = recv[slot])
  TpFlag* wait[kTpSlots][kNumTpWait];    // [slot][0..1]: peer arrival flags (domain 0 & domain 1)
  TpFlag* post[kTpSlots];                // [slot]: GPU -> local CPU proxy doorbell
  unsigned long long* seq;               // device memory: last completed collective sequence number
  unsigned long long* ready;             // device memory: block-0 -> grid release counter
  unsigned int* arrive;                  // device memory: grid arrival barrier counter
  unsigned int* depart;                  // device memory: grid departure barrier counter
};

struct TwinConfig {
  bool enabled = false;
  int rank = 0;                          // 0 = leader (HTTP/UDS daemon), 1 = worker
  std::string dev0;                      // RDMA device for domain 0 (e.g. mlx5_0)
  std::string dev1;                      // RDMA device for domain 1 (optional; empty = single-domain)
  std::string local_ip0;                 // Local IPv4 on dev0
  std::string local_ip1;                 // Local IPv4 on dev1
  std::string peer_ip0;                  // Peer IPv4 on dev0 (used by rank 1 for TCP bootstrap)
  std::string peer_ip1;                  // Peer IPv4 on dev1
  int gid_index = 3;                     // RoCE v2 IPv4-mapped GID index
  int ctrl_port = 18640;                 // TCP bootstrap & lockstep RPC port
  int timeout_s = 300;                   // Bootstrap connect/accept timeout
  size_t cap = 16ULL << 20;              // Max bytes per rank per collective (default 16 MiB)
  int proxy_cpu = 5;                     // Cortex-X925 core for proxy thread (-1 = unpinned)
  int idle_backoff_ms = 1000;            // Spin duration before switching to low-power poll
  int idle_poll_us = 25;                 // Poll sleep once idle
  uint32_t split_domains_from = 4096;    // Stripe across dev0 + dev1 from 4 KiB up (measured 6.51 us vs 7.06 us single-domain!)
  bool loopback = false;                 // Single-GPU loopback mode (for local testing without IB)

  // Populate unset fields from QWEN_TP_* environment variables if present.
  void fill_from_env();
};

struct TwinStats {
  uint64_t posted = 0;
  uint64_t post_calls = 0;
  uint64_t post_retries = 0;
  uint64_t post_ns = 0;
};

class TwinComm {
 public:
  explicit TwinComm(const TwinConfig& cfg);
  ~TwinComm();
  TwinComm(const TwinComm&) = delete;
  TwinComm& operator=(const TwinComm&) = delete;

  int rank() const;
  const DevTwinChannel& dev() const;
  TwinStats stats() const;

  // Host control-plane helpers over the TCP bootstrap socket:
  void barrier();
  void send_bytes(const void* data, size_t nbytes);
  bool recv_bytes(void* data, size_t nbytes);  // returns false on clean peer close

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// CUDA-graph-safe GPU collectives (implemented in tp2.cu):
// 1. In-place BF16 all-reduce: sums rank 0 + rank 1 in FP32 and writes BF16 back to `d_inout` [count_bf16].
//    Requires `count_bf16 % 8 == 0` and `count_bf16 * 2 <= ch.cap`.
void tp2_allreduce_bf16(
    const DevTwinChannel& ch,
    uint16_t* d_inout,
    size_t count_bf16,
    cudaStream_t stream);

// 2. Row-wise BF16 column all-gather: gathers `d_local` [rows, half_cols] from rank 0 and rank 1
//    into `d_full` [rows, 2 * half_cols] (`[r, 0..half_cols)` from rank 0, `[r, half_cols..2*half_cols)` from rank 1).
//    Requires `half_cols % 8 == 0` and `rows * half_cols * 2 <= ch.cap`.
void tp2_allgather_rows_bf16(
    const DevTwinChannel& ch,
    const uint16_t* d_local,
    uint16_t* d_full,
    int rows,
    int half_cols,
    cudaStream_t stream);

}  // namespace q4
