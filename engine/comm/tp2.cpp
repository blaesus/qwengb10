// Host-side ConnectX-7 RoCE v2 RDMA setup, cuMemCreate HOST_NUMA buffer region, TCP bootstrap/RPC,
// and pinned Cortex-X925 proxy thread for Twin GB10 (TP = 2).
#include "comm/tp2.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>

#include "common/check.h"

#define Q4_CU(call)                                                               \
  do {                                                                            \
    CUresult r_ = (call);                                                         \
    if (r_ != CUDA_SUCCESS) {                                                     \
      const char* s_ = "?";                                                       \
      cuGetErrorString(r_, &s_);                                                  \
      q4::die("CU driver error at %s:%d (%s): %s", __FILE__, __LINE__, #call, s_); \
    }                                                                             \
  } while (0)

namespace q4 {

void TwinConfig::fill_from_env() {
  auto env_str = [](const char* k, std::string& dst) {
    if (dst.empty()) {
      if (const char* v = std::getenv(k); v && *v) dst = v;
    }
  };
  env_str("QWEN_TP_DEV0", dev0);
  env_str("QWEN_TP_DEV1", dev1);
  env_str("QWEN_TP_LOCAL_IP0", local_ip0);
  env_str("QWEN_TP_LOCAL_IP1", local_ip1);
  env_str("QWEN_TP_PEER_IP0", peer_ip0);
  env_str("QWEN_TP_PEER_IP1", peer_ip1);
  if (const char* v = std::getenv("QWEN_TP_GID_INDEX"); v && *v) gid_index = std::atoi(v);
  if (const char* v = std::getenv("QWEN_TP_PORT"); v && *v) ctrl_port = std::atoi(v);
  if (const char* v = std::getenv("QWEN_TP_PROXY_CPU"); v && *v) proxy_cpu = std::atoi(v);
}

namespace {

enum FlagSlot : int { kFlagPeerA = 0, kFlagPeerB = 1, kFlagPost = 2, kFlagsPerSlot = 4 };

struct TpLayout {
  size_t cap = 0;
  size_t send[kTpSlots]{};
  size_t recv[kTpSlots]{};
  size_t flags = 0;
  size_t total = 0;
  size_t flag(int p, int k) const { return flags + static_cast<size_t>(p * kFlagsPerSlot + k) * sizeof(TpFlag); }
};

TpLayout make_tp_layout(size_t cap) {
  TpLayout L;
  L.cap = (cap + 4095ULL) & ~size_t(4095ULL);
  for (int p = 0; p < kTpSlots; ++p) {
    L.send[p] = (0 * kTpSlots + p) * L.cap;
    L.recv[p] = (1 * kTpSlots + p) * L.cap;
  }
  L.flags = 2 * kTpSlots * L.cap;
  L.total = L.flags + kTpSlots * kFlagsPerSlot * sizeof(TpFlag);
  return L;
}

struct PeerQpInfo {
  uint32_t qpn = 0;
  uint32_t psn = 0;
  uint32_t rkey = 0;
  uint32_t pad = 0;
  uint64_t base = 0;
  uint8_t gid[16]{};
};

struct IbLink {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr* mr = nullptr;
  ibv_mtu mtu = IBV_MTU_4096;
  PeerQpInfo me{}, peer{};
  uint32_t max_inline = 0;
  int unsignaled = 0;
};

struct HostNumaRegion {
  void* ptr = nullptr;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
};

HostNumaRegion alloc_host_numa_region(size_t bytes) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = 0;
  size_t gran = 0;
  Q4_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  HostNumaRegion R;
  R.size = ((bytes + gran - 1) / gran) * gran;
  Q4_CU(cuMemCreate(&R.handle, R.size, &prop, 0));
  CUdeviceptr va = 0;
  Q4_CU(cuMemAddressReserve(&va, R.size, gran, 0, 0));
  Q4_CU(cuMemMap(va, R.size, 0, R.handle, 0));
  CUmemAccessDesc acc[2]{};
  int dev = 0;
  Q4_CUDA(cudaGetDevice(&dev));
  acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc[0].location.id = dev;
  acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  acc[1].location.id = 0;
  acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  Q4_CU(cuMemSetAccess(va, R.size, acc, 2));
  R.ptr = reinterpret_cast<void*>(va);
  std::memset(R.ptr, 0, R.size);
  return R;
}

void free_host_numa_region(HostNumaRegion& R) {
  if (!R.ptr) return;
  cuMemUnmap(reinterpret_cast<CUdeviceptr>(R.ptr), R.size);
  cuMemAddressFree(reinterpret_cast<CUdeviceptr>(R.ptr), R.size);
  cuMemRelease(R.handle);
  R = HostNumaRegion{};
}

std::string gid_to_str(const uint8_t* g) {
  static const uint8_t v4_prefix[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  char s[INET6_ADDRSTRLEN] = "?";
  if (std::memcmp(g, v4_prefix, 12) == 0) inet_ntop(AF_INET, g + 12, s, sizeof(s));
  else inet_ntop(AF_INET6, g, s, sizeof(s));
  return s;
}

void open_ib_link(IbLink& L, const char* devname, int gid_index, const std::string& expected_ip,
                  void* region, size_t bytes, uint32_t psn) {
  int num_devs = 0;
  ibv_device** list = ibv_get_device_list(&num_devs);
  Q4_CHECK(list != nullptr, "ibv_get_device_list failed: %s", strerror(errno));
  for (int i = 0; i < num_devs && !L.ctx; ++i) {
    if (std::strcmp(ibv_get_device_name(list[i]), devname) == 0) {
      L.ctx = ibv_open_device(list[i]);
    }
  }
  ibv_free_device_list(list);
  Q4_CHECK(L.ctx != nullptr, "RDMA device '%s' not found", devname);

  L.pd = ibv_alloc_pd(L.ctx);
  L.cq = ibv_create_cq(L.ctx, 4096, nullptr, nullptr, 0);
  Q4_CHECK(L.pd && L.cq, "%s: ibv_alloc_pd / ibv_create_cq failed", devname);

  ibv_qp_init_attr qia{};
  qia.send_cq = L.cq;
  qia.recv_cq = L.cq;
  qia.qp_type = IBV_QPT_RC;
  qia.sq_sig_all = 0;
  qia.cap.max_send_wr = 2048;
  qia.cap.max_recv_wr = 1;
  qia.cap.max_send_sge = 1;
  qia.cap.max_recv_sge = 1;
  qia.cap.max_inline_data = 256;
  L.qp = ibv_create_qp(L.pd, &qia);
  Q4_CHECK(L.qp != nullptr, "%s: ibv_create_qp failed: %s", devname, strerror(errno));
  L.max_inline = qia.cap.max_inline_data;

  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_INIT;
  at.pkey_index = 0;
  at.port_num = 1;
  at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  Q4_CHECK(ibv_modify_qp(L.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
           "%s: ibv_modify_qp(INIT) failed", devname);

  // Strict ordering (no IBV_ACCESS_RELAXED_ORDERING) so inline arrival flag WRITE never overtakes payload WRITE!
  L.mr = ibv_reg_mr(L.pd, region, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  Q4_CHECK(L.mr != nullptr, "%s: ibv_reg_mr(%zu bytes) failed: %s", devname, bytes, strerror(errno));

  ibv_port_attr pa{};
  Q4_CHECK(ibv_query_port(L.ctx, 1, &pa) == 0, "%s: ibv_query_port failed", devname);
  L.mtu = pa.active_mtu;

  ibv_gid gid{};
  Q4_CHECK(ibv_query_gid(L.ctx, 1, gid_index, &gid) == 0, "%s: ibv_query_gid(%d) failed", devname, gid_index);
  if (!expected_ip.empty()) {
    uint8_t want[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    Q4_CHECK(inet_pton(AF_INET, expected_ip.c_str(), want + 12) == 1,
             "Invalid IPv4 address '%s' for %s", expected_ip.c_str(), devname);
    Q4_CHECK(std::memcmp(gid.raw, want, 16) == 0,
             "%s GID[%d] is %s, expected %s", devname, gid_index, gid_to_str(gid.raw).c_str(), expected_ip.c_str());
  }

  L.me.qpn = L.qp->qp_num;
  L.me.psn = psn & 0xffffffu;
  L.me.rkey = L.mr->rkey;
  L.me.base = reinterpret_cast<uint64_t>(region);
  std::memcpy(L.me.gid, gid.raw, 16);
}

void connect_ib_link(IbLink& L, const char* devname, int gid_index) {
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_RTR;
  at.path_mtu = std::min(L.mtu, IBV_MTU_4096);
  at.dest_qp_num = L.peer.qpn;
  at.rq_psn = L.peer.psn;
  at.max_dest_rd_atomic = 1;
  at.min_rnr_timer = 12;
  at.ah_attr.is_global = 1;
  std::memcpy(at.ah_attr.grh.dgid.raw, L.peer.gid, 16);
  at.ah_attr.grh.sgid_index = gid_index;
  at.ah_attr.grh.hop_limit = 1;
  at.ah_attr.port_num = 1;
  Q4_CHECK(ibv_modify_qp(L.qp, &at,
                         IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                         IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
           "%s: ibv_modify_qp(RTR) failed: %s", devname, strerror(errno));

  std::memset(&at, 0, sizeof(at));
  at.qp_state = IBV_QPS_RTS;
  at.timeout = 14;
  at.retry_cnt = 7;
  at.rnr_retry = 7;
  at.sq_psn = L.me.psn;
  at.max_rd_atomic = 1;
  Q4_CHECK(ibv_modify_qp(L.qp, &at,
                         IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                         IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
           "%s: ibv_modify_qp(RTS) failed: %s", devname, strerror(errno));
}

void close_ib_link(IbLink& L) {
  if (L.qp) ibv_destroy_qp(L.qp);
  if (L.mr) ibv_dereg_mr(L.mr);
  if (L.cq) ibv_destroy_cq(L.cq);
  if (L.pd) ibv_dealloc_pd(L.pd);
  if (L.ctx) ibv_close_device(L.ctx);
  L = IbLink{};
}

int tcp_listen_v4(const std::string& ip, int port) {
  int s = ::socket(AF_INET, SOCK_STREAM, 0);
  Q4_CHECK(s >= 0, "socket(AF_INET) failed: %s", strerror(errno));
  int one = 1;
  ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  if (ip.empty() || ip == "0.0.0.0") {
    a.sin_addr.s_addr = INADDR_ANY;
  } else {
    Q4_CHECK(inet_pton(AF_INET, ip.c_str(), &a.sin_addr) == 1, "Bad listen IP: %s", ip.c_str());
  }
  Q4_CHECK(::bind(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0,
           "bind(%s:%d) failed: %s", ip.c_str(), port, strerror(errno));
  Q4_CHECK(::listen(s, 4) == 0, "listen failed: %s", strerror(errno));
  return s;
}

int tcp_accept_v4(int ls, int timeout_s) {
  pollfd pf{ls, POLLIN, 0};
  int r = ::poll(&pf, 1, timeout_s * 1000);
  Q4_CHECK(r > 0, "TP=2 peer did not connect within %d s", timeout_s);
  int c = ::accept(ls, nullptr, nullptr);
  Q4_CHECK(c >= 0, "accept failed: %s", strerror(errno));
  int one = 1;
  ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  return c;
}

int tcp_connect_v4(const std::string& ip, int port, int timeout_s) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  Q4_CHECK(inet_pton(AF_INET, ip.c_str(), &a.sin_addr) == 1, "Bad peer IP: %s", ip.c_str());
  auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    int s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) {
      int one = 1;
      ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      return s;
    }
    ::close(s);
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s)) {
      die("connect(%s:%d) timed out after %d s: %s", ip.c_str(), port, timeout_s, strerror(errno));
    }
    usleep(100 * 1000);
  }
}

inline uint64_t now_ns() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return static_cast<uint64_t>(t.tv_sec) * 1000000000ULL + static_cast<uint64_t>(t.tv_nsec);
}

inline uint64_t load_acquire_u64(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline uint32_t load_relaxed_u32(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
inline void io_fence_osh() { asm volatile("dmb osh" ::: "memory"); }

struct WrChain {
  ibv_send_wr wr[4]{};
  ibv_sge sg[4]{};
  TpFlag inline_flag[2]{};
  int n = 0;

  void write_payload(const IbLink& l, const uint8_t* local, uint32_t len, uint64_t remote_off) {
    if (len == 0) return;
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = reinterpret_cast<uint64_t>(local);
    s.length = len;
    s.lkey = l.mr->lkey;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = (len <= l.max_inline) ? IBV_SEND_INLINE : 0;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }

  void write_flag(const IbLink& l, int slot, uint64_t seq, uint32_t nbytes, uint64_t remote_off) {
    inline_flag[slot].seq = seq;
    inline_flag[slot].nbytes = nbytes;
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = reinterpret_cast<uint64_t>(&inline_flag[slot]);
    s.length = 16;  // seq (8B) + nbytes (4B) + pad0 (4B)
    s.lkey = 0;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
};

}  // namespace

struct TwinComm::Impl {
  TwinConfig cfg;
  int rank = 0;
  int num_domains = 1;
  TpLayout L;
  HostNumaRegion region;
  uint8_t* base = nullptr;
  IbLink links[2]{};
  int sock = -1;
  bool peer_closed = false;

  DevTwinChannel dev{};
  unsigned long long* d_seq = nullptr;
  unsigned int* d_counters = nullptr;

  std::thread proxy;
  std::atomic<bool> stop{false};
  uint64_t next_post = 1;
  TwinStats st{};

  TpFlag* flag(int p, int k) { return reinterpret_cast<TpFlag*>(base + L.flag(p, k)); }

  void poll_cq(IbLink& l) {
    ibv_wc wc[16];
    int n = ibv_poll_cq(l.cq, 16, wc);
    Q4_CHECK(n >= 0, "ibv_poll_cq failed");
    for (int i = 0; i < n; ++i) {
      Q4_CHECK(wc[i].status == IBV_WC_SUCCESS, "RDMA WC error on rank %d: %s",
               rank, ibv_wc_status_str(wc[i].status));
    }
  }

  void post_chain(IbLink& l, ibv_send_wr* wrs, int n) {
    for (int i = 0; i + 1 < n; ++i) wrs[i].next = &wrs[i + 1];
    wrs[n - 1].next = nullptr;
    l.unsignaled += n;
    if (l.unsignaled >= 256) {
      wrs[n - 1].send_flags |= IBV_SEND_SIGNALED;
      l.unsignaled = 0;
    }
    ibv_send_wr* bad = nullptr;
    for (;;) {
      uint64_t t0 = now_ns();
      int e = ibv_post_send(l.qp, wrs, &bad);
      st.post_calls++;
      st.post_ns += (now_ns() - t0);
      if (e == 0) return;
      Q4_CHECK(e == ENOMEM, "ibv_post_send failed: %s", strerror(e));
      st.post_retries++;
      poll_cq(l);
      wrs = bad;
    }
  }

  void post_direct(uint64_t seq, uint32_t n) {
    const int p = static_cast<int>(seq % kTpSlots);
    const uint8_t* mine = base + L.send[p];
    const bool split = (num_domains == 2) && (n >= cfg.split_domains_from);
    if (!split) {
      WrChain c;
      c.write_payload(links[0], mine, n, L.recv[p]);
      c.write_flag(links[0], 0, seq, n, L.flag(p, kFlagPeerA));
      c.write_flag(links[0], 1, seq, n, L.flag(p, kFlagPeerB));
      post_chain(links[0], c.wr, c.n);
    } else {
      const uint32_t h = (n / 2) & ~63u;
      WrChain ca, cb;
      ca.write_payload(links[0], mine, h, L.recv[p]);
      ca.write_flag(links[0], 0, seq, n, L.flag(p, kFlagPeerA));
      cb.write_payload(links[1], mine + h, n - h, L.recv[p] + h);
      cb.write_flag(links[1], 0, seq, n, L.flag(p, kFlagPeerB));
      post_chain(links[0], ca.wr, ca.n);
      post_chain(links[1], cb.wr, cb.n);
    }
    st.posted++;
  }

  void proxy_loop() {
    const uint64_t backoff_ns = static_cast<uint64_t>(cfg.idle_backoff_ms) * 1000000ULL;
    uint64_t last_work = now_ns();
    unsigned rounds = 0;
    while (!stop.load(std::memory_order_relaxed)) {
      TpFlag* f = flag(static_cast<int>(next_post % kTpSlots), kFlagPost);
      if (load_acquire_u64(&f->seq) == next_post) {
        io_fence_osh();
        uint32_t nbytes = load_relaxed_u32(&f->nbytes);
        post_direct(next_post, nbytes);
        next_post++;
        last_work = now_ns();
      }
      if ((++rounds & 63u) == 0) {
        for (int d = 0; d < num_domains; ++d) poll_cq(links[d]);
        if ((rounds & 1023u) == 0 && cfg.idle_backoff_ms > 0) {
          if (now_ns() - last_work > backoff_ns) {
            usleep(cfg.idle_poll_us);
          }
        }
      }
    }
  }

  void loopback_loop() {
    // Single-box diagnostic mode: copies send[p] -> recv[p] and sets both peer flags.
    while (!stop.load(std::memory_order_relaxed)) {
      TpFlag* f = flag(static_cast<int>(next_post % kTpSlots), kFlagPost);
      if (load_acquire_u64(&f->seq) == next_post) {
        const int p = static_cast<int>(next_post % kTpSlots);
        uint32_t nbytes = load_relaxed_u32(&f->nbytes);
        std::memcpy(base + L.recv[p], base + L.send[p], nbytes);
        __atomic_store_n(&flag(p, kFlagPeerA)->seq, next_post, __ATOMIC_RELEASE);
        __atomic_store_n(&flag(p, kFlagPeerB)->seq, next_post, __ATOMIC_RELEASE);
        st.posted++;
        next_post++;
      }
    }
  }
};

TwinComm::TwinComm(const TwinConfig& cfg_in) : impl_(new Impl) {
  Impl& I = *impl_;
  I.cfg = cfg_in;
  I.cfg.fill_from_env();
  Q4_CHECK(I.cfg.rank == 0 || I.cfg.rank == 1, "TwinComm rank must be 0 or 1 (got %d)", I.cfg.rank);
  I.rank = I.cfg.rank;
  I.num_domains = I.cfg.dev1.empty() ? 1 : 2;

  Q4_CUDA(cudaFree(nullptr));  // Ensure primary CUDA context exists before Driver API calls
  Q4_CU(cuInit(0));

  I.L = make_tp_layout(I.cfg.cap);
  I.region = alloc_host_numa_region(I.L.total);
  I.base = static_cast<uint8_t*>(I.region.ptr);

  if (!I.cfg.loopback) {
    Q4_CHECK(!I.cfg.dev0.empty(), "TwinComm requires --tp-dev0 / QWEN_TP_DEV0");
    std::random_device rd;
    open_ib_link(I.links[0], I.cfg.dev0.c_str(), I.cfg.gid_index, I.cfg.local_ip0,
                 I.region.ptr, I.region.size, rd());
    if (I.num_domains == 2) {
      open_ib_link(I.links[1], I.cfg.dev1.c_str(), I.cfg.gid_index, I.cfg.local_ip1,
                   I.region.ptr, I.region.size, rd());
    }

    // TCP bootstrap: Rank 0 listens on local_ip0:ctrl_port, Rank 1 connects to peer_ip0:ctrl_port
    if (I.rank == 0) {
      int lfd = tcp_listen_v4(I.cfg.local_ip0, I.cfg.ctrl_port);
      std::printf("[TwinComm] Rank 0 waiting for Rank 1 on %s:%d (devs=%s%s)...\n",
                  I.cfg.local_ip0.empty() ? "0.0.0.0" : I.cfg.local_ip0.c_str(), I.cfg.ctrl_port,
                  I.cfg.dev0.c_str(), I.num_domains == 2 ? ("," + I.cfg.dev1).c_str() : "");
      std::fflush(stdout);
      I.sock = tcp_accept_v4(lfd, I.cfg.timeout_s);
      ::close(lfd);
    } else {
      Q4_CHECK(!I.cfg.peer_ip0.empty(), "Rank 1 requires --tp-peer-ip0 / QWEN_TP_PEER_IP0");
      std::printf("[TwinComm] Rank 1 connecting to Rank 0 at %s:%d (devs=%s%s)...\n",
                  I.cfg.peer_ip0.c_str(), I.cfg.ctrl_port,
                  I.cfg.dev0.c_str(), I.num_domains == 2 ? ("," + I.cfg.dev1).c_str() : "");
      std::fflush(stdout);
      I.sock = tcp_connect_v4(I.cfg.peer_ip0, I.cfg.ctrl_port, I.cfg.timeout_s);
    }

    uint64_t hello[3] = {static_cast<uint64_t>(I.rank), I.L.cap, static_cast<uint64_t>(I.num_domains)};
    uint64_t peer_hello[3]{};
    send_bytes(hello, sizeof(hello));
    Q4_CHECK(recv_bytes(peer_hello, sizeof(peer_hello)), "Bootstrap handshake failed");
    Q4_CHECK(peer_hello[0] == static_cast<uint64_t>(1 - I.rank), "Peer rank mismatch (%llu)",
             (unsigned long long)peer_hello[0]);
    Q4_CHECK(peer_hello[1] == I.L.cap, "TP=2 cap mismatch (%llu vs %zu)",
             (unsigned long long)peer_hello[1], I.L.cap);
    Q4_CHECK(peer_hello[2] == static_cast<uint64_t>(I.num_domains), "TP=2 domain count mismatch");

    PeerQpInfo mine[2]{I.links[0].me, I.links[1].me};
    PeerQpInfo theirs[2]{};
    send_bytes(mine, sizeof(mine));
    Q4_CHECK(recv_bytes(theirs, sizeof(theirs)), "Bootstrap QP exchange failed");
    for (int d = 0; d < I.num_domains; ++d) {
      I.links[d].peer = theirs[d];
      connect_ib_link(I.links[d], d == 0 ? I.cfg.dev0.c_str() : I.cfg.dev1.c_str(), I.cfg.gid_index);
    }
  }

  Q4_CUDA(cudaMalloc(&I.d_seq, 2 * sizeof(unsigned long long)));
  Q4_CUDA(cudaMalloc(&I.d_counters, 2 * sizeof(unsigned int)));
  Q4_CUDA(cudaMemset(I.d_seq, 0, 2 * sizeof(unsigned long long)));
  Q4_CUDA(cudaMemset(I.d_counters, 0, 2 * sizeof(unsigned int)));

  DevTwinChannel& D = I.dev;
  D.rank = I.rank;
  D.cap = static_cast<uint32_t>(I.L.cap);
  for (int p = 0; p < kTpSlots; ++p) {
    D.src[p][I.rank] = I.base + I.L.send[p];
    D.src[p][1 - I.rank] = I.base + I.L.recv[p];
    D.wait[p][kWaitPeerA] = I.flag(p, kFlagPeerA);
    D.wait[p][kWaitPeerB] = I.flag(p, kFlagPeerB);
    D.post[p] = I.flag(p, kFlagPost);
  }
  D.seq = I.d_seq;
  D.ready = I.d_seq + 1;
  D.arrive = I.d_counters;
  D.depart = I.d_counters + 1;

  barrier();
  I.proxy = std::thread([&I]() {
    if (I.cfg.proxy_cpu >= 0) {
      cpu_set_t cs;
      CPU_ZERO(&cs);
      CPU_SET(I.cfg.proxy_cpu, &cs);
      pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
    }
    if (I.cfg.loopback) I.loopback_loop();
    else I.proxy_loop();
  });
  barrier();

  std::printf("[TwinComm] Rank %d RDMA ready (domains=%d, region=%.1f MiB, cap=%.1f MiB, mtu=%d)\n",
              I.rank, I.num_domains, I.region.size / (1024.0 * 1024.0),
              I.L.cap / (1024.0 * 1024.0), I.cfg.loopback ? 0 : (128 << I.links[0].mtu));
  std::fflush(stdout);
}

TwinComm::~TwinComm() {
  Impl& I = *impl_;
  barrier();
  I.stop.store(true, std::memory_order_relaxed);
  if (I.proxy.joinable()) I.proxy.join();
  barrier();
  for (int d = 0; d < I.num_domains; ++d) {
    if (!I.cfg.loopback) close_ib_link(I.links[d]);
  }
  free_host_numa_region(I.region);
  if (I.d_seq) cudaFree(I.d_seq);
  if (I.d_counters) cudaFree(I.d_counters);
  if (I.sock >= 0) ::close(I.sock);
}

int TwinComm::rank() const { return impl_->rank; }
const DevTwinChannel& TwinComm::dev() const { return impl_->dev; }
TwinStats TwinComm::stats() const { return impl_->st; }

void TwinComm::send_bytes(const void* data, size_t nbytes) {
  Impl& I = *impl_;
  if (I.cfg.loopback || I.sock < 0 || I.peer_closed) return;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t rem = nbytes;
  while (rem > 0) {
    ssize_t w = ::send(I.sock, p, rem, MSG_NOSIGNAL);
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      I.peer_closed = true;
      die("TwinComm socket send failed: %s", strerror(errno));
    }
    p += w;
    rem -= static_cast<size_t>(w);
  }
}

bool TwinComm::recv_bytes(void* data, size_t nbytes) {
  Impl& I = *impl_;
  if (I.cfg.loopback || I.sock < 0 || I.peer_closed) return false;
  uint8_t* p = static_cast<uint8_t*>(data);
  size_t rem = nbytes;
  while (rem > 0) {
    ssize_t r = ::recv(I.sock, p, rem, 0);
    if (r == 0) {
      I.peer_closed = true;
      return false;
    }
    if (r < 0) {
      if (errno == EINTR) continue;
      I.peer_closed = true;
      return false;
    }
    p += r;
    rem -= static_cast<size_t>(r);
  }
  return true;
}

void TwinComm::barrier() {
  Impl& I = *impl_;
  if (I.cfg.loopback || I.sock < 0 || I.peer_closed) return;
  uint8_t b = 0x5a, got = 0;
  for (int lap = 0; lap < 2; ++lap) {
    if (I.rank == 0) {
      send_bytes(&b, 1);
      if (!recv_bytes(&got, 1)) return;
    } else {
      if (!recv_bytes(&got, 1)) return;
      send_bytes(&b, 1);
    }
  }
}

}  // namespace q4
