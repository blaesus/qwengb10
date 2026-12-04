// `qwengb10`: Dedicated Qwen4-35B-A3B GB10 inference daemon & CLI benchmark runner.
// Subcommands:
//   qwengb10 serve  --weights FILE.q4w --ple PLE.bin [--socket PATH] [--max-seq N] [--chunk-size N] [--ple-ram] [--mtp K] [--tp-*]
//   qwengb10 worker --weights FILE_R1.q4w --ple PLE_R1.bin [--max-seq N] [--chunk-size N] [--ple-ram] [--tp-*]
//   qwengb10 bench  --weights FILE.q4w --ple PLE.bin [--tokens-json FILE.json | --prompt-len N] [--gen-len N] [--mtp 0,1,2,3] [--tp-*]
#include <arpa/inet.h>
#include <csignal>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "common/check.h"
#include "common/protocol.h"
#include "model/engine.h"
#include "weights/safetensors_io.h"

namespace q4 {
namespace {

std::atomic<bool> g_shutdown{false};
int g_listen_fd = -1;

void on_sig(int) {
  g_shutdown.store(true);
  if (g_listen_fd >= 0) {
    shutdown(g_listen_fd, SHUT_RDWR);
  }
}

bool read_exact_fd(int fd, void* buf, size_t n) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < n) {
    ssize_t r = ::recv(fd, p + got, n - got, 0);
    if (r == 0) return false;
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    got += static_cast<size_t>(r);
  }
  return true;
}

bool write_exact_fd(int fd, const void* buf, size_t n) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  size_t sent = 0;
  while (sent < n) {
    ssize_t w = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
    if (w <= 0) {
      if (w < 0 && errno == EINTR) continue;
      return false;
    }
    sent += static_cast<size_t>(w);
  }
  return true;
}

struct ClientConn {
  int fd = -1;
  std::mutex wr_mu;
  std::atomic<bool> closed{false};

  explicit ClientConn(int f) : fd(f) {}
  ~ClientConn() {
    if (fd >= 0) ::close(fd);
  }

  bool send_frame(uint16_t type, const void* payload, uint32_t sz) {
    if (closed.load()) return false;
    std::lock_guard<std::mutex> lk(wr_mu);
    proto::FrameHdr hdr{sz, type, 0};
    if (!write_exact_fd(fd, &hdr, sizeof(hdr))) {
      closed.store(true);
      return false;
    }
    if (sz > 0 && !write_exact_fd(fd, payload, sz)) {
      closed.store(true);
      return false;
    }
    return true;
  }
};

struct QueuedJob {
  enum Kind { kSubmit, kResetCache } kind = kSubmit;
  std::shared_ptr<ClientConn> conn;
  double enqueued_t = 0.0;
  proto::SubmitFixed sub{};
  std::vector<int32_t> stop_ids;
  std::vector<int32_t> prompt;
  MultimodalInput mm;
};

class EngineDaemon {
 public:
  EngineDaemon(QwenEngine& eng, std::string model_name, int default_mtp)
      : eng_(eng), model_name_(std::move(model_name)), default_mtp_(default_mtp) {}

  void start_worker() { worker_ = std::thread(&EngineDaemon::worker_loop, this); }
  void stop_worker() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stopping_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  void handle_client(int cfd) {
    auto conn = std::make_shared<ClientConn>(cfd);
    proto::FrameHdr hdr{};
    if (!read_exact_fd(cfd, &hdr, sizeof(hdr)) || hdr.type != proto::kHello || hdr.size < sizeof(proto::HelloReq)) {
      return;
    }
    std::vector<uint8_t> hbuf(hdr.size);
    if (!read_exact_fd(cfd, hbuf.data(), hdr.size)) return;
    proto::HelloReq hreq{};
    std::memcpy(&hreq, hbuf.data(), sizeof(hreq));
    if (hreq.version != proto::kVersion) return;

    // Send HelloEngine response
    const auto& wh = eng_.hdr();
    proto::HelloEngineFixed he{};
    he.version = proto::kVersion;
    he.max_context = static_cast<uint32_t>(max_seq_);
    he.vocab_size = wh.vocab_size;
    he.eos_id = wh.eos_token_id;
    he.has_mtp = wh.has_mtp;
    he.has_vision = wh.has_vision;
    he.vision_merge_size = wh.vision_merge_size ? wh.vision_merge_size : 2;
    he.name_len = static_cast<uint32_t>(model_name_.size());
    std::vector<uint8_t> out(sizeof(he) + model_name_.size());
    std::memcpy(out.data(), &he, sizeof(he));
    std::memcpy(out.data() + sizeof(he), model_name_.data(), model_name_.size());
    if (!conn->send_frame(proto::kHelloEngine, out.data(), static_cast<uint32_t>(out.size()))) return;

    while (!g_shutdown.load() && !conn->closed.load()) {
      if (!read_exact_fd(cfd, &hdr, sizeof(hdr))) break;
      if (hdr.size > proto::kMaxFrameBytes) {
        std::fprintf(stderr, "[qwengb10] Frame size %u exceeds max (%u)\n", hdr.size, proto::kMaxFrameBytes);
        break;
      }
      std::vector<uint8_t> payload(hdr.size);
      if (hdr.size > 0 && !read_exact_fd(cfd, payload.data(), hdr.size)) break;

      if (hdr.type == proto::kCancel) {
        if (hdr.size >= sizeof(proto::CancelReq)) {
          proto::CancelReq cr{};
          std::memcpy(&cr, payload.data(), sizeof(cr));
          std::lock_guard<std::mutex> lk(mu_);
          cancelled_.insert(cr.req_id);
        }
      } else if (hdr.type == proto::kResetCache) {
        QueuedJob job;
        job.kind = QueuedJob::kResetCache;
        job.conn = conn;
        job.enqueued_t = monotonic_sec();
        {
          std::lock_guard<std::mutex> lk(mu_);
          queue_.push_back(std::move(job));
        }
        cv_.notify_one();
      } else if (hdr.type == proto::kSubmit) {
        QueuedJob job;
        if (!parse_submit(payload, conn, job)) {
          send_done_error(conn, job.sub.req_id, "Malformed Submit frame");
          continue;
        }
        {
          std::lock_guard<std::mutex> lk(mu_);
          queue_.push_back(std::move(job));
        }
        cv_.notify_one();
      }
    }
    conn->closed.store(true);
  }

  void set_max_seq(int m) { max_seq_ = m; }

 private:
  bool parse_submit(const std::vector<uint8_t>& p, const std::shared_ptr<ClientConn>& conn, QueuedJob& job) {
    if (p.size() < sizeof(proto::SubmitFixed)) return false;
    std::memcpy(&job.sub, p.data(), sizeof(proto::SubmitFixed));
    job.conn = conn;
    job.enqueued_t = monotonic_sec();

    size_t off = sizeof(proto::SubmitFixed);
    size_t stop_bytes = size_t(job.sub.n_stop_ids) * 4;
    size_t prompt_bytes = size_t(job.sub.n_prompt) * 4;
    if (off + stop_bytes + prompt_bytes > p.size()) return false;

    job.stop_ids.resize(job.sub.n_stop_ids);
    if (stop_bytes) std::memcpy(job.stop_ids.data(), p.data() + off, stop_bytes);
    off += stop_bytes;

    job.prompt.resize(job.sub.n_prompt);
    if (prompt_bytes) std::memcpy(job.prompt.data(), p.data() + off, prompt_bytes);
    off += prompt_bytes;

    if (job.sub.n_images > 0) {
      size_t thw_bytes = size_t(job.sub.n_images) * 3 * 4;
      size_t mm_aligned = (size_t(job.sub.n_prompt) + 3ULL) & ~size_t(3);
      size_t patch_bytes = size_t(job.sub.n_patch_bf16) * 2;
      if (off + thw_bytes + mm_aligned + patch_bytes > p.size()) return false;

      job.mm.grid_thw.resize(size_t(job.sub.n_images) * 3);
      std::memcpy(job.mm.grid_thw.data(), p.data() + off, thw_bytes);
      off += thw_bytes;

      job.mm.mm_token_types.resize(job.sub.n_prompt);
      std::memcpy(job.mm.mm_token_types.data(), p.data() + off, job.sub.n_prompt);
      off += mm_aligned;

      job.mm.patches_bf16.resize(job.sub.n_patch_bf16);
      std::memcpy(job.mm.patches_bf16.data(), p.data() + off, patch_bytes);
      off += patch_bytes;
    }
    return true;
  }

  static void send_done_error(const std::shared_ptr<ClientConn>& conn, uint64_t req_id, const std::string& msg) {
    proto::DoneFixed d{};
    d.req_id = req_id;
    d.reason = static_cast<uint32_t>(proto::DoneReason::kError);
    d.err_len = static_cast<uint32_t>(msg.size());
    std::vector<uint8_t> buf(sizeof(d) + msg.size());
    std::memcpy(buf.data(), &d, sizeof(d));
    std::memcpy(buf.data() + sizeof(d), msg.data(), msg.size());
    conn->send_frame(proto::kDone, buf.data(), static_cast<uint32_t>(buf.size()));
  }

  bool is_cancelled(uint64_t req_id) {
    std::lock_guard<std::mutex> lk(mu_);
    return cancelled_.count(req_id) > 0;
  }

  void clear_cancelled(uint64_t req_id) {
    std::lock_guard<std::mutex> lk(mu_);
    cancelled_.erase(req_id);
  }

  void worker_loop() {
    for (;;) {
      QueuedJob job;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !queue_.empty() || stopping_; });
        if (stopping_ && queue_.empty()) return;
        job = std::move(queue_.front());
        queue_.pop_front();
      }

      if (job.kind == QueuedJob::kResetCache) {
        eng_.reset_session(true);
        proto::DoneFixed d{};
        d.req_id = 0;
        d.reason = static_cast<uint32_t>(proto::DoneReason::kStop);
        job.conn->send_frame(proto::kDone, &d, sizeof(d));
        continue;
      }

      const uint64_t req_id = job.sub.req_id;
      if (job.conn->closed.load() || is_cancelled(req_id)) {
        clear_cancelled(req_id);
        proto::DoneFixed d{};
        d.req_id = req_id;
        d.reason = static_cast<uint32_t>(proto::DoneReason::kCancelled);
        job.conn->send_frame(proto::kDone, &d, sizeof(d));
        continue;
      }

      if (job.prompt.empty() || static_cast<int>(job.prompt.size()) + static_cast<int>(job.sub.max_new_tokens) > max_seq_) {
        send_done_error(job.conn, req_id, "Prompt empty or prompt + max_new_tokens exceeds engine max_seq_len");
        continue;
      }
      bool bad_tok = false;
      const uint32_t vsz = eng_.hdr().vocab_size;
      for (int32_t t : job.prompt) {
        if (t < 0 || static_cast<uint32_t>(t) >= vsz) { bad_tok = true; break; }
      }
      if (bad_tok) {
        send_done_error(job.conn, req_id, "Prompt contains out-of-range token ID for loaded weights");
        continue;
      }

      double t_start = monotonic_sec();
      uint64_t queue_us = static_cast<uint64_t>((t_start - job.enqueued_t) * 1e6);

      SamplingParams sp{};
      sp.temperature = job.sub.temperature;
      sp.top_p = job.sub.top_p;
      sp.min_p = job.sub.min_p;
      sp.top_k = static_cast<int>(job.sub.top_k);
      sp.presence_penalty = job.sub.presence_penalty;
      sp.repetition_penalty = job.sub.repetition_penalty;
      sp.rng_seed = job.sub.seed;

      int mtp_k = (job.sub.mtp_drafts == 0xffffffffu) ? default_mtp_ : static_cast<int>(job.sub.mtp_drafts);
      bool allow_pcache = (job.sub.flags & proto::kFlagPrefixCache) != 0;

      uint32_t streamed_tokens = 0;
      bool was_cancelled = false;

      auto on_tok = [&](int32_t tok) -> bool {
        if (was_cancelled) {
          return eng_.is_tp2();
        }
        if (job.conn->closed.load() || is_cancelled(req_id)) {
          was_cancelled = true;
          return eng_.is_tp2();
        }
        uint8_t tbuf[sizeof(proto::TokensFixed) + 4];
        proto::TokensFixed tf{req_id, 1};
        std::memcpy(tbuf, &tf, sizeof(tf));
        std::memcpy(tbuf + sizeof(tf), &tok, 4);
        if (!job.conn->send_frame(proto::kTokens, tbuf, sizeof(tbuf))) {
          was_cancelled = true;
          return eng_.is_tp2();
        }
        streamed_tokens++;
        return true;
      };

      const MultimodalInput* mm_ptr = (job.sub.n_images > 0) ? &job.mm : nullptr;
      GenerationStats gst = eng_.generate(
          job.prompt, sp, static_cast<int>(job.sub.max_new_tokens), mtp_k,
          job.stop_ids, on_tok, mm_ptr, allow_pcache);
      clear_cancelled(req_id);

      proto::DoneReason reason = proto::DoneReason::kStop;
      if (was_cancelled) {
        reason = proto::DoneReason::kCancelled;
      } else if (streamed_tokens >= job.sub.max_new_tokens && job.sub.max_new_tokens > 0) {
        reason = proto::DoneReason::kLength;
      }
      proto::DoneFixed df{};
      df.req_id = req_id;
      df.reason = static_cast<uint32_t>(reason);
      df.prompt_tokens = static_cast<uint32_t>(gst.prompt_tokens);
      df.cached_tokens = static_cast<uint32_t>(gst.cached_prefix_tokens);
      df.completion_tokens = static_cast<uint32_t>(gst.generated_tokens);
      df.decode_steps = static_cast<uint32_t>(gst.decode_steps);
      df.drafts_proposed = static_cast<uint32_t>(gst.drafts_proposed);
      df.drafts_accepted = static_cast<uint32_t>(gst.drafts_accepted);
      df.queue_us = queue_us;
      df.prefill_us = static_cast<uint64_t>(gst.prefill_ms * 1e3);
      df.decode_us = static_cast<uint64_t>(gst.decode_ms * 1e3);
      df.err_len = 0;
      job.conn->send_frame(proto::kDone, &df, sizeof(df));
    }
  }

  QwenEngine& eng_;
  std::string model_name_;
  int default_mtp_ = 2;
  int max_seq_ = 65536;

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<QueuedJob> queue_;
  std::set<uint64_t> cancelled_;
  bool stopping_ = false;
  std::thread worker_;
};

std::vector<int> parse_csv_ints(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(std::stoi(item));
  }
  return out;
}

bool parse_tp_flag(const std::string& a, int& i, int argc, char** argv, TwinConfig& tc) {
  if (a == "--tp-dev0" && i + 1 < argc) { tc.dev0 = argv[++i]; return true; }
  if (a == "--tp-dev1" && i + 1 < argc) { tc.dev1 = argv[++i]; return true; }
  if (a == "--tp-local-ip0" && i + 1 < argc) { tc.local_ip0 = argv[++i]; return true; }
  if (a == "--tp-local-ip1" && i + 1 < argc) { tc.local_ip1 = argv[++i]; return true; }
  if (a == "--tp-peer-ip0" && i + 1 < argc) { tc.peer_ip0 = argv[++i]; return true; }
  if (a == "--tp-peer-ip1" && i + 1 < argc) { tc.peer_ip1 = argv[++i]; return true; }
  if (a == "--tp-gid-index" && i + 1 < argc) { tc.gid_index = std::stoi(argv[++i]); return true; }
  if (a == "--tp-port" && i + 1 < argc) { tc.ctrl_port = std::stoi(argv[++i]); return true; }
  if (a == "--tp-proxy-cpu" && i + 1 < argc) { tc.proxy_cpu = std::stoi(argv[++i]); return true; }
  return false;
}

int run_serve(int argc, char** argv) {
  EngineConfig cfg;
  std::string sock_path = proto::kDefaultSocket;
  std::string model_name = "Qwen/Qwen4-35B-A3B";
  int default_mtp = 2;

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) cfg.q4w_path = argv[++i];
    else if (a == "--ple" && i + 1 < argc) cfg.ple_path = argv[++i];
    else if (a == "--socket" && i + 1 < argc) sock_path = argv[++i];
    else if (a == "--max-seq" && i + 1 < argc) cfg.max_seq_len = std::stoi(argv[++i]);
    else if (a == "--chunk-size" && i + 1 < argc) cfg.prefill_chunk_size = std::stoi(argv[++i]);
    else if (a == "--ple-cache-mb" && i + 1 < argc) cfg.ple_cache_bytes = size_t(std::stoull(argv[++i])) << 20;
    else if (a == "--ple-ram") cfg.ple_ram_resident = true;
    else if (a == "--mtp" && i + 1 < argc) default_mtp = std::stoi(argv[++i]);
    else if (a == "--model-name" && i + 1 < argc) model_name = argv[++i];
    else if (a == "--no-crc") cfg.verify_crc = false;
    else if (parse_tp_flag(a, i, argc, argv, cfg.tp_comm)) {}
    else die("Unknown serve option: %s", a.c_str());
  }
  Q4_CHECK(!cfg.q4w_path.empty(), "Usage: qwengb10 serve --weights FILE.q4w [--ple PLE.bin] [--socket SOCK]");

  QwenEngine eng;
  eng.init(cfg);

  ::unlink(sock_path.c_str());
  int lfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  Q4_CHECK(lfd >= 0, "socket(AF_UNIX) failed: %s", strerror(errno));
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  Q4_CHECK(sock_path.size() < sizeof(addr.sun_path), "Socket path too long: %s", sock_path.c_str());
  std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
  Q4_CHECK(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
           "bind(%s) failed: %s", sock_path.c_str(), strerror(errno));
  ::chmod(sock_path.c_str(), 0660);
  Q4_CHECK(::listen(lfd, 64) == 0, "listen failed: %s", strerror(errno));
  g_listen_fd = lfd;

  std::signal(SIGINT, on_sig);
  std::signal(SIGTERM, on_sig);

  EngineDaemon daemon(eng, model_name, default_mtp);
  daemon.set_max_seq(cfg.max_seq_len);
  daemon.start_worker();

  std::printf("[qwengb10] Ready and listening on %s (model=%s, max_seq=%d, default_mtp=%d)\n",
              sock_path.c_str(), model_name.c_str(), cfg.max_seq_len, default_mtp);
  std::fflush(stdout);

  std::vector<std::thread> client_threads;
  while (!g_shutdown.load()) {
    pollfd pfd{lfd, POLLIN, 0};
    int pr = ::poll(&pfd, 1, 250);
    if (pr <= 0) continue;
    int cfd = ::accept(lfd, nullptr, nullptr);
    if (cfd < 0) {
      if (errno == EINTR || g_shutdown.load()) break;
      continue;
    }
    client_threads.emplace_back([&daemon, cfd]() { daemon.handle_client(cfd); });
  }

  std::printf("[qwengb10] Shutting down...\n");
  daemon.stop_worker();
  ::close(lfd);
  ::unlink(sock_path.c_str());
  for (auto& t : client_threads) {
    if (t.joinable()) t.join();
  }
  return 0;
}

int run_bench(int argc, char** argv) {
  EngineConfig cfg;
  cfg.verify_crc = false;
  std::string tokens_json;
  int prompt_len = 256;
  int gen_len = 128;
  int warmup = 1;
  std::vector<int> mtp_list = {0, 1, 2, 3};

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) cfg.q4w_path = argv[++i];
    else if (a == "--ple" && i + 1 < argc) cfg.ple_path = argv[++i];
    else if (a == "--tokens-json" && i + 1 < argc) tokens_json = argv[++i];
    else if (a == "--prompt-len" && i + 1 < argc) prompt_len = std::stoi(argv[++i]);
    else if (a == "--gen-len" && i + 1 < argc) gen_len = std::stoi(argv[++i]);
    else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
    else if (a == "--mtp" && i + 1 < argc) mtp_list = parse_csv_ints(argv[++i]);
    else if (a == "--max-seq" && i + 1 < argc) cfg.max_seq_len = std::stoi(argv[++i]);
    else if (a == "--chunk-size" && i + 1 < argc) cfg.prefill_chunk_size = std::stoi(argv[++i]);
    else if (a == "--ple-cache-mb" && i + 1 < argc) cfg.ple_cache_bytes = size_t(std::stoull(argv[++i])) << 20;
    else if (a == "--ple-ram") cfg.ple_ram_resident = true;
    else if (a == "--no-crc") cfg.verify_crc = false;
    else if (parse_tp_flag(a, i, argc, argv, cfg.tp_comm)) {}
    else die("Unknown bench option: %s", a.c_str());
  }
  Q4_CHECK(!cfg.q4w_path.empty(), "Usage: qwengb10 bench --weights FILE.q4w [--ple PLE.bin] ...");

  QwenEngine eng;
  eng.init(cfg);
  const auto& h = eng.hdr();

  std::vector<int32_t> prompt;
  if (!tokens_json.empty()) {
    JsonVal root = read_json_file(tokens_json);
    const auto& arr = (root.type == JsonVal::kObj && root.has("input_ids")) ? root.at("input_ids").arr : root.arr;
    for (const auto& v : arr) prompt.push_back(static_cast<int32_t>(v.i64));
  } else {
    prompt.resize(prompt_len);
    for (int i = 0; i < prompt_len; ++i) prompt[i] = static_cast<int32_t>((i * 131 + 17) % h.vocab_size);
  }

  SamplingParams greedy{};
  greedy.temperature = 0.0f;

  for (int w = 0; w < warmup; ++w) {
    eng.generate(prompt, greedy, 8, h.has_mtp ? 2 : 0, {}, nullptr, nullptr, false);
  }

  std::printf("=== qwengb10 Direct Engine Benchmark (prompt=%zu toks, gen=%d toks) ===\n",
              prompt.size(), gen_len);
  std::vector<int32_t> baseline;
  for (int k : mtp_list) {
    if (k > 0 && !h.has_mtp) continue;
    std::vector<int32_t> out;
    auto st = eng.generate(prompt, greedy, gen_len, k, {}, [&](int32_t t) {
      out.push_back(t);
      return true;
    }, nullptr, false);
    if (baseline.empty()) baseline = out;
    bool exact = (out == baseline);
    int dec_toks = std::max(1, st.generated_tokens - 1);
    double dec_tps = dec_toks / std::max(1e-9, st.decode_ms * 1e-3);
    double pref_tps = st.prompt_tokens / std::max(1e-9, st.prefill_ms * 1e-3);
    double acc_rate = st.drafts_proposed > 0 ? (100.0 * st.drafts_accepted / st.drafts_proposed) : 0.0;
    double mean_tok_per_step = st.decode_steps > 0 ? (double(dec_toks) / st.decode_steps) : 1.0;
    std::printf("  MTP k=%d | TTFT=%6.2f ms (%7.1f tok/s) | Decode=%6.2f tok/s (%6.2f ms/step, %.2f tok/step, acc=%.1f%%) | match=%s\n",
                k, st.ttft_ms, pref_tps, dec_tps,
                st.decode_ms / std::max(1, st.decode_steps), mean_tok_per_step, acc_rate,
                exact ? "EXACT" : "DIFF");
  }
  return 0;
}

int run_worker(int argc, char** argv) {
  EngineConfig cfg;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weights" && i + 1 < argc) cfg.q4w_path = argv[++i];
    else if (a == "--ple" && i + 1 < argc) cfg.ple_path = argv[++i];
    else if (a == "--max-seq" && i + 1 < argc) cfg.max_seq_len = std::stoi(argv[++i]);
    else if (a == "--chunk-size" && i + 1 < argc) cfg.prefill_chunk_size = std::stoi(argv[++i]);
    else if (a == "--ple-cache-mb" && i + 1 < argc) cfg.ple_cache_bytes = size_t(std::stoull(argv[++i])) << 20;
    else if (a == "--ple-ram") cfg.ple_ram_resident = true;
    else if (a == "--no-crc") cfg.verify_crc = false;
    else if (parse_tp_flag(a, i, argc, argv, cfg.tp_comm)) {}
    else die("Unknown worker option: %s", a.c_str());
  }
  Q4_CHECK(!cfg.q4w_path.empty(), "Usage: qwengb10 worker --weights FILE_R1.q4w [--ple PLE_R1.bin] [--tp-*]");
  QwenEngine eng;
  eng.init(cfg);
  eng.run_worker_loop();
  return 0;
}

}  // namespace
}  // namespace q4

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: qwengb10 <serve|worker|bench> [options]\n");
    return 1;
  }
  std::string cmd = argv[1];
  if (cmd == "serve") return q4::run_serve(argc, argv);
  if (cmd == "worker") return q4::run_worker(argc, argv);
  if (cmd == "bench") return q4::run_bench(argc, argv);
  q4::die("Unknown subcommand '%s' (expected 'serve', 'worker', or 'bench')", cmd.c_str());
}
