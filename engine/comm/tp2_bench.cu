// Standalone microbenchmark & bit-exactness test for TwinComm over ConnectX-7 RoCE v2:
// Verifies 0 bit errors and measures CUDA-graphed latency / bandwidth for:
//   - 4 KiB BF16 all-reduce (1-token decode sublayer)
//   - 12 KiB BF16 all-reduce (3-token MTP verify sublayer)
//   - 248 KiB BF16 row all-gather (1-token lm_head [1, 124160] x 2 -> [1, 248320])
//   - 8 MiB BF16 all-reduce (2048-token prefill chunk)
#include "comm/tp2.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/check.h"
#include "weights/safetensors_io.h"

int main(int argc, char** argv) {
  q4::TwinConfig cfg;
  cfg.enabled = true;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) cfg.rank = std::stoi(argv[++i]);
    else if (a == "--tp-dev0" && i + 1 < argc) cfg.dev0 = argv[++i];
    else if (a == "--tp-dev1" && i + 1 < argc) cfg.dev1 = argv[++i];
    else if (a == "--tp-local-ip0" && i + 1 < argc) cfg.local_ip0 = argv[++i];
    else if (a == "--tp-local-ip1" && i + 1 < argc) cfg.local_ip1 = argv[++i];
    else if (a == "--tp-peer-ip0" && i + 1 < argc) cfg.peer_ip0 = argv[++i];
    else if (a == "--tp-peer-ip1" && i + 1 < argc) cfg.peer_ip1 = argv[++i];
    else if (a == "--tp-gid-index" && i + 1 < argc) cfg.gid_index = std::stoi(argv[++i]);
    else if (a == "--tp-port" && i + 1 < argc) cfg.ctrl_port = std::stoi(argv[++i]);
    else if (a == "--loopback") cfg.loopback = true;
    else q4::die("Unknown arg: %s", a.c_str());
  }

  q4::TwinComm comm(cfg);
  cudaStream_t stream = nullptr;
  Q4_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // 1. Exactness check on 4 KiB all-reduce + [4, 124160] all-gather
  {
    const size_t N = 2048;
    std::vector<uint16_t> h0(N), h1(N), h_in(N), h_got(N);
    for (size_t i = 0; i < N; ++i) {
      float f0 = float((i % 97) - 48) * 0.125f;
      float f1 = float(((i * 7) % 89) - 44) * 0.0625f;
      uint32_t u0, u1;
      std::memcpy(&u0, &f0, 4);
      std::memcpy(&u1, &f1, 4);
      h0[i] = static_cast<uint16_t>(u0 >> 16);
      h1[i] = static_cast<uint16_t>(u1 >> 16);
      h_in[i] = (comm.rank() == 0) ? h0[i] : h1[i];
    }
    uint16_t* d_buf = nullptr;
    Q4_CUDA(cudaMalloc(&d_buf, N * 2));
    Q4_CUDA(cudaMemcpy(d_buf, h_in.data(), N * 2, cudaMemcpyHostToDevice));
    q4::tp2_allreduce_bf16(comm.dev(), d_buf, N, stream);
    Q4_CUDA(cudaStreamSynchronize(stream));
    Q4_CUDA(cudaMemcpy(h_got.data(), d_buf, N * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < N; ++i) {
      uint32_t u0 = uint32_t(h0[i]) << 16, u1 = uint32_t(h1[i]) << 16;
      float f0, f1;
      std::memcpy(&f0, &u0, 4);
      std::memcpy(&f1, &u1, 4);
      float sum = f0 + f1;
      uint32_t us;
      std::memcpy(&us, &sum, 4);
      uint16_t exp = static_cast<uint16_t>((us + (((us >> 16) & 1U) + 0x7fffU)) >> 16);
      if (!cfg.loopback) {
        Q4_CHECK(h_got[i] == exp, "Allreduce mismatch at %zu: got 0x%04x expected 0x%04x", i, h_got[i], exp);
      }
    }
    cudaFree(d_buf);

    // Row all-gather check: [4, 1024] -> [4, 2048]
    const int rows = 4, hc = 1024;
    std::vector<uint16_t> hl(rows * hc), hf(rows * 2 * hc);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < hc; ++c) {
        hl[r * hc + c] = static_cast<uint16_t>((comm.rank() * 10000 + r * 1000 + c) & 0xffff);
      }
    }
    uint16_t *d_loc = nullptr, *d_full = nullptr;
    Q4_CUDA(cudaMalloc(&d_loc, hl.size() * 2));
    Q4_CUDA(cudaMalloc(&d_full, hf.size() * 2));
    Q4_CUDA(cudaMemcpy(d_loc, hl.data(), hl.size() * 2, cudaMemcpyHostToDevice));
    q4::tp2_allgather_rows_bf16(comm.dev(), d_loc, d_full, rows, hc, stream);
    Q4_CUDA(cudaStreamSynchronize(stream));
    Q4_CUDA(cudaMemcpy(hf.data(), d_full, hf.size() * 2, cudaMemcpyDeviceToHost));
    if (!cfg.loopback) {
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < hc; ++c) {
          uint16_t e0 = static_cast<uint16_t>((0 * 10000 + r * 1000 + c) & 0xffff);
          uint16_t e1 = static_cast<uint16_t>((1 * 10000 + r * 1000 + c) & 0xffff);
          Q4_CHECK(hf[r * 2 * hc + c] == e0 && hf[r * 2 * hc + hc + c] == e1, "Allgather mismatch at (%d,%d)", r, c);
        }
      }
    }
    cudaFree(d_loc);
    cudaFree(d_full);
  }

  // 2. CUDA-graph latency & bandwidth benchmarks
  uint16_t *d_a = nullptr, *d_b = nullptr;
  Q4_CUDA(cudaMalloc(&d_a, 16ULL << 20));
  Q4_CUDA(cudaMalloc(&d_b, 16ULL << 20));
  Q4_CUDA(cudaMemset(d_a, 0, 16ULL << 20));

  struct Case {
    const char* label;
    bool is_ag;
    int rows;
    size_t elems;  // count_bf16 for AR, half_cols for AG
    int graph_ops;
    int launches;
  };
  Case cases[] = {
      {"allreduce  4 KiB (decode 1x2048)", false, 1, 2048, 80, 100},
      {"allreduce 12 KiB (verify 3x2048)", false, 3, 6144, 80, 100},
      {"allgather 248 KiB (lm_head 1x124160)", true, 1, 124160, 10, 100},
      {"allgather 745 KiB (lm_head 3x124160)", true, 3, 124160, 10, 50},
      {"allreduce  8 MiB (prefill 2048x2048)", false, 2048, 2048ULL * 2048ULL, 4, 25},
  };

  if (comm.rank() == 0) {
    std::printf("=== TwinComm ConnectX-7 CUDA-Graph Collective Benchmark ===\n");
  }
  for (const auto& c : cases) {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    Q4_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < c.graph_ops; ++i) {
      if (c.is_ag) q4::tp2_allgather_rows_bf16(comm.dev(), d_a, d_b, c.rows, static_cast<int>(c.elems), stream);
      else q4::tp2_allreduce_bf16(comm.dev(), d_a, c.elems, stream);
    }
    Q4_CUDA(cudaStreamEndCapture(stream, &g));
    Q4_CUDA(cudaGraphInstantiate(&ge, g, 0));
    cudaGraphDestroy(g);

    // Warmup
    for (int w = 0; w < 5; ++w) Q4_CUDA(cudaGraphLaunch(ge, stream));
    Q4_CUDA(cudaStreamSynchronize(stream));
    comm.barrier();

    double t0 = q4::monotonic_sec();
    for (int it = 0; it < c.launches; ++it) {
      Q4_CUDA(cudaGraphLaunch(ge, stream));
    }
    Q4_CUDA(cudaStreamSynchronize(stream));
    double dt = q4::monotonic_sec() - t0;
    int total_ops = c.graph_ops * c.launches;
    double us_per_op = (dt * 1e6) / total_ops;
    double bytes_per_dir = (c.is_ag ? double(c.rows) * c.elems * 2.0 : double(c.elems) * 2.0);
    double gbps_unidir = (bytes_per_dir * total_ops) / (dt * 1e9);
    if (comm.rank() == 0) {
      std::printf("  %-38s : %7.2f us/op | %6.2f GB/s per-dir\n", c.label, us_per_op, gbps_unidir);
    }
    cudaGraphExecDestroy(ge);
  }

  cudaFree(d_a);
  cudaFree(d_b);
  cudaStreamDestroy(stream);
  return 0;
}
