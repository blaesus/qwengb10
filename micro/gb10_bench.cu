// Hardware microbenchmarks on GB10 (sm_121a):
// 1. Streaming read bandwidth (cudaMalloc vs cudaHostAlloc) over 512 MiB (> L2).
// 2. BF16 tensor-core MMA (m16n8k16.row.col.f32.bf16.bf16.f32) peak TFLOPS.
// 3. Prototype BF16 GEMV at R = 1, 2, 4, 8 rows on Qwen4-35B-A3B exact shapes:
//    - GatedDeltaNet in_proj_qkv+z [2048 -> 12288] (48 MiB)
//    - lm_head [2048 -> 248320] (970 MiB)
//    - Routed experts top-8 of 256: gate_up [2048 -> 1024] + down [512 -> 2048] per layer
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void k_stream_read(const uint4* __restrict__ src, size_t n_vec, uint32_t* sink) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (size_t i = idx; i < n_vec; i += stride) {
    uint4 v = __ldg(src + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xdeadbeefu) *sink = acc;
}

__global__ void __launch_bounds__(256) k_mma_peak(float* out, int iters) {
  uint32_t a0 = threadIdx.x, a1 = threadIdx.x + 1, a2 = threadIdx.x + 2, a3 = threadIdx.x + 3;
  uint32_t b0 = threadIdx.x + 4, b1 = threadIdx.x + 5;
  float d0[4] = {0}, d1[4] = {0}, d2[4] = {0}, d3[4] = {0};
  for (int i = 0; i < iters; ++i) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]) : "r"(a1), "r"(a2), "r"(a3), "r"(a0), "r"(b1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d2[0]), "+f"(d2[1]), "+f"(d2[2]), "+f"(d2[3]) : "r"(a2), "r"(a3), "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d3[0]), "+f"(d3[1]), "+f"(d3[2]), "+f"(d3[3]) : "r"(a3), "r"(a0), "r"(a1), "r"(a2), "r"(b1), "r"(b0));
  }
  if (d0[0] + d1[0] + d2[0] + d3[0] == 123456.f) out[threadIdx.x] = d0[0];
}

// Tiled BF16 m16n8k16 GEMV for R=1..16 rows:
// Weight W is tiled as [N/8][K/64][2][32] uint4 (1024 B per 8x64 tile: half-major [2][32][16B] coalesced loads!).
template <int NWP>
__global__ void __launch_bounds__(NWP * 32)
k_bf16_gemv_tiled(const uint16_t* __restrict__ x, const uint4* __restrict__ w_tiled, uint16_t* __restrict__ y,
                  int rows, int N, int K) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int tile = blockIdx.x * NWP + warp;
  if (tile * 8 >= N) return;
  const int J = K >> 6;
  const bool live0 = g < rows, live1 = (g + 8) < rows;
  const uint16_t* x0 = x + (live0 ? g : 0) * K + 16 * t;
  const uint16_t* x1 = x + (live1 ? (g + 8) : 0) * K + 16 * t;
  const uint4* wt = w_tiled + (size_t)tile * J * 64 + lane;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < J; ++j) {
    uint4 w0 = __ldg(wt + j * 64);
    uint4 w1 = __ldg(wt + j * 64 + 32);
    uint4 xa = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64)) : make_uint4(0, 0, 0, 0);
    uint4 xc = live0 ? __ldg(reinterpret_cast<const uint4*>(x0 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    uint4 ya = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64)) : make_uint4(0, 0, 0, 0);
    uint4 yc = live1 ? __ldg(reinterpret_cast<const uint4*>(x1 + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(xa.x), "r"(ya.x), "r"(xa.y), "r"(ya.y), "r"(w0.x), "r"(w0.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(xa.z), "r"(ya.z), "r"(xa.w), "r"(ya.w), "r"(w0.z), "r"(w0.w));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(xc.x), "r"(yc.x), "r"(xc.y), "r"(yc.y), "r"(w1.x), "r"(w1.y));
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(xc.z), "r"(yc.z), "r"(xc.w), "r"(yc.w), "r"(w1.z), "r"(w1.w));
  }
  int col = tile * 8 + 2 * t;
  if (live0) {
    __nv_bfloat162 v = __floats2bfloat162_rn(acc[0], acc[1]);
    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)g * N + col) = v;
  }
  if (live1) {
    __nv_bfloat162 v = __floats2bfloat162_rn(acc[2], acc[3]);
    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)(g + 8) * N + col) = v;
  }
}

int main() {
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  printf("Device: %s (sm_%d%d), SMs=%d, L2=%d MiB, totalGlobalMem=%.2f GiB\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         prop.l2CacheSize / (1024 * 1024), prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  // 1. Streaming read bandwidth (512 MiB)
  const size_t sz = 512ULL * 1024 * 1024;
  uint4 *d_buf = nullptr, *h_buf = nullptr;
  uint32_t* d_sink = nullptr;
  CK(cudaMalloc(&d_buf, sz));
  CK(cudaMemset(d_buf, 1, sz));
  CK(cudaMalloc(&d_sink, 4));
  for (int i = 0; i < 3; ++i) k_stream_read<<<prop.multiProcessorCount * 8, 256>>>(d_buf, sz / 16, d_sink);
  CK(cudaEventRecord(e0));
  const int reps = 20;
  for (int i = 0; i < reps; ++i) k_stream_read<<<prop.multiProcessorCount * 8, 256>>>(d_buf, sz / 16, d_sink);
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  float ms = 0;
  CK(cudaEventElapsedTime(&ms, e0, e1));
  printf("cudaMalloc streaming read (512 MiB): %.2f GB/s (%.3f ms)\n", (double)sz * reps / (ms * 1e6), ms / reps);

  CK(cudaHostAlloc(&h_buf, sz, cudaHostAllocMapped));
  memset(h_buf, 1, sz);
  for (int i = 0; i < 3; ++i) k_stream_read<<<prop.multiProcessorCount * 8, 256>>>(h_buf, sz / 16, d_sink);
  CK(cudaEventRecord(e0));
  for (int i = 0; i < reps; ++i) k_stream_read<<<prop.multiProcessorCount * 8, 256>>>(h_buf, sz / 16, d_sink);
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  CK(cudaEventElapsedTime(&ms, e0, e1));
  printf("cudaHostAlloc streaming read (512 MiB): %.2f GB/s (%.3f ms)\n", (double)sz * reps / (ms * 1e6), ms / reps);
  CK(cudaFreeHost(h_buf));

  // 2. MMA peak
  int blocks = prop.multiProcessorCount * 4;
  int iters = 20000;
  float* d_out = nullptr;
  CK(cudaMalloc(&d_out, 256 * sizeof(float)));
  k_mma_peak<<<blocks, 256>>>(d_out, 1000);
  CK(cudaEventRecord(e0));
  k_mma_peak<<<blocks, 256>>>(d_out, iters);
  CK(cudaEventRecord(e1));
  CK(cudaEventSynchronize(e1));
  CK(cudaEventElapsedTime(&ms, e0, e1));
  // 8 warps/block * 4 mma/iter * (2*16*8*16 = 4096 FLOPs) = 131072 FLOPs/block/iter
  double flops = (double)blocks * 8.0 * 4.0 * 4096.0 * iters;
  printf("BF16 m16n8k16 MMA peak: %.2f TFLOPS (%.3f ms)\n", flops / (ms * 1e9), ms);

  // 3. Tiled BF16 GEMV on lm_head [248320, 2048] (1,017,118,720 B)
  const int N = 248320, K = 2048;
  const size_t wsz = (size_t)N * K * 2;
  uint4* d_w = nullptr;
  uint16_t *d_x = nullptr, *d_y = nullptr;
  CK(cudaMalloc(&d_w, wsz));
  CK(cudaMemset(d_w, 1, wsz));
  CK(cudaMalloc(&d_x, 16 * K * 2));
  CK(cudaMalloc(&d_y, (size_t)16 * N * 2));
  constexpr int NWP = 4;
  int grid = (N / 8 + NWP - 1) / NWP;
  for (int rows : {1, 2, 4, 8}) {
    for (int i = 0; i < 2; ++i) k_bf16_gemv_tiled<NWP><<<grid, NWP * 32>>>(d_x, d_w, d_y, rows, N, K);
    CK(cudaEventRecord(e0));
    for (int i = 0; i < 10; ++i) k_bf16_gemv_tiled<NWP><<<grid, NWP * 32>>>(d_x, d_w, d_y, rows, N, K);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("Tiled BF16 GEMV [R=%d, N=%d, K=%d] (1.017 GB): %.3f ms -> %.2f GB/s\n",
           rows, N, K, ms / 10.f, (double)wsz * 10.0 / (ms * 1e6));
  }

  CK(cudaFree(d_w));
  CK(cudaFree(d_x));
  CK(cudaFree(d_y));
  CK(cudaFree(d_out));
  CK(cudaFree(d_sink));
  CK(cudaFree(d_buf));
  return 0;
}
