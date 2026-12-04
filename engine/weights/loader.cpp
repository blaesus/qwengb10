#include "weights/loader.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

#include "common/check.h"

namespace q4 {

Q4Weights::~Q4Weights() {
  if (d_pool_) cudaFree(d_pool_);
  if (h_pool_) cudaFreeHost(h_pool_);
}

const void* Q4Weights::ptr(const std::string& name) const {
  auto it = ptrs_.find(name);
  Q4_CHECK(it != ptrs_.end(), "Weight tensor not found: %s", name.c_str());
  return it->second;
}

void Q4Weights::load(const std::string& q4w_path, bool verify_crc) {
  double t0 = monotonic_sec();
  int fd = open(q4w_path.c_str(), O_RDONLY);
  Q4_CHECK(fd >= 0, "Cannot open weight file %s", q4w_path.c_str());

  Q4_CHECK(pread(fd, &hdr_, sizeof(hdr_), 0) == sizeof(hdr_), "Short header read");
  Q4_CHECK(std::memcmp(hdr_.magic, "Q4W1\0\0\0\0", 8) == 0 && hdr_.version == 1,
           "Invalid Q4W magic/version in %s", q4w_path.c_str());

  std::vector<Q4WTensorEntry> entries(hdr_.num_entries);
  size_t tbl_sz = entries.size() * sizeof(Q4WTensorEntry);
  Q4_CHECK(pread(fd, entries.data(), tbl_sz, hdr_.table_offset) == (ssize_t)tbl_sz, "Short table read");

  dev_bytes_ = 0;
  host_bytes_ = 0;
  for (const auto& e : entries) {
    size_t aligned = (e.nbytes + 255ULL) & ~size_t(255);
    if (e.host_only) host_bytes_ += aligned;
    else dev_bytes_ += aligned;
  }

  if (dev_bytes_ > 0) Q4_CUDA(cudaMalloc(&d_pool_, dev_bytes_));
  if (host_bytes_ > 0) Q4_CUDA(cudaHostAlloc(&h_pool_, host_bytes_, cudaHostAllocMapped));

  // Staging pinned buffer (64 MiB) + POSIX_FADV_DONTNEED so unified memory is never eaten by page cache!
  constexpr size_t kStageBytes = 64ULL << 20;
  uint8_t* stage = nullptr;
  Q4_CUDA(cudaHostAlloc(&stage, kStageBytes, cudaHostAllocDefault));

  size_t d_cur = 0, h_cur = 0;
  for (const auto& e : entries) {
    size_t aligned = (e.nbytes + 255ULL) & ~size_t(255);
    uint8_t* dst = e.host_only ? (h_pool_ + h_cur) : (d_pool_ + d_cur);
    if (e.host_only) h_cur += aligned;
    else d_cur += aligned;

    uint32_t crc = 0;
    size_t rem = e.nbytes;
    uint64_t foff = e.offset;
    size_t doff = 0;
    while (rem > 0) {
      size_t ch = rem > kStageBytes ? kStageBytes : rem;
      uint8_t* read_dst = e.host_only ? (dst + doff) : stage;
      size_t got = 0;
      while (got < ch) {
        ssize_t r = pread(fd, read_dst + got, ch - got, foff + got);
        Q4_CHECK(r > 0, "Short pread on %s", e.name);
        got += r;
      }
      if (verify_crc) crc = crc32c_compute(read_dst, ch, crc);
      if (!e.host_only) {
        Q4_CUDA(cudaMemcpy(dst + doff, stage, ch, cudaMemcpyHostToDevice));
      }
      posix_fadvise(fd, foff & ~4095ULL, (ch + 8191ULL) & ~4095ULL, POSIX_FADV_DONTNEED);
      foff += ch;
      doff += ch;
      rem -= ch;
    }
    if (verify_crc) {
      Q4_CHECK(crc == e.crc32c, "CRC32C load failure on %s: %08x != %08x", e.name, crc, e.crc32c);
    }
    ptrs_[e.name] = dst;
    meta_[e.name] = e;
  }

  Q4_CUDA(cudaFreeHost(stage));
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  close(fd);
  std::printf("[Q4Weights] Loaded %u tensors (GPU=%.2f GiB, Host=%.2f GiB, CRC=%s) in %.2f s\n",
              hdr_.num_entries, dev_bytes_ / (1024.0 * 1024.0 * 1024.0),
              host_bytes_ / (1024.0 * 1024.0 * 1024.0), verify_crc ? "OK" : "skip",
              monotonic_sec() - t0);
}

}  // namespace q4
