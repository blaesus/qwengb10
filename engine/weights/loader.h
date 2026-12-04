// Fast O_DIRECT / page-cache-free weight loader into GPU device memory + mapped host memory on GB10.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "weights/q4w.h"

namespace q4 {

class Q4Weights {
 public:
  Q4Weights() = default;
  ~Q4Weights();
  Q4Weights(const Q4Weights&) = delete;
  Q4Weights& operator=(const Q4Weights&) = delete;

  void load(const std::string& q4w_path, bool verify_crc = true);

  const Q4WHeader& hdr() const { return hdr_; }
  const void* ptr(const std::string& name) const;
  const uint16_t* bf16(const std::string& name) const {
    return static_cast<const uint16_t*>(ptr(name));
  }
  const uint8_t* fp8(const std::string& name) const {
    return static_cast<const uint8_t*>(ptr(name));
  }
  const float* fp32(const std::string& name) const {
    return static_cast<const float*>(ptr(name));
  }
  const int64_t* i64(const std::string& name) const {
    return static_cast<const int64_t*>(ptr(name));
  }
  bool has(const std::string& name) const { return ptrs_.find(name) != ptrs_.end(); }
  size_t device_bytes() const { return dev_bytes_; }
  size_t host_bytes() const { return host_bytes_; }

 private:
  Q4WHeader hdr_{};
  uint8_t* d_pool_ = nullptr;
  uint8_t* h_pool_ = nullptr;
  size_t dev_bytes_ = 0;
  size_t host_bytes_ = 0;
  std::map<std::string, const void*> ptrs_;
  std::map<std::string, Q4WTensorEntry> meta_;
};

}  // namespace q4
