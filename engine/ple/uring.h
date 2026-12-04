// Minimal raw-syscall Linux io_uring wrapper for O_DIRECT PLE n-gram reads.
#pragma once
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>

#include "common/check.h"

namespace q4 {

class RawUring {
 public:
  explicit RawUring(unsigned entries) {
    io_uring_params p{};
    fd_ = static_cast<int>(syscall(__NR_io_uring_setup, entries, &p));
    Q4_CHECK(fd_ >= 0, "io_uring_setup(%u) failed: %s", entries, strerror(errno));
    sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) sq_sz_ = cq_sz_ = sq_sz_ > cq_sz_ ? sq_sz_ : cq_sz_;
    sq_ptr_ = mmap(nullptr, sq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQ_RING);
    Q4_CHECK(sq_ptr_ != MAP_FAILED, "io_uring sq mmap failed");
    cq_ptr_ = (p.features & IORING_FEAT_SINGLE_MMAP)
                  ? sq_ptr_
                  : mmap(nullptr, cq_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_CQ_RING);
    Q4_CHECK(cq_ptr_ != MAP_FAILED, "io_uring cq mmap failed");
    sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ = static_cast<io_uring_sqe*>(
        mmap(nullptr, sqes_sz_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, IORING_OFF_SQES));
    Q4_CHECK(sqes_ != MAP_FAILED, "io_uring sqes mmap failed");

    auto* sq = static_cast<uint8_t*>(sq_ptr_);
    auto* cq = static_cast<uint8_t*>(cq_ptr_);
    sq_head_ = reinterpret_cast<unsigned*>(sq + p.sq_off.head);
    sq_tail_ = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
    sq_mask_ = *reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
    sq_entries_ = p.sq_entries;
    auto* arr = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
    for (unsigned i = 0; i < sq_entries_; ++i) arr[i] = i;

    cq_head_ = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
    cq_tail_ = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
    cq_mask_ = *reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
    cqes_ = reinterpret_cast<io_uring_cqe*>(cq + p.cq_off.cqes);
    local_tail_ = published_ = *sq_tail_;
  }

  ~RawUring() {
    if (sqes_) munmap(sqes_, sqes_sz_);
    if (cq_ptr_ && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_sz_);
    if (sq_ptr_) munmap(sq_ptr_, sq_sz_);
    if (fd_ >= 0) close(fd_);
  }

  RawUring(const RawUring&) = delete;
  RawUring& operator=(const RawUring&) = delete;

  unsigned sq_entries() const { return sq_entries_; }

  io_uring_sqe* alloc_sqe() {
    if (local_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE) >= sq_entries_) return nullptr;
    io_uring_sqe* s = &sqes_[local_tail_ & sq_mask_];
    local_tail_++;
    std::memset(s, 0, sizeof(*s));
    return s;
  }

  int submit_and_wait(unsigned wait_nr) {
    if (local_tail_ != published_) {
      __atomic_store_n(sq_tail_, local_tail_, __ATOMIC_RELEASE);
      published_ = local_tail_;
    }
    for (;;) {
      unsigned to_submit = local_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
      if (!to_submit && !wait_nr) return 0;
      long r = syscall(__NR_io_uring_enter, fd_, to_submit, wait_nr,
                       wait_nr ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
      if (r >= 0) {
        if (static_cast<unsigned>(r) < to_submit && wait_nr == 0) continue;
        return static_cast<int>(r);
      }
      if (errno == EINTR) continue;
      if (errno == EAGAIN || errno == EBUSY) return 0;
      die("io_uring_enter failed: %s", strerror(errno));
    }
  }

  unsigned cq_ready() const { return __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE) - *cq_head_; }
  const io_uring_cqe& cqe(unsigned i) const { return cqes_[(*cq_head_ + i) & cq_mask_]; }
  void cq_advance(unsigned n) { __atomic_store_n(cq_head_, *cq_head_ + n, __ATOMIC_RELEASE); }

 private:
  int fd_ = -1;
  void *sq_ptr_ = nullptr, *cq_ptr_ = nullptr;
  size_t sq_sz_ = 0, cq_sz_ = 0, sqes_sz_ = 0;
  unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr;
  unsigned *cq_head_ = nullptr, *cq_tail_ = nullptr;
  unsigned sq_mask_ = 0, sq_entries_ = 0, cq_mask_ = 0;
  io_uring_sqe* sqes_ = nullptr;
  io_uring_cqe* cqes_ = nullptr;
  unsigned local_tail_ = 0, published_ = 0;
};

}  // namespace q4
