// PLE SSD I/O microbenchmark (O_DIRECT + raw Linux io_uring):
// Measures:
// - Decode burst latency: 16 random 512B O_DIRECT reads (1 token's 16 n-gram heads) and 64 reads (4 tokens)
// - Prefill throughput: QD=64 and QD=128 random 512B and 4096B O_DIRECT reads IOPS
#include <fcntl.h>
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static double now_s() {
  timespec ts{};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "./ple_iobench.tmp";
  const size_t file_sz = 256ULL * 1024 * 1024;  // 256 MiB scratch
  {
    int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) { perror("open write"); return 1; }
    std::vector<uint8_t> chunk(4 * 1024 * 1024, 0x5a);
    for (size_t off = 0; off < file_sz; off += chunk.size()) {
      if (write(fd, chunk.data(), chunk.size()) != (ssize_t)chunk.size()) { perror("write"); return 1; }
    }
    fsync(fd);
    close(fd);
  }

  int fd = open(path, O_RDONLY | O_DIRECT);
  if (fd < 0) { perror("open O_DIRECT"); unlink(path); return 1; }

  io_uring_params p{};
  int rfd = (int)syscall(__NR_io_uring_setup, 256, &p);
  if (rfd < 0) { perror("io_uring_setup"); unlink(path); return 1; }

  size_t sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  size_t cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
  if (p.features & IORING_FEAT_SINGLE_MMAP) sq_sz = cq_sz = sq_sz > cq_sz ? sq_sz : cq_sz;
  uint8_t* sq = (uint8_t*)mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
  uint8_t* cq = (p.features & IORING_FEAT_SINGLE_MMAP) ? sq :
                (uint8_t*)mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
  io_uring_sqe* sqes = (io_uring_sqe*)mmap(nullptr, p.sq_entries * sizeof(io_uring_sqe),
                                            PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
  unsigned* sq_tail = (unsigned*)(sq + p.sq_off.tail);
  unsigned sq_mask = *(unsigned*)(sq + p.sq_off.ring_mask);
  unsigned* sq_arr = (unsigned*)(sq + p.sq_off.array);
  for (unsigned i = 0; i < p.sq_entries; ++i) sq_arr[i] = i;
  unsigned* cq_head = (unsigned*)(cq + p.cq_off.head);
  unsigned* cq_tail = (unsigned*)(cq + p.cq_off.tail);
  unsigned cq_mask = *(unsigned*)(cq + p.cq_off.ring_mask);
  io_uring_cqe* cqes = (io_uring_cqe*)(cq + p.cq_off.cqes);

  void* buf = nullptr;
  if (posix_memalign(&buf, 4096, 256 * 4096) != 0) return 1;
  std::mt19937_64 rng(42);
  unsigned tail = *sq_tail;

  // 1. Decode burst latency: 16 and 64 random 512B reads
  for (int burst : {16, 64}) {
    const int trials = 200;
    double t0 = now_s();
    for (int it = 0; it < trials; ++it) {
      for (int i = 0; i < burst; ++i) {
        io_uring_sqe* s = &sqes[(tail++) & sq_mask];
        memset(s, 0, sizeof(*s));
        s->opcode = IORING_OP_READ;
        s->fd = fd;
        s->addr = (uint64_t)((uint8_t*)buf + i * 512);
        s->len = 512;
        s->off = (rng() % (file_sz / 512)) * 512;
      }
      __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
      if (syscall(__NR_io_uring_enter, rfd, burst, burst, IORING_ENTER_GETEVENTS, nullptr, 0) < 0) {
        perror("io_uring_enter"); return 1;
      }
      __atomic_store_n(cq_head, *cq_head + burst, __ATOMIC_RELEASE);
    }
    double dt = (now_s() - t0) / trials;
    printf("O_DIRECT burst=%d x 512B: %.3f ms/burst (%.1f kIOPS)\n", burst, dt * 1e3, burst / dt / 1e3);
  }

  // 2. Sustained QD=128 random 512B reads (prefill simulation)
  {
    const int total = 16384, qd = 128;
    int submitted = 0, completed = 0;
    double t0 = now_s();
    while (completed < total) {
      unsigned to_sub = 0;
      while (submitted < total && (submitted - completed) < qd) {
        int slot = submitted % qd;
        io_uring_sqe* s = &sqes[(tail++) & sq_mask];
        memset(s, 0, sizeof(*s));
        s->opcode = IORING_OP_READ;
        s->fd = fd;
        s->addr = (uint64_t)((uint8_t*)buf + slot * 512);
        s->len = 512;
        s->off = (rng() % (file_sz / 512)) * 512;
        s->user_data = slot;
        submitted++;
        to_sub++;
      }
      if (to_sub) __atomic_store_n(sq_tail, tail, __ATOMIC_RELEASE);
      syscall(__NR_io_uring_enter, rfd, to_sub, 1, IORING_ENTER_GETEVENTS, nullptr, 0);
      unsigned ready = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE) - *cq_head;
      for (unsigned i = 0; i < ready; ++i) {
        if (cqes[(*cq_head + i) & cq_mask].res != 512) {
          fprintf(stderr, "short read: %d\n", cqes[(*cq_head + i) & cq_mask].res);
          return 1;
        }
      }
      __atomic_store_n(cq_head, *cq_head + ready, __ATOMIC_RELEASE);
      completed += ready;
    }
    double dt = now_s() - t0;
    printf("O_DIRECT sustained QD=128 x 512B: %.1f kIOPS (%.2f MB/s, 8k-token prefill ~%.1f ms)\n",
           total / dt / 1e3, (total * 512.0) / dt / 1e6, (8192.0 * 16.0) / (total / dt) * 1e3);
  }

  unlink(path);
  close(fd);
  close(rfd);
  free(buf);
  return 0;
}
