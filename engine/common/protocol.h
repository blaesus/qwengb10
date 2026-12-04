// Binary Unix-domain socket framing protocol between `qwenfront` (Rust) and `qwengb10` (C++/CUDA).
// Little-endian 8-byte frame header `{uint32_t size; uint16_t type; uint16_t reserved}` followed by `size` payload bytes.
#pragma once
#include <cstdint>

namespace q4::proto {

constexpr uint32_t kVersion = 1;
constexpr const char* kDefaultSocket = "/tmp/qwengb10.sock";
constexpr uint32_t kMaxFrameBytes = 256U << 20;  // Supports large multi-image patch payloads + 1M token prompts

// Client -> Engine frame types
constexpr uint16_t kHello = 0x01;
constexpr uint16_t kSubmit = 0x02;
constexpr uint16_t kCancel = 0x03;
constexpr uint16_t kResetCache = 0x04;

// Engine -> Client frame types
constexpr uint16_t kHelloEngine = 0x81;
constexpr uint16_t kTokens = 0x82;
constexpr uint16_t kDone = 0x83;

// Submit flags
constexpr uint32_t kFlagPrefixCache = 1U << 0;

// Done reasons
enum class DoneReason : uint32_t {
  kStop = 0,
  kLength = 1,
  kCancelled = 2,
  kError = 3,
};

#pragma pack(push, 1)
struct FrameHdr {
  uint32_t size;
  uint16_t type;
  uint16_t reserved;
};
static_assert(sizeof(FrameHdr) == 8, "FrameHdr size");

struct HelloReq {
  uint32_t version;
  uint32_t reserved;
};

struct HelloEngineFixed {
  uint32_t version;
  uint32_t max_context;
  uint32_t vocab_size;
  uint32_t eos_id;
  uint32_t has_mtp;
  uint32_t has_vision;
  uint32_t vision_merge_size;
  uint32_t name_len;
  // Followed by char name[name_len]
};
static_assert(sizeof(HelloEngineFixed) == 32, "HelloEngineFixed size");

struct SubmitFixed {
  uint64_t req_id;
  uint64_t seed;
  float temperature;
  float top_p;
  float min_p;
  float presence_penalty;
  float repetition_penalty;
  uint32_t top_k;
  uint32_t max_new_tokens;
  uint32_t mtp_drafts;     // 0..3, or 0xffffffffu to use engine default
  uint32_t flags;          // kFlagPrefixCache
  uint32_t n_stop_ids;
  uint32_t n_prompt;
  uint32_t n_images;       // number of (T, H, W) triples
  uint32_t n_patch_bf16;   // number of uint16_t elements in patches_bf16
  // Followed by:
  //   int32_t stop_ids[n_stop_ids]
  //   int32_t prompt[n_prompt]
  //   if n_images > 0:
  //     int32_t grid_thw[n_images * 3]
  //     uint8_t mm_token_types[align4(n_prompt)]
  //     uint16_t patches_bf16[n_patch_bf16]
};
static_assert(sizeof(SubmitFixed) == 68, "SubmitFixed size");

struct CancelReq {
  uint64_t req_id;
};

struct TokensFixed {
  uint64_t req_id;
  uint32_t n_ids;
  // Followed by int32_t ids[n_ids]
};
static_assert(sizeof(TokensFixed) == 12, "TokensFixed size");

struct DoneFixed {
  uint64_t req_id;
  uint32_t reason;
  uint32_t prompt_tokens;
  uint32_t cached_tokens;
  uint32_t completion_tokens;
  uint32_t decode_steps;
  uint32_t drafts_proposed;
  uint32_t drafts_accepted;
  uint64_t queue_us;
  uint64_t prefill_us;
  uint64_t decode_us;
  uint32_t err_len;
  // Followed by char err[err_len]
};
static_assert(sizeof(DoneFixed) == 64, "DoneFixed size");
#pragma pack(pop)

}  // namespace q4::proto
