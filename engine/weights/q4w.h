// Q4W v1 binary weight file format, ARMv8 CRC32C, and exact 8x64 BF16 tensor-core tiling.
#pragma once
#ifndef __CUDACC__
#include <arm_acle.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace q4 {

enum class Q4Fmt : uint32_t {
  kRawBF16 = 1,          // Contiguous BF16 elements
  kTiledBF16 = 2,        // 2D/3D [E, N, K] tiled per [N/8][K/64][2][32][8] bf16
  kTiledSwiGLU = 3,      // [E, 2*I, K] with gate/up interleaved (2m=gate, 2m+1=up) then 8x64 tiled
  kTiledSharedMix = 4,   // [2*S_I + E + 8, H]: [0..2*S_I) SwiGLU shared gate/up, [2*S_I..+E) router, [+0] sh_gate
  kRawI64 = 5,           // Contiguous int64_t elements
  kRawFP32 = 6,          // Contiguous float32 elements (e.g. [128,128] FP8 block scales)
  kTiledFP8 = 7,         // 2D/3D [E, N, K] e4m3 tiled per [N/8][K/128][2][32][16] uint8_t
  kTiledSwiGLUFP8 = 8,   // [E, 2*I, K] e4m3 with gate/up interleaved (2m=gate, 2m+1=up) then 8x128 tiled
};

struct alignas(4096) Q4WHeader {
  char magic[8];  // "Q4W1\0\0\0\0"
  uint32_t version;
  uint32_t num_entries;
  uint64_t table_offset;
  uint64_t data_offset;
  uint64_t total_file_bytes;

  // Model hyperparameters
  uint32_t vocab_size;
  uint32_t hidden_size;
  uint32_t num_layers;
  uint32_t hc_count;
  uint32_t hc_lowrank;
  uint32_t num_experts;
  uint32_t num_experts_per_tok;
  uint32_t moe_inter;
  uint32_t shared_inter;

  uint32_t q_heads;
  uint32_t kv_heads;
  uint32_t head_dim;
  uint32_t rotary_dim;
  float rope_theta;
  uint32_t mrope_sec[3];

  uint32_t idx_q_heads;
  uint32_t idx_kv_heads;
  uint32_t idx_head_dim;
  uint32_t idx_budget;
  uint32_t idx_compress;

  uint32_t lin_k_heads;
  uint32_t lin_v_heads;
  uint32_t lin_k_dim;
  uint32_t lin_v_dim;
  uint32_t lin_conv_k;

  int32_t ple_layer_idx;  // 0-indexed (1 for Qwen4-35B-A3B), -1 if none
  uint32_t ple_embed_dim;
  uint32_t ple_conv_k;
  uint32_t ngram_size;
  uint32_t heads_per_ngram;
  uint32_t ngram_vocab_base;
  uint32_t ngram_padded_rows;
  uint32_t split_ngram_parts;
  uint32_t eos_token_id;
  float rms_norm_eps;

  uint32_t has_mtp;
  uint32_t has_vision;
  uint32_t vision_depth;
  uint32_t vision_hidden;
  uint32_t vision_inter;
  uint32_t vision_heads;
  uint32_t vision_pos_embeds;
  uint32_t vision_merge_size;
  uint32_t image_token_id;
  uint32_t video_token_id;

  uint8_t layer_types[64];  // 0 = linear_attention, 1 = full_attention (QSA)
  uint32_t moe_is_fp8;      // 1 if routed MoE experts are block-[128,128] FP8 (e4m3fn)
  uint32_t ple_is_fp8;      // 1 if PLE n-gram table is FP8 (128 B/row + BF16 weight_scale)
  uint32_t tp_size;         // 0 or 1 = single GPU, 2 = twin GB10 TP=2
  uint32_t tp_rank;         // 0 .. tp_size - 1
  uint8_t reserved[3704];

  uint32_t eff_tp() const { return tp_size > 1 ? tp_size : 1u; }
};
static_assert(sizeof(Q4WHeader) == 4096, "Q4WHeader must be 4096 bytes");

struct Q4WTensorEntry {
  char name[64];
  uint32_t fmt;
  uint32_t ndim;
  uint64_t shape[4];
  uint64_t offset;
  uint64_t nbytes;
  uint32_t crc32c;
  uint32_t host_only;
};
static_assert(sizeof(Q4WTensorEntry) == 128, "Q4WTensorEntry must be 128 bytes");

#ifndef __CUDACC__
inline uint32_t crc32c_compute(const void* data, size_t len, uint32_t seed = 0) {
  uint32_t crc = ~seed;
  const auto* p = static_cast<const uint8_t*>(data);
  while (len >= 8) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    crc = __crc32cd(crc, v);
    p += 8;
    len -= 8;
  }
  while (len > 0) {
    crc = __crc32cb(crc, *p++);
    len--;
  }
  return ~crc;
}
#endif

// Tile row-major BF16 [N, K] -> [N/8][K/64][2 halves][32 lanes][8 uint16_t]
inline void bf16_tile_2d(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, size_t N, size_t K) {
  const size_t n8 = N / 8, k64 = K / 64;
  for (size_t i = 0; i < n8; ++i) {
    for (size_t j = 0; j < k64; ++j) {
      uint16_t* tile_dst = dst + (i * k64 + j) * 512;
      for (size_t g = 0; g < 8; ++g) {
        const uint16_t* row_src = src + (8 * i + g) * K + 64 * j;
        for (size_t t = 0; t < 4; ++t) {
          const size_t lane = 4 * g + t;
          std::memcpy(tile_dst + (0 * 32 + lane) * 8, row_src + 16 * t + 0, 16);
          std::memcpy(tile_dst + (1 * 32 + lane) * 8, row_src + 16 * t + 8, 16);
        }
      }
    }
  }
}

// Inverse of bf16_tile_2d: [N/8][K/64][2][32][8] -> row-major [N, K]
inline void bf16_untile_2d(uint16_t* __restrict__ dst, const uint16_t* __restrict__ src, size_t N, size_t K) {
  const size_t n8 = N / 8, k64 = K / 64;
  for (size_t i = 0; i < n8; ++i) {
    for (size_t j = 0; j < k64; ++j) {
      const uint16_t* tile_src = src + (i * k64 + j) * 512;
      for (size_t g = 0; g < 8; ++g) {
        uint16_t* row_dst = dst + (8 * i + g) * K + 64 * j;
        for (size_t t = 0; t < 4; ++t) {
          const size_t lane = 4 * g + t;
          std::memcpy(row_dst + 16 * t + 0, tile_src + (0 * 32 + lane) * 8, 16);
          std::memcpy(row_dst + 16 * t + 8, tile_src + (1 * 32 + lane) * 8, 16);
        }
      }
    }
  }
}

// Tile row-major FP8 e4m3 [N, K] -> [N/8][K/128][2 halves][32 lanes][16 uint8_t] (1024 B/tile)
inline void fp8_tile_2d(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t N, size_t K) {
  const size_t n8 = N / 8, k128 = K / 128;
  for (size_t i = 0; i < n8; ++i) {
    for (size_t j = 0; j < k128; ++j) {
      uint8_t* tile_dst = dst + (i * k128 + j) * 1024;
      for (size_t g = 0; g < 8; ++g) {
        const uint8_t* row_src = src + (8 * i + g) * K + 128 * j;
        for (size_t t = 0; t < 4; ++t) {
          const size_t lane = 4 * g + t;
          std::memcpy(tile_dst + (0 * 32 + lane) * 16, row_src + 32 * t + 0, 16);
          std::memcpy(tile_dst + (1 * 32 + lane) * 16, row_src + 32 * t + 16, 16);
        }
      }
    }
  }
}

// Inverse of fp8_tile_2d: [N/8][K/128][2][32][16] -> row-major [N, K]
inline void fp8_untile_2d(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t N, size_t K) {
  const size_t n8 = N / 8, k128 = K / 128;
  for (size_t i = 0; i < n8; ++i) {
    for (size_t j = 0; j < k128; ++j) {
      const uint8_t* tile_src = src + (i * k128 + j) * 1024;
      for (size_t g = 0; g < 8; ++g) {
        uint8_t* row_dst = dst + (8 * i + g) * K + 128 * j;
        for (size_t t = 0; t < 4; ++t) {
          const size_t lane = 4 * g + t;
          std::memcpy(row_dst + 32 * t + 0, tile_src + (0 * 32 + lane) * 16, 16);
          std::memcpy(row_dst + 32 * t + 16, tile_src + (1 * 32 + lane) * 16, 16);
        }
      }
    }
  }
}

}  // namespace q4
