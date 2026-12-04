# `qwenfront` <-> `qwengb10` Binary Socket Protocol

`qwenfront` (Rust HTTP/SSE front-end) and `qwengb10` (C++20/CUDA inference daemon) communicate over a persistent, multiplexed Unix-domain stream socket (default `/tmp/qwengb10.sock`). Defined identically in [protocol.h](../engine/common/protocol.h) and [protocol.rs](../frontend/src/protocol.rs).

---

## 1. Frame Envelope

Every message in either direction starts with an 8-byte little-endian header:

```c
struct FrameHdr {
  uint32_t size;      // Payload length in bytes (0 .. 256 MiB)
  uint16_t type;      // Frame opcode
  uint16_t reserved;  // 0
};
```

---

## 2. Handshake

1. **Client -> Engine (`kHello = 0x01`, 8 B):** `{ uint32_t version = 1; uint32_t reserved = 0; }`
2. **Engine -> Client (`kHelloEngine = 0x81`, `32 + name_len` B):**
   - `version` (`u32`), `max_context` (`u32`), `vocab_size` (`u32`), `eos_id` (`u32`)
   - `has_mtp` (`u32`), `has_vision` (`u32`), `vision_merge_size` (`u32`), `name_len` (`u32`)
   - `char name[name_len]` (UTF-8 model identifier exposed on `/v1/models`)

---

## 3. Request Submission, Streaming & Cancellation

- **`kSubmit = 0x02` (Client -> Engine):**
  - 68-byte fixed header (`SubmitFixed`): `req_id`, `seed`, `temperature`, `top_p`, `min_p`, `presence_penalty`, `repetition_penalty`, `top_k`, `max_new_tokens`, `mtp_drafts` (`0..3` or `0xffffffff` = engine default), `flags` (`bit 0 = allow_prefix_cache`), `n_stop_ids`, `n_prompt`, `n_images`, `n_patch_bf16`.
  - Variable arrays:
    - `uint32_t stop_ids[n_stop_ids]`
    - `uint32_t prompt[n_prompt]`
    - When `n_images > 0` (multimodal Vision request):
      - `int32_t grid_thw[n_images * 3]`
      - `uint8_t mm_token_types[align4(n_prompt)]` (`0` = text, `1` = `<|image_pad|>`)
      - `uint16_t patches_bf16[n_patch_bf16]` (`[total_patches, 1536]` pre-normalized BF16 patches)
- **`kTokens = 0x82` (Engine -> Client):** `{ uint64_t req_id; uint32_t n_ids; uint32_t ids[n_ids]; }` — emitted immediately as each token is verified/sampled.
- **`kDone = 0x83` (Engine -> Client, `64 + err_len` B):** Reports `reason` (`Stop=0`, `Length=1`, `Cancelled=2`, `Error=3`), `prompt_tokens`, `cached_tokens`, `completion_tokens`, `decode_steps`, `drafts_proposed`, `drafts_accepted`, `queue_us`, `prefill_us`, `decode_us`, and optional UTF-8 error text.
- **`kCancel = 0x03` (Client -> Engine, 8 B):** `{ uint64_t req_id; }` — sent automatically by `RequestStream::drop` in `qwenfront` if an HTTP SSE client disconnects mid-stream, halting GPU decode on the very next step.
- **`kResetCache = 0x04` (Client -> Engine, 0 B):** Clears saved prefix snapshots and resets recurrent/KV session state (`POST /v1/reset_cache`).
