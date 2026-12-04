# `Q4W1` Weight Format & `sm_121a` Tensor-Core Tiling

`qwengb10` serves the exact `bfloat16` bytes of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`) with **zero requantisation**. Offline conversion (`q4w_convert`) splits the 105.842 GiB HuggingFace safetensors checkpoint into two files:

1. **`.q4w` (`67.70 GiB` for BF16, `36.95 GiB` for `-FP8`):** All 40 decoder layers, 256-expert MoEs (`kTiledSwiGLU` / `kTiledBF16` in BF16, or `kTiledSwiGLUFP8` / `kTiledFP8` + `kRawFP32` `[128, 128]` scales in `-FP8`), 30 GatedDeltaNet blocks, 10 QSA blocks, 27-layer Vision ViT + PatchMerger, 1-layer MTP head, `lm_head`, and `embed_tokens`. Every entry carries a hardware ARMv8 CRC32C checksum verified at load time.
2. **`ple_ngram*.bin` (`38.148 GiB` BF16 `256 B/row`, or `19.074 GiB` FP8 `128 B/row`):** Concatenation of the 128 shards of `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`, served via `O_DIRECT` + `io_uring` + a 512 MiB 4-way set-associative hot-sector cache (or loaded into host RAM via `--ple-ram`).

`q4w_verify` independently un-tiles and un-fuses every tensor in `.q4w` + `ple_ngram*.bin` and compares all **1,466** (BF16) or **64,361** (`-FP8`) checkpoint tensors byte-for-byte against the original `.safetensors` shards (`0` bit differences permitted).

---

## 1. File Header & Directory (`engine/weights/q4w.h`)

- **Bytes `0..4095`:** `Q4WHeader` (`4096` B, magic `"Q4W1\0\0\0\0"`, version `1`), storing exact model hyperparameters, `layer_types[64]`, PLE prime-table parameters, Vision parameters, and table/data offsets.
- **Bytes `4096..data_offset`:** Contiguous array of `Q4WTensorEntry` (`128` B each, padded to a 4096-byte page boundary):
  - `char name[64]`
  - `uint32_t fmt` (`kRawBF16 = 1`, `kTiledBF16 = 2`, `kTiledSwiGLU = 3`, `kTiledSharedMix = 4`, `kRawI64 = 5`, `kRawFP32 = 6`, `kTiledFP8 = 7`, `kTiledSwiGLUFP8 = 8`)
  - `uint32_t ndim`, `uint64_t shape[4]`
  - `uint64_t offset` (4096-byte aligned in `.q4w`), `uint64_t nbytes`
  - `uint32_t crc32c`, `uint32_t host_only` (`1` for `embed_tokens` and `L1.ple.multipliers`, `0` for GPU-resident weights)

During both `q4w_convert` and `Q4Weights::load`, streaming 64 MiB chunks immediately call `posix_fadvise(..., POSIX_FADV_DONTNEED)` so Linux page cache never consumes GB10 unified LPDDR5X pages needed by `cudaMalloc`.

---

## 2. Permute-Free `8 × 64` `m16n8k16` BF16 Tiling (`kTiledBF16`)

On Blackwell `sm_121a`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` multiplies a `16 × 16` activation fragment `A` (`rows 0..15`, `K 0..15`) by a `16 × 8` weight fragment `B` (`N 0..7`, `K 0..15`). Within a 32-thread warp (`lane = 4*g + t`, `g in 0..7`, `t in 0..3`):

- A single `uint4` (`16` bytes = `8` BF16s) per lane covers **two** `k16` MMA steps (`k = 0..31`), and two `uint4`s (`32` bytes = `16` BF16s) cover **four** `k16` MMA steps (`k = 0..63`).
- Because inner-product summation over `K` is commutative, assigning lane `4*g + t` the contiguous activation slice `x[row, 64*j + 16*t .. +15]` (`2 × uint4` coalesced loads!) and offline-tiling weight row `8*i + g` identically:
  - `tile_dst[(0 * 32 + lane) * 8 .. +7] = W[8*i + g, 64*j + 16*t + 0 .. +7]`
  - `tile_dst[(1 * 32 + lane) * 8 .. +7] = W[8*i + g, 64*j + 16*t + 8 .. +15]`
  yields:
  1. **100% coalesced 512-byte warp global loads** (`32 lanes × 16 B = 512 B` per `uint4` transaction), achieving **234.35 GB/s** on `lm_head` (**99.6%** of GB10's 235.21 GB/s `cudaMalloc` streaming ceiling).
  2. **Zero shared-memory shuffles or register permutations** in `k_gemv_tiled` (`rows <= 16`) AND **shared-layout reuse** in the 3-stage `cp.async` `64 × 64 × 64` `k_gemm_tiled` (`rows > 16`).
- **Block-`[128, 128]` FP8 Tiling (`kTiledFP8` / `kTiledSwiGLUFP8`):** For `Qwen/Qwen4-35B-A3B-FP8`, each `8 × 128` `e4m3fn` tile (`1,024` bytes) packs two 512-byte warp `uint4` loads (`16` FP8 elements/lane × `2` = `32` elements/lane = `128` `K` columns = **one exact `[128, 128]` scale block**), feeding `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` directly without permutes.

---

## 3. Lossless Sibling Projection Fusions & `TP = 2` Slicing

To minimize kernel launch overhead and read each input activation vector once per sublayer:

| Sublayer | Original Checkpoint Tensors | Fused `.q4w` Tensor | Shape (`[N, K]`) |
|---|---|---|---|
| **GatedDeltaNet** | `in_proj_qkv` (`8192`), `in_proj_z` (`4096`), `in_proj_b` (`32`), `in_proj_a` (`32`) | `L{i}.lin.in_all` | `[12352, 2048]` (`kTiledBF16`) |
| **QSA Attention** | `q_proj` (`8192`), `k_proj` (`512`), `v_proj` (`512`), `index_qk_proj` (`640`) | `L{i}.qsa.in_all` | `[9856, 2048]` (`kTiledBF16`) |
| **PLE Gating** | `ple.key_proj` (`8192`), `ple.value_proj` (`2048`) | `L1.ple.kv_proj` | `[10240, 2048]` (`kTiledBF16`) |
| **MoE Shared + Router** | Interleaved `shared_expert.{gate,up}_proj` (`1024`), `gate` (`256`), `shared_expert_gate` (`1`, padded to `8`) | `L{i}.moe.shared_and_router` | `[1288, 2048]` (`kTiledSharedMix`) |
| **MoE Routed Gate/Up** | Per-expert interleaved `gate_up_proj` (`[256, 1024, 2048]`) | `L{i}.moe.exp_gate_up` | `[256, 1024, 2048]` (`kTiledSwiGLU`) |
| **MoE Routed Down** | Per-expert tiled `down_proj` (`[256, 2048, 512]`) | `L{i}.moe.exp_down` | `[256, 2048, 512]` (`kTiledBF16`) |

Interleaving `gate` (`2*m`) and `up` (`2*m + 1`) rows inside each 8-row `m16n8k16` / `m16n8k32` output tile puts `(acc[0], acc[1])` = `(gate, up)` in the **same thread**, so `silu(gate) * up` fuses directly in registers in the MMA epilogue (`GemvMode::kSwiGLU` / `kSharedMix`) with half the global memory writes.

### Twin-GB10 (`--tp-size 2 --tp-rank 0|1`) Exact Slicing

When `tp_size == 2`, `q4w_convert` slices `lm_head` (`[124160, 2048]`), `GatedDeltaNet` (`in_all [6176, 2048]`, `conv1d [4096, 1, 4]`, `dt_bias [16]`, `A_log [16]`, `out_proj [2048, 2048]`), `QSA` (`in_all [5248, 2048]` with replicated 640-row indexer, `o_proj [2048, 2048]`), `MoE` (`MI_loc = 256, SI_loc = 256`, preserving exact `[128, 128]` FP8 scale blocks), and `PLE` (`8` heads/rank), verified across both ranks via `q4w_verify --q4w-r1 --ple-r1`.
