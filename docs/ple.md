# Per-Layer N-Gram Embedding (`PLE`) Store (`O_DIRECT` + `io_uring`)

`Qwen/Qwen4-35B-A3B` places a **38.148 GiB** (`160,003,584 × 128` BF16) n-gram embedding table at 0-indexed `layer_idx = 1` (`ple_layer_ids = [2]`). Keeping those 38.15 GiB off LPDDR5X is what allows all 67.69 GiB of compute weights to stay 100% resident in `cudaMalloc` on a single 121.6 GiB GB10 while leaving ~48 GiB free for 1M-token KV and recurrent states.

---

## 1. Exact Multi-Head Prime Hashing & EOS Segment Reset

Given token history `hist = [prev_2, prev_1, tok_0, ..., tok_{S-1}]` (initialized at sequence start with `prev_2 = prev_1 = eos_token_id = 248044`, `<|endoftext|>`):

- Notice that `text_config.eos_token_id` (`248044`, `<|endoftext|>`) resets n-gram context across packed document boundaries, whereas chat turn delimiters (`<|im_end|> = 248046`) do **not** reset PLE context.
- For token `t0 = hist[p]` with immediate predecessors `t_prev1 = hist[p-1]` and `t_prev2 = hist[p-2]`:
  - `s0 = t0`
  - `s1 = (t_prev1 == eos) ? eos : t_prev1`
  - `s2 = (t_prev1 == eos || t_prev2 == eos) ? eos : t_prev2`
- Using `layer_multipliers = [m0, m1, m2]` (`int64` XOR-multiply mix):
  - Bigram mix (heads `0..7`): `mix2 = uint64(s0 * m0) ^ uint64(s1 * m1)`
  - Trigram mix (heads `8..15`): `mix3 = mix2 ^ uint64(s2 * m2)`
- Head `h in 0..15` has prime modulus `P_h = nth_prime_after(9_999_999, h + 1)` and cumulative row offset `O_h = sum_{j < h} P_j`:
  - `row_id[h] = O_h + ((h < 8 ? mix2 : mix3) % P_h)`
- Each row is `128 × BF16 = 256` bytes; concatenating all 16 heads yields `ple_emb` of dimension `16 × 128 = 2048` BF16 (`4,096` bytes/token).

---

## 2. `O_DIRECT` + Raw Syscall `io_uring` + 4-Way Sector Cache (`engine/ple/`)

1. **Zero Page-Cache Pollution:** `ple_ngram.bin` is opened with `O_RDONLY | O_DIRECT`. On GB10 unified memory, `cudaMalloc` cannot evict reclaimable OS page cache fast enough under allocation bursts; `O_DIRECT` guarantees zero page-cache footprint regardless of how many million tokens are served.
2. **512-Byte Sector Geometry & FP8 (`128 B/row`) + `--ple-ram` Support:**
   - In BF16 (`ple_is_fp8 = 0`), two consecutive 256-byte PLE rows (`2k`, `2k+1`) occupy one 512-byte `O_DIRECT` logical sector (`sector = row_id >> 1`).
   - In `Qwen4-35B-A3B-FP8` (`ple_is_fp8 = 1`), four consecutive 128-byte `e4m3fn` PLE rows occupy one 512-byte sector (`sector = row_id >> 2`), unpacked to BF16 via a precomputed 256-entry RNE lookup table `bf16(float(e4m3) * float(weight_scale_bf16))`. Because the entire FP8 PLE table is `19.074 GiB` alongside `36.95 GiB` of `.q4w` weights, `--ple-ram` (`QWEN_PLE_RAM=1`) can also hold all 160M rows in host RAM (`POSIX_FADV_DONTNEED` on load) with zero SSD I/O.
3. **Page-Isolated Bounce Slots (`4096 B` stride):** External USB4 NVMe enclosures on ARM64 (`aarch64`) go through IOMMU page-granule bounce mapping (`4096` B). Giving each of the `QD = 128` in-flight `io_uring` read slots its own dedicated `4096`-byte page (`io_buf_ + slot * 4096`, 1 MiB total) prevents sub-page IOMMU bounce writebacks from clobbering sibling in-flight reads.
4. **4-Way Set-Associative Hot-Sector Cache (512 MiB default):** Indexed by multiplicative Fibonacci hash `(sector * 0x9E3779B97F4A7C15 >> 16) & (num_sets - 1)` with per-set round-robin replacement (`1,048,576` cached 512B sectors = `2,097,152` hot PLE rows). Repeated n-grams in code, JSON schemas, system prompts, and multi-turn conversations hit directly in RAM in nanoseconds.
5. **Intra-Chunk Sector Deduplication & Double-Buffered Prefetch:**
   - Placed on the internal PCIe NVMe (`~/.cache/qwengb10/ple_ngram.bin`), uncached `QD=128` 512B reads sustain **709.1 kIOPS** (`363.05 MB/s`, `8.6×` faster than an external USB4 SSD at `82.7 kIOPS`), and an uncached 16-read decode burst completes in **`0.107 ms`** (`2.6×` faster than USB4's `0.275 ms`).
   - During prefill (`chunk_size = 2048` -> `32,768` row lookups), `PLEStore::execute_gather` sorts and deduplicates cache misses by 512B sector before submitting at `QD = 128`.
   - `QwenEngine` double-buffers `h_ple_stage_[0..1]`: while the GPU executes Layers `0..39` of chunk `c`, the background `PLEStore` worker thread gathers chunk `c + 1`'s PLE rows concurrently.
   - During decode/verify (`R = 1..4` tokens = `<= 64` rows, many hitting cache), `PLEStore::start_async` overlaps with host->device token/position setup and finishes in **`0.107–0.219 ms`** (< 0.4% of the `34–57 ms` 40-layer step).
6. **Twin-GB10 (`TP = 2`) 8-Head Sharding:** Under `--tp-size 2`, Rank 0 stores heads `0..7` (`80,000,960` rows: `19.074 GiB` BF16 / `9.537 GiB` FP8) and Rank 1 stores heads `8..15` (`80,002,624` rows: `19.074 GiB` BF16 / `9.537 GiB` FP8). Both variants fit completely in host RAM (`--ple-ram`) on each GB10 and reconstruct the full `[rows, 2048]` `d_ple_emb_` tensor at Layer 1 via `tp2_allgather_rows_bf16` inside the captured CUDA graph.

---

## 3. GPU Gating & Dilated Causal Conv1d (`engine/kernels/norm_hc_ple.cu`)

Once `ple_emb` (`[rows, 2048]` BF16) is copied into `d_ple_emb_`:
1. `launch_tiled_linear` computes `[key_proj(8192), value_proj(2048)] = [rows, 10240]` in one `m16n8k16` launch.
2. `k_ple_gate_and_norm_conv` (one CTA per `(row, branch b in 0..3)`) fuses:
   - Group `(1+w)` RMSNorm on `key` (`norm_key`) and current HyperConnection branch `hc_in` (`norm_query`)
   - Dot-product gate `g = dot(k_norm, q_norm) / sqrt(2048)`, signed square-root `sqrt(max(|g|, 1e-6)) * sign(g)`, and `sigmoid`
   - `gv = sigmoid(gate) * value` and `gv_norm = rms_norm_1p(gv, norm_conv)`
3. `k_ple_dilated_conv_add` applies the depthwise causal **dilation-3, kernel-4** convolution (`state_len = 9` positions `[t-9, t-6, t-3, t]`), `SiLU`, and residual injection `hc_inout += gv + silu(conv(gv_norm))`, saving per-row `state_9` snapshots during MTP verification so partial draft rejection rolls back in `O(1)` without recomputation.
