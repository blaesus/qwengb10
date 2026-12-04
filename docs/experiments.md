# Experiments, Microbenchmarks & Verification Log

All measurements recorded on a single NVIDIA GB10 (48 SMs `sm_121a`, 121.63 GiB unified LPDDR5X, CUDA 13.0 `V13.0.88`, Linux `aarch64`) against [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`).

---

## E1. GB10 Unified Memory & Tensor-Core Microbenchmarks ([gb10_bench.cu](../micro/gb10_bench.cu))

We benchmarked raw LPDDR5X bandwidth (`cudaMalloc` vs `cudaHostAlloc` mapped), `sm_121a` `m16n8k16` BF16 MMA throughput, and our `8×64` permute-free `kTiledBF16` GEMV kernel on the `lm_head` shape (`[248320, 2048]` BF16 = `1.0171 GB`):

| Benchmark | Result | Efficiency |
|---|---:|---:|
| `cudaMalloc` 128-bit streaming read (`512 MiB`) | **235.21 GB/s** | 100.0% (baseline) |
| `cudaHostAlloc(cudaHostAllocMapped)` streaming read (`512 MiB`) | **204.78 GB/s** | 87.1% |
| `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` peak | **123.63 TFLOPS** | — |
| `k_gemv_tiled` on `lm_head [248320, 2048]` (`R = 1` row) | **234.35 GB/s** (`4.34 ms`) | **99.6%** |
| `k_gemv_tiled` on `lm_head [248320, 2048]` (`R = 2` verify rows) | **233.22 GB/s** (`4.36 ms`) | **99.2%** |
| `k_gemv_tiled` on `lm_head [248320, 2048]` (`R = 4` verify rows) | **231.19 GB/s** (`4.40 ms`) | **98.3%** |
| `k_gemv_tiled` on `lm_head [248320, 2048]` (`R = 8` verify rows) | **229.07 GB/s** (`4.44 ms`) | **97.4%** |

**Takeaway:** Placing all GPU compute weights in `cudaMalloc` (not host-mapped memory) gains `+14.9%` read bandwidth (`235.2` vs `204.8 GB/s`), and mapping `R = 2..4` MTP speculative verification rows onto the `m16` MMA axis verifies up to 4 tokens at **98.3–99.2%** of single-token streaming bandwidth.

---

## E2. External USB4 SSD vs Internal PCIe NVMe for the 38.15 GiB PLE Table ([ple_iobench.cpp](../micro/ple_iobench.cpp))

`Qwen4-35B-A3B` stores `160,003,584 × 128` BF16 Per-Layer N-Gram Embeddings (`38.148 GiB`, `256 B/row`) at `layer_idx = 1`. Every token performs 16 prime-hashed row lookups (`16 × 512 B` `O_DIRECT` sector reads on cold misses). We benchmarked raw `O_DIRECT` + `io_uring` 512-byte random reads on an external USB4 SSD enclosure vs the internal PCIe NVMe SSD:

| Workload (`O_DIRECT` + `io_uring`, 512B sectors) | External USB4 SSD | Internal PCIe NVMe | Speedup |
|---|---:|---:|---:|
| `16 × 512B` burst (1 cold decode token) | `0.275 ms` (`58.2 kIOPS`) | **`0.107 ms`** (`149.6 kIOPS`) | **2.57×** |
| `64 × 512B` burst (4 cold MTP verify tokens) | `1.123 ms` (`57.0 kIOPS`) | **`0.219 ms`** (`292.5 kIOPS`) | **5.13×** |
| Sustained `QD = 128` (cold 2048-tok prefill chunk) | `82.7 kIOPS` (`42.3 MB/s`) | **`709.1 kIOPS`** (`363.1 MB/s`) | **8.57×** |

**Bugs found & resolved during PLE storage bring-up:**
1. **`uring.h` CQ ring mask bug:** `cq_mask_` initially read `p.sq_off.ring_mask` (`255`) instead of `p.cq_off.ring_mask` (`511`), causing CQE #256 in `ple_test` (`32,768` sector reads) to wrap prematurely to `cqes_[0]`. Fixed in [uring.h](../engine/ple/uring.h#L48).
2. **ARM64 IOMMU 4 KiB bounce-page isolation:** On `aarch64` USB4 controllers, sub-page `O_DIRECT` buffers sharing a `4096 B` physical page can collide under concurrent DMA bounce writeback. Striding `io_buf_` at `4096 B` per `QD` slot (`256 × 4 KiB = 1 MiB`) in [ple_store.cpp](../engine/ple/ple_store.cpp) eliminated any sub-page aliasing. Verified bit-exact in `ple_test` (`2,048` tokens, full == incremental == `pread`).

---

## E3. Checkpoint Conversion & Byte-Exact Un-Tiling ([convert.cpp](../engine/weights/convert.cpp), [verify.cpp](../engine/weights/verify.cpp))

- `q4w_convert` converted all 33 safetensors shards (`105.842 GiB`, `1,466` tensors) into `qwen4.q4w` (`67.696 GiB`, `1,089` tiled/fused entries, `188.59 s`) and `ple_ngram.bin` (`38.148 GiB`) while dropping Linux page cache (`POSIX_FADV_DONTNEED`) every 64 MiB.
- `q4w_verify` verified hardware ARMv8 CRC32C on all `1,089` `.q4w` entries, un-tiled/un-fused every tensor back to canonical safetensors layout, and verified `ngram_heads_vocab_sizes` + `ngram_heads_offsets` against `nth_prime_after_u64`:
  - **`PASSED: un-tiled and verified 1466/1466 checkpoint tensors (105.842 GiB, 0 bad bytes) in 257.29 s`**

---

## E4. Full 40-Layer + MTP Golden Verification ([golden_verify.cpp](../engine/model/golden_verify.cpp))

Against the PyTorch FP32/BF16 reference (`ref/qwen4_ref.py`, `allow_tf32 = False`, `seq_len = 43` multimodal/chat prompt):

| Checkpoint / Invariant Check | Result |
|---|---|
| Layer 0 (`GatedDeltaNet` + `MoE` + `HC`) | `hc rel_L2 = 5.1557e-03`, router top-8 = `342/344` (`99.4%`) |
| Layer 1 (`PLE` + `GatedDeltaNet` + `MoE`) | `hc rel_L2 = 1.0935e-02`, router top-8 = `337/344` (`98.0%`) |
| Layer 2 (`GatedDeltaNet` + `MoE`) | `hc rel_L2 = 1.7550e-02`, router top-8 = `341/344` (`99.1%`) |
| Layer 3 (`QSA` + `Block-4 Indexer` + `MoE`) | `hc rel_L2 = 2.2607e-02`, router = `97.4%`, `qsa_topk = 100.0%` |
| Layer 19 (`QSA` mid-network) | `hc rel_L2 = 5.8817e-02`, router = `94.5%`, `qsa_topk = 100.0%` |
| Layer 39 (`QSA` final layer) | `hc rel_L2 = 1.9107e-01`, router = `90.7%`, `qsa_topk = 100.0%` |
| Final `lm_head` logits (`248,320` vocab, 16 tail positions) | `rel_L2 = 1.8128e-01`, **greedy argmax = `16/16` (`100%`)** |
| Native `MTP` head logits | `rel_L2 = 1.8742e-01`, argmax = `13/16` |
| 27-layer Vision ViT + PatchMerger (`2` images) | `rel_L2 = 8.9071e-03` (after fixing double-BF16 bias rounding in `k_raw_linear_bf16`) |
| Greedy `MTP` invariance (`k = 0, 1, 2, 3`, 24 tokens) | **100% `BIT-EXACT`** (`refhash = 0xf453b4a5051dc78b` for all `k`) |
| Eager vs 11-graph CUDA Graph execution | **100% `BIT-EXACT`** (`refhash = 0xf453b4a5051dc78b`) |
| Prefix snapshot save -> clobber -> restore (`51/57` cached) | **100% `BIT-EXACT`** |
| Chunked prefill (`chunk_size = 7` across PLE/DeltaNet/QSA tails) | **`24/24` tokens identical** |
| `qwenfront enccheck` (`Qwen4Tokenizer` + `Qwen4ChatEncoder` + parser) | **`720/720` cases bit-exact in `10.32 ms`** |

---

## E5. Kernel Optimizations & Deterministic Zero-Atomic MoE

1. **Zero-Atomic Deterministic MoE Combine ([moe.cu](../engine/kernels/moe.cu)):**
   - Initially, `k_moe_decode_down` accumulated routed experts into `out` via `atomicAdd`. When `R = 2..4` MTP verify rows deduplicated shared active experts in `k_moe_group_decode`, CTA scheduling order differed slightly from `R = 1`, occasionally perturbing borderline BF16 roundings many steps later.
   - Writing each `(row, k_slot)` output into `exp_down_out[(r * 8 + k_slot) * H]` and summing `shared_expert + sum_{k=0..7} w[r,k] * exp[r,k]` in fixed order `0..7` with `uint4` loads removed all atomics and made `k = 0, 1, 2, 3` **100% bit-exact** over arbitrary sequence lengths.
2. **CTA Grid Discipline ([qsa_attn.cu](../engine/kernels/qsa_attn.cu), [moe.cu](../engine/kernels/moe.cu), [sampler.cu](../engine/kernels/sampler.cu)):**
   - Capped `k_qsa_score_blocks` at `64` CTAs/row with instant return when `comp_groups <= 512` (`seq_len <= 2051`), avoiding `16,384` empty CTAs per QSA layer in CUDA graphs (`max_blocks = 16,384` for `65,536` context).
   - Capped `k_moe_prefill_{gate_up,down}` `gridDim.y` to `4` with strided chunk loops instead of launching `(256 experts × M/16)` mostly-inactive CTAs.
   - Vectorized `k_greedy_argmax` across `248,320` BF16 logits (`uint4` loads, `1,024` threads).
3. **Mid-Draft Stop & `max_new_tokens` Rollback ([engine.cpp](../engine/model/engine.cpp)):**
   - When an accepted draft `d < acc` hits an EOS/stop token or `max_new_tokens`, `QwenEngine` rolls recurrent/KV state back to `d + 1`, advances `MTP` KV through the emitted drafts, and saves the turn-end prefix snapshot so subsequent multi-turn requests hit the prefix cache cleanly.

---

## E6. End-to-End Benchmarks (`./serve.sh` + [bench.py](../bench/bench.py))

Measured through the full HTTP/SSE stack (`qwenfront` -> Unix socket -> `qwengb10`, greedy `T = 0`, `128` max completion tokens):

### 1. Single-Stream Decode & Native MTP Speculative Decoding (`k = 0..3`)

At `k = 0` (`R = 1`), reading `6.761 GB` of active weights at GB10's `235.21 GB/s` ceiling sets a **28.75 ms** theoretical hardware byte floor (**34.78 tok/s**). `qwengb10` runs the full 40-layer hybrid step (~400 graph nodes) in **34.03 ms** (**29.38 tok/s**, **84.5%** of raw streaming memory bandwidth, `1.18×` the byte floor):

| Workload | `k = 0` (no draft) | `k = 1` (`R = 2`) | `k = 2` (`R = 3`, default) | `k = 3` (`R = 4`) | Greedy Equivalence |
|---|---|---|---|---|---|
| **Prose** | `29.36 tok/s` (`34.06 ms`) | **`38.27 tok/s`** (`46.09 ms`, `1.76 tok/step`, `acc=77.8%`) | `38.24 tok/s` (`57.26 ms`, `2.19 tok/step`, `acc=59.5%`) | `35.60 tok/s` (`67.31 ms`, `2.40 tok/step`, `acc=47.5%`) | **EXACT** (`k=0..3`) |
| **C++20 Code** | `29.38 tok/s` (`34.03 ms`) | **`41.23 tok/s`** (`45.98 ms`, `1.90 tok/step`, `acc=89.6%`) | `39.91 tok/s` (`56.82 ms`, `2.27 tok/step`, `acc=64.9%`)* | `37.18 tok/s` (`66.99 ms`, `2.49 tok/step`, `acc=50.7%`) | **EXACT** (`k=0..3`) |
| **JSON** | `29.33 tok/s` (`34.09 ms`) | `40.55 tok/s` (`46.75 ms`, `1.90 tok/step`, `acc=89.6%`) | **`42.99 tok/s`** (`57.93 ms`, `2.49 tok/step`, `acc=74.5%`) | `38.99 tok/s` (`69.30 ms`, `2.70 tok/step`, `acc=57.4%`) | **EXACT** (`k=0..3`) |
| **Agentic (`<tool_call>`)** | `29.13 tok/s` (`34.32 ms`) | `40.30 tok/s` (`47.91 ms`, `1.93 tok/step`, `acc=96.6%`) | **`42.70 tok/s`** (`59.61 ms`, `2.55 tok/step`, `acc=79.5%`) | `36.07 tok/s` (`70.56 ms`, `2.55 tok/step`, `acc=53.0%`) | **EXACT** (`k=0..3`) |

*\*On the 54-token C++ ring-buffer prompt in `qwengb10 bench`, `k = 2` reaches **`43.72 tok/s`** (`acc = 75.5%`).*

### 2. Cold Prefill Sweep (`chunk_size = 2048`, double-buffered NVMe PLE prefetch)

| Prompt Tokens | Cold Prefill Time | Throughput |
|---:|---:|---:|
| `1,473` | `623.7 ms` | **2,361.7 tok/s** |
| `5,973` | `2,804.6 ms` | **2,129.7 tok/s** |
| `11,913` | `5,787.1 ms` | **2,058.5 tok/s** |
| `23,793` | `12,150.8 ms` | **1,958.1 tok/s** |

### 3. Multi-Turn Prefix Snapshot Reuse & Multimodal Vision QA (BF16)

- **Prefix Snapshot Reuse (`6,018` prompt tokens, `5,997` cached):** Cold TTFT `3,013.8 ms` -> Cached TTFT **`168.3 ms`** (**17.9× speedup**).
- **Multimodal Vision ViT + 3D Interleaved MRoPE (`256×256` split red/blue PNG, `112` prompt tokens):** Vision TTFT **`276.8 ms`**, greedy output: `"The left half of the image is red and the right half is blue."`

---

## E7. Official `Qwen/Qwen4-35B-A3B-FP8` Mode (`m16n8k32.e4m3` + FP8 PLE)

`Qwen/Qwen4-35B-A3B-FP8` (`4d35041fcd017a5608bd83bb65388757919d029c`, `56.025 GiB`, `64,361` tensors) quantizes only the 41 × 256 routed MoE experts (`F8_E4M3` + `[128, 128]` `F32` `weight_scale_inv`) and the 160M-row PLE table (`F8_E4M3` + `BF16` `weight_scale` = `19.074 GiB`), keeping all 809 dense/attention/router/head modules in `BF16`:

- **Byte-Exact Un-Tiling (`q4w_verify`):** `PASSED: un-tiled and verified 64361/64361 checkpoint tensors (56.025 GiB, 0 bad bytes) in 115.55 s` (`qwen4_fp8.q4w` = `36.953 GiB`: `36.01 GiB` GPU + `0.95 GiB` host).
- **40-Layer Golden & Invariance (`golden_verify`):**
  - `Layer 0`: `hc rel_L2 = 8.0653e-03`, router = `342/344` (`99.4%`)
  - `Layer 1 (FP8 PLE)`: `hc rel_L2 = 1.0716e-02`, router = `341/344` (`99.1%`)
  - `Layer 3 (QSA)`: `hc rel_L2 = 2.4574e-02`, router = `97.7%`, `qsa_topk = 100.0%`
  - `Layer 39 (QSA)`: `hc rel_L2 = 1.5927e-01`, `qsa_topk = 100.0%`
  - Final `lm_head` logits: `rel_L2 = 2.4001e-01`, **greedy argmax = `16/16` (`100%`)**
  - `MTP k = 0..3`, CUDA Graph = Eager, Prefix Snapshot, and `chunk_size = 7` prefill (`24/24` tokens): **ALL PASSED (`refhash = 0xf453b4a5051dc78b` — identical 24 greedy tokens to BF16!)**.
- **Measured End-to-End Performance (`./serve.sh` + [bench.py](../bench/bench.py), `--ple-ram`):**
  - **Decode (`k = 0`):** **`34.54 tok/s`** (`28.95 ms/step` vs `24.53 ms` byte floor = **84.7%** streaming efficiency; short TTFT **`93.7–105.9 ms`**).
  - **Lossless MTP (`k = 2`):**
    - **Prose:** **`50.70 tok/s`** (`47.26 ms/step`, `2.40 tok/step`, `acc = 69.8%`) — `EXACT`
    - **C++20 Code:** **`51.37 tok/s`** (`46.65 ms/step`, `2.40 tok/step`; **`54.19 tok/s`** on 54-tok C++ in `qwengb10 bench`) — `EXACT`
    - **JSON:** **`52.19 tok/s`** (`47.72 ms/step`, `2.49 tok/step`, `acc = 74.5%`) — `EXACT`
    - **Agentic (`<tool_call>`):** **`52.71 tok/s`** (`48.29 ms/step`, `2.55 tok/step`, `acc = 79.5%`) — `EXACT`
  - **Cold Prefill:** `1,473` toks: **`2,975.1 tok/s`** (`495.1 ms`); `5,973` toks: **`2,458.9 tok/s`**; `11,913` toks: **`2,346.2 tok/s`**; `23,793` toks: **`2,215.2 tok/s`**.
  - **Multi-Turn Prefix Snapshot (`6,018` toks, `5,997` cached):** `2,611.1 ms` cold -> **`133.9 ms`** cached (**19.5× speedup**).
  - **Multimodal Vision ViT (`256×256` PNG):** **`200.3 ms` TTFT**.

---

## E8. Twin-GB10 (`TP = 2`) over 200G Dual-Domain ConnectX-7 RoCE v2

We connected two NVIDIA GB10 systems directly via a 200G ConnectX-7 cable (`2 × PCIe Gen5 x4` RoCE v2 domains, `MTU = 4096`) and evaluated both `Qwen/Qwen4-35B-A3B` (native BF16) and `Qwen/Qwen4-35B-A3B-FP8` (native block-`[128, 128]` FP8) with `--ple-ram` enabled on both ranks (`54.20 GiB`/box total for BF16, `29.30 GiB`/box total for FP8 — zero SSD I/O at runtime).

### 1. ConnectX-7 CUDA-Graph Collective Microbenchmarks ([tp2_bench.cu](../engine/comm/tp2_bench.cu))

| Collective (`CUDA Graph` replay, `cuMemCreate` `HOST_NUMA`) | Latency / Op | Per-Direction Bandwidth |
|---|---:|---:|
| `tp2_allreduce_bf16` `4 KiB` (`1 × 2048` decode sublayer, dual-domain split) | **`6.51 µs`** | `0.63 GB/s` |
| `tp2_allreduce_bf16` `4 KiB` (`1 × 2048`, single-domain `split_from = 16 KiB` test) | `7.06 µs` | `0.58 GB/s` |
| `tp2_allreduce_bf16` `12 KiB` (`3 × 2048` MTP `k = 2` verify sublayer) | **`8.74 µs`** | `1.41 GB/s` |
| `tp2_allgather_rows_bf16` `248 KiB` (`1 × 124,160` `lm_head` decode) | **`24.52 µs`** | **`10.13 GB/s`** |
| `tp2_allgather_rows_bf16` `745 KiB` (`3 × 124,160` `lm_head` MTP `k = 2` verify) | **`53.82 µs`** | **`13.84 GB/s`** |
| `tp2_allreduce_bf16` `8 MiB` (`2048 × 2048` prefill chunk) | **`494.34 µs`** | **`16.97 GB/s`** (`33.94 GB/s` full-duplex) |

*Note:* Splitting even `4 KiB` (`2 KiB` per PCIe x4 domain) beat single-domain (`6.51 µs` vs `7.06 µs`, and `8.74 µs` vs `9.25 µs` at `12 KiB`) because each `2 KiB` half fits inside a single `4096 B` RoCE v2 MTU packet and DMAs concurrently across both PCIe roots. Across all 40 trunk layers (`80` sublayer all-reduces + Layer 1 PLE all-gather + `lm_head` all-gather), total `TP = 2` RDMA overhead is **`~0.55 ms/step`** at `k = 0` and **`~0.76 ms/step`** (`0.25 ms/token`) at `MTP k = 2`.

### 2. Shard Byte Verification & 40-Layer `TP = 2` Golden Checks

- **Combined Rank 0 + Rank 1 Byte Verification (`q4w_verify --q4w-r1 --ple-r1`):**
  - **BF16 `TP = 2`:** `PASSED ALL: verified 1466/1466 checkpoint tensors (108.405 GiB compared, 0 bad bytes)` (`34.18 GiB` GPU + `0.95 GiB` host `.q4w` + `19.07 GiB` PLE per rank; `ple_test` bit-exact on both ranks).
  - **FP8 `TP = 2`:** `PASSED ALL: verified 64361/64361 checkpoint tensors (58.589 GiB compared, 0 bad bytes)` (`18.81 GiB` GPU + `0.95 GiB` host `.q4w` + `9.54 GiB` PLE per rank; `ple_test` bit-exact on both ranks).
- **40-Layer `golden_verify` (`TP = 2` over ConnectX-7):**
  - **BF16 `TP = 2`:** `Layer 0 rel_L2 = 6.0111e-03`, `Layer 39 rel_L2 = 1.5836e-01`, `qsa_topk = 100.0%`, `argmax = 15/16` (`last_tok_match = YES`), `MTP k = 1..3` = `EXACT MATCH`, `Eager == CUDA Graph` = `BIT-EXACT`, `Prefix snapshot` = `BIT-EXACT`, **`refhash = 0xf453b4a5051dc78b`**!
  - **FP8 `TP = 2`:** `Layer 0 rel_L2 = 8.1968e-03`, `Layer 39 rel_L2 = 1.5222e-01`, `qsa_topk = 100.0%`, `argmax = 15/16` (`last_tok_match = YES`), `MTP k = 1..3` = `EXACT MATCH`, `Eager == CUDA Graph` = `BIT-EXACT`, `Prefix snapshot` = `BIT-EXACT`, `chunk_size = 7` = `24/24`, **`refhash = 0xf453b4a5051dc78b`**!

### 3. End-to-End `TP = 2` HTTP/SSE Benchmarks (`./serve_tp2.sh` + [bench.py](../bench/bench.py))

#### A. Single-Stream Decode & Lossless MTP (`k = 0..3`, `--ple-ram`)

| Variant & Workload | `k = 0` (no draft) | `k = 1` (`R = 2`) | `k = 2` (`R = 3`, default) | `k = 3` (`R = 4`) | Greedy Equivalence |
|---|---|---|---|---|---|
| **BF16 `TP=2` Prose** | `47.37 tok/s` (`21.11 ms`) | `65.06 tok/s` (`28.29 ms`, `acc=85.5%`) | **`67.28 tok/s`** (`34.32 ms`, `2.31 tok/step`, `acc=65.5%`) | `66.57 tok/s` (`40.59 ms`) | **EXACT** (`k=0..3`) |
| **BF16 `TP=2` C++20 Code** | `47.38 tok/s` (`21.11 ms`) | `68.00 tok/s` (`27.87 ms`, `acc=89.6%`) | **`70.44 tok/s`** (`34.02 ms`, `2.40 tok/step`, `acc=71.4%`) | `65.24 tok/s` (`39.73 ms`) | **EXACT** (`k=0..3`) |
| **BF16 `TP=2` JSON** | `47.16 tok/s` (`21.20 ms`) | `66.21 tok/s` (`28.21 ms`, `acc=88.2%`) | **`69.47 tok/s`** (`34.49 ms`, `2.40 tok/step`, `acc=71.4%`) | `62.85 tok/s` (`40.41 ms`) | **EXACT** (`k=0..3`) |
| **BF16 `TP=2` Agentic** | `46.33 tok/s` (`21.58 ms`) | `66.44 tok/s` (`29.06 ms`, `acc=96.6%`) | **`70.90 tok/s`** (`35.90 ms`, `2.55 tok/step`, `acc=79.5%`) | `70.29 tok/s` (`41.93 ms`) | **EXACT** (`k=0..3`) |
| **FP8 `TP=2` Prose** | `53.40 tok/s` (`18.73 ms`) | `78.89 tok/s` (`24.03 ms`, `acc=89.6%`) | **`82.82 tok/s`** (`28.93 ms`, `2.40 tok/step`, `acc=69.8%`) | `72.79 tok/s` (`33.55 ms`) | **EXACT** (`k=0..3`) |
| **FP8 `TP=2` C++20 Code** | `52.90 tok/s` (`18.90 ms`) | `77.72 tok/s` (`24.03 ms`, `acc=86.8%`) | **`79.54 tok/s`** (`29.03 ms`, `2.31 tok/step`, `acc=66.4%`) | `72.64 tok/s` (`33.62 ms`) | **EXACT** (`k=0..3`) |
| **FP8 `TP=2` JSON** | `53.90 tok/s` (`18.55 ms`) | `79.50 tok/s` (`23.84 ms`, `acc=89.6%`) | **`85.46 tok/s`** (`29.14 ms`, `2.49 tok/step`, `acc=75.5%`) | `78.73 tok/s` (`33.61 ms`) | **EXACT** (`k=0..3`) |
| **FP8 `TP=2` Agentic** | `52.30 tok/s` (`19.12 ms`) | `78.76 tok/s` (`24.62 ms`, `acc=97.0%`) | **`85.04 tok/s`** (`30.10 ms`, `2.56 tok/step`, `acc=80.0%`) | `75.56 tok/s` (`35.29 ms`) | **EXACT** (`k=0..3`) |

#### B. Cold Prefill, Prefix Snapshot & Vision TTFT (`TP = 2`)

| Prompt / Workload | `2× GB10` BF16 (`TP=2`) | `2× GB10` FP8 (`TP=2`) |
|---|---:|---:|
| Cold Prefill `1,473` tokens | `411.6 ms` (**`3,579.0 tok/s`**) | `345.7 ms` (**`4,261.3 tok/s`**) |
| Cold Prefill `5,973` tokens | `1,926.9 ms` (**`3,099.8 tok/s`**) | `1,741.9 ms` (**`3,429.0 tok/s`**) |
| Cold Prefill `11,913` tokens | `4,057.9 ms` (**`2,935.8 tok/s`**) | `3,687.2 ms` (**`3,230.9 tok/s`**) |
| Cold Prefill `23,793` tokens | `8,653.9 ms` (**`2,749.4 tok/s`**) | `7,901.5 ms` (**`3,011.2 tok/s`**) |
| Cached Turn-2 TTFT (`6,018` toks, `5,997` cached) | **`182.2 ms`** (`11.4×` vs `2,071.2 ms` cold) | **`159.3 ms`** (`11.8×` vs `1,874.4 ms` cold) |
| Multimodal Vision ViT (`256×256` PNG) | **`194.1 ms` TTFT** | **`154.5 ms` TTFT** |
