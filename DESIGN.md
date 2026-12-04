# qwengb10 design

A dedicated, from-scratch inference engine for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`c06f0c19`, BF16) and [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`4d35041f`, block-`[128, 128]` FP8) on single NVIDIA GB10 (`TP = 1`) and twin NVIDIA GB10 (`TP = 2` over 200G ConnectX-7 RDMA) systems (48 SMs `sm_121a`, 121.63 GiB unified LPDDR5x per box), built in the spirit of [dsgb10](https://github.com/blaesus/dsgb10): C++20/CUDA (`sm_121a` inline PTX, zero vLLM/SGLang/llama.cpp/NCCL/CUTLASS/FlashInfer runtime dependencies), raw `ibverbs` RoCE v2 RDMA, raw Linux `io_uring` + `O_DIRECT` (plus `--ple-ram`), and a from-scratch Rust OpenAI-compatible HTTP front-end (`qwenfront`).

## Target

- **Models:** `Qwen/Qwen4-35B-A3B` (`c06f0c19`, native `bfloat16`) and `Qwen/Qwen4-35B-A3B-FP8` (`4d35041f`, native `[128, 128]` `e4m3fn` routed MoE experts + `e4m3fn` PLE table, 809 dense/attention/head modules in `bfloat16`) — zero requantisation: every weight byte served is the checkpoint's exact value, re-tiled for `sm_121a` tensor-core coalescing and verified by un-tiling back to the safetensor shards (`1,466/1,466` BF16 tensors and `64,361/64,361` FP8 tensors, `0` bad bytes).
  - **Architecture:** `Qwen4MoeForConditionalGeneration` — 40-layer hybrid text backbone (`10 × (3 × GatedDeltaNet + 1 × QwenSparseAttention)`, each sublayer wrapped in 4-stream gated residual HyperConnections `hc_count=4, hc_lowrank=256`, each FFN a 256-expert top-8 routed + gated shared-expert SwiGLU MoE), Per-Layer N-Gram Embedding (`PLE`) at 1-indexed layer 2 (`layer_idx=1`: 16 prime-hashed bigram/trigram heads totaling `160,003,584 × 128` BF16), 27-layer ViT + 2×2 spatial merger vision encoder, and 1-layer native Multi-Token Prediction (`MTP`) module (`mtp.layers.0`, QSA + 256-expert MoE).
- **Hardware:** Single NVIDIA GB10, 20 ARMv9 cores (10× Cortex-X925 + 10× Cortex-A725), 121.63 GiB unified memory, 24 MiB L2, CUDA 13.0 (`V13.0.88`), external USB4 SSD + internal PCIe NVMe SSD.
- **Storage layout:**
  - `$QWEN_CKPT` (`./data/Qwen4-35B-A3B`): upstream HuggingFace checkpoint (33 safetensors shards, 105.842 GiB / 113.647 GB).
  - `$QWEN_WEIGHTS` (`./data/weights/qwen4.q4w`): tiled GPU-resident + host-pinned weight file (`67.696 GiB`, `1,089` fused/tiled entries, CRC32C-checked per entry).
  - `$QWEN_PLE` (`~/.cache/qwengb10/ple_ngram.bin`): flat `[160,003,584, 128]` BF16 PLE n-gram table (`38.148 GiB`, `256 B`/row, placed on internal PCIe NVMe and read via `O_DIRECT` + `io_uring` behind a 512 MiB hot-sector cache).
  - `./data/golden/`: reference golden activations, logits, routing, QSA top-k indices, MTP drafts, and `enccheck_cases.json`.
  - `./bench_results.json`: full end-to-end benchmark measurements (`bench/bench.py`).

## Hardware Measurements (`micro/`)

Measured directly on GB10 (`micro/gb10_bench`, `micro/ple_iobench`):

| Metric | Measured on NVIDIA GB10 |
|---|---|
| Unified memory total (`cudaGetDeviceProperties`) | **121.63 GiB**, 48 SMs (`sm_121`), 24 MiB L2 |
| `cudaMalloc` streaming read bandwidth (512 MiB) | **235.21 GB/s** |
| `cudaHostAlloc` mapped read bandwidth (512 MiB) | **204.78 GB/s** |
| `sm_121a` BF16 `m16n8k16` MMA peak | **123.63 TFLOPS** |
| Tiled BF16 GEMV (`lm_head` `[248320, 2048]`, 1.017 GB) | `R=1`: **234.35 GB/s** (99.6%), `R=2`: **233.22 GB/s**, `R=4`: **231.19 GB/s**, `R=8`: **229.07 GB/s** |
| External USB4 SSD `O_DIRECT` + `io_uring` (512B reads) | 16 reads: **0.275 ms**; 64 reads: **1.123 ms**; `QD=128`: **82.7 kIOPS** |
| Internal PCIe NVMe `O_DIRECT` + `io_uring` (512B reads) | 16 reads: **0.107 ms** (`2.6×`); 64 reads: **0.219 ms** (`5.1×`); `QD=128`: **709.1 kIOPS** (`8.6×`, `363.1 MB/s`) |
| Dual-domain 200G ConnectX-7 RoCE v2 (`tp2_bench`, CUDA Graph) | `4 KiB` all-reduce: **6.51 µs**; `12 KiB` all-reduce: **8.74 µs**; `248 KiB` all-gather: **24.52 µs**; `8 MiB` all-reduce: **16.97 GB/s/dir** (`33.94 GB/s` full-duplex) |

## Exact Byte & Memory Budgets

### 1. Checkpoint & Resident Memory (`1,466` tensors)

| Component | Tensors | Exact Bytes | GiB | Placement |
|---|---:|---:|---:|---|
| Routed experts (40 layers × `gate_up` + `down`) | 80 | 64,424,509,440 | 60.000 | GPU resident (`qwen4.q4w`) |
| PLE n-gram table (`160,003,584 × 128` BF16) | 128 (+2 meta) | 40,960,917,760 | 38.148 | Internal PCIe NVMe (`ple_ngram.bin`, `O_DIRECT` + hot cache) |
| Linear attention (`30 × GatedDeltaNet`) | 270 | 2,023,107,840 | 1.884 | GPU resident (`qwen4.q4w`) |
| Multi-Token Prediction (`mtp.layers.0` + fusion) | 31 | 1,717,249,536 | 1.599 | GPU resident (`qwen4.q4w`) |
| `lm_head` (`[248320, 2048]` BF16) | 1 | 1,017,118,720 | 0.947 | GPU resident (`qwen4.q4w`) |
| `embed_tokens` (`[248320, 2048]` BF16) | 1 | 1,017,118,720 | 0.947 | Host-pinned / unified (`qwen4.q4w`) |
| Vision ViT (`27` blocks + 3D patch + merger) | 333 | 893,142,496 | 0.832 | GPU resident (`qwen4.q4w`) |
| HyperConnections (`80` layer HCs + final mixer) | 323 | 686,047,232 | 0.639 | GPU resident (`qwen4.q4w`) |
| QSA full attention + indexer (`10` layers) | 90 | 571,489,280 | 0.532 | GPU resident (`qwen4.q4w`) |
| Shared experts + gates (`40` layers) | 160 | 251,822,080 | 0.235 | GPU resident (`qwen4.q4w`) |
| PLE projections / conv / norms (`layer_idx=1`) | 9 | 42,058,008 | 0.039 | GPU resident (`qwen4.q4w`) |
| MoE routers (`40` layers) | 40 | 41,943,040 | 0.039 | GPU resident (`qwen4.q4w`) |
| **Total checkpoint** | **1,466** | **113,646,523,896** | **105.842** | |
| **Total resident weights (`qwen4.q4w`)** | **1,336** (`1,089` entries) | **72,687,894,528** | **67.696** | `66.75 GiB` GPU + `0.95 GiB` host -> **~48 GiB** free on GB10 |

### 2. Per-Session State & 1M Native Context Footprint

Because 30 of the 40 layers are Gated DeltaNet (`linear_attention`), KV memory scales with sequence length on **only 11 layers** (10 main QSA layers + 1 MTP QSA layer):

- **Fixed recurrent state per session:**
  - 30 × Gated DeltaNet recurrent states: `30 × 32 × 128 × 128 × 4 B (fp32)` = **60.00 MiB**
  - 30 × Gated DeltaNet `conv1d` states (`8192 × 3 × 2 B`) = **1.41 MiB**
  - 1 × PLE dilated `conv1d` state (`8192 × 9 × 2 B`) + 2-token n-gram history = **0.14 MiB**
  - 11 × QSA indexer incomplete-block tails (`3 × (128 + 64 + 64) × 2 B`) = **0.02 MiB**
  - **Total fixed state per session:** **61.57 MiB** (enables exact O(1) prefix snapshots!).
- **Per-token KV + compressed QSA index state (11 QSA layers: 10 main + 1 MTP):**
  - `K` + `V` per QSA layer: `2 × 2 heads × 256 dim × 2 B (BF16)` = **2,048 B / token / layer**
  - Compressed block index key (`1 × 128 × 2 B = 256 B` every 4 tokens) = **64 B / token / layer**
  - **Total across all 11 QSA layers:** **`23,232 B` (`22.69 KiB`) per token**!
  - **256k context session:** `5.54 GiB`
  - **Full 1,048,576-token (1M native) context session:** **`22.69 GiB`** — fits comfortably inside the ~48 GiB headroom alongside all native BF16 weights (`67.69 GiB`), PLE hot-row cache (`0.50 GiB`), and prefill scratch (`~2.5 GiB`)!

### 3. Single-Stream Decode Bandwidth Floor (`235.2 GB/s`)

- **Non-expert main-model bytes read per step (independent of verify rows `R = 1..16`):**
  - Linear attention (`2.147 GB` incl. conv/norms) + `lm_head` (`1.017 GB`) + HyperConnections (`0.676 GB`) + QSA attention (`0.571 GB`) + Shared experts + routers (`0.295 GB`) + PLE projections (`0.042 GB`) = **`4.748 GB`** (`20.19 ms` floor).
- **Routed expert bytes read per step:**
  - Each selected expert per layer = `(1024×2048 + 2048×512) × 2 B = 6,291,456 B` (`6.291 MB`).
  - At `R = 1` (8 experts/layer): `40 × 8 × 6.291 MB = 2.013 GB` -> **Total `k=0` step = `6.761 GB` -> `28.75 ms` floor (`34.78 tok/s`)**. Measured: **`34.03 ms` (`29.38 tok/s`, `84.5%` of streaming peak)**.
  - **1 MTP draft pass (exact shared BF16 `lm_head`):** `mtp` non-experts (`0.155 GB`) + 8 MTP experts (`0.050 GB`) + shared BF16 `lm_head` (`1.017 GB`) = **`1.222 GB` (`5.20 ms` floor)**, plus ~5.5–6.0 newly unioned main-trunk routed experts per extra verify row (`~5.8 ms`) = **`+11.0 ms/draft`**.
  - **Speculative verify (`k = 0..3` chained MTP drafts -> `R = 1..4` verify rows, measured on GB10):**

| Drafts `k` | Verify rows `R` | Distinct experts/layer | Verify + `k`×Draft bytes | Theoretical floor | Measured step (`bench.py`) | Measured `tok/s` (Prose / Code / Agentic / JSON) |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 1 | 8.0 | 6.76 GB | **28.75 ms** | **34.03–34.32 ms** (`1.18×`) | **29.4 / 29.4 / 29.1 / 29.3** |
| 1 | 2 | ~14.0 | 9.49 GB | **40.35 ms** | **45.98–47.91 ms** (`1.14×`) | **38.3 / 41.2 / 40.3 / 40.5** |
| 2 | 3 | ~19.5 | 12.09 GB | **51.40 ms** | **56.82–59.61 ms** (`1.11×`) | **38.2 / 39.9 / 42.7 / 43.0** (`43.7` on 54-tok C++) |
  - **Native FP8 Checkpoint (`Qwen/Qwen4-35B-A3B-FP8`, `36.95 GiB` `.q4w` + `19.07 GiB` PLE):**
    - Because Qwen keeps all 809 non-routed-expert modules in BF16 (`4.748 GB`), active routed expert bytes halve from `2.013 GB -> 1.022 GB` at `R = 1` -> **`5.770 GB` (`24.53 ms` floor, `40.76 tok/s` ceiling)**. Measured at `k = 0`: **`28.95 ms` (`34.54 tok/s`, `84.7%` of streaming peak)**.
    - Under `MTP` (`k = 1..3`), each extra verify row's newly unioned routed experts cost half the bytes (`~2.9 ms/draft` instead of `~5.8 ms/draft`), pushing measured `k = 2` throughput to **`50.7 / 51.4 / 52.7 / 52.2 tok/s`** (`54.2 tok/s` on 54-token C++) and cold prefill to **`2,975 tok/s`**!
  - **Twin-GB10 (`TP = 2` over 200G Dual-Domain ConnectX-7 RoCE v2, `--ple-ram`):**
    - Replicated bytes read per step per rank (`HyperConnections` `0.676 GB` + `PLE` kv/norms `0.042 GB` + `QSA` indexer `0.026 GB` + `MoE` routers `0.042 GB`) = **`0.786 GB`**, while all sharded weights (`GatedDeltaNet`, `QSA` QKV/O, `shared_expert`, `256` routed experts `MI_loc = 256`, `lm_head`) halve:
      - **BF16 `TP = 2` (`k = 0`):** `0.786 + 2.988 = 3.774 GB` (`16.05 ms` memory floor) + `0.55 ms` RDMA (`80 × 6.51 µs + 24.5 µs`) = **`16.59 ms` floor**. Measured: **`21.11 ms` (`47.38 tok/s`, `1.61×` single-GB10)**; with lossless `MTP k = 2`: **`67.3–70.9 tok/s`** (`1.65–1.76×`), cold prefill **`3,579 tok/s`**.
      - **FP8 `TP = 2` (`k = 0`):** `0.786 + 2.492 = 3.278 GB` (`13.94 ms` memory floor) + `0.55 ms` RDMA = **`14.49 ms` floor**. Measured: **`18.55 ms` (`53.90 tok/s`, `1.56×` single-GB10)**; with lossless `MTP k = 2`: **`79.5–85.5 tok/s`** (`2.91×` single-GB10 `k=0` BF16!), cold prefill **`4,261 tok/s`**.

## Core Architectural Decisions

1. **Zero requantisation, exact `8×64` tensor-core weight tiling (`kBF16T`).** Every matrix `W[N, K]` with `N % 8 == 0, K % 64 == 0` is stored in `[N/8][K/64][2][32]` `uint4` (`1024 B` per `8×64` tile) so all 32 lanes of a warp issue two coalesced 128-bit `__ldg` loads directly into `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` registers (`99.6%` of GB10 peak read bandwidth measured). Small-`N` projections (`hc_down` `[256, 8192]`, `mlp.gate` `[256, 2048]`, `in_proj_a/b` `[64, 2048]`) either fuse with sibling projections sharing input `x` or use warp `split-K` in fixed reduction order across all 48 SMs.
2. **Fused sibling projections per sublayer.**
   - `GatedDeltaNet`: fuse `in_proj_qkv [8192, 2048]`, `in_proj_z [4096, 2048]`, `in_proj_b [32, 2048]`, `in_proj_a [32, 2048]` into a single `[12352, 2048]` tiled GEMV/GEMM (`12352 % 8 == 0`)!
   - `QSA Attention`: fuse `q_proj [8192, 2048]`, `k_proj [512, 2048]`, `v_proj [512, 2048]`, `indexer.index_qk_proj [640, 2048]` into a single `[9856, 2048]` tiled GEMV/GEMM (`9856 % 8 == 0`)!
   - `Shared Expert + Router`: fuse `shared_expert.gate_proj [512, 2048]`, `shared_expert.up_proj [512, 2048]`, `mlp.gate [256, 2048]`, and `shared_expert_gate [1, 2048]` (padded to 8 rows -> `[1288, 2048]`) into one launch!
   - `PLE`: fuse `key_proj [8192, 2048]` and `value_proj [2048, 2048]` into `[10240, 2048]`!
3. **`O_DIRECT` + `io_uring` PLE store (`engine/ple/`) with 2M-row (`512 MiB`) set-associative cache.** Zero OS page-cache bloat (eliminating SGLang's folio RSS creep and GPU page faults on GB10). Token n-gram hashes (`_splitmix64` multipliers, prime moduli, `<|endoftext|>=248044` segment boundary reset) are computed on CPU the instant token IDs are known: before Layer 0 in decode/verify, and one whole chunk ahead in prefill.
4. **Exact QSA Sparse Attention + Block-4 Indexer (`engine/attn/`).** Matches `modeling_qwen4_moe.py` exactly: 4 query heads (`128` dim, RMSNorm `(1+w)`, interleaved MRoPE on first 64 dims) score complete 4-token compressed blocks (`fp32` mean of 4 raw keys -> `k_layernorm` -> block-start `4b` MRoPE -> `relu(q · k^T).sum(heads) / sqrt(128)`), selecting top-512 blocks (`2048` tokens) plus the `0..3` incomplete tail tokens. When `seq_len <= 2048 + tail`, all causal tokens `0..p` are attended directly without sorting overhead.
5. **Exact Gated DeltaNet (`engine/deltanet/`).** Matches `Qwen4MoeTextGatedDeltaNet` in `fp32`: causal `conv1d` (`kernel=4`, SiLU), `fp32` L2-norm on `q, k` (`eps=1e-6`), `q *= 1/sqrt(128)`, `beta = sigmoid(b)`, `g = -exp(A_log) * softplus(a + dt_bias)`. Decode/verify uses a warp-per-value-head (`32` heads, `128×128` `fp32` state in registers, `64` floats/lane!) fused recurrent kernel; prefill uses chunk-64 WY/UT triangular chunked scan on tensor cores (`torch_chunk_gated_delta_rule`).
6. **Exact MTP speculative decoding (`k=1..3`, lossless).** Both greedy and sampled decoding use exact speculative verification (rejection sampling with residual distribution `max(0, p_target - p_draft)` for `T > 0`, exact argmax match for `T = 0`). Because `GatedDeltaNet` and `conv1d` states are small (`61.6 MiB` total), pre-verify recurrent states for the last step are snapshotted in `< 0.3 ms` on device and rolled back cleanly on partial draft rejection!
7. **Rust front-end (`qwenfront`) with exact segment-based anti-injection encoding.** Ports `Qwen4Tokenizer` (`tiktoken.model` + 276 special slots = `248,320` vocab), `Qwen4ChatEncoder` (`encoding_qwen4.py`: `allow_special` per-segment anti-injection, thinking controls `off`/`low`/`high`/`xhigh`, `preserve_thinking`, tool-result reordering, XML `<tool_call>` streaming parser), and `Qwen4VLProcessor` image/video patch packing, talking to `qwengb10` over a Unix domain socket with token-prefix session caching.
8. **Page cache discipline on GB10.** On unified memory, CUDA allocations only see free pages, not Linux page cache ([dsgb10](https://github.com/blaesus/dsgb10) finding). Weight loading uses `O_DIRECT` (or `posix_fadvise(POSIX_FADV_DONTNEED)` per chunk during load), and all KV/state/scratch/graph pools are pre-allocated once at startup.
9. **Tensor-sharded `TP = 2` (`MI_loc = 256`) over CUDA-graph-capturable ConnectX-7 RoCE v2 RDMA (`engine/comm/`).** Every `Qwen4-35B-A3B` dimension divides cleanly by 2 including `[128, 128]` FP8 block scales (`MI_loc = 256 = 2 × 128`, `NV = 16`, `NQ = 8, NKV = 1`, `V_loc = 124,160`, `8` PLE heads/rank). Tensor-sharding MoE (`MI_loc = 256`) guarantees exact 50% / 50% load balance on every token (avoiding `EP = 2`'s `Binomial(8, 0.5)` `27%` load skew) and fuses shared + routed expert reductions into a single `4 KiB` (`6.51 µs`) all-reduce. Host-NUMA pinned buffers (`cuMemCreate`, `CU_MEM_LOCATION_TYPE_HOST_NUMA`) registered across both ConnectX-7 PCIe domains (`ibv_reg_mr`, strict ordering) allow a pinned Cortex-X925 proxy thread (`dmb osh` + inline 16B arrival flags) to drive RDMA writes while GPU kernels read `ld.global.cv` and sum in fixed `(Rank 0 + Rank 1)` FP32 order — keeping all 11 CUDA Graphs intact and both ranks 100% bit-identical.

## Milestones

| # | Milestone | Done when |
|---|---|---|
| Q0 | Architecture inventory, GB10 + NVMe microbenchmarks, `DESIGN.md` & `docs/model.md` | Exact shard byte counts and GB10 GEMV / MMA / `io_uring` numbers recorded |
| Q1 | Streaming PyTorch reference (`ref/`) & golden suite (`golden/`) | Verified on synthetic fixture immediately and against `Qwen/Qwen4-35B-A3B` real shards once downloaded (per-layer hidden states, QSA top-k, router top-8, logits, teacher-forced MTP) |
| Q2 | Weight converter, un-tiling verifier & `io_uring` PLE store (`engine/weights/`, `engine/ple/`) | Round-trip un-tiling verifies 0 bit mismatches + CRC32C check; `ple_test` verifies exact n-gram hashes & `O_DIRECT` + cache parity |
| Q3 | Custom `sm_121a` CUDA kernels (`engine/kernels/`, `deltanet/`, `attn/`, `experts/`, `vision/`) | Unit + golden tests pass at BF16 precision for RMSNorm, HyperConnection, PLE, GatedDeltaNet (recurrent + chunk-64), QSA + Indexer + MRoPE, 256-expert MoE, Vision ViT, GEMV/GEMM |
| Q4 | Full 40-layer + MTP engine, chunked prefill, session cache & CUDA graphs (`engine/model/`, `server/`) | Greedy refhash identical across eager, CUDA graph, chunked prefill, decode=prefill, and `k=0..3` MTP speculation |
| Q5 | Rust OpenAI-compatible front-end (`frontend/qwenfront`) | `enccheck` has 0 mismatches across comprehensive `Qwen4ChatEncoder` / `Qwen4Tokenizer` / XML tool-call test cases; streaming SSE + thinking + tools + multimodal work end-to-end |
| Q6 | Real-checkpoint conversion, golden validation, benchmarks & documentation (`bench/`, `docs/`) | Real `Qwen/Qwen4-35B-A3B` converted, validated against golden activations, benchmarked (decode `k=0..3`, prefill, TTFT, multi-turn prefix reuse), documented in `README.md` & `docs/` |
