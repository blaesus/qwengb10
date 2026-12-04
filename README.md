# qwengb10

A dedicated, from-scratch inference engine (`qwengb10`) and OpenAI-compatible HTTP/SSE front-end (`qwenfront`) for **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (`c06f0c19`, native BF16) and **[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** (`4d35041f`, native block-`[128, 128]` FP8) on a single NVIDIA GB10 (`48` SMs `sm_121a`, `121.63 GiB` unified LPDDR5X), built in the spirit of [dsgb10](https://github.com/blaesus/dsgb10).

Zero runtime dependency on vLLM, SGLang, llama.cpp, CUTLASS, or FlashInfer:
- **`engine/`**: C++20 + CUDA 13.0 (`sm_121a` inline PTX `m16n8k16.bf16` & `m16n8k32.e4m3`, CUDA Graphs) + raw Linux `io_uring` (`O_DIRECT`) or `--ple-ram` for the Per-Layer N-Gram Embedding (`PLE`) table.
- **`frontend/`**: Rust (`tokio` + `axum`) implementing `Qwen4Tokenizer`, `Qwen4ChatEncoder` (segment-level anti-injection, thinking modes, XML `<tool_call>` streaming), and `Qwen4VLProcessor` image preprocessing.
- **Zero requantisation**: Both official checkpoints are served at their exact published bit representations — losslessly re-tiled (`8×64` `kTiledBF16` and `8×128` `kTiledFP8`) and verified byte-for-byte (`q4w_verify`: **1,466 / 1,466** tensors on BF16 and **64,361 / 64,361** tensors on `-FP8`, **0 bad bytes**).

---

## Where It Stands (Single NVIDIA GB10)

Measured end-to-end through `qwenfront -> qwengb10` ([bench.py](bench/bench.py), greedy `T = 0`; full write-up in [docs/experiments.md](docs/experiments.md)):

| Metric | `Qwen4-35B-A3B` (Native BF16) | `Qwen4-35B-A3B-FP8` (Native FP8) | Notes |
|---|---|---|---|
| **Un-tiling byte verification** | **1,466 / 1,466** (`105.84 GiB`, 0 bad) | **64,361 / 64,361** (`56.03 GiB`, 0 bad) | `q4w_verify` + ARMv8 CRC32C on every entry |
| **40-layer golden verification** | **16 / 16 argmax (`100%`)**, `qsa=100%` | **16 / 16 argmax (`100%`)**, `qsa=100%` | `MTP k=0..3`, CUDA Graph = Eager, Prefix Snapshot all **bit-exact** |
| **Resident GPU + Host weights** | `66.75 GiB` GPU + `0.95 GiB` host | **`36.01 GiB` GPU + `0.95 GiB` host** | PLE: `38.15 GiB` (BF16 NVMe) / **`19.07 GiB`** (FP8 NVMe or `--ple-ram`) |
| **Decode (`k = 0`, 1 row)** | **29.4 tok/s** (`34.03 ms/step`) | **34.5 tok/s** (`28.95 ms/step`) | **84.5–84.7%** of GB10's `235.2 GB/s` streaming ceiling |
| **Lossless MTP decode (`k = 1..2`)** | **38.3 / 41.2 / 42.7 / 43.0 tok/s** | **50.7 / 51.4 / 52.7 / 52.2 tok/s** | Prose / Code / Agentic / JSON (`54.2 tok/s` on 54-tok C++ in `-FP8`) |
| **Short-prompt TTFT** | **149–164 ms** | **94–106 ms** | End-to-end HTTP SSE first token |
| **Cold prefill (`1.5k – 23.8k` toks)** | **2,362 – 1,958 tok/s** | **2,975 – 2,215 tok/s** | Chunk-2048 tensor-core GEMM + PLE prefetch / `--ple-ram` |
| **Multi-turn prefix cache (`6k` toks)** | **168.3 ms** (`17.9×` vs cold) | **133.9 ms** (**`19.5×`** vs cold) | Exact recurrent (`GatedDeltaNet` + `conv1d` + `PLE`) + QSA KV snapshots |
| **Multimodal Vision ViT (`256×256`)** | **276.8 ms TTFT** | **200.3 ms TTFT** | 27-layer ViT + 2×2 PatchMerger + 3D `[11, 11, 10]` MRoPE |

---

## Memory & Storage Layout

`Qwen/Qwen4-35B-A3B` is 105.84 GiB in BF16 because **38.15 GiB** of it is a static 160M-row n-gram lookup table (`PLE`) at Layer 1 (`16` prime-hashed heads × `256 B`/row), while active compute parameters per token are only `~3.38B` (`6.76 GB`). Splitting compute weights (`cudaMalloc`) from the PLE lookup table (`O_DIRECT` + `io_uring` on internal PCIe NVMe) keeps **100% of compute weights resident in GPU memory** with **~48 GiB free** on GB10:

| Artifact | BF16 (`Qwen4-35B-A3B`) | FP8 (`Qwen4-35B-A3B-FP8`) | Placement |
|---|---:|---:|---|
| Upstream HF checkpoint | `105.842 GiB` | `56.025 GiB` | SSD storage (33 safetensors shards + tokenizer) |
| Tiled compute weights (`.q4w`) | `67.696 GiB` | `36.953 GiB` | `cudaMalloc` (`66.75` / `36.01 GiB`) + `0.95 GiB` pinned host (`embed_tokens`) |
| PLE n-gram table (`ple_ngram*.bin`) | `38.148 GiB` | `19.074 GiB` | Internal PCIe NVMe (`O_DIRECT` + `io_uring` + `512 MiB` cache) or `--ple-ram` (`19.07 GiB` RAM) |
| Per-session fixed recurrent state | `61.57 MiB` | `61.57 MiB` | `30×` FP32 `GatedDeltaNet` (`60 MiB`) + `conv1d` + `PLE` + `QSA` tails |
| Per-token QSA KV + block-4 index | `22.69 KiB/tok` | `22.69 KiB/tok` | Only `11` layers (`10` main + `1` MTP) have KV (`65k` ctx = `1.42 GiB`; `1M` ctx = `22.69 GiB`) |

---

## Repository Layout

- [DESIGN.md](DESIGN.md) — Hardware measurements, byte-floor accounting, memory budgets, and architectural decisions.
- `docs/` — Technical specifications and experimental results:
  - [docs/model.md](docs/model.md) — Exact `Qwen4-35B-A3B` equations (`(1+w)` RMSNorm, 4-stream HyperConnections, PLE, GatedDeltaNet, QSA Block-4 Indexer, 3D MRoPE, 256-expert MoE, MTP).
  - [docs/layout.md](docs/layout.md) — `Q4W1` file format, permute-free `8×64` `m16n8k16` BF16 tiling, and sibling projection fusions.
  - [docs/ple.md](docs/ple.md) — `O_DIRECT` + raw `io_uring` PLE store, 4 KiB IOMMU page isolation, and 4-way hot-sector cache.
  - [docs/engine.md](docs/engine.md) — `sm_121a` CUDA kernels, 11-graph CUDA Graph capture, deterministic MoE, and lossless MTP verification.
  - [docs/protocol.md](docs/protocol.md) — Binary Unix-domain socket framing between `qwenfront` and `qwengb10`.
  - [docs/experiments.md](docs/experiments.md) — Microbenchmarks, USB4 vs PCIe NVMe I/O study, golden checks, optimizations, and full benchmark tables.
- `micro/` — GB10 hardware microbenchmarks ([gb10_bench.cu](micro/gb10_bench.cu), [ple_iobench.cpp](micro/ple_iobench.cpp)).
- `engine/` — C++20/CUDA inference engine:
  - `engine/weights/` — `q4w_convert`, `q4w_verify`, and page-cache-clean `Q4Weights` loader.
  - `engine/ple/` — Raw syscall `io_uring` + `O_DIRECT` `PLEStore` and `ple_test`.
  - `engine/kernels/` — Custom `sm_121a` kernels (`gemm_gemv.cu`, `norm_hc_ple.cu`, `deltanet.cu`, `qsa_attn.cu`, `moe.cu`, `sampler.cu`, `vision.cu`).
  - `engine/model/` — `QwenEngine` runtime, prefix snapshot LRU, and `golden_verify`.
  - `engine/server/` — `qwengb10` Unix-socket server and standalone CLI benchmark (`serve`, `bench`).
- `frontend/` — From-scratch Rust HTTP/SSE server (`qwenfront`: `serve`, `enccheck`).
- `ref/`, `golden/`, `bench/` — Offline Python streaming reference ([qwen4_ref.py](ref/qwen4_ref.py)), golden token & encoding test generator ([make_tokens.py](golden/make_tokens.py)), and benchmark suite ([bench.py](bench/bench.py)).

---

## Build, Verify & Serve

### 1. Build Engine & Front-End (`-j4`)

```bash
# C++20 / CUDA 13.0 (sm_121a) engine, converter, and verifiers
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j4

# Rust OpenAI-compatible HTTP/SSE front-end (offline build)
cargo build --manifest-path frontend/Cargo.toml --release --offline -j4
```

### 2. Convert Checkpoint & Verify Byte-for-Byte (`0` Bad Bytes)

`q4w_convert` auto-detects either `Qwen/Qwen4-35B-A3B` (BF16) or `Qwen/Qwen4-35B-A3B-FP8` (block-`[128, 128]` FP8 routed experts + FP8 PLE):

```bash
# Convert BF16 or FP8 checkpoint -> tiled .q4w compute weights + flat PLE table
./engine/build/weights/q4w_convert \
  --ckpt ./data/Qwen4-35B-A3B-FP8 \
  --out ./data/weights/qwen4_fp8.q4w \
  --ple ~/.cache/qwengb10/ple_ngram_fp8.bin

# Un-tile and verify 100% of checkpoint tensors + CRC32C against original safetensors shards
./engine/build/weights/q4w_verify \
  --ckpt ./data/Qwen4-35B-A3B-FP8 \
  --q4w ./data/weights/qwen4_fp8.q4w \
  --ple ~/.cache/qwengb10/ple_ngram_fp8.bin
```

### 3. Run Unit, Golden & Encoding Verification Suites

```bash
# PLE O_DIRECT + io_uring + hot-cache parity test
./engine/build/ple/ple_test \
  --q4w ./data/weights/qwen4.q4w \
  --ple ~/.cache/qwengb10/ple_ngram.bin

# Full 40-layer + MTP + CUDA Graph + Prefix Snapshot + Chunked Prefill golden verifier
./engine/build/model/golden_verify \
  --weights ./data/weights/qwen4.q4w \
  --ple ~/.cache/qwengb10/ple_ngram.bin \
  --golden ./data/golden/short/golden.bin

# Rust tokenizer, chat template, thinking mode, and XML tool-call parity check (720 cases)
./frontend/target/release/qwenfront enccheck \
  --ckpt ./data/Qwen4-35B-A3B \
  --cases ./data/golden/enccheck_cases.json
```

### 4. Serve OpenAI-Compatible API (`./serve.sh`)

```bash
# Serve BF16 (default paths) or FP8 (with optional QWEN_PLE_RAM=1 to keep 19.07 GiB PLE in host RAM)
QWEN_CKPT=./data/Qwen4-35B-A3B-FP8 \
QWEN_WEIGHTS=./data/weights/qwen4_fp8.q4w \
QWEN_PLE=~/.cache/qwengb10/ple_ngram_fp8.bin \
QWEN_PLE_RAM=1 \
./serve.sh
```

Environment overrides supported by [serve.sh](serve.sh): `QWEN_LISTEN` (`0.0.0.0:8000`), `QWEN_MTP` (`0..3`, default `2`), `QWEN_MAX_SEQ` (default `65536`, up to `1048576`), `QWEN_PLE_CACHE_MB` (`512`), `QWEN_PLE_RAM=1` (loads PLE table into RAM with zero SSD I/O), `QWEN_CKPT`, `QWEN_WEIGHTS`, `QWEN_PLE`, `QWEN_MODEL_NAME`, and `QWEN_NO_CRC=1` (fast startup after initial CRC check).

#### Example Requests

```bash
# Streaming chat completion (with per-request reasoning_effort & mtp_drafts controls)
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++20."}],
    "temperature": 0.0,
    "max_tokens": 512,
    "reasoning_effort": "off",
    "stream": true
  }'

# Run the full end-to-end benchmark suite against a running server
python3 bench/bench.py --base-url http://127.0.0.1:8000 --out bench_results.json
```
