# qwengb10

A dedicated, from-scratch inference engine (`qwengb10`) and OpenAI-compatible HTTP/SSE front-end (`qwenfront`) for **[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)** (`c06f0c19`, native BF16) and **[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** (`4d35041f`, native block-`[128, 128]` FP8) on **single NVIDIA GB10 (`TP = 1`)** and **twin NVIDIA GB10 (`TP = 2` over 200G ConnectX-7 RDMA)** systems (`48` SMs `sm_121a`, `121.63 GiB` unified LPDDR5X per box), built in the spirit of [dsgb10](https://github.com/blaesus/dsgb10).

Zero runtime dependency on vLLM, SGLang, llama.cpp, NCCL, CUTLASS, or FlashInfer:
- **`engine/`**: C++20 + CUDA 13.0 (`sm_121a` inline PTX `m16n8k16.bf16` & `m16n8k32.e4m3`, CUDA Graphs) + raw Linux `ibverbs` RoCE v2 RDMA (`cuMemCreate` `HOST_NUMA` + dual-PCIe-domain ConnectX-7) + raw `io_uring` (`O_DIRECT`) or `--ple-ram` for the Per-Layer N-Gram Embedding (`PLE`) table.
- **`frontend/`**: Rust (`tokio` + `axum`) implementing `Qwen4Tokenizer`, `Qwen4ChatEncoder` (segment-level anti-injection, thinking modes, XML `<tool_call>` streaming), and `Qwen4VLProcessor` image preprocessing.
- **Zero requantisation**: Both official checkpoints are served at their exact published bit representations — losslessly re-tiled (`8×64` `kTiledBF16` and `8×128` `kTiledFP8`) and verified byte-for-byte (`q4w_verify`: **1,466 / 1,466** tensors on BF16 and **64,361 / 64,361** tensors on `-FP8` across both `TP = 1` and `TP = 2`, **0 bad bytes**).

---

## Where It Stands (`1× GB10` vs `2× GB10` ConnectX-7)

Measured end-to-end through `qwenfront -> qwengb10` ([bench.py](bench/bench.py), greedy `T = 0`; full write-up in [docs/experiments.md](docs/experiments.md)):

| Metric | `1× GB10` BF16 (`TP=1`) | `1× GB10` FP8 (`TP=1`) | `2× GB10` BF16 (`TP=2`) | `2× GB10` FP8 (`TP=2`) |
|---|---|---|---|---|
| **Byte verification (`q4w_verify`)** | `1,466/1,466` (`0` bad) | `64,361/64,361` (`0` bad) | `1,466/1,466` (`0` bad, r0+r1) | `64,361/64,361` (`0` bad, r0+r1) |
| **Golden & invariance (`refhash`)** | `0xf453b4a5051dc78b` | `0xf453b4a5051dc78b` | `0xf453b4a5051dc78b` | `0xf453b4a5051dc78b` |
| **Per-box GPU + Host `.q4w`** | `66.75 + 0.95 GiB` | `36.01 + 0.95 GiB` | **`34.18 + 0.95 GiB`** | **`18.81 + 0.95 GiB`** |
| **Per-box PLE table (`ple*.bin`)** | `38.15 GiB` (NVMe) | `19.07 GiB` (RAM/NVMe) | **`19.07 GiB` (`--ple-ram`)** | **`9.54 GiB` (`--ple-ram`)** |
| **Decode (`k = 0`, 1 row)** | **29.4 tok/s** (`34.03 ms`) | **34.5 tok/s** (`28.95 ms`) | **47.4 tok/s** (`21.11 ms`) | **53.9 tok/s** (`18.55 ms`) |
| **Lossless MTP decode (`k = 2`)*** | **38.3–43.0 tok/s** | **50.7–52.7 tok/s** | **67.3–70.9 tok/s** | **79.5–85.5 tok/s** |
| **Short-prompt TTFT** | `149–164 ms` | `94–106 ms` | **`88–96 ms`** | **`61–67 ms`** |
| **Cold prefill (`1.5k – 23.8k` toks)** | `2,362 – 1,958 tok/s` | `2,975 – 2,215 tok/s` | **`3,579 – 2,749 tok/s`** | **`4,261 – 3,011 tok/s`** |
| **Multi-turn prefix cache (`6k` toks)** | `168.3 ms` (`17.9×`) | `133.9 ms` (`19.5×`) | **`182.2 ms`** (`11.4×`) | **`159.3 ms`** (`11.8×`) |
| **Multimodal Vision ViT (`256×256`)** | `276.8 ms TTFT` | `200.3 ms TTFT` | **`194.1 ms TTFT`** | **`154.5 ms TTFT`** |

*\*Range across the 4 [bench.py](bench/bench.py) workloads (Prose, C++20 Code, Agentic `<tool_call>`, JSON) with `100%` greedy token equivalence across `k = 0, 1, 2, 3` (`k = 1..2` on `1× GB10` BF16).*

---

## Memory & Storage Layout

`Qwen/Qwen4-35B-A3B` is 105.84 GiB in BF16 because **38.15 GiB** of it is a static 160M-row n-gram lookup table (`PLE`) at Layer 1 (`16` prime-hashed heads × `256 B`/row), while active compute parameters per token are only `~3.38B` (`6.76 GB` in BF16, `5.77 GB` in `-FP8`). On `1× GB10`, splitting compute weights (`cudaMalloc`) from the PLE table (`O_DIRECT` + `io_uring` on internal PCIe NVMe, or `--ple-ram` for `-FP8`) keeps 100% of compute weights resident in GPU memory. On `2× GB10` (`TP = 2`), both compute weights and the 16 PLE heads split evenly (`8` heads/box), so **both native BF16 (`54.2 GiB`/box) and native FP8 (`29.3 GiB`/box) fit 100% in RAM (`--ple-ram`) with zero SSD I/O**:

| Artifact | `1× GB10` BF16 | `1× GB10` FP8 | `2× GB10` BF16 (per box) | `2× GB10` FP8 (per box) |
|---|---:|---:|---:|---:|
| Tiled compute weights (`.q4w`) | `67.70 GiB` | `36.95 GiB` | `35.13 GiB` | `19.76 GiB` |
| PLE n-gram shard (`ple*.bin`) | `38.15 GiB` | `19.07 GiB` | `19.07 GiB` | `9.54 GiB` |
| Fixed recurrent state / session | `61.57 MiB` | `61.57 MiB` | `30.87 MiB` | `30.87 MiB` |
| Per-token QSA KV + block-4 index | `22.69 KiB/tok` | `22.69 KiB/tok` | `11.88 KiB/tok` | `11.88 KiB/tok` |

---

## Repository Layout

- [DESIGN.md](DESIGN.md) — Hardware measurements, byte-floor accounting, memory budgets, and architectural decisions.
- `docs/` — Technical specifications and experimental results:
  - [docs/model.md](docs/model.md) — Exact `Qwen4-35B-A3B` equations (`(1+w)` RMSNorm, 4-stream HyperConnections, PLE, GatedDeltaNet, QSA Block-4 Indexer, 3D MRoPE, 256-expert MoE, MTP).
  - [docs/layout.md](docs/layout.md) — `Q4W1` file format, permute-free `8×64` BF16 & `8×128` FP8 tensor-core tiling, sibling projection fusions, and `TP = 2` slicing.
  - [docs/ple.md](docs/ple.md) — `O_DIRECT` + raw `io_uring` PLE store, `--ple-ram` mode, 4 KiB IOMMU page isolation, and 4-way hot-sector cache.
  - [docs/engine.md](docs/engine.md) — `sm_121a` CUDA kernels, dual-domain ConnectX-7 RDMA (`TwinComm`), 11-graph CUDA Graph capture, deterministic MoE, and lossless MTP verification.
  - [docs/protocol.md](docs/protocol.md) — Binary Unix-domain socket framing between `qwenfront` and `qwengb10`.
  - [docs/experiments.md](docs/experiments.md) — Microbenchmarks, USB4 vs PCIe NVMe I/O study, ConnectX-7 RDMA study, golden checks, and full `1× GB10` & `2× GB10` benchmark tables.
- `micro/` — GB10 hardware microbenchmarks ([gb10_bench.cu](micro/gb10_bench.cu), [ple_iobench.cpp](micro/ple_iobench.cpp)).
- `engine/` — C++20/CUDA inference engine:
  - `engine/weights/` — `q4w_convert` (`--tp-size 1|2 --tp-rank 0|1`), `q4w_verify`, and page-cache-clean `Q4Weights` loader.
  - `engine/ple/` — Raw syscall `io_uring` + `O_DIRECT` / RAM `PLEStore` and `ple_test`.
  - `engine/comm/` — Dual-domain ConnectX-7 RoCE v2 `ibverbs` RDMA (`tp2.h`, `tp2.cpp`, `tp2.cu`, and `tp2_bench`).
  - `engine/kernels/` — Custom `sm_121a` kernels (`gemm_gemv.cu`, `norm_hc_ple.cu`, `deltanet.cu`, `qsa_attn.cu`, `moe.cu`, `sampler.cu`, `vision.cu`).
  - `engine/model/` — `QwenEngine` runtime, Rank 0 -> Rank 1 lockstep RPC, prefix snapshot LRU, and `golden_verify`.
  - `engine/server/` — `qwengb10` daemon (`serve`, `worker`, `bench`).
- `frontend/` — From-scratch Rust HTTP/SSE server (`qwenfront`: `serve`, `enccheck`).
- `ref/`, `golden/`, `bench/` — Offline Python streaming reference ([qwen4_ref.py](ref/qwen4_ref.py)), golden token & encoding test generator ([make_tokens.py](golden/make_tokens.py)), and benchmark suite ([bench.py](bench/bench.py)).

---

## Build, Verify & Serve

### 1. Build Engine & Front-End (`-j4`)

```bash
# C++20 / CUDA 13.0 (sm_121a) + ibverbs engine, converter, and verifiers
cmake -S engine -B engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build engine/build -j4

# Rust OpenAI-compatible HTTP/SSE front-end (offline build)
cargo build --manifest-path frontend/Cargo.toml --release --offline -j4
```

### 2. Convert Checkpoint & Verify Byte-for-Byte (`0` Bad Bytes)

`q4w_convert` auto-detects either `Qwen/Qwen4-35B-A3B` (BF16) or `Qwen/Qwen4-35B-A3B-FP8` (block-`[128, 128]` FP8 routed experts + FP8 PLE), for either single-GB10 (`--tp-size 1`, default) or twin-GB10 (`--tp-size 2 --tp-rank 0|1`):

```bash
# Single-GB10 conversion & byte-exact verification
./engine/build/weights/q4w_convert \
  --ckpt ./data/Qwen4-35B-A3B-FP8 \
  --out ./data/weights/qwen4_fp8.q4w \
  --ple ~/.cache/qwengb10/ple_ngram_fp8.bin

./engine/build/weights/q4w_verify \
  --ckpt ./data/Qwen4-35B-A3B-FP8 \
  --q4w ./data/weights/qwen4_fp8.q4w \
  --ple ~/.cache/qwengb10/ple_ngram_fp8.bin

# Twin-GB10 (TP=2) shard conversion & combined 2-rank verification
for r in 0 1; do
  ./engine/build/weights/q4w_convert \
    --ckpt ./data/Qwen4-35B-A3B-FP8 \
    --out ./data/tp2/fp8_r${r}.q4w \
    --ple ./data/tp2/ple_fp8_r${r}.bin \
    --tp-size 2 --tp-rank "$r"
done

./engine/build/weights/q4w_verify \
  --ckpt ./data/Qwen4-35B-A3B-FP8 \
  --q4w ./data/tp2/fp8_r0.q4w --ple ./data/tp2/ple_fp8_r0.bin \
  --q4w-r1 ./data/tp2/fp8_r1.q4w --ple-r1 ./data/tp2/ple_fp8_r1.bin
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

### 4. Serve on Single GB10 (`./serve.sh`)

```bash
QWEN_CKPT=./data/Qwen4-35B-A3B-FP8 \
QWEN_WEIGHTS=./data/weights/qwen4_fp8.q4w \
QWEN_PLE=~/.cache/qwengb10/ple_ngram_fp8.bin \
QWEN_PLE_RAM=1 \
./serve.sh
```

### 5. Serve on Twin GB10 over ConnectX-7 RDMA (`./serve_tp2.sh`, `TP = 2`)

Copy `qwengb10` and Rank 1's `.q4w` + `ple` shard to the peer GB10, then launch [serve_tp2.sh](serve_tp2.sh) (which starts `qwengb10 worker` on Rank 1 over SSH and runs `qwengb10 serve` + `qwenfront` on Rank 0):

```bash
QWEN_CKPT=./data/Qwen4-35B-A3B-FP8 \
QWEN_WEIGHTS=./data/tp2/fp8_r0.q4w \
QWEN_PLE=./data/tp2/ple_fp8_r0.bin \
QWEN_PEER_HOST=<rank1-ssh-host> \
QWEN_PEER_WEIGHTS=~/qwengb10_tp2/weights/fp8_r1.q4w \
QWEN_PEER_PLE=~/qwengb10_tp2/weights/ple_fp8_r1.bin \
QWEN_TP_DEV0=<rank0-rdma-dev0>   QWEN_TP_DEV1=<rank0-rdma-dev1> \
QWEN_PEER_DEV0=<rank1-rdma-dev0> QWEN_PEER_DEV1=<rank1-rdma-dev1> \
QWEN_TP_LOCAL_IP0=<rank0-ip0>    QWEN_TP_LOCAL_IP1=<rank0-ip1> \
QWEN_TP_PEER_IP0=<rank1-ip0>     QWEN_TP_PEER_IP1=<rank1-ip1> \
QWEN_PLE_RAM=1 \
./serve_tp2.sh
```

#### Example Requests

```bash
# Streaming chat completion (with per-request reasoning_effort & mtp_drafts controls)
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen4-35B-A3B-FP8",
    "messages": [{"role": "user", "content": "Write a lock-free SPSC ring buffer in C++20."}],
    "temperature": 0.0,
    "max_tokens": 512,
    "reasoning_effort": "off",
    "stream": true
  }'

# Run the full end-to-end benchmark suite against a running server
python3 bench/bench.py --base-url http://127.0.0.1:8000 --out bench_results.json
```
