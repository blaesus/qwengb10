# `qwengb10` CUDA Engine & Rust Front-End Architecture

## 1. End-to-End Stack

```
HTTP / OpenAI Client (SSE or JSON, text / tools / reasoning / base64 images)
        │
        ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ qwenfront (Rust, Tokio + Axum)                                            │
│  • Qwen4Tokenizer: hand-written 7-branch pre-tokenizer + tiktoken BPE     │
│  • Qwen4ChatEncoder: anti-injection segments, thinking modes, tool XML    │
│  • AssistantStreamParser: incremental UTF-8 + <think> + <tool_call> SSE   │
│  • Vision Processor: smart_resize + CatmullRom + 2x2 block BF16 patches   │
└───────────────────────────────────┬───────────────────────────────────────┘
                                    │ AF_UNIX binary frames (protocol.h)
                                    ▼
┌───────────────────────────────────────────────────────────────────────────┐
│ qwengb10 (C++20 + CUDA 13.0 sm_121a + Linux io_uring)                     │
│  • Q4Weights: 67.69 GiB GPU-resident kTiledBF16 + CRC32C verification     │
│  • PLEStore: 38.15 GiB O_DIRECT + io_uring + 512 MiB 4-way sector cache   │
│  • 11 Captured CUDA Graphs: main trunk (R=1..4, plain/snap) + MTP (R=1..4)│
│  • Hybrid State: 30x GatedDeltaNet (60 MiB fp32) + 11x QSA Sparse KV      │
│  • Multi-Turn Prefix Snapshots: LRU host snapshots (SSM + conv + KV)      │
└───────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Custom `sm_121a` CUDA Kernels (`engine/kernels/`)

### 2.1 `gemm_gemv.cu` — Unified-Layout Tensor-Core Linear Engine
- **Decode & MTP Verify (`rows <= 16`):** `k_gemv_tiled` maps up to 16 token rows onto the `m16` dimension of `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`! Reading weight tiles **once** for `R = 2, 3, 4` speculative verify rows makes verifying 3 MTP drafts cost almost the exact same memory bandwidth as decoding 1 token (`231.2 GB/s` vs `234.4 GB/s` on `lm_head`). Adaptive `splitk in {1, 2, 4, 8}` keeps all 48 GB10 SMs occupied even on narrow projections (`N = 256` HyperConnection low-rank down-projection).
- **Prefill (`rows > 16`):** `k_gemm_tiled` runs a 3-stage `cp.async.cg.shared.global` pipeline (`BM=64, BN=64, BK=64`, `48 KiB` dynamic shared memory, `2` CTAs/SM, L2-grouped raster `gm=4`) directly on the **exact same `kTiledBF16` weights**, with XOR bank-conflict-free shared-memory swizzling on `A`.

### 2.2 `norm_hc_ple.cu` — Group `(1+w)` RMSNorm, 4-Stream HyperConnections & MTP Fusion
- Implements `Qwen4MoeTextRMSNorm` (`(1.0f + w)` in `fp32`, supporting both per-branch `group_size = 2048` and full-stream `group_size = 8192` for `mtp.pre_fc_norm_hidden`).
- Executes the 4-stream `8192`-wide HyperConnection residual highway (`hc_norm -> down(256) -> SiLU(/4) -> up(8192) -> sigmoid branch mix`, plus `2 * sigmoid(inj / 4)` sublayer output scaling).

### 2.3 `deltanet.cu` — Register-Resident `fp32` GatedDeltaNet (30 Layers)
- `k_deltanet_conv1d`: Depthwise causal `kernel=4` convolution + `SiLU` over `8,192` QKV channels, updating `[3, 8192]` BF16 state and optional per-verify-row rollback snapshots.
- `k_deltanet_recurrent`: Grids `(4, 32) = 128` CTAs across the 32 value heads (`128 × 128` `fp32` recurrent matrix per head = `60.0 MiB` total across 30 layers). Each thread holds 32 `fp32` state elements in **registers** across all `rows` in the chunk/verify batch, performing L2 QK normalization, exponential decay `exp(g)`, delta rule `S <- exp(g)*S + k ⊗ ((v - S^T k) * beta)`, and query readout `S^T q` without touching global memory mid-chunk.
- `k_deltanet_rms_norm_gated`: Applies `w * rms_norm(v_out) * sigmoid(z)` (note `w`, not `1+w`).

### 2.4 `qsa_attn.cu` — Interleaved 3D MRoPE & Qwen Sparse Attention (10 Main + 1 MTP Layers)
- Device-driven `k_mrope_from_start_pos` (CUDA-graph safe) and `k_mrope_3d` (multimodal `[T, H, W]` positions with interleaved `[11, 11, 10]` sections over `rotary_dim = 64`, `theta = 1e7`).
- `k_qsa_compress_blocks` & `k_qsa_update_tail`: Averages every completed 4-token raw indexer key block in `fp32 -> bf16`, applies `k_layernorm`, and rotates by the **block-start (`4b`)** MRoPE `(cos, sin)`, carrying incomplete 1–3 token tails cleanly across chunks and MTP verify steps.
- `k_qsa_score_blocks` & `k_qsa_select_topk`: Computes `sum_{h=0..3} relu(dot(iq_h, ik_blk)) / sqrt(128)` and selects exact top-512 blocks (`2,048` tokens + `0..3` tail tokens) when sequence length exceeds `2,048` (taking the fast exact dense path when `<= 2,048`).
- `k_qsa_sparse_attn`: 4-warp online-softmax GQA (`16 Q : 2 KV`, `head_dim = 256`) + per-element output `sigmoid` gate.

### 2.5 `moe.cu` — Deterministic Zero-Atomic 256-Expert Sparse MoE (BF16 & Block-128 FP8)
- Fuses `shared_expert.{gate,up}_proj` + router `gate` + `shared_expert_gate` into one `kSharedMix` GEMV/GEMM.
- `k_moe_router_topk`: Single-warp `fp32` softmax + top-8 selection + `norm_topk_prob` normalization.
- **Native Block-`[128, 128]` FP8 Mode (`run_sparse_moe_fp8`):** `k_quantize_act_fp8_128` dynamically quantizes `[1, 128]` BF16 input/intermediate blocks to `e4m3fn` (`cvt.rn.satfinite.e4m3x2.f32`), and `k_moe_{gate_up,down}_{grouped,prefill}_fp8` execute `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` directly on permute-free `8 × 128` (`1,024 B`) `kTiledFP8` tiles, scaling each 128-wide `K` block in `fp32` by `scale_a * weight_scale_inv` (`0 / 61,440` bit-mismatches between decode and prefill!).
- **Decode/Verify (`rows <= 16`):** `k_moe_group_decode` deduplicates active experts across all `R` verify rows on device (`*d_num_active`, CUDA-graph safe!) so shared experts across `t, t+1, ...` are read from LPDDR5X **only once**, writing each `(r, k_slot)` output to `exp_down_out[(r * 8 + k_slot) * H]`.
- **Prefill (`rows > 16`):** `k_moe_prefill_bucket` builds CSR expert offsets on GPU and runs batched `m16n8k16` tiles over 16-token chunks per expert.
- **Deterministic Combine:** `k_moe_combine` sums `shared_expert + sum_{k=0..7} w[r,k] * exp[r,k]` in exact fixed order `k = 0..7` with `uint4` loads/stores — **zero `atomicAdd` contention** and **100% bit-exact invariance** across CUDA graphs, eager execution, and MTP `k = 0..3`.

### 2.6 `sampler.cu` — Exact Lossless MTP Speculative Verification
- Supports greedy (`temperature == 0`), `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, and `repetition_penalty` with stateless Philox-style 64-bit counter RNG.
- `verify_speculative_step`: Implements exact greedy matching (`argmax(target_j) == draft_j`) for `T = 0` and exact rejection sampling (`u < min(1, p_target / p_draft)`, resampling from `normalize(max(0, p_target - p_draft))` on first rejection, or sampling bonus token `k + 1` from `p_target[k]` if all `k` drafts accept) for `T > 0`.
- When `acc < k`, `QwenEngine::restore_verify_snapshot(acc)` restores the exact post-row-`acc` `GatedDeltaNet` (`fp32` SSM + `conv1d`), `PLE` (`state_9` + 2-token `ple_ctx`), and `QSA` tail states via a `61.6 MiB` GPU->GPU copy (`~0.26 ms`), **never re-running the 40-layer trunk**.

---

## 3. Twin-GB10 (`TP = 2`) ConnectX-7 RoCE v2 Collectives (`engine/comm/`)

- **Zero-Relay Dual-Domain RDMA (`TwinComm`):** Allocates a single triple-buffered (`kTpSlots = 3`) pinned region on the host NUMA node via CUDA Driver API `cuMemCreate` (`CU_MEM_LOCATION_TYPE_HOST_NUMA`), mapped into GPU and CPU virtual address spaces at one address and registered on both PCIe x4 Gen5 functions of the ConnectX-7 NIC (`ibv_reg_mr` without relaxed ordering).
- **100% CUDA-Graph-Capturable Device Collectives (`tp2.cu`):**
  - `tp2_allreduce_bf16`: For decode/verify (`nbytes <= 16 KiB`), a **single 256-thread CTA** writes `send[s % 3]`, rings the CPU proxy doorbell via `st.release.sys.global.u64`, spins on both domain arrival flags (`ld.acquire.sys.global.u64`), loads `src[0]` and `src[1]` with `ld.global.cv` (`__ldcv`) to bypass stale L1/L2 lines across slot reuse, and sums `(Rank 0 + Rank 1)` in fixed FP32 order before rounding to BF16 (`6.51 µs` at `4 KiB`, `8.74 µs` at `12 KiB`).
  - `tp2_allgather_rows_bf16`: Concatenates `[rows, half_cols]` from Rank 0 and Rank 1 into `[rows, 2 * half_cols]` for Layer 1's 8-head PLE shards (`half_cols = 1024`) and `lm_head` (`half_cols = 124,160`, `24.52 µs` at `1` row).
  - Payloads `>= 4 KiB` stripe `[0, h)` on PCIe domain 0 and `[h, n)` on PCIe domain 1 simultaneously after an AArch64 `dmb osh` barrier on the pinned Cortex-X925 proxy thread (`16.97 GB/s` per direction = `33.94 GB/s` bidirectional on `8 MiB` prefill chunks).
- **Autonomous Lockstep Worker (`qwengb10 worker`):** Rank 0 broadcasts compact control-plane commands (`kResetSession`, `kSetOptions`, `kGenerate`, `kDebugPrefill`, `kShutdown`) over the TCP bootstrap socket; because every collective reduces in fixed `(0, 1)` FP32 order and both ranks run deterministic Philox sampling with identical nonces, Rank 0 and Rank 1 execute identical prefill chunks, MTP drafts, speculative verifications, and prefix-cache restores in lockstep.
