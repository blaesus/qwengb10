# Qwen4-35B-A3B Exact Mathematical Specification

Derived directly from `Qwen/Qwen4-35B-A3B` (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`), upstream `transformers` `modeling_qwen4_moe.py`, `encoding_qwen4.py`, `tokenization_qwen4.py`, `processing_qwen4.py`, and `sglang` `qwen4_exp_mtp.py`.

## 1. Dimensions & Constants

- `vocab_size = 248320` (`248044` tiktoken BPE base tokens + `276` special/reserved tokens `248044..248319`)
  - `<|endoftext|> = 248044` (`text_config.bos_token_id = 248044`, `text_config.eos_token_id = 248044`, PLE boundary token)
  - `<|im_start|> = 248045`, `<|im_end|> = 248046` (`generation_config.eos_token_id = [248046, 248044]`)
  - `<|vision_start|> = 248053`, `<|vision_end|> = 248054`, `<|image_pad|> = 248056`, `<|video_pad|> = 248057`
  - `<tool_call> = 248058`, `</tool_call> = 248059`, `<think> = 248068`, `</think> = 248069`
- `hidden_size = 2048`, `hc_count = 4`, `hc_hidden_size = 8192`, `hc_lowrank = 256`, `rms_norm_eps = 1e-6`
- `num_hidden_layers = 40`:
  - `linear_attention` (`Qwen4MoeTextGatedDeltaNet`): 30 layers (`layer_idx % 4 != 3`)
  - `indexed_attention` (`Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer`): 10 layers (`layer_idx in {3,7,11,15,19,23,27,31,35,39}`)
  - `ple_layer_ids = [2]` (1-indexed -> **0-indexed `layer_idx = 1`** has `Qwen4MoeTextPLELayer`)
- `MoE`: `num_experts = 256`, `num_experts_per_tok = 8`, `norm_topk_prob = True`, `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512`
- `MTP`: 1 layer (`mtp.layers.0`, `indexed_attention` + 256-expert MoE, `ple_layer_ids = []`), sharing `embed_tokens` and `lm_head`.

## 2. Norms & Activations

### `Qwen4MoeTextRMSNorm(D, group_size=G, eps=1e-6)` (Gemma-style `1 + w` in fp32!)
Given `x` of BF16 `[..., D]` and BF16 `weight[D]`:
1. Cast `x_f = float32(x)`. If `group_size = G` is set, reshape last dim to `[D/G, G]`; compute `var = mean(x_f^2, dim=-1, keepdim=True)` per group; `y_f = x_f * rsqrt(var + 1e-6)`, flattened back to `D`.
2. Multiply in **fp32** before casting back: `out = bfloat16(y_f * (1.0f + float32(weight)))`.

### `Qwen4MoeTextRMSNormGated(D=128, eps=1e-6, activation="sigmoid")` (used in `linear_attn.norm`)
Note from `config.json`: `"output_gate_type": "sigmoid"`, and `linear_attn.norm.weight` is initialized around `1.0` (standard RMSNorm weight, NOT `1 + w`!):
1. `h_f = float32(h)` (`[..., 128]`), `var = mean(h_f^2, dim=-1, keepdim=True)`
2. `h_norm = weight * bfloat16(h_f * rsqrt(var + 1e-6))` (BF16 multiply -> promoted in PyTorch if needed, wait: both `weight` and `bfloat16(...)` are BF16 so `h_norm` is BF16)
3. `gate_act = sigmoid(float32(z))` (fp32!)
4. `out = bfloat16(float32(h_norm) * gate_act)`.

## 3. HyperConnections (`Qwen4MoeTextGatedResidual`)

The residual stream across layers 0..39 has width `hc_count * hidden_size = 8192`:
- Initialization before layer 0: `h = inputs_embeds.repeat(1, 1, 4)` (`[B, S, 8192]`).
- For each sublayer (`attn_hyper_connection` and `mlp_hyper_connection`, `use_combine=True`):
  1. `h_norm = hc_norm(h)` (`group_size = 2048`, `1 + w`).
  2. `u = silu(linear(h_norm, input_mix_weight_down) / 4.0)` (`[256]`, note `/ 4` on BF16 output of linear, then SiLU).
  3. `mix_w = sigmoid(linear(u, input_mix_weight_up))` (`[8192]`, reshaped `[4, 2048]`).
  4. `mixed_in = mean(mix_w * h_norm.view(4, 2048), dim=0)` (`[2048]`, passed into attention or MoE).
  5. `inj_w = 2.0 * sigmoid(linear(h_norm, block_inject_weight) / 4.0)` (`[4]`).
  6. After sublayer produces `sub_out` (`[2048]`): `h_next = h + (sub_out.unsqueeze(0) * inj_w.unsqueeze(1)).flatten()` (`[8192]`).
- Final mixer after layer 39 (`hyper_connection_mixer`, `use_combine=False`): runs steps 1–4 only, returning `last_hidden_state` (`[2048]`), while preserving `hc_hidden_states` (`[8192]`) before the mixer for `MTP`!

## 4. Per-Layer N-Gram Embedding (`PLE`, `layer_idx = 1` only)

Runs at the **start** of `layer_idx = 1` (`h = h + ple(h, ple_input_ids)`), BEFORE `layers[1].attn_hyper_connection`:
1. **Token history & EOS boundary reset:**
   - `eos_id = 248044`. When any multimodal input overrides embeddings, `ple_input_ids` keeps the original `input_ids` (`248056` for image pads, etc.).
   - Prepend the previous 2 tokens (`context_len = 2`, initialized to `[248044, 248044]` at sequence start).
   - For `shift in {0, 1, 2}`: `t_s[p]` is `token[p - shift]`, EXCEPT if `token[q] == 248044` for any `p - shift <= q < p` (or `p - shift < 0`), in which case `t_s[p] = 248044`. (Equivalently: track distance since last `248044`; if `dist < shift`, substitute `248044`!)
2. **Multi-head prime hashing (`16` heads, `128` BF16 dims/head = `2048` total):**
   - `layer_multipliers` (`int64[3]` from checkpoint buffer, derived with `seed=1234, ple_layer_index=0`): `m[0], m[1], m[2]`.
   - Heads `0..7` (bigrams, `ngram=2`): `mix2 = (t_0 * m[0]) ^ (t_1 * m[1])` (64-bit signed/two's-complement wrap in PyTorch `int64`, wait: let's verify non-negative `remainder` in Python/PyTorch `torch.remainder` on signed `int64`! Because `t_s <= 248320` and `m[i] <= MAX_INT64 // 248320`, `t_s * m[i]` is ALWAYS in `[0, MAX_INT64]` — non-negative `int64`, so `xor` of two non-negative `int64`s has sign bit `0` and is ALWAYS non-negative!!).
   - Heads `8..15` (trigrams, `ngram=3`): `mix3 = mix2 ^ (t_2 * m[2])` (also non-negative `int64`!).
   - Head `h` row index: `row[h] = head_offsets[h] + (mix % head_vocab_sizes[h])`, where `head_vocab_sizes` are the first 16 primes `>= 10,000,000`.
   - Gather 16 rows of 128 BF16 from `ngram_embedding` and concatenate -> `emb` (`[2048]` BF16).
3. **Stream gating & dilated short conv:**
   - `k = norm_key(key_proj(emb)).view(4, 2048)` (`norm_key` has `group_size=2048`)
   - `v = value_proj(emb)` (`[2048]`)
   - `q = norm_query(h).view(4, 2048)` (`norm_query` has `group_size=2048`)
   - `gate = sum(k * q, dim=-1, keepdim=True) / sqrt(2048)` (`[4, 1]`)
   - Signed sqrt: `gate = sqrt(max(abs(gate), 1e-6)) * sign(gate)`
   - `gv = (sigmoid(gate) * v.unsqueeze(0)).view(8192)`
   - `gv_norm = norm_conv(gv)` (`group_size=2048`)
   - Depthwise causal dilated conv1d (`kernel_size=4, dilation=3, state_len=9`, SiLU):
     `sc[t] = silu(w[0]*gv_norm[t-9] + w[1]*gv_norm[t-6] + w[2]*gv_norm[t-3] + w[3]*gv_norm[t])` (zero-padded for `t - 3k < 0`)
   - Return `gv + sc` (`[8192]`).

## 5. Gated DeltaNet (`Qwen4MoeTextGatedDeltaNet`, 30 layers)

Input `x` (`[2048]`):
1. `qkv = in_proj_qkv(x)` (`[8192]`), `z = in_proj_z(x)` (`[4096]`), `b = in_proj_b(x)` (`[32]`), `a = in_proj_a(x)` (`[32]`).
2. Depthwise causal `conv1d` (`channels=8192, kernel=4, dilation=1, state_len=3`) with `silu` activation -> split into `q [16, 128]`, `k [16, 128]`, `v [32, 128]`.
3. Expand `q, k` via `repeat_interleave(2, dim=head)` so each QK head `h // 2` serves value heads `2*h_k` and `2*h_k + 1` (`32` heads total).
4. In `fp32`:
   - `q = l2norm(float32(q), eps=1e-6) / sqrt(128.0)`
   - `k = l2norm(float32(k), eps=1e-6)`
   - `v = float32(v)`
   - `beta = sigmoid(float32(b))` (`[32]`)
   - `g = -exp(float32(A_log)) * softplus(float32(a) + float32(dt_bias))` (`[32]`, <= 0)
5. Recurrent state `S` (`[32, 128, 128]` in `fp32`, `S[h, i_k, i_v]`):
   - Per token `t`:
     - `S = S * exp(g[h])`
     - `kv_mem[i_v] = sum_{i_k} S[i_k, i_v] * k[i_k]`
     - `delta[i_v] = (v[i_v] - kv_mem[i_v]) * beta[h]`
     - `S[i_k, i_v] += k[i_k] * delta[i_v]`
     - `o_f[i_v] = sum_{i_k} S[i_k, i_v] * q[i_k]`
   - Cast `o = bfloat16(o_f)` (`[32, 128]`).
   - (In prefill, `torch_chunk_gated_delta_rule` with `chunk_size=64` computes the mathematically equivalent UT-transformed block recurrence on tensor cores.)
6. `o = norm(o, z.view(32, 128)).view(4096)` (`Qwen4MoeTextRMSNormGated` with `sigmoid` gate).
7. `out = out_proj(o)` (`[2048]`).

## 6. Interleaved MRoPE & Qwen Sparse Attention (`Qwen4MoeTextAttention`, 10 + 1 layers)

### Interleaved 3D MRoPE (`rotary_dim = 64`, `rope_theta = 10,000,000`, `mrope_section = [11, 11, 10]`)
- `inv_freq[i] = 1.0 / (10000000.0 ** (2*i / 64.0))` for `i = 0..31`.
- Given 3D `pos_ids[3]` (`T, H, W`; all equal to `pos` for pure text):
  - `freq_d[i] = pos_ids[d] * inv_freq[i]` for `d in {0,1,2}`, `i in 0..31`.
  - Interleave into `f[0..31]`: start with `f = freq_0`; overwrite `f[1, 4, 7, ..., 31]` (11 slots: `1 + 3*m` for `m=0..10`) with `freq_1`; overwrite `f[2, 5, 8, ..., 29]` (10 slots: `2 + 3*m` for `m=0..9`) with `freq_2` (`f[30]` stays `freq_0[30]`, `f[31]` is `freq_1[31]`!).
  - `cos = bf16(concat(cos(f), cos(f)))` (`[64]`), `sin = bf16(concat(sin(f), sin(f)))` (`[64]`).
  - `rotate_half` on `x[0..63]`: `[-x[32..63], x[0..31]]`, leaving `x[64..D-1]` untouched!

### QSA Block-4 Indexer (`Qwen4MoeTextQSAIndexer`)
- `qk = index_qk_proj(x)` (`[640]`) -> `q_idx [4, 128]`, `k_raw [128]`.
- `q_idx = apply_rope(q_layernorm(q_idx), cos[p], sin[p])` (`[4, 128]`).
- For each complete 4-token block `b` (`tokens 4b .. 4b+3`):
  - `k_blk[b] = apply_rope(k_layernorm(bf16(mean_{j=0..3} float32(k_raw[4b+j]))), cos[4b], sin[4b])` (`[128]`).
- For query at 0-based position `p` (`complete_groups = (p + 1) // 4`):
  - For `b in 0 .. complete_groups - 1`:
    `score[b] = sum_{h=0..3} max(0.0f, dot(float32(q_idx[h]), float32(k_blk[b]))) / sqrt(128.0f)`.
  - Select top `min(512, complete_groups)` blocks -> expand each block `b` to `[4b, 4b+1, 4b+2, 4b+3]`, plus incomplete tail `[4 * complete_groups .. p]`!
  - Note: whenever `complete_groups <= 512` (i.e. `p < 2051`), EVERY complete block `0 .. complete_groups - 1` plus the tail is selected, which equals **all causal positions `0 .. p`**!

### Gated GQA Attention
- `q_proj(x)` (`[8192]`) is viewed as `[16, 512]` and chunked in half along the last dim (`[16, 256]` each!! Note line 1440: `self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2)` chunked into 2 along `dim=-1` -> for each head `h in 0..15`, rows `512*h .. 512*h+255` are `query_states[h]`, and rows `512*h+256 .. 512*h+511` are `gate[h]`!!).
- `q = apply_rope(q_norm(q), cos, sin)` (`[16, 256]`), `k = apply_rope(k_norm(k_proj(x)), cos, sin)` (`[2, 256]`), `v = v_proj(x)` (`[2, 256]`).
- GQA group size `8`: query heads `0..7` attend to KV head `0`, query heads `8..15` attend to KV head `1`, over the selected QSA indices, `scaling = 1 / sqrt(256) = 1/16`, `fp32` softmax.
- `attn_out = o_proj(attn_out.view(4096) * sigmoid(gate.view(4096)))` (`[2048]`).

## 7. Sparse MoE (`Qwen4MoeTextSparseMoeBlock`, 40 + 1 layers)

Input `x` (`[2048]`):
1. Router: `logits = linear(x, gate.weight)` (`[256]`), `probs = softmax(float32(logits))`, `top_val, top_idx = topk(probs, 8)`, `weights = bf16(top_val / sum(top_val))` (`[8]`).
2. Routed experts (`e = top_idx[j]`):
   - `gu = linear(x, experts.gate_up_proj[e])` (`[1024]`), split into `gate [512]`, `up [512]`.
   - `inter = silu(gate) * up` (`[512]`).
   - `y_e = linear(inter, experts.down_proj[e]) * weights[j]` (`[2048]`).
3. Shared expert:
   - `sh = shared_expert.down_proj(silu(shared_expert.gate_proj(x)) * shared_expert.up_proj(x))` (`[2048]`).
   - `sh_gated = sigmoid(shared_expert_gate(x)) * sh`.
4. `out = sum_{j=0..7} y_{top_idx[j]} + sh_gated`.

## 8. Multi-Token Prediction (`MTP`)

Given token `tok_{t+1}` (embedding `e_{t+1} = embed_tokens(tok_{t+1})` `[2048]`) and previous step's unmixed `hc_t` (`[8192]` from layer 39, or from `mtp.layers.0` on chained drafts `k >= 2`):
1. `e_proj = mtp.fc_embedding(mtp.pre_fc_norm_embedding(e_{t+1}))` (`[2048]`, `1 + w` norm, `group_size=None`).
2. `h_norm = mtp.pre_fc_norm_hidden(hc_t)` (`[8192]`, `1 + w` norm over all `8192`, `group_size=None`!).
3. `h_proj = mtp.fc_hidden(h_norm.view(4, 2048))` (`[4, 2048]`).
4. `mtp_in = (e_proj.unsqueeze(0) + h_proj).view(8192)`.
5. `mtp_hc_out = mtp.layers[0](mtp_in, pos = t + 1)` (`[8192]`, QSA + MoE).
6. `mtp_hidden = mtp.hyper_connection_mixer(mtp_hc_out)` (`[2048]`).
7. `mtp_logits = lm_head(mtp_hidden)` (`[248320]`).
