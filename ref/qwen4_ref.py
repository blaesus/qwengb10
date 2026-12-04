#!/usr/bin/env python3
"""Streaming, low-RSS exact reference for Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration + MTP).

Loads one layer at a time via safetensors mmap / direct pread for PLE n-gram rows so the full
105.8 GiB checkpoint runs on a single GB10 in < 4 GiB peak memory while dumping per-layer
golden activations, router top-8 selections, QSA top-k indices, logits, and teacher-forced MTP drafts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def _nth_prime_after(start: int, count: int) -> int:
    p = start
    for _ in range(count):
        p += 1
        while not _is_prime(p):
            p += 1
    return p


class SafetensorReader:
    """Lazy tensor reader with direct pread support for huge sharded embeddings (PLE)."""

    def __init__(self, ckpt_dir: str | Path, device: str = "cuda"):
        self.ckpt_dir = Path(ckpt_dir)
        self.device = torch.device(device)
        idx_file = self.ckpt_dir / "model.safetensors.index.json"
        if idx_file.exists():
            self.weight_map = json.loads(idx_file.read_text())["weight_map"]
        else:
            st = self.ckpt_dir / "model.safetensors"
            with safe_open(str(st), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self._headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _get_header(self, shard_name: str) -> tuple[int, dict[str, Any]]:
        if shard_name not in self._headers:
            p = self.ckpt_dir / shard_name
            with open(p, "rb") as fp:
                n = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(n))
            self._headers[shard_name] = (8 + n, hdr)
        return self._headers[shard_name]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get(self, name: str, device: torch.device | str | None = None) -> torch.Tensor:
        dev = self.device if device is None else torch.device(device)
        shard = self.weight_map[name]
        with safe_open(str(self.ckpt_dir / shard), framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
        return t.to(dev)

    def gather_ple_rows(self, row_ids: torch.Tensor, prefix: str, split_parts: int, head_dim: int) -> torch.Tensor:
        """Read specific 128-BF16 rows from sharded ngram_embedding without mapping 38 GiB."""
        flat = row_ids.reshape(-1).cpu().tolist()
        # Determine rows per shard from shard_0 header
        k0 = f"{prefix}.shard_0.weight"
        s0 = self.weight_map[k0]
        _, h0 = self._get_header(s0)
        rows_per_shard = h0[k0]["shape"][0]
        is_fp8 = h0[k0]["dtype"] == "F8_E4M3"
        row_bytes = head_dim if is_fp8 else head_dim * 2

        out_bytes = bytearray(len(flat) * row_bytes)
        fds: dict[str, int] = {}
        try:
            for idx, r in enumerate(flat):
                part = r // rows_per_shard
                local_r = r % rows_per_shard
                tname = f"{prefix}.shard_{part}.weight"
                sname = self.weight_map[tname]
                data_base, hdr = self._get_header(sname)
                off0 = hdr[tname]["data_offsets"][0]
                if sname not in fds:
                    fds[sname] = os.open(str(self.ckpt_dir / sname), os.O_RDONLY)
                byte_off = data_base + off0 + local_r * row_bytes
                chunk = os.pread(fds[sname], row_bytes, byte_off)
                out_bytes[idx * row_bytes : (idx + 1) * row_bytes] = chunk
        finally:
            for fd in fds.values():
                os.close(fd)

        if is_fp8:
            t8 = torch.frombuffer(memoryview(out_bytes), dtype=torch.float8_e4m3fn).clone()
            t = t8.view(*row_ids.shape, head_dim).to(self.device).to(torch.bfloat16)
            ws_key = f"{prefix}.weight_scale"
            if self.has(ws_key):
                t = t * self.get(ws_key)
            return t
        t = torch.frombuffer(memoryview(out_bytes), dtype=torch.bfloat16).clone()
        return t.view(*row_ids.shape, head_dim).to(self.device)


def rms_norm_1p(x: torch.Tensor, weight: torch.Tensor, group_size: int | None = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    if group_size is not None:
        xf = xf.reshape(*xf.shape[:-1], -1, group_size)
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if group_size is not None:
        out = out.flatten(-2)
    out = out * (1.0 + weight.float())
    return out.type_as(x)


def rms_norm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, activation: str, eps: float = 1e-6) -> torch.Tensor:
    dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    xn = weight * (xf * torch.rsqrt(var + eps)).to(dtype)
    gf = gate.float()
    ga = torch.sigmoid(gf) if activation == "sigmoid" else F.silu(gf)
    return (xn * ga).to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> torch.Tensor:
    c = cos.unsqueeze(unsqueeze_dim)
    s = sin.unsqueeze(unsqueeze_dim)
    rdim = c.shape[-1]
    xr, xn = x[..., :rdim], x[..., rdim:]
    xr = (xr * c) + (rotate_half(xr) * s)
    return torch.cat([xr, xn], dim=-1)


def compute_mrope_cos_sin(
    position_ids: torch.Tensor, head_dim: int, partial_factor: float, theta: float, mrope_section: list[int], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    # position_ids: [3, B, S]
    dim = int(head_dim * partial_factor)
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=position_ids.device) / dim))
    freqs = position_ids.float()[..., None] * inv_freq
    cos = freqs.cos()
    sin = freqs.sin()

    def recompose(f: torch.Tensor) -> torch.Tensor:
        out = f[0].clone()
        for d, offset in enumerate((1, 2), start=1):
            length = mrope_section[d] * 3
            out[..., offset:length:3] = f[d, ..., offset:length:3]
        return torch.cat((out, out), dim=-1)

    return recompose(cos).to(dtype), recompose(sin).to(dtype)


def gated_residual(
    hyper_in: torch.Tensor,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inj: torch.Tensor | None,
    hc_count: int,
    hidden_size: int,
    eps: float,
):
    h_norm = rms_norm_1p(hyper_in, w_norm, group_size=hidden_size, eps=eps)
    u = F.silu(F.linear(h_norm, w_down) / hc_count)
    mix_w = torch.sigmoid(F.linear(u, w_up)).unflatten(-1, (hc_count, hidden_size))
    mixed = (mix_w * h_norm.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    if w_inj is None:
        return mixed
    inj_w = 2.0 * torch.sigmoid(F.linear(h_norm, w_inj) / hc_count)
    return mixed, hyper_in, inj_w


def ple_forward(
    hyper_in: torch.Tensor,
    ple_input_ids: torch.Tensor,
    reader: SafetensorReader,
    prefix: str,
    tcfg: dict[str, Any],
) -> torch.Tensor:
    B, S = ple_input_ids.shape
    hidden_size = tcfg["hidden_size"]
    hc_count = tcfg["hc_count"]
    eps = tcfg["rms_norm_eps"]
    ngram_size = tcfg["ngram_size"]
    heads_per_ngram = tcfg["heads_per_ngram"]
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    head_dim = tcfg["ple_embed_dim"] // ngram_heads
    eos_id = tcfg["eos_token_id"][0] if isinstance(tcfg["eos_token_id"], list) else tcfg["eos_token_id"]

    prev = ple_input_ids.new_full((B, ngram_size - 1), eos_id)
    tok_hist = torch.cat([prev, ple_input_ids.long()], dim=-1)
    L = tok_hist.shape[1]
    pos = torch.arange(L, device=tok_hist.device, dtype=torch.long)
    eos_pos = torch.where(tok_hist == eos_id, pos, -1)
    prev_eos_inc = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat([eos_pos.new_full((B, 1), -1), prev_eos_inc[:, :-1]], dim=1)
    seg_start = prev_eos + 1

    shifted = []
    for sh in range(ngram_size):
        if sh == 0:
            shifted.append(tok_hist)
        else:
            pos_in_seg = pos.unsqueeze(0) - seg_start
            src = pos - sh
            gather_p = src.clamp_min(0).unsqueeze(0).expand(B, -1)
            val = tok_hist.gather(1, gather_p)
            valid = (pos_in_seg >= sh) & (src.unsqueeze(0) >= 0)
            shifted.append(torch.where(valid, val, tok_hist.new_full((), eos_id)))

    mult = reader.get(f"{prefix}.ple_embedding.layer_multipliers", device=tok_hist.device)
    vocab_base = tcfg["ngram_vocab_size_base"]
    sizes = [_nth_prime_after(vocab_base - 1, h + 1) for h in range(ngram_heads)]
    offsets = []
    acc = 0
    for sz in sizes:
        offsets.append(acc)
        acc += sz
    sizes_t = torch.tensor(sizes, dtype=torch.long, device=tok_hist.device)
    offsets_t = torch.tensor(offsets, dtype=torch.long, device=tok_hist.device)

    blocks = []
    for ng in range(2, ngram_size + 1):
        s_idx = (ng - 2) * heads_per_ngram
        e_idx = s_idx + heads_per_ngram
        mixed = shifted[0] * mult[0]
        for p_i in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p_i] * mult[p_i])
        rem = torch.remainder(mixed.unsqueeze(-1), sizes_t[s_idx:e_idx].view(1, 1, -1))
        blocks.append(rem + offsets_t[s_idx:e_idx].view(1, 1, -1))
    ngram_ids = torch.cat(blocks, dim=-1)[:, -S:]  # [B, S, 16]

    emb = reader.gather_ple_rows(
        ngram_ids, f"{prefix}.ple_embedding.ngram_embedding", tcfg["split_ngram_parts"], head_dim
    ).flatten(-2)

    w_kp = reader.get(f"{prefix}.key_proj.weight")
    w_vp = reader.get(f"{prefix}.value_proj.weight")
    w_nk = reader.get(f"{prefix}.norm_key.weight")
    w_nq = reader.get(f"{prefix}.norm_query.weight")
    w_nc = reader.get(f"{prefix}.norm_conv.weight")
    w_cv = reader.get(f"{prefix}.conv1d.weight")  # [8192, 1, 4]

    k_norm = rms_norm_1p(F.linear(emb, w_kp), w_nk, group_size=hidden_size, eps=eps).unflatten(-1, (hc_count, hidden_size))
    val = F.linear(emb, w_vp)
    q_norm = rms_norm_1p(hyper_in, w_nq, group_size=hidden_size, eps=eps).unflatten(-1, (hc_count, hidden_size))
    gate = (k_norm * q_norm).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
    gv_norm = rms_norm_1p(gv, w_nc, group_size=hidden_size, eps=eps)

    # Dilated causal conv1d
    dilation = ngram_size
    ksize = tcfg["ple_conv_kernel_size"]
    pad = (ksize - 1) * dilation
    x_c = gv_norm.transpose(1, 2).to(w_cv.dtype)
    sc = F.conv1d(x_c, w_cv, bias=None, padding=pad, groups=hc_count * hidden_size, dilation=dilation)[:, :, :S]
    sc = F.silu(sc).to(gv.dtype).transpose(1, 2)
    return gv + sc


def linear_attn_forward(
    x: torch.Tensor, reader: SafetensorReader, prefix: str, tcfg: dict[str, Any], chunked: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, _ = x.shape
    nk = tcfg["linear_num_key_heads"]
    nv = tcfg["linear_num_value_heads"]
    dk = tcfg["linear_key_head_dim"]
    dv = tcfg["linear_value_head_dim"]
    kdim = nk * dk
    vdim = nv * dv
    eps = tcfg["rms_norm_eps"]
    gate_type = tcfg.get("output_gate_type") or tcfg["hidden_act"]

    w_qkv = reader.get(f"{prefix}.in_proj_qkv.weight")
    w_z = reader.get(f"{prefix}.in_proj_z.weight")
    w_b = reader.get(f"{prefix}.in_proj_b.weight")
    w_a = reader.get(f"{prefix}.in_proj_a.weight")
    w_conv = reader.get(f"{prefix}.conv1d.weight")
    dt_bias = reader.get(f"{prefix}.dt_bias")
    A_log = reader.get(f"{prefix}.A_log")
    w_norm = reader.get(f"{prefix}.norm.weight")
    w_out = reader.get(f"{prefix}.out_proj.weight")

    mixed_qkv = F.linear(x, w_qkv).transpose(1, 2)
    pad = w_conv.shape[-1] - 1
    mixed_qkv = F.conv1d(mixed_qkv, w_conv, bias=None, padding=pad, groups=kdim * 2 + vdim)[:, :, :S]
    mixed_qkv = F.silu(mixed_qkv).to(x.dtype).transpose(1, 2)

    q, k, v = torch.split(mixed_qkv, [kdim, kdim, vdim], dim=-1)
    q = q.view(B, S, nk, dk)
    k = k.view(B, S, nk, dk)
    v = v.view(B, S, nv, dv)
    z = F.linear(x, w_z).view(B, S, nv, dv)
    beta = F.linear(x, w_b).sigmoid()
    a = F.linear(x, w_a)
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)

    if nk != nv:
        q = q.repeat_interleave(nv // nk, dim=2)
        k = k.repeat_interleave(nv // nk, dim=2)

    qf, kf, vf, bf, gf = [t.transpose(1, 2).float().contiguous() for t in (q, k, v, beta, g)]
    qf = (qf * torch.rsqrt((qf * qf).sum(-1, keepdim=True) + 1e-6)) * (dk ** -0.5)
    kf = kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)

    if not chunked or S == 1:
        state = torch.zeros((B, nv, dk, dv), dtype=torch.float32, device=x.device)
        out = torch.zeros_like(vf)
        for t in range(S):
            state = state * gf[:, :, t].exp()[..., None, None]
            kv_mem = (state * kf[:, :, t].unsqueeze(-1)).sum(dim=-2)
            delta = (vf[:, :, t] - kv_mem) * bf[:, :, t].unsqueeze(-1)
            state = state + kf[:, :, t].unsqueeze(-1) * delta.unsqueeze(-2)
            out[:, :, t] = (state * qf[:, :, t].unsqueeze(-1)).sum(dim=-2)
    else:
        cs = 64
        pad_sz = (cs - S % cs) % cs
        q_p, k_p, v_p = (F.pad(t, (0, 0, 0, pad_sz)) for t in (qf, kf, vf))
        b_p, g_p = (F.pad(t, (0, pad_sz)) for t in (bf, gf))
        vb = v_p * b_p.unsqueeze(-1)
        kb = k_p * b_p.unsqueeze(-1)
        q_c, k_c, kb_c, vb_c = [t.view(B, nv, -1, cs, t.shape[-1]) for t in (q_p, k_p, kb, vb)]
        g_c = g_p.view(B, nv, -1, cs)
        upper = torch.ones(cs, cs, dtype=torch.bool, device=x.device).triu(1)
        cum_g = g_c.cumsum(dim=3)
        pw = (cum_g.unsqueeze(4) - cum_g.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
        ut = (kb_c @ k_c.transpose(-1, -2)) * pw
        intra = (q_c @ k_c.transpose(-1, -2)) * pw
        dec_kb = kb_c * cum_g.exp().unsqueeze(-1)
        u_val = torch.linalg.solve_triangular(ut, vb_c, upper=False, unitriangular=True)
        k_cum = torch.linalg.solve_triangular(ut, dec_kb, upper=False, unitriangular=True)
        state = torch.zeros((B, nv, dk, dv), dtype=torch.float32, device=x.device)
        out_c = torch.zeros_like(u_val)
        q_c = q_c * cum_g.exp().unsqueeze(-1)
        k_c = k_c * (cum_g[..., -1:] - cum_g).exp().unsqueeze(-1)
        c_dec = cum_g[..., -1].exp()[..., None, None]
        for i in range(q_c.shape[2]):
            v_new = u_val[:, :, i] - k_cum[:, :, i] @ state
            out_c[:, :, i] = (q_c[:, :, i] @ state) + (intra[:, :, i] @ v_new)
            state = state * c_dec[:, :, i] + k_c[:, :, i].transpose(-1, -2) @ v_new
        out = out_c.reshape(B, nv, -1, dv)[:, :, :S]

    core = out.transpose(1, 2).contiguous().to(x.dtype)
    core = rms_norm_gated(core.view(-1, dv), z.view(-1, dv), w_norm, gate_type, eps=eps).view(B, S, vdim)
    return F.linear(core, w_out), state


def qsa_attn_forward(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    reader: SafetensorReader,
    prefix: str,
    tcfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    B, S, _ = x.shape
    nh = tcfg["num_attention_heads"]
    nkv = tcfg["num_key_value_heads"]
    hd = tcfg["head_dim"]
    eps = tcfg["rms_norm_eps"]
    inh = tcfg["indexer_n_heads"]
    ikv = tcfg["indexer_kv_heads"]
    ihd = tcfg["indexer_head_dim"]
    budget = tcfg["indexer_budget"]
    grp = tcfg["indexer_compress_ratio"]

    w_q = reader.get(f"{prefix}.q_proj.weight")
    w_k = reader.get(f"{prefix}.k_proj.weight")
    w_v = reader.get(f"{prefix}.v_proj.weight")
    w_o = reader.get(f"{prefix}.o_proj.weight")
    w_qn = reader.get(f"{prefix}.q_norm.weight")
    w_kn = reader.get(f"{prefix}.k_norm.weight")
    w_iqk = reader.get(f"{prefix}.indexer.index_qk_proj.weight")
    w_iqn = reader.get(f"{prefix}.indexer.q_layernorm.weight")
    w_ikn = reader.get(f"{prefix}.indexer.k_layernorm.weight")

    q_raw, gate = torch.chunk(F.linear(x, w_q).view(B, S, nh, hd * 2), 2, dim=-1)
    gate = gate.reshape(B, S, nh * hd)
    q = rms_norm_1p(q_raw, w_qn, eps=eps).transpose(1, 2)  # [B, nh, S, hd]
    k = rms_norm_1p(F.linear(x, w_k).view(B, S, nkv, hd), w_kn, eps=eps).transpose(1, 2)
    v = F.linear(x, w_v).view(B, S, nkv, hd).transpose(1, 2)
    q = apply_rope(q, cos, sin, unsqueeze_dim=1)
    k = apply_rope(k, cos, sin, unsqueeze_dim=1)

    # QSA Indexer
    iqk = F.linear(x, w_iqk)
    iq, ik = torch.split(iqk, [inh * ihd, ikv * ihd], dim=-1)
    iq = apply_rope(rms_norm_1p(iq.view(B, S, inh, ihd), w_iqn, eps=eps), cos, sin, unsqueeze_dim=2)
    ik = ik.view(B, S, ihd)

    num_groups = S // grp
    if num_groups > 0:
        ik_g = ik[:, : num_groups * grp].view(B, num_groups, grp, ihd)
        ik_mean = rms_norm_1p(ik_g.float().mean(dim=2).to(x.dtype), w_ikn, eps=eps)
        cos_g = cos[:, : num_groups * grp : grp]
        sin_g = sin[:, : num_groups * grp : grp]
        ik_blk = apply_rope(ik_mean.unsqueeze(2), cos_g, sin_g, unsqueeze_dim=2).squeeze(2)  # [B, G, ihd]
        scores = torch.matmul(iq.float(), ik_blk.float().transpose(-1, -2).unsqueeze(1))
        scores = scores.relu().sum(dim=-2) / math.sqrt(ihd)  # [B, S, G]
    else:
        scores = x.new_zeros((B, S, 0), dtype=torch.float32)

    q_counts = torch.arange(1, S + 1, device=x.device).view(1, S, 1)
    comp_groups = q_counts // grp  # [1, S, 1]
    cand = torch.arange(num_groups, device=x.device).view(1, 1, num_groups)
    scores = scores.masked_fill(cand >= comp_groups, float("-inf"))
    k_sel = min(budget // grp, num_groups)
    if k_sel > 0:
        top_s, top_g = scores.topk(k_sel, dim=-1)
        top_g = top_g.masked_fill(top_s == float("-inf"), -1)
        offs = torch.arange(grp, device=x.device)
        sel_idx = (top_g[..., None] * grp + offs).flatten(-2).clamp_min(-1)
    else:
        sel_idx = torch.full((B, S, 0), -1, dtype=torch.long, device=x.device)
    if sel_idx.shape[-1] < budget:
        sel_idx = F.pad(sel_idx, (0, budget - sel_idx.shape[-1]), value=-1)
    tail_offs = torch.arange(grp - 1, device=x.device).view(1, 1, grp - 1)
    tail = comp_groups * grp + tail_offs
    tail = tail.masked_fill(tail >= q_counts, -1).expand(B, -1, -1)
    topk_indices = torch.cat([sel_idx, tail], dim=-1)  # [B, S, budget + 3]

    # Build selection boolean mask [B, 1, S, S]
    valid = (topk_indices >= 0) & (topk_indices < S)
    safe = topk_indices.clamp(0, max(S - 1, 0))
    mask_cnt = torch.zeros((B, S, S), dtype=torch.int32, device=x.device)
    if S > 0:
        mask_cnt.scatter_add_(-1, safe, valid.int())
    sel_mask = mask_cnt.ne(0).unsqueeze(1)  # [B, 1, S, S]

    k_rep = k.repeat_interleave(nh // nkv, dim=1)
    v_rep = v.repeat_interleave(nh // nkv, dim=1)
    attn_w = torch.matmul(q, k_rep.transpose(2, 3)) * (hd ** -0.5)
    min_val = torch.finfo(q.dtype).min
    attn_w = torch.where(sel_mask, attn_w, torch.full((), min_val, dtype=q.dtype, device=q.device))
    attn_p = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_o = torch.matmul(attn_p, v_rep).transpose(1, 2).contiguous().view(B, S, nh * hd)
    attn_o = attn_o * torch.sigmoid(gate)
    return F.linear(attn_o, w_o), topk_indices


def moe_forward(
    x: torch.Tensor, reader: SafetensorReader, prefix: str, tcfg: dict[str, Any]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, S, H = x.shape
    xf = x.view(-1, H)
    top_k = tcfg["num_experts_per_tok"]
    n_exp = tcfg["num_experts"]

    w_gate = reader.get(f"{prefix}.gate.weight")
    r_logits = F.linear(xf, w_gate)
    r_probs = F.softmax(r_logits, dim=-1, dtype=torch.float32)
    top_v, top_i = torch.topk(r_probs, top_k, dim=-1)
    if tcfg.get("norm_topk_prob", True):
        top_v = top_v / top_v.sum(dim=-1, keepdim=True)
    top_v = top_v.to(r_logits.dtype)

    is_fp8 = reader.has(f"{prefix}.experts.0.gate_proj.weight_scale_inv")
    w_gu = None if is_fp8 else reader.get(f"{prefix}.experts.gate_up_proj")  # [E, 2*I, H]
    w_dn = None if is_fp8 else reader.get(f"{prefix}.experts.down_proj")  # [E, H, I]

    def _fp8_block128_linear(act: torch.Tensor, w8: torch.Tensor, s_inv: torch.Tensor) -> torch.Tensor:
        # Exact [1, 128] dynamic e4m3 activation x [128, 128] e4m3 weight block-scaled matmul
        M_d, K_d = act.shape
        N_d = w8.shape[0]
        ab = act.float().view(M_d, K_d // 128, 128)
        sa = (ab.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)  # [M, K/128]
        aq = (ab / sa.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()  # [M, K/128, 128]
        wf = w8.float().view(N_d // 128, 128, K_d // 128, 128)
        sf = s_inv.float()  # [N/128, K/128]
        # Sum over intra-block 128 first, then scale by (sa * sf) and sum over K/128 blocks
        out_f = torch.zeros((M_d, N_d // 128, 128), dtype=torch.float32, device=act.device)
        for kb in range(K_d // 128):
            # aq[:, kb, :]: [M, 128], wf[:, :, kb, :]: [NB, 128, 128] -> sub: [M, NB, 128]
            sub = torch.einsum("mk,nbk->mnb", aq[:, kb, :], wf[:, :, kb, :])
            out_f += sub * (sa[:, kb, None, None] * sf[None, :, kb, None])
        return out_f.reshape(M_d, N_d).to(act.dtype)

    out = torch.zeros_like(xf)
    exp_mask = F.one_hot(top_i, num_classes=n_exp).permute(2, 1, 0)
    hit = torch.greater(exp_mask.sum(dim=(-1, -2)), 0).nonzero()
    for e_row in hit:
        e = int(e_row[0].item())
        k_pos, tok_idx = torch.where(exp_mask[e])
        cur = xf[tok_idx]
        if is_fp8:
            ep = f"{prefix}.experts.{e}"
            g_part = _fp8_block128_linear(cur, reader.get(f"{ep}.gate_proj.weight"), reader.get(f"{ep}.gate_proj.weight_scale_inv"))
            u_part = _fp8_block128_linear(cur, reader.get(f"{ep}.up_proj.weight"), reader.get(f"{ep}.up_proj.weight_scale_inv"))
            inter = F.silu(g_part) * u_part
            y = _fp8_block128_linear(inter, reader.get(f"{ep}.down_proj.weight"), reader.get(f"{ep}.down_proj.weight_scale_inv")) * top_v[tok_idx, k_pos, None]
        else:
            gu = F.linear(cur, w_gu[e])
            g_part, u_part = gu.chunk(2, dim=-1)
            inter = F.silu(g_part) * u_part
            y = F.linear(inter, w_dn[e]) * top_v[tok_idx, k_pos, None]
        out.index_add_(0, tok_idx, y.to(out.dtype))

    w_sg = reader.get(f"{prefix}.shared_expert.gate_proj.weight")
    w_su = reader.get(f"{prefix}.shared_expert.up_proj.weight")
    w_sd = reader.get(f"{prefix}.shared_expert.down_proj.weight")
    w_s_gate = reader.get(f"{prefix}.shared_expert_gate.weight")
    sh = F.linear(F.silu(F.linear(xf, w_sg)) * F.linear(xf, w_su), w_sd)
    sh = torch.sigmoid(F.linear(xf, w_s_gate)) * sh
    return (out + sh).view(B, S, H), top_i.view(B, S, top_k), top_v.view(B, S, top_k)


def vision_forward(
    patches: torch.Tensor, grid_thw: torch.Tensor, reader: SafetensorReader, vcfg: dict[str, Any]
) -> torch.Tensor:
    dev = patches.device
    D = vcfg["hidden_size"]
    nh = vcfg["num_heads"]
    hd = D // nh
    merge = vcfg["spatial_merge_size"]
    g_side = round(math.sqrt(vcfg["num_position_embeddings"]))

    w_pe = reader.get("model.visual.patch_embed.proj.weight").view(D, -1)
    b_pe = reader.get("model.visual.patch_embed.proj.bias")
    h = F.linear(patches, w_pe, b_pe)

    pos_tbl = reader.get("model.visual.pos_embed.weight")  # [G*G, D]
    idx4_list, w4_list, hp_list, wp_list, lens = [], [], [], [], []
    for row in grid_thw.cpu().tolist():
        T, H, W = int(row[0]), int(row[1]), int(row[2])
        for _ in range(T):
            lens.append(H * W)
            for bh in range(H // merge):
                for bw in range(W // merge):
                    for mh in range(merge):
                        for mw in range(merge):
                            hp = bh * merge + mh
                            wp = bw * merge + mw
                            fy = hp * (g_side - 1) / (H - 1) if H > 1 else 0.0
                            fx = wp * (g_side - 1) / (W - 1) if W > 1 else 0.0
                            y0, x0 = math.floor(fy), math.floor(fx)
                            y1, x1 = min(y0 + 1, g_side - 1), min(x0 + 1, g_side - 1)
                            dy, dx = fy - y0, fx - x0
                            idx4_list.append([y0 * g_side + x0, y0 * g_side + x1, y1 * g_side + x0, y1 * g_side + x1])
                            w4_list.append([(1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx])
                            hp_list.append(hp)
                            wp_list.append(wp)

    idx4 = torch.tensor(idx4_list, dtype=torch.long, device=dev)
    w4 = torch.tensor(w4_list, dtype=torch.float32, device=dev)
    pos_emb = (pos_tbl[idx4].float() * w4[:, :, None]).sum(dim=1).to(h.dtype)
    h = h + pos_emb

    sdim = hd // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, sdim, 2, dtype=torch.float32, device=dev) / sdim))
    pos_hw = torch.tensor(list(zip(hp_list, wp_list)), dtype=torch.float32, device=dev)
    freqs = (pos_hw[..., None] * inv_freq).flatten(1)
    freqs = torch.cat([freqs, freqs], dim=-1)
    cos, sin = freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)

    for blk in range(vcfg["depth"]):
        bp = f"model.visual.blocks.{blk}"
        xn = F.layer_norm(
            h.float(), (D,), reader.get(f"{bp}.norm1.weight").float(), reader.get(f"{bp}.norm1.bias").float(), 1e-6
        ).to(h.dtype)
        qkv = F.linear(xn, reader.get(f"{bp}.attn.qkv.weight"), reader.get(f"{bp}.attn.qkv.bias"))
        q, k, v = qkv.view(-1, 3, nh, hd).unbind(1)
        q = (q.float() * cos + rotate_half(q.float()) * sin).to(h.dtype)
        k = (k.float() * cos + rotate_half(k.float()) * sin).to(h.dtype)
        outs = []
        off = 0
        for ln in lens:
            qs = q[off : off + ln].transpose(0, 1)  # [nh, ln, hd]
            ks = k[off : off + ln].transpose(0, 1)
            vs = v[off : off + ln].transpose(0, 1)
            aw = torch.matmul(qs, ks.transpose(-1, -2)) * (hd ** -0.5)
            ap = F.softmax(aw, dim=-1, dtype=torch.float32).to(h.dtype)
            ao = torch.matmul(ap, vs).transpose(0, 1).contiguous().view(ln, D)
            outs.append(ao)
            off += ln
        a_cat = torch.cat(outs, dim=0)
        h = h + F.linear(a_cat, reader.get(f"{bp}.attn.proj.weight"), reader.get(f"{bp}.attn.proj.bias"))
        xn2 = F.layer_norm(
            h.float(), (D,), reader.get(f"{bp}.norm2.weight").float(), reader.get(f"{bp}.norm2.bias").float(), 1e-6
        ).to(h.dtype)
        fc1 = F.linear(xn2, reader.get(f"{bp}.mlp.linear_fc1.weight"), reader.get(f"{bp}.mlp.linear_fc1.bias"))
        fc1 = F.gelu(fc1, approximate="tanh")
        h = h + F.linear(fc1, reader.get(f"{bp}.mlp.linear_fc2.weight"), reader.get(f"{bp}.mlp.linear_fc2.bias"))

    mp = "model.visual.merger"
    hm = F.layer_norm(
        h.float(), (D,), reader.get(f"{mp}.norm.weight").float(), reader.get(f"{mp}.norm.bias").float(), 1e-6
    ).to(h.dtype)
    hm = hm.view(-1, D * merge * merge)
    hm = F.gelu(F.linear(hm, reader.get(f"{mp}.linear_fc1.weight"), reader.get(f"{mp}.linear_fc1.bias")))
    return F.linear(hm, reader.get(f"{mp}.linear_fc2.weight"), reader.get(f"{mp}.linear_fc2.bias"))


@torch.no_grad()
def run_reference(
    ckpt_dir: str | Path,
    input_ids: torch.Tensor,
    device: str = "cuda",
    chunked_deltanet: bool = True,
    dump_dir: str | Path | None = None,
) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = json.loads((Path(ckpt_dir) / "config.json").read_text())
    tcfg = cfg.get("text_config", cfg)
    reader = SafetensorReader(ckpt_dir, device=device)
    dev = torch.device(device)
    input_ids = input_ids.to(dev)
    B, S = input_ids.shape
    H = tcfg["hidden_size"]
    hc = tcfg["hc_count"]
    eps = tcfg["rms_norm_eps"]

    lm_prefix = "model.language_model" if reader.has("model.language_model.embed_tokens.weight") else "model"
    w_emb = reader.get(f"{lm_prefix}.embed_tokens.weight")
    embeds = F.embedding(input_ids, w_emb)
    del w_emb

    pos_ids = torch.arange(S, device=dev, dtype=torch.long).view(1, 1, S).expand(3, B, S)
    rope_p = tcfg["rope_parameters"]
    cos, sin = compute_mrope_cos_sin(
        pos_ids,
        tcfg["head_dim"],
        rope_p.get("partial_rotary_factor", 0.25),
        rope_p["rope_theta"],
        rope_p.get("mrope_section", [11, 11, 10]),
        embeds.dtype,
    )

    h = embeds.repeat(1, 1, hc)
    ple_layers = set(tcfg.get("ple_layer_ids") or [])
    dump_path = Path(dump_dir) if dump_dir else None
    if dump_path:
        dump_path.mkdir(parents=True, exist_ok=True)
        torch.save({"input_ids": input_ids.cpu(), "embeds": embeds.cpu()}, dump_path / "inputs.pt")

    layer_summaries = []
    for l_idx in range(tcfg["num_hidden_layers"]):
        lp = f"{lm_prefix}.layers.{l_idx}"
        if (l_idx + 1) in ple_layers:
            h = h + ple_forward(h, input_ids, reader, f"{lp}.ple", tcfg)

        x_attn, h_base, inj_a = gated_residual(
            h,
            reader.get(f"{lp}.attn_hyper_connection.hc_norm.weight"),
            reader.get(f"{lp}.attn_hyper_connection.input_mix_weight_down.weight"),
            reader.get(f"{lp}.attn_hyper_connection.input_mix_weight_up.weight"),
            reader.get(f"{lp}.attn_hyper_connection.block_inject_weight.weight"),
            hc,
            H,
            eps,
        )
        ltype = tcfg["layer_types"][l_idx]
        qsa_idx = None
        if ltype == "linear_attention":
            attn_out, _ = linear_attn_forward(x_attn, reader, f"{lp}.linear_attn", tcfg, chunked=chunked_deltanet)
        else:
            attn_out, qsa_idx = qsa_attn_forward(x_attn, cos, sin, reader, f"{lp}.self_attn", tcfg)
        h = h_base + (attn_out.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)

        x_mlp, h_base, inj_m = gated_residual(
            h,
            reader.get(f"{lp}.mlp_hyper_connection.hc_norm.weight"),
            reader.get(f"{lp}.mlp_hyper_connection.input_mix_weight_down.weight"),
            reader.get(f"{lp}.mlp_hyper_connection.input_mix_weight_up.weight"),
            reader.get(f"{lp}.mlp_hyper_connection.block_inject_weight.weight"),
            hc,
            H,
            eps,
        )
        mlp_out, top_i, top_v = moe_forward(x_mlp, reader, f"{lp}.mlp", tcfg)
        h = h_base + (mlp_out.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)

        if dump_path and (l_idx in {0, 1, 2, 3, 19, 39} or tcfg["num_hidden_layers"] <= 8):
            rec = {"hc_out": h.cpu(), "top_i": top_i.cpu(), "top_v": top_v.cpu()}
            if qsa_idx is not None:
                rec["qsa_topk"] = qsa_idx.cpu()
            torch.save(rec, dump_path / f"layer_{l_idx:02d}.pt")
        layer_summaries.append((l_idx, ltype, float(h.float().norm().item())))
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    hc_final = h
    final_hidden = gated_residual(
        hc_final,
        reader.get(f"{lm_prefix}.hyper_connection_mixer.hc_norm.weight"),
        reader.get(f"{lm_prefix}.hyper_connection_mixer.input_mix_weight_down.weight"),
        reader.get(f"{lm_prefix}.hyper_connection_mixer.input_mix_weight_up.weight"),
        None,
        hc,
        H,
        eps,
    )
    w_head = reader.get("lm_head.weight")
    logits = F.linear(final_hidden, w_head)  # [B, S, V]
    next_tok = logits.argmax(dim=-1)

    # MTP teacher-forced pass (predicts tok_{t+2} given input_ids[:, 1:] + predicted last token, and hc_final)
    mtp_logits = None
    if reader.has("mtp.fc_embedding.weight"):
        mtp_tok_in = torch.cat([input_ids[:, 1:], next_tok[:, -1:]], dim=1)
        w_emb = reader.get(f"{lm_prefix}.embed_tokens.weight")
        e_in = F.embedding(mtp_tok_in, w_emb)
        del w_emb
        e_proj = F.linear(
            rms_norm_1p(e_in, reader.get("mtp.pre_fc_norm_embedding.weight"), group_size=None, eps=eps),
            reader.get("mtp.fc_embedding.weight"),
        )
        h_norm = rms_norm_1p(hc_final, reader.get("mtp.pre_fc_norm_hidden.weight"), group_size=None, eps=eps)
        h_proj = F.linear(h_norm.view(B, S, hc, H), reader.get("mtp.fc_hidden.weight"))
        h_mtp = (e_proj.unsqueeze(-2) + h_proj).view(B, S, hc * H)

        pos_mtp = torch.arange(1, S + 1, device=dev, dtype=torch.long).view(1, 1, S).expand(3, B, S)
        cos_m, sin_m = compute_mrope_cos_sin(
            pos_mtp,
            tcfg["head_dim"],
            rope_p.get("partial_rotary_factor", 0.25),
            rope_p["rope_theta"],
            rope_p.get("mrope_section", [11, 11, 10]),
            e_in.dtype,
        )
        mp = "mtp.layers.0"
        x_a, hb, ia = gated_residual(
            h_mtp,
            reader.get(f"{mp}.attn_hyper_connection.hc_norm.weight"),
            reader.get(f"{mp}.attn_hyper_connection.input_mix_weight_down.weight"),
            reader.get(f"{mp}.attn_hyper_connection.input_mix_weight_up.weight"),
            reader.get(f"{mp}.attn_hyper_connection.block_inject_weight.weight"),
            hc,
            H,
            eps,
        )
        ao, _ = qsa_attn_forward(x_a, cos_m, sin_m, reader, f"{mp}.self_attn", tcfg)
        h_mtp = hb + (ao.unsqueeze(-2) * ia.unsqueeze(-1)).flatten(-2)

        x_m, hb, im = gated_residual(
            h_mtp,
            reader.get(f"{mp}.mlp_hyper_connection.hc_norm.weight"),
            reader.get(f"{mp}.mlp_hyper_connection.input_mix_weight_down.weight"),
            reader.get(f"{mp}.mlp_hyper_connection.input_mix_weight_up.weight"),
            reader.get(f"{mp}.mlp_hyper_connection.block_inject_weight.weight"),
            hc,
            H,
            eps,
        )
        mo, _, _ = moe_forward(x_m, reader, f"{mp}.mlp", tcfg)
        h_mtp = hb + (mo.unsqueeze(-2) * im.unsqueeze(-1)).flatten(-2)

        mtp_hid = gated_residual(
            h_mtp,
            reader.get("mtp.hyper_connection_mixer.hc_norm.weight"),
            reader.get("mtp.hyper_connection_mixer.input_mix_weight_down.weight"),
            reader.get("mtp.hyper_connection_mixer.input_mix_weight_up.weight"),
            None,
            hc,
            H,
            eps,
        )
        mtp_logits = F.linear(mtp_hid, w_head)

    if dump_path:
        out_dict = {
            "final_hidden": final_hidden.cpu(),
            "hc_final": hc_final.cpu(),
            "logits_last": logits[:, -16:].cpu(),
            "argmax": next_tok.cpu(),
        }
        if mtp_logits is not None:
            out_dict["mtp_logits_last"] = mtp_logits[:, -16:].cpu()
            out_dict["mtp_argmax"] = mtp_logits.argmax(dim=-1).cpu()
        torch.save(out_dict, dump_path / "final.pt")

    return {
        "final_hidden": final_hidden,
        "hc_final": hc_final,
        "logits": logits,
        "argmax": next_tok,
        "mtp_logits": mtp_logits,
        "layer_summaries": layer_summaries,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokens", required=True, help="JSON file containing list[int] token_ids")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--recurrent-deltanet", action="store_true")
    args = ap.parse_args()

    toks = json.loads(Path(args.tokens).read_text())
    if isinstance(toks, dict):
        toks = toks["input_ids"]
    ids = torch.tensor([toks], dtype=torch.long)
    res = run_reference(
        args.ckpt, ids, device=args.device, chunked_deltanet=not args.recurrent_deltanet, dump_dir=args.out_dir
    )
    print(f"Done: seq_len={ids.shape[1]}, next_tok={int(res['argmax'][0, -1].item())}")
    for l_idx, ltype, norm in res["layer_summaries"]:
        print(f"  layer {l_idx:2d} ({ltype:16s}): L2={norm:.4f}")


if __name__ == "__main__":
    main()
