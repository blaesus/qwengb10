#!/usr/bin/env python3
"""End-to-end OpenAI HTTP + SSE benchmark & correctness suite for qwengb10 + qwenfront.

Pure Python stdlib (zero pip dependencies) — measures:
1. /health and /v1/models readiness
2. Greedy decode throughput (tok/s), step latency (ms/step), MTP acceptance rate, and
   100% output invariance across MTP k = 0, 1, 2, 3 on 4 workloads (Prose, Code, Agentic Tool-Call, JSON)
3. Streaming SSE first-token latency (TTFT), reasoning_content + content + tool_calls chunk parsing
4. Cold prefill throughput across context lengths (1k, 4k, 8k, 16k tokens)
5. Multi-turn prefix-snapshot cache hit & TTFT speedup on a ~4k-token context
6. Multimodal Vision QA end-to-end (synthesizes a valid PNG test image in stdlib zlib/struct)
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_sse_chat(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    payload = dict(payload, stream=True)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    ttft_ms = None
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    usage = None
    stats = None
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
            if "qwengb10_stats" in chunk:
                stats = chunk["qwengb10_stats"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content")
            cd = delta.get("content")
            tcs = delta.get("tool_calls")
            if (rc or cd or tcs) and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1e3
            if rc:
                reasoning_parts.append(rc)
            if cd:
                content_parts.append(cd)
            if tcs:
                tool_calls.extend(tcs)

    total_ms = (time.perf_counter() - t0) * 1e3
    return {
        "ttft_ms": ttft_ms or total_ms,
        "total_ms": total_ms,
        "reasoning": "".join(reasoning_parts),
        "content": "".join(content_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage or {},
        "stats": stats or {},
    }


def make_test_png_b64(width: int = 256, height: int = 256) -> str:
    """Create a crisp 256x256 RGB PNG with a bright red left half and bright blue right half."""
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        for x in range(width):
            if x < width // 2:
                raw_rows.extend((235, 25, 25))  # Red left half
            else:
                raw_rows.extend((25, 65, 235))  # Blue right half

    def png_chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr) + png_chunk(b"IDAT", idat) + png_chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def build_long_text(approx_tokens: int) -> str:
    block = (
        "In unified-memory GPU architectures such as NVIDIA GB10, coherent LPDDR5X memory is shared "
        "between ARMv9 Grace CPU cores and Blackwell sm_121a streaming multiprocessors at 235 GB/s. "
        "Sparse Mixture-of-Experts models activate only 8 of 256 experts per token while keeping "
        "hybrid GatedDeltaNet recurrent states constant in size across 30 of 40 layers.\n"
    )
    # ~64 tokens per block
    reps = max(1, approx_tokens // 62)
    return (block * reps) + "\nSummarize the architectural advantage in one sentence."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--out-json", "--out", dest="out_json", default="bench_results.json")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    chat_url = f"{base}/v1/chat/completions"
    reset_url = f"{base}/v1/reset_cache"

    health = http_json(f"{base}/health")
    models = http_json(f"{base}/v1/models")
    print(f"Connected to {base}: health={health}, models={[m['id'] for m in models['data']]}")

    results: dict[str, Any] = {"health": health, "decode_mtp": {}, "prefill": [], "prefix_cache": {}, "vision": {}}

    # 1. Warmup
    http_json(
        chat_url,
        {
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "temperature": 0.0,
            "reasoning_effort": "off",
            "max_tokens": 16,
            "mtp_drafts": 2,
        },
    )

    # 2. Single-stream decode across MTP k = 0, 1, 2, 3 & 4 workloads
    workloads = {
        "prose": {
            "messages": [
                {
                    "role": "user",
                    "content": "Explain how memory-bandwidth-bound LLM decoding works on unified-memory GPUs and why speculative multi-token prediction increases throughput without changing the output distribution.",
                }
            ],
            "reasoning_effort": "off",
        },
        "code": {
            "messages": [
                {"role": "system", "content": "You are an expert C++20 and CUDA systems engineer."},
                {
                    "role": "user",
                    "content": "Write a complete, self-contained C++20 lock-free SPSC ring buffer template class with cacheline padding and acquire/release atomics.",
                },
            ],
            "reasoning_effort": "off",
        },
        "json": {
            "messages": [
                {
                    "role": "user",
                    "content": "Return ONLY a valid JSON object listing 6 programming languages (Rust, C++, CUDA, Python, Go, Zig) with keys name, memory_model, and typical_use.",
                }
            ],
            "reasoning_effort": "off",
        },
        "agentic": {
            "messages": [
                {"role": "system", "content": "Use tools to inspect files before answering."},
                {"role": "user", "content": "Read /workspace/Cargo.toml and /workspace/src/main.rs using read_file."},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read the contents of a UTF-8 file",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}, "max_lines": {"type": "integer"}},
                            "required": ["path"],
                        },
                    },
                }
            ],
            "reasoning_effort": "high",
        },
    }

    print(f"\n=== 1. Single-Stream Decode & Lossless MTP Sweep (max_tokens={args.gen_tokens}) ===")
    for wname, wspec in workloads.items():
        results["decode_mtp"][wname] = {}
        ref_sig = None
        for k in (0, 1, 2, 3):
            http_json(reset_url, {})
            req = {
                **wspec,
                "temperature": 0.0,
                "max_tokens": args.gen_tokens,
                "mtp_drafts": k,
                "cache_prefix": False,
            }
            sse = http_sse_chat(chat_url, req)
            st = sse["stats"]
            us = sse["usage"]
            sig = (sse["reasoning"], sse["content"], [(t["function"]["name"], t["function"]["arguments"]) for t in sse["tool_calls"]])
            if ref_sig is None:
                ref_sig = sig
            match = sig == ref_sig
            prop = st.get("drafts_proposed", 0)
            acc = st.get("drafts_accepted", 0)
            acc_pct = (100.0 * acc / prop) if prop > 0 else 0.0
            dec_tps = st.get("decode_tok_per_s", 0.0)
            steps = max(1, st.get("decode_steps", 1))
            ms_step = st.get("decode_ms", 0.0) / steps
            tok_step = max(1, us.get("completion_tokens", 1) - 1) / steps
            print(
                f"  [{wname:7s}] k={k} | TTFT={sse['ttft_ms']:6.2f} ms | Decode={dec_tps:6.2f} tok/s "
                f"({ms_step:5.2f} ms/step, {tok_step:4.2f} tok/step, acc={acc_pct:5.1f}%) | "
                f"toks={us.get('completion_tokens', 0):3d} | match={'EXACT' if match else 'DIFF'}"
            )
            assert match, f"Lossless MTP violation on {wname} k={k}!"
            results["decode_mtp"][wname][str(k)] = {
                "ttft_ms": sse["ttft_ms"],
                "decode_tok_per_s": dec_tps,
                "ms_per_step": ms_step,
                "tok_per_step": tok_step,
                "accept_pct": acc_pct,
                "completion_tokens": us.get("completion_tokens", 0),
                "finish_reason": sse["finish_reason"],
                "preview": (sse["content"] or sse["reasoning"] or str(sse["tool_calls"]))[:120],
            }

    # 3. Cold Prefill Sweep
    print("\n=== 2. Cold Prefill Throughput Sweep ===")
    for target_len in (1024, 4096, 8192, 16384):
        http_json(reset_url, {})
        text = build_long_text(target_len)
        resp = http_json(
            chat_url,
            {
                "messages": [{"role": "user", "content": text}],
                "temperature": 0.0,
                "reasoning_effort": "off",
                "max_tokens": 1,
                "mtp_drafts": 0,
                "cache_prefix": False,
            },
        )
        ptoks = resp["usage"]["prompt_tokens"]
        pms = resp["qwengb10_stats"]["prefill_ms"]
        ptps = resp["qwengb10_stats"]["prefill_tok_per_s"]
        print(f"  Prompt={ptoks:5d} tokens | Cold Prefill={pms:7.2f} ms | Throughput={ptps:7.1f} tok/s")
        results["prefill"].append({"prompt_tokens": ptoks, "prefill_ms": pms, "prefill_tok_per_s": ptps})

    # 4. Multi-Turn Prefix Snapshot Reuse
    print("\n=== 3. Multi-Turn Prefix Snapshot TTFT ===")
    http_json(reset_url, {})
    shared_doc = build_long_text(4096)
    t1_msgs = [{"role": "user", "content": shared_doc}]
    r1 = http_json(
        chat_url,
        {"messages": t1_msgs, "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 24, "mtp_drafts": 2, "cache_prefix": True},
    )
    asst_msg = r1["choices"][0]["message"]
    t2_msgs = t1_msgs + [asst_msg, {"role": "user", "content": "Now list two key numbers from that paragraph."}]
    r2_cached = http_sse_chat(
        chat_url,
        {"messages": t2_msgs, "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 24, "mtp_drafts": 2, "cache_prefix": True},
    )
    http_json(reset_url, {})
    r2_cold = http_sse_chat(
        chat_url,
        {"messages": t2_msgs, "temperature": 0.0, "reasoning_effort": "off", "max_tokens": 24, "mtp_drafts": 2, "cache_prefix": False},
    )
    cached_n = r2_cached["usage"]["prompt_tokens_details"]["cached_tokens"]
    tot_p = r2_cached["usage"]["prompt_tokens"]
    print(
        f"  Turn 2 ({tot_p} toks): Cold TTFT={r2_cold['ttft_ms']:.2f} ms vs Cached TTFT={r2_cached['ttft_ms']:.2f} ms "
        f"(cached={cached_n}/{tot_p} tokens, speedup={r2_cold['ttft_ms'] / max(r2_cached['ttft_ms'], 0.01):.1f}x)"
    )
    results["prefix_cache"] = {
        "prompt_tokens": tot_p,
        "cached_tokens": cached_n,
        "cold_ttft_ms": r2_cold["ttft_ms"],
        "cached_ttft_ms": r2_cached["ttft_ms"],
        "speedup": r2_cold["ttft_ms"] / max(r2_cached["ttft_ms"], 0.01),
    }

    # 5. Multimodal Vision QA
    if health.get("has_vision"):
        print("\n=== 4. Multimodal Vision ViT + 3D MRoPE End-to-End Check ===")
        png_url = make_test_png_b64(256, 256)
        v_resp = http_sse_chat(
            chat_url,
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": png_url}},
                            {"type": "text", "text": "What color is the left half of this image and what color is the right half? Answer in one short sentence."},
                        ],
                    }
                ],
                "temperature": 0.0,
                "reasoning_effort": "off",
                "max_tokens": 48,
                "mtp_drafts": 2,
            },
        )
        print(f"  Vision TTFT={v_resp['ttft_ms']:.2f} ms | Answer: {v_resp['content']!r}")
        results["vision"] = {
            "ttft_ms": v_resp["ttft_ms"],
            "prompt_tokens": v_resp["usage"].get("prompt_tokens", 0),
            "answer": v_resp["content"],
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full benchmark report -> {out_p}")


if __name__ == "__main__":
    main()
