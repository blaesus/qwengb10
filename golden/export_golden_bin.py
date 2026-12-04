#!/usr/bin/env python3
"""Export golden PyTorch tensors (from dump_dir) to a flat, self-describing C++ binary bundle
so C++/CUDA tests can verify every layer, router, QSA indexer, final hidden, logits, and MTP
without any Python runtime dependency."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import torch

# dtype codes: 1 = BF16 (u16), 2 = F32, 3 = I64, 4 = I32
DTYPE_MAP = {
    torch.bfloat16: (1, 2),
    torch.float32: (2, 4),
    torch.int64: (3, 8),
    torch.int32: (4, 4),
}


def pack_bundle(tensors: dict[str, torch.Tensor], out_path: Path) -> None:
    entries = []
    blobs = []
    offset = 0
    for name, t in sorted(tensors.items()):
        tc = t.detach().cpu().contiguous()
        if tc.dtype not in DTYPE_MAP:
            tc = tc.to(torch.float32)
        dt_code, elem_sz = DTYPE_MAP[tc.dtype]
        raw = bytes(
            tc.view(torch.uint16).numpy().tobytes()
            if tc.dtype == torch.bfloat16
            else tc.numpy().tobytes()
        )
        shape = list(tc.shape)
        while len(shape) < 4:
            shape.append(1)
        entries.append((name.encode("utf-8"), dt_code, len(tc.shape), shape[:4], offset, len(raw)))
        blobs.append(raw)
        pad = (16 - (len(raw) % 16)) % 16
        if pad:
            blobs.append(b"\x00" * pad)
        offset += len(raw) + pad

    with open(out_path, "wb") as f:
        f.write(b"Q4GOLD01")
        f.write(struct.pack("<II", len(entries), 0))
        for name_b, dt_code, ndim, sh, off, nbytes in entries:
            name_pad = name_b[:63].ljust(64, b"\x00")
            f.write(name_pad)
            f.write(struct.pack("<II4QQQ", dt_code, ndim, sh[0], sh[1], sh[2], sh[3], off, nbytes))
        for b in blobs:
            f.write(b)


def export_dir(dump_dir: Path, out_file: Path) -> None:
    flat: dict[str, torch.Tensor] = {}
    inp = torch.load(dump_dir / "inputs.pt", map_location="cpu", weights_only=True)
    flat["input_ids"] = inp["input_ids"].to(torch.int32)
    flat["embeds"] = inp["embeds"]
    for p in sorted(dump_dir.glob("layer_*.pt")):
        stem = p.stem  # layer_00
        d = torch.load(p, map_location="cpu", weights_only=True)
        for k, v in d.items():
            flat[f"{stem}.{k}"] = v.to(torch.int32) if v.dtype == torch.int64 else v
    fin = torch.load(dump_dir / "final.pt", map_location="cpu", weights_only=True)
    for k, v in fin.items():
        flat[f"final.{k}"] = v.to(torch.int32) if v.dtype == torch.int64 else v
    vis_p = dump_dir / "vision.pt"
    if vis_p.exists():
        vis = torch.load(vis_p, map_location="cpu", weights_only=True)
        for k, v in vis.items():
            flat[f"vision.{k}"] = v.to(torch.int32) if v.dtype == torch.int64 else v
    pack_bundle(flat, out_file)
    print(f"Exported {len(flat)} golden tensors -> {out_file} ({out_file.stat().st_size:,} B)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export_dir(Path(args.dump_dir), Path(args.out))


if __name__ == "__main__":
    main()
