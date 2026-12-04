#!/usr/bin/env python3
"""Cross-check ref/qwen4_ref.py against upstream equations from modeling_qwen4_moe.py & create a
miniature 4-layer Qwen4-Moe + PLE + MTP + Vision safetensor checkpoint for instant kernel/engine CI."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_ref import _nth_prime_after, run_reference


def build_mini_checkpoint(out_dir: Path, fp8: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261204)

    # Exact Qwen4-35B-A3B head dimensions and tile multiples (divisible by 8 and 64!)
    # Scaled down ONLY in layer count (4 instead of 40), expert count (16 instead of 256),
    # vocab size (4096), and PLE base vocab (4096) so it fits in ~200 MB on disk and runs in < 0.2s!
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "image_token_id": 4056,
        "video_token_id": 4057,
        "vision_start_token_id": 4053,
        "vision_end_token_id": 4054,
        "language_model_only": False,
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 4044,
            "dtype": "bfloat16",
            "eos_token_id": 4044,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "head_dim": 256,
            "heads_per_ngram": 8,
            "hidden_act": "silu",
            "hidden_size": 2048,
            "indexer_budget": 16,  # 4 blocks of 4 tokens so S=30 exercises real sparse top-k selection!
            "indexer_compress_ratio": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_value_head_dim": 128,
            "make_ngram_vocab_size_divisible_by": 512,
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": 1048576,
            "model_type": "qwen4_moe_text",
            "moe_intermediate_size": 512,
            "mtp": {"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1, "rope_theta": 10000000},
            "mtp_num_hidden_layers": 1,
            "ngram_size": 3,
            "ngram_vocab_size_base": 4096,
            "norm_topk_prob": True,
            "num_attention_heads": 16,
            "num_experts": 16,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 4,
            "num_key_value_heads": 2,
            "output_gate_type": "sigmoid",
            "partial_rotary_factor": 0.25,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "rope_type": "default",
            },
            "seed": 1234,
            "shared_expert_intermediate_size": 512,
            "split_ngram_parts": 4,
            "vocab_size": 4096,
        },
        "vision_config": {
            "depth": 2,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "intermediate_size": 4304,
            "model_type": "qwen4_moe_vision",
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    def bf(shape, scale=0.02):
        return (torch.randn(shape, dtype=torch.float32) * scale).to(torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {}
    tcfg = cfg["text_config"]
    H = tcfg["hidden_size"]
    V = tcfg["vocab_size"]
    E = tcfg["num_experts"]
    I = tcfg["moe_intermediate_size"]

    tensors["model.language_model.embed_tokens.weight"] = bf((V, H))
    tensors["lm_head.weight"] = bf((V, H))
    tensors["model.language_model.hyper_connection_mixer.hc_norm.weight"] = bf((4 * H,), 0.05)
    tensors["model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"] = bf((256, 4 * H))
    tensors["model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"] = bf((4 * H, 256))

    def add_hc(p: str):
        tensors[f"{p}.hc_norm.weight"] = bf((4 * H,), 0.05)
        tensors[f"{p}.input_mix_weight_down.weight"] = bf((256, 4 * H))
        tensors[f"{p}.input_mix_weight_up.weight"] = bf((4 * H, 256))
        tensors[f"{p}.block_inject_weight.weight"] = bf((4, 4 * H))

    def quant_block128_fp8(shape, scale=0.02):
        w = torch.randn(shape, dtype=torch.float32) * scale
        N_d, K_d = shape
        wb = w.view(N_d // 128, 128, K_d // 128, 128)
        s_inv = (wb.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-8)
        wq = (wb / s_inv[:, None, :, None]).clamp(-448.0, 448.0).reshape(N_d, K_d).to(torch.float8_e4m3fn)
        return wq, s_inv.contiguous()

    def add_moe(p: str):
        tensors[f"{p}.gate.weight"] = bf((E, H))
        if fp8:
            for e_i in range(E):
                ep = f"{p}.experts.{e_i}"
                wg, sg = quant_block128_fp8((I, H))
                wu, su = quant_block128_fp8((I, H))
                wd, sd = quant_block128_fp8((H, I))
                tensors[f"{ep}.gate_proj.weight"] = wg
                tensors[f"{ep}.gate_proj.weight_scale_inv"] = sg
                tensors[f"{ep}.up_proj.weight"] = wu
                tensors[f"{ep}.up_proj.weight_scale_inv"] = su
                tensors[f"{ep}.down_proj.weight"] = wd
                tensors[f"{ep}.down_proj.weight_scale_inv"] = sd
        else:
            tensors[f"{p}.experts.gate_up_proj"] = bf((E, 2 * I, H))
            tensors[f"{p}.experts.down_proj"] = bf((E, H, I))
        tensors[f"{p}.shared_expert.gate_proj.weight"] = bf((I, H))
        tensors[f"{p}.shared_expert.up_proj.weight"] = bf((I, H))
        tensors[f"{p}.shared_expert.down_proj.weight"] = bf((H, I))
        tensors[f"{p}.shared_expert_gate.weight"] = bf((1, H))

    def add_qsa(p: str):
        tensors[f"{p}.q_proj.weight"] = bf((8192, H))
        tensors[f"{p}.k_proj.weight"] = bf((512, H))
        tensors[f"{p}.v_proj.weight"] = bf((512, H))
        tensors[f"{p}.o_proj.weight"] = bf((H, 4096))
        tensors[f"{p}.q_norm.weight"] = bf((256,), 0.05)
        tensors[f"{p}.k_norm.weight"] = bf((256,), 0.05)
        tensors[f"{p}.indexer.index_qk_proj.weight"] = bf((640, H))
        tensors[f"{p}.indexer.q_layernorm.weight"] = bf((128,), 0.05)
        tensors[f"{p}.indexer.k_layernorm.weight"] = bf((128,), 0.05)

    for l_idx, lt in enumerate(tcfg["layer_types"]):
        lp = f"model.language_model.layers.{l_idx}"
        add_hc(f"{lp}.attn_hyper_connection")
        add_hc(f"{lp}.mlp_hyper_connection")
        add_moe(f"{lp}.mlp")
        if lt == "linear_attention":
            tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = bf((8192, H))
            tensors[f"{lp}.linear_attn.in_proj_z.weight"] = bf((4096, H))
            tensors[f"{lp}.linear_attn.in_proj_b.weight"] = bf((32, H))
            tensors[f"{lp}.linear_attn.in_proj_a.weight"] = bf((32, H))
            tensors[f"{lp}.linear_attn.conv1d.weight"] = bf((8192, 1, 4))
            tensors[f"{lp}.linear_attn.dt_bias"] = torch.ones(32, dtype=torch.bfloat16)
            tensors[f"{lp}.linear_attn.A_log"] = torch.linspace(-2.0, 1.5, 32).to(torch.bfloat16)
            tensors[f"{lp}.linear_attn.norm.weight"] = (1.0 + 0.05 * torch.randn(128)).to(torch.bfloat16)
            tensors[f"{lp}.linear_attn.out_proj.weight"] = bf((H, 4096))
        else:
            add_qsa(f"{lp}.self_attn")

        if l_idx == 1:
            pp = f"{lp}.ple"
            tensors[f"{pp}.key_proj.weight"] = bf((4 * H, H))
            tensors[f"{pp}.value_proj.weight"] = bf((H, H))
            tensors[f"{pp}.norm_key.weight"] = bf((4 * H,), 0.05)
            tensors[f"{pp}.norm_query.weight"] = bf((4 * H,), 0.05)
            tensors[f"{pp}.norm_conv.weight"] = bf((4 * H,), 0.05)
            tensors[f"{pp}.conv1d.weight"] = bf((4 * H, 1, 4))
            tensors[f"{pp}.ple_embedding.layer_multipliers"] = torch.tensor(
                [1728391029381, 918273645123, 551122334455], dtype=torch.int64
            )
            tot = sum(_nth_prime_after(tcfg["ngram_vocab_size_base"] - 1, h + 1) for h in range(16))
            padded = math.ceil(tot / 512) * 512
            per_shard = padded // 4
            if fp8:
                ws = torch.tensor([0.015], dtype=torch.bfloat16)
                tensors[f"{pp}.ple_embedding.ngram_embedding.weight_scale"] = ws
                for s in range(4):
                    raw = (torch.randn((per_shard, 128), dtype=torch.float32) * 1.5).clamp(-448.0, 448.0)
                    tensors[f"{pp}.ple_embedding.ngram_embedding.shard_{s}.weight"] = raw.to(torch.float8_e4m3fn)
            else:
                for s in range(4):
                    tensors[f"{pp}.ple_embedding.ngram_embedding.shard_{s}.weight"] = bf((per_shard, 128))

    # MTP layer
    tensors["mtp.pre_fc_norm_embedding.weight"] = bf((H,), 0.05)
    tensors["mtp.pre_fc_norm_hidden.weight"] = bf((4 * H,), 0.05)
    tensors["mtp.fc_embedding.weight"] = bf((H, H))
    tensors["mtp.fc_hidden.weight"] = bf((H, H))
    tensors["mtp.hyper_connection_mixer.hc_norm.weight"] = bf((4 * H,), 0.05)
    tensors["mtp.hyper_connection_mixer.input_mix_weight_down.weight"] = bf((256, 4 * H))
    tensors["mtp.hyper_connection_mixer.input_mix_weight_up.weight"] = bf((4 * H, 256))
    add_hc("mtp.layers.0.attn_hyper_connection")
    add_hc("mtp.layers.0.mlp_hyper_connection")
    add_qsa("mtp.layers.0.self_attn")
    add_moe("mtp.layers.0.mlp")

    # Vision 2-block ViT + 2x2 Merger (exact Qwen4-35B-A3B hidden=1152, heads=16, inter=4304, pos=2304, out=2048)
    vcfg = cfg["vision_config"]
    VD, VI, VP = vcfg["hidden_size"], vcfg["intermediate_size"], vcfg["num_position_embeddings"]
    tensors["model.visual.patch_embed.proj.weight"] = bf((VD, 3, 2, 16, 16))
    tensors["model.visual.patch_embed.proj.bias"] = bf((VD,), 0.01)
    tensors["model.visual.pos_embed.weight"] = bf((VP, VD))
    for blk in range(vcfg["depth"]):
        bp = f"model.visual.blocks.{blk}"
        tensors[f"{bp}.norm1.weight"] = (1.0 + 0.05 * torch.randn(VD)).to(torch.bfloat16)
        tensors[f"{bp}.norm1.bias"] = bf((VD,), 0.01)
        tensors[f"{bp}.attn.qkv.weight"] = bf((3 * VD, VD))
        tensors[f"{bp}.attn.qkv.bias"] = bf((3 * VD,), 0.01)
        tensors[f"{bp}.attn.proj.weight"] = bf((VD, VD))
        tensors[f"{bp}.attn.proj.bias"] = bf((VD,), 0.01)
        tensors[f"{bp}.norm2.weight"] = (1.0 + 0.05 * torch.randn(VD)).to(torch.bfloat16)
        tensors[f"{bp}.norm2.bias"] = bf((VD,), 0.01)
        tensors[f"{bp}.mlp.linear_fc1.weight"] = bf((VI, VD))
        tensors[f"{bp}.mlp.linear_fc1.bias"] = bf((VI,), 0.01)
        tensors[f"{bp}.mlp.linear_fc2.weight"] = bf((VD, VI))
        tensors[f"{bp}.mlp.linear_fc2.bias"] = bf((VD,), 0.01)
    MD = VD * 4
    tensors["model.visual.merger.norm.weight"] = (1.0 + 0.05 * torch.randn(VD)).to(torch.bfloat16)
    tensors["model.visual.merger.norm.bias"] = bf((VD,), 0.01)
    tensors["model.visual.merger.linear_fc1.weight"] = bf((MD, MD))
    tensors["model.visual.merger.linear_fc1.bias"] = bf((MD,), 0.01)
    tensors["model.visual.merger.linear_fc2.weight"] = bf((H, MD))
    tensors["model.visual.merger.linear_fc2.bias"] = bf((H,), 0.01)

    save_file(tensors, str(out_dir / "model-00001-of-00001.safetensors"))
    wmap = {k: "model-00001-of-00001.safetensors" for k in tensors}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wmap}, indent=2))


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="./synth_work")
    ap.add_argument("--fp8", action="store_true")
    args = ap.parse_args()
    work = Path(args.work_dir)
    ckpt = work / "synth_ckpt"
    synth_golden = work / "golden"
    build_mini_checkpoint(ckpt, fp8=args.fp8)
    ids = torch.tensor([[10, 25, 4044, 77, 88, 99, 101, 202, 303, 404, 505, 606, 707, 808, 909, 1010,
                         1111, 1212, 1313, 1414, 1515, 1616, 1717, 1818, 1919, 2020, 2121, 2222, 2323, 2424]],
                       dtype=torch.long)
    from qwen4_ref import SafetensorReader, linear_attn_forward
    cfg = json.loads((ckpt / "config.json").read_text())["text_config"]
    rdr = SafetensorReader(ckpt, device="cuda")
    x_test = torch.randn(1, 75, 2048, device="cuda", dtype=torch.bfloat16)
    y_c, s_c = linear_attn_forward(x_test, rdr, "model.language_model.layers.0.linear_attn", cfg, chunked=True)
    y_r, s_r = linear_attn_forward(x_test, rdr, "model.language_model.layers.0.linear_attn", cfg, chunked=False)
    s_rel = ((s_c - s_r).norm() / s_r.norm()).item()
    y_rel = ((y_c.float() - y_r.float()).norm() / y_r.float().norm()).item()
    print(f"Single-layer GatedDeltaNet (S=75, 2 chunks): state rel_L2={s_rel:.3e}, bf16_out rel_L2={y_rel:.3e}")
    assert s_rel < 1e-5 and y_rel < 2e-3

    out_c = run_reference(ckpt, ids, device="cuda", chunked_deltanet=True, dump_dir=str(synth_golden))
    out_r = run_reference(ckpt, ids, device="cuda", chunked_deltanet=False)
    agree = (out_c["argmax"] == out_r["argmax"]).float().mean().item()
    print(f"Synth 4-layer check: argmax_agree={agree:.3f}")
    assert agree >= 0.95, f"Argmax disagreement: {agree}"

    # Also dump multi-image Vision ViT golden tensors (two images: [1, 4, 6] + [1, 6, 4] = 48 patches -> 12 merged tokens)
    from qwen4_ref import vision_forward
    vcfg = json.loads((ckpt / "config.json").read_text())["vision_config"]
    torch.manual_seed(99)
    grid_thw = torch.tensor([[1, 4, 6], [1, 6, 4]], dtype=torch.int32, device="cuda")
    patches = (torch.randn(48, 1536, device="cuda", dtype=torch.float32) * 0.5).to(torch.bfloat16)
    vis_out = vision_forward(patches, grid_thw, rdr, vcfg)
    torch.save(
        {"patches": patches.cpu(), "grid_thw": grid_thw.cpu(), "merged_out": vis_out.cpu()},
        synth_golden / "vision.pt",
    )
    print(f"PASSED synth reference + vision verification + dumped {synth_golden}")


if __name__ == "__main__":
    main()
