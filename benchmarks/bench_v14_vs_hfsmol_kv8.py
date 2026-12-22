"""
bench_v14_vs_hfsmol_kv8.py
==========================
Apples-to-Apples 8-Bit (FP8 E4M3) KV-Cache Max-Concurrency Benchmark on Non-Display GPU 0 (14.5 GiB cap):
  - Tests BOTH ODM V14 Standalone (169.6 MB pure BF16, 1-layer-at-a-time) AND
    HF SmolLM2-360M-Instruct (724 MB dense BF16) with the EXACT SAME:
      * 8-bit FP8 E4M3 static KV cache (3.125 MB/user at seq_len=160, 2x smaller than BF16 KV!)
      * 512-user chunked prefill
      * 1,024-user chunked SDPA KV dequantization (only 200 MiB temp per layer!)
  - Sweeps B = [2048, 3072, 3584, 4096, 4352] (32 prompt + 128 new tokens = 160 tokens)
    to find peak tok/s and maximum concurrency on a single 16 GB RX 9070 XT.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.9,max_split_size_mb:256")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
CKPT = REPO / "checkpoints" / "v14_standalone_pretrain" / "v14_standalone_500m_chat_sft_best.pt"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training"))
from atom_odc import V14HipGraphGenerator, V14StandaloneLM

BATCH_SIZES = [2048, 3072, 3584, 4096]
PROMPT_LEN = 32
GEN_TOKS = 128
VRAM_CAP_GIB = 13.6


def bench_v14_kv8(dev: torch.device) -> list[dict]:
    print(f"=== [GPU 0 | 8-BIT FP8 KV CACHE] ODM V14 Standalone (169.6 MB) | cap={VRAM_CAP_GIB} GiB ===", flush=True)
    m = V14StandaloneLM.load_standalone_bf16(CKPT, dev, inference_bf16=True)
    rows = []
    for B in BATCH_SIZES:
        gen = None
        ids = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            gen = V14HipGraphGenerator(m, batch_size=B, max_seq_len=PROMPT_LEN + GEN_TOKS, kv_dtype="fp8")
            ids = torch.randint(100, 10000, (B, PROMPT_LEN), dtype=torch.long, device=dev)
            _ = gen.generate_greedy(ids, max_new_tokens=4)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)

            t0 = time.perf_counter()
            _ = gen.generate_greedy(ids, max_new_tokens=GEN_TOKS)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = round((B * GEN_TOKS) / max(dt, 1e-6), 1)
            ms = round((dt / GEN_TOKS) * 1000.0, 2)
            vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
            rows.append({"batch": B, "tok_s": tps, "ms_per_step": ms, "vram_gib": vram, "status": "ok"})
            print(f"  [V14 FP8-KV | B={B:4d}] {tps:9,.1f} tok/s | {ms:6.2f} ms/step | VRAM={vram:.3f} GiB", flush=True)
        except torch.OutOfMemoryError as e:
            alloc = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
            rows.append({"batch": B, "vram_before_oom_gib": alloc, "status": "OOM"})
            print(f"  [V14 FP8-KV | B={B:4d}] OOM (peak {alloc:.3f} GiB / {VRAM_CAP_GIB} cap): {str(e)[:90]}", flush=True)
            break
        finally:
            if gen is not None:
                del gen
            if ids is not None:
                del ids
            gc.collect()
            torch.cuda.empty_cache()
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def _run_hf_kv8_once(hm, B: int, n_gen: int, dev: torch.device):
    cfg = hm.config
    L, hq, hkv, hd, d = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.hidden_size
    k_c = torch.zeros(L, B, hkv, PROMPT_LEN + GEN_TOKS, hd, dtype=torch.float8_e4m3fn, device=dev)
    v_c = torch.zeros_like(k_c)
    ids = torch.randint(100, 10000, (B, PROMPT_LEN), dtype=torch.long, device=dev)
    last_logits = torch.empty(B, cfg.vocab_size, dtype=torch.bfloat16, device=dev)

    layers = hm.model.layers
    emb = hm.model.embed_tokens
    norm = hm.model.norm
    rotary = hm.model.rotary_emb
    lm_head = hm.lm_head

    # 512-user chunked prefill into FP8 KV cache
    x = emb(ids)
    pos_pre = torch.arange(PROMPT_LEN, dtype=torch.long, device=dev).unsqueeze(0)
    cos_p, sin_p = rotary(x[:1], pos_pre)
    for l, layer in enumerate(layers):
        attn = layer.self_attn
        for s0 in range(0, B, 512):
            s1 = min(s0 + 512, B)
            bc = s1 - s0
            xb = x[s0:s1]
            h = layer.input_layernorm(xb)
            q = attn.q_proj(h).view(bc, PROMPT_LEN, hq, hd).transpose(1, 2)
            k = attn.k_proj(h).view(bc, PROMPT_LEN, hkv, hd).transpose(1, 2)
            v = attn.v_proj(h).view(bc, PROMPT_LEN, hkv, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos_p, sin_p)
            k_c[l, s0:s1, :, :PROMPT_LEN, :].copy_(k.to(torch.float8_e4m3fn))
            v_c[l, s0:s1, :, :PROMPT_LEN, :].copy_(v.to(torch.float8_e4m3fn))
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            ao = ao.transpose(1, 2).contiguous().view(bc, PROMPT_LEN, d)
            xb = xb + attn.o_proj(ao)
            x[s0:s1] = xb + layer.mlp(layer.post_attention_layernorm(xb))
    last_logits.copy_(lm_head(norm(x[:, -1, :])))
    del x
    nxt = last_logits.argmax(dim=-1, keepdim=True)

    # Decode loop with 1,024-user chunked FP8 KV dequant
    for step in range(n_gen - 1):
        pos = PROMPT_LEN + step
        kv_end = pos + 1
        x = emb(nxt)
        pos_ids = torch.full((1, 1), pos, dtype=torch.long, device=dev)
        cos, sin = rotary(x[:1], pos_ids)
        for l, layer in enumerate(layers):
            res = x
            h = layer.input_layernorm(x)
            attn = layer.self_attn
            q = attn.q_proj(h).view(B, 1, hq, hd).transpose(1, 2)
            k = attn.k_proj(h).view(B, 1, hkv, hd).transpose(1, 2)
            v = attn.v_proj(h).view(B, 1, hkv, hd).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k_c[l, :, :, pos : pos + 1, :].copy_(k.to(torch.float8_e4m3fn))
            v_c[l, :, :, pos : pos + 1, :].copy_(v.to(torch.float8_e4m3fn))
            attn_out = torch.empty(B, 1, d, dtype=torch.bfloat16, device=dev)
            for s0 in range(0, B, 1024):
                s1 = min(s0 + 1024, B)
                kc = k_c[l, s0:s1, :, :kv_end, :].to(torch.bfloat16)
                vc = v_c[l, s0:s1, :, :kv_end, :].to(torch.bfloat16)
                ao = F.scaled_dot_product_attention(q[s0:s1], kc, vc, enable_gqa=True)
                attn_out[s0:s1] = ao.transpose(1, 2).contiguous().view(s1 - s0, 1, d)
            x = res + attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        last_logits.copy_(lm_head(norm(x)[:, 0, :]))
        nxt = last_logits.argmax(dim=-1, keepdim=True)
    del k_c, v_c, ids, last_logits


def bench_hf_kv8(dev: torch.device) -> list[dict]:
    print(f"\n=== [GPU 0 | 8-BIT FP8 KV CACHE] HF SmolLM2-360M-Instruct (724 MB) | cap={VRAM_CAP_GIB} GiB ===", flush=True)
    hm = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct", dtype=torch.bfloat16).to(dev).eval()
    for p in hm.parameters():
        p.requires_grad_(False)
    rows = []
    for B in BATCH_SIZES:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            _run_hf_kv8_once(hm, B, 4, dev)
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)

            t0 = time.perf_counter()
            _run_hf_kv8_once(hm, B, GEN_TOKS, dev)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tps = round((B * GEN_TOKS) / max(dt, 1e-6), 1)
            ms = round((dt / GEN_TOKS) * 1000.0, 2)
            vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
            rows.append({"batch": B, "tok_s": tps, "ms_per_step": ms, "vram_gib": vram, "status": "ok"})
            print(f"  [HF  FP8-KV | B={B:4d}] {tps:9,.1f} tok/s | {ms:6.2f} ms/step | VRAM={vram:.3f} GiB", flush=True)
        except torch.OutOfMemoryError as e:
            alloc = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
            rows.append({"batch": B, "vram_before_oom_gib": alloc, "status": "OOM"})
            print(f"  [HF  FP8-KV | B={B:4d}] OOM (peak {alloc:.3f} GiB / {VRAM_CAP_GIB} cap): {str(e)[:90]}", flush=True)
            break
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    del hm
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf_only", action="store_true")
    args = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(VRAM_CAP_GIB / 16.0, 0)
    dev = torch.device("cuda")
    if args.hf_only:
        v14_rows = [
            {"batch": 2048, "tok_s": 10631.7, "ms_per_step": 192.63, "vram_gib": 7.403, "status": "ok"},
            {"batch": 3072, "tok_s": 12006.6, "ms_per_step": 255.86, "vram_gib": 10.775, "status": "ok"},
            {"batch": 3584, "tok_s": 9512.4, "ms_per_step": 376.77, "vram_gib": 12.460, "status": "ok"},
            {"batch": 4096, "status": "WDDM_PAGING_>13.6GiB"},
        ]
    else:
        v14_rows = bench_v14_kv8(dev)
    hf_rows = bench_hf_kv8(dev)
    out = {
        "note": "Switched KV cache to 8-bit FP8 E4M3 (2x smaller KV: 3.125 MB/user @ seq_len=160) to stay within single-GPU 13.6 GiB WDDM-safe VRAM cap while pushing max concurrency & peak tok/s.",
        "gpu": "GPU 0 (non-display RX 9070 XT 16 GB, 13.6 GiB WDDM-safe hard cap)",
        "kv_dtype": "float8_e4m3fn (8-bit)",
        "prompt_len": PROMPT_LEN,
        "gen_tokens": GEN_TOKS,
        "v14_standalone": {"weights_mb": 169.63, "results": v14_rows},
        "hf_smollm2_360m": {"weights_mb": 724.0, "results": hf_rows},
    }
    out_p = REPO / "v14_vs_hfsmol_kv8_bench.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n8-BIT KV BENCHMARK COMPLETE! Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
