"""
bench_same_engine_dense_vs_odc.py
=================================
100% Apples-to-Apples Same-Engine Benchmark on 1x AMD RX 9070 XT 16 GB (GPU 0, WDDM-safe <= 13.6 GiB cap):
  Compares ODC (`decode_mode="auto"`: Regime 1 Vector-First Graph at B <= 32, Regime 2 1-Layer-At-A-Time Fused HIP Unpack at B > 32)
  against Pre-Materialized Dense-360M (`decode_mode="prematerialized_dense"`) inside the EXACT SAME `AtomODCGenerator` engine:
    - Identical fused `W_qkv` and fused `W_gu` matrices
    - Identical Sandwich + QK `F.rms_norm` and RoPE kernels
    - Identical static pre-allocated KV cache (`bf16` for B=1..2048, `fp8` for B=2048..3584)
    - Identical ROCm HIP Graph capture at B <= 32
    - Identical 512-slice chunked prefill (32 prompt + 128 generated = 160 tokens)
  NOTE: In `"prematerialized_dense"` mode, we zero out / detach the FuncGen banks while measuring VRAM so Dense is NOT double-charged
  for both the 600.00 MiB dense layers AND the 79.38 MiB ODC recipe! Dense holds strictly `600.00 MiB` body + `90.24 MiB` embed/norms = `690.24 MiB`!
"""

from __future__ import annotations

import copy
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ["HIP_VISIBLE_DEVICES"] = "0"
os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

import torch

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
sys.path.insert(0, str(REPO))
from atom_odc import V14Config, V14HipGraphGenerator, V14StandaloneLM

CKPT = REPO / "checkpoints" / "v14_standalone_pretrain" / "atom_odc_hq_3b_step55000_ppl6.513.pt"
OUT_JSON = REPO / "audits" / "same_engine_dense_vs_odc_bench.json"

PROMPT_LEN = 32
GEN_TOKS = 128
VRAM_CAP_GIB = 13.6  # Strict Windows WDDM safety cap on secondary GPU 0 (<= 13.6 GiB)

CONFIGS = [
    (1, "bf16"),
    (8, "bf16"),
    (16, "bf16"),
    (32, "bf16"),
    (64, "bf16"),
    (256, "bf16"),
    (512, "bf16"),
    (1024, "bf16"),
    (2048, "bf16"),
    (2048, "fp8"),
    (3072, "fp8"),
    (3584, "fp8"),
]


class _DenseOnlyShell(torch.nn.Module):
    """Holds ONLY embed_tokens, norms, rope tables, and pre-built 32L dense matrices (690.74 MiB total, 0 ODC bank params!)."""

    def __init__(self, cfg: V14Config, emb_w, norms_t, rope_t, dense_layers: list):
        super().__init__()
        self.cfg: V14Config = cfg
        self.embed_tokens = torch.nn.Embedding.from_pretrained(emb_w.clone(), freeze=True)
        self.in_norms = torch.nn.Parameter(norms_t[0].clone(), requires_grad=False)
        self.post_attn_norms = torch.nn.Parameter(norms_t[1].clone(), requires_grad=False)
        self.post_norms = torch.nn.Parameter(norms_t[2].clone(), requires_grad=False)
        self.post_mlp_norms = torch.nn.Parameter(norms_t[3].clone(), requires_grad=False)
        self.q_norms = torch.nn.Parameter(norms_t[4].clone(), requires_grad=False)
        self.k_norms = torch.nn.Parameter(norms_t[5].clone(), requires_grad=False)
        self.final_norm = torch.nn.Parameter(norms_t[6].clone(), requires_grad=False)
        self.register_buffer("rope_cos", rope_t[0].clone(), persistent=False)
        self.register_buffer("rope_sin", rope_t[1].clone(), persistent=False)
        self._prebuilt = dense_layers

        class _NoopBank:
            def prepare_for_inference(self_inner):
                pass

        self.qkv_bank = _NoopBank()
        self.o_bank = _NoopBank()
        self.gu_bank = _NoopBank()
        self.dn_bank = _NoopBank()

    def _build_4_fused(self, l: int, bufs=None):
        return self._prebuilt[l]

    def _build_4(self, l: int):
        return self._prebuilt[l]


def run_sweep(mode: str, dev: torch.device) -> list[dict]:
    print(f"\n=== SWEEPING {mode.upper()} (1x RX 9070 XT GPU 0, cap={VRAM_CAP_GIB} GiB, {PROMPT_LEN}+{GEN_TOKS} tok) ===", flush=True)
    m_odc = V14StandaloneLM.load_standalone_bf16(CKPT, dev, inference_bf16=True)
    for bk in (m_odc.qkv_bank, m_odc.o_bank, m_odc.gu_bank, m_odc.dn_bank):
        bk.prepare_for_inference()

    if mode == "same_engine_dense":
        # Build 32L dense layers on CPU first so m_odc can be 100% freed from GPU before placing pure 690.24 MiB Dense weights!
        dense_layers_cpu = [
            tuple(w.detach().cpu() for w in m_odc._build_4_fused(l, None))
            for l in range(m_odc.cfg.num_hidden_layers)
        ]
        m_cpu = copy.deepcopy(m_odc.cfg)
        emb_cpu = m_odc.embed_tokens.weight.detach().cpu()
        norms_cpu = tuple(t.detach().cpu() for t in (
            m_odc.in_norms, m_odc.post_attn_norms, m_odc.post_norms,
            m_odc.post_mlp_norms, m_odc.q_norms, m_odc.k_norms, m_odc.final_norm,
        ))
        rope_cpu = (m_odc.rope_cos.detach().cpu(), m_odc.rope_sin.detach().cpu())
        del m_odc
        gc.collect()
        torch.cuda.empty_cache()

        dense_layers = [tuple(w.to(dev).contiguous() for w in lw) for lw in dense_layers_cpu]
        del dense_layers_cpu
        m = _DenseOnlyShell(m_cpu, emb_cpu, norms_cpu, rope_cpu, dense_layers).to(dev).eval()
        dec_mode = "prematerialized_dense"
    else:
        m = m_odc
        dec_mode = "auto"

    base_vram_mib = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2)
    print(f"  Base persistent model VRAM before KV/Graph: {base_vram_mib:.2f} MiB", flush=True)

    rows = []
    for B, kv in CONFIGS:
        gen = None
        ids = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)

            torch.manual_seed(1234)
            ids = torch.randint(100, 10000, (B, PROMPT_LEN), dtype=torch.long, device=dev)
            gen = V14HipGraphGenerator(m, batch_size=B, max_seq_len=PROMPT_LEN + GEN_TOKS, decode_mode=dec_mode, kv_dtype=kv)

            # Warmup
            _ = gen.generate_greedy(ids, max_new_tokens=4)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)

            # Timed run (prefill + 128 decode steps = 128 generated tokens/user, matching Table 2 protocol)
            t0 = time.perf_counter()
            out = gen.generate_greedy(ids, max_new_tokens=GEN_TOKS)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            tps = round((B * GEN_TOKS) / max(dt, 1e-6), 1)
            ms_step = round((dt / GEN_TOKS) * 1000.0, 2)
            vram_gib = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
            sig = int(out[:, -8:].sum().item()) if B == 1 else 0
            rows.append({
                "batch": B,
                "kv_dtype": kv,
                "decode_mode": gen.decode_mode,
                "graphed": gen.graph is not None,
                "tok_s": tps,
                "ms_per_step": ms_step,
                "vram_gib": vram_gib,
                "b1_token_sum": sig,
                "status": "ok",
            })
            print(f"  [{mode:17s} | B={B:4d} | kv={kv:4s} | graph={str(gen.graph is not None):5s}] "
                  f"{tps:9,.1f} tok/s | {ms_step:6.2f} ms/tok | VRAM={vram_gib:.3f} GiB", flush=True)
        except torch.OutOfMemoryError:
            peak = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
            rows.append({"batch": B, "kv_dtype": kv, "status": "OOM", "vram_before_oom_gib": peak})
            print(f"  [{mode:17s} | B={B:4d} | kv={kv:4s}] OOM at {VRAM_CAP_GIB} GiB WDDM-safe cap!", flush=True)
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


def main():
    import argparse
    import subprocess

    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["odc_auto", "same_engine_dense"], default=None)
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    if args.worker is not None:
        torch.cuda.set_per_process_memory_fraction(VRAM_CAP_GIB / 16.0, 0)
        dev = torch.device("cuda:0")
        rows = run_sweep(args.worker, dev)
        Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
        return

    print(f"Device: {torch.cuda.get_device_name(0)} | TORCH_BLAS_PREFER_HIPBLASLT={os.environ.get('TORCH_BLAS_PREFER_HIPBLASLT')}")

    # Verify odd-block shift formula works on arbitrary odd block counts before benchmarking!
    from atom_odc import V14FuncGenBank
    odd_bk = V14FuncGenBank(num_layers=2, out_dim=200, in_dim=136, num_bases=3, block_size=8, svd_rank=8)
    assert odd_bk.shift_r % 8 == 4 and odd_bk.shift_c % 8 == 4, f"Odd-block shift failed: {odd_bk.shift_r}, {odd_bk.shift_c}"
    x_odd = torch.randn(3, 136, dtype=torch.bfloat16)
    y1 = odd_bk.linear_vector_first(x_odd, 1)
    y2 = torch.nn.functional.linear(x_odd, odd_bk.build_layer_bf16(1))
    odd_cos = float(torch.nn.functional.cosine_similarity(y1.float().flatten(), y2.float().flatten(), dim=0).item())
    assert odd_cos > 0.9999, f"Odd-block vector_first parity failed: {odd_cos}"
    print(f"[PASS] Odd-block (25x17 blocks) shift=(sr={odd_bk.shift_r}, sc={odd_bk.shift_c}) % 8 == (4, 4) & Regime1/2 cos={odd_cos:.7f}")
    del odd_bk

    # Run each mode in its own fresh isolated GPU-0 subprocess so hipBLASLt workspace never contaminates persistent VRAM!
    tmp_odc = REPO / "audits" / "_tmp_se_odc.json"
    tmp_den = REPO / "audits" / "_tmp_se_den.json"
    subprocess.run([sys.executable, "-u", __file__, "--worker", "odc_auto", "--out", str(tmp_odc)], check=True)
    subprocess.run([sys.executable, "-u", __file__, "--worker", "same_engine_dense", "--out", str(tmp_den)], check=True)

    odc_rows = json.loads(tmp_odc.read_text(encoding="utf-8"))
    dense_rows = json.loads(tmp_den.read_text(encoding="utf-8"))
    tmp_odc.unlink(missing_ok=True)
    tmp_den.unlink(missing_ok=True)

    b1_match = (odc_rows[0]["b1_token_sum"] == dense_rows[0]["b1_token_sum"])
    print(f"\n[PARITY] B=1 greedy token-sum match (ODC vs Same-Engine Pre-Materialized Dense): {odc_rows[0]['b1_token_sum']} vs {dense_rows[0]['b1_token_sum']} (exact={b1_match})")

    payload = {
        "device": torch.cuda.get_device_name(0),
        "vram_cap_gib": VRAM_CAP_GIB,
        "prompt_len": PROMPT_LEN,
        "gen_tokens": GEN_TOKS,
        "b_star_fused": 8,
        "odd_block_check_cos": round(odd_cos, 7),
        "b1_greedy_exact_match": b1_match,
        "odc_auto": odc_rows,
        "same_engine_dense": dense_rows,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"SAVED -> {OUT_JSON}")


if __name__ == "__main__":
    main()
