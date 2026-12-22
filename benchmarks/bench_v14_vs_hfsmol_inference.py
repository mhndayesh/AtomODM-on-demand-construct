"""
bench_v14_vs_hfsmol_inference.py
================================
Concurrent 2-GPU Max-Concurrency Inference Speed & Compute Footprint Benchmark:
  - GPU 0: HuggingFaceTB/SmolLM2-360M-Instruct (724 MB dense BF16)
  - GPU 1: ODM V14 Standalone Pure-BF16 (169.63 MB standalone, 79.38 MB body, Vector-First HIP-Graph)

Tests:
  - Single-call interactive decode (`B = 1`, 128 new tokens)
  - Multi-concurrent sweep (`B = 4, 8, 16, 32, 64, 128, 256`, 128 new tokens each)
Logs: tok/s, ms/tok latency, peak VRAM (GiB), disk footprint (MB), weight footprint (MB),
and stops cleanly per-model if a batch size exceeds the 14.5/13.0 GiB VRAM safety cap.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
OUT_DIR = REPO / "checkpoints" / "v14_standalone_pretrain"
BATCH_SIZES = [1, 64, 128, 256, 512, 1024]
PROMPT_LEN = 32
GEN_TOKS = 128


def bench_hf_worker(out_path: Path, vram_cap_gib: float):
    import torch
    from transformers import AutoModelForCausalLM

    torch.cuda.set_per_process_memory_fraction(vram_cap_gib / 16.0, 0)
    device = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct", dtype=torch.bfloat16).to(device).eval()
    weight_mb = round(sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2), 2)
    rows = []

    for B in BATCH_SIZES:
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            ids = torch.randint(100, 10000, (B, PROMPT_LEN), dtype=torch.long, device=device)
            # Warmup 1 short call
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model.generate(ids, max_new_tokens=4, min_new_tokens=4, do_sample=False, pad_token_id=0)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)

            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model.generate(ids, max_new_tokens=GEN_TOKS, min_new_tokens=GEN_TOKS, do_sample=False, pad_token_id=0)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tot_tok = B * GEN_TOKS
            tps = round(tot_tok / max(dt, 1e-6), 1)
            ms_per_step = round((dt / GEN_TOKS) * 1000.0, 2)
            vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
            rows.append({"batch": B, "tok_s": tps, "ms_per_step": ms_per_step, "vram_gib": vram, "status": "ok"})
            print(f"  [GPU 0 | HF SmolLM2-360M | B={B:3d}] {tps:9,.1f} tok/s | {ms_per_step:6.2f} ms/step | VRAM={vram:.3f} GiB", flush=True)
            del ids
        except torch.OutOfMemoryError:
            rows.append({"batch": B, "status": "OOM"})
            print(f"  [GPU 0 | HF SmolLM2-360M | B={B:3d}] OOM at cap {vram_cap_gib} GiB", flush=True)
            break

    res = {
        "model": "HuggingFaceTB/SmolLM2-360M-Instruct (Dense BF16)",
        "weight_vram_mb": weight_mb,
        "dense_layers_mb": 630.0,
        "results": rows,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")


def bench_v14_worker(ckpt_path: Path, out_path: Path, vram_cap_gib: float):
    import torch

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "training"))
    from atom_odc import V14HipGraphGenerator, V14StandaloneLM

    torch.cuda.set_per_process_memory_fraction(vram_cap_gib / 16.0, 0)
    device = torch.device("cuda")
    m = V14StandaloneLM.load_standalone_bf16(ckpt_path, device, inference_bf16=True)
    fp = m.footprint_breakdown_mb()
    disk_mb = round(ckpt_path.stat().st_size / (1024 ** 2), 2)
    rows = []

    for B in BATCH_SIZES:
        gen = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(0)
            gen = V14HipGraphGenerator(m, batch_size=B, max_seq_len=PROMPT_LEN + GEN_TOKS)
            ids = torch.randint(100, 10000, (B, PROMPT_LEN), dtype=torch.long, device=device)
            # Warmup
            _ = gen.generate_greedy(ids, max_new_tokens=4)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(0)

            t0 = time.perf_counter()
            _ = gen.generate_greedy(ids, max_new_tokens=GEN_TOKS)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tot_tok = B * GEN_TOKS
            tps = round(tot_tok / max(dt, 1e-6), 1)
            ms_per_step = round((dt / GEN_TOKS) * 1000.0, 2)
            vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
            rows.append({"batch": B, "mode": gen.decode_mode, "tok_s": tps, "ms_per_step": ms_per_step, "vram_gib": vram, "status": "ok"})
            print(f"  [GPU 1 | V14 ({gen.decode_mode:14s}) | B={B:4d}] {tps:9,.1f} tok/s | {ms_per_step:6.2f} ms/step | VRAM={vram:.3f} GiB", flush=True)
            del ids, gen
            gen = None
        except torch.OutOfMemoryError:
            if gen is not None:
                del gen
            rows.append({"batch": B, "status": "OOM"})
            print(f"  [GPU 1 | V14 Standalone  | B={B:3d}] OOM at cap {vram_cap_gib} GiB", flush=True)
            break

    res = {
        "model": "ODM V14 Standalone Pure-BF16 (Vector-First HIP-Graph)",
        "disk_mb": disk_mb,
        "weight_vram_mb": fp["total_standalone_mb"],
        "body_32layers_mb": fp["body_32layers_mb"],
        "results": rows,
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["hf", "v14"], default=None)
    ap.add_argument("--ckpt", type=str, default=str(OUT_DIR / "v14_standalone_500m_chat_sft_best.pt"))
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--vram_cap", type=float, default=13.0)
    args = ap.parse_args()

    if args.worker == "hf":
        bench_hf_worker(Path(args.out), args.vram_cap)
        return
    if args.worker == "v14":
        bench_v14_worker(Path(args.ckpt), Path(args.out), args.vram_cap)
        return

    ckpt = Path(args.ckpt)
    if not ckpt.exists():
        ckpt = OUT_DIR / "v14_full_standalone_500m_best.pt"

    env0 = os.environ.copy(); env0["HIP_VISIBLE_DEVICES"] = "0"; env0["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env1 = os.environ.copy(); env1["HIP_VISIBLE_DEVICES"] = "1"; env1["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"

    out_hf = REPO / "_bench_inf_hf.json"
    out_v14 = REPO / "_bench_inf_v14.json"
    print(f"=== CONCURRENT 2-GPU MAX-CONCURRENCY BENCHMARK (B={BATCH_SIZES}, {GEN_TOKS} new tok) ===", flush=True)
    p0 = subprocess.Popen([sys.executable, "-u", __file__, "--worker", "hf", "--vram_cap", "14.5", "--out", str(out_hf)], env=env0)
    p1 = subprocess.Popen([sys.executable, "-u", __file__, "--worker", "v14", "--ckpt", str(ckpt), "--vram_cap", "11.5", "--out", str(out_v14)], env=env1)
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Benchmark failed: rc0={rc0}, rc1={rc1}")

    combined = {
        "prompt_len": PROMPT_LEN,
        "gen_tokens": GEN_TOKS,
        "hf_smollm2_360m": json.loads(out_hf.read_text(encoding="utf-8")),
        "v14_standalone": json.loads(out_v14.read_text(encoding="utf-8")),
    }
    out_hf.unlink(missing_ok=True)
    out_v14.unlink(missing_ok=True)
    final_p = REPO / "v14_vs_hfsmol_inference_bench.json"
    final_p.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\nBENCHMARK COMPLETE! Saved -> {final_p}", flush=True)


if __name__ == "__main__":
    main()
