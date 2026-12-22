"""
eval_v14_standalone.py
======================
Standalone Zero-Teacher Evaluation & ROCm HIP-Graph Inference Benchmark
for any saved pure-BF16 `V14StandaloneLM` `.pt` checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training"))
from atom_odc import V14HipGraphGenerator, V14StandaloneLM
from pretrain_common import OUT_DIR, collect_internal_numericals, evaluate_5dom

PROMPTS = [
    "The capital of France is",
    "def is_palindrome(text):\n",
    "To solve 3x + 5 = 20, first",
    "Water boils at 100 degrees Celsius because",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda")
    ckpt_p = Path(args.ckpt)
    m = V14StandaloneLM.load_standalone_bf16(ckpt_p, device)
    val = torch.load(OUT_DIR / "v14_full_val_5dom.pt", map_location="cpu", weights_only=False)
    ev = evaluate_5dom(m, val, device, seq_len=512)
    sample_ids = torch.from_numpy(val["fineweb"][: 2 * 256].reshape(2, 256).astype("int64")).to(device)
    xray = collect_internal_numericals(m, sample_ids)
    print(f"RELOAD 5Dom PPL={ev['geomean_ppl']} | domains={ev['domains']} | NaN={xray['param_health']['nan']}", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    gen = V14HipGraphGenerator(m, batch_size=1, max_seq_len=256)
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")

    outs = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.to(device)
        out_ids = gen.generate_greedy(ids, max_new_tokens=64)
        txt = tok.decode(out_ids[0], skip_special_tokens=True)
        outs.append({"prompt": p, "output": txt})
    torch.cuda.synchronize()
    tps = round((len(PROMPTS) * 64) / max(time.perf_counter() - t0, 1e-6), 1)
    vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
    print(f"HIP-GRAPH B=1: {tps} tok/s | Standalone Peak VRAM={vram} GiB", flush=True)
    for item in outs:
        print(f"\n--- {item['prompt']!r} ---\n{item['output']}", flush=True)

    res = {
        "ckpt": str(ckpt_p),
        "disk_mb": round(ckpt_p.stat().st_size / (1024 ** 2), 2),
        "reload_5dom": ev,
        "xray": xray,
        "hip_b1_tok_s": tps,
        "hip_standalone_vram_gib": vram,
        "samples": outs,
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
