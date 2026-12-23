"""
run_chat.py
===========
Universal 1-Command Runner for Atom ODC (NVIDIA CUDA & AMD ROCm)!
  - Auto-downloads `atom_odc_500m_chat_sft_bf16.pt` from Hugging Face if --ckpt is not given.
  - Auto-selects the fastest fused unpack kernel:
      * AMD ROCm (gfx1201): Native `hiprtc` HIP C++ kernel (`atom_odc_fused_hip.py`, 330 us/layer)
      * NVIDIA CUDA / Linux ROCm: Native Triton fused kernel (`atom_odc_fused_triton.py`)
      * Fallback: Pure PyTorch (`--no-fused`)
  - Supports interactive chat, single prompt (`--prompt`), or quick speed check (`--bench`).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Automatically unlock RDNA4 WMMA matrix cores on AMD ROCm (harmless no-op on NVIDIA CUDA)
os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")

import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from atom_odc import AtomODC, AtomODCGenerator


def resolve_checkpoint(ckpt_arg: str, repo_id: str, filename: str) -> Path:
    if ckpt_arg:
        p = Path(ckpt_arg)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {p}")
        return p
    for cand in (
        HERE / "checkpoints" / "v14_standalone_pretrain" / "atom_odc_3b_chat_sft_best.pt",
        HERE / "checkpoints" / "v14_standalone_pretrain" / "v14_standalone_500m_chat_sft_best.pt",
    ):
        if cand.exists():
            return cand
    from huggingface_hub import hf_hub_download
    print(f"Downloading {filename} from {repo_id}...", flush=True)
    return Path(hf_hub_download(repo_id=repo_id, filename=filename))


def main():
    ap = argparse.ArgumentParser(description="Run Atom ODC (NVIDIA CUDA & AMD ROCm)")
    ap.add_argument("--ckpt", type=str, default="", help="Local .pt checkpoint path (downloads from HF if omitted)")
    ap.add_argument("--repo", type=str, default="mhndayesh/AtomODC-on-demand-construct")
    ap.add_argument("--file", type=str, default="atom_odc_500m_chat_sft_bf16.pt")
    ap.add_argument("--prompt", type=str, default="", help="Single prompt (omit for interactive chat)")
    ap.add_argument("--max_tokens", type=int, default=160)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--kv_dtype", choices=["bf16", "fp8"], default="bf16")
    ap.add_argument("--no_fused", action="store_true", help="Disable fused HIP/Triton unpack kernel (pure PyTorch fallback)")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution (safe while GPUs are busy training)")
    ap.add_argument("--bench", action="store_true", help="Run a quick B=1 & B=64 speed/VRAM sanity benchmark")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_fused = (not args.no_fused) and (device.type == "cuda")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    backend = "AMD ROCm" if (device.type == "cuda" and getattr(torch.version, "hip", None)) else ("NVIDIA CUDA" if device.type == "cuda" else "CPU")
    print(f"[Atom ODC] Device: {gpu_name} ({backend}) | fused={use_fused} | kv={args.kv_dtype}", flush=True)

    ckpt_path = resolve_checkpoint(args.ckpt, args.repo, args.file)
    model = AtomODC.load_standalone_bf16(ckpt_path, device, inference_bf16=True)

    if args.bench:
        for B in (1, 64):
            torch.cuda.reset_peak_memory_stats(0) if device.type == "cuda" else None
            gen = AtomODCGenerator(model, batch_size=B, max_seq_len=160, kv_dtype=args.kv_dtype, use_fused_hip=not args.no_fused)
            ids = torch.randint(100, 10000, (B, 32), dtype=torch.long, device=device)
            _ = gen.generate_greedy(ids, max_new_tokens=4)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(0)
            t0 = time.perf_counter()
            _ = gen.generate_greedy(ids, max_new_tokens=128)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            vram = (torch.cuda.max_memory_allocated(0) / (1024 ** 3)) if device.type == "cuda" else 0.0
            print(f"  [B={B:3d} | {gen.decode_mode:14s}] {B*128/dt:8,.1f} tok/s | {dt/128*1000:5.2f} ms/step | VRAM={vram:.3f} GiB", flush=True)
            del gen, ids
        return

    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
    gen = AtomODCGenerator(model, batch_size=1, max_seq_len=1024, kv_dtype=args.kv_dtype, use_fused_hip=use_fused)
    vram = (torch.cuda.max_memory_allocated(0) / (1024 ** 3)) if device.type == "cuda" else 0.0
    print(f"[Atom ODC Ready] All {model.cfg.num_hidden_layers} layers active | Standalone VRAM={vram:.3f} GiB | Multi-turn ON ('clear' to reset, 'quit' to exit)\n", flush=True)

    if args.prompt:
        t0 = time.perf_counter()
        ans, n = gen.chat(tok, args.prompt, max_new_tokens=args.max_tokens, temperature=args.temp)
        dt = time.perf_counter() - t0
        print(ans)
        print(f"\n({n} tokens in {dt:.2f}s = {n/max(dt,1e-6):.1f} tok/s)")
        return

    history: list[tuple[str, str]] = []
    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("quit", "exit"):
            break
        if user_msg.lower() in ("clear", "reset"):
            history.clear()
            print("  [Conversation history cleared]\n", flush=True)
            continue
        t0 = time.perf_counter()
        ans, n = gen.chat(tok, user_msg, max_new_tokens=args.max_tokens, temperature=args.temp, history=history)
        dt = time.perf_counter() - t0
        history.append((user_msg, ans))
        print(f"Atom ODC: {ans}\n  [{n} tok | {n/max(dt,1e-6):.1f} tok/s | turns={len(history)}]\n", flush=True)


if __name__ == "__main__":
    main()
