"""
training/train_nvidia.py
========================
Standard NVIDIA CUDA Pretraining & Fine-Tuning Pipeline for Atom ODC!
  - Works out of the box on any NVIDIA GPU (RTX 3090/4090/5090, L4, A100, H100, Colab)
  - Supports single-GPU (`python training/train_nvidia.py ...`) and multi-GPU NCCL DDP
    (`torchrun --nproc_per_node=N training/train_nvidia.py ...`)
  - Uses standard PyTorch Pure-BF16 cached-step training (`V14StandaloneLMv3` = 1x/step
    layer build + PrecastAll + fused analytical CE + AdamW(fused=True) + optional torch.compile)
  - Reads any uint16 flat token `.bin` memmap (or generates a synthetic smoke-test stream with `--smoke`)
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training"))
from atom_odc import AtomODCConfig, AtomODC
from atom_odc_train_v3 import V14StandaloneLMv3


def setup_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world, local_rank
    return 0, 1, 0


def main():
    ap = argparse.ArgumentParser(description="Standard NVIDIA CUDA Trainer for Atom ODC")
    ap.add_argument("--data_bin", type=str, default="", help="Path to uint16 token memmap (.bin)")
    ap.add_argument("--smoke", action="store_true", help="Run a 20-step synthetic smoke test on CUDA")
    ap.add_argument("--resume", type=str, default="", help="Optional pure-BF16 .pt checkpoint to resume/fine-tune")
    ap.add_argument("--out", type=str, default="atom_odc_nvidia_ckpt.pt")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--mb", type=int, default=4, help="Micro-batch size per GPU")
    ap.add_argument("--ga", type=int, default=4, help="Gradient accumulation steps")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base_lr_mult", type=float, default=0.5)
    ap.add_argument("--log_every", type=int, default=20)
    args = ap.parse_args()

    rank, world, local_rank = setup_dist()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42 + rank)

    if args.resume:
        base = AtomODC.load_standalone_bf16(Path(args.resume), device, ckpt_build=False)
        model = V14StandaloneLMv3(base.cfg, ckpt_build=False).to(device)
        model.load_state_dict(base.state_dict())
        del base
    else:
        model = V14StandaloneLMv3(AtomODCConfig(), ckpt_build=False).to(device)

    # Separate LR for shared bases vs per-layer functional params
    base_params, other_params = [], []
    for name, p in model.named_parameters():
        if name.endswith(".bases"):
            base_params.append(p)
        else:
            other_params.append(p)
    opt = torch.optim.AdamW(
        [{"params": base_params, "lr": args.lr * args.base_lr_mult}, {"params": other_params, "lr": args.lr}],
        betas=(0.9, 0.95),
        weight_decay=0.05,
        fused=(device.type == "cuda"),
    )

    if args.smoke or not args.data_bin:
        n_toks = 2_000_000
        mm = np.random.randint(0, model.cfg.vocab_size, size=n_toks, dtype=np.uint16)
        if args.smoke:
            args.steps = min(args.steps, 20)
            args.log_every = 5
    else:
        mm = np.memmap(args.data_bin, dtype=np.uint16, mode="r")
        n_toks = len(mm)

    if rank == 0:
        fp = model.footprint_breakdown_mb()
        print(f"[Atom ODC NVIDIA] world={world} | GPU={torch.cuda.get_device_name(device)} | "
              f"standalone={fp['total_standalone_mb']} MB (body={fp['body_32layers_mb']} MB) | "
              f"global_tok/step={world * args.mb * args.ga * args.seq_len:,}", flush=True)

    rng = np.random.default_rng(1337 + rank)
    t_start = time.perf_counter()
    ce_ema = None

    for step in range(1, args.steps + 1):
        # Cosine LR with 5% warmup
        warm = max(1, int(0.05 * args.steps))
        if step <= warm:
            mult = step / warm
        else:
            prog = (step - warm) / max(1, args.steps - warm)
            mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * args.base_lr_mult * mult
        opt.param_groups[1]["lr"] = args.lr * mult

        opt.zero_grad(set_to_none=True)
        w_cache, norms_bf, emb_bf, bases_bf = model.build_cached_step_weights_v3()
        w_grad_bf = torch.zeros_like(emb_bf)
        ce_sum = 0.0

        for _ in range(args.ga):
            starts = rng.integers(0, n_toks - args.seq_len - 1, size=args.mb)
            batch = np.stack([mm[s : s + args.seq_len + 1] for s in starts]).astype(np.int64)
            t_b = torch.from_numpy(batch).to(device, non_blocking=True)
            inp, tgt = t_b[:, :-1], t_b[:, 1:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden_cached_v3(inp, w_cache, norms_bf, emb_bf)
                ce_t, _ = model.chunked_ce_loss_and_grad_v3(h, tgt, emb_bf, w_grad_bf, scale=1.0 / args.ga, chunk_tokens=1024)
            ce_sum += float(ce_t.item()) / args.ga

        model.backward_cached_step_weights_v3(w_cache, norms_bf, emb_bf, bases_bf, w_grad_bf)

        if world > 1:
            for p in model.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        ce_ema = ce_sum if ce_ema is None else (0.9 * ce_ema + 0.1 * ce_sum)
        if rank == 0 and (step % args.log_every == 0 or step == args.steps):
            dt = time.perf_counter() - t_start
            tps = (step * world * args.mb * args.ga * args.seq_len) / max(dt, 1e-6)
            vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            print(f"  [Step {step:5d}/{args.steps}] ce={ce_sum:.4f} (ema={ce_ema:.4f}) | gnorm={gnorm:.3f} | {tps:,.0f} tok/s | VRAM={vram:.2f} GiB", flush=True)

    if rank == 0:
        mb = model.save_standalone_bf16(Path(args.out))
        print(f"Saved standalone Pure-BF16 checkpoint -> {args.out} ({mb} MB)", flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
