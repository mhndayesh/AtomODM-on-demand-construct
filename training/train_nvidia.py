"""
training/train_nvidia.py
========================
Carbon-Copy NVIDIA CUDA Trainer for Atom ODC (matches `training/pretrain.py` 1:1).
  - Works out of the box on Colab (L4 / A100 / H100 / G4), RTX 3090/4090/5090, or multi-GPU NCCL DDP
    (`torchrun --nproc_per_node=N training/train_nvidia.py ...`)
  - Exact 1:1 parity with the AMD Dual-RX-9070-XT winner (`atom_odc_hq_3b`):
      * `V14StandaloneLMv3` (1x/step cached Pure-BF16 build + PrecastAll + zero redundant casts)
      * `chunked_ce_loss_and_grad_v2` with `z_loss_weight=1e-4` (exact analytical CE+z-loss backward)
      * Exact 3-group AdamW (`shared_bases`, `adapters_embed_svd`, `norms_alpha_beta` wd=0.0, `wd=0.1`)
      * Exact `--resume`, `--resume_opt`, `--start_step`, cosine LR schedule + 100-step `resume_ramp`
      * Top-K (`--keep_best 3`) lowest-PPL checkpoint rotation + 1 rolling `_opt.pt`
      * Optional 5-domain validation (`--val_pt`), deep X-ray telemetry, and live audit JSON
      * Zero-wait `BoundedBatchPrefetcher` over `uint16` NVMe memmap (`--data_bin`)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training"))
from atom_odc import V14Config
from atom_odc_train_v3 import V14StandaloneLMv3
from pretrain_common import BoundedBatchPrefetcher, collect_internal_numericals, make_param_groups


def setup_dist():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world, local_rank
    return 0, 1, 0


@torch.no_grad()
def evaluate_5dom_fast(
    model: V14StandaloneLMv3, val_domains: dict[str, np.ndarray], device: torch.device, seq_len: int = 512
) -> dict:
    """Fast exact 5-domain eval: builds the 32 BF16 layers ONCE per eval instead of 40x."""
    was_training = model.training
    model.eval()
    w_cache, norms_bf, embed_bf, _ = model.build_cached_step_weights_v3()
    dom_ppls = {}
    for dom, arr in val_domains.items():
        n_b = min(8, len(arr) // (4 * seq_len))
        tot_nll, tot_toks = 0.0, 0
        for bi in range(n_b):
            sl = arr[bi * 4 * seq_len : (bi + 1) * 4 * seq_len].reshape(4, seq_len).astype(np.int64)
            ids = torch.from_numpy(sl).to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden_cached_v3(ids[:, :-1], w_cache, norms_bf, embed_bf)
                logits = F.linear(h, embed_bf).float()
                nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")
                tot_nll += float(nll.item())
                tot_toks += int(ids[:, 1:].numel())
        dom_ppls[dom] = round(math.exp(min(20.0, tot_nll / max(1, tot_toks))), 3)
    del w_cache, norms_bf, embed_bf
    geo = math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / len(dom_ppls))
    if was_training:
        model.train()
    return {"geomean_ppl": round(geo, 3), "domains": dom_ppls}


def main():
    ap = argparse.ArgumentParser(description="Carbon-Copy NVIDIA CUDA Trainer for Atom ODC")
    ap.add_argument("--name", type=str, default="atom_odc_hq_3b")
    ap.add_argument("--data_bin", type=str, default="", help="Path to uint16 token memmap (.bin)")
    ap.add_argument("--val_pt", type=str, default="", help="Optional path to v14_full_val_5dom.pt")
    ap.add_argument("--out_dir", type=str, default="checkpoints/atom_odc_nvidia")
    ap.add_argument("--smoke", action="store_true", help="Run a 20-step synthetic smoke test on CUDA")
    ap.add_argument("--resume", type=str, default="", help="Pure-BF16 .pt checkpoint to resume")
    ap.add_argument("--resume_opt", type=str, default="", help="Exact AdamW _opt.pt state to resume")
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--steps", type=int, default=91560)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--mb", type=int, default=8, help="Micro-batch size per GPU (A100/L4/G4 can use 8-16!)")
    ap.add_argument("--ga", type=int, default=4, help="Gradient accumulation steps")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--ce_chunk", type=int, default=1024)
    ap.add_argument("--svd_rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--base_lr_mult", type=float, default=0.5)
    ap.add_argument("--keep_best", type=int, default=3, help="Keep only top-K lowest-PPL checkpoints on disk")
    ap.add_argument("--seed", type=int, default=1414)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--no_fused_fwd", action="store_true", help="Disable fused Triton/HIP forward unpack")
    ap.add_argument("--no_fused_bwd", action="store_true", help="Disable fused Triton/HIP backward (use eager autograd)")
    ap.add_argument("--compile", action="store_true", help="Use torch.compile (Inductor) on 32-layer transformer + chunked CE")
    ap.add_argument("--profile_phases", action="store_true", help="Measure exact per-phase ms breakdown on rank 0")
    args = ap.parse_args()

    rank, world, local_rank = setup_dist()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = V14Config(svd_rank=args.svd_rank, max_position_embeddings=max(2048, args.seq_len))
    if args.resume:
        model = V14StandaloneLMv3.load_standalone_bf16(Path(args.resume), device, ckpt_build=False)
    else:
        model = V14StandaloneLMv3(cfg, ckpt_build=False).to(device)
    params = [p for p in model.parameters() if p.requires_grad]

    if args.smoke or not args.data_bin:
        n_toks = 2_000_000
        train_mm = np.random.randint(0, model.cfg.vocab_size, size=n_toks, dtype=np.uint16)
        if args.smoke:
            args.steps = args.start_step + 20
            args.log_every = 5
            args.eval_every = 20
    else:
        train_mm = np.memmap(args.data_bin, dtype=np.uint16, mode="r")

    prefetcher = BoundedBatchPrefetcher(
        train_mm, args.mb, args.seq_len, seed=args.seed + 1009 * rank + 7919 * args.start_step, maxsize=2
    )
    val_domains = (
        torch.load(args.val_pt, map_location="cpu", weights_only=False)
        if (args.val_pt and Path(args.val_pt).exists())
        else None
    )
    sample_ids = (
        torch.from_numpy(val_domains["fineweb"][: 2 * 256].reshape(2, 256).astype(np.int64)).to(device)
        if val_domains is not None
        else None
    )

    groups = make_param_groups(model, peak_lr=args.lr, base_lr_mult=args.base_lr_mult, weight_decay=0.1)
    opt = torch.optim.AdamW(groups, fused=(device.type == "cuda"))
    opt_loaded = False
    if args.resume_opt and Path(args.resume_opt).exists():
        opt.load_state_dict(torch.load(args.resume_opt, map_location=device, weights_only=True))
        opt_loaded = True

    warmup = max(10, min(200, args.steps // 10))
    resume_ramp = 100 if (args.resume and args.start_step > 0) else 0

    def lr_lambda(s: int) -> float:
        if s < warmup:
            base = float(s + 1) / float(warmup)
        else:
            prog = float(s - warmup) / float(max(1, args.steps - warmup))
            base = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        if resume_ramp > 0 and args.start_step <= s < args.start_step + resume_ramp:
            ramp = 0.10 + 0.90 * float(s - args.start_step + 1) / float(resume_ramp)
            return base * ramp
        return base

    for pg in opt.param_groups:
        pg.setdefault("initial_lr", pg["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda, last_epoch=args.start_step - 1)

    if rank == 0:
        fp = model.footprint_breakdown_mb()
        print(
            f"[{args.name} NVIDIA-PURE-BF16] world={world} | GPU={torch.cuda.get_device_name(device)} | "
            f"mb={args.mb} ga={args.ga} L={args.seq_len} global_tok/step={world * args.mb * args.ga * args.seq_len:,} | "
            f"Total={fp['total_standalone_mb']} MB | FusedFwd={not args.no_fused_fwd} | FusedBwd={not args.no_fused_bwd} | "
            f"Compile={args.compile} | CE_chunk={args.ce_chunk} | KeepBest={args.keep_best} | opt_loaded={opt_loaded}",
            flush=True,
        )

    # Optional TorchInductor fusion for 32-layer transformer + chunked CE elementwise passes
    fwd_fn = model.forward_hidden_cached_v3
    ce_chunk_fn = None
    if args.compile:
        def _ce_chunk_core(hc_bf: torch.Tensor, tc: torch.Tensor, lm_w_bf: torch.Tensor, inv_N: float, z_w: float):
            logits = F.linear(hc_bf, lm_w_bf).float()
            lse = torch.logsumexp(logits, dim=-1)
            tgt_logits = logits.gather(1, tc.unsqueeze(1)).squeeze(1)
            ce_part = (lse - tgt_logits).sum()
            z_part = (z_w * (lse * lse)).sum() if z_w > 0.0 else torch.zeros((), dtype=torch.float32, device=hc_bf.device)
            probs = torch.exp(logits - lse.unsqueeze(1))
            if z_w > 0.0:
                probs = probs * (1.0 + 2.0 * z_w * lse).unsqueeze(1)
            probs = probs.scatter_add(1, tc.unsqueeze(1), torch.full((hc_bf.size(0), 1), -1.0, dtype=torch.float32, device=hc_bf.device))
            d_logits_bf = (probs * inv_N).to(torch.bfloat16)
            h_g = torch.matmul(d_logits_bf, lm_w_bf)
            return ce_part, z_part, h_g, d_logits_bf

        fwd_fn = torch.compile(model.forward_hidden_cached_v3)
        ce_chunk_fn = torch.compile(_ce_chunk_core)

    eval_steps = sorted(set([args.eval_every * k for k in range(1, args.steps // args.eval_every + 1)] + [args.steps]))
    live_json_p = out_dir / f"{args.name}_audit.json"
    history, best_ppl = [], 1e9
    top_k_ckpts: list[tuple[float, int, str]] = []
    if rank == 0 and args.resume and live_json_p.exists():
        try:
            prev = json.loads(live_json_p.read_text(encoding="utf-8"))
            history = [h for h in prev.get("history", []) if h["step"] <= args.start_step]
            best_ppl = float(prev.get("best_ppl", 1e9))
            for item in prev.get("top_k_ckpts", []):
                if Path(item["path"]).exists():
                    top_k_ckpts.append((float(item["ppl"]), int(item["step"]), str(item["path"])))
            top_k_ckpts.sort(key=lambda x: x[0])
        except Exception:
            pass

    w_grad_bf_acc = torch.empty_like(model.embed_tokens.weight, dtype=torch.bfloat16)
    inv_ga = 1.0 / float(args.ga)
    ce_ema = None
    t0 = time.perf_counter()
    t_interval = t0
    interval_steps = 0
    local_step = 0
    phase_ms = {"build": 0.0, "fwd": 0.0, "ce": 0.0, "bwd_mb": 0.0, "bwd_fg": 0.0, "opt": 0.0, "n": 0}
    model.train()

    try:
        for st in range(args.start_step + 1, args.steps + 1):
            local_step += 1
            interval_steps += 1
            do_prof = bool(args.profile_phases and rank == 0 and local_step > 5)
            opt.zero_grad(set_to_none=True)
            w_grad_bf_acc.zero_()

            if do_prof:
                torch.cuda.synchronize(); tp0 = time.perf_counter()
            w_cache, norms_bf, embed_bf, bases_bf_leaves = model.build_cached_step_weights_v3(use_fused=not args.no_fused_fwd)
            if do_prof:
                torch.cuda.synchronize(); phase_ms["build"] += (time.perf_counter() - tp0) * 1000.0

            ce_gpu = torch.zeros((), dtype=torch.float32, device=device)
            z_gpu = torch.zeros((), dtype=torch.float32, device=device)

            for _g in range(args.ga):
                ids = prefetcher.next_batch().to(device=device, non_blocking=True)
                inp, tgt = ids[:, :-1], ids[:, 1:]
                if do_prof:
                    torch.cuda.synchronize(); tp1 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = fwd_fn(inp, w_cache, norms_bf, embed_bf)
                if do_prof:
                    torch.cuda.synchronize(); tp2 = time.perf_counter()
                    phase_ms["fwd"] += (tp2 - tp1) * 1000.0
                if ce_chunk_fn is not None:
                    d_hid = model.cfg.hidden_size
                    h_2d = h.reshape(-1, d_hid)
                    t_1d = tgt.reshape(-1)
                    n_tok = h_2d.size(0)
                    inv_n = 1.0 / float(n_tok)
                    h_grad_2d = torch.empty_like(h_2d)
                    ce_sum = torch.zeros((), dtype=torch.float32, device=device)
                    z_sum = torch.zeros((), dtype=torch.float32, device=device)
                    lm_w_det = embed_bf.detach()
                    with torch.no_grad():
                        for c0 in range(0, n_tok, args.ce_chunk):
                            c1 = min(n_tok, c0 + args.ce_chunk)
                            hc_bf = h_2d[c0:c1].to(torch.bfloat16)
                            ce_p, z_p, hg_p, dlg_bf = ce_chunk_fn(hc_bf, t_1d[c0:c1], lm_w_det, inv_n, 1e-4)
                            ce_sum.add_(ce_p)
                            z_sum.add_(z_p)
                            h_grad_2d[c0:c1].copy_(hg_p)
                            if inv_ga != 1.0:
                                dlg_bf = dlg_bf * inv_ga
                            w_grad_bf_acc.addmm_(dlg_bf.t(), hc_bf)
                    ce_c, z_c, h_grad = ce_sum * inv_n, z_sum * inv_n, h_grad_2d.view_as(h)
                else:
                    ce_c, z_c, h_grad = model.chunked_ce_loss_and_grad_v2(
                        h, tgt, embed_bf.detach(), w_grad_bf_acc, inv_ga=inv_ga, chunk_tokens=args.ce_chunk, z_loss_weight=1e-4
                    )
                if do_prof:
                    torch.cuda.synchronize(); tp3 = time.perf_counter()
                    phase_ms["ce"] += (tp3 - tp2) * 1000.0
                ((h * h_grad).sum() * inv_ga).backward()
                if do_prof:
                    torch.cuda.synchronize(); tp4 = time.perf_counter()
                    phase_ms["bwd_mb"] += (tp4 - tp3) * 1000.0
                ce_gpu.add_(ce_c * inv_ga)
                z_gpu.add_(z_c * inv_ga)
                del ids, inp, tgt, h, h_grad

            if do_prof:
                torch.cuda.synchronize(); tp5 = time.perf_counter()
            model.backward_cached_step_weights_v3(
                w_cache, norms_bf, embed_bf, bases_bf_leaves, w_grad_bf_acc, use_analytical=not args.no_fused_bwd
            )
            del w_cache, norms_bf, embed_bf, bases_bf_leaves
            if do_prof:
                torch.cuda.synchronize(); phase_ms["bwd_fg"] += (time.perf_counter() - tp5) * 1000.0

            if world > 1:
                for p in params:
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

            ce_step = float(ce_gpu.item())
            z_step = float(z_gpu.item())
            ce_ema = ce_step if ce_ema is None else (0.95 * ce_ema + 0.05 * ce_step)
            if do_prof:
                torch.cuda.synchronize(); tp6 = time.perf_counter()
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            opt.step()
            sched.step()
            if do_prof:
                torch.cuda.synchronize()
                phase_ms["opt"] += (time.perf_counter() - tp6) * 1000.0
                phase_ms["n"] += 1

            if rank == 0 and (local_step == 20 or st % args.log_every == 0):
                dt_now = time.perf_counter() - t0
                tps = (local_step * world * args.mb * args.ga * args.seq_len) / max(dt_now, 1e-6)
                vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                print(
                    f"  [{args.name} | Step {st:5d}/{args.steps}] ce={ce_step:.3f} (ema={ce_ema:.3f}) "
                    f"z={z_step:.5f} gnorm={gnorm:.2f} | {tps:,.0f} tok/s | VRAM={vram:.2f} GiB",
                    flush=True,
                )

            if rank == 0 and st in eval_steps:
                dt_int = time.perf_counter() - t_interval
                int_tps = (interval_steps * world * args.mb * args.ga * args.seq_len) / max(dt_int, 1e-6)
                cum_tps = (local_step * world * args.mb * args.ga * args.seq_len) / max(time.perf_counter() - t0, 1e-6)
                vram = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                ev = evaluate_5dom_fast(model, val_domains, device, seq_len=512) if val_domains is not None else {"geomean_ppl": round(math.exp(min(20.0, ce_ema)), 3), "domains": {}}
                xray = collect_internal_numericals(model, sample_ids) if sample_ids is not None else None
                cur_ppl = float(ev["geomean_ppl"])
                if cur_ppl < best_ppl:
                    best_ppl = cur_ppl
                if len(top_k_ckpts) < args.keep_best or cur_ppl < top_k_ckpts[-1][0]:
                    ckpt_p = out_dir / f"{args.name}_step{st}_ppl{cur_ppl:.3f}.pt"
                    model.save_standalone_bf16(ckpt_p)
                    top_k_ckpts.append((cur_ppl, st, str(ckpt_p)))
                    top_k_ckpts.sort(key=lambda x: x[0])
                    while len(top_k_ckpts) > args.keep_best:
                        _, _, drop_p = top_k_ckpts.pop()
                        Path(drop_p).unlink(missing_ok=True)
                torch.save(opt.state_dict(), out_dir / f"{args.name}_opt.pt")
                nan_cnt = xray["param_health"]["nan"] if xray else 0
                print(
                    f"  [{args.name} EVAL | Step {st:5d}/{args.steps}] {int_tps:,.0f} tok/s | VRAM={vram:.2f} GiB | "
                    f"PPL={cur_ppl} | NaN={nan_cnt}",
                    flush=True,
                )
                history.append({"step": st, "tokens_seen": st * world * args.mb * args.ga * args.seq_len, "ce_ema": round(ce_ema, 4), "tok_s": round(int_tps, 1), "vram_gib": round(vram, 2), "val": ev})
                live_json_p.write_text(
                    json.dumps(
                        {
                            "name": args.name,
                            "engine": "nvidia_v3_pure_bf16",
                            "status": "running" if st < args.steps else "complete",
                            "world": world,
                            "step": st,
                            "steps": args.steps,
                            "best_ppl": best_ppl,
                            "top_k_ckpts": [{"ppl": p, "step": s, "path": path} for p, s, path in top_k_ckpts],
                            "avg_tok_s": round(cum_tps, 1),
                            "peak_vram_gib": round(vram, 2),
                            "history": history,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                gc.collect()
                torch.cuda.empty_cache()
                t_interval = time.perf_counter()
                interval_steps = 0

        if rank == 0 and phase_ms["n"] > 0:
            pm = {k: round(phase_ms[k] / max(1, phase_ms["n"]), 2) for k in ("build", "fwd", "ce", "bwd_mb", "bwd_fg", "opt")}
            print(
                f"  [PHASE PROFILE avg/{phase_ms['n']}st | total={round(sum(pm.values()), 1)}ms] "
                f"build={pm['build']}ms | fwd={pm['fwd']}ms | ce={pm['ce']}ms | bwd_mb={pm['bwd_mb']}ms | "
                f"bwd_fg={pm['bwd_fg']}ms | opt={pm['opt']}ms",
                flush=True,
            )
    finally:
        prefetcher.close()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
