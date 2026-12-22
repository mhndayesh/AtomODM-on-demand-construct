"""
pretrain_v14_standalone_v2.py
=============================
Non-destructive V2 High-Speed Dual-GPU Standalone Pretrainer.
100% compatible with V1 checkpoints (can resume directly from Step 6,000 `_last.pt`!)
AND saves `optimizer.pt` on every eval so future resumes are 100% exact!

Speed Upgrades over V1:
  1. 1x/step cached BF16 dense weights (`build_cached_step_weights` + `backward_cached_step_weights`)
     -> cuts 256 layer rebuilds/step down to 32 fwd + 32 bwd (100% exact chain-rule gradients!).
  2. Analytical Fused `chunked_ce_loss_and_grad_v2` (zero 189 MB per-chunk casts/allocs,
     single `logsumexp`, zero per-chunk `.item()` syncs!).
  3. 0.5M-float L3-cache-resident 20-thread (10/rank) half-split DDP sync + dead-peer guard.
  4. Saves `optimizer.pt` alongside `best.pt`/`last.pt` + 50-step `ce_ema` + per-interval `tok/s`.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
sys.path.insert(0, str(REPO))
from odm_v14_standalone import V14Config
from odm_v14_standalone_v2 import V14StandaloneLMv2
from pretrain_v14_standalone import (
    OUT_DIR,
    BoundedBatchPrefetcher,
    assign_process_to_job,
    collect_internal_numericals,
    create_windows_ram_cap_job,
    evaluate_5dom,
    make_param_groups,
)


def run_worker(args):
    torch.set_num_threads(10)
    torch.cuda.set_per_process_memory_fraction(args.vram_cap / 16.0, 0)
    device = torch.device("cuda")
    rank = args.rank
    world = args.world

    torch.manual_seed(args.seed)
    cfg = V14Config(svd_rank=args.svd_rank, max_position_embeddings=max(2048, args.seq_len))
    if args.resume:
        model = V14StandaloneLMv2.load_standalone_bf16(Path(args.resume), device, ckpt_build=False)
    else:
        model = V14StandaloneLMv2(cfg, ckpt_build=False).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    total_elems = sum(p.numel() for p in params)

    train_mm = np.memmap(OUT_DIR / "v14_full_13dom_train.bin", dtype=np.uint16, mode="r")
    prefetcher = BoundedBatchPrefetcher(train_mm, args.mb, args.seq_len, seed=args.seed + 1009 * rank + 7919 * args.start_step, maxsize=2)
    val_domains = torch.load(OUT_DIR / "v14_full_val_5dom.pt", map_location="cpu", weights_only=False)

    shm_grad = shm_ctrl = None
    grad_buf = ctrl_buf = None
    flat_gpu = None
    half = total_elems // 2
    if world == 2:
        shm_grad = shared_memory.SharedMemory(name=args.shm_grad)
        shm_ctrl = shared_memory.SharedMemory(name=args.shm_ctrl)
        grad_buf = np.ndarray((2, total_elems), dtype=np.uint16, buffer=shm_grad.buf)
        ctrl_buf = np.ndarray((16,), dtype=np.int64, buffer=shm_ctrl.buf)
        flat_gpu = torch.empty(total_elems, dtype=torch.bfloat16, device=device)

    def sync_barrier(slot_val: int):
        ctrl_buf[rank] = slot_val
        other = 1 - rank
        while ctrl_buf[other] < slot_val:
            if ctrl_buf[2] < 0:
                raise RuntimeError("Peer rank failed; aborting sync barrier cleanly.")
            time.sleep(0.00005)

    def allreduce_grads_ddp(step_idx: int) -> float:
        t_s = time.perf_counter()
        off = 0
        for p in params:
            n = p.numel()
            if p.grad is not None:
                flat_gpu[off : off + n].copy_(p.grad.view(-1).to(torch.bfloat16))
            else:
                flat_gpu[off : off + n].zero_()
            off += n
        shm_t = torch.from_numpy(grad_buf).view(torch.bfloat16)
        shm_t[rank].copy_(flat_gpu, non_blocking=False)
        sync_barrier(step_idx * 3 - 2)

        # 0.5M-float L3-cache-resident tiles (2 MB FP32/rank -> fits comfortably in 33 MB shared L3!)
        s0, s1 = (0, half) if rank == 0 else (half, total_elems)
        tile = 524_288
        for c0 in range(s0, s1, tile):
            c1 = min(s1, c0 + tile)
            a_t = shm_t[0, c0:c1].float()
            a_t.add_(shm_t[1, c0:c1].float()).mul_(0.5)
            shm_t[0, c0:c1].copy_(a_t.to(torch.bfloat16))
        sync_barrier(step_idx * 3 - 1)

        flat_gpu.copy_(shm_t[0], non_blocking=False)
        sync_barrier(step_idx * 3)

        off = 0
        for p in params:
            n = p.numel()
            p.grad.copy_(flat_gpu[off : off + n].view_as(p).to(p.dtype))
            off += n
        return (time.perf_counter() - t_s) * 1000.0

    groups = make_param_groups(model, peak_lr=args.lr, base_lr_mult=args.base_lr_mult, weight_decay=0.1)
    opt = torch.optim.AdamW(groups, fused=True)
    opt_loaded = False
    if args.resume_opt and Path(args.resume_opt).exists():
        opt.load_state_dict(torch.load(args.resume_opt, map_location=device, weights_only=True))
        opt_loaded = True

    warmup = max(10, min(200, args.steps // 10))
    resume_ramp = 50 if (args.resume and args.start_step > 0 and not opt_loaded) else 0

    def lr_lambda(s: int) -> float:
        if s < warmup:
            base = float(s + 1) / float(warmup)
        else:
            prog = float(s - warmup) / float(max(1, args.steps - warmup))
            base = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        if resume_ramp > 0 and s >= args.start_step and s < args.start_step + resume_ramp:
            ramp = 0.10 + 0.90 * float(s - args.start_step + 1) / float(resume_ramp)
            return base * ramp
        return base

    for pg in opt.param_groups:
        pg.setdefault("initial_lr", pg["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda, last_epoch=args.start_step - 1)

    sample_ids = torch.from_numpy(val_domains["fineweb"][: 2 * 256].reshape(2, 256).astype(np.int64)).to(device)
    if rank == 0:
        fp = model.footprint_breakdown_mb()
        print(
            f"[{args.name} V2-TURBO] world={world} mb={args.mb} ga={args.ga} L={args.seq_len} "
            f"global_tok/step={world * args.mb * args.ga * args.seq_len:,} | Total={fp['total_standalone_mb']} MB | "
            f"1xStepCache=ON | FusedCE=ON | opt_loaded={opt_loaded}",
            flush=True,
        )

    eval_steps = sorted(set([args.eval_every * k for k in range(1, args.steps // args.eval_every + 1)] + [args.steps]))
    history = []
    grad_log = []
    sync_ms_list = []
    best_ppl = 1e9
    live_json_p = REPO / f"{args.name}_audit.json"
    if rank == 0 and args.resume and live_json_p.exists():
        try:
            prev = json.loads(live_json_p.read_text(encoding="utf-8"))
            history = [h for h in prev.get("history", []) if h["step"] <= args.start_step]
            grad_log = [g for g in prev.get("grad_log", []) if g["step"] <= args.start_step]
            best_ppl = float(prev.get("best_ppl", 1e9))
        except Exception:
            pass

    # Pre-allocated BF16 lm_head gradient accumulator (reused every step, zero allocs!)
    w_grad_bf_acc = torch.empty_like(model.embed_tokens.weight, dtype=torch.bfloat16)

    ce_ema = None
    t0 = time.perf_counter()
    t_interval = t0
    interval_steps = 0
    model.train()
    local_step = 0
    inv_ga = 1.0 / float(args.ga)

    try:
        for st in range(args.start_step + 1, args.steps + 1):
            local_step += 1
            interval_steps += 1
            opt.zero_grad(set_to_none=True)
            w_grad_bf_acc.zero_()

            # Upgrade #1: Build all 32 dense BF16 layers ONCE per optimizer step (629 MB total)!
            w_cache, _ = model.build_cached_step_weights()
            lm_w_bf = model.embed_tokens.weight.detach().to(torch.bfloat16)

            ce_gpu = torch.zeros((), dtype=torch.float32, device=device)
            z_gpu = torch.zeros((), dtype=torch.float32, device=device)

            for _g in range(args.ga):
                ids = prefetcher.next_batch().to(device=device, non_blocking=True)
                inp, tgt = ids[:, :-1], ids[:, 1:]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.forward_hidden_cached(inp, w_cache)
                ce_c, z_c, h_grad = model.chunked_ce_loss_and_grad_v2(
                    h, tgt, lm_w_bf, w_grad_bf_acc, inv_ga=inv_ga, chunk_tokens=1024, z_loss_weight=1e-4
                )
                ((h * h_grad).sum() * inv_ga).backward()
                ce_gpu.add_(ce_c * inv_ga)
                z_gpu.add_(z_c * inv_ga)
                del ids, inp, tgt, h, h_grad

            # Add accumulated lm_head gradient into tied embed_tokens.weight.grad ONCE per step!
            if model.embed_tokens.weight.grad is None:
                model.embed_tokens.weight.grad = w_grad_bf_acc.float()
            else:
                model.embed_tokens.weight.grad.add_(w_grad_bf_acc.float())

            # Exact single chain-rule pass from accumulated dL/dW_l -> FuncGen params (layer-by-layer)!
            model.backward_cached_step_weights(w_cache)
            del w_cache

            if world == 2:
                sync_ms_list.append(allreduce_grads_ddp(local_step))

            ce_step = float(ce_gpu.item())
            z_step = float(z_gpu.item())
            ce_ema = ce_step if ce_ema is None else (0.95 * ce_ema + 0.05 * ce_step)

            # Log per-group grad norms on eval steps or local_step 20
            if rank == 0 and (local_step == 20 or st in eval_steps):
                gn_map = {}
                for nm, p in model.named_parameters():
                    if p.grad is not None and nm in (
                        "embed_tokens.weight",
                        "qkv_bank.bases", "qkv_bank.alpha", "qkv_bank.dA", "qkv_bank.C",
                        "gu_bank.bases", "gu_bank.alpha", "gu_bank.dA", "gu_bank.U", "gu_bank.V",
                        "dn_bank.bases", "dn_bank.U", "dn_bank.V", "final_norm",
                    ):
                        gn_map[nm] = round(float(p.grad.float().norm().item()), 5)
                grad_log.append({"step": st, "ce": round(ce_step, 4), "ce_ema": round(ce_ema, 4), "z": round(z_step, 5), "grad_norms": gn_map})

            total_gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            opt.step()
            sched.step()

            if rank == 0 and local_step == 20:
                dt_now = time.perf_counter() - t0
                tps = (local_step * world * args.mb * args.ga * args.seq_len) / max(dt_now, 1e-6)
                vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                s_ms = round(sum(sync_ms_list[-20:]) / max(1, len(sync_ms_list[-20:])), 1) if sync_ms_list else 0.0
                print(
                    f"  [{args.name} V2 | Step {st:4d}/{args.steps}] ce={ce_step:.3f} (ema={ce_ema:.3f}) z={z_step:.5f} gnorm={total_gn:.2f} | "
                    f"{tps:,.0f} tok/s (sync={s_ms}ms) | VRAM={vram:.2f} GiB",
                    flush=True,
                )

            if st in eval_steps and rank == 0:
                dt_int = time.perf_counter() - t_interval
                int_tps = (interval_steps * world * args.mb * args.ga * args.seq_len) / max(dt_int, 1e-6)
                dt_now = time.perf_counter() - t0
                cum_tps = (local_step * world * args.mb * args.ga * args.seq_len) / max(dt_now, 1e-6)
                ev = evaluate_5dom(model, val_domains, device, seq_len=512)
                xray = collect_internal_numericals(model, sample_ids)
                vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                s_ms = round(sum(sync_ms_list[-500:]) / max(1, len(sync_ms_list[-500:])), 1) if sync_ms_list else 0.0
                rec = {
                    "step": st,
                    "tokens_seen": st * world * args.mb * args.ga * args.seq_len,
                    "ce": round(ce_step, 4),
                    "ce_ema": round(ce_ema, 4),
                    "z_loss": round(z_step, 5),
                    "grad_norm": round(total_gn, 3),
                    "tok_s": round(cum_tps, 1),
                    "interval_tok_s": round(int_tps, 1),
                    "sync_ms": s_ms,
                    "vram_gib": round(vram, 2),
                    "val": ev,
                    "xray": xray,
                }
                history.append(rec)
                print(
                    f"  [{args.name} V2 | Step {st:4d}/{args.steps}] ce={ce_step:.3f} (ema={ce_ema:.3f}) | "
                    f"{int_tps:,.0f} tok/s (sync={s_ms}ms) | VRAM={vram:.2f} GiB | 5Dom PPL={ev['geomean_ppl']} | "
                    f"RMS=[{xray['layer_rms']['L0']},{xray['layer_rms']['L15']},{xray['layer_rms']['L31']}] | "
                    f"SVD_gu={xray['svd_contrib_ratio']['gu']['L15']} | NaN={xray['param_health']['nan']}",
                    flush=True,
                )
                if ev["geomean_ppl"] < best_ppl:
                    best_ppl = ev["geomean_ppl"]
                    model.save_standalone_bf16(OUT_DIR / f"{args.name}_best.pt")
                model.save_standalone_bf16(OUT_DIR / f"{args.name}_last.pt")
                torch.save(opt.state_dict(), OUT_DIR / f"{args.name}_opt.pt")
                live_json_p.write_text(
                    json.dumps(
                        {
                            "name": args.name,
                            "engine": "v2_cached_fused",
                            "status": "running" if st < args.steps else "finishing",
                            "world": world,
                            "step": st,
                            "steps": args.steps,
                            "tokens_seen": st * world * args.mb * args.ga * args.seq_len,
                            "best_ppl": best_ppl,
                            "avg_tok_s": round(cum_tps, 1),
                            "interval_tok_s": round(int_tps, 1),
                            "avg_sync_ms": s_ms,
                            "peak_vram_gpu0_gib": round(vram, 2),
                            "history": history,
                            "grad_log": grad_log,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                t_interval = time.perf_counter()
                interval_steps = 0

        cross_gpu_max_diff = 0.0
        if world == 2:
            n_chk = min(500_000, total_elems // 2)
            flat_fp32 = torch.empty(n_chk, dtype=torch.float32, device=device)
            off = 0
            for p in params:
                if off >= n_chk:
                    break
                take = min(p.numel(), n_chk - off)
                flat_fp32[off : off + take].copy_(p.detach().float().view(-1)[:take])
                off += take
            u16_view = flat_fp32.cpu().numpy().view(np.uint16)
            grad_buf[rank, : len(u16_view)] = u16_view
            sync_barrier(local_step * 3 + 10)
            if rank == 0:
                a0 = grad_buf[0, : len(u16_view)].copy().view(np.float32)
                a1 = grad_buf[1, : len(u16_view)].copy().view(np.float32)
                cross_gpu_max_diff = float(np.max(np.abs(a0 - a1)))
            sync_barrier(local_step * 3 + 11)

        train_sec = round(time.perf_counter() - t0, 2)
        if rank == 0:
            avg_tps = round((local_step * world * args.mb * args.ga * args.seq_len) / max(train_sec, 1e-6), 1)
            peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)
            ckpt_p = OUT_DIR / f"{args.name}.pt"
            disk_mb = model.save_standalone_bf16(ckpt_p)
            reloaded = V14StandaloneLMv2.load_standalone_bf16(ckpt_p, device)
            ev_reload = evaluate_5dom(reloaded, val_domains, device, seq_len=512)
            reload_diff = round(abs(ev_reload["geomean_ppl"] - history[-1]["val"]["geomean_ppl"]), 4)

            out_json = {
                "name": args.name,
                "engine": "v2_cached_fused",
                "status": "complete",
                "world": world,
                "steps": args.steps,
                "tokens_trained": args.steps * world * args.mb * args.ga * args.seq_len,
                "mb": args.mb,
                "ga": args.ga,
                "seq_len": args.seq_len,
                "train_sec": train_sec,
                "avg_tok_s": avg_tps,
                "avg_sync_ms": round(sum(sync_ms_list) / max(1, len(sync_ms_list)), 2) if sync_ms_list else 0.0,
                "peak_vram_gpu0_gib": peak_vram,
                "disk_standalone_mb": disk_mb,
                "cross_gpu_fp32_max_diff": cross_gpu_max_diff,
                "reloaded_5dom_eval": ev_reload,
                "reload_ppl_diff": reload_diff,
                "history": history,
                "grad_log": grad_log,
            }
            live_json_p.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
            print(
                f"[{args.name} V2 COMPLETE] {train_sec}s ({avg_tps:,.0f} tok/s) | Disk={disk_mb} MB | "
                f"5Dom PPL={ev_reload['geomean_ppl']} (reload_diff={reload_diff}) | "
                f"CrossGPU_Diff={cross_gpu_max_diff:.2e} | Saved -> {live_json_p}",
                flush=True,
            )
    except Exception:
        if ctrl_buf is not None:
            ctrl_buf[2] = -1
        raise
    finally:
        prefetcher.close()
        if shm_grad is not None:
            shm_grad.close()
        if shm_ctrl is not None:
            shm_ctrl.close()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpus", type=int, default=2, choices=[1, 2])
    ap.add_argument("--steps", type=int, default=15260)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--mb", type=int, default=4)
    ap.add_argument("--ga", type=int, default=4)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--svd_rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--base_lr_mult", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1414)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--resume_opt", type=str, default="")
    ap.add_argument("--start_step", type=int, default=0)
    # Internal worker flags
    ap.add_argument("--_worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--vram_cap", type=float, default=14.5)
    ap.add_argument("--shm_grad", type=str, default="")
    ap.add_argument("--shm_ctrl", type=str, default="")
    args = ap.parse_args()

    if args._worker:
        run_worker(args)
        return

    base_env = os.environ.copy()
    base_env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    base_env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

    tmp_m = V14StandaloneLMv2(V14Config(svd_rank=args.svd_rank))
    total_elems = sum(p.numel() for p in tmp_m.parameters() if p.requires_grad)
    del tmp_m

    shm_grad = shared_memory.SharedMemory(create=True, size=2 * total_elems * 2)
    shm_ctrl = shared_memory.SharedMemory(create=True, size=16 * 8)
    np.ndarray((16,), dtype=np.int64, buffer=shm_ctrl.buf).fill(0)

    p0 = p1 = None
    job = create_windows_ram_cap_job(ram_cap_gib=45.0)
    try:
        env0 = base_env.copy(); env0["HIP_VISIBLE_DEVICES"] = "0"
        env1 = base_env.copy(); env1["HIP_VISIBLE_DEVICES"] = "1"

        def build_cmd(rank: int, vram_cap: float):
            c = [
                sys.executable, "-u", __file__,
                "--_worker", "--rank", str(rank), "--world", "2", "--vram_cap", str(vram_cap),
                "--shm_grad", shm_grad.name, "--shm_ctrl", shm_ctrl.name,
                "--name", args.name, "--steps", str(args.steps), "--eval_every", str(args.eval_every),
                "--mb", str(args.mb), "--ga", str(args.ga), "--seq_len", str(args.seq_len),
                "--svd_rank", str(args.svd_rank), "--lr", str(args.lr), "--base_lr_mult", str(args.base_lr_mult),
                "--seed", str(args.seed), "--start_step", str(args.start_step),
            ]
            if args.resume:
                c.extend(["--resume", args.resume])
            if args.resume_opt:
                c.extend(["--resume_opt", args.resume_opt])
            return c

        p0 = subprocess.Popen(build_cmd(0, 14.5), env=env0)
        p1 = subprocess.Popen(build_cmd(1, 13.0), env=env1)
        assign_process_to_job(job, p0.pid)
        assign_process_to_job(job, p1.pid)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Dual-GPU V2 DDP failed: rc0={rc0}, rc1={rc1}")
    finally:
        for p in (p0, p1):
            if p is not None and p.poll() is None:
                p.kill()
        if job and os.name == "nt":
            ctypes.windll.kernel32.CloseHandle(job)
        shm_grad.close(); shm_grad.unlink()
        shm_ctrl.close(); shm_ctrl.unlink()


if __name__ == "__main__":
    main()
