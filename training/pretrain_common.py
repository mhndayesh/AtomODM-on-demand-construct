"""
pretrain_v14_standalone.py
==========================
100% Standalone Teacher-Free Pure-`BF16` V14 FuncGen Pretrainer
with Isolated-Process Dual-GPU Exact-DDP (Zero-P2P Shared-RAM Gradient All-Reduce)
and Deep Internal-Numerical X-Ray Telemetry.

Rules enforced:
  - TORCH_BLAS_PREFER_HIPBLASLT=1 on both GPUs.
  - Isolated single-GPU workers (HIP_VISIBLE_DEVICES=0 and 1), zero P2P.
  - Strict Windows WDDM VRAM caps (GPU 0 <= 14.5 GiB, GPU 1 <= 13.0 GiB).
  - Pure FP32 master weights + FP32 fused AdamW; BF16 gradient sync via SharedMemory.
  - Zero-RAM-overhead np.memmap uint16 dataset streaming.
  - Comprehensive internal numerical logging (layer RMS, per-group grad norms,
    alpha/beta evolution, SVD contribution ratio, logit health, NaN/Inf scan,
    cross-GPU FP32 drift, 5-domain held-out PPL, and disk-reload parity).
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
sys.path.insert(0, str(REPO / "training"))
from atom_odc import V14Config, V14HipGraphGenerator, V14StandaloneLM

OUT_DIR = REPO / "checkpoints" / "v14_standalone_pretrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def create_windows_ram_cap_job(ram_cap_gib: float = 45.0):
    """Hard Windows Job Object cap (KILL_ON_JOB_CLOSE + JOB_OBJECT_LIMIT_JOB_MEMORY = 45 GiB)."""
    if os.name != "nt":
        return None
    kernel32 = ctypes.windll.kernel32
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(f, ctypes.c_uint64) for f in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000) | JOB_OBJECT_LIMIT_JOB_MEMORY (0x0200)
    info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0200
    info.JobMemoryLimit = int(ram_cap_gib * (1024 ** 3))
    ok = kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
    if not ok:
        kernel32.CloseHandle(job)
        return None
    return job


def assign_process_to_job(job, pid: int):
    if not job or os.name != "nt":
        return
    kernel32 = ctypes.windll.kernel32
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001
    h = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
    if h:
        kernel32.AssignProcessToJobObject(job, h)
        kernel32.CloseHandle(h)


class BoundedBatchPrefetcher:
    """Zero-wait background CPU thread prefetching <= 2 batches ahead into pinned RAM (<2 MB RAM!)."""

    def __init__(self, memmap_arr: np.memmap, mb: int, seq_len: int, seed: int, maxsize: int = 2):
        self.mm = memmap_arr
        self.n_toks = len(memmap_arr)
        self.mb = mb
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self.stop_ev.is_set():
            starts = self.rng.integers(0, self.n_toks - self.seq_len - 2, size=self.mb)
            batch = np.stack([self.mm[s : s + self.seq_len + 1].astype(np.int64) for s in starts], axis=0)
            t = torch.from_numpy(batch).pin_memory()
            while not self.stop_ev.is_set():
                try:
                    self.q.put(t, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> torch.Tensor:
        return self.q.get()

    def close(self):
        self.stop_ev.set()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.th.join(timeout=1.0)


def make_param_groups(model: V14StandaloneLM, peak_lr: float, base_lr_mult: float = 0.5, weight_decay: float = 0.1):
    """
    Audited 3-group AdamW:
      - shared `bases`: `base_lr_mult * peak_lr` (receives summed grads from all 32 layers!) + wd
      - 2D adapters/embed/SVD (`dA, dB, C, D, U, V, embed_tokens`): `peak_lr` + wd
      - 1D norms & scalar mix weights (`in_norms, post_norms, final_norm, alpha, beta`): `peak_lr`, wd=0.0
    """
    base_params, decay_params, nodecay_params = [], [], []
    for nm, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if nm.endswith(".bases"):
            base_params.append(p)
        elif nm.endswith(".alpha") or nm.endswith(".beta") or "norm" in nm:
            nodecay_params.append(p)
        else:
            decay_params.append(p)
    return [
        {"params": base_params, "lr": peak_lr * base_lr_mult, "weight_decay": weight_decay, "name": "shared_bases"},
        {"params": decay_params, "lr": peak_lr, "weight_decay": weight_decay, "name": "adapters_embed_svd"},
        {"params": nodecay_params, "lr": peak_lr, "weight_decay": 0.0, "name": "norms_alpha_beta"},
    ]


@torch.no_grad()
def collect_internal_numericals(model: V14StandaloneLM, sample_ids: torch.Tensor) -> dict:
    """Deep X-Ray of model internals: layer RMS, parameter norms, alpha/beta stats, SVD ratio, logit health, NaN/Inf."""
    was_training = model.training
    model.eval()

    layer_rms = []
    h = model.forward_hidden(sample_ids, capture_layer_rms=layer_rms)
    logits = F.linear(h[:, -1, :], model.embed_tokens.weight.to(torch.bfloat16)).float()
    logit_stats = {
        "max_abs": round(float(logits.abs().max().item()), 3),
        "std": round(float(logits.std().item()), 3),
        "finite": bool(torch.isfinite(logits).all().item()),
    }

    # Alpha / Beta diversity across 32 layers
    mix_stats = {}
    for nm, bk in [("qkv", model.qkv_bank), ("o", model.o_bank), ("gu", model.gu_bank), ("dn", model.dn_bank)]:
        a = bk.alpha.detach().float()
        b = bk.beta.detach().float()
        mix_stats[nm] = {
            "alpha_l2_mean": round(float(a.norm(dim=-1).mean().item()), 4),
            "alpha_layer_std": round(float(a.std(dim=0).mean().item()), 4),
            "beta_l2_mean": round(float(b.norm(dim=-1).mean().item()), 4),
            "dA_rms": round(float(bk.dA.detach().float().pow(2).mean().sqrt().item()), 5),
            "C_rms": round(float(bk.C.detach().float().pow(2).mean().sqrt().item()), 5),
        }

    # SVD specialty contribution ratio ||U_l V_l|| / ||W_l|| on layers 0, 15, 31
    svd_ratio = {}
    for nm, bk in [("gu", model.gu_bank), ("dn", model.dn_bank)]:
        if bk.U is not None:
            ratios = []
            for l in (0, 15, 31):
                uv = torch.matmul(bk.U[l].to(torch.bfloat16), bk.V[l].to(torch.bfloat16)).float()
                w = bk.build_layer_bf16(l).float()
                ratios.append(float(uv.norm().item() / max(w.norm().item(), 1e-8)))
            svd_ratio[nm] = {"L0": round(ratios[0], 4), "L15": round(ratios[1], 4), "L31": round(ratios[2], 4)}

    # Full parameter health scan (NaN / Inf / ZeroStd)
    nan_cnt, inf_cnt, total_nums = 0, 0, 0
    param_norms = {}
    for nm, p in model.named_parameters():
        pf = p.detach().float()
        total_nums += pf.numel()
        nan_cnt += int(torch.isnan(pf).sum().item())
        inf_cnt += int(torch.isinf(pf).sum().item())
        if nm in ("embed_tokens.weight", "qkv_bank.bases", "gu_bank.bases", "gu_bank.U", "gu_bank.V", "final_norm"):
            param_norms[nm] = round(float(pf.norm().item()), 3)

    if was_training:
        model.train()

    return {
        "layer_rms": {
            "L0": round(layer_rms[0], 4),
            "L7": round(layer_rms[7], 4),
            "L15": round(layer_rms[15], 4),
            "L23": round(layer_rms[23], 4),
            "L31": round(layer_rms[31], 4),
            "min": round(min(layer_rms), 4),
            "max": round(max(layer_rms), 4),
        },
        "logit_stats": logit_stats,
        "mix_stats": mix_stats,
        "svd_contrib_ratio": svd_ratio,
        "param_norms": param_norms,
        "param_health": {"total_params": total_nums, "nan": nan_cnt, "inf": inf_cnt},
    }


@torch.no_grad()
def evaluate_5dom(model: V14StandaloneLM, val_domains: dict[str, np.ndarray], device: torch.device, seq_len: int = 512) -> dict:
    was_training = model.training
    model.eval()
    dom_ppls = {}
    for dom, arr in val_domains.items():
        n_b = min(8, len(arr) // (4 * seq_len))
        tot_nll, tot_toks = 0.0, 0
        for bi in range(n_b):
            sl = arr[bi * 4 * seq_len : (bi + 1) * 4 * seq_len].reshape(4, seq_len).astype(np.int64)
            ids = torch.from_numpy(sl).to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(ids[:, :-1])
                logits = F.linear(h, model.embed_tokens.weight.to(torch.bfloat16)).float()
                nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")
                tot_nll += float(nll.item())
                tot_toks += int(ids[:, 1:].numel())
        dom_ppls[dom] = round(math.exp(min(20.0, tot_nll / max(1, tot_toks))), 3)
    geo = math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / len(dom_ppls))
    if was_training:
        model.train()
    return {"geomean_ppl": round(geo, 3), "domains": dom_ppls}


def run_worker(args):
    torch.set_num_threads(8)
    torch.cuda.set_per_process_memory_fraction(args.vram_cap / 16.0, 0)
    device = torch.device("cuda")
    rank = args.rank
    world = args.world

    # Identical initial weights across both ranks!
    torch.manual_seed(args.seed)
    cfg = V14Config(svd_rank=args.svd_rank, max_position_embeddings=max(2048, args.seq_len))
    if args.resume:
        model = V14StandaloneLM.load_standalone_bf16(Path(args.resume), device, ckpt_build=args.ckpt_build)
    else:
        model = V14StandaloneLM(cfg, ckpt_build=args.ckpt_build).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    total_elems = sum(p.numel() for p in params)

    # Bounded pinned-RAM background prefetcher (<= 2 batches ahead = <2 MB RAM, 0.0 ms GPU data wait!)
    train_mm = np.memmap(OUT_DIR / "v14_full_13dom_train.bin", dtype=np.uint16, mode="r")
    prefetcher = BoundedBatchPrefetcher(train_mm, args.mb, args.seq_len, seed=args.seed + 1009 * rank + 7919 * args.start_step, maxsize=2)
    val_domains = torch.load(OUT_DIR / "v14_full_val_5dom.pt", map_location="cpu", weights_only=False)

    # Attach SharedMemory + L3-cache-tiled multi-core half-split DDP sync!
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
        # 1. Pack grads into flat GPU BF16 buffer -> single D2H directly into SHM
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

        # 2. L3-cache-tiled half-split multi-core FP32 averaging (fits in CPU L3 cache, zero 178MB RAM thrash!)
        s0, s1 = (0, half) if rank == 0 else (half, total_elems)
        tile = 2_097_152  # 2M floats = 8 MB FP32 -> stays 100% inside CPU L3 cache!
        for c0 in range(s0, s1, tile):
            c1 = min(s1, c0 + tile)
            a_t = shm_t[0, c0:c1].float()
            a_t.add_(shm_t[1, c0:c1].float()).mul_(0.5)
            shm_t[0, c0:c1].copy_(a_t.to(torch.bfloat16))
        sync_barrier(step_idx * 3 - 1)

        # 3. Single H2D directly from SHM -> GPU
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
    warmup = max(10, min(200, args.steps // 10))
    resume_ramp = 50 if (args.resume and args.start_step > 0) else 0

    def lr_lambda(s: int) -> float:
        # s is 0-indexed global step
        if s < warmup:
            base = float(s + 1) / float(warmup)
        else:
            prog = float(s - warmup) / float(max(1, args.steps - warmup))
            base = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))
        # Gentle 50-step ramp on weight-only resume so fresh AdamW moments never shock weights!
        if resume_ramp > 0 and s >= args.start_step and s < args.start_step + resume_ramp:
            ramp = 0.10 + 0.90 * float(s - args.start_step + 1) / float(resume_ramp)
            return base * ramp
        return base

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if args.start_step > 0:
        for _ in range(args.start_step):
            sched.step()

    sample_ids = torch.from_numpy(val_domains["fineweb"][: 2 * 256].reshape(2, 256).astype(np.int64)).to(device)
    if rank == 0:
        fp = model.footprint_breakdown_mb()
        print(
            f"[{args.name}] STANDALONE PRETRAIN | world={world} mb={args.mb} ga={args.ga} L={args.seq_len} "
            f"global_tok/step={world * args.mb * args.ga * args.seq_len:,} | Total={fp['total_standalone_mb']} MB "
            f"(Body={fp['body_32layers_mb']} MB) | ckpt={args.ckpt_build}",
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

    ce_ema = None
    t0 = time.perf_counter()
    model.train()
    local_step = 0
    try:
        for st in range(args.start_step + 1, args.steps + 1):
            local_step += 1
            opt.zero_grad(set_to_none=True)
            ce_step, z_step = 0.0, 0.0
            for _g in range(args.ga):
                ids = prefetcher.next_batch().to(device=device, non_blocking=True)
                inp, tgt = ids[:, :-1], ids[:, 1:]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.forward_hidden(inp)
                ce_c, z_c, h_grad, w_grad = model.chunked_ce_loss_and_grad(h, tgt, chunk_tokens=1024, z_loss_weight=1e-4)
                ((h * h_grad).sum() / float(args.ga)).backward()
                if model.embed_tokens.weight.grad is None:
                    model.embed_tokens.weight.grad = w_grad / float(args.ga)
                else:
                    model.embed_tokens.weight.grad.add_(w_grad / float(args.ga))
                ce_step += ce_c / float(args.ga)
                z_step += z_c / float(args.ga)
                del ids, inp, tgt, h, h_grad, w_grad

            ce_ema = ce_step if ce_ema is None else (0.95 * ce_ema + 0.05 * ce_step)

            if world == 2:
                sync_ms_list.append(allreduce_grads_ddp(local_step))

            # Log per-group grad norms right before clip/step on eval steps or local_step 20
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
                s_ms = round(sum(sync_ms_list) / max(1, len(sync_ms_list)), 1) if sync_ms_list else 0.0
                print(
                    f"  [{args.name} | Step {st:4d}/{args.steps}] ce={ce_step:.3f} (ema={ce_ema:.3f}) z={z_step:.5f} gnorm={total_gn:.2f} | "
                    f"{tps:,.0f} tok/s (sync={s_ms}ms) | VRAM={vram:.2f} GiB",
                    flush=True,
                )

            if st in eval_steps and rank == 0:
                dt_now = time.perf_counter() - t0
                tps = (local_step * world * args.mb * args.ga * args.seq_len) / max(dt_now, 1e-6)
                ev = evaluate_5dom(model, val_domains, device, seq_len=512)
                xray = collect_internal_numericals(model, sample_ids)
                vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                s_ms = round(sum(sync_ms_list) / max(1, len(sync_ms_list)), 1) if sync_ms_list else 0.0
                rec = {
                    "step": st,
                    "tokens_seen": st * world * args.mb * args.ga * args.seq_len,
                    "ce": round(ce_step, 4),
                    "ce_ema": round(ce_ema, 4),
                    "z_loss": round(z_step, 5),
                    "grad_norm": round(total_gn, 3),
                    "tok_s": round(tps, 1),
                    "sync_ms": s_ms,
                    "vram_gib": round(vram, 2),
                    "val": ev,
                    "xray": xray,
                }
                history.append(rec)
                print(
                    f"  [{args.name} | Step {st:4d}/{args.steps}] ce={ce_step:.3f} (ema={ce_ema:.3f}) | {tps:,.0f} tok/s (sync={s_ms}ms) | "
                    f"VRAM={vram:.2f} GiB | 5Dom PPL={ev['geomean_ppl']} | "
                    f"RMS=[{xray['layer_rms']['L0']},{xray['layer_rms']['L15']},{xray['layer_rms']['L31']}] | "
                    f"SVD_gu={xray['svd_contrib_ratio']['gu']['L15']} | NaN={xray['param_health']['nan']}",
                    flush=True,
                )
                # Periodic best/last checkpointing + live JSON audit flush for 30-min monitor!
                if ev["geomean_ppl"] < best_ppl:
                    best_ppl = ev["geomean_ppl"]
                    model.save_standalone_bf16(OUT_DIR / f"{args.name}_best.pt")
                model.save_standalone_bf16(OUT_DIR / f"{args.name}_last.pt")
                live_json_p.write_text(
                    json.dumps(
                        {
                            "name": args.name,
                            "status": "running" if st < args.steps else "finishing",
                            "world": world,
                            "step": st,
                            "steps": args.steps,
                            "tokens_seen": st * world * args.mb * args.ga * args.seq_len,
                            "best_ppl": best_ppl,
                            "avg_tok_s": round(tps, 1),
                            "avg_sync_ms": s_ms,
                            "peak_vram_gpu0_gib": round(vram, 2),
                            "history": history,
                            "grad_log": grad_log,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                gc.collect()
                torch.cuda.empty_cache()

        # Dual-GPU cross-rank FP32 parameter drift audit!
        cross_gpu_max_diff = 0.0
        if world == 2:
            # Pack rank 0 & rank 1 FP32 params into grad_buf (reuse SHM in chunks) to check exact drift!
            p0_sample = torch.cat([p.detach().float().view(-1) for p in params[:8]]).cpu().numpy()
            # Compare hash/max-diff via first 500k FP32 floats stored in grad_buf[rank, :1_000_000]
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

            # Verify zero-teacher disk reload parity!
            reloaded = V14StandaloneLM.load_standalone_bf16(ckpt_p, device)
            ev_reload = evaluate_5dom(reloaded, val_domains, device, seq_len=512)
            reload_diff = round(abs(ev_reload["geomean_ppl"] - history[-1]["val"]["geomean_ppl"]), 4)

            # Optional HIP-Graph real-prompt check on Test 3
            gen_samples = None
            hip_stats = None
            if args.gen_samples:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
                prompts = [
                    "The capital of France is",
                    "def is_palindrome(text):\n",
                    "To solve 3x + 5 = 20, first",
                    "Water boils at 100 degrees Celsius because",
                ]
                del model, opt
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(0)
                gen = V14HipGraphGenerator(reloaded, batch_size=1, max_seq_len=256)
                gen_samples = []
                t_g0 = time.perf_counter()
                tot_new = 0
                for p_txt in prompts:
                    p_ids = tok(p_txt, return_tensors="pt").input_ids.to(device)
                    out_ids = gen.generate_greedy(p_ids, max_new_tokens=64)
                    tot_new += 64
                    gen_samples.append({"prompt": p_txt, "output": tok.decode(out_ids[0], skip_special_tokens=True)})
                torch.cuda.synchronize()
                hip_tps = round(tot_new / max(time.perf_counter() - t_g0, 1e-6), 1)
                hip_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3)
                hip_stats = {"b1_tok_s": hip_tps, "standalone_vram_gib": hip_vram}
                print(f"  [HIP-GRAPH STANDALONE INFERENCE] B=1: {hip_tps} tok/s | VRAM={hip_vram} GiB", flush=True)

            out_json = {
                "name": args.name,
                "world": world,
                "steps": args.steps,
                "tokens_trained": args.steps * world * args.mb * args.ga * args.seq_len,
                "mb": args.mb,
                "ga": args.ga,
                "seq_len": args.seq_len,
                "lr": args.lr,
                "base_lr_mult": args.base_lr_mult,
                "train_sec": train_sec,
                "avg_tok_s": avg_tps,
                "avg_sync_ms": round(sum(sync_ms_list) / max(1, len(sync_ms_list)), 2) if sync_ms_list else 0.0,
                "peak_vram_gpu0_gib": peak_vram,
                "disk_standalone_mb": disk_mb,
                "cross_gpu_fp32_max_diff": cross_gpu_max_diff,
                "reloaded_5dom_eval": ev_reload,
                "reload_ppl_diff": reload_diff,
                "hip_inference": hip_stats,
                "gen_samples": gen_samples,
                "history": history,
                "grad_log": grad_log,
            }
            out_p = REPO / f"{args.name}_audit.json"
            out_p.write_text(json.dumps(out_json, indent=2), encoding="utf-8")
            print(
                f"[{args.name} COMPLETE] {train_sec}s ({avg_tps:,.0f} tok/s) | Disk={disk_mb} MB | "
                f"5Dom PPL={ev_reload['geomean_ppl']} (reload_diff={reload_diff}) | "
                f"CrossGPU_Diff={cross_gpu_max_diff:.2e} | Saved -> {out_p}",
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
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--ga", type=int, default=1)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--svd_rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--base_lr_mult", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1414)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--start_step", type=int, default=0)
    ap.add_argument("--ckpt_build", action="store_true")
    ap.add_argument("--gen_samples", action="store_true")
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

    if args.gpus == 1:
        env0 = base_env.copy()
        env0["HIP_VISIBLE_DEVICES"] = "0"
        cmd = [
            sys.executable, "-u", __file__,
            "--_worker", "--rank", "0", "--world", "1", "--vram_cap", "14.5",
            "--name", args.name, "--steps", str(args.steps), "--eval_every", str(args.eval_every),
            "--mb", str(args.mb), "--ga", str(args.ga), "--seq_len", str(args.seq_len),
            "--svd_rank", str(args.svd_rank), "--lr", str(args.lr), "--base_lr_mult", str(args.base_lr_mult),
            "--seed", str(args.seed),
        ]
        if args.ckpt_build:
            cmd.append("--ckpt_build")
        if args.gen_samples:
            cmd.append("--gen_samples")
        rc = subprocess.call(cmd, env=env0)
        if rc != 0:
            raise RuntimeError(f"1-GPU worker failed with rc={rc}")
        return

    # Dual-GPU Isolated-Process Zero-P2P Shared-RAM Exact-DDP!
    tmp_m = V14StandaloneLM(V14Config(svd_rank=args.svd_rank))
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

        def build_cmd(rank: int, vram_cap: float, ckpt: bool):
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
            if ckpt:
                c.append("--ckpt_build")
            if args.gen_samples and rank == 0:
                c.append("--gen_samples")
            return c

        # Both GPUs honor args.ckpt_build (at mb=4, L=1024 uncheckpointed fits cleanly < 11.5 GiB on Display GPU 1!)
        p0 = subprocess.Popen(build_cmd(0, 14.5, args.ckpt_build), env=env0)
        p1 = subprocess.Popen(build_cmd(1, 13.0, args.ckpt_build), env=env1)
        assign_process_to_job(job, p0.pid)
        assign_process_to_job(job, p1.pid)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Dual-GPU DDP failed: rc0={rc0}, rc1={rc1}")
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
