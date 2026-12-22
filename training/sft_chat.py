"""
sft_v14_chat.py
===============
Fast Dual-GPU V3b Pure-`BF16` Chat SFT (Assistant-Only Loss Masking + Explicit `<|im_end|>` Stop Training)
on top of `v14_full_standalone_500m_best.pt` (`169.63 MB` standalone, ZERO Teacher!).

Key SFT Design:
  - Uses local curated everyday chat datasets (`smoltalk`, `openhermes_25`, `tulu3_sft`) — ZERO download!
  - Filters out false-refusal boilerplate ("I'm sorry, I cannot assist...") and overly long/code-heavy dumps
    to build ~25,000 clean, helpful, concise single- & multi-turn ChatML examples.
  - Strict ChatML format with `<|im_start|>system / user / assistant ... <|im_end|>`.
  - Assistant-only loss masking (`ignore_index = -100` on system/user tokens; `<|im_end|>` UNMASKED so
    the model learns exact stop boundaries!).
  - Runs on our fast Dual-GPU V3b stack (`1x/step` cached `w_cache` + `PrecastAll` + fused masked CE
    + 20-thread L3-tiled DDP + 45 GiB Job-Object RAM cap).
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
import random
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
DATA_DIR = REPO / "data"
OUT_DIR = REPO / "checkpoints" / "v14_standalone_pretrain"
BASE_CKPT = OUT_DIR / "v14_full_standalone_500m_best.pt"
SFT_CACHE = OUT_DIR / "v14_sft_chat_25k.pt"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "training"))
from atom_odc import V14Config
from atom_odc_train_v3 import V14StandaloneLMv3
from pretrain_common import (
    assign_process_to_job,
    collect_internal_numericals,
    create_windows_ram_cap_job,
    make_param_groups,
)

SYS_PROMPT = "You are a helpful, friendly, and concise AI assistant."
BAD_REFUSALS = (
    "i'm sorry, but i can't",
    "i am sorry, but i cannot",
    "as an ai language model, i cannot",
    "i cannot fulfill this request",
    "i'm unable to assist with that",
)


def extract_messages(row: dict) -> list[dict[str, str]]:
    if "messages" in row and isinstance(row["messages"], (list, np.ndarray)):
        out = []
        for m in row["messages"]:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
                out.append({"role": m["role"], "content": m["content"].strip()})
        return out
    if "conversations" in row and isinstance(row["conversations"], (list, np.ndarray)):
        out = []
        for m in row["conversations"]:
            if isinstance(m, dict):
                r = m.get("from", m.get("role", ""))
                c = m.get("value", m.get("content", ""))
                if r in ("human", "user") and isinstance(c, str):
                    out.append({"role": "user", "content": c.strip()})
                elif r in ("gpt", "assistant") and isinstance(c, str):
                    out.append({"role": "assistant", "content": c.strip()})
        return out
    return []


def build_or_load_sft_dataset(max_examples: int = 24000, max_len: int = 512) -> dict:
    if SFT_CACHE.exists():
        return torch.load(SFT_CACHE, map_location="cpu", weights_only=False)

    print(f"=== Building Curated Clean Chat SFT Dataset ({max_examples:,} examples, L<={max_len}) ===", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
    im_start = tok.encode("<|im_start|>", add_special_tokens=False)
    im_end = tok.encode("<|im_end|>", add_special_tokens=False)
    nl = tok.encode("\n", add_special_tokens=False)
    sys_prefix = im_start + tok.encode(f"system\n{SYS_PROMPT}", add_special_tokens=False) + im_end + nl
    user_hdr = im_start + tok.encode("user\n", add_special_tokens=False)
    asst_hdr = im_start + tok.encode("assistant\n", add_special_tokens=False)
    end_nl = im_end + nl
    pad_id = int(tok.eos_token_id)

    sources = [
        ("smoltalk", DATA_DIR / "smoltalk_tr0", 12000),
        ("openhermes", DATA_DIR / "openhermes_25", 6000),
        ("tulu3", DATA_DIR / "tulu3_sft", 6000),
    ]

    all_inp = []
    all_tgt = []

    for name, dpath, quota in sources:
        pqs = sorted(dpath.rglob("*.parquet"))
        if not pqs:
            continue
        pf = pq.ParquetFile(pqs[0])
        kept = 0
        for rg in range(pf.num_row_groups):
            if kept >= quota:
                break
            rows = pf.read_row_group(rg).to_pylist()
            for row in rows:
                if kept >= quota:
                    break
                msgs = extract_messages(row)
                if len(msgs) < 2 or msgs[0]["role"] != "user":
                    continue
                # Filter out code-heavy dumps & false refusals so everyday chat quality shines!
                asst_texts = [m["content"] for m in msgs if m["role"] == "assistant"]
                if not asst_texts:
                    continue
                low0 = asst_texts[0].lower()
                if len(asst_texts[0]) < 12 or any(b in low0 for b in BAD_REFUSALS):
                    continue
                if sum(t.count("```") for t in asst_texts) > 0:
                    continue

                ids = list(sys_prefix)
                labels = [-100] * len(sys_prefix)
                valid_turns = 0
                for m in msgs:
                    c_ids = tok.encode(m["content"], add_special_tokens=False)
                    if m["role"] == "user":
                        seg = user_hdr + c_ids + end_nl
                        if len(ids) + len(seg) > max_len - 32:
                            break
                        ids.extend(seg)
                        labels.extend([-100] * len(seg))
                    else:
                        # Assistant header masked (-100); assistant response + `<|im_end|>` UNMASKED!
                        if len(ids) + len(asst_hdr) + len(c_ids) + len(im_end) > max_len:
                            break
                        ids.extend(asst_hdr)
                        labels.extend([-100] * len(asst_hdr))
                        ids.extend(c_ids)
                        labels.extend(c_ids)
                        ids.extend(im_end)
                        labels.extend(im_end)
                        ids.extend(nl)
                        labels.extend([-100] * len(nl))
                        valid_turns += 1

                if valid_turns == 0 or len(ids) < 24:
                    continue

                # Next-token shift: inp = ids[:-1], tgt = labels[1:] padded to max_len
                inp = ids[:-1]
                tgt = labels[1:]
                if len(inp) > max_len:
                    inp = inp[:max_len]
                    tgt = tgt[:max_len]
                pad_n = max_len - len(inp)
                if pad_n > 0:
                    inp = inp + [pad_id] * pad_n
                    tgt = tgt + [-100] * pad_n

                all_inp.append(inp)
                all_tgt.append(tgt)
                kept += 1
        print(f"  {name:12s}: {kept:,} clean chat examples", flush=True)

    # Shuffle & split 96% train / 4% val
    idx = list(range(len(all_inp)))
    random.Random(1414).shuffle(idx)
    inp_arr = np.asarray([all_inp[i] for i in idx], dtype=np.uint16)
    tgt_arr = np.asarray([all_tgt[i] for i in idx], dtype=np.int32)
    n_val = min(512, len(idx) // 25)
    data = {
        "train_inp": inp_arr[n_val:],
        "train_tgt": tgt_arr[n_val:],
        "val_inp": inp_arr[:n_val],
        "val_tgt": tgt_arr[:n_val],
        "max_len": max_len,
    }
    torch.save(data, SFT_CACHE)
    n_asst_toks = int((data["train_tgt"] != -100).sum())
    print(f"Saved {len(data['train_inp']):,} train + {n_val} val chats ({n_asst_toks:,} masked assistant tokens) in {time.perf_counter()-t0:.1f}s -> {SFT_CACHE}", flush=True)
    return data


def chunked_masked_ce_v3(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    lm_w_bf: torch.Tensor,
    w_grad_bf_acc: torch.Tensor,
    inv_ga: float = 1.0,
    chunk_tokens: int = 1024,
    z_loss_weight: float = 1e-4,
):
    """
    Fused Masked Analytical Cross-Entropy + z-loss (ignores target == -100!).
    Normalizes by the number of ACTIVE assistant tokens (including `<|im_end|>`!).
    """
    d = hidden.size(-1)
    h_2d = hidden.reshape(-1, d)
    t_1d = targets.reshape(-1)
    N_tok = h_2d.size(0)
    valid_mask_all = t_1d != -100
    n_valid = int(valid_mask_all.sum().item())
    if n_valid == 0:
        return torch.zeros((), device=hidden.device), torch.zeros((), device=hidden.device), torch.zeros_like(hidden)
    inv_V = 1.0 / float(n_valid)

    h_grad = torch.zeros_like(h_2d)
    ce_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)
    z_sum = torch.zeros((), dtype=torch.float32, device=hidden.device)

    with torch.no_grad():
        for c0 in range(0, N_tok, chunk_tokens):
            c1 = min(N_tok, c0 + chunk_tokens)
            tc = t_1d[c0:c1]
            vm = tc != -100
            if not vm.any():
                continue
            hc_bf = h_2d[c0:c1][vm].to(torch.bfloat16)  # Only project ACTIVE assistant tokens!
            tc_v = tc[vm]
            logits = F.linear(hc_bf, lm_w_bf).float()
            lse = torch.logsumexp(logits, dim=-1)
            tgt_logits = logits.gather(1, tc_v.unsqueeze(1)).squeeze(1)
            ce_sum.add_((lse - tgt_logits).sum())

            probs = torch.exp(logits - lse.unsqueeze(1))
            if z_loss_weight > 0.0:
                z_sum.add_((z_loss_weight * (lse * lse)).sum())
                probs.mul_((1.0 + 2.0 * z_loss_weight * lse).unsqueeze(1))
            probs.scatter_add_(1, tc_v.unsqueeze(1), torch.full((tc_v.size(0), 1), -1.0, dtype=torch.float32, device=hidden.device))
            probs.mul_(inv_V)

            d_logits_bf = probs.to(torch.bfloat16)
            h_grad[c0:c1][vm] = torch.matmul(d_logits_bf, lm_w_bf)
            if inv_ga != 1.0:
                d_logits_bf.mul_(inv_ga)
            w_grad_bf_acc.addmm_(d_logits_bf.t(), hc_bf)

    return ce_sum * inv_V, z_sum * inv_V, h_grad.view_as(hidden)


@torch.no_grad()
def eval_sft_val(model: V14StandaloneLMv3, val_inp: np.ndarray, val_tgt: np.ndarray, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    w_cache, norms_bf, embed_bf, _ = model.build_cached_step_weights_v3()
    tot_nll, tot_tok = 0.0, 0
    for i in range(0, len(val_inp), 8):
        inp = torch.from_numpy(val_inp[i : i + 8].astype(np.int64)).to(device)
        tgt = torch.from_numpy(val_tgt[i : i + 8].astype(np.int64)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.forward_hidden_cached_v3(inp, w_cache, norms_bf, embed_bf)
            logits = F.linear(h, embed_bf).float()
            nll = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum")
            tot_nll += float(nll.item())
            tot_tok += int((tgt != -100).sum().item())
    del w_cache, norms_bf, embed_bf
    if was_training:
        model.train()
    return round(math.exp(min(20.0, tot_nll / max(1, tot_tok))), 3)


def run_worker(args):
    torch.set_num_threads(10)
    torch.cuda.set_per_process_memory_fraction(args.vram_cap / 16.0, 0)
    device = torch.device("cuda")
    rank, world = args.rank, args.world

    torch.manual_seed(1414)
    model = V14StandaloneLMv3.load_standalone_bf16(BASE_CKPT, device, ckpt_build=False)
    params = [p for p in model.parameters() if p.requires_grad]
    total_elems = sum(p.numel() for p in params)

    data = torch.load(SFT_CACHE, map_location="cpu", weights_only=False)
    tr_inp, tr_tgt = data["train_inp"], data["train_tgt"]
    va_inp, va_tgt = data["val_inp"], data["val_tgt"]
    n_tr = len(tr_inp)
    rng = np.random.default_rng(1414 + 997 * rank)

    shm_grad = shared_memory.SharedMemory(name=args.shm_grad)
    shm_ctrl = shared_memory.SharedMemory(name=args.shm_ctrl)
    grad_buf = np.ndarray((2, total_elems), dtype=np.uint16, buffer=shm_grad.buf)
    ctrl_buf = np.ndarray((16,), dtype=np.int64, buffer=shm_ctrl.buf)
    flat_gpu = torch.empty(total_elems, dtype=torch.bfloat16, device=device)
    half = total_elems // 2

    def sync_barrier(slot_val: int):
        ctrl_buf[rank] = slot_val
        other = 1 - rank
        while ctrl_buf[other] < slot_val:
            if ctrl_buf[2] < 0:
                raise RuntimeError("Peer rank failed.")
            time.sleep(0.00005)

    def allreduce_grads_ddp(step_idx: int):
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

    # Gentle SFT LR (1.5e-4, cosine decay to 1e-5, 50-step warmup)
    groups = make_param_groups(model, peak_lr=args.lr, base_lr_mult=0.5, weight_decay=0.05)
    opt = torch.optim.AdamW(groups, fused=True)
    warmup = 40

    def lr_lambda(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = float(s - warmup) / float(max(1, args.steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    w_grad_bf_acc = torch.empty_like(model.embed_tokens.weight, dtype=torch.bfloat16)
    inv_ga = 1.0 / float(args.ga)

    if rank == 0:
        init_ppl = eval_sft_val(model, va_inp, va_tgt, device)
        print(f"[V14 CHAT SFT] Base 500M Chat-Val PPL={init_ppl} | steps={args.steps} mb={args.mb} ga={args.ga} L=512 global_chats/step={2*args.mb*args.ga}", flush=True)

    ce_ema = None
    best_ppl = 1e9
    t0 = time.perf_counter()
    model.train()
    hist = []

    try:
        for st in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            w_grad_bf_acc.zero_()
            w_cache, norms_bf, embed_bf, bases_bf_leaves = model.build_cached_step_weights_v3()

            ce_gpu = torch.zeros((), dtype=torch.float32, device=device)
            for _g in range(args.ga):
                b_idx = rng.integers(0, n_tr, size=args.mb)
                inp = torch.from_numpy(tr_inp[b_idx].astype(np.int64)).to(device=device, non_blocking=True)
                tgt = torch.from_numpy(tr_tgt[b_idx].astype(np.int64)).to(device=device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.forward_hidden_cached_v3(inp, w_cache, norms_bf, embed_bf)
                ce_c, _, h_grad = chunked_masked_ce_v3(
                    h, tgt, embed_bf.detach(), w_grad_bf_acc, inv_ga=inv_ga, chunk_tokens=1024, z_loss_weight=1e-4
                )
                ((h * h_grad).sum() * inv_ga).backward()
                ce_gpu.add_(ce_c * inv_ga)
                del inp, tgt, h, h_grad

            model.backward_cached_step_weights_v3(w_cache, norms_bf, embed_bf, bases_bf_leaves, w_grad_bf_acc)
            del w_cache, norms_bf, embed_bf, bases_bf_leaves

            allreduce_grads_ddp(st)
            ce_step = float(ce_gpu.item())
            ce_ema = ce_step if ce_ema is None else (0.92 * ce_ema + 0.08 * ce_step)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0).item())
            opt.step()
            sched.step()

            if rank == 0 and (st % args.eval_every == 0 or st == args.steps):
                dt = time.perf_counter() - t0
                tps = (st * 2 * args.mb * args.ga * 512) / max(dt, 1e-6)
                vppl = eval_sft_val(model, va_inp, va_tgt, device)
                vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
                print(
                    f"  [V14 CHAT SFT | Step {st:4d}/{args.steps}] asst_ce={ce_step:.3f} (ema={ce_ema:.3f}) gnorm={gnorm:.2f} | "
                    f"{tps:,.0f} tok/s | VRAM={vram:.2f} GiB | Chat-Val PPL={vppl}",
                    flush=True,
                )
                hist.append({"step": st, "asst_ce": round(ce_step, 4), "ce_ema": round(ce_ema, 4), "chat_val_ppl": vppl, "tok_s": round(tps, 1), "vram_gib": round(vram, 2)})
                if vppl < best_ppl:
                    best_ppl = vppl
                    model.save_standalone_bf16(OUT_DIR / "v14_standalone_500m_chat_sft_best.pt")
                gc.collect()
                torch.cuda.empty_cache()

        if rank == 0:
            model.save_standalone_bf16(OUT_DIR / "v14_standalone_500m_chat_sft_last.pt")
            out_p = REPO / "v14_chat_sft_audit.json"
            out_p.write_text(json.dumps({"base_ckpt": str(BASE_CKPT), "best_chat_val_ppl": best_ppl, "train_sec": round(time.perf_counter() - t0, 1), "history": hist}, indent=2), encoding="utf-8")
            print(f"[V14 CHAT SFT COMPLETE] best_chat_val_ppl={best_ppl} in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)
    except Exception:
        ctrl_buf[2] = -1
        raise
    finally:
        shm_grad.close()
        shm_ctrl.close()
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=750)
    ap.add_argument("--eval_every", type=int, default=150)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--ga", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--_worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=2)
    ap.add_argument("--vram_cap", type=float, default=14.5)
    ap.add_argument("--shm_grad", type=str, default="")
    ap.add_argument("--shm_ctrl", type=str, default="")
    args = ap.parse_args()

    if args._worker:
        run_worker(args)
        return

    # 1. Build/load curated 24k chat dataset on CPU first
    build_or_load_sft_dataset(max_examples=24000, max_len=512)

    base_env = os.environ.copy()
    base_env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    base_env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.9,max_split_size_mb:256"

    tmp_m = V14StandaloneLMv3(V14Config())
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
            return [
                sys.executable, "-u", __file__,
                "--_worker", "--rank", str(rank), "--world", "2", "--vram_cap", str(vram_cap),
                "--shm_grad", shm_grad.name, "--shm_ctrl", shm_ctrl.name,
                "--steps", str(args.steps), "--eval_every", str(args.eval_every),
                "--mb", str(args.mb), "--ga", str(args.ga), "--lr", str(args.lr),
            ]

        p0 = subprocess.Popen(build_cmd(0, 14.5), env=env0)
        p1 = subprocess.Popen(build_cmd(1, 13.0), env=env1)
        assign_process_to_job(job, p0.pid)
        assign_process_to_job(job, p1.pid)
        rc0, rc1 = p0.wait(), p1.wait()
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Chat SFT failed: rc0={rc0}, rc1={rc1}")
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
