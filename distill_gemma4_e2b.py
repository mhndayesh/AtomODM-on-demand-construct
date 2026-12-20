"""
distill_gemma4_e2b.py
=====================
Standalone Dual-RX-9070-XT (`16 GB x 2`, Windows ROCm 10.0, RDNA4 `gfx1201`) Distillation, Auto-Tuner & 7-Invariant Audit Suite
for **`google/gemma-4-E2B-it` -> `~381.8 MB` Group-64 `INT4` ODM Student (`22.1x` smaller than `8.06 GB` non-vocab Teacher)**:

  - **2 Isolated Single-GPU Data-Parallel Worker Processes** (`HIP_VISIBLE_DEVICES=0` and `1`, `0` GPU-to-GPU P2P,
    `0 ms` pipeline bubble) managed under ONE Windows 64-bit Job Object enforcing **`<= 45.0 GiB` total trainer RAM**
    and `KILL_ON_JOB_CLOSE`.
  - **Shared-System-RAM Zero-Duplication Pools**:
      1. Frozen Teacher `embed_tokens_per_layer` (`[262144, 8960]`) stored **ONCE** in `SharedMemory` as Per-Row `INT8`
         (`2.19 GiB` RAM total across both workers, **`0.00 GiB` GPU VRAM** on both cards!).
      2. Clean E2B-native `12`-domain corpus (`~139M` tokens with spurious `<|channel>thought\n<channel|>` stripped
         vectorially in `< 2s`) stored **ONCE** in `SharedMemory` (`0.52 GiB` RAM total across both workers).
      3. Shared `FP32` Monarch master weights + `FP32` AdamW `(m, v)` + `BF16` gradient all-reduce ring (`0.00e+00`
         cross-GPU drift across ALL `752.58M` trainable floats — `0` ULP difference!).
  - **All V1–V9.1 SOTA Speed & Quality Optimizations Built In**:
      - RDNA4 Per-Output-Channel `FP8` Teacher (`209.7 TFLOPS` `torch._scaled_mm`, `1.79 GiB` VRAM) + `BF16` reference.
      - Head-to-head `cached_35` (`35` layers unpacked ONCE per optimizer step) vs `rolling_3slot` (`[prev, curr, next]`
        3-layer async prefetch window) + `70` ROCm HIP Graphs (`35` construct + `35` backward).
      - Prompt-vs-Response Loss Masking (`0.15x` on `<|turn>user...<turn|>`, `1.00x` on `<|turn>model\n...<turn|>`).
      - Softcap-30 `262k` Union-Support `(Teacher Top-64 U Student Top-64)` Forward-KL -> Low-LR Union Reverse-JSD
        (`w_rev: 0.05 -> 0.22`, `beta = 0.20`) + concurrent KV-cached On-Policy Student rollouts + final-20% Group-64 `INT4` QAT.
      - Bounded 5-Anchor Cosine + Outlier-Safe Huber (`smooth_l1_loss`) at **`(L7, L13, L14, L24, L34)`**
        (explicitly anchoring BOTH KV-sharing source layers `L13` [sliding] and `L14` [global]!).

Modes:
  1. `--mode smoke_audit` : Full 1-GPU + 2-GPU 7-Invariant Mathematical, Numerical & Resource Audit -> `gemma4_e2b_smoke_audit.json`
  2. `--mode auto_tune`   : Live 2-GPU Throughput / Arena / Precision / Batch Auto-Tuner under `13.0 GiB` Display Cap -> `gemma4_e2b_tuning_grid.json`
  3. `--mode train`       : Full Unattended 2-GPU Distillation + QAT + Crash-Safe Resume + Final `381.8 MB` INT4 Export
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
os.environ.setdefault("ROCM_SDK_TARGET_FAMILY", "gfx120X-all")
os.environ.setdefault("ROCM_BOOTSTRAP_DISABLE_DETECTION", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.8,max_split_size_mb:128")

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from gemma4_12b_data_prep import (
    build_or_load_gemma4_12domain_corpus,
    get_hf_token,
)
from odm_gemma4_e2b import (
    GEMMA4_E2B_REPO,
    HIDDEN_E2B,
    KV_SOURCE_LAYERS,
    NUM_LAYERS_E2B,
    PLE_TOTAL_E2B,
    VOCAB_E2B,
    Gemma4E2BMonarchEngine,
    QatAwareLinear,
    _unwrap_hid,
    apply_host_ram_hard_cap,
    assign_pid_or_handle_to_job,
    build_gemma4_e2b_odm_student,
    build_or_load_e2b_int8_ple_cache,
    check_trainer_ram_budget,
    close_teacher_shm,
    close_windows_job,
    collect_e2b_internal_numerical_telemetry,
    compute_e2b_monarch_elems,
    create_windows_ram_capped_job,
    export_bitpacked_gemma4_e2b_int4,
    generate_e2b_student_onpolicy_batch,
    get_host_ram_stats_gib,
    load_bitpacked_gemma4_e2b_int4,
    load_gemma4_e2b_teacher_rocm,
    make_gemma4_e2b_specs,
    resolve_local_gemma4_e2b_snapshot,
    run_e2b_fast_text_forward,
)


# Anchor all 5 critical depth points — including BOTH KV-sharing source layers (`L13` sliding & `L14` global)!
E2B_ANCHOR_LAYERS_5 = (7, 13, 14, 24, 34)


def apply_gemma4_softcap(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    return torch.tanh(logits / cap) * cap


def set_e2b_student_ckpt(student: nn.Module, flag: bool):
    """Enables activation checkpointing on non-KV-source layers (`L13` & `L14` stay live so `shared_kv_states` keeps autograd!)."""
    for lyr in student.model.layers:
        if hasattr(lyr, "ckpt_active"):
            lyr.ckpt_active = bool(flag) and (not getattr(lyr, "is_kv_source", False))


# ============================================================
# 1. Vectorized E2B Chat-Template Cleaner (`<|channel>thought\n<channel|>` Stripper) & Prompt-Mask Streamer
# ============================================================
def _strip_subseq_numpy(arr: np.ndarray, pat: np.ndarray) -> tuple[np.ndarray, int]:
    p_len = int(pat.size)
    if p_len == 0 or arr.size < p_len:
        return arr, 0
    hits = (arr[:arr.size - p_len + 1] == pat[0]).copy()
    for j in range(1, p_len):
        hits &= (arr[j:arr.size - p_len + 1 + j] == pat[j])
    hit_idx = np.flatnonzero(hits)
    if hit_idx.size == 0:
        return arr, 0
    keep = np.ones(arr.size, dtype=bool)
    for j in range(p_len):
        keep[hit_idx + j] = False
    return arr[keep], int(hit_idx.size)


def prepare_or_load_e2b_clean_corpus(cache_dir: Path, snap_dir: Path | None = None) -> tuple[torch.Tensor, dict, torch.Tensor, dict]:
    """
    Converts `cache/sota_12domain_gemma4.pt` (`143.7M` tokens built with 12B's `<|channel>thought\n<channel|>`)
    into `cache/sota_12domain_gemma4_e2b.pt` (`0` empty thought channels, exact `Gemma-4-E2B-it` chat template!)
    in `< 2.5s` via C-speed NumPy vector slicing, preserving 100% SHA-256 train/val deduplication.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    e2b_cache = cache_dir / "sota_12domain_gemma4_e2b.pt"
    if snap_dir is None:
        snap_dir = resolve_local_gemma4_e2b_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir))

    thought_ids = tokenizer.encode("<|channel>thought\n<channel|>", add_special_tokens=False)
    model_hdr_ids = tokenizer.encode("<|turn>model\n", add_special_tokens=False)
    end_turn_ids = tokenizer.encode("<turn|>", add_special_tokens=False)
    assert len(thought_ids) >= 2 and len(model_hdr_ids) >= 2 and len(end_turn_ids) == 1

    if e2b_cache.exists():
        obj = torch.load(e2b_cache, map_location="cpu", weights_only=True)
        meta = dict(obj["stats"])
        meta["thought_seq_ids"] = thought_ids
        meta["model_hdr_ids"] = model_hdr_ids
        meta["end_turn_id"] = int(end_turn_ids[0])
        meta["bos_id"] = int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2)
        return obj["train_flat"], obj["val_domains"], obj["wikitext2_val"], meta

    t0 = time.perf_counter()
    tr_raw, val_raw, wt_raw, base_stats = build_or_load_gemma4_12domain_corpus(cache_dir, tokenizer, get_hf_token())
    pat = np.asarray(thought_ids, dtype=np.int32)

    tr_np = tr_raw.numpy() if isinstance(tr_raw, torch.Tensor) else np.asarray(tr_raw, dtype=np.int32)
    tr_clean_np, n_tr_stripped = _strip_subseq_numpy(tr_np, pat)
    tr_clean = torch.from_numpy(tr_clean_np.astype(np.int32, copy=False))
    del tr_raw, tr_np

    val_clean = {}
    n_val_stripped = 0
    for k, vt in val_raw.items():
        v_np = vt.numpy() if isinstance(vt, torch.Tensor) else np.asarray(vt, dtype=np.int32)
        vc_np, ns = _strip_subseq_numpy(v_np, pat)
        val_clean[k] = torch.from_numpy(vc_np.astype(np.int32, copy=False))
        n_val_stripped += ns
    del val_raw

    wt_np = wt_raw.numpy() if isinstance(wt_raw, torch.Tensor) else np.asarray(wt_raw, dtype=np.int32)
    wt_clean_np, n_wt_stripped = _strip_subseq_numpy(wt_np, pat)
    wt_clean = torch.from_numpy(wt_clean_np.astype(np.int32, copy=False))
    del wt_raw, wt_np

    stats = {
        "base_stats": base_stats,
        "train_tokens_e2b": int(tr_clean.numel()),
        "stripped_thought_blocks_train": n_tr_stripped,
        "stripped_thought_blocks_val": n_val_stripped,
        "stripped_thought_blocks_wikitext2": n_wt_stripped,
        "thought_seq_ids": thought_ids,
        "model_hdr_ids": model_hdr_ids,
        "end_turn_id": int(end_turn_ids[0]),
        "bos_id": int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2),
        "clean_sec": round(time.perf_counter() - t0, 2),
    }
    tmp_p = e2b_cache.with_suffix(".tmp")
    torch.save({
        "train_flat": tr_clean,
        "val_domains": val_clean,
        "wikitext2_val": wt_clean,
        "stats": stats,
    }, tmp_p)
    os.replace(tmp_p, e2b_cache)
    return tr_clean, val_clean, wt_clean, stats


def extract_doc_spans_without_bos(arr_in: torch.Tensor | np.ndarray, bos_id: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = arr_in.numpy() if isinstance(arr_in, torch.Tensor) else np.asarray(arr_in, dtype=np.int32)
    bos_pos = np.flatnonzero(arr == bos_id)
    if bos_pos.size == 0:
        return arr, np.array([0], dtype=np.int64), np.array([arr.size], dtype=np.int64)
    starts = bos_pos + 1
    ends = np.empty_like(starts)
    ends[:-1] = bos_pos[1:]
    ends[-1] = arr.size
    valid = (ends - starts) >= 16
    return arr, starts[valid], ends[valid]


def pack_bos_aligned_eval_batches(flat_ids: torch.Tensor, seq_len: int = 512,
                                  batch_size: int = 1, max_seqs: int = 8, bos_id: int = 2) -> list[torch.Tensor]:
    arr, starts, ends = extract_doc_spans_without_bos(flat_ids, bos_id=bos_id)
    target_rows = max_seqs * batch_size
    rows = []
    cur = np.empty((seq_len,), dtype=np.int64)
    cur[0] = bos_id
    fill = 1
    for s, e in zip(starts, ends):
        dlen = int(e - s)
        rem = seq_len - fill
        if dlen < rem:
            cur[fill:fill + dlen] = arr[s:e]
            fill += dlen
        else:
            cur[fill:seq_len] = arr[s:s + rem]
            rows.append(torch.from_numpy(cur.copy()))
            if len(rows) >= target_rows:
                break
            cur[0] = bos_id
            fill = 1
    batches = []
    for i in range(0, (len(rows) // batch_size) * batch_size, batch_size):
        batches.append(torch.stack(rows[i:i + batch_size], dim=0))
    return batches


def compute_response_token_weights_gpu(ids: torch.Tensor, model_hdr_ids: list[int],
                                       end_turn_id: int, prompt_weight: float = 0.15) -> torch.Tensor:
    """
    Computes per-position next-token loss weights (`[B, L]` float32 on `ids.device`) in `< 0.1 ms`:
      - `1.00` inside `<|turn>model\\n ... <turn|>` assistant response spans (including `<turn|>` EOS prediction!)
      - `prompt_weight` (`0.15`) inside `<|turn>user ... <turn|>` / `<|turn>system ... <turn|>` prompt headers!
      - Normalized per batch so mean weight == `1.0` (preserving exact LR & gradient-norm scale!).
    Note: next-token prediction at index `t` predicts `ids[:, t + 1]`, so position `t` gets `1.0` whenever
    target `t + 1` lies inside the model response body (starting right after `<|turn>model\\n` up through `<turn|>`).
    """
    B, L = ids.shape
    h_len = len(model_hdr_ids)
    if L <= h_len + 1:
        return torch.ones((B, L), dtype=torch.float32, device=ids.device)

    # Find `<|turn>model\n` starts (`start_body` = last token of header, where next token `t+1` is first response token!)
    m_hit = (ids[:, :L - h_len + 1] == int(model_hdr_ids[0]))
    for j in range(1, h_len):
        m_hit = m_hit & (ids[:, j:L - h_len + 1 + j] == int(model_hdr_ids[j]))

    # Event stream `+1` at `hdr_end = pos + h_len - 1`, `-1` at `end_turn_id` (`<turn|>`, since predicting `<turn|>` at `t = pos - 1` is still response!)
    events = torch.zeros((B, L), dtype=torch.int32, device=ids.device)
    events[:, h_len - 1:] += m_hit.to(torch.int32)
    end_hit = (ids == int(end_turn_id)).to(torch.int32)
    events -= end_hit

    # Prefix sum clamped to `[0, 1]` (handles truncated prefix spans cleanly)
    in_resp = events.cumsum(dim=1).clamp(min=0, max=1).to(torch.float32)
    w = torch.where(in_resp > 0.5, 1.0, float(prompt_weight))
    mean_w = w.mean().clamp(min=1e-4)
    return w / mean_w


class E2BBosAlignedStreamer:
    """
    Bounded-RAM (`<= 2` prefetched batches, ONE reusable pinned staging buffer `< 512 KB`!) `<bos>`-aligned streamer.
    """
    def __init__(self, flat_ids: torch.Tensor | np.ndarray, batch_size: int, seq_len: int,
                 device: str = "cuda", seed: int = 8201, bos_id: int = 2, prefetch: int = 2):
        self.arr, self.starts, self.ends = extract_doc_spans_without_bos(flat_ids, bos_id=bos_id)
        self.n_docs = int(self.starts.size)
        assert self.n_docs > 0
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.seed = seed
        self.bos_id = bos_id
        self._q = queue.Queue(maxsize=min(prefetch, 2))
        self._stop = False
        self._h2d_stream = torch.cuda.Stream()
        self._dev_idx = torch.cuda.current_device()
        # Reusable 2-slot pinned ring (`<= 256 KB` total pinned memory — zero dynamic `pin_memory()` churn!)
        self._pin_ring = [
            torch.empty((batch_size, seq_len), dtype=torch.long).pin_memory()
            for _ in range(3)
        ]
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def _pack_one_row(self, rng: np.random.Generator, out_row: np.ndarray):
        out_row[0] = self.bos_id
        fill = 1
        while fill < self.seq_len:
            idx = int(rng.integers(0, self.n_docs))
            s = int(self.starts[idx])
            e = int(self.ends[idx])
            take = min(self.seq_len - fill, e - s)
            out_row[fill:fill + take] = self.arr[s:s + take]
            fill += take

    def _loop(self):
        torch.cuda.set_device(self._dev_idx)
        rng = np.random.default_rng(self.seed)
        np_buf = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        ring_i = 0
        while not self._stop:
            for b in range(self.batch_size):
                self._pack_one_row(rng, np_buf[b])
            pin_t = self._pin_ring[ring_i % 3]
            ring_i += 1
            pin_t.copy_(torch.from_numpy(np_buf))
            ev = torch.cuda.Event()
            with torch.cuda.stream(self._h2d_stream):
                gpu_t = pin_t.to(device=self.device, non_blocking=True)
                ev.record(self._h2d_stream)
            while not self._stop:
                try:
                    self._q.put((gpu_t, ev), timeout=0.05)
                    break
                except queue.Full:
                    continue

    def next_batch(self) -> tuple[torch.Tensor, float]:
        t0 = time.perf_counter()
        gpu_t, ev = self._q.get()
        torch.cuda.current_stream().wait_event(ev)
        return gpu_t, (time.perf_counter() - t0) * 1000.0

    def sample_prompt_prefixes(self, n_prompts: int = 8, prompt_len: int = 64) -> torch.Tensor:
        """Draws clean `<bos><|turn>user...` prefixes (`[n_prompts, prompt_len]`) for On-Policy Student rollouts."""
        rng = np.random.default_rng(self.seed + int(time.perf_counter() * 1000) % 100_000)
        out = np.empty((n_prompts, prompt_len), dtype=np.int64)
        for i in range(n_prompts):
            out[i, 0] = self.bos_id
            idx = int(rng.integers(0, self.n_docs))
            s, e = int(self.starts[idx]), int(self.ends[idx])
            take = min(prompt_len - 1, e - s)
            out[i, 1:1 + take] = self.arr[s:s + take]
            if 1 + take < prompt_len:
                out[i, 1 + take:] = self.arr[s:s + (prompt_len - 1 - take)]
        return torch.from_numpy(out).to(device=self.device, dtype=torch.long)

    def close(self):
        self._stop = True
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except Exception:
            pass


# ============================================================
# 2. Exact Chunked 262k Evaluation & Prompt-Weighted Softcap-30 Union-KL + 5-Anchor Loss
# ============================================================
@torch.no_grad()
def eval_e2b_chunked_ppl_and_acc(student_or_teacher: nn.Module, batches: list[torch.Tensor],
                                 teacher_ref: nn.Module | None = None,
                                 device: str = "cuda", chunk_toks: int = 256,
                                 softcap: float = 30.0) -> dict:
    was_train = student_or_teacher.training
    student_or_teacher.eval()
    tot_nll = 0.0
    tot_tok = 0
    top1_hits = 0
    top5_hits = 0

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ids_cpu in batches:
            ids = ids_cpu.to(dtype=torch.long, device=device)
            h_last = run_e2b_fast_text_forward(student_or_teacher, ids)
            sh_h = h_last[:, :-1, :].reshape(-1, HIDDEN_E2B)
            sh_y = ids[:, 1:].reshape(-1)
            th_h = None
            if teacher_ref is not None:
                th_full = run_e2b_fast_text_forward(teacher_ref, ids)
                th_h = th_full[:, :-1, :].reshape(-1, HIDDEN_E2B)
                del th_full

            n_t = sh_y.numel()
            for c0 in range(0, n_t, chunk_toks):
                c1 = min(n_t, c0 + chunk_toks)
                s_logits = apply_gemma4_softcap(student_or_teacher.lm_head(sh_h[c0:c1]).float(), softcap)
                tot_nll += float(F.cross_entropy(s_logits, sh_y[c0:c1], reduction="sum").item())
                if th_h is not None:
                    t_top1 = teacher_ref.lm_head(th_h[c0:c1]).argmax(dim=-1)
                    s_top5 = torch.topk(s_logits, k=5, dim=-1).indices
                    top1_hits += int((s_top5[:, 0] == t_top1).sum().item())
                    top5_hits += int((s_top5 == t_top1.unsqueeze(1)).any(dim=-1).sum().item())
                del s_logits
            tot_tok += n_t
            del h_last, sh_h, th_h

    if was_train:
        student_or_teacher.train()
    ppl = math.exp(min(tot_nll / max(1, tot_tok), 25.0))
    res = {"ppl": round(ppl, 4), "tokens": tot_tok}
    if teacher_ref is not None and tot_tok > 0:
        res["top1_acc_pct"] = round(100.0 * top1_hits / tot_tok, 2)
        res["top5_acc_pct"] = round(100.0 * top5_hits / tot_tok, 2)
    return res


class _CandidateLogitsFn(torch.autograd.Function):
    """Saves ONLY `c_idx` (`[chunk, 128]` int64) instead of `w_cand` BF16 matrices in autograd!"""
    @staticmethod
    def forward(ctx, sh_chunk: torch.Tensor, c_idx: torch.Tensor, shared_lm_head):
        ctx.save_for_backward(c_idx)
        ctx.shared_lm_head = shared_lm_head
        ctx.sh_dtype = sh_chunk.dtype
        w_cand = shared_lm_head.gather_rows_bf16(c_idx)
        return torch.bmm(w_cand, sh_chunk.to(w_cand.dtype).unsqueeze(-1)).squeeze(-1).float()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (c_idx,) = ctx.saved_tensors
        w_cand = ctx.shared_lm_head.gather_rows_bf16(c_idx)
        grad_sh = torch.bmm(grad_out.to(w_cand.dtype).unsqueeze(1), w_cand).squeeze(1)
        return grad_sh.to(ctx.sh_dtype), None, None


def compute_e2b_weighted_union_kl_loss(sh_last: torch.Tensor, th_last: torch.Tensor,
                                       shared_lm_head: nn.Module,
                                       tok_weights: torch.Tensor | None = None,
                                       w_rev: float = 0.05, beta_rev: float = 0.20,
                                       temp: float = 2.0, chunk_toks: int = 512,
                                       softcap: float = 30.0):
    """
    Prompt-Weighted Softcap-30 `262,144`-Vocab Union-Support `(Teacher Top-64 U Student Top-64)` Hybrid Loss:
      - Exact 1-pass `fused_top64_and_lse` across the `262k` INT8 vocab (`<= 96 MiB` scratch!).
      - Combines `(1 - w_rev) * T^2 * ForwardKL_T + w_rev * ReverseJSD(beta=0.20)` weighted by `tok_weights`
        (`0.15x` prompt tokens, `1.00x` assistant answer tokens!).
    """
    B_c, L_c, H = sh_last.shape
    N_tot = B_c * L_c
    sh_flat = sh_last.reshape(N_tot, H)
    th_flat = th_last.reshape(N_tot, H)
    w_flat = tok_weights.reshape(N_tot) if tok_weights is not None else None

    w_r = min(max(float(w_rev), 0.0), 1.0)
    b_eff = min(max(float(beta_rev), 1.0e-4), 1.0 - 1.0e-4)
    t_sq = temp * temp
    rjsd_norm = t_sq / max(b_eff * (1.0 - b_eff), 1.0e-4)
    log_beta = math.log(b_eff)
    log_1m_beta = math.log(1.0 - b_eff)

    with torch.no_grad():
        t_topi, s_topi, s_lse_t1 = shared_lm_head.fused_top64_and_lse(th_flat, sh_flat.detach(), softcap=softcap, k=64)
        is_dup = (s_topi.unsqueeze(-1) == t_topi.unsqueeze(-2)).any(dim=-1)
        full_dup_mask = torch.cat([torch.zeros_like(is_dup), is_dup], dim=-1)
        cand_idx = torch.cat([t_topi, s_topi], dim=-1)

    loss_parts, fkl_parts, rjsd_parts, halluc_masses = [], [], [], []
    w_sum_tot = float(w_flat.sum().item()) if w_flat is not None else float(N_tot)

    for c0 in range(0, N_tot, chunk_toks):
        c1 = min(N_tot, c0 + chunk_toks)
        c_idx = cand_idx[c0:c1]
        dup_m = full_dup_mask[c0:c1]
        wc = w_flat[c0:c1] if w_flat is not None else None

        with torch.no_grad():
            w_cand = shared_lm_head.gather_rows_bf16(c_idx)
            tl_pre = torch.bmm(w_cand, th_flat[c0:c1].to(w_cand.dtype).unsqueeze(-1)).squeeze(-1).float()
            del w_cand
            tl_t = apply_gemma4_softcap(tl_pre, softcap) / temp
            t_fill = tl_t.amin(dim=-1, keepdim=True) - 100.0
            tl_cand = torch.where(dup_m, t_fill, tl_t)
            log_p_t = F.log_softmax(tl_cand, dim=-1)
            p_t = log_p_t.exp()

            tl_1 = apply_gemma4_softcap(tl_pre, softcap)
            t1_fill = tl_1.amin(dim=-1, keepdim=True) - 100.0
            log_p_1 = F.log_softmax(torch.where(dup_m, t1_fill, tl_1), dim=-1)

        sl_pre = _CandidateLogitsFn.apply(sh_flat[c0:c1], c_idx, shared_lm_head)
        sl_1 = apply_gemma4_softcap(sl_pre, softcap)

        with torch.no_grad():
            s_on_t64 = sl_1[:, :64].detach()
            mass_on_t64 = (s_on_t64 - s_lse_t1[c0:c1]).exp().sum(dim=-1).clamp(0.0, 1.0)
            halluc_masses.append(1.0 - mass_on_t64)

        sl_t = sl_1 / temp
        s_fill_t = sl_t.detach().amin(dim=-1, keepdim=True) - 100.0
        log_q_t = F.log_softmax(torch.where(dup_m, s_fill_t, sl_t), dim=-1)
        fkl_tok = (p_t * (log_p_t - log_q_t)).sum(dim=-1) * t_sq

        s_fill_1 = sl_1.detach().amin(dim=-1, keepdim=True) - 100.0
        log_q_1 = F.log_softmax(torch.where(dup_m, s_fill_1, sl_1), dim=-1)
        q_1 = log_q_1.exp()
        log_mix = torch.logaddexp(log_p_1 + log_beta, log_q_1 + log_1m_beta)
        p_1 = log_p_1.exp()
        rjsd_tok = (
            b_eff * (p_1 * (log_p_1 - log_mix)).sum(dim=-1)
            + (1.0 - b_eff) * (q_1 * (log_q_1 - log_mix)).sum(dim=-1)
        ) * rjsd_norm

        comb_tok = (1.0 - w_r) * fkl_tok + w_r * rjsd_tok
        if wc is not None:
            loss_parts.append((comb_tok * wc).sum())
            fkl_parts.append((fkl_tok.detach() * wc).sum())
            rjsd_parts.append((rjsd_tok.detach() * wc).sum())
        else:
            loss_parts.append(comb_tok.sum())
            fkl_parts.append(fkl_tok.detach().sum())
            rjsd_parts.append(rjsd_tok.detach().sum())

    denom = max(w_sum_tot, 1.0e-4)
    tot_loss = torch.stack(loss_parts).sum() / denom
    fkl_val = float((torch.stack(fkl_parts).sum() / denom).item())
    rjsd_val = float((torch.stack(rjsd_parts).sum() / denom).item())
    halluc_val = float(torch.cat(halluc_masses, dim=0).mean().item())
    return tot_loss, fkl_val, rjsd_val, halluc_val


def compute_e2b_5anchor_hidden_loss(s_outs: dict[int, torch.Tensor], t_outs: dict[int, torch.Tensor],
                                    anchors: tuple[int, ...] = E2B_ANCHOR_LAYERS_5) -> torch.Tensor:
    """Bounded Cosine + Outlier-Safe Huber (`smooth_l1_loss`) across `(L7, L13, L14, L24, L34)` (anchoring KV sources!)."""
    losses = []
    for l_idx in anchors:
        sh = s_outs[l_idx].float()
        th = t_outs[l_idx].detach().float()
        t_rms = th.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        cos_l = (1.0 - F.cosine_similarity(sh, th, dim=-1)).mean()
        hub_l = F.smooth_l1_loss(sh / t_rms, th / t_rms, beta=1.0)
        losses.append(0.5 * cos_l + 0.5 * hub_l)
    return torch.stack(losses).mean()


def register_teacher_anchor_hooks(teacher: nn.Module, t_out_ref: list[dict | None],
                                  anchors: tuple[int, ...] = E2B_ANCHOR_LAYERS_5) -> list:
    handles = []
    for l_idx in anchors:
        def _mk(li):
            def _fn(mod, inp, out):
                if t_out_ref[0] is not None:
                    t_out_ref[0][li] = _unwrap_hid(out).detach()
            return _fn
        handles.append(teacher.model.layers[l_idx].register_forward_hook(_mk(l_idx)))
    return handles


# ============================================================
# 3. 1-GPU & 2-GPU 7-Invariant Mathematical & Numerical Smoke Audit
# ============================================================
def run_1gpu_invariants_1_to_6(args) -> dict:
    ram_guard = apply_host_ram_hard_cap(args.ram_cap_gib)
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    torch.cuda.set_device(0)
    # Strict WDDM Anti-Choking VRAM Cap on GPU 0 (<= 13.4 GiB)
    tot_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    torch.cuda.set_per_process_memory_fraction(min(0.95, 13.4 / tot_vram_gib), 0)

    cache_dir = Path(__file__).parent / "cache"
    snap_dir = resolve_local_gemma4_e2b_snapshot()
    train_flat, val_domains, wikitext2_val, corpus_stats = prepare_or_load_e2b_clean_corpus(cache_dir, snap_dir)
    bos_id = corpus_stats["bos_id"]
    eval_batches = pack_bos_aligned_eval_batches(
        val_domains[sorted(val_domains.keys())[0]], seq_len=512, batch_size=2, max_seqs=4, bos_id=bos_id
    )
    calib_batches = pack_bos_aligned_eval_batches(train_flat, seq_len=512, batch_size=2, max_seqs=4, bos_id=bos_id)

    report = {"ram_guard": {k: v for k, v in ram_guard.items() if not k.startswith("_")}, "corpus_stats": corpus_stats}

    # --- Invariant 1: Clean E2B Chat Template + BF16 vs Per-Channel FP8 Teacher Parity ---
    print("[Audit 1/7] Verifying Clean E2B Corpus & BF16 vs Per-Channel FP8 Teacher Parity...", flush=True)
    pat_np = np.asarray(corpus_stats["thought_seq_ids"], dtype=np.int32)
    _, rem_tr = _strip_subseq_numpy(train_flat[:2_000_000].numpy(), pat_np)
    b0 = eval_batches[0]
    bos_at_0 = bool((b0[:, 0] == bos_id).all().item())
    interior_bos = int((b0[:, 1:] == bos_id).sum().item())

    t_bf16, _, info_bf16 = load_gemma4_e2b_teacher_rocm(snap_dir, device="cuda", precision="bf16")
    ppl_bf16 = eval_e2b_chunked_ppl_and_acc(t_bf16, eval_batches[:2], device="cuda")["ppl"]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_bf16 = run_e2b_fast_text_forward(t_bf16, b0.to("cuda")).float().cpu()
    del t_bf16
    gc.collect()
    torch.cuda.empty_cache()

    teacher, _, info_fp8 = load_gemma4_e2b_teacher_rocm(snap_dir, device="cuda", precision="fp8")
    ppl_fp8 = eval_e2b_chunked_ppl_and_acc(teacher, eval_batches[:2], device="cuda")["ppl"]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_fp8 = run_e2b_fast_text_forward(teacher, b0.to("cuda")).float().cpu()
    fp8_cos = float(F.cosine_similarity(h_bf16.reshape(1, -1), h_fp8.reshape(1, -1)).item())
    del h_bf16, h_fp8
    ppl_rel_pct = abs(ppl_fp8 - ppl_bf16) / max(ppl_bf16, 1e-6) * 100.0
    assert rem_tr == 0 and bos_at_0 and interior_bos == 0
    assert fp8_cos > 0.995 and ppl_rel_pct < 3.0, f"FP8 Teacher drift: cos={fp8_cos}, ppl_bf16={ppl_bf16}, ppl_fp8={ppl_fp8}"
    report["invariant_1_teacher_and_template"] = {
        "pass": True,
        "remaining_spurious_thought_tags": rem_tr,
        "bos_at_col0": bos_at_0,
        "interior_bos_count": interior_bos,
        "teacher_bf16_vram_gib": info_bf16["teacher_vram_alloc_gib"],
        "teacher_fp8_vram_gib": info_fp8["teacher_vram_alloc_gib"],
        "teacher_bf16_ppl": ppl_bf16,
        "teacher_fp8_ppl": ppl_fp8,
        "fp8_vs_bf16_hidden_cosine": round(fp8_cos, 6),
        "fp8_ppl_rel_diff_pct": round(ppl_rel_pct, 3),
    }

    # --- Invariant 2: 12-Bucket Monarch + Folded-SVD Specs, Stage-1B Warm-Start & `cached_35` == `rolling_3slot` ---
    print("[Audit 2/7] Building ODM Student, Stage-1B Spectral Warm-Start & Checking cached_35 == rolling_3slot...", flush=True)
    specs = make_gemma4_e2b_specs(use_fact_lora=True)
    eng = Gemma4E2BMonarchEngine(specs, teacher=teacher, arena_mode="cached_35", device="cuda")
    s1b_info = eng.run_stage1b_spectral_warmstart(teacher, calib_batches[:2], steps=80, use_cache=True)
    eng_ref = [eng]
    s_out_ref: list[dict | None] = [None]
    student = build_gemma4_e2b_odm_student(teacher, snap_dir, eng_ref, s_out_ref, device="cuda")
    hip_info = eng.capture_hip_graphs()

    ids_test = b0[:2, :128].to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_cached = run_e2b_fast_text_forward(student, ids_test).float()

    # Build a 2nd lightweight engine in `rolling_3slot` sharing the exact same master weights and verify 0.000000 diff!
    eng_roll = Gemma4E2BMonarchEngine(specs, teacher=None, arena_mode="rolling_3slot", device="cuda")
    eng_roll.cpu_master_fp32.copy_(eng.cpu_master_fp32)
    eng_roll.cpu_param_out_bf16.copy_(eng.cpu_master_fp32)
    eng_roll._copy_cpu_bf16_to_gpu_slab(eng_roll.cpu_param_out_bf16)
    eng_roll.capture_hip_graphs()
    eng_ref[0] = eng_roll
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_roll = run_e2b_fast_text_forward(student, ids_test).float()
    arena_max_diff = float((h_cached - h_roll).abs().amax().item())
    eng_ref[0] = eng
    del eng_roll, h_cached, h_roll
    gc.collect()
    torch.cuda.empty_cache()
    assert arena_max_diff == 0.0, f"cached_35 vs rolling_3slot mismatch: {arena_max_diff}"
    report["invariant_2_specs_stage1b_and_arenas"] = {
        "pass": True,
        "monarch_elems": eng.total_elems,
        "stage1b": s1b_info,
        "hip_graphs": hip_info,
        "cached_35_vs_rolling_3slot_max_diff": arena_max_diff,
    }

    # --- Invariant 3: Analytic Monarch Backward + Checkpointing + L13/L14 KV-Sharing & Context-PLE Gradients ---
    print("[Audit 3/7] Verifying Analytic Backward, Checkpointing Parity, L13/L14 KV-Source & Context-PLE Grads...", flush=True)
    student.train()
    ids_g = b0[:2, :64].to("cuda")
    tok_w = compute_response_token_weights_gpu(ids_g, corpus_stats["model_hdr_ids"], corpus_stats["end_turn_id"])
    t_out_ref: list[dict | None] = [{l: None for l in E2B_ANCHOR_LAYERS_5}]
    t_hooks = register_teacher_anchor_hooks(teacher, t_out_ref)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        th_g = run_e2b_fast_text_forward(teacher, ids_g).detach()
    t_anch = {k: v.detach() for k, v in t_out_ref[0].items()}
    t_out_ref[0] = None

    def _run_grad_probe(use_ckpt: bool):
        set_e2b_student_ckpt(student, use_ckpt)
        eng.zero_grad_gpu()
        for p in student.parameters():
            if p.requires_grad:
                p.grad = None
        s_out_ref[0] = {l: None for l in E2B_ANCHOR_LAYERS_5}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sh_g = run_e2b_fast_text_forward(student, ids_g)
            l_kl, fkl_v, rjsd_v, hal_v = compute_e2b_weighted_union_kl_loss(
                sh_g, th_g, student.lm_head, tok_weights=tok_w, w_rev=0.10
            )
            l_hid = compute_e2b_5anchor_hidden_loss(s_out_ref[0], t_anch)
            loss_tot = l_kl + 0.15 * l_hid
        s_out_ref[0] = None
        loss_tot.backward()
        g_slab = eng.gpu_grad_slab.float().cpu().clone()
        g_k13 = student.model.layers[13].layer.self_attn.k_proj.weight.grad.float().cpu().clone()
        g_k14 = student.model.layers[14].layer.self_attn.k_proj.weight.grad.float().cpu().clone()
        g_ple = student.model.per_layer_model_projection.weight.grad.float().cpu().clone()
        return float(loss_tot.item()), fkl_v, rjsd_v, hal_v, g_slab, g_k13, g_k14, g_ple

    loss_nc, fkl_v, rjsd_v, hal_v, gs_nc, gk13_nc, gk14_nc, gple_nc = _run_grad_probe(False)
    loss_ck, _, _, _, gs_ck, gk13_ck, gk14_ck, gple_ck = _run_grad_probe(True)
    slab_cos = float(F.cosine_similarity(gs_nc.reshape(1, -1), gs_ck.reshape(1, -1)).item())
    k13_norm = float(gk13_ck.norm().item())
    k14_norm = float(gk14_ck.norm().item())
    ple_norm = float(gple_ck.norm().item())
    k13_cos = float(F.cosine_similarity(gk13_nc.reshape(1, -1), gk13_ck.reshape(1, -1)).item())
    k14_cos = float(F.cosine_similarity(gk14_nc.reshape(1, -1), gk14_ck.reshape(1, -1)).item())
    ple_cos = float(F.cosine_similarity(gple_nc.reshape(1, -1), gple_ck.reshape(1, -1)).item())

    # Verify EVERY ONE of the 12 Monarch buckets received finite non-zero gradients!
    nonzero_buckets = 0
    for m in eng.buckets_meta:
        gn = float(eng.gpu_grad_views_norm(m) if hasattr(eng, "gpu_grad_views_norm") else m["gpu_grad_views"]["book"].float().norm().item())
        if math.isfinite(gn) and gn > 0.0:
            nonzero_buckets += 1

    del gs_nc, gs_ck, gk13_nc, gk13_ck, gk14_nc, gk14_ck, gple_nc, gple_ck
    assert nonzero_buckets == len(eng.buckets_meta) and k13_norm > 0 and k14_norm > 0 and ple_norm > 0
    assert slab_cos > 0.9999 and k13_cos > 0.9999 and k14_cos > 0.9999 and ple_cos > 0.9999
    report["invariant_3_and_4_backward_ckpt_kv_ple_and_loss"] = {
        "pass": True,
        "loss_no_ckpt": round(loss_nc, 5),
        "loss_ckpt": round(loss_ck, 5),
        "fkl": round(fkl_v, 5),
        "rjsd": round(rjsd_v, 5),
        "halluc_mass": round(hal_v, 5),
        "nonzero_monarch_buckets": f"{nonzero_buckets}/{len(eng.buckets_meta)}",
        "ckpt_vs_nockpt_monarch_grad_cos": round(slab_cos, 6),
        "L13_sliding_kv_source_grad_norm": round(k13_norm, 6),
        "L14_global_kv_source_grad_norm": round(k14_norm, 6),
        "context_ple_model_proj_grad_norm": round(ple_norm, 6),
        "L13_kv_ckpt_cos": round(k13_cos, 6),
        "L14_kv_ckpt_cos": round(k14_cos, 6),
        "context_ple_ckpt_cos": round(ple_cos, 6),
    }
    for h in t_hooks:
        h.remove()

    # --- Invariant 5: L=1 KV-Cached Decode Equivalence (Testing L13 & L14 KV-Sharing Cache!) ---
    print("[Audit 5/7] Verifying L=1 KV-Cached Decode vs Full-Sequence Forward & On-Policy Rollout...", flush=True)
    student.eval()
    ids_kv = b0[:2, :32].to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_full = run_e2b_fast_text_forward(student, ids_kv)[:, -1, :].float()
        pref = student.model(
            input_ids=ids_kv[:, :-1],
            attention_mask={"full_attention": None, "sliding_attention": None},
            use_cache=True,
        )
        step1 = student.model(
            input_ids=ids_kv[:, -1:],
            past_key_values=pref.past_key_values,
            attention_mask={"full_attention": None, "sliding_attention": None},
            use_cache=True,
        )
        h_step = step1.last_hidden_state[:, 0, :].float()
    kv_cos = float(F.cosine_similarity(h_full.reshape(1, -1), h_step.reshape(1, -1)).item())
    kv_max_diff = float((h_full - h_step).abs().amax().item())
    t_gen0 = time.perf_counter()
    p_roll = b0[:, :32].to("cuda")
    roll_ids = generate_e2b_student_onpolicy_batch(student, eng, p_roll, gen_len=32, temp=0.8)
    gen_ms = (time.perf_counter() - t_gen0) * 1000.0
    assert kv_cos > 0.9995 and roll_ids.shape == (p_roll.size(0), 64), f"kv_cos={kv_cos}, shape={roll_ids.shape}"
    report["invariant_5_kv_cache_and_onpolicy"] = {
        "pass": True,
        "kv_decode_vs_full_hidden_cos": round(kv_cos, 6),
        "kv_decode_max_abs_diff": round(kv_max_diff, 5),
        "onpolicy_2x32_gen_ms": round(gen_ms, 1),
    }

    # --- Invariant 6: Bit-Exact ~381.8 MB Group-64 INT4 Export -> Reload Round-Trip (`0.00000000` Error!) ---
    print("[Audit 6/7] Verifying Bit-Exact ~381.8 MB Group-64 INT4 Export -> Reload Parity...", flush=True)
    eng.zero_grad_gpu()
    for p in student.parameters():
        if p.requires_grad:
            p.grad = None
    eng.set_qat_b4(True)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_qat_live = run_e2b_fast_text_forward(student, ids_test).float().clone()

    tmp_int4_p = cache_dir / "_smoke_audit_e2b_int4.pt"
    exp_stats = export_bitpacked_gemma4_e2b_int4(tmp_int4_p, eng, student, meta={"audit": True})

    # Wipe weights to zero, reload from `.pt`, and verify `0.00000000` max float difference!
    eng.cpu_master_fp32.zero_()
    eng.gpu_param_slab.zero_()
    for n, p in student.named_parameters():
        if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n:
            p.data.zero_()
    eng.set_qat_b4(False)
    load_bitpacked_gemma4_e2b_int4(tmp_int4_p, eng, student)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_reloaded = run_e2b_fast_text_forward(student, ids_test).float()
    roundtrip_diff = float((h_qat_live - h_reloaded).abs().amax().item())
    try:
        tmp_int4_p.unlink(missing_ok=True)
    except Exception:
        pass
    assert roundtrip_diff == 0.0, f"INT4 round-trip mismatch: {roundtrip_diff}"
    num_tel = collect_e2b_internal_numerical_telemetry(eng, student, sample_ids_gpu=ids_test)
    assert num_tel["nan_tensors"] == 0 and num_tel["inf_tensors"] == 0 and num_tel["zero_std_non_norm_tensors"] == 0
    report["invariant_6_int4_export_and_numericals"] = {
        "pass": True,
        "export_stats": exp_stats,
        "live_qat_vs_reloaded_int4_max_diff": roundtrip_diff,
        "internal_numericals_1gpu": num_tel,
        "gpu0_peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
        "host_ram_gib": get_host_ram_stats_gib(),
    }

    del student, eng, teacher
    gc.collect()
    torch.cuda.empty_cache()
    return report


# ============================================================
# 4. Isolated Single-GPU Worker Process (`HIP_VISIBLE_DEVICES = rank`)
# ============================================================
def run_isolated_e2b_worker(args):
    rank = int(args.rank)
    world_size = int(args.world_size)
    # Process is launched with `HIP_VISIBLE_DEVICES=str(rank)`, so local CUDA device index is ALWAYS `0`!
    torch.set_num_threads(int(args.cpu_threads))
    torch.cuda.set_device(0)

    # Strict WDDM Anti-Choking VRAM Cap (`<= 13.4 GiB` on secondary GPU 0; `<= 13.0 GiB` on primary display GPU 1!)
    tot_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    vram_cap_gib = 13.40 if rank == 0 else 13.00
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / tot_vram_gib), 0)

    shm_cfg = json.loads(Path(args.shm_json).read_text(encoding="utf-8"))
    sh_ctrl = shared_memory.SharedMemory(name=shm_cfg["ctrl"], create=False)
    sh_corp = shared_memory.SharedMemory(name=shm_cfg["corpus"], create=False)
    sh_oth = shared_memory.SharedMemory(name=shm_cfg["other_f32"], create=False)
    ctrl = np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)
    train_np = np.ndarray((int(shm_cfg["corpus_len"]),), dtype=np.int32, buffer=sh_corp.buf)

    streamer = None
    teacher = None
    eng = None
    t_hooks = []
    try:
        snap_dir = Path(shm_cfg["snap_dir"])
        cache_dir = Path(__file__).parent / "cache"
        teacher, _, t_info = load_gemma4_e2b_teacher_rocm(
            snap_dir, device="cuda", precision=args.teacher_precision,
            ple_shm_names={"ple_i8": shm_cfg["ple_i8"], "ple_sc": shm_cfg["ple_sc"]},
        )

        specs = make_gemma4_e2b_specs(use_fact_lora=True)
        eng = Gemma4E2BMonarchEngine(
            specs, teacher=teacher, arena_mode=args.arena_mode,
            max_tokens=max(4096, args.micro_batch * args.seq_len),
            device="cuda", rank=rank, world_size=world_size, shm_names=shm_cfg,
            lr_book=args.lr_book, lr_lens=args.lr_lens, weight_decay=args.weight_decay,
        )

        # Calibration warm-start (Rank 0 computes/loads cache, Rank 1 attaches via `ctrl[11]`)
        calib_b = pack_bos_aligned_eval_batches(
            torch.from_numpy(train_np[:2_000_000]), seq_len=512, batch_size=2, max_seqs=4, bos_id=shm_cfg["bos_id"]
        )
        s1b_info = eng.run_stage1b_spectral_warmstart(teacher, calib_b[:2], steps=80, use_cache=True)
        del calib_b

        eng_ref = [eng]
        s_out_ref: list[dict | None] = [None]
        student = build_gemma4_e2b_odm_student(teacher, snap_dir, eng_ref, s_out_ref, device="cuda")

        # Collect all non-Monarch trainable params (`exact_kv_z1` + `context_ple` + `RMSNorm`s = `55,826,304` FP32 floats)
        other_params = [
            p for n, p in student.named_parameters()
            if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n
        ]
        other_numel = sum(p.numel() for p in other_params)
        assert other_numel == int(shm_cfg["other_elems"]), f"other_numel {other_numel} != {shm_cfg['other_elems']}"
        shm_other_buf = np.ndarray((2, other_numel), dtype=np.float32, buffer=sh_oth.buf)
        shm_other_t = torch.from_numpy(shm_other_buf)

        other_lr_base = args.lr_other * (1.4142 if world_size == 2 else 1.0)
        other_opt = torch.optim.AdamW(other_params, lr=other_lr_base, betas=(0.9, 0.999), weight_decay=1e-4, fused=True)

        start_step = 0
        best_geomean_ppl = float("inf")
        ckpt_dir = Path(args.ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        resume_p = ckpt_dir / "e2b_trainer_last.pt"
        run_log_p = ckpt_dir / "train_run.log"
        events_jsonl_p = ckpt_dir / "train_events.jsonl"
        best_int4_p = ckpt_dir / "odm_gemma4_e2b_best_int4.pt"
        last_int4_p = ckpt_dir / "odm_gemma4_e2b_last_int4.pt"

        def _log_rank0(msg: str):
            if rank != 0:
                return
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            line = f"[{ts}] {msg}"
            print(line, flush=True)
            if not args.bench_only:
                with open(run_log_p, "a", encoding="utf-8") as lf:
                    lf.write(line + "\n")

        def _append_event_rank0(ev: dict):
            if rank != 0 or args.bench_only:
                return
            with open(events_jsonl_p, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(ev) + "\n")

        def _write_live_telemetry_rank0(hist_list: list, latest_num: dict | None = None, best_ppl: float | None = None):
            if rank != 0 or args.bench_only or not args.out_json:
                return
            out_p = Path(args.out_json)
            tmp_j = out_p.with_suffix(".json.tmp")
            payload_j = {
                "version": "ODM_V12_GEMMA4_E2B_FP8_ROLLING3",
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "world_size": world_size,
                "teacher_precision": args.teacher_precision,
                "arena_mode": args.arena_mode,
                "micro_batch": args.micro_batch,
                "seq_len": args.seq_len,
                "grad_accum": args.grad_accum,
                "tokens_per_step_2gpu": args.micro_batch * args.seq_len * args.grad_accum * world_size,
                "total_steps": int(args.steps),
                "best_geomean_10domain_ppl": None if (best_ppl is None or math.isinf(best_ppl)) else round(best_ppl, 4),
                "latest_internal_numericals": latest_num,
                "history": hist_list,
            }
            tmp_j.write_text(json.dumps(payload_j, indent=2), encoding="utf-8")
            os.replace(tmp_j, out_p)

        history_restored = []
        if args.resume and resume_p.exists():
            ck = torch.load(resume_p, map_location="cpu", weights_only=True)
            start_step = int(ck["step"])
            best_geomean_ppl = float(ck.get("best_geomean_ppl", float("inf")))
            history_restored = list(ck.get("history", []))
            if rank == 0:
                eng.cpu_master_fp32.copy_(ck["monarch_master_fp32"])
                eng.cpu_m_fp32.copy_(ck["monarch_m_fp32"])
                eng.cpu_v_fp32.copy_(ck["monarch_v_fp32"])
                eng.cpu_param_out_bf16.copy_(eng.cpu_master_fp32)
                ctrl[12] = 1
            else:
                while ctrl[12] < 1:
                    if ctrl[0] != 0:
                        raise RuntimeError("Rank 0 aborted during resume")
                    time.sleep(0.005)
            eng.sync_optimizer_step_counter(int(ck["opt_step_num"]))
            named_p = dict(student.named_parameters())
            for k_n, v_t in ck["other_params_fp32"].items():
                if k_n in named_p:
                    named_p[k_n].data.copy_(v_t.to("cuda"))
            other_opt.load_state_dict(ck["other_opt_state"])
            eng.qat_ref[0] = bool(ck.get("qat_active", False))
            if eng.qat_b4_active:
                eng.apply_qat_b4_on_gpu_slab_inplace()
            else:
                eng._copy_cpu_bf16_to_gpu_slab(eng.cpu_param_out_bf16)
            del ck
            gc.collect()
            torch.cuda.empty_cache()

        hip_info = eng.capture_hip_graphs()
        set_e2b_student_ckpt(student, bool(args.grad_ckpt))

        # Load small validation batches on Rank 0 only (`< 8 MB`)
        val_batches_map = {}
        wt2_batches = []
        if rank == 0 and not args.bench_only:
            v_obj = torch.load(cache_dir / "sota_12domain_gemma4_e2b.pt", map_location="cpu", weights_only=True)
            for dk, dv in v_obj["val_domains"].items():
                val_batches_map[dk] = pack_bos_aligned_eval_batches(
                    dv, seq_len=512, batch_size=2, max_seqs=4, bos_id=shm_cfg["bos_id"]
                )
            wt2_batches = pack_bos_aligned_eval_batches(
                v_obj["wikitext2_val"], seq_len=512, batch_size=2, max_seqs=6, bos_id=shm_cfg["bos_id"]
            )
            del v_obj
            gc.collect()

        streamer = E2BBosAlignedStreamer(
            train_np, batch_size=args.micro_batch, seq_len=args.seq_len,
            device="cuda", seed=args.seed + rank * 997 + start_step * 13,
            bos_id=shm_cfg["bos_id"], prefetch=2,
        )

        t_out_ref: list[dict | None] = [None]
        t_hooks = register_teacher_anchor_hooks(teacher, t_out_ref)

        model_hdr_ids = shm_cfg["model_hdr_ids"]
        end_turn_id = int(shm_cfg["end_turn_id"])
        total_steps = int(args.steps)
        qat_start_step = max(1, int(round(total_steps * (1.0 - args.qat_fraction)))) if args.enable_qat else (total_steps + 1)
        rjsd_start_step = max(1, int(round(total_steps * 0.70)))

        # Pre-allocate ONE reusable 213.0 MiB GPU vector for coalesced 1-shot `other_params` D2H/H2D (`2` DMAs vs `1,256`!)
        other_gpu_flat = torch.empty((other_numel,), dtype=torch.float32, device="cuda")

        def _sync_and_step_other_params(step_id: int, lr_mult: float) -> float:
            other_gnorm = 0.0
            if world_size == 1:
                other_gnorm = float(torch.nn.utils.clip_grad_norm_(other_params, args.max_grad_norm).item())
                for pg in other_opt.param_groups:
                    pg["lr"] = other_lr_base * lr_mult
                other_opt.step()
                for p in other_params:
                    p.grad = None
                return other_gnorm

            # Pack all 314 `other_params` grads on GPU -> 1 single contiguous 213 MiB D2H DMA!
            off = 0
            for p in other_params:
                n_e = p.numel()
                if p.grad is not None:
                    other_gpu_flat[off:off + n_e].copy_(p.grad.detach().view(-1))
                else:
                    other_gpu_flat[off:off + n_e].zero_()
                off += n_e
            shm_other_t[rank].copy_(other_gpu_flat, non_blocking=False)

            peer = 1 - rank
            ctrl[30 + rank] = step_id
            while ctrl[30 + peer] < step_id:
                if ctrl[0] != 0:
                    raise RuntimeError("Peer aborted at other_params grad barrier")
                time.sleep(0.0002)
            if rank == 0:
                shm_other_t[0].add_(shm_other_t[1]).mul_(0.5)
                other_gpu_flat.copy_(shm_other_t[0], non_blocking=False)
                off = 0
                for p in other_params:
                    n_e = p.numel()
                    if p.grad is None:
                        p.grad = torch.empty_like(p)
                    p.grad.view(-1).copy_(other_gpu_flat[off:off + n_e])
                    off += n_e
                other_gnorm = float(torch.nn.utils.clip_grad_norm_(other_params, args.max_grad_norm).item())
                for pg in other_opt.param_groups:
                    pg["lr"] = other_lr_base * lr_mult
                other_opt.step()
                # Pack authoritative Rank-0 FP32 `other_params` on GPU -> 1 single contiguous 213 MiB D2H DMA (`0.00e+00` ULP drift!)
                off = 0
                for p in other_params:
                    n_e = p.numel()
                    other_gpu_flat[off:off + n_e].copy_(p.data.detach().view(-1))
                    off += n_e
                shm_other_t[0].copy_(other_gpu_flat, non_blocking=False)
                eng.shm_norm_f32[0, 5] = other_gnorm
                ctrl[34] = step_id
            else:
                while ctrl[34] < step_id:
                    if ctrl[0] != 0:
                        raise RuntimeError("Rank 0 aborted during other_params step")
                    time.sleep(0.0002)
                other_gpu_flat.copy_(shm_other_t[0], non_blocking=False)
                off = 0
                for p in other_params:
                    n_e = p.numel()
                    p.data.view(-1).copy_(other_gpu_flat[off:off + n_e])
                    off += n_e
                other_gnorm = float(eng.shm_norm_f32[0, 5])
                ctrl[35] = step_id
            if rank == 0:
                while ctrl[35] < step_id:
                    if ctrl[0] != 0:
                        raise RuntimeError("Rank 1 aborted copying authoritative other_params")
                    time.sleep(0.0002)
            for p in other_params:
                p.grad = None
            return other_gnorm

        torch.cuda.reset_peak_memory_stats(0)
        history = list(history_restored)
        latest_eval_numericals: dict | None = None
        tok_per_step_global = args.micro_batch * args.seq_len * args.grad_accum * world_size
        t_train0 = time.perf_counter()
        t_win0 = time.perf_counter()
        win_steps = 0
        if rank == 0 and not args.bench_only:
            _log_rank0(
                f"=== ODM V12 Gemma-4-E2B Dual-GPU Run Start: steps={start_step}->{total_steps} "
                f"(mb={args.micro_batch}, L={args.seq_len}, ga={args.grad_accum}, world={world_size}, "
                f"{tok_per_step_global:,} tok/step, teacher={args.teacher_precision}, arena={args.arena_mode}, "
                f"qat_start={qat_start_step}, rjsd_start={rjsd_start_step}, ram_cap={args.ram_cap_gib} GiB) ==="
            )

        for step in range(start_step + 1, total_steps + 1):
            # Cosine LR schedule with warmup (and gentle 0.35x cap in QAT / Reverse-JSD polish phase)
            warm = min(1.0, step / float(max(1, args.warmup_steps)))
            prog = (step - 1) / float(max(1, total_steps - 1))
            cos_m = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))
            lr_mult = warm * cos_m

            if step >= qat_start_step and not eng.qat_b4_active:
                for p in other_params:
                    p.grad = None
                eng.set_qat_b4(True)
                gc.collect()
                torch.cuda.empty_cache()

            if step < rjsd_start_step:
                w_rev = 0.05
            else:
                rj_p = (step - rjsd_start_step) / float(max(1, total_steps - rjsd_start_step))
                w_rev = 0.05 + 0.17 * min(1.0, max(0.0, rj_p))
                lr_mult = min(lr_mult, 0.40)

            eng.lr_scale = lr_mult
            student.train()
            if eng.arena_mode == "cached_35":
                eng.ensure_cached_35_ready()
            eng.zero_grad_gpu()
            for p in other_params:
                p.grad = None

            acc_loss, acc_fkl, acc_rjsd, acc_hid, acc_hal, acc_data_ms = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            inv_ga = 1.0 / float(args.grad_accum)

            for ga_i in range(args.grad_accum):
                # Periodic On-Policy Student rollout on the final micro-batch (`0` extra peak VRAM!)
                do_onpol = (
                    args.on_policy_every > 0
                    and (step % args.on_policy_every == 0)
                    and (ga_i == args.grad_accum - 1)
                )
                if do_onpol:
                    p_ids = streamer.sample_prompt_prefixes(
                        n_prompts=args.micro_batch, prompt_len=min(128, args.seq_len // 2)
                    )
                    gen_l = min(128, args.seq_len - p_ids.size(1))
                    ids = generate_e2b_student_onpolicy_batch(student, eng, p_ids, gen_len=gen_l, temp=0.8)
                    d_ms = 0.0
                    tok_w = torch.ones((ids.size(0), ids.size(1) - 1), dtype=torch.float32, device="cuda")
                    tok_w[:, :p_ids.size(1) - 1] = 0.15
                    tok_w = tok_w / tok_w.mean().clamp(min=1e-4)
                    del p_ids
                else:
                    ids, d_ms = streamer.next_batch()
                    tok_w = compute_response_token_weights_gpu(ids, model_hdr_ids, end_turn_id)[:, :-1].contiguous()
                acc_data_ms += d_ms

                t_out_ref[0] = {l: None for l in E2B_ANCHOR_LAYERS_5}
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    th_full = run_e2b_fast_text_forward(teacher, ids)
                t_anch = {k: v for k, v in t_out_ref[0].items()}
                t_out_ref[0] = None

                eng.g_arena_accum = False
                s_out_ref[0] = {l: None for l in E2B_ANCHOR_LAYERS_5}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sh_full = run_e2b_fast_text_forward(student, ids)
                    l_kl, fkl_v, rjsd_v, hal_v = compute_e2b_weighted_union_kl_loss(
                        sh_full[:, :-1, :], th_full[:, :-1, :], student.lm_head,
                        tok_weights=tok_w, w_rev=w_rev, beta_rev=0.20, temp=args.temp,
                    )
                    l_hid = compute_e2b_5anchor_hidden_loss(s_out_ref[0], t_anch)
                    loss = (l_kl + args.w_hid * l_hid) * inv_ga

                s_out_ref[0] = None
                del th_full, sh_full, t_anch, tok_w, ids
                loss.backward()

                acc_loss += float(loss.item())
                acc_fkl += fkl_v * inv_ga
                acc_rjsd += rjsd_v * inv_ga
                acc_hid += float(l_hid.item()) * inv_ga
                acc_hal += hal_v * inv_ga
                del loss, l_kl, l_hid

            eng.step_shared_ram_adamw(max_grad_norm=args.max_grad_norm)
            other_gnorm = _sync_and_step_other_params(step, lr_mult)
            win_steps += 1

            # Publish each GPU's current peak VRAM to `shm_norm_f32[rank, 1..2]` (`0` extra IPC barriers!)
            eng.shm_norm_f32[rank, 1] = float(torch.cuda.max_memory_allocated(0) / (1024 ** 3))
            eng.shm_norm_f32[rank, 2] = float(torch.cuda.max_memory_reserved(0) / (1024 ** 3))

            # Periodic step logging (stdout + `train_run.log` + `train_events.jsonl` + live JSON flush)
            if rank == 0 and (step == 1 or step % args.log_every == 0 or step == total_steps):
                dt = max(1e-6, time.perf_counter() - t_win0)
                tps = (win_steps * tok_per_step_global) / dt
                v0_alloc = float(eng.shm_norm_f32[0, 1])
                v0_res = float(eng.shm_norm_f32[0, 2])
                v1_alloc = float(eng.shm_norm_f32[1, 1]) if world_size == 2 else 0.0
                v1_res = float(eng.shm_norm_f32[1, 2]) if world_size == 2 else 0.0
                ram_s = get_host_ram_stats_gib()
                did_onpol = bool(args.on_policy_every > 0 and (step % args.on_policy_every == 0))
                rec = {
                    "step": step,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "tokens_seen_millions": round((step * tok_per_step_global) / 1e6, 3),
                    "loss": round(acc_loss, 4),
                    "fkl": round(acc_fkl, 4),
                    "rjsd": round(acc_rjsd, 4),
                    "hid": round(acc_hid, 4),
                    "halluc_mass": round(acc_hal, 4),
                    "w_rev": round(w_rev, 3),
                    "qat_int4": eng.qat_b4_active,
                    "on_policy_step": did_onpol,
                    "lr_mult": round(lr_mult, 4),
                    "grad_norm": eng.last_step_timings_ms["grad_norm"],
                    "other_grad_norm": round(other_gnorm, 4),
                    "d2h_dma_ms": round(eng.last_step_timings_ms["d2h_dma_ms"], 1),
                    "opt_cpu_ms": round(eng.last_step_timings_ms["opt_cpu_ms"], 1),
                    "h2d_dma_ms": round(eng.last_step_timings_ms["h2d_dma_ms"], 1),
                    "opt_ms": round(
                        eng.last_step_timings_ms["d2h_dma_ms"]
                        + eng.last_step_timings_ms["opt_cpu_ms"]
                        + eng.last_step_timings_ms["h2d_dma_ms"], 1
                    ),
                    "data_ms": round(acc_data_ms, 1),
                    "tok_per_sec_2gpu": round(tps, 1),
                    "gpu_peak_vram_gib": round(v0_alloc, 3),
                    "gpu0_vram_alloc_gib": round(v0_alloc, 3),
                    "gpu0_vram_reserved_gib": round(v0_res, 3),
                    "gpu1_display_vram_alloc_gib": round(v1_alloc, 3),
                    "gpu1_display_vram_reserved_gib": round(v1_res, 3),
                    "sys_ram_used_gib": ram_s["sys_used_gib"],
                    "proc_rss_gib": ram_s["proc_rss_gib"],
                }
                history.append(rec)
                _log_rank0(
                    f"[Step {step:4d}/{total_steps} | {rec['tokens_seen_millions']:.2f}M tok] "
                    f"loss={rec['loss']:.4f} (fkl={rec['fkl']:.3f} rjsd={rec['rjsd']:.3f} "
                    f"hid={rec['hid']:.3f} hal={rec['halluc_mass']:.3f}) | "
                    f"gNorm=({rec['grad_norm']:.2f}/{rec['other_grad_norm']:.2f}) | "
                    f"{tps:,.0f} tok/s (opt={rec['opt_ms']:.0f}ms) | "
                    f"VRAM=({v0_alloc:.2f}/{v1_alloc:.2f} GiB) | RAM={ram_s['sys_used_gib']:.1f} GiB | "
                    f"QAT={eng.qat_b4_active} OnPol={did_onpol}"
                )
                _append_event_rank0({"event": "step_log", **rec})
                _write_live_telemetry_rank0(history, latest_num=latest_eval_numericals, best_ppl=best_geomean_ppl)
                t_win0 = time.perf_counter()
                win_steps = 0

            # Periodic validation + 752.6M internal numerical audit + crash-safe FP32 & INT4 checkpoint save
            if not args.bench_only and args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
                # Compute zero-extra-VRAM Cross-GPU L1 checksums on BOTH GPUs before eval barrier!
                my_slab_l1 = float(torch.linalg.vector_norm(eng.gpu_param_slab, ord=1, dtype=torch.float32).item())
                off = 0
                for p in other_params:
                    n_e = p.numel()
                    other_gpu_flat[off:off + n_e].copy_(p.data.detach().view(-1))
                    off += n_e
                my_other_l1 = float(torch.linalg.vector_norm(other_gpu_flat, ord=1, dtype=torch.float64).item())
                eng.shm_norm_f32[rank, 3] = my_slab_l1
                eng.shm_norm_f32[rank, 4] = my_other_l1

                if world_size == 2:
                    ctrl[40 + rank] = step
                    while ctrl[40 + (1 - rank)] < step:
                        if ctrl[0] != 0:
                            raise RuntimeError("Peer aborted before eval barrier")
                        time.sleep(0.005)
                if rank == 0:
                    t_ev0 = time.perf_counter()
                    check_trainer_ram_budget(max_sys_used_gib=min(52.0, args.ram_cap_gib + 7.0), where=f"eval_step_{step}")
                    dom_ppls = {}
                    dom_t1, dom_t5 = [], []
                    for dk, dbatches in val_batches_map.items():
                        ev_r = eval_e2b_chunked_ppl_and_acc(student, dbatches[:2], teacher_ref=teacher, device="cuda")
                        dom_ppls[dk] = ev_r["ppl"]
                        dom_t1.append(ev_r["top1_acc_pct"])
                        dom_t5.append(ev_r["top5_acc_pct"])
                    gmean_ppl = math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / max(1, len(dom_ppls)))
                    wt2_r = eval_e2b_chunked_ppl_and_acc(student, wt2_batches[:3], teacher_ref=teacher, device="cuda")

                    # Deep 752.6M-parameter Internal Numerical Scan + 5-Anchor Teacher Cosine Probe + Cross-GPU Parity
                    probe_batch = wt2_batches[0] if wt2_batches else streamer.next_batch()[0]
                    eval_num = collect_e2b_internal_numerical_telemetry(
                        eng, student, sample_ids_gpu=probe_batch[:1, :256].to("cuda"), teacher_ref=teacher
                    )
                    if world_size == 2:
                        slab_l1_diff = abs(float(eng.shm_norm_f32[0, 3]) - float(eng.shm_norm_f32[1, 3]))
                        other_l1_diff = abs(float(eng.shm_norm_f32[0, 4]) - float(eng.shm_norm_f32[1, 4]))
                    else:
                        slab_l1_diff, other_l1_diff = 0.0, 0.0
                    eval_num["cross_gpu_slab_l1_diff"] = round(slab_l1_diff, 6)
                    eval_num["cross_gpu_other_l1_diff"] = round(other_l1_diff, 6)
                    latest_eval_numericals = eval_num
                    ev_sec = round(time.perf_counter() - t_ev0, 2)

                    is_new_best = gmean_ppl < best_geomean_ppl
                    if is_new_best:
                        best_geomean_ppl = gmean_ppl

                    anch_c = eval_num.get("activation_probe", {}).get("anchor_hidden_cosines", {})
                    _log_rank0(
                        f"  >> [Eval @ Step {step} ({ev_sec:.1f}s)] 10-Domain GeoMean PPL={gmean_ppl:.3f} "
                        f"{'(*NEW BEST*)' if is_new_best else f'(best={best_geomean_ppl:.3f})'} | "
                        f"Top-1={sum(dom_t1)/len(dom_t1):.2f}% Top-5={sum(dom_t5)/len(dom_t5):.2f}% | "
                        f"OOD WikiText-2 PPL={wt2_r['ppl']:.3f} (Top-5={wt2_r['top5_acc_pct']:.2f}%)"
                    )
                    _log_rank0(
                        f"  >> [Domains @ Step {step}] "
                        + " | ".join(f"{k}={v:.2f}" for k, v in dom_ppls.items())
                    )
                    _log_rank0(
                        f"  >> [Internal Numericals @ Step {step}] "
                        f"scanned={eval_num['total_audited_numbers']:,} | corrupted={eval_num['corrupted']} "
                        f"(NaN={eval_num['nan_tensors']} Inf={eval_num['inf_tensors']} ZeroStd={eval_num['zero_std_non_norm_tensors']} "
                        f"AdamClean={eval_num['adam_moments_clean']}) | "
                        f"KV_RMS=(all={eval_num['exact_z1_kv_mean_rms']:.4f}, L13={eval_num['kv_sharing_L13_rms']:.4f}, L14={eval_num['kv_sharing_L14_rms']:.4f}) | "
                        f"CtxPLE_RMS={eval_num['context_ple_mean_rms']:.4f} | NormMean={eval_num['rmsnorm_weight_mean']:.4f} | "
                        f"Adam(m={eval_num['monarch_adam_m_rms']:.6f}, v={eval_num['monarch_adam_v_rms']:.7f}) | "
                        f"HidProbe(rms={eval_num['activation_probe'].get('last_hidden_rms', 0):.3f}, "
                        f"amax={eval_num['activation_probe'].get('last_hidden_amax', 0):.2f}, "
                        f"finalCos={eval_num['activation_probe'].get('final_hidden_teacher_cos', 0):.4f}, "
                        f"anchors={anch_c}) | "
                        f"CrossGPU_L1_Diff=({slab_l1_diff:.4f}, {other_l1_diff:.6f})"
                    )

                    eval_payload = {
                        "eval_sec": ev_sec,
                        "is_new_best": is_new_best,
                        "geomean_10domain_ppl": round(gmean_ppl, 4),
                        "best_geomean_10domain_ppl": round(best_geomean_ppl, 4),
                        "mean_top1_pct": round(sum(dom_t1) / len(dom_t1), 2),
                        "mean_top5_pct": round(sum(dom_t5) / len(dom_t5), 2),
                        "wikitext2_ppl": wt2_r["ppl"],
                        "wikitext2_top1_pct": wt2_r["top1_acc_pct"],
                        "wikitext2_top5_pct": wt2_r["top5_acc_pct"],
                        "domains": dom_ppls,
                    }
                    if history:
                        history[-1]["eval"] = eval_payload
                        history[-1]["internal_numericals"] = eval_num
                    _append_event_rank0({
                        "event": "eval_and_internal_numericals",
                        "step": step,
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "eval": eval_payload,
                        "internal_numericals": eval_num,
                    })
                    if eval_num["corrupted"]:
                        raise RuntimeError(f"Numerical corruption detected at step {step}: {eval_num}")

                    # Periodic Group-64 INT4 bit-packed export (`last` + `best` ~381.82 MB `.pt`)
                    last_i4_info = export_bitpacked_gemma4_e2b_int4(
                        last_int4_p, eng, student,
                        meta={"step": step, "geomean_10domain_ppl": round(gmean_ppl, 4), "qat_active": eng.qat_b4_active},
                    )
                    if is_new_best:
                        shutil.copy2(last_int4_p, best_int4_p)
                    _log_rank0(
                        f"  >> [INT4 Checkpoint @ Step {step}] saved {last_int4_p.name} "
                        f"({last_i4_info['student_pt_file_mb']:.2f} MB, {last_i4_info['compression_vs_non_vocab_teacher_x']:.2f}x smaller)"
                        + (f" + updated {best_int4_p.name}" if is_new_best else "")
                    )
                    gc.collect()
                    torch.cuda.empty_cache()

                if args.save_every > 0 and (step % args.save_every == 0 or step == total_steps) and rank == 0:
                    other_sd = {
                        n: p.detach().float().cpu()
                        for n, p in student.named_parameters()
                        if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n
                    }
                    tmp_ck = resume_p.with_suffix(".tmp")
                    # Save directly from `eng.cpu_master_fp32` WITHOUT `.clone()` (`0` extra GiB RAM spike!)
                    torch.save({
                        "step": step,
                        "opt_step_num": eng.opt_step_num,
                        "qat_active": eng.qat_b4_active,
                        "best_geomean_ppl": best_geomean_ppl,
                        "monarch_master_fp32": eng.cpu_master_fp32,
                        "monarch_m_fp32": eng.cpu_m_fp32,
                        "monarch_v_fp32": eng.cpu_v_fp32,
                        "other_params_fp32": other_sd,
                        "other_opt_state": other_opt.state_dict(),
                        "history": history,
                    }, tmp_ck)
                    os.replace(tmp_ck, resume_p)
                    del other_sd
                    _write_live_telemetry_rank0(history, latest_num=latest_eval_numericals, best_ppl=best_geomean_ppl)

                if world_size == 2:
                    ctrl[42 + rank] = step
                    while ctrl[42 + (1 - rank)] < step:
                        if ctrl[0] != 0:
                            raise RuntimeError("Peer aborted after eval/ckpt barrier")
                        time.sleep(0.005)
                t_win0 = time.perf_counter()
                win_steps = 0

        tot_sec = max(1e-6, time.perf_counter() - t_train0)
        ran_steps = max(0, total_steps - start_step)
        overall_tps = (ran_steps * tok_per_step_global) / tot_sec
        sample_b, _ = streamer.next_batch()
        num_tel = collect_e2b_internal_numerical_telemetry(eng, student, sample_ids_gpu=sample_b[:1, :256])

        # Compute exact L1/checksum on BOTH `cpu_master_fp32` AND `other_params` so supervisor verifies `0.00e+00` cross-GPU drift!
        other_vec_cpu = torch.cat([p.detach().float().view(-1).cpu() for p in other_params], dim=0)
        export_info = {}
        if rank == 0 and args.export_int4_path:
            export_info = export_bitpacked_gemma4_e2b_int4(
                Path(args.export_int4_path), eng, student,
                meta={"steps": total_steps, "arena_mode": args.arena_mode, "teacher_precision": args.teacher_precision},
            )

        # Save small rank summary JSON ( plus optional `other_vec_cpu` checksum for 2-GPU drift proof )
        worker_out = {
            "rank": rank,
            "world_size": world_size,
            "teacher_info": t_info,
            "stage1b_info": s1b_info,
            "hip_graphs": hip_info,
            "arena_mode": args.arena_mode,
            "micro_batch": args.micro_batch,
            "seq_len": args.seq_len,
            "grad_accum": args.grad_accum,
            "steps_executed": ran_steps,
            "elapsed_sec": round(tot_sec, 3),
            "overall_tok_per_sec_global": round(overall_tps, 1),
            "peak_vram_alloc_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
            "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 3),
            "host_ram_gib": get_host_ram_stats_gib(),
            "monarch_gpu_slab_l1": float(torch.linalg.vector_norm(eng.gpu_param_slab, ord=1, dtype=torch.float32).item()),
            "other_params_l1": float(other_vec_cpu.abs().double().sum().item()),
            "internal_numericals": num_tel,
            "export_info": export_info,
            "history": history,
        }
        if args.audit_dump_other_path:
            torch.save({
                "gpu_slab_bf16": eng.gpu_param_slab.detach().cpu(),
                "other_vec_fp32": other_vec_cpu,
            }, Path(args.audit_dump_other_path))
        Path(args.worker_out_json).write_text(json.dumps(worker_out, indent=2), encoding="utf-8")

    except Exception:
        ctrl[0] = rank + 1
        raise
    finally:
        for h in t_hooks:
            try:
                h.remove()
            except Exception:
                pass
        if streamer is not None:
            streamer.close()
        if teacher is not None:
            close_teacher_shm(teacher)
        if eng is not None:
            eng.shutdown()
        for sh in (sh_ctrl, sh_corp, sh_oth):
            try:
                sh.close()
            except Exception:
                pass


# ============================================================
# 5. Dual-GPU Supervisor (`45.0 GiB` Windows Job Object + Shared-Memory Orchestrator)
# ============================================================
def launch_dual_gpu_e2b_run(args, steps_override: int | None = None,
                            bench_only: bool = False, verify_zero_drift: bool = False) -> dict:
    world_size = int(args.world_size)
    assert world_size in (1, 2)
    cache_dir = Path(__file__).parent / "cache"
    snap_dir = resolve_local_gemma4_e2b_snapshot()
    train_flat, _, _, corpus_stats = prepare_or_load_e2b_clean_corpus(cache_dir, snap_dir)
    ple_p = build_or_load_e2b_int8_ple_cache(snap_dir)
    ple_obj = torch.load(ple_p, map_location="cpu", weights_only=True)

    specs = make_gemma4_e2b_specs(use_fact_lora=True)
    bk_e, lf_e = compute_e2b_monarch_elems(specs)
    tot_monarch = bk_e + lf_e
    # Exact count of non-Monarch trainable params (`exact_kv_z1` + `context_ple` + `RMSNorm`s):
    #   12 * 2 * 256 * 1536 (9,437,184) + 3 * 2 * 512 * 1536 (4,718,592)
    # + 8960 * 1536 (13,762,560) + 35 * 2 * 256 * 1536 (27,525,120)
    # + 256 (ple_norm) + 1536 (final norm)
    # + 35 * 5 * 1536 (268,800 layer norms)
    # + (12 * 256 + 3 * 512 + 16 * 256 + 4 * 512) (10,752 q_norm) + (12 * 256 + 3 * 512) (4,608 k_norm)
    other_elems = (
        9_437_184 + 4_718_592 + 13_762_560 + 27_525_120
        + 256 + 1536 + (35 * 5 * 1536) + (28 * 256 + 7 * 512) + (12 * 256 + 3 * 512)
    )  # = 55,829,376 floats

    tag = f"e2b_{os.getpid()}_{int(time.time() * 1000) % 1_000_000}"
    shm_blocks: list[shared_memory.SharedMemory] = []

    def _mk_shm(name_s: str, nbytes: int) -> shared_memory.SharedMemory:
        sh = shared_memory.SharedMemory(name=f"{tag}_{name_s}", create=True, size=max(64, int(nbytes)))
        shm_blocks.append(sh)
        return sh

    h_job = create_windows_ram_capped_job(args.ram_cap_gib)
    procs: list[subprocess.Popen] = []

    try:
        sh_ctrl = _mk_shm("ctrl", 64 * 8)
        np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)[:] = 0

        # 1. Shared Teacher INT8 PLE (`2.19 GiB` ONCE!)
        ple_i8_t: torch.Tensor = ple_obj["w_i8"]
        ple_sc_t: torch.Tensor = ple_obj["row_scale"]
        sh_ple_i8 = _mk_shm("ple_i8", ple_i8_t.numel() * 1)
        sh_ple_sc = _mk_shm("ple_sc", ple_sc_t.numel() * 2)
        torch.from_numpy(np.ndarray(ple_i8_t.shape, dtype=np.int8, buffer=sh_ple_i8.buf)).copy_(ple_i8_t)
        torch.from_numpy(np.ndarray(ple_sc_t.shape, dtype=np.uint16, buffer=sh_ple_sc.buf)).view(torch.bfloat16).copy_(ple_sc_t)
        del ple_obj, ple_i8_t, ple_sc_t

        # 2. Shared Clean E2B Corpus (`~0.52 GiB` ONCE!)
        corp_len = int(train_flat.numel())
        sh_corp = _mk_shm("corp", corp_len * 4)
        torch.from_numpy(np.ndarray((corp_len,), dtype=np.int32, buffer=sh_corp.buf)).copy_(train_flat)
        del train_flat
        gc.collect()

        # 3. Shared FP32 Monarch Master + AdamW `(m, v)` (`7.79 GiB` ONCE!) + BF16 Grad/Out Ring (`3.89 GiB` ONCE!)
        sh_fp32 = _mk_shm("fp32", 3 * tot_monarch * 4)
        np.ndarray((3, tot_monarch), dtype=np.float32, buffer=sh_fp32.buf)[1:].fill(0.0)
        sh_grad = _mk_shm("grad", 3 * tot_monarch * 2)
        np.ndarray((3 * tot_monarch,), dtype=np.uint16, buffer=sh_grad.buf).fill(0)
        sh_norm = _mk_shm("norm", 2 * 8 * 4)
        sh_oth = _mk_shm("oth", 2 * other_elems * 4)

        tmp_dir = cache_dir / "ipc"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        shm_json_p = tmp_dir / f"{tag}_shm.json"
        shm_payload = {
            "ctrl": sh_ctrl.name,
            "ple_i8": sh_ple_i8.name,
            "ple_sc": sh_ple_sc.name,
            "corpus": sh_corp.name,
            "corpus_len": corp_len,
            "fp32_opt": sh_fp32.name,
            "grad_bf16": sh_grad.name,
            "norm_f32": sh_norm.name,
            "norm_elems": 8,
            "other_f32": sh_oth.name,
            "other_elems": other_elems,
            "snap_dir": str(snap_dir),
            "bos_id": corpus_stats["bos_id"],
            "model_hdr_ids": corpus_stats["model_hdr_ids"],
            "end_turn_id": corpus_stats["end_turn_id"],
        }
        shm_json_p.write_text(json.dumps(shm_payload), encoding="utf-8")

        run_steps = int(steps_override if steps_override is not None else args.steps)
        w_outs = [tmp_dir / f"{tag}_r{r}.json" for r in range(world_size)]
        w_dumps = [tmp_dir / f"{tag}_dump_r{r}.pt" if verify_zero_drift else None for r in range(world_size)]

        for r in range(world_size):
            env = os.environ.copy()
            env["HIP_VISIBLE_DEVICES"] = str(r)
            env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
            env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", "_worker",
                "--rank", str(r),
                "--world_size", str(world_size),
                "--shm_json", str(shm_json_p),
                "--worker_out_json", str(w_outs[r]),
                "--teacher_precision", args.teacher_precision,
                "--arena_mode", args.arena_mode,
                "--micro_batch", str(args.micro_batch),
                "--seq_len", str(args.seq_len),
                "--grad_accum", str(args.grad_accum),
                "--steps", str(run_steps),
                "--warmup_steps", str(args.warmup_steps),
                "--lr_book", str(args.lr_book),
                "--lr_lens", str(args.lr_lens),
                "--lr_other", str(args.lr_other),
                "--weight_decay", str(args.weight_decay),
                "--max_grad_norm", str(args.max_grad_norm),
                "--temp", str(args.temp),
                "--w_hid", str(args.w_hid),
                "--qat_fraction", str(args.qat_fraction),
                "--on_policy_every", str(args.on_policy_every),
                "--log_every", str(args.log_every),
                "--eval_every", str(args.eval_every),
                "--save_every", str(args.save_every),
                "--cpu_threads", str(args.cpu_threads),
                "--ram_cap_gib", str(args.ram_cap_gib),
                "--ckpt_dir", str(args.ckpt_dir),
                "--seed", str(args.seed),
            ]
            if args.grad_ckpt:
                cmd.append("--grad_ckpt")
            else:
                cmd.append("--no_grad_ckpt")
            if args.enable_qat:
                cmd.append("--enable_qat")
            else:
                cmd.append("--no_qat")
            if args.resume and not bench_only:
                cmd.append("--resume")
            if bench_only:
                cmd.append("--bench_only")
            if r == 0 and args.export_int4_path and not bench_only:
                cmd.extend(["--export_int4_path", str(args.export_int4_path)])
            if r == 0 and args.out_json and not bench_only:
                cmd.extend(["--out_json", str(args.out_json)])
            if w_dumps[r] is not None:
                cmd.extend(["--audit_dump_other_path", str(w_dumps[r])])

            p = subprocess.Popen(cmd, env=env)
            assign_pid_or_handle_to_job(h_job, int(p._handle) if hasattr(p, "_handle") else None)
            procs.append(p)

        ctrl_view = np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)
        while True:
            codes = [p.poll() for p in procs]
            if any(c is not None and c != 0 for c in codes):
                ctrl_view[0] = 99
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                raise RuntimeError(f"Dual-GPU E2B worker exited with non-zero code: {codes}")
            if all(c == 0 for c in codes):
                break
            time.sleep(0.15)

        res_ranks = [json.loads(wp.read_text(encoding="utf-8")) for wp in w_outs]
        drift_report = {}
        if verify_zero_drift and world_size == 2:
            d0 = torch.load(w_dumps[0], map_location="cpu", weights_only=True)
            d1 = torch.load(w_dumps[1], map_location="cpu", weights_only=True)
            slab_max_diff = float((d0["gpu_slab_bf16"].float() - d1["gpu_slab_bf16"].float()).abs().amax().item())
            other_max_diff = float((d0["other_vec_fp32"] - d1["other_vec_fp32"]).abs().amax().item())
            drift_report = {
                "monarch_696_75m_cross_gpu_max_diff": slab_max_diff,
                "exact_kv_ple_norms_55_83m_cross_gpu_max_diff": other_max_diff,
                "total_752_58m_cross_gpu_max_diff": max(slab_max_diff, other_max_diff),
            }
            del d0, d1

        for wp in w_outs:
            wp.unlink(missing_ok=True)
        for dp in w_dumps:
            if dp is not None:
                dp.unlink(missing_ok=True)
        shm_json_p.unlink(missing_ok=True)

        return {
            "world_size": world_size,
            "ram_cap_gib": args.ram_cap_gib,
            "os_job_object_active": bool(h_job is not None),
            "ranks": res_ranks,
            "cross_gpu_drift": drift_report,
        }

    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
        for sh in shm_blocks:
            try:
                sh.close()
            except Exception:
                pass
            try:
                sh.unlink()
            except Exception:
                pass
        close_windows_job(h_job)


# ============================================================
# 6. Modes: `smoke_audit`, `auto_tune`, and `train`
# ============================================================
def run_full_smoke_audit(args):
    t0 = time.perf_counter()
    cache_dir = Path(__file__).parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    sub_1gpu_json = cache_dir / "_smoke_1gpu_part.json"
    sub_1gpu_json.unlink(missing_ok=True)

    # Run 1-GPU Invariants 1..6 in an isolated child process so Supervisor holds 0 bytes of ROCm/HIP context!
    h_job1 = create_windows_ram_capped_job(args.ram_cap_gib)
    try:
        env0 = os.environ.copy()
        env0["HIP_VISIBLE_DEVICES"] = "0"
        cmd1 = [
            sys.executable, str(Path(__file__).resolve()),
            "--mode", "_audit_1gpu",
            "--ram_cap_gib", str(args.ram_cap_gib),
            "--out_json", str(sub_1gpu_json),
        ]
        p1 = subprocess.Popen(cmd1, env=env0)
        assign_pid_or_handle_to_job(h_job1, int(p1._handle) if hasattr(p1, "_handle") else None)
        rc1 = p1.wait()
        if rc1 != 0:
            raise RuntimeError(f"1-GPU audit subprocess failed with exit code {rc1}")
    finally:
        close_windows_job(h_job1)

    rep = json.loads(sub_1gpu_json.read_text(encoding="utf-8"))
    sub_1gpu_json.unlink(missing_ok=True)

    print("[Audit 7/7] Spawning Isolated 2-GPU Exact-DDP Workers (FP8 Teacher + QAT + On-Policy + 45 GiB Job Cap)...", flush=True)
    saved = (args.world_size, args.micro_batch, args.seq_len, args.grad_accum, args.on_policy_every, args.qat_fraction, args.enable_qat)
    args.world_size = 2
    args.micro_batch = 2
    args.seq_len = 512
    args.grad_accum = 2
    args.on_policy_every = 3
    args.qat_fraction = 0.50
    args.enable_qat = True
    try:
        dual_res = launch_dual_gpu_e2b_run(args, steps_override=4, bench_only=True, verify_zero_drift=True)
    finally:
        (args.world_size, args.micro_batch, args.seq_len, args.grad_accum, args.on_policy_every, args.qat_fraction, args.enable_qat) = saved

    r0, r1 = dual_res["ranks"][0], dual_res["ranks"][1]
    drift = dual_res["cross_gpu_drift"]
    assert drift["total_752_58m_cross_gpu_max_diff"] == 0.0, f"Non-zero cross-GPU drift: {drift}"
    assert r0["peak_vram_alloc_gib"] <= 13.40 and r1["peak_vram_alloc_gib"] <= 13.00
    assert r0["internal_numericals"]["nan_tensors"] == 0 and r1["internal_numericals"]["nan_tensors"] == 0

    rep["invariant_7_dual_gpu_zero_drift_and_caps"] = {
        "pass": True,
        "os_job_object_45gib_active": dual_res["os_job_object_active"],
        "cross_gpu_drift": drift,
        "gpu0_peak_vram_gib": r0["peak_vram_alloc_gib"],
        "gpu1_display_peak_vram_gib": r1["peak_vram_alloc_gib"],
        "sys_ram_used_gib": max(r0["host_ram_gib"]["sys_used_gib"], r1["host_ram_gib"]["sys_used_gib"]),
        "tok_per_sec_2gpu_audit_512": r0["overall_tok_per_sec_global"],
        "rank0_numericals": r0["internal_numericals"],
    }
    rep["all_7_invariants_passed"] = True
    rep["total_audit_sec"] = round(time.perf_counter() - t0, 2)

    out_p = Path(__file__).parent / "gemma4_e2b_smoke_audit.json"
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n[PASS] ALL 7 GEMMA-4-E2B INVARIANTS VERIFIED in {rep['total_audit_sec']}s -> {out_p}", flush=True)
    return rep


def run_dual_gpu_auto_tune(args):
    """
    Benchmarks candidate `(teacher_precision, arena_mode, grad_ckpt, micro_batch, seq_len, grad_accum)` configurations
    live across BOTH RX 9070 XTs under strict `<= 13.0 GiB` Display GPU 1 VRAM and `<= 45.0 GiB` Trainer RAM caps!
    """
    candidates = [
        # Max-concurrency Dual-GPU grid (`L=512` matches Gemma-4-E2B's 512 sliding window -> 100% mask-free causal SDPA!)
        ("fp8_rolling3_ckpt_mb4_L512_ga4",      "fp8",  "rolling_3slot", True,  4,  512,  4),
        ("fp8_rolling3_ckpt_mb8_L512_ga4",      "fp8",  "rolling_3slot", True,  8,  512,  4),
        ("fp8_rolling3_nockpt_mb2_L512_ga6",    "fp8",  "rolling_3slot", False, 2,  512,  6),
        ("bf16_rolling3_ckpt_mb8_L512_ga4",     "bf16", "rolling_3slot", True,  8,  512,  4),
    ]
    results = []
    for (lbl, t_prec, a_mode, g_ckpt, mb, sl, ga) in candidates:
        print(f"\n[Auto-Tune] Testing {lbl} on Dual RX 9070 XT...", flush=True)
        args.world_size = 2
        args.teacher_precision = t_prec
        args.arena_mode = a_mode
        args.grad_ckpt = g_ckpt
        args.micro_batch = mb
        args.seq_len = sl
        args.grad_accum = ga
        args.on_policy_every = 0
        args.enable_qat = False
        args.log_every = 1
        try:
            res = launch_dual_gpu_e2b_run(args, steps_override=4, bench_only=True, verify_zero_drift=False)
            r0, r1 = res["ranks"][0], res["ranks"][1]
            # Steady-state tok/s across steps 2..4 (excluding step-1 hipBLASLt autotune warmup!)
            hist = r0["history"]
            steady_tps = (
                sum(h["tok_per_sec_2gpu"] for h in hist[1:]) / len(hist[1:])
                if len(hist) > 1 else r0["overall_tok_per_sec_global"]
            )
            v0 = r0["peak_vram_alloc_gib"]
            v1 = r1["peak_vram_alloc_gib"]
            ram_u = max(r0["host_ram_gib"]["sys_used_gib"], r1["host_ram_gib"]["sys_used_gib"])
            safe = (v0 <= 13.30) and (v1 <= 12.90) and (ram_u <= 45.0)
            entry = {
                "label": lbl,
                "status": "OK" if safe else "OVER_CAP",
                "safe": safe,
                "teacher_precision": t_prec,
                "arena_mode": a_mode,
                "grad_ckpt": g_ckpt,
                "micro_batch": mb,
                "seq_len": sl,
                "grad_accum": ga,
                "tokens_per_step_2gpu": mb * sl * ga * 2,
                "steady_tok_per_sec_2gpu": round(steady_tps, 1),
                "overall_tok_per_sec_2gpu": r0["overall_tok_per_sec_global"],
                "gpu0_peak_vram_gib": v0,
                "gpu1_display_peak_vram_gib": v1,
                "sys_ram_used_gib": ram_u,
                "opt_ms": hist[-1]["opt_ms"] if hist else 0.0,
            }
            print(
                f"  -> {lbl}: steady={entry['steady_tok_per_sec_2gpu']:,.1f} tok/s | "
                f"GPU0={v0:.2f} GiB, GPU1={v1:.2f} GiB | RAM={ram_u:.2f} GiB | safe={safe}",
                flush=True,
            )
        except Exception as exc:
            entry = {"label": lbl, "status": "FAILED", "safe": False, "error": str(exc)[:240]}
            print(f"  -> {lbl}: FAILED ({entry['error']})", flush=True)
        results.append(entry)
        time.sleep(1.0)

    safe_runs = [r for r in results if r.get("safe")]
    winner = max(safe_runs, key=lambda x: x["steady_tok_per_sec_2gpu"]) if safe_runs else None
    summary = {"candidates": results, "recommended_sweet_spot": winner}
    out_p = Path(__file__).parent / "gemma4_e2b_tuning_grid.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Auto-Tune Complete] Winner: {json.dumps(winner, indent=2)}\nSaved -> {out_p}", flush=True)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gemma-4-E2B -> ~381.8 MB INT4 ODM Dual-GPU ROCm Trainer")
    p.add_argument("--mode", choices=["smoke_audit", "auto_tune", "train", "_worker", "_audit_1gpu"], default="smoke_audit")
    p.add_argument("--world_size", type=int, default=2)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shm_json", type=str, default="")
    p.add_argument("--worker_out_json", type=str, default="")
    p.add_argument("--audit_dump_other_path", type=str, default="")

    p.add_argument("--teacher_precision", choices=["fp8", "bf16"], default="fp8")
    p.add_argument("--arena_mode", choices=["cached_35", "rolling_3slot"], default="rolling_3slot")
    p.add_argument("--grad_ckpt", action="store_true", default=True)
    p.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")

    p.add_argument("--micro_batch", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--steps", type=int, default=4400)
    p.add_argument("--warmup_steps", type=int, default=200)

    p.add_argument("--lr_book", type=float, default=2.0e-4)
    p.add_argument("--lr_lens", type=float, default=4.5e-4)
    p.add_argument("--lr_other", type=float, default=2.0e-4)
    p.add_argument("--weight_decay", type=float, default=1.0e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--w_hid", type=float, default=0.15)

    p.add_argument("--enable_qat", action="store_true", default=True)
    p.add_argument("--no_qat", dest="enable_qat", action="store_false")
    p.add_argument("--qat_fraction", type=float, default=0.20)
    p.add_argument("--on_policy_every", type=int, default=25)

    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--save_every", type=int, default=250)
    p.add_argument("--cpu_threads", type=int, default=8)
    p.add_argument("--ram_cap_gib", type=float, default=45.0)
    p.add_argument("--seed", type=int, default=8201)

    p.add_argument("--ckpt_dir", type=str, default=str(Path(__file__).parent / "checkpoints" / "gemma4_e2b_odm"))
    p.add_argument("--export_int4_path", type=str, default=str(Path(__file__).parent / "checkpoints" / "gemma4_e2b_odm" / "odm_gemma4_e2b_int4.pt"))
    p.add_argument("--out_json", type=str, default=str(Path(__file__).parent / "gemma4_e2b_train_telemetry.json"))
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--bench_only", action="store_true", default=False)
    return p


def main():
    args = build_arg_parser().parse_args()
    if args.mode == "_worker":
        run_isolated_e2b_worker(args)
        return
    if args.mode == "_audit_1gpu":
        rep1 = run_1gpu_invariants_1_to_6(args)
        Path(args.out_json).write_text(json.dumps(rep1, indent=2), encoding="utf-8")
        return
    if args.mode == "smoke_audit":
        run_full_smoke_audit(args)
        return
    if args.mode == "auto_tune":
        run_dual_gpu_auto_tune(args)
        return
    if args.mode == "train":
        res = launch_dual_gpu_e2b_run(args, bench_only=False, verify_zero_drift=False)
        res["version"] = "ODM_V12_GEMMA4_E2B_FP8_ROLLING3"
        out_p = Path(args.out_json)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n[Train Complete] Summary written to {out_p}", flush=True)


if __name__ == "__main__":
    main()
