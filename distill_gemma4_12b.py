"""
Gemma-4-12B -> 620.4 MB INT4 ODM V9.1 (33.5x Smaller!) + 0-VRAM System-RAM DeepSeek/PLE Engram
===============================================================================================
Dual RX 9070 XT (16 GB x 2, Windows ROCm 10.0, RDNA4 `gfx1201`) **2-GPU Whole-Layer Split Stack**:
  - **Stage 0 (`GPU 0`, `HIP_VISIBLE_DEVICES=0`):** Whole **Layers `0..23`** (`24` intact layers of QAT Teacher
    + `Books 0..1` & `Lenses/SVD 0..23` of ODM V9.1 Student + PLE Gates `[2, 14]` + Quartiles `[11, 23]`) -> `~7.6 GiB` VRAM!
  - **Stage 1 (`GPU 1`, `HIP_VISIBLE_DEVICES=1`):** Whole **Layers `24..47`** (`24` intact layers of QAT Teacher
    + `Books 2..3` & `Lenses/SVD 24..47` of ODM V9.1 Student + PLE Gates `[26, 38]` + Quartiles `[35, 47]`
    + Softcap-30 `262k`-vocab Union-KL) -> `~7.8 GiB` VRAM (`> 5 GiB` below Display-Card `13.1 GiB` WDDM cap)!
  - **True 1F1B Dual-GPU Pipeline Overlap (`grad_accum >= 2`, `0` P2P, Windows `KILL_ON_JOB_CLOSE` Job Object):**
    Synchronizes `[B, L, 3840]` BF16 boundary activations (`h_23`) & gradients (`d_h_23`) over a `180 MB` double-buffered
    `multiprocessing.shared_memory` ring (`< 2 ms`), keeps 100% of layer backward gradients on-GPU in `gpu_grad_slab`
    (`0` per-layer PCIe D2H stalls!), and merges Stage 0 + Stage 1 into ONE unified **`620.42 MB` Group-64 `INT4` Brain**!

Modes:
  1. `--mode smoke_audit` : Full 7-Invariant Mathematical, Numerical & Memory Audit (including live 2-GPU 1F1B Smoke + `1.29B` scan) -> `gemma4_12b_smoke_audit.json`
  2. `--mode tune_vram`   : Live 2-GPU Whole-Layer Split VRAM / System-RAM / Batch / Thread Tuner under `13.1 GiB` Display Cap -> `gemma4_12b_tuning_grid.json`
  3. `--mode train`       : Live 2-GPU Whole-Layer Split 1F1B Distillation + Group-64 `INT4` QAT + Post-Run `1.29B` Internal Audit -> `gemma4_12b_result_<tag>.json`
"""
import os
import gc
import sys
import json
import math
import time
import queue
import ctypes
import argparse
import threading
import subprocess
from pathlib import Path
from multiprocessing import shared_memory

os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
os.environ.setdefault("ROCM_SDK_TARGET_FAMILY", "gfx120X-all")
os.environ.setdefault("ROCM_BOOTSTRAP_DISABLE_DETECTION", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.85,max_split_size_mb:128")

import psutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from pilot_v7_fused_dual import (
    create_kill_on_close_job,
    assign_proc_to_job,
    close_job_object,
)
from gemma4_12b_data_prep import (
    GEMMA4_QAT_REPO,
    get_hf_token,
    build_or_load_gemma4_canonical_map,
    build_or_load_gemma4_12domain_corpus,
)
from odm_v9_1_deepseek_engram import (
    DeepSeekSystemRamEngram,
    attach_deepseek_engram_prehook,
)
from odm_gemma4_12b_v9_1 import (
    SLIDING_LAYERS_40,
    FULL_LAYERS_8,
    resolve_local_gemma4_snapshot,
    load_gemma4_12b_qat_teacher_rocm,
    make_gemma4_12b_v9_1_specs,
    compute_gemma4_odm_total_elems,
    Gemma4RollingMonarchEngine,
    build_gemma4_rolling_student,
    run_gemma4_stage_forward,
    export_bitpacked_gemma4_v9_1_b4_l4,
    export_stage_fp32_shard,
    merge_two_stages_and_export_b4_l4,
    load_bitpacked_gemma4_v9_1_b4_l4,
    collect_gemma4_internal_numerical_telemetry,
)


QUARTILE_ANCHORS_48 = (11, 23, 35, 47)
STAGE0_QUARTILES = (11, 23)
STAGE1_QUARTILES = (35, 47)
ENGRAM_INJECT_48 = frozenset({2, 14, 26, 38})
PIPE_SLOTS = 8
MAX_PIPE_TOKS = 4096
HIDDEN_DIM = 3840


def _unwrap_hid(x):
    return x[0] if isinstance(x, tuple) else x


def get_host_ram_stats_gib() -> dict:
    vm = psutil.virtual_memory()
    proc = psutil.Process(os.getpid())
    return {
        "proc_rss_gib": round(proc.memory_info().rss / (1024 ** 3), 2),
        "sys_used_gib": round((vm.total - vm.available) / (1024 ** 3), 2),
        "sys_avail_gib": round(vm.available / (1024 ** 3), 2),
        "sys_total_gib": round(vm.total / (1024 ** 3), 2),
    }


def apply_gemma4_softcap(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    return torch.tanh(logits / cap) * cap


def set_gemma4_ckpt(student: nn.Module, flag: bool):
    for lyr in student.model.layers:
        if hasattr(lyr, "ckpt_active"):
            lyr.ckpt_active = flag


def extract_doc_spans_without_bos(flat_ids: torch.Tensor, bos_id: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = flat_ids.numpy() if isinstance(flat_ids, torch.Tensor) else np.asarray(flat_ids, dtype=np.int32)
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
    """Packs clean `<bos>`-at-index-0 multi-turn windows (`[batch_size, seq_len]`, `torch.long`) with ZERO interior `<bos>` tokens!"""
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


class BosAlignedPinnedStreamer:
    """Background pinned-RAM -> GPU batch streamer where EVERY `[batch_size, seq_len]` row starts with `<bos>` (`2`) at index `0`."""
    def __init__(self, flat_ids: torch.Tensor, batch_size: int, seq_len: int,
                 device: str = "cuda", seed: int = 8101, bos_id: int = 2, prefetch: int = 6):
        self.arr, self.starts, self.ends = extract_doc_spans_without_bos(flat_ids, bos_id=bos_id)
        self.n_docs = int(self.starts.size)
        assert self.n_docs > 0
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.seed = seed
        self.bos_id = bos_id
        self._q = queue.Queue(maxsize=prefetch)
        self._stop = False
        self._h2d_stream = torch.cuda.Stream()
        self._dev_idx = torch.cuda.current_device()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def _pack_one_row(self, rng: np.random.Generator, out_row: np.ndarray):
        out_row[0] = self.bos_id
        fill = 1
        while fill < self.seq_len:
            idx = int(rng.integers(0, self.n_docs))
            s = int(self.starts[idx])
            e = int(self.ends[idx])
            dlen = e - s
            rem = self.seq_len - fill
            take = min(rem, dlen)
            out_row[fill:fill + take] = self.arr[s:s + take]
            fill += take

    def _loop(self):
        torch.cuda.set_device(self._dev_idx)
        rng = np.random.default_rng(self.seed)
        np_buf = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        while not self._stop:
            for b in range(self.batch_size):
                self._pack_one_row(rng, np_buf[b])
            pin_t = torch.from_numpy(np_buf.copy()).pin_memory()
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

    def close(self):
        self._stop = True
        try:
            while not self._q.empty():
                self._q.get_nowait()
        except Exception:
            pass


# ============================================================
# 1. Exact Softcap-30 Chunked 262k Evaluation & Zero-w_cand Union-KL Loss
# ============================================================
@torch.no_grad()
def eval_hidden_last_chunked_nll(lm_head: nn.Module, h_last: torch.Tensor, ids: torch.Tensor,
                                 chunk_toks: int = 128, softcap: float = 30.0) -> tuple[float, int]:
    sh_h = h_last[:, :-1, :].reshape(-1, h_last.size(-1))
    sh_y = ids[:, 1:].reshape(-1)
    n_t = sh_y.numel()
    tot_nll = 0.0
    for c0 in range(0, n_t, chunk_toks):
        c1 = min(n_t, c0 + chunk_toks)
        logits = apply_gemma4_softcap(lm_head(sh_h[c0:c1]).float(), softcap)
        tot_nll += float(F.cross_entropy(logits, sh_y[c0:c1], reduction="sum").item())
        del logits
    return tot_nll, n_t


@torch.no_grad()
def eval_gemma4_chunked_ppl(model: nn.Module, batches: list[torch.Tensor],
                            device: str = "cuda", chunk_toks: int = 128, softcap: float = 30.0) -> float:
    was_train = model.training
    model.eval()
    tot_nll = 0.0
    tot_tok = 0
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for ids_cpu in batches:
            ids = ids_cpu.to(dtype=torch.long, device=device)
            h_last = model.model(input_ids=ids, use_cache=False).last_hidden_state
            nll, nt = eval_hidden_last_chunked_nll(model.lm_head, h_last, ids, chunk_toks=chunk_toks, softcap=softcap)
            tot_nll += nll
            tot_tok += nt
            del h_last
    if was_train:
        model.train()
    return math.exp(min(tot_nll / max(1, tot_tok), 25.0))


class _CandidateLogitsFn(torch.autograd.Function):
    """Saves ONLY `c_idx` (`256 KB` int64) instead of `w_cand` (`240 MiB`/chunk = `0.94-3.75 GiB` saved VRAM!)."""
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


def compute_gemma4_hybrid_union_kl_loss(sh_last: torch.Tensor, th_last: torch.Tensor,
                                        shared_lm_head: nn.Module, w_rev: float = 0.10,
                                        beta_rev: float = 0.20, temp: float = 2.0,
                                        chunk_toks: int = 256, softcap: float = 30.0):
    B_c, L_c, H = sh_last.shape
    N_tot = B_c * L_c
    sh_flat = sh_last.reshape(N_tot, H)
    th_flat = th_last.reshape(N_tot, H)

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
    for c0 in range(0, N_tot, chunk_toks):
        c1 = min(N_tot, c0 + chunk_toks)
        c_idx = cand_idx[c0:c1]
        dup_m = full_dup_mask[c0:c1]

        with torch.no_grad():
            w_cand = shared_lm_head.gather_rows_bf16(c_idx)
            tl_pre = torch.bmm(w_cand, th_flat[c0:c1].to(w_cand.dtype).unsqueeze(-1)).squeeze(-1).float()
            del w_cand
            tl_raw = apply_gemma4_softcap(tl_pre, softcap) / temp
            t_fill = tl_raw.amin(dim=-1, keepdim=True) - 100.0
            tl_cand = torch.where(dup_m, t_fill, tl_raw)
            log_p = F.log_softmax(tl_cand, dim=-1)
            p = log_p.exp()

        sl_pre = _CandidateLogitsFn.apply(sh_flat[c0:c1], c_idx, shared_lm_head)
        sl_cand = apply_gemma4_softcap(sl_pre, softcap)

        with torch.no_grad():
            s_on_t64 = sl_cand[:, :64].detach()
            in_t64 = (s_on_t64 - s_lse_t1[c0:c1]).exp().sum(dim=-1).clamp(0.0, 1.0)
            halluc_masses.append((1.0 - in_t64).sum())

        sl_raw = sl_cand / temp
        s_fill = sl_raw.detach().amin(dim=-1, keepdim=True) - 100.0
        sl_f = torch.where(dup_m, s_fill, sl_raw)
        log_q = F.log_softmax(sl_f, dim=-1)
        q = log_q.exp()
        valid = (~dup_m).float()

        fkl_chunk = ((p * (log_p - log_q) * valid).sum(dim=-1) * t_sq).sum() / N_tot
        log_m = torch.logaddexp(log_p + log_beta, log_q + log_1m_beta)
        kl_p_m = (p * (log_p - log_m) * valid).sum(dim=-1)
        kl_q_m = (q * (log_q - log_m) * valid).sum(dim=-1)
        rjsd_chunk = (((b_eff * kl_p_m + (1.0 - b_eff) * kl_q_m) * rjsd_norm)).sum() / N_tot

        loss_parts.append((1.0 - w_r) * fkl_chunk + w_r * rjsd_chunk)
        fkl_parts.append(fkl_chunk.detach())
        rjsd_parts.append(rjsd_chunk.detach())

    return (
        sum(loss_parts),
        float(sum(fkl_parts).item()),
        float(sum(rjsd_parts).item()),
        float((sum(halluc_masses) / N_tot * 100.0).item()),
    )


def compute_stage_quartile_loss(s_quartiles: dict, t_quartiles: dict, anchors: tuple[int, ...]):
    """Bounded Per-Token RMS-Normalized Cosine + Smooth-L1 (Huber) alignment across stage anchors."""
    losses = []
    cos_dict = {}
    for l in anchors:
        sh = s_quartiles[l].float()
        th = t_quartiles[l].detach().float()
        s_rms = sh.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        t_rms = th.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        sn = sh / s_rms
        tn = th / t_rms
        cos_val = (sn * tn).mean(dim=-1).mean()
        cos_dict[f"L{l}"] = round(float(cos_val.detach().item()), 4)
        huber = F.smooth_l1_loss(sn, tn, beta=0.5)
        losses.append((1.0 - cos_val) + 0.5 * huber)
    return sum(losses) / len(losses), cos_dict


def compute_anchor_loss_and_grad(s_h_det: torch.Tensor, t_h_det: torch.Tensor,
                                 scale: float) -> tuple[float, float, torch.Tensor]:
    """
    Computes exact per-anchor RMS-normalized Cosine + Smooth-L1 loss and its input gradient `[B, L, H]`
    immediately at Layer `l` (`0` retained cross-layer autograd graph!).
    """
    with torch.enable_grad():
        sh_leaf = s_h_det.detach().requires_grad_(True)
        sh = sh_leaf.float()
        th = t_h_det.detach().float()
        s_rms = sh.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        t_rms = th.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        sn = sh / s_rms
        tn = th / t_rms
        cos_val = (sn * tn).mean(dim=-1).mean()
        huber = F.smooth_l1_loss(sn, tn, beta=0.5)
        raw_l = (1.0 - cos_val) + 0.5 * huber
        (raw_l * scale).backward()
    return float(raw_l.detach().item()), round(float(cos_val.detach().item()), 4), sh_leaf.grad.detach().to(s_h_det.dtype)


def capture_teacher_stage(teacher: nn.Module, l_start: int, l_end: int, anchors: tuple[int, ...],
                          input_ids: torch.Tensor | None = None, hidden_in: torch.Tensor | None = None,
                          apply_final_norm: bool = False) -> tuple[torch.Tensor, dict]:
    t_quarts = {}
    hooks = []
    for l in anchors:
        def _mk(l_idx):
            def _fn(mod, inp, out):
                t_quarts[l_idx] = _unwrap_hid(out).detach()
            return _fn
        hooks.append(teacher.model.layers[l].register_forward_hook(_mk(l)))
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_out = run_gemma4_stage_forward(
                teacher, l_start, l_end, input_ids=input_ids, hidden_in=hidden_in, apply_final_norm=apply_final_norm,
            ).detach()
    finally:
        for h in hooks:
            h.remove()
    return h_out, t_quarts


def capture_teacher_stage_wave(teacher: nn.Module, l_start: int, l_end: int, anchors: tuple[int, ...],
                               inputs_list: list[torch.Tensor], apply_final_norm: bool = False) -> tuple[list[torch.Tensor], list[dict]]:
    """
    Batches `K` microbatches along `B` so each Teacher layer unpacks Group-32 INT4 -> BF16 **ONCE** (`-50%..-75%` unpack cost)
    and executes **1 fat WMMA GEMM** instead of `K` smaller GEMMs!
    """
    K = len(inputs_list)
    if K == 1:
        if l_start == 0:
            ho, tq = capture_teacher_stage(teacher, l_start, l_end, anchors, input_ids=inputs_list[0], apply_final_norm=apply_final_norm)
        else:
            ho, tq = capture_teacher_stage(teacher, l_start, l_end, anchors, hidden_in=inputs_list[0], apply_final_norm=apply_final_norm)
        return [ho], [tq]

    cat_in = torch.cat(inputs_list, dim=0)
    if l_start == 0:
        ho_cat, tq_cat = capture_teacher_stage(teacher, l_start, l_end, anchors, input_ids=cat_in, apply_final_norm=apply_final_norm)
    else:
        ho_cat, tq_cat = capture_teacher_stage(teacher, l_start, l_end, anchors, hidden_in=cat_in, apply_final_norm=apply_final_norm)
    del cat_in

    ho_chunks = [c.contiguous() for c in ho_cat.chunk(K, dim=0)]
    del ho_cat
    tq_chunks = [{} for _ in range(K)]
    for a in anchors:
        ach = tq_cat[a].chunk(K, dim=0)
        for m in range(K):
            tq_chunks[m][a] = ach[m]
    del tq_cat
    return ho_chunks, tq_chunks


def run_student_stage_wave_fwd(student: nn.Module, engine: Gemma4RollingMonarchEngine,
                               engram: DeepSeekSystemRamEngram, eng_buf_ref: list,
                               l_start: int, l_end: int, anchors: tuple[int, ...],
                               ids_list: list[torch.Tensor], t_q_list: list[dict], ga_total: int,
                               hidden_in_list: list[torch.Tensor] | None = None):
    """
    Layer-Outer, `K`-Microbatch-Inner Student Forward Wave:
      - Calls `engine.construct_single_layer(l)` **ONCE** per layer across all `K` microbatches (`2x-4x` fewer constructs!).
      - Keeps only compact detached BF16 layer inputs `h_saved[idx_l][m]` (`15 MB`/layer on GPU, `0` CPU activation offload)
        and computes per-anchor quartile gradients immediately (`0` cross-layer autograd graph!).
      - Leaves `W_arena` holding top layer `l_end - 1` ready for `0.00 ms` V7 turnaround reuse in backward!
    """
    K = len(ids_list)
    n_layers_st = l_end - l_start
    e_leaves, e_ctxs = [], []
    for m in range(K):
        el = engram.fetch_batch_embeddings(ids_list[m], need_grad=True)
        e_leaves.append(el)
        e_ctxs.append(engram._active_ctx)
        engram._active_ctx = None

    tm = student.model
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if l_start == 0:
            h_cur = [tm.embed_tokens(ids_list[m]).detach().to(torch.bfloat16) for m in range(K)]
        else:
            assert hidden_in_list is not None
            h_cur = [hidden_in_list[m].detach().to(torch.bfloat16) for m in range(K)]

        seq_len = h_cur[0].size(1)
        position_ids = torch.arange(seq_len, device=h_cur[0].device).unsqueeze(0)
        layer_types = tm.config.layer_types
        pos_embs = {lt: tm.rotary_emb(h_cur[0], position_ids, lt) for lt in tm.unique_layer_types}

    h_saved = [[None] * K for _ in range(n_layers_st)]
    q_grads = {a: [None] * K for a in anchors}
    anchor_scale = 1.0 / float(len(anchors) * ga_total)
    hid_loss_sum = 0.0
    qcos_last = {}

    engine.manual_layer_mode = True
    try:
        for idx_l, l in enumerate(range(l_start, l_end)):
            engine.construct_single_layer(l)
            pe = pos_embs[layer_types[l]]
            lyr = tm.layers[l]
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for m in range(K):
                    h_saved[idx_l][m] = h_cur[m]
                    eng_buf_ref[0] = e_leaves[m]
                    out_m = _unwrap_hid(
                        lyr(
                            h_cur[m],
                            shared_kv_states=None,
                            position_embeddings=pe,
                            attention_mask=None,
                            position_ids=position_ids,
                            past_key_values=None,
                        )
                    )
                    h_cur[m] = out_m.detach().to(torch.bfloat16)

            if l in anchors:
                for m in range(K):
                    raw_a, cos_a, g_a = compute_anchor_loss_and_grad(h_cur[m], t_q_list[m][l], scale=anchor_scale)
                    q_grads[l][m] = g_a
                    t_q_list[m][l] = None
                    hid_loss_sum += raw_a * anchor_scale
                    qcos_last[f"L{l}"] = cos_a
    finally:
        engine.manual_layer_mode = False
        eng_buf_ref[0] = None

    return (h_cur, h_saved, q_grads, e_leaves, e_ctxs, pos_embs, position_ids, hid_loss_sum, qcos_last)


def run_student_stage_wave_bwd(student: nn.Module, engine: Gemma4RollingMonarchEngine,
                               engram: DeepSeekSystemRamEngram, eng_buf_ref: list,
                               l_start: int, l_end: int, grad_h_list: list[torch.Tensor],
                               h_saved: list, q_grads: dict, e_leaves: list, e_ctxs: list,
                               pos_embs: dict, position_ids: torch.Tensor, engram_ga_list: list) -> list[torch.Tensor]:
    """
    Layer-Outer, `K`-Microbatch-Inner Student Backward Wave:
      - Reuses top layer `l_end - 1` directly if still open in `W_arena` (`0.00 ms` V7 turnaround trick!).
      - Accumulates `dW^{(0)} + ... + dW^{(K-1)}` directly into `G_arena` in hardware WMMA (`addmm_ beta=1.0`),
        then runs `engine.finish_single_layer_backward(l, None)` **ONCE** per layer (`2x-4x` fewer Monarch lens backwards!).
    """
    K = len(grad_h_list)
    tm = student.model
    layer_types = tm.config.layer_types

    engine.manual_layer_mode = True
    try:
        for idx_l in range(l_end - l_start - 1, -1, -1):
            l = l_start + idx_l
            if engine.active_arena_layer != l:
                engine.construct_single_layer(l)
            pe = pos_embs[layer_types[l]]
            lyr = tm.layers[l]

            for m in range(K):
                if l in q_grads and q_grads[l][m] is not None:
                    grad_h_list[m].add_(q_grads[l][m])
                    q_grads[l][m] = None

                engine.g_arena_accum = (m > 0)
                h_in = h_saved[idx_l][m].detach().requires_grad_(True)
                h_saved[idx_l][m] = None
                eng_buf_ref[0] = e_leaves[m]

                with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out_m = _unwrap_hid(
                        lyr(
                            h_in,
                            shared_kv_states=None,
                            position_embeddings=pe,
                            attention_mask=None,
                            position_ids=position_ids,
                            past_key_values=None,
                        )
                    )
                torch.autograd.backward(out_m, grad_h_list[m].to(out_m.dtype))
                grad_h_list[m] = h_in.grad.detach().to(torch.bfloat16)
                del out_m, h_in

            engine.g_arena_accum = False
            engine.finish_single_layer_backward(l, None)
    finally:
        engine.manual_layer_mode = False
        engine.g_arena_accum = False
        eng_buf_ref[0] = None

    for m in range(K):
        if e_ctxs[m] is not None:
            engram._active_ctx = e_ctxs[m]
            eg = engram.collect_active_unique_grad()
            engram._active_ctx = None
            if eg is not None:
                engram_ga_list.append((e_ctxs[m][0], eg.cpu()))
    return grad_h_list


# ============================================================
# 2. Dual-GPU Whole-Layer Split (`GPU 0: L0..23`, `GPU 1: L24..47`) 8-Slot Wave-1F1B Pipeline Engine
# ============================================================
class DualGpuStagePipeViews:
    """
    Zero-P2P Multi-Slot CPU `shared_memory` Activation & Gradient Ring (`PIPE_SLOTS = 8` slots x `4,096` max tokens):
      - `ctrl` (`int64[256]`):
          `ctrl[0]`: abort flag (`!= 0` -> peer error)
          `ctrl[6 + r]`: global grad-norm barrier (`Stage 0 <-> Stage 1`)
          `ctrl[8 + r]`: general stage barrier (`eval`, `export`, `reload`)
          `ctrl[10 + s]`: slot `s in 0..7` Forward-Ready sequence tag (`Stage 0 -> Stage 1`)
          `ctrl[18 + s]`: slot `s in 0..7` Backward-Ready sequence tag (`Stage 1 -> Stage 0`)
          `ctrl[30..32]`: reserved for `DeepSeekSystemRamEngram.step_sparse_ram_adamw`
      - `stats` (`float64[256]`): exact global grad-norm squares, losses, cosines, VRAM, timings
    """
    @staticmethod
    def pipe_nbytes(max_toks: int = MAX_PIPE_TOKS, hid: int = HIDDEN_DIM) -> int:
        meta_b = PIPE_SLOTS * 4 * 8
        ids_b = PIPE_SLOTS * max_toks * 4
        act_b = 3 * PIPE_SLOTS * max_toks * hid * 2
        return meta_b + ids_b + act_b + 256

    def __init__(self, shm_names: dict):
        self.sh_ctrl = shared_memory.SharedMemory(name=shm_names["ctrl"], create=False)
        self.sh_stats = shared_memory.SharedMemory(name=shm_names["stats"], create=False)
        self.sh_pipe = shared_memory.SharedMemory(name=shm_names["pipe"], create=False)

        self.ctrl = np.ndarray((256,), dtype=np.int64, buffer=self.sh_ctrl.buf)
        self.stats = np.ndarray((256,), dtype=np.float64, buffer=self.sh_stats.buf)

        buf = self.sh_pipe.buf
        off = 0
        self.slot_shape = np.ndarray((PIPE_SLOTS, 4), dtype=np.int64, buffer=buf, offset=off); off += PIPE_SLOTS * 4 * 8
        ids_np = np.ndarray((PIPE_SLOTS, MAX_PIPE_TOKS), dtype=np.int32, buffer=buf, offset=off); off += PIPE_SLOTS * MAX_PIPE_TOKS * 4
        th_u16 = np.ndarray((PIPE_SLOTS, MAX_PIPE_TOKS, HIDDEN_DIM), dtype=np.uint16, buffer=buf, offset=off); off += PIPE_SLOTS * MAX_PIPE_TOKS * HIDDEN_DIM * 2
        sh_u16 = np.ndarray((PIPE_SLOTS, MAX_PIPE_TOKS, HIDDEN_DIM), dtype=np.uint16, buffer=buf, offset=off); off += PIPE_SLOTS * MAX_PIPE_TOKS * HIDDEN_DIM * 2
        gh_u16 = np.ndarray((PIPE_SLOTS, MAX_PIPE_TOKS, HIDDEN_DIM), dtype=np.uint16, buffer=buf, offset=off)

        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass
        self.ids_t = torch.from_numpy(ids_np)
        self.th23_t = torch.from_numpy(th_u16).view(torch.bfloat16)
        self.sh23_t = torch.from_numpy(sh_u16).view(torch.bfloat16)
        self.gsh23_t = torch.from_numpy(gh_u16).view(torch.bfloat16)
        # Pinned PCIe DMA staging buffers (`14+ GB/s` non-pageable D2H/H2D transfers!)
        self.pin_a = torch.empty((MAX_PIPE_TOKS, HIDDEN_DIM), dtype=torch.bfloat16).pin_memory()
        self.pin_b = torch.empty((MAX_PIPE_TOKS, HIDDEN_DIM), dtype=torch.bfloat16).pin_memory()
        self._bseq = 0

    def wait_eq(self, idx: int, target: int, label: str):
        spins = 0
        while self.ctrl[idx] != target:
            if self.ctrl[0] != 0:
                raise RuntimeError(f"Peer stage aborted while waiting on {label} (ctrl[{idx}]={self.ctrl[idx]} != {target})")
            spins += 1
            if spins > 4000:
                time.sleep(0.0005)

    def barrier(self, rank: int, _unused_tag: int = 0, label: str = "barrier"):
        self._bseq += 1
        tag = self._bseq
        self.ctrl[8 + rank] = tag
        peer = 1 - rank
        spins = 0
        while self.ctrl[8 + peer] < tag:
            if self.ctrl[0] != 0:
                raise RuntimeError(f"Peer stage aborted at {label} tag={tag}")
            spins += 1
            if spins > 4000:
                time.sleep(0.0005)

    def close(self):
        for s in (self.sh_ctrl, self.sh_stats, self.sh_pipe):
            try:
                s.close()
            except Exception:
                pass


def merge_engram_micro_grads(engram: DeepSeekSystemRamEngram, ga_list: list[tuple[torch.Tensor, torch.Tensor]]):
    if not ga_list:
        engram._merged_ga_override = (torch.zeros((0,), dtype=torch.int64), torch.zeros((0, engram.dim), dtype=torch.float32))
        return
    if len(ga_list) == 1:
        engram._merged_ga_override = ga_list[0]
        return
    cat_u = torch.cat([u for u, _ in ga_list], dim=0)
    cat_g = torch.cat([g for _, g in ga_list], dim=0)
    mu, inv_m = torch.unique(cat_u, sorted=True, return_inverse=True)
    mg = torch.zeros((mu.numel(), engram.dim), dtype=torch.float32)
    mg.index_add_(0, inv_m, cat_g)
    engram._merged_ga_override = (mu, mg)


def execute_2stage_1f1b_step(rank: int, step_id: int, ga: int, pipe: DualGpuStagePipeViews,
                             teacher: nn.Module, student: nn.Module, engine: Gemma4RollingMonarchEngine,
                             engram: DeepSeekSystemRamEngram, norm_inj_params: list[nn.Parameter],
                             norm_opt: torch.optim.Optimizer, s_out_ref: list, eng_buf_ref: list,
                             batch_provider_fn, w_rev: float = 0.10, qat_on: bool = False,
                             device: str = "cuda", wave_k: int | None = None) -> dict:
    """
    Executes 1 complete Global Optimizer Step across **2 GPUs** (`Stage 0: Layers 0..23` + `Stage 1: Layers 24..47`)
    combining:
      1. **Layer-Outer `K`-Microbatch Wave Bundling** (`wave_k = 2` for `ga >= 4`: unpacks Teacher INT4 ONCE, constructs
         Student `W_arena` ONCE, and runs Monarch Lens-Backward ONCE per pair of microbatches + V7 top-layer reuse!).
      2. **8-Slot Non-Blocking Shared-RAM Ring** (`max_waves_in_flight = max(1, 4 // eff_wk)` -> `<= 4` microbatches in
         GPU 0 VRAM = `<= 10.98 GiB`, eliminating the 2-slot mid-warmup stall with `0` WDDM paging!).
      3. **Stage-1 Drain D2H Overlap + GPU-Accelerated Exact FP32 Group-64 INT4 QAT**!
    """
    t_step0 = time.perf_counter()
    engine.set_qat_b4(qat_on)
    engram.qat_b4_active = qat_on
    engine.zero_grad_gpu()
    norm_opt.zero_grad(set_to_none=True)

    eff_wk = wave_k if wave_k is not None else (2 if ga >= 4 else 1)
    waves = [list(range(m0, min(ga, m0 + eff_wk))) for m0 in range(0, ga, eff_wk)]
    n_waves = len(waves)
    max_in_flight = min(n_waves, max(1, 4 // max(1, eff_wk)))

    base_seq = step_id * 64 + 1
    engram_ga_list = []
    tfwd_ms, sfwd_ms, sbwd_ms, pipe_wait_ms, qwait_ms = 0.0, 0.0, 0.0, 0.0, 0.0
    grads_already_prepared = False

    if rank == 0:
        hid0_acc = 0.0
        qcos0_last = {}
        last_ids_s0 = None

        def _s0_fwd_wave(w_idx: int):
            nonlocal tfwd_ms, sfwd_ms, qwait_ms, hid0_acc, qcos0_last, last_ids_s0
            m_list = waves[w_idx]
            K_w = len(m_list)
            ids_list = []
            for m_idx in m_list:
                ids_m, qw = batch_provider_fn(m_idx)
                ids_list.append(ids_m)
                last_ids_s0 = ids_m
                qwait_ms += qw

            t0 = time.perf_counter()
            t_h23_list, t_q0_list = capture_teacher_stage_wave(
                teacher, 0, 24, STAGE0_QUARTILES, ids_list, apply_final_norm=False,
            )
            torch.cuda.synchronize()
            tfwd_ms += (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            (s_h23_list, h_saved, q_grads, e_leaves, e_ctxs, pos_embs, pos_ids, hid_w, qcos_w) = run_student_stage_wave_fwd(
                student, engine, engram, eng_buf_ref, 0, 24, STAGE0_QUARTILES, ids_list, t_q0_list, ga_total=ga,
            )
            hid0_acc += hid_w
            qcos0_last = qcos_w

            shapes_w = []
            for j, m_idx in enumerate(m_list):
                B_c, L_c = ids_list[j].shape
                N_c = B_c * L_c
                assert N_c <= MAX_PIPE_TOKS
                shapes_w.append((B_c, L_c, N_c))
                s = m_idx % PIPE_SLOTS
                seq_tag = base_seq + m_idx
                pipe.slot_shape[s, 0] = B_c
                pipe.slot_shape[s, 1] = L_c
                pipe.ids_t[s, :N_c].copy_(ids_list[j].detach().reshape(N_c).to(dtype=torch.int32, device="cpu"))
                pipe.pin_a[:N_c].copy_(t_h23_list[j].reshape(N_c, HIDDEN_DIM), non_blocking=True)
                pipe.pin_b[:N_c].copy_(s_h23_list[j].reshape(N_c, HIDDEN_DIM), non_blocking=True)
                torch.cuda.synchronize()
                pipe.th23_t[s, :N_c].copy_(pipe.pin_a[:N_c])
                pipe.sh23_t[s, :N_c].copy_(pipe.pin_b[:N_c])
                pipe.ctrl[10 + s] = seq_tag

            del t_h23_list, s_h23_list
            sfwd_ms += (time.perf_counter() - t1) * 1000.0
            return (m_list, shapes_w, h_saved, q_grads, e_leaves, e_ctxs, pos_embs, pos_ids)

        def _s0_bwd_wave(w_idx: int, state_tup):
            nonlocal sbwd_ms, pipe_wait_ms
            (m_list, shapes_w, h_saved, q_grads, e_leaves, e_ctxs, pos_embs, pos_ids) = state_tup
            grad_h_list = []
            for j, m_idx in enumerate(m_list):
                B_c, L_c, N_c = shapes_w[j]
                s = m_idx % PIPE_SLOTS
                seq_tag = base_seq + m_idx
                tw = time.perf_counter()
                pipe.wait_eq(18 + s, seq_tag, f"Stage0 wait bwd slot {s} step {step_id} m={m_idx}")
                pipe_wait_ms += (time.perf_counter() - tw) * 1000.0

                pipe.pin_a[:N_c].copy_(pipe.gsh23_t[s, :N_c])
                g_h23 = pipe.pin_a[:N_c].to(device=device, dtype=torch.bfloat16, non_blocking=True).view(B_c, L_c, HIDDEN_DIM)
                grad_h_list.append(g_h23)

            tb = time.perf_counter()
            run_student_stage_wave_bwd(
                student, engine, engram, eng_buf_ref, 0, 24, grad_h_list,
                h_saved, q_grads, e_leaves, e_ctxs, pos_embs, pos_ids, engram_ga_list,
            )
            torch.cuda.synchronize()
            sbwd_ms += (time.perf_counter() - tb) * 1000.0

        # Non-Starving Wave-1F1B Schedule (`max_in_flight` waves queued immediately at warmup!)
        in_flight = {}
        for w0 in range(max_in_flight):
            in_flight[w0] = _s0_fwd_wave(w0)
        for w in range(n_waves):
            _s0_bwd_wave(w, in_flight.pop(w))
            nxt_w = w + max_in_flight
            if nxt_w < n_waves:
                in_flight[nxt_w] = _s0_fwd_wave(nxt_w)

        merge_engram_micro_grads(engram, engram_ga_list)
        pipe.stats[20] = hid0_acc
        pipe.stats[21] = qcos0_last.get("L11", 0.0)
        pipe.stats[22] = qcos0_last.get("L23", 0.0)
        last_sample_hid = None

    else:
        kl_acc, fkl_acc, rjsd_acc, hid1_acc, hal_acc = 0.0, 0.0, 0.0, 0.0, 0.0
        qcos1_last = {}
        last_ids_s0 = None
        last_sample_hid = None

        for w_idx, m_list in enumerate(waves):
            ids_list, t_h23_list, s_h23_list, shapes_w = [], [], [], []
            for m_idx in m_list:
                s = m_idx % PIPE_SLOTS
                seq_tag = base_seq + m_idx
                tw = time.perf_counter()
                pipe.wait_eq(10 + s, seq_tag, f"Stage1 wait fwd slot {s} step {step_id} m={m_idx}")
                pipe_wait_ms += (time.perf_counter() - tw) * 1000.0

                B_c = int(pipe.slot_shape[s, 0])
                L_c = int(pipe.slot_shape[s, 1])
                N_c = B_c * L_c
                shapes_w.append((B_c, L_c, N_c))
                ids_m = pipe.ids_t[s, :N_c].to(device=device, dtype=torch.long).view(B_c, L_c)
                pipe.pin_a[:N_c].copy_(pipe.th23_t[s, :N_c])
                pipe.pin_b[:N_c].copy_(pipe.sh23_t[s, :N_c])
                t_in = pipe.pin_a[:N_c].to(device=device, dtype=torch.bfloat16, non_blocking=True).view(B_c, L_c, HIDDEN_DIM)
                s_in = pipe.pin_b[:N_c].to(device=device, dtype=torch.bfloat16, non_blocking=True).view(B_c, L_c, HIDDEN_DIM)
                ids_list.append(ids_m)
                t_h23_list.append(t_in)
                s_h23_list.append(s_in)
                last_ids_s0 = ids_m
                last_sample_hid = s_in.detach()

            t0 = time.perf_counter()
            th_last_list, t_q1_list = capture_teacher_stage_wave(
                teacher, 24, 48, STAGE1_QUARTILES, t_h23_list, apply_final_norm=True,
            )
            del t_h23_list
            torch.cuda.synchronize()
            tfwd_ms += (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            (h48_list, h_saved, q_grads, e_leaves, e_ctxs, pos_embs, pos_ids, hid_w, qcos_w) = run_student_stage_wave_fwd(
                student, engine, engram, eng_buf_ref, 24, 48, STAGE1_QUARTILES,
                ids_list, t_q1_list, ga_total=ga, hidden_in_list=s_h23_list,
            )
            del s_h23_list
            hid1_acc += hid_w
            qcos1_last = qcos_w

            # Compute Softcap-30 262k Union-KL & differentiate wrt `h48` immediately (freeing KL graph before L47 bwd!)
            grad_h48_list = []
            for j in range(len(m_list)):
                with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h48_leaf = h48_list[j].detach().requires_grad_(True)
                    sh_last_m = student.model.norm(h48_leaf)
                    kl_l, fkl_v, rjsd_v, hal_v = compute_gemma4_hybrid_union_kl_loss(
                        sh_last_m, th_last_list[j], student.lm_head, w_rev=w_rev, temp=2.0,
                    )
                    (kl_l / float(ga)).backward()
                grad_h48_list.append(h48_leaf.grad.detach().to(torch.bfloat16))
                kl_acc += float(kl_l.detach().item()) / float(ga)
                fkl_acc += fkl_v / float(ga)
                rjsd_acc += rjsd_v / float(ga)
                hal_acc += hal_v / float(ga)
                del h48_leaf, sh_last_m, kl_l
            del h48_list, th_last_list
            torch.cuda.synchronize()
            sfwd_ms += (time.perf_counter() - t1) * 1000.0

            tb = time.perf_counter()
            grad_in_list = run_student_stage_wave_bwd(
                student, engine, engram, eng_buf_ref, 24, 48, grad_h48_list,
                h_saved, q_grads, e_leaves, e_ctxs, pos_embs, pos_ids, engram_ga_list,
            )
            for j, m_idx in enumerate(m_list):
                _, _, N_c = shapes_w[j]
                s = m_idx % PIPE_SLOTS
                seq_tag = base_seq + m_idx
                pipe.pin_a[:N_c].copy_(grad_in_list[j].reshape(N_c, HIDDEN_DIM), non_blocking=True)
                torch.cuda.synchronize()
                pipe.gsh23_t[s, :N_c].copy_(pipe.pin_a[:N_c])
                pipe.ctrl[18 + s] = seq_tag
            del grad_in_list
            sbwd_ms += (time.perf_counter() - tb) * 1000.0

        # Stage 1 finishes its last backward wave ~2.0s BEFORE Stage 0 finishes draining Wave (W-1):
        # overlap Stage 1's `180 ms` D2H DMA + BF16->FP32 grad cast + Engram grad merge right inside that free window!
        engine.prepare_stage_grads_d2h()
        merge_engram_micro_grads(engram, engram_ga_list)
        grads_already_prepared = True

        pipe.stats[23] = kl_acc
        pipe.stats[24] = fkl_acc
        pipe.stats[25] = rjsd_acc
        pipe.stats[26] = hid1_acc
        pipe.stats[27] = hal_acc
        pipe.stats[28] = qcos1_last.get("L35", 0.0)
        pipe.stats[29] = qcos1_last.get("L47", 0.0)

    # Exact 48-layer global L2 gradient clipping + simultaneous C++ OpenMP FP32 AdamW across BOTH GPUs!
    local_norm_sq = sum(float(p.grad.detach().float().pow(2).double().sum().item()) for p in norm_inj_params if p.grad is not None)

    def _sync_global_odm_sq(my_odm_sq: float) -> float:
        pipe.stats[rank] = my_odm_sq
        pipe.stats[2 + rank] = local_norm_sq
        pipe.ctrl[6 + rank] = step_id
        peer = 1 - rank
        spins = 0
        while pipe.ctrl[6 + peer] < step_id:
            if pipe.ctrl[0] != 0:
                raise RuntimeError("Peer stage aborted during global grad-norm sync")
            spins += 1
            if spins > 4000:
                time.sleep(0.0005)
        return float(pipe.stats[0] + pipe.stats[1])

    engine.step_stage_adamw(max_grad_norm=1.0, peer_grad_sq_sync_fn=_sync_global_odm_sq, grads_prepared=grads_already_prepared)

    global_norm_inj = math.sqrt(max(0.0, float(pipe.stats[2] + pipe.stats[3])))
    if global_norm_inj > 1.0:
        coef = 1.0 / max(global_norm_inj, 1e-8)
        for p in norm_inj_params:
            if p.grad is not None:
                p.grad.mul_(coef)
    norm_opt.step()

    engram.step_sparse_ram_adamw(step_num=step_id)

    v_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    v_res = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
    pipe.stats[10 + rank] = v_alloc
    pipe.stats[12 + rank] = v_res
    pipe.stats[14 + rank] = tfwd_ms
    pipe.stats[16 + rank] = sfwd_ms
    pipe.stats[18 + rank] = sbwd_ms
    pipe.stats[32 + rank] = pipe_wait_ms
    pipe.barrier(rank, step_id * 4 + 1, "post-step stats sync")

    wall_ms = (time.perf_counter() - t_step0) * 1000.0
    hid_mean_4 = 0.5 * float(pipe.stats[20] + pipe.stats[26])
    tot_loss_48 = float(pipe.stats[23]) + 2.0 * hid_mean_4
    qcos_all = {
        "L11": round(float(pipe.stats[21]), 4),
        "L23": round(float(pipe.stats[22]), 4),
        "L35": round(float(pipe.stats[28]), 4),
        "L47": round(float(pipe.stats[29]), 4),
    }
    return {
        "tot_loss": round(tot_loss_48, 4),
        "union_fkl": round(float(pipe.stats[24]), 4),
        "union_rjsd": round(float(pipe.stats[25]), 4),
        "hid_align": round(hid_mean_4, 4),
        "halluc_pct": round(float(pipe.stats[27]), 2),
        "quartile_cosines": qcos_all,
        "grad_norm_odm": engine.last_step_timings_ms["grad_norm"],
        "tfwd_ms": round(tfwd_ms, 1),
        "sfwd_ms": round(sfwd_ms, 1),
        "sbwd_ms": round(sbwd_ms, 1),
        "s1_sbwd_ms": round(float(pipe.stats[19]), 1),
        "pipe_wait_ms": round(pipe_wait_ms, 1),
        "s1_pipe_wait_ms": round(float(pipe.stats[33]), 1),
        "qwait_ms": round(qwait_ms, 3),
        "d2h_dma_ms": engine.last_step_timings_ms["d2h_dma_ms"],
        "opt_cpu_ms": engine.last_step_timings_ms["opt_cpu_ms"],
        "h2d_dma_ms": engine.last_step_timings_ms["h2d_dma_ms"],
        "step_wall_ms": round(wall_ms, 1),
        "gpu0_vram_alloc_gib": round(float(pipe.stats[10]), 3),
        "gpu0_vram_res_gib": round(float(pipe.stats[12]), 3),
        "gpu1_vram_alloc_gib": round(float(pipe.stats[11]), 3),
        "gpu1_vram_res_gib": round(float(pipe.stats[13]), 3),
        "last_ids": last_ids_s0,
        "last_sample_hid": last_sample_hid,
    }


@torch.no_grad()
def eval_2stage_gemma4(rank: int, eval_tag_id: int, pipe: DualGpuStagePipeViews,
                       student: nn.Module, teacher: nn.Module, engram: DeepSeekSystemRamEngram,
                       eng_buf_ref: list, domain_batches: dict[str, list[torch.Tensor]],
                       ood_batches: list[torch.Tensor], device: str = "cuda",
                       chunk_toks: int = 128, softcap: float = 30.0) -> dict | None:
    """Exact 2-GPU 48-layer 10-domain + OOD WikiText-2 PPL & 262k Teacher Top-1/Top-5 agreement across Stage 0 -> Stage 1!"""
    set_gemma4_ckpt(student, False)
    student.eval()

    seq_counter = eval_tag_id * 4096 + 1

    def _run_batch_list(batches: list[torch.Tensor], check_agree: bool):
        nonlocal seq_counter
        tot_nll, tot_tok = 0.0, 0
        t1_hits, t5_hits, ag_tok = 0, 0, 0
        for b_cpu in batches:
            seq_counter += 1
            s = seq_counter % PIPE_SLOTS
            if rank == 0:
                ids = b_cpu.to(device=device, dtype=torch.long)
                B_c, L_c = ids.shape
                N_c = B_c * L_c
                e_b = engram.fetch_batch_embeddings(ids, need_grad=False)
                eng_buf_ref[0] = e_b
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_h23 = run_gemma4_stage_forward(student, 0, 24, input_ids=ids, apply_final_norm=False)
                    t_h23 = (
                        run_gemma4_stage_forward(teacher, 0, 24, input_ids=ids, apply_final_norm=False)
                        if check_agree else s_h23
                    )
                eng_buf_ref[0] = None
                pipe.slot_shape[s, 0] = B_c
                pipe.slot_shape[s, 1] = L_c
                pipe.ids_t[s, :N_c].copy_(ids.reshape(N_c).to(dtype=torch.int32, device="cpu"))
                pipe.pin_a[:N_c].copy_(s_h23.reshape(N_c, HIDDEN_DIM), non_blocking=True)
                if check_agree:
                    pipe.pin_b[:N_c].copy_(t_h23.reshape(N_c, HIDDEN_DIM), non_blocking=True)
                torch.cuda.synchronize()
                pipe.sh23_t[s, :N_c].copy_(pipe.pin_a[:N_c])
                if check_agree:
                    pipe.th23_t[s, :N_c].copy_(pipe.pin_b[:N_c])
                pipe.ctrl[10 + s] = seq_counter
                pipe.wait_eq(18 + s, seq_counter, "eval ack")
            else:
                pipe.wait_eq(10 + s, seq_counter, "eval fwd")
                B_c = int(pipe.slot_shape[s, 0])
                L_c = int(pipe.slot_shape[s, 1])
                N_c = B_c * L_c
                ids = pipe.ids_t[s, :N_c].to(device=device, dtype=torch.long).view(B_c, L_c)
                pipe.pin_a[:N_c].copy_(pipe.sh23_t[s, :N_c])
                s_h23 = pipe.pin_a[:N_c].to(device=device, dtype=torch.bfloat16, non_blocking=True).view(B_c, L_c, HIDDEN_DIM)
                e_b = engram.fetch_batch_embeddings(ids, need_grad=False)
                eng_buf_ref[0] = e_b
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sh_last = run_gemma4_stage_forward(student, 24, 48, hidden_in=s_h23, apply_final_norm=True)
                    nll, nt = eval_hidden_last_chunked_nll(student.lm_head, sh_last, ids, chunk_toks=chunk_toks, softcap=softcap)
                    tot_nll += nll
                    tot_tok += nt
                    if check_agree:
                        pipe.pin_b[:N_c].copy_(pipe.th23_t[s, :N_c])
                        t_h23 = pipe.pin_b[:N_c].to(device=device, dtype=torch.bfloat16, non_blocking=True).view(B_c, L_c, HIDDEN_DIM)
                        th_last = run_gemma4_stage_forward(teacher, 24, 48, hidden_in=t_h23, apply_final_norm=True)
                        sf = sh_last.reshape(N_c, HIDDEN_DIM)
                        tf = th_last.reshape(N_c, HIDDEN_DIM)
                        t_top5, s_top5, _ = student.lm_head.fused_top64_and_lse(tf, sf, softcap=softcap, k=5)
                        t_arg = t_top5[:, 0]
                        t1_hits += int((s_top5[:, 0] == t_arg).sum().item())
                        t5_hits += int((s_top5 == t_arg.unsqueeze(-1)).any(dim=-1).sum().item())
                        ag_tok += N_c
                        del t_h23, th_last, t_top5, s_top5
                eng_buf_ref[0] = None
                torch.cuda.synchronize()
                pipe.ctrl[18 + s] = seq_counter
        ppl = math.exp(min(tot_nll / max(1, tot_tok), 25.0)) if rank == 1 else 0.0
        return ppl, t1_hits, t5_hits, ag_tok

    dom_ppls = {}
    t1_tot, t5_tot, ag_tot = 0, 0, 0
    for d_idx, (dname, dbatches) in enumerate(domain_batches.items()):
        ppl, h1, h5, nt = _run_batch_list(dbatches, check_agree=(d_idx < 5))
        if rank == 1:
            dom_ppls[dname] = round(ppl, 2)
            t1_tot += h1
            t5_tot += h5
            ag_tot += nt

    ood_ppl, _, _, _ = _run_batch_list(ood_batches, check_agree=False)
    set_gemma4_ckpt(student, True)
    student.train()
    gc.collect()
    torch.cuda.empty_cache()

    out_path = Path(__file__).parent / "cache" / "_tmp_stage1_eval.json"
    if rank == 1:
        gm = round(math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / max(1, len(dom_ppls))), 2)
        res = {
            "geom_mean_10domain_ppl": gm,
            "domain_ppls": dom_ppls,
            "wikitext2_ood_ppl": round(ood_ppl, 2),
            "teacher_top1_pct": round(100.0 * t1_tot / max(1, ag_tot), 2),
            "teacher_top5_pct": round(100.0 * t5_tot / max(1, ag_tot), 2),
            "agreement_tokens": ag_tot,
        }
        out_path.write_text(json.dumps(res), encoding="utf-8")
    pipe.barrier(rank, eval_tag_id * 100 + 99, "eval json ready")
    if rank == 0:
        pipe.ctrl[10:10 + 2 * PIPE_SLOTS] = 0
    pipe.barrier(rank, eval_tag_id * 100 + 100, "eval ctrl reset")
    if rank == 0:
        return json.loads(out_path.read_text(encoding="utf-8"))
    return None


# ============================================================
# 3. 2-GPU Worker Entrypoint (`worker_smoke7` | `worker_tune` | `worker_train`) & Supervisor
# ============================================================
def run_gemma4_2stage_worker(args, shm_names: dict):
    t_run0 = time.perf_counter()
    device = "cuda"
    rank = args.rank
    assert rank in (0, 1) and torch.cuda.device_count() == 1, f"Stage rank={rank} must see strictly 1 isolated GPU!"

    stage_range = (0, 24) if rank == 0 else (24, 48)
    vram_cap = min(args.vram_cap_gb, 13.5) if rank == 0 else min(args.vram_cap_gb, 13.1)
    torch.set_num_threads(args.cpu_threads)
    torch.cuda.set_per_process_memory_fraction(min(0.843, vram_cap / 16.0))

    pipe = DualGpuStagePipeViews(shm_names)
    engram = None
    engine = None
    streamer = None
    prehook = None

    try:
        if rank == 1:
            time.sleep(0.8)

        snap_dir = resolve_local_gemma4_snapshot()
        cache_dir = Path(__file__).parent / "cache"
        tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True)
        canon_map, _ = build_or_load_gemma4_canonical_map(tokenizer, cache_dir)
        train_flat, val_domains, wt2_val, _ = build_or_load_gemma4_12domain_corpus(cache_dir, tokenizer, get_hf_token())
        if rank == 1:
            # Stage 1 receives all training/eval token IDs from Stage 0 over `sh_pipe` (`-1.1 GiB` host RAM saved!)
            del train_flat
            train_flat = torch.empty((0,), dtype=torch.int32)
            gc.collect()

        teacher, snap_dir, t_info = load_gemma4_12b_qat_teacher_rocm(snap_dir, device=device, layer_range=stage_range)
        specs = make_gemma4_12b_v9_1_specs(use_mlp_fact_lora=True, stage_range=stage_range)
        eng_ref, s_out_ref, eng_buf_ref = [None], [None], [None]

        engine = Gemma4RollingMonarchEngine(
            specs, teacher=teacher, max_tokens=MAX_PIPE_TOKS,
            device=device, dtype=torch.bfloat16, rank=0, world_size=1,
            lr_book=args.lr_book, lr_lens=args.lr_lens,
        )
        eng_ref[0] = engine

        torch.manual_seed(202612 + rank * 17)
        torch.cuda.manual_seed_all(202612 + rank * 17)
        student = build_gemma4_rolling_student(
            teacher, snap_dir, eng_ref, s_out_ref, eng_buf_ref,
            inject_layers=ENGRAM_INJECT_48, engram_cat_dim=128, device=device, layer_range=stage_range,
        )
        # Note: NO prehook needed in 2-stage pipeline because `execute_2stage_1f1b_step` & `eval_2stage_gemma4`
        # manage `eng_buf_ref[0]` explicitly per micro-batch for conflict-free 1F1B dual-slot execution!
        engram = DeepSeekSystemRamEngram(
            canon_map, slots_per_head=args.engram_slots_per_head, head_dim=64, lr=3.0e-3,
            rank=rank, world_size=2, shm_engram_name=shm_names["engram"],
            ctrl_arr=pipe.ctrl, grad_merge_scale=1.0,
        )

        s1b_stats = engine.run_stage1b_spectral_warmstart(teacher, [], steps=args.stage1b_steps)
        hip_graph_stats = engine.capture_hip_graphs(range(stage_range[0], stage_range[1]))
        norm_inj_params = [p for p in student.parameters() if p.requires_grad]
        norm_opt = torch.optim.AdamW(norm_inj_params, lr=args.lr_lens, weight_decay=0.0, fused=True)
        set_gemma4_ckpt(student, True)
        student.train()

        base_vram_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)
        pipe.stats[40 + rank] = base_vram_gib
        pipe.barrier(rank, 10, "worker init complete")
        if rank == 0:
            print(
                f"  [2-GPU Whole-Layer Split Ready] Stage 0 (GPU 0, L0..23) Base VRAM = {pipe.stats[40]:.2f} GiB | "
                f"Stage 1 (GPU 1, L24..47) Base VRAM = {pipe.stats[41]:.2f} GiB (`{engine.total_elems:,d}` floats/GPU | "
                f"HIP-Graphs={hip_graph_stats['construct_graphs']}+{hip_graph_stats['finish_bwd_graphs']} in {hip_graph_stats['capture_sec']}s)",
                flush=True,
            )

        # --------------------------------------------------------
        # Submode A: `worker_smoke7` (5-Step Live 2-GPU 1F1B Smoke + QAT + Unified 1.29B Internal Audit!)
        # --------------------------------------------------------
        if args.worker_submode == "smoke7":
            ga = 2
            smoke_batches = (
                pack_bos_aligned_eval_batches(train_flat[:2_097_152], seq_len=1024, batch_size=1, max_seqs=12)
                if rank == 0 else []
            )
            if rank == 0:
                assert len(smoke_batches) >= 5 * ga
            torch.cuda.reset_peak_memory_stats()
            step_logs = []
            for st in range(1, 6):
                qat_on = (st >= 4)
                res = execute_2stage_1f1b_step(
                    rank, st, ga, pipe, teacher, student, engine, engram, norm_inj_params, norm_opt,
                    s_out_ref, eng_buf_ref,
                    batch_provider_fn=(lambda m_i, s_i=st: (smoke_batches[(s_i - 1) * ga + m_i].to(device), 0.0)),
                    w_rev=0.10, qat_on=qat_on, device=device,
                )
                ram_info = get_host_ram_stats_gib()
                tok_s = (2 * 1024) / max(res["step_wall_ms"] / 1000.0, 1e-5)
                if rank == 0:
                    rec = {k: v for k, v in res.items() if k not in ("last_ids", "last_sample_hid")}
                    rec["step"] = st
                    rec["qat_b4_active"] = qat_on
                    rec["tok_s_2gpu"] = round(tok_s, 1)
                    rec["host_ram"] = ram_info
                    step_logs.append(rec)
                    print(
                        f"  [2-GPU Smoke Step {st}/5 | {tok_s:5.0f} tok/s | QAT={int(qat_on)}] "
                        f"loss={res['tot_loss']:.3f} (FKL={res['union_fkl']:.3f} Hid={res['hid_align']:.3f} Hal={res['halluc_pct']:.1f}%) | "
                        f"qCos={res['quartile_cosines']} | gN={res['grad_norm_odm']:.3f} | "
                        f"wall={res['step_wall_ms']:.0f}ms (S0_f/b={res['sfwd_ms']:.0f}/{res['sbwd_ms']:.0f}ms S1_b={res['s1_sbwd_ms']:.0f}ms "
                        f"Opt={res['opt_cpu_ms']:.0f}ms DMA={res['d2h_dma_ms']+res['h2d_dma_ms']:.0f}ms) | "
                        f"GPU0={res['gpu0_vram_alloc_gib']:.2f}/{res['gpu0_vram_res_gib']:.2f} GiB "
                        f"GPU1={res['gpu1_vram_alloc_gib']:.2f}/{res['gpu1_vram_res_gib']:.2f} GiB | "
                        f"RAM={ram_info['proc_rss_gib']:.1f}/{ram_info['sys_used_gib']:.1f} GiB",
                        flush=True,
                    )

            # Audit ALL 1.29B numbers across BOTH GPUs + merge into unified 620.42 MB INT4 checkpoint!
            s1_shard = cache_dir / "_smoke_s1_shard.pt"
            s1_audit_p = cache_dir / "_smoke_s1_audit.json"
            if rank == 1:
                export_stage_fp32_shard(s1_shard, engine, student)
                a1 = collect_gemma4_internal_numerical_telemetry(
                    engine, student, engram, sample_ids_gpu=res["last_ids"],
                    sample_hidden_in_gpu=res["last_sample_hid"], count_engram_params=False,
                )
                s1_audit_p.write_text(json.dumps(a1), encoding="utf-8")
            pipe.barrier(rank, 91, "smoke7 s1 shard & audit ready")

            if rank == 0:
                a0 = collect_gemma4_internal_numerical_telemetry(engine, student, engram, sample_ids_gpu=res["last_ids"])
                a1 = json.loads(s1_audit_p.read_text(encoding="utf-8"))
                merged_ckpt = Path(__file__).parent / "checkpoints" / "smoke_gemma4_12b_2gpu" / "packed_qat_b4_l4_gemma4_12b.pt"
                pack_info = merge_two_stages_and_export_b4_l4(merged_ckpt, engine, student, s1_shard, engram, meta={"smoke_2gpu": True})

                combined_audit = {
                    "total_numbers_scanned": a0["total_numbers_scanned"] + a1["total_numbers_scanned"],
                    "nan_tensors": a0["nan_tensors"] + a1["nan_tensors"],
                    "inf_tensors": a0["inf_tensors"] + a1["inf_tensors"],
                    "zero_std_tensors": a0["zero_std_tensors"] + a1["zero_std_tensors"],
                    "corrupted": (a0["corrupted"] or a1["corrupted"]),
                    "stage0_master_fp32_l1": a0["master_fp32_l1"],
                    "stage1_master_fp32_l1": a1["master_fp32_l1"],
                    "stage0_buckets": a0["buckets"],
                    "stage1_buckets": a1["buckets"],
                    "ple_collision_gates": {**a0["ple_collision_gates"], **a1["ple_collision_gates"]},
                    "system_ram_engram": a0["system_ram_engram"],
                }
                out_smoke7 = cache_dir / "_smoke7_result.json"
                out_smoke7.write_text(json.dumps({
                    "stage1b": s1b_stats,
                    "base_vram_gib": {"gpu0_stage0": round(float(pipe.stats[40]), 3), "gpu1_stage1": round(float(pipe.stats[41]), 3)},
                    "merged_bitpacked_int4": pack_info,
                    "smoke_steps": step_logs,
                    "internal_numerical_telemetry": combined_audit,
                }, indent=2), encoding="utf-8")
            pipe.barrier(rank, 92, "smoke7 done")
            return

        # --------------------------------------------------------
        # Submode B: `worker_tune` (Live 2-GPU Whole-Layer Split VRAM / RAM / 1F1B Throughput Grid!)
        # --------------------------------------------------------
        if args.worker_submode == "tune":
            candidates = [
                # Reproducible 2-GPU Whole-Layer Split Tuning Grid (Fused-RMSNorm + ROCm HIP-Graphs + Wave-K2 8-Slot Ring)
                (1, 1024, 2, 8, 1),
                (2, 1024, 4, 12, 2),
                (2, 1024, 6, 12, 2),
                (2, 1024, 8, 12, 2),
            ]
            prev_p = Path(__file__).parent / "gemma4_12b_tuning_grid.json"
            results = json.loads(prev_p.read_text(encoding="utf-8")) if (rank == 0 and prev_p.exists()) else []
            if rank == 0:
                print("=== Benchmarking 2-GPU Whole-Layer Split (Fused-RMSNorm + HIP-Graphs + Wave-K2/K3) ===", flush=True)

            step_cursor = 0
            for c_idx, (mb, sl, ga, nth, wk) in enumerate(candidates):
                torch.set_num_threads(nth)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                tok_per_step = mb * sl * ga
                batches_c = (
                    pack_bos_aligned_eval_batches(train_flat[:8_388_608], seq_len=sl, batch_size=mb, max_seqs=3 * ga + 4)
                    if rank == 0 else []
                )
                pipe.barrier(rank, 200 + c_idx * 10, f"tune start {c_idx}")
                step_ms_l, opt_ms_l, dma_ms_l, w0_l, w1_l = [], [], [], [], []
                res_last = None
                for rep in range(3):
                    step_cursor += 1
                    res_last = execute_2stage_1f1b_step(
                        rank, step_cursor, ga, pipe, teacher, student, engine, engram, norm_inj_params, norm_opt,
                        s_out_ref, eng_buf_ref,
                        batch_provider_fn=(lambda m_i, r_i=rep: (batches_c[r_i * ga + m_i].to(device), 0.0)),
                        w_rev=0.10, qat_on=False, device=device, wave_k=wk,
                    )
                    if rep >= 1:
                        step_ms_l.append(res_last["step_wall_ms"])
                        opt_ms_l.append(res_last["opt_cpu_ms"])
                        dma_ms_l.append(res_last["d2h_dma_ms"] + res_last["h2d_dma_ms"])
                        w0_l.append(res_last["pipe_wait_ms"])
                        w1_l.append(res_last["s1_pipe_wait_ms"])

                if rank == 0:
                    avg_ms = sum(step_ms_l) / len(step_ms_l)
                    tok_s = tok_per_step / (avg_ms / 1000.0)
                    ram = get_host_ram_stats_gib()
                    row = {
                        "status": "OK",
                        "engine": f"FusedRMS_HIPGraph_WaveK{wk}_8slot",
                        "micro_batch": mb, "seq_len": sl, "grad_accum": ga, "wave_k": wk, "cpu_threads": nth,
                        "global_tok_per_step": tok_per_step,
                        "avg_step_ms": round(avg_ms, 1),
                        "avg_gpu0_wait_ms": round(sum(w0_l) / len(w0_l), 1),
                        "avg_gpu1_wait_ms": round(sum(w1_l) / len(w1_l), 1),
                        "avg_opt_cpu_ms": round(sum(opt_ms_l) / len(opt_ms_l), 1),
                        "avg_dma_ms": round(sum(dma_ms_l) / len(dma_ms_l), 1),
                        "tok_s_2gpu": round(tok_s, 1),
                        "gpu0_peak_vram_alloc_gib": res_last["gpu0_vram_alloc_gib"],
                        "gpu0_peak_vram_res_gib": res_last["gpu0_vram_res_gib"],
                        "gpu1_peak_vram_alloc_gib": res_last["gpu1_vram_alloc_gib"],
                        "gpu1_peak_vram_res_gib": res_last["gpu1_vram_res_gib"],
                        "proc_rss_gib": ram["proc_rss_gib"],
                        "sys_ram_used_gib": ram["sys_used_gib"],
                    }
                    results.append(row)
                    (Path(__file__).parent / "gemma4_12b_tuning_grid.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                    print(
                        f"  [OK HIPGraph Wave-K{wk}] mb={mb} L={sl:4d} ga={ga} thr={nth:2d} ({tok_per_step:5d} tok/step) | "
                        f"{tok_s:6.1f} tok/s | step={avg_ms:5.0f}ms (Wait0/1={row['avg_gpu0_wait_ms']:.0f}/{row['avg_gpu1_wait_ms']:.0f}ms "
                        f"Opt={row['avg_opt_cpu_ms']:.0f}ms DMA={row['avg_dma_ms']:.0f}ms) | "
                        f"GPU0={row['gpu0_peak_vram_alloc_gib']:.2f}/{row['gpu0_peak_vram_res_gib']:.2f} GiB "
                        f"GPU1={row['gpu1_peak_vram_alloc_gib']:.2f}/{row['gpu1_peak_vram_res_gib']:.2f} GiB | "
                        f"RAM={ram['proc_rss_gib']:.1f}/{ram['sys_used_gib']:.1f} GiB",
                        flush=True,
                    )

            if rank == 0:
                out_p = Path(__file__).parent / "gemma4_12b_tuning_grid.json"
                out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(f"Saved 2-GPU tuning grid -> {out_p.name}", flush=True)
            pipe.barrier(rank, 299, "tune done")
            return

        # --------------------------------------------------------
        # Submode C: `worker_train` (Full 2-GPU Whole-Layer Split 1F1B Distillation + INT4 QAT + Post-Run Audit!)
        # --------------------------------------------------------
        domain_val_batches = {
            dname: pack_bos_aligned_eval_batches(vflat, seq_len=min(args.seq_len, 1024), batch_size=1, max_seqs=6)
            for dname, vflat in val_domains.items()
        }
        wt2_batches = pack_bos_aligned_eval_batches(wt2_val, seq_len=min(args.seq_len, 1024), batch_size=1, max_seqs=8)

        if rank == 0:
            streamer = BosAlignedPinnedStreamer(
                train_flat, batch_size=args.micro_batch, seq_len=args.seq_len,
                device=device, seed=8101, prefetch=max(6, args.grad_accum + 2),
            )

        global_tok_step = args.micro_batch * args.seq_len * args.grad_accum
        qat_start_step = max(1, args.steps - args.qat_last_steps + 1) if args.qat_last_steps > 0 else (args.steps + 1)

        eval_history = []
        eval_seq = 1
        if args.eval_step0:
            ev0 = eval_2stage_gemma4(rank, eval_seq, pipe, student, teacher, engram, eng_buf_ref, domain_val_batches, wt2_batches, device=device)
            eval_seq += 1
            if rank == 0 and ev0 is not None:
                ev0["step"] = 0
                eval_history.append(ev0)
                print(
                    f"[Step 0 Post-Stage1B 2-GPU Eval] 10-Dom PPL = {ev0['geom_mean_10domain_ppl']} "
                    f"| OOD WT2 = {ev0['wikitext2_ood_ppl']} | Teacher Match Top1={ev0['teacher_top1_pct']}% Top5={ev0['teacher_top5_pct']}%",
                    flush=True,
                )

        torch.cuda.reset_peak_memory_stats()
        step_logs = []
        t_train0 = time.perf_counter()
        last_res = None
        best_10dom_ppl = float("inf")
        ckpt_dir = Path(__file__).parent / "checkpoints" / f"gemma4_12b_{args.tag}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        live_json_p = Path(__file__).parent / f"gemma4_12b_live_{args.tag}.json"

        def _write_live_telemetry(cur_step: int):
            if rank != 0:
                return
            el_s = max(time.perf_counter() - t_train0, 1e-4)
            live_obj = {
                "tag": args.tag,
                "status": "RUNNING",
                "current_step": cur_step,
                "total_steps": args.steps,
                "tokens_trained_so_far": cur_step * global_tok_step,
                "target_total_tokens": args.steps * global_tok_step,
                "avg_tok_s_so_far": round((cur_step * global_tok_step) / el_s, 1) if cur_step > 0 else 0.0,
                "elapsed_min": round(el_s / 60.0, 2),
                "eta_min": round(((args.steps - cur_step) * (el_s / max(1, cur_step))) / 60.0, 2) if cur_step > 0 else None,
                "best_10domain_ppl": round(best_10dom_ppl, 2) if best_10dom_ppl < 1e18 else None,
                "eval_history": eval_history,
                "recent_steps": step_logs[-25:],
            }
            tmp_lp = live_json_p.with_suffix(".tmp")
            tmp_lp.write_text(json.dumps(live_obj, indent=2), encoding="utf-8")
            tmp_lp.replace(live_json_p)

        for step in range(1, args.steps + 1):
            qat_on = (step >= qat_start_step)
            warm = max(5, int(0.05 * args.steps))
            if step <= warm:
                lr_sc = step / float(warm)
            else:
                prog = (step - warm) / max(1.0, float(args.steps - warm))
                lr_sc = 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * prog))
            if qat_on:
                lr_sc = min(lr_sc, 0.35)
            engine.lr_scale = lr_sc
            engram.lr_scale = lr_sc
            for pg in norm_opt.param_groups:
                pg["lr"] = args.lr_lens * lr_sc

            w_rev = 0.05 if step < int(0.75 * args.steps) else 0.25
            last_res = execute_2stage_1f1b_step(
                rank, step, args.grad_accum, pipe, teacher, student, engine, engram, norm_inj_params, norm_opt,
                s_out_ref, eng_buf_ref,
                batch_provider_fn=(lambda _m: streamer.next_batch()) if rank == 0 else (lambda _m: (None, 0.0)),
                w_rev=w_rev, qat_on=qat_on, device=device,
            )

            step_tok_s = global_tok_step / max(last_res["step_wall_ms"] / 1000.0, 1e-5)
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                ram = get_host_ram_stats_gib()
                if rank == 0:
                    rec = {k: v for k, v in last_res.items() if k not in ("last_ids", "last_sample_hid")}
                    rec["step"] = step
                    rec["qat_b4_active"] = qat_on
                    rec["lr_scale"] = round(lr_sc, 4)
                    rec["global_tok_s"] = round(step_tok_s, 1)
                    rec["proc_rss_gib"] = ram["proc_rss_gib"]
                    rec["sys_ram_used_gib"] = ram["sys_used_gib"]
                    step_logs.append(rec)
                    _write_live_telemetry(step)
                    print(
                        f"[Step {step:4d}/{args.steps} | {step_tok_s:6.0f} tok/s | QAT={int(qat_on)}] "
                        f"loss={last_res['tot_loss']:.3f} (FKL={last_res['union_fkl']:.3f} Hid={last_res['hid_align']:.3f} Hal={last_res['halluc_pct']:.1f}%) | "
                        f"qCos={last_res['quartile_cosines']} | gN={last_res['grad_norm_odm']:.3f} | "
                        f"wall={last_res['step_wall_ms']:.0f}ms (S0_f/b={last_res['sfwd_ms']:.0f}/{last_res['sbwd_ms']:.0f}ms S1_b={last_res['s1_sbwd_ms']:.0f}ms "
                        f"Opt={last_res['opt_cpu_ms']:.0f}ms DMA={last_res['d2h_dma_ms']+last_res['h2d_dma_ms']:.0f}ms) | "
                        f"GPU0={last_res['gpu0_vram_alloc_gib']:.2f}/{last_res['gpu0_vram_res_gib']:.2f} GiB "
                        f"GPU1={last_res['gpu1_vram_alloc_gib']:.2f}/{last_res['gpu1_vram_res_gib']:.2f} GiB | "
                        f"RAM={ram['proc_rss_gib']:.1f}/{ram['sys_used_gib']:.1f} GiB",
                        flush=True,
                    )

            if step % args.eval_every == 0 or step == args.steps:
                ev = eval_2stage_gemma4(rank, eval_seq, pipe, student, teacher, engram, eng_buf_ref, domain_val_batches, wt2_batches, device=device)
                eval_seq += 1
                is_new_best = False
                if rank == 0 and ev is not None:
                    ev["step"] = step
                    eval_history.append(ev)
                    if ev["geom_mean_10domain_ppl"] < best_10dom_ppl:
                        best_10dom_ppl = ev["geom_mean_10domain_ppl"]
                        is_new_best = True
                    _write_live_telemetry(step)
                    print(
                        f"  >>> [2-GPU Eval @ Step {step}] 10-Domain PPL = {ev['geom_mean_10domain_ppl']} "
                        f"| OOD WikiText-2 = {ev['wikitext2_ood_ppl']} | Teacher Match Top1={ev['teacher_top1_pct']}% Top5={ev['teacher_top5_pct']}% "
                        f"{'[NEW BEST!]' if is_new_best else ''}",
                        flush=True,
                    )

                # Crash-safe periodic FP32 + unified 620.42 MB INT4 checkpointing on intermediate eval boundaries!
                if step < args.steps:
                    s0_fp32_p = ckpt_dir / "last_stage0_fp32.pt"
                    s1_fp32_p = ckpt_dir / "last_stage1_fp32.pt"
                    export_stage_fp32_shard(s0_fp32_p if rank == 0 else s1_fp32_p, engine, student)
                    pipe.barrier(rank, 5000 + step, f"periodic shard save {step}")
                    if rank == 0:
                        last_i4_p = ckpt_dir / "last_packed_qat_b4_l4_gemma4_12b_v9_1.pt"
                        merge_two_stages_and_export_b4_l4(
                            last_i4_p, engine, student, s1_fp32_p, engram,
                            meta={"tag": args.tag, "step": step, "qat_b4_active": qat_on, "geom_mean_10domain_ppl": ev["geom_mean_10domain_ppl"]},
                        )
                        if is_new_best:
                            import shutil
                            best_i4_p = ckpt_dir / "best_packed_qat_b4_l4_gemma4_12b_v9_1.pt"
                            shutil.copy2(last_i4_p, best_i4_p)
                            last_eng_p = last_i4_p.with_name(last_i4_p.stem + "_ram_engram_int4.pt")
                            best_eng_p = best_i4_p.with_name(best_i4_p.stem + "_ram_engram_int4.pt")
                            if last_eng_p.exists():
                                shutil.copy2(last_eng_p, best_eng_p)
                    gc.collect()
                    pipe.barrier(rank, 6000 + step, f"periodic int4 merge done {step}")

        train_elapsed = time.perf_counter() - t_train0
        avg_tok_s = (args.steps * global_tok_step) / max(train_elapsed, 1e-4)

        # Merge Stage 0 + Stage 1 into ONE unified 620.42 MB INT4 checkpoint + run 1.29B internal numerical audit!
        ckpt_path = ckpt_dir / "packed_qat_b4_l4_gemma4_12b_v9_1.pt"
        s1_shard = cache_dir / f"_train_s1_shard_{args.tag}.pt"
        s1_audit_p = cache_dir / f"_train_s1_audit_{args.tag}.json"

        if rank == 1:
            export_stage_fp32_shard(s1_shard, engine, student)
            a1 = collect_gemma4_internal_numerical_telemetry(
                engine, student, engram,
                sample_ids_gpu=last_res["last_ids"], sample_hidden_in_gpu=last_res["last_sample_hid"],
                count_engram_params=False,
            )
            s1_audit_p.write_text(json.dumps(a1), encoding="utf-8")
        pipe.barrier(rank, 9001, "train s1 shard & audit ready")

        pack_info = None
        inner_audit = None
        if rank == 0:
            a0 = collect_gemma4_internal_numerical_telemetry(engine, student, engram, sample_ids_gpu=last_res["last_ids"])
            a1 = json.loads(s1_audit_p.read_text(encoding="utf-8"))
            pack_info = merge_two_stages_and_export_b4_l4(
                ckpt_path, engine, student, s1_shard, engram,
                meta={"tag": args.tag, "steps": args.steps, "global_tok_per_step": global_tok_step},
            )
            inner_audit = {
                "total_numbers_scanned": a0["total_numbers_scanned"] + a1["total_numbers_scanned"],
                "nan_tensors": a0["nan_tensors"] + a1["nan_tensors"],
                "inf_tensors": a0["inf_tensors"] + a1["inf_tensors"],
                "zero_std_tensors": a0["zero_std_tensors"] + a1["zero_std_tensors"],
                "corrupted": (a0["corrupted"] or a1["corrupted"]),
                "stage0_master_fp32_l1": a0["master_fp32_l1"],
                "stage1_master_fp32_l1": a1["master_fp32_l1"],
                "stage0_buckets": a0["buckets"],
                "stage1_buckets": a1["buckets"],
                "ple_collision_gates": {**a0["ple_collision_gates"], **a1["ple_collision_gates"]},
                "system_ram_engram": a0["system_ram_engram"],
            }
        pipe.barrier(rank, 9002, "merged int4 checkpoint written")

        # Reload unified `620.42 MB` disk-unpacked INT4 checkpoint across BOTH GPUs and verify PPL directly!
        unpacked_int4_eval = None
        if args.qat_last_steps > 0:
            load_bitpacked_gemma4_v9_1_b4_l4(ckpt_path, engine, student, engram if rank == 0 else None)
            engine.qat_b4_active = False
            engram.qat_b4_active = False
            pipe.barrier(rank, 9003, "unpacked int4 loaded on both stages")
            unpacked_int4_eval = eval_2stage_gemma4(
                rank, eval_seq, pipe, student, teacher, engram, eng_buf_ref, domain_val_batches, wt2_batches, device=device,
            )
            if rank == 0 and unpacked_int4_eval is not None:
                print(
                    f"  >>> [Disk-Unpacked Group-64 INT4 (`{pack_info['brain_monarch_raw_int4_mb']} MB` Brain = "
                    f"`{pack_info['layer_compression_ratio_vs_bf16']}x` Smaller!)] "
                    f"10-Domain PPL = {unpacked_int4_eval['geom_mean_10domain_ppl']} | OOD WT2 = {unpacked_int4_eval['wikitext2_ood_ppl']} "
                    f"| Top1={unpacked_int4_eval['teacher_top1_pct']}% Top5={unpacked_int4_eval['teacher_top5_pct']}%",
                    flush=True,
                )

        if rank == 0:
            summary = {
                "tag": args.tag,
                "model": GEMMA4_QAT_REPO,
                "architecture": "2-GPU Whole-Layer Split (GPU0: L0..23 Books 0..1 | GPU1: L24..47 Books 2..3) 1F1B Pipeline",
                "steps": args.steps,
                "micro_batch": args.micro_batch,
                "seq_len": args.seq_len,
                "grad_accum": args.grad_accum,
                "global_tokens_per_step": global_tok_step,
                "total_tokens_trained": args.steps * global_tok_step,
                "steady_avg_tok_s": round(avg_tok_s, 1),
                "total_wall_sec": round(time.perf_counter() - t_run0, 2),
                "gpu0_peak_vram_alloc_gib": last_res["gpu0_vram_alloc_gib"],
                "gpu0_peak_vram_res_gib": last_res["gpu0_vram_res_gib"],
                "gpu1_peak_vram_alloc_gib": last_res["gpu1_vram_alloc_gib"],
                "gpu1_peak_vram_res_gib": last_res["gpu1_vram_res_gib"],
                "host_ram": get_host_ram_stats_gib(),
                "stage1b": s1b_stats,
                "bitpacked_int4_export": pack_info,
                "eval_history": eval_history,
                "disk_unpacked_int4_eval": unpacked_int4_eval,
                "step_logs": step_logs,
                "post_run_internal_audit": inner_audit,
            }
            out_f = Path(__file__).parent / f"gemma4_12b_result_{args.tag}.json"
            out_f.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(
                f"\n=== GEMMA-4-12B 2-GPU RUN `{args.tag}` COMPLETE: {avg_tok_s:,.1f} tok/s | "
                f"GPU0={summary['gpu0_peak_vram_alloc_gib']} GiB GPU1={summary['gpu1_peak_vram_alloc_gib']} GiB | "
                f"Scanned={inner_audit['total_numbers_scanned']:,d} Corrupted={inner_audit['corrupted']} -> {out_f.name} ===",
                flush=True,
            )
        pipe.barrier(rank, 9009, "train complete")

    except Exception:
        pipe.ctrl[0] = 1
        raise
    finally:
        if streamer is not None:
            streamer.close()
        if prehook is not None:
            prehook.remove()
        if engram is not None:
            engram.close()
        if engine is not None:
            engine.shutdown()
        pipe.close()


def launch_dual_gpu_stage_supervisor(args, worker_submode: str = "train"):
    pid = os.getpid()
    ts_tag = int(time.time() * 1000) % 1_000_000
    shm_names = {
        "ctrl": f"odm_g4s_ctrl_{pid}_{ts_tag}",
        "stats": f"odm_g4s_stat_{pid}_{ts_tag}",
        "pipe": f"odm_g4s_pipe_{pid}_{ts_tag}",
        "engram": f"odm_g4s_eng_{pid}_{ts_tag}",
    }
    eng_bytes = DeepSeekSystemRamEngram.required_shm_bytes(slots_per_head=args.engram_slots_per_head, head_dim=64)
    pipe_bytes = DualGpuStagePipeViews.pipe_nbytes(MAX_PIPE_TOKS, HIDDEN_DIM)

    sh_list = []
    job = create_kill_on_close_job()
    procs = []
    try:
        sh_ctrl = shared_memory.SharedMemory(name=shm_names["ctrl"], create=True, size=256 * 8)
        np.ndarray((256,), dtype=np.int64, buffer=sh_ctrl.buf)[:] = 0
        sh_stats = shared_memory.SharedMemory(name=shm_names["stats"], create=True, size=256 * 8)
        np.ndarray((256,), dtype=np.float64, buffer=sh_stats.buf)[:] = 0.0
        sh_pipe = shared_memory.SharedMemory(name=shm_names["pipe"], create=True, size=pipe_bytes)
        sh_eng = shared_memory.SharedMemory(name=shm_names["engram"], create=True, size=eng_bytes)
        sh_list.extend([sh_ctrl, sh_stats, sh_pipe, sh_eng])

        tot_shm_gib = sum(s.size for s in sh_list) / (1024 ** 3)
        print(
            f"[Supervisor] Allocated 2-GPU Whole-Layer Split Shared-RAM Ring (`{tot_shm_gib:.2f} GiB`: "
            f"`{pipe_bytes // (1024**2)} MB` {PIPE_SLOTS}-slot Wave-1F1B ring + `{args.engram_slots_per_head*8:,d}`-slot 0-VRAM Engram)!",
            flush=True,
        )

        shm_json = json.dumps(shm_names)
        for r in (0, 1):
            env = os.environ.copy()
            env["HIP_VISIBLE_DEVICES"] = str(r)
            env["CUDA_VISIBLE_DEVICES"] = str(r)
            env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
            env["ROCM_SDK_TARGET_FAMILY"] = "gfx120X-all"
            env["ROCM_BOOTSTRAP_DISABLE_DETECTION"] = "1"
            env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.85,max_split_size_mb:128"
            env["OMP_NUM_THREADS"] = str(args.cpu_threads)
            env["MKL_NUM_THREADS"] = str(args.cpu_threads)

            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--mode", "worker",
                "--worker_submode", worker_submode,
                "--rank", str(r),
                "--world_size", "2",
                "--shm_json", shm_json,
                "--tag", args.tag,
                "--steps", str(args.steps),
                "--micro_batch", str(args.micro_batch),
                "--seq_len", str(args.seq_len),
                "--grad_accum", str(args.grad_accum),
                "--cpu_threads", str(args.cpu_threads),
                "--vram_cap_gb", str(args.vram_cap_gb),
                "--lr_book", str(args.lr_book),
                "--lr_lens", str(args.lr_lens),
                "--stage1b_steps", str(args.stage1b_steps),
                "--qat_last_steps", str(args.qat_last_steps),
                "--engram_slots_per_head", str(args.engram_slots_per_head),
                "--log_every", str(args.log_every),
                "--eval_every", str(args.eval_every),
                "--eval_step0", str(args.eval_step0),
            ]
            p = subprocess.Popen(cmd, env=env)
            assign_proc_to_job(job, p)
            procs.append(p)

        rcs = [p.wait() for p in procs]
        if any(rc != 0 for rc in rcs):
            raise RuntimeError(f"2-GPU Gemma-4-12B stage worker exited with non-zero code: {rcs}")
    finally:
        for p in procs:
            if p.poll() is None:
                try:
                    p.kill()
                except Exception:
                    pass
        close_job_object(job)
        for sh in sh_list:
            try:
                sh.close()
                sh.unlink()
            except Exception:
                pass


# ============================================================
# 4. Complete 7-Invariant Mathematical, Numerical & 2-GPU Whole-Layer Split Smoke Audit (`--mode smoke_audit`)
# ============================================================
def run_smoke_and_7invariant_audit(args):
    t_all = time.perf_counter()
    device = "cuda"
    torch.cuda.set_per_process_memory_fraction(min(0.84, args.vram_cap_gb / 16.0))

    hf_tok = get_hf_token()
    cache_dir = Path(__file__).parent / "cache"
    snap_dir = resolve_local_gemma4_snapshot()
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True)
    canon_map, canon_stats = build_or_load_gemma4_canonical_map(tokenizer, cache_dir)
    train_flat, _, wt2_val, corpus_stats = build_or_load_gemma4_12domain_corpus(cache_dir, tokenizer, hf_tok)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_name": torch.cuda.get_device_name(0),
        "hipblaslt_env": os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT"),
        "canonical_map": canon_stats,
        "corpus_summary": {
            "total_train_tokens": corpus_stats["total_train_tokens"],
            "total_val_tokens": corpus_stats["total_val_tokens"],
            "num_sources": corpus_stats["num_train_sources"],
        },
    }

    print("=== [INVARIANT 1 & 4] Frozen QAT INT4 Gemma-4-12B Teacher Coherence, Softcap-30 & 2-Stage Split Exactness ===", flush=True)
    teacher, snap_dir, t_info = load_gemma4_12b_qat_teacher_rocm(snap_dir, device=device, msb_first=False)
    meta_left = [n for n, t in list(teacher.named_parameters()) + list(teacher.named_buffers()) if t.is_meta]
    assert len(meta_left) == 0

    wt_batches = pack_bos_aligned_eval_batches(wt2_val, seq_len=512, batch_size=2, max_seqs=8)
    t_wt_ppl = eval_gemma4_chunked_ppl(teacher, wt_batches, device=device)
    print(f"  Teacher loaded in {t_info['load_sec']}s | VRAM={t_info['teacher_vram_alloc_gib']} GiB | WikiText-2 OOD PPL = {t_wt_ppl:.2f}", flush=True)
    assert 2.0 < t_wt_ppl < 60.0

    smoke_prompts = [
        ("factual", "<|turn>user\nWhat is the capital of France? Answer in one short sentence.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"),
        ("math", "<|turn>user\nIf 3x + 7 = 22, what is x? Show the brief calculation.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"),
        ("python", "<|turn>user\nWrite a one-line Python function `square(n)` returning n squared.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"),
    ]
    teacher_samples = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for tag, pr in smoke_prompts:
            ids = tokenizer(pr, return_tensors="pt")["input_ids"].to(device)
            t_g0 = time.perf_counter()
            out_ids = teacher.generate(ids, max_new_tokens=32, do_sample=False, eos_token_id=[1, 106, 50], pad_token_id=0)[0]
            dt = time.perf_counter() - t_g0
            ans = tokenizer.decode(out_ids[ids.size(1):], skip_special_tokens=True).strip()
            teacher_samples.append({"domain": tag, "answer": ans, "tok_s": round(32.0 / max(dt, 1e-4), 1)})
            print(f"  [Teacher {tag:7s} | {32.0/dt:5.1f} tok/s]: {ans[:120]}", flush=True)

    smoke_batches_256 = pack_bos_aligned_eval_batches(train_flat[:65536], seq_len=256, batch_size=1, max_seqs=2)
    test_ids = smoke_batches_256[0].to(dtype=torch.long, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        small_ids = test_ids[:, :64]
        ref_logits = teacher(input_ids=small_ids, use_cache=False).logits.float()
        th_sm = teacher.model(input_ids=small_ids, use_cache=False).last_hidden_state
        got_logits = apply_gemma4_softcap(teacher.lm_head(th_sm).float(), 30.0)
        softcap_err = float((ref_logits - got_logits).abs().max().item())
        softcap_cos = float(F.cosine_similarity(ref_logits.reshape(1, -1), got_logits.reshape(1, -1)).item())

        # Verify 2-Stage `(0..24) -> (24..48)` Teacher forward is 100% bit-identical (`0.0` diff!) to 48-layer forward!
        t_s0 = run_gemma4_stage_forward(teacher, 0, 24, input_ids=small_ids, apply_final_norm=False)
        t_s1 = run_gemma4_stage_forward(teacher, 24, 48, hidden_in=t_s0, apply_final_norm=True)
        stage_split_err = float((th_sm.float() - t_s1.float()).abs().max().item())
    print(f"  Softcap-30 exactness: cos={softcap_cos:.7f} max_err={softcap_err:.6f} | 2-Stage (L0..23 -> L24..47) split diff = {stage_split_err:.8f}", flush=True)
    assert softcap_cos >= 0.99999 and softcap_err <= 0.25 and stage_split_err == 0.0
    del ref_logits, th_sm, got_logits, t_s0, t_s1
    torch.cuda.empty_cache()

    report["inv1_teacher_qat_int4"] = {
        "pass": True,
        "load_info": t_info,
        "wikitext2_ood_ppl": round(t_wt_ppl, 3),
        "stage_split_0_24_48_max_diff": stage_split_err,
        "greedy_samples": teacher_samples,
    }
    report["inv4_softcap30_exactness"] = {"pass": True, "cosine": round(softcap_cos, 7), "max_logit_err": round(softcap_err, 6)}

    print("\n=== [INVARIANT 2] Building Rolling 1-Layer Gemma-4-12B ODM V9.1 & Auditing All 328 Matrices ===", flush=True)
    specs = make_gemma4_12b_v9_1_specs(use_mlp_fact_lora=True)
    eng_ref, s_out_ref, eng_buf_ref = [None], [None], [None]
    # Build Student shell (`0.04 GiB` norms/PLE) BEFORE releasing Teacher's `5.8 GiB` QAT layers so single-GPU checks 2..6 run at `~6.9 GiB`!
    student = build_gemma4_rolling_student(
        teacher, snap_dir, eng_ref, s_out_ref, eng_buf_ref,
        inject_layers=ENGRAM_INJECT_48, engram_cat_dim=128, device=device,
    )
    for l in range(48):
        tl = teacher.model.layers[l]
        if hasattr(tl, "self_attn"):
            tl.self_attn.forward = None
        if hasattr(tl, "mlp"):
            tl.mlp.forward = None
        teacher.model.layers[l] = nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()

    engine = Gemma4RollingMonarchEngine(
        specs, teacher=teacher, max_tokens=2048, device=device, dtype=torch.bfloat16,
        rank=0, world_size=1, lr_book=2.0e-4, lr_lens=4.5e-4,
    )
    eng_ref[0] = engine

    vram_before_engram = torch.cuda.memory_allocated()
    engram = DeepSeekSystemRamEngram(canon_map, slots_per_head=131_072, head_dim=64, lr=3.0e-3, rank=0, world_size=1)
    engram_perm_vram_bytes = torch.cuda.memory_allocated() - vram_before_engram
    assert engram_perm_vram_bytes == 0
    prehook_handle = attach_deepseek_engram_prehook(student, engram, eng_buf_ref)

    def _run_inv2_check():
        max_err = 0.0
        cnt = 0
        with torch.no_grad():
            for l in range(48):
                engine.construct_single_layer(l)
                for m in engine.layer_to_buckets[l]:
                    li_loc, kb, _ = m["g2l"][l]
                    M, b, od, idim = m["M"], m["b"], m["out_dim"], m["in_dim"]
                    nbo, nbi = m["nb_out"], m["nb_in"]
                    gv = m["gpu_views"]
                    eye_b = torch.eye(b, device=device, dtype=torch.bfloat16).view(1, b, b)
                    L0 = gv["book"][kb]
                    Lr = torch.roll(L0, shifts=(m["shift_r"], m["shift_c"]), dims=(1, 2))
                    for mi in range(M):
                        A_m = eye_b + gv["A"][li_loc, mi]
                        Bt_m = (eye_b + gv["B"][li_loc, mi]).transpose(-1, -2).contiguous()
                        C_m = gv["C"][li_loc, mi]
                        Dt_m = gv["D"][li_loc, mi].transpose(-1, -2).contiguous()
                        t1 = torch.bmm(A_m, L0[mi].view(nbo, b, idim)).reshape(od, idim)
                        w1 = torch.bmm(t1.view(od, nbi, b).transpose(0, 1), Bt_m).transpose(0, 1).reshape(od, idim)
                        t2 = torch.bmm(C_m, Lr[mi].view(nbo, b, idim)).reshape(od, idim)
                        w2 = torch.bmm(t2.view(od, nbi, b).transpose(0, 1), Dt_m).transpose(0, 1).reshape(od, idim)
                        w_ref = w1 + w2
                        if m["fact_rank"] > 0:
                            w_ref = w_ref + (gv["U"][li_loc, mi] @ gv["V"][li_loc, mi])
                        r0 = m["c0"] + mi * od
                        w_got = engine.get_w_slice(m["slab"], r0, r0 + od, idim)
                        max_err = max(max_err, float((w_ref.float() - w_got.float()).abs().max().item()))
                        cnt += 1
        return cnt, max_err

    hip_1to6 = engine.capture_hip_graphs(range(48))
    print(f"  Captured 48-layer ROCm HIP Graphs (`CUDAGraph`): {hip_1to6}", flush=True)
    checked_matrices, max_recon_err = _run_inv2_check()
    torch.cuda.empty_cache()
    print(f"  Verified {checked_matrices}/328 HIP-Graphed reconstructed matrices across all 48 layers: max_err = {max_recon_err:.8f}", flush=True)
    assert checked_matrices == 328 and max_recon_err <= 2.5e-3
    report["inv2_328_matrix_recon"] = {"pass": True, "hip_graphs": hip_1to6, "matrices_verified": checked_matrices, "max_abs_err": max_recon_err, "engram_permanent_vram_bytes": engram_perm_vram_bytes}

    print("\n=== [INVARIANT 3] On-GPU `gpu_grad_slab` Analytic Backward vs Pure FP32 PyTorch Autograd Reference ===", flush=True)
    saved_master = engine.cpu_master_fp32.clone()
    g_rng = torch.Generator().manual_seed(999)
    for m in engine.buckets_meta:
        cmv = m["cpu_master_views"]
        cmv["A"].normal_(0.0, 0.02, generator=g_rng)
        cmv["B"].normal_(0.0, 0.02, generator=g_rng)
    engine.cpu_param_out_bf16.copy_(engine.cpu_master_fp32.to(torch.bfloat16))
    engine.gpu_param_slab.copy_(engine.cpu_param_out_bf16)

    set_gemma4_ckpt(student, True)
    student.zero_grad(set_to_none=True)
    engine.zero_grad_gpu()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        s_hid = student.model(input_ids=test_ids, use_cache=False).last_hidden_state
        pseudo_target = torch.randn_like(s_hid.float())
        loss_rolling = (s_hid.float() * pseudo_target).mean()
    loss_rolling.backward()
    torch.cuda.synchronize()
    rolling_engram_g = engram.collect_active_unique_grad().detach().cpu().clone()
    del s_hid, pseudo_target, loss_rolling
    student.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

    set_gemma4_ckpt(student, False)
    grad_cosines = {}
    for probe_l in (0, 5):
        captured = {}
        def _cap_fwd(mod, args_in, kwargs_in):
            captured["h_in"] = args_in[0].detach().clone()
            captured["args_rest"] = args_in[1:]
            captured["kwargs"] = dict(kwargs_in)
        hk = student.model.layers[probe_l].register_forward_pre_hook(_cap_fwd, with_kwargs=True)
        try:
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                student.model(input_ids=test_ids, use_cache=False)
        finally:
            hk.remove()

        kw_p = captured["kwargs"]
        g_up = torch.randn_like(captured["h_in"])

        h0_a = captured["h_in"].detach().clone().requires_grad_(True)
        engine.zero_grad_gpu()
        set_gemma4_ckpt(student, True)
        out_a = _unwrap_hid(student.model.layers[probe_l](h0_a, *captured["args_rest"], **kw_p))
        (out_a.float() * g_up.float()).sum().backward()
        torch.cuda.synchronize()
        h0_a_grad_cpu = h0_a.grad.detach().float().cpu()
        del out_a, h0_a
        student.zero_grad(set_to_none=True)

        set_gemma4_ckpt(student, False)
        raw_l = student.model.layers[probe_l].layer
        is_full_p = (probe_l in FULL_LAYERS_8)
        ref_params = {}
        for m in engine.layer_to_buckets[probe_l]:
            li_loc, kb, _ = m["g2l"][probe_l]
            gv = m["gpu_views"]
            ref_params[(m["name"], "book")] = gv["book"][kb].detach().cpu().float().requires_grad_(True)
            for k_l in ("A", "B", "C", "D"):
                ref_params[(m["name"], k_l)] = gv[k_l][li_loc].detach().cpu().float().requires_grad_(True)
            if m["fact_rank"] > 0:
                ref_params[(m["name"], "U")] = gv["U"][li_loc].detach().cpu().float().requires_grad_(True)
                ref_params[(m["name"], "V")] = gv["V"][li_loc].detach().cpu().float().requires_grad_(True)

        def _build_diff_w_cpu(m):
            M, b, od, idim = m["M"], m["b"], m["out_dim"], m["in_dim"]
            nbo, nbi = m["nb_out"], m["nb_in"]
            eye_b = torch.eye(b, dtype=torch.float32).view(1, 1, b, b)
            L0 = ref_params[(m["name"], "book")]
            Lr = torch.roll(L0, shifts=(m["shift_r"], m["shift_c"]), dims=(1, 2))
            A = (eye_b + ref_params[(m["name"], "A")]).reshape(M * nbo, b, b)
            Bt = (eye_b + ref_params[(m["name"], "B")]).transpose(-1, -2).contiguous().reshape(M * nbi, b, b)
            C = ref_params[(m["name"], "C")].reshape(M * nbo, b, b)
            Dt = ref_params[(m["name"], "D")].transpose(-1, -2).contiguous().reshape(M * nbi, b, b)
            t1 = torch.bmm(A, L0.view(M * nbo, b, idim)).view(M, od, nbi, b).permute(0, 2, 1, 3).reshape(M * nbi, od, b)
            w1 = torch.bmm(t1, Bt).view(M, nbi, od, b).permute(0, 2, 1, 3).reshape(M * od, idim)
            t2 = torch.bmm(C, Lr.view(M * nbo, b, idim)).view(M, od, nbi, b).permute(0, 2, 1, 3).reshape(M * nbi, od, b)
            w2 = torch.bmm(t2, Dt).view(M, nbi, od, b).permute(0, 2, 1, 3).reshape(M * od, idim)
            w_tot = w1 + w2
            if m["fact_rank"] > 0:
                w_tot = w_tot + torch.bmm(ref_params[(m["name"], "U")], ref_params[(m["name"], "V")]).reshape(M * od, idim)
            return w_tot

        h0_r = captured["h_in"].detach().cpu().float().requires_grad_(True)
        g_up_cpu = g_up.detach().cpu().float()
        cos_cpu, sin_cpu = kw_p["position_embeddings"][0].detach().cpu().float(), kw_p["position_embeddings"][1].detach().cpu().float()
        from transformers.models.gemma4_unified.modeling_gemma4_unified import apply_rotary_pos_emb

        def _cpu_rmsnorm(x, norm_mod):
            ms = x.pow(2).mean(-1, keepdim=True) + norm_mod.eps
            y = x * torch.pow(ms, -0.5)
            if getattr(norm_mod, "with_scale", True):
                y = y * norm_mod.weight.detach().cpu().float()
            return y

        bmap = {m["name"]: _build_diff_w_cpu(m) for m in engine.layer_to_buckets[probe_l]}
        res = h0_r
        hn = _cpu_rmsnorm(h0_r, raw_l.input_layernorm)
        attn = raw_l.self_attn
        ishp = hn.shape[:-1]
        hshp = (*ishp, -1, attn.head_dim)
        if is_full_p:
            qk = F.linear(hn, torch.cat([bmap["full_q"], bmap["full_k"]], dim=0))
            qr, kr = qk[..., :8192], qk[..., 8192:8704]
            vr = kr
            W_o = bmap["full_o"]
        else:
            qkv = F.linear(hn, torch.cat([bmap["slide_q"], bmap["slide_kv"]], dim=0))
            qr, kr, vr = qkv[..., :4096], qkv[..., 4096:6144], qkv[..., 6144:8192]
            W_o = bmap["slide_o"]
        qs = apply_rotary_pos_emb(_cpu_rmsnorm(qr.view(hshp), attn.q_norm), cos_cpu, sin_cpu, unsqueeze_dim=2).transpose(1, 2)
        ks = apply_rotary_pos_emb(_cpu_rmsnorm(kr.view(hshp), attn.k_norm), cos_cpu, sin_cpu, unsqueeze_dim=2).transpose(1, 2)
        vs = _cpu_rmsnorm(vr.view(hshp), attn.v_norm).transpose(1, 2)
        ao = F.scaled_dot_product_attention(qs, ks, vs, dropout_p=0.0, is_causal=True, scale=attn.scaling, enable_gqa=True)
        ao = F.linear(ao.transpose(1, 2).reshape(*ishp, -1), W_o)
        h_mid = res + _cpu_rmsnorm(ao, raw_l.post_attention_layernorm)
        h_ff = _cpu_rmsnorm(h_mid, raw_l.pre_feedforward_layernorm)
        gu = F.linear(h_ff, bmap["mlp_gu"])
        dn = F.linear(raw_l.mlp.act_fn(gu[..., :15360]) * gu[..., 15360:30720], bmap["mlp_down"])
        out_r = (h_mid + _cpu_rmsnorm(dn, raw_l.post_feedforward_layernorm)) * raw_l.layer_scalar.detach().cpu().float()
        (out_r * g_up_cpu).sum().backward()

        dx_cos = float(F.cosine_similarity(h0_a_grad_cpu.reshape(1, -1), h0_r.grad.detach().float().cpu().reshape(1, -1)).item())
        grad_cosines[f"L{probe_l}_dInput"] = round(dx_cos, 6)
        for m in engine.layer_to_buckets[probe_l]:
            li_loc, kb, _ = m["g2l"][probe_l]
            ggv = m["gpu_grad_views"]
            gb_got = ggv["book"][kb].detach().cpu().float()
            gb_ref = ref_params[(m["name"], "book")].grad.detach().cpu().float()
            grad_cosines[f"L{probe_l}_{m['name']}_book"] = round(float(F.cosine_similarity(gb_got.reshape(1, -1), gb_ref.reshape(1, -1)).item()), 6)
            for k_l in ("A", "B", "C", "D"):
                gl_got = ggv[k_l][li_loc].detach().cpu().float()
                gl_ref = ref_params[(m["name"], k_l)].grad.detach().cpu().float()
                grad_cosines[f"L{probe_l}_{m['name']}_{k_l}"] = round(float(F.cosine_similarity(gl_got.reshape(1, -1), gl_ref.reshape(1, -1)).item()), 6)
            if m["fact_rank"] > 0:
                for k_f in ("U", "V"):
                    gf_got = ggv[k_f][li_loc].detach().cpu().float()
                    gf_ref = ref_params[(m["name"], k_f)].grad.detach().cpu().float()
                    grad_cosines[f"L{probe_l}_{m['name']}_{k_f}"] = round(float(F.cosine_similarity(gf_got.reshape(1, -1), gf_ref.reshape(1, -1)).item()), 6)

        del ref_params, bmap, out_r, h0_r, g_up, captured, kw_p, h0_a_grad_cpu
        student.zero_grad(set_to_none=True)

    min_g_cos = min(grad_cosines.values())
    # Also prove 0.00000000 bit-for-bit parity between captured ROCm `CUDAGraph` backward and Eager backward!
    for v in engine.G_arena.values():
        v.normal_(0.0, 0.01)
    g_arena_bak = {k: v.clone() for k, v in engine.G_arena.items()}
    engine.zero_grad_gpu()
    engine._construct_single_layer_eager(5)
    engine._finish_single_layer_backward_eager(5)
    g_eag_ref = engine.gpu_grad_slab.cpu()
    for k, v in g_arena_bak.items():
        engine.G_arena[k].copy_(v)
    engine.zero_grad_gpu()
    engine.construct_single_layer(5)
    engine.finish_single_layer_backward(5, None)
    hip_vs_eager_bwd_diff = float((g_eag_ref.float() - engine.gpu_grad_slab.cpu().float()).abs().max().item())
    del g_arena_bak, g_eag_ref
    print(f"  Verified {len(grad_cosines)} BF16-FusedRMSNorm analytic-vs-FP32-autograd cosines: min_cos = {min_g_cos:.6f} | HIPGraph-vs-Eager diff = {hip_vs_eager_bwd_diff:.8f}", flush=True)
    assert min_g_cos >= 0.9985 and hip_vs_eager_bwd_diff == 0.0
    engine.zero_grad_gpu()
    engine.cpu_master_fp32.copy_(saved_master)
    engine.cpu_param_out_bf16.copy_(engine.cpu_master_fp32.to(torch.bfloat16))
    engine.gpu_param_slab.copy_(engine.cpu_param_out_bf16)
    del saved_master
    report["inv3_analytic_vs_autograd_grads"] = {
        "pass": True,
        "min_cosine": min_g_cos,
        "hip_graph_vs_eager_bwd_diff": hip_vs_eager_bwd_diff,
        "engram_grad_norm": round(float(rolling_engram_g.norm().item()), 6),
        "all_cosines": grad_cosines,
    }

    print("\n=== [INVARIANT 5 & 6] Bit-Pack Group-64 INT4 Round-Trip (`620.42 MB` Brain = `33.51x` Smaller!) ===", flush=True)
    tmp_ckpt = Path(__file__).parent / "checkpoints" / "smoke_gemma4_12b_test" / "packed_qat_b4_l4_gemma4_12b.pt"
    pack_stats = export_bitpacked_gemma4_v9_1_b4_l4(tmp_ckpt, engine, student, engram, meta={"smoke": True})
    print(f"  Exported Bit-Packed INT4 Brain: {pack_stats}", flush=True)
    engine.set_qat_b4(True)
    engine.construct_single_layer(5)
    w_qat_ref = engine.W_arena["gu"].detach().cpu().clone()
    engine.qat_b4_active = False
    load_bitpacked_gemma4_v9_1_b4_l4(tmp_ckpt, engine, student, engram)
    engine.construct_single_layer(5)
    w_unpacked = engine.W_arena["gu"].detach().cpu().clone()
    roundtrip_err = float((w_qat_ref.float() - w_unpacked.float()).abs().max().item())
    print(f"  Group-64 INT4 QAT -> Disk `.pt` -> Unpack Round-Trip Slab Error = {roundtrip_err:.8f}", flush=True)
    assert roundtrip_err == 0.0
    report["inv5_6_bitpack_b4_l4"] = {"pass": True, "pack_stats": pack_stats, "roundtrip_slab_err": roundtrip_err}

    # Save Checks 1..6 report so parent `smoke_audit` can run Check #7 on 100% clean GPUs (`0.00 GiB` parent HIP context!)
    prehook_handle.remove()
    engram.close()
    engine.shutdown()
    del w_qat_ref, w_unpacked, test_ids, student, engine, teacher, engram
    gc.collect()
    torch.cuda.empty_cache()
    (cache_dir / "_smoke_1to6.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def run_full_smoke_audit_clean_processes(args):
    t_all = time.perf_counter()
    cache_dir = Path(__file__).parent / "cache"
    s16_p = cache_dir / "_smoke_1to6.json"
    if not s16_p.exists():
        env0 = os.environ.copy()
        env0["HIP_VISIBLE_DEVICES"] = "0"
        env0["CUDA_VISIBLE_DEVICES"] = "0"
        env0["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
        cmd_1to6 = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--mode", "smoke_1to6",
            "--vram_cap_gb", str(args.vram_cap_gb),
        ]
        rc = subprocess.call(cmd_1to6, env=env0)
        if rc != 0:
            raise RuntimeError(f"Checks 1..6 subprocess failed with exit code {rc}")
    else:
        print("=== [INVARIANTS 1..6] Loaded Verified Clean Pass from `cache/_smoke_1to6.json` ===", flush=True)

    report = json.loads(s16_p.read_text(encoding="utf-8"))

    print("\n=== [INVARIANT 7] Live 2-GPU Whole-Layer Split (GPU 0: L0..23 | GPU 1: L24..47) 5-Step 1F1B Smoke + 1.29B Internal Audit ===", flush=True)
    launch_dual_gpu_stage_supervisor(args, worker_submode="smoke7")
    smoke7_res = json.loads((cache_dir / "_smoke7_result.json").read_text(encoding="utf-8"))
    inner_telem = smoke7_res["internal_numerical_telemetry"]
    print(f"  [Unified 2-GPU 1.29B Scan] scanned={inner_telem['total_numbers_scanned']:,d} | NaN={inner_telem['nan_tensors']} "
          f"| Inf={inner_telem['inf_tensors']} | zero_std={inner_telem['zero_std_tensors']} | corrupted={inner_telem['corrupted']}", flush=True)
    print(f"  [Live 2-GPU PLE Collision Gates]: {inner_telem['ple_collision_gates']}", flush=True)
    print(f"  [System-RAM Engram]: {inner_telem['system_ram_engram']}", flush=True)
    assert not inner_telem["corrupted"] and inner_telem["zero_std_tensors"] == 0

    report["inv7_2gpu_stage_split_5step_smoke"] = {
        "pass": True,
        **smoke7_res,
        "total_audit_sec": round(time.perf_counter() - t_all, 2),
    }
    out_json = Path(__file__).parent / "gemma4_12b_smoke_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL 7 INVARIANTS PASSED (2-GPU WHOLE-LAYER SPLIT) in {report['inv7_2gpu_stage_split_5step_smoke']['total_audit_sec']}s -> {out_json.name} ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="smoke_audit", choices=["smoke_audit", "smoke_1to6", "tune_vram", "train", "worker"])
    ap.add_argument("--worker_submode", type=str, default="train", choices=["smoke7", "tune", "train"])
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world_size", type=int, default=2)
    ap.add_argument("--shm_json", type=str, default="")
    ap.add_argument("--tag", type=str, default="pilot_v9_1")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--cpu_threads", type=int, default=12)
    ap.add_argument("--vram_cap_gb", type=float, default=13.4)
    ap.add_argument("--lr_book", type=float, default=2.0e-4)
    ap.add_argument("--lr_lens", type=float, default=4.5e-4)
    ap.add_argument("--stage1b_steps", type=int, default=40)
    ap.add_argument("--qat_last_steps", type=int, default=15)
    ap.add_argument("--engram_slots_per_head", type=int, default=131_072)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--eval_every", type=int, default=30)
    ap.add_argument("--eval_step0", type=int, default=1)
    args = ap.parse_args()

    if args.mode == "smoke_audit":
        run_full_smoke_audit_clean_processes(args)
    elif args.mode == "smoke_1to6":
        run_smoke_and_7invariant_audit(args)
    elif args.mode == "tune_vram":
        launch_dual_gpu_stage_supervisor(args, worker_submode="tune")
    elif args.mode == "train":
        launch_dual_gpu_stage_supervisor(args, worker_submode="train")
    elif args.mode == "worker":
        shm_d = json.loads(args.shm_json)
        run_gemma4_2stage_worker(args, shm_names=shm_d)


if __name__ == "__main__":
    main()
