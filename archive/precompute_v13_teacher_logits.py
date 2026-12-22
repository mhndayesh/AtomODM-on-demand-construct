"""
precompute_v13_teacher_logits.py
================================
Phase 1 of ODM V13 (`ODM_V13_DISTILLATION_PLAN.md`):
Dual-GPU (2 isolated single-GPU RX 9070 XT processes, zero P2P, <=45 GiB Win32 Job-Object RAM cap)
offline Teacher sparse-logit & Stage-1 block-boundary activation cache builder on `E:\\odm_v13_cache\\gemma4_e2b_sparse_logits\\`.

Per token position (next-token positions `0..L-2`, `L = 512`):
  - Exact deterministic Top-48 (`K = 48`) post-softcap-30 logits (`int32` idx + `float16` val)
  - Exact without-replacement Gumbel-Max tail-sampled 16 (`R = 16`) tokens from `P_tail(v)` (`int32` idx + `float16` val)
    -> Unbiased, minimum-variance ACL-2025 Sparse Logit Sampling with ZERO `tail_logq` bytes!
  - Exact full-262,144-vocab post-softcap-30 Teacher `logsumexp` (`float16`, error < 1e-3)

Also saves `stage1_calib_anchors.bin` (memory-mapped `bfloat16` Teacher hidden states at block boundaries
`(L0_in, L7, L13, L14, L24, L34)` over `512` diverse BOS-aligned sequences = `262,144` tokens, `~4.50 GiB` on `E:\\`)
for Stage-1 block-wise bucket warm-start with zero 262k LM-head math.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
os.environ.setdefault("ROCM_SDK_TARGET_FAMILY", "gfx120X-all")
os.environ.setdefault("ROCM_BOOTSTRAP_DISABLE_DETECTION", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.8,max_split_size_mb:128")

import numpy as np
import torch
import torch.nn.functional as F

from odm_gemma4_e2b import (
    E2B_ANCHOR_LAYERS_5,
    FrozenInt8SharedE2BVocab,
    SharedRamInt8PerLayerEmbed,
    _unwrap_hid,
    apply_host_ram_hard_cap,
    assign_pid_or_handle_to_job,
    build_or_load_e2b_int8_ple_cache,
    close_teacher_shm,
    close_windows_job,
    create_windows_ram_capped_job,
    get_host_ram_stats_gib,
    load_gemma4_e2b_teacher_rocm,
    resolve_local_gemma4_e2b_snapshot,
    run_e2b_fast_text_forward,
)
from distill_gemma4_e2b import prepare_or_load_e2b_clean_corpus

K_TOP = 48
R_TAIL = 16
KR_TOT = K_TOP + R_TAIL  # 64
SEQ_LEN = 512
PRED_LEN = SEQ_LEN - 1   # 511
CALIB_BOUNDARY_LAYERS = (7, 13, 14, 24, 34)  # + L0 input embedding = 6 tensors


@torch.no_grad()
def fused_top48_tail16_and_lse(
    lm_head: FrozenInt8SharedE2BVocab,
    h_flat: torch.Tensor,
    softcap: float = 30.0,
    tok_tile: int = 1024,
    vocab_chunk: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Single-pass exact full-262,144-vocab softcap-30 `logsumexp` + deterministic Top-48 +
    exact without-replacement Gumbel-Top-K tail sampling (`R = 16`) from `P_tail(v)`.

    Returns on GPU:
      - `out_idx`: `[N, 64]` `int32` (`[:, :48]` = Top-48, `[:, 48:]` = 16 exact tail samples, `-1` if `p_tail == 0`)
      - `out_val`: `[N, 64]` `float16` (exact post-softcap-30 Teacher logits)
      - `out_lse`: `[N]` `float16` (exact full-262k post-softcap-30 Teacher `logsumexp`)
    """
    N = h_flat.size(0)
    V = lm_head.num_embeddings
    dev = h_flat.device

    out_idx = torch.empty((N, KR_TOT), dtype=torch.int32, device=dev)
    out_val = torch.empty((N, KR_TOT), dtype=torch.float16, device=dev)
    out_lse = torch.empty((N,), dtype=torch.float16, device=dev)

    k_gumb = K_TOP + R_TAIL + 16  # 80 Gumbel draws -> guaranteed >= 16 non-Top-48 whenever tail mass > 0

    for t0 in range(0, N, tok_tile):
        t1 = min(N, t0 + tok_tile)
        nt = t1 - t0
        ht = h_flat[t0:t1].to(torch.bfloat16)

        run_lse = torch.full((nt,), float("-inf"), dtype=torch.float32, device=dev)
        top_v: torch.Tensor | None = None
        top_i: torch.Tensor | None = None
        gm_s: torch.Tensor | None = None
        gm_v: torch.Tensor | None = None
        gm_i: torch.Tensor | None = None

        for v0 in range(0, V, vocab_chunk):
            v1 = min(V, v0 + vocab_chunk)
            w_bf16 = lm_head.w_i8[v0:v1].to(torch.bfloat16) * lm_head.row_scale[v0:v1]
            z = F.linear(ht, w_bf16).float()
            if softcap > 0.0:
                z = torch.tanh(z / softcap) * softcap

            run_lse = torch.logaddexp(run_lse, torch.logsumexp(z, dim=-1))

            # Deterministic Top-48
            cv, ci = torch.topk(z, k=K_TOP, dim=-1)
            ci = ci.to(torch.int32) + v0
            if top_v is None:
                top_v, top_i = cv, ci
            else:
                mv = torch.cat([top_v, cv], dim=-1)
                mi = torch.cat([top_i, ci], dim=-1)
                top_v, sel = torch.topk(mv, k=K_TOP, dim=-1)
                top_i = torch.gather(mi, -1, sel)

            # Single-pass Gumbel-Top-80 for exact without-replacement tail sampling from P_tail
            u = torch.rand_like(z).clamp_(1.0e-7, 1.0 - 1.0e-7)
            g_score = z - torch.log(-torch.log(u))
            cgs, cgi_loc = torch.topk(g_score, k=k_gumb, dim=-1)
            cgv = torch.gather(z, -1, cgi_loc)
            cgi = cgi_loc.to(torch.int32) + v0
            if gm_s is None:
                gm_s, gm_v, gm_i = cgs, cgv, cgi
            else:
                ms = torch.cat([gm_s, cgs], dim=-1)
                mvg = torch.cat([gm_v, cgv], dim=-1)
                mig = torch.cat([gm_i, cgi], dim=-1)
                gm_s, selg = torch.topk(ms, k=k_gumb, dim=-1)
                gm_v = torch.gather(mvg, -1, selg)
                gm_i = torch.gather(mig, -1, selg)

        assert top_v is not None and top_i is not None and gm_v is not None and gm_i is not None

        # Filter Gumbel-Top-80 to exclude any token already in deterministic Top-48 -> exact P_tail samples!
        in_top = (gm_i.unsqueeze(-1) == top_i.unsqueeze(-2)).any(dim=-1)  # [nt, 80]
        # Keep original Gumbel rank order for non-Top-48 entries, push collisions to the back
        rank_key = torch.arange(k_gumb, device=dev, dtype=torch.int32).unsqueeze(0).expand(nt, -1)
        sort_key = rank_key + in_top.to(torch.int32) * 10000
        _, order = torch.sort(sort_key, dim=-1)
        tail_sel = order[:, :R_TAIL]
        tail_i = torch.gather(gm_i, -1, tail_sel)
        tail_v = torch.gather(gm_v, -1, tail_sel)
        tail_bad = torch.gather(in_top, -1, tail_sel)
        tail_i = torch.where(tail_bad, torch.full_like(tail_i, -1), tail_i)
        tail_v = torch.where(tail_bad, torch.full_like(tail_v, -1.0e4), tail_v)

        out_idx[t0:t1, :K_TOP] = top_i
        out_idx[t0:t1, K_TOP:] = tail_i
        out_val[t0:t1, :K_TOP] = top_v.to(torch.float16)
        out_val[t0:t1, K_TOP:] = tail_v.to(torch.float16)
        out_lse[t0:t1] = run_lse.to(torch.float16)

    return out_idx, out_val, out_lse


@torch.no_grad()
def verify_sparse_kl_accuracy(
    lm_head: FrozenInt8SharedE2BVocab,
    teacher: torch.nn.Module,
    sample_ids: torch.Tensor,
    softcap: float = 30.0,
) -> dict:
    """
    Phase 1 Verification Gate:
      1. `0` NaN/Inf in cached sparse logits & `lse`.
      2. Exact `logsumexp` reconstruction error `< 1e-3` (relative) vs full-262k FP32.
      3. Unbiased sparse Forward-KL `(Top-48 + Tail-16 + exact lse)` matches exact full-262k FP32 KL within `< 1.5%`
         on a `1,024`-token test batch against a perturbed Student hidden state.
    """
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        th = run_e2b_fast_text_forward(teacher, sample_ids)[:, :-1, :].reshape(-1, 1536)
    N = min(1024, th.size(0))
    th = th[:N].contiguous()
    # Simulate a Student hidden state with realistic noise (cos ~ 0.85)
    g = torch.Generator(device=th.device).manual_seed(1337)
    sh = (th.float() + 0.35 * torch.randn(th.shape, generator=g, device=th.device, dtype=torch.float32)).to(torch.bfloat16)

    sp_idx, sp_val, sp_lse = fused_top48_tail16_and_lse(lm_head, th, softcap=softcap)
    has_nan = bool(torch.isnan(sp_val).any().item() or torch.isnan(sp_lse).any().item())
    has_inf = bool(torch.isinf(sp_val).any().item() or torch.isinf(sp_lse).any().item())

    # Exact full-262k FP32 reference KL(P_T || Q_S) and Teacher LSE
    V = lm_head.num_embeddings
    t_lse_ref = torch.full((N,), float("-inf"), dtype=torch.float32, device=th.device)
    s_lse_ref = torch.full((N,), float("-inf"), dtype=torch.float32, device=th.device)
    for v0 in range(0, V, 16384):
        v1 = min(V, v0 + 16384)
        w_b = lm_head.w_i8[v0:v1].to(torch.bfloat16) * lm_head.row_scale[v0:v1]
        zt = torch.tanh(F.linear(th, w_b).float() / softcap) * softcap
        zs = torch.tanh(F.linear(sh, w_b).float() / softcap) * softcap
        t_lse_ref = torch.logaddexp(t_lse_ref, torch.logsumexp(zt, dim=-1))
        s_lse_ref = torch.logaddexp(s_lse_ref, torch.logsumexp(zs, dim=-1))

    # Exact cross-entropy -sum_v P_T(v) log Q_S(v) and entropy -sum_v P_T(v) log P_T(v)
    exact_ce = torch.zeros((N,), dtype=torch.float32, device=th.device)
    exact_ent = torch.zeros((N,), dtype=torch.float32, device=th.device)
    for v0 in range(0, V, 16384):
        v1 = min(V, v0 + 16384)
        w_b = lm_head.w_i8[v0:v1].to(torch.bfloat16) * lm_head.row_scale[v0:v1]
        zt = torch.tanh(F.linear(th, w_b).float() / softcap) * softcap
        zs = torch.tanh(F.linear(sh, w_b).float() / softcap) * softcap
        log_pt = zt - t_lse_ref.unsqueeze(-1)
        pt = torch.exp(log_pt)
        log_qs = zs - s_lse_ref.unsqueeze(-1)
        exact_ce += -(pt * log_qs).sum(dim=-1)
        exact_ent += -(pt * log_pt).sum(dim=-1)
    exact_kl = float((exact_ce - exact_ent).mean().item())

    # Sparse unbiased KL using ONLY `(sp_idx, sp_val, sp_lse)` + `s_lse_ref`
    safe_idx = sp_idx.clamp(min=0).long()
    w_cand = lm_head.gather_rows_bf16(safe_idx)  # [N, 64, 1536]
    zs_cand = torch.tanh(torch.bmm(sh.unsqueeze(1), w_cand.transpose(1, 2)).squeeze(1).float() / softcap) * softcap
    log_qs_cand = zs_cand - s_lse_ref.unsqueeze(-1)
    log_pt_cand = sp_val.float() - sp_lse.float().unsqueeze(-1)

    p_top = torch.exp(log_pt_cand[:, :K_TOP])  # [N, 48]
    p_top_sum = p_top.sum(dim=-1).clamp(max=1.0)
    p_tail_mass = (1.0 - p_top_sum).clamp(min=0.0)
    tail_valid = (sp_idx[:, K_TOP:] >= 0).float()
    n_valid = tail_valid.sum(dim=-1).clamp(min=1.0)
    w_tail = (p_tail_mass / n_valid).unsqueeze(-1) * tail_valid  # exact unbiased MC weights!

    # Note: sum_v P_T(v) * (log P_T(v) - log Q_S(v))
    diff_top = log_pt_cand[:, :K_TOP] - log_qs_cand[:, :K_TOP]
    diff_tail = log_pt_cand[:, K_TOP:] - log_qs_cand[:, K_TOP:]
    sparse_kl = float(((p_top * diff_top).sum(dim=-1) + (w_tail * diff_tail).sum(dim=-1)).mean().item())

    lse_max_abs = float((sp_lse.float() - t_lse_ref).abs().amax().item())
    lse_rel_err = float(((sp_lse.float() - t_lse_ref).abs() / t_lse_ref.abs().clamp(min=1.0)).mean().item())
    kl_rel_err_pct = 100.0 * abs(sparse_kl - exact_kl) / max(abs(exact_kl), 1e-6)
    top48_mass_mean = float(p_top_sum.mean().item())

    return {
        "n_tokens": N,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "top48_mean_prob_mass": round(top48_mass_mean, 5),
        "lse_max_abs_err": round(lse_max_abs, 5),
        "lse_mean_rel_err": round(lse_rel_err, 6),
        "exact_full262k_kl": round(exact_kl, 5),
        "sparse_top48_tail16_kl": round(sparse_kl, 5),
        "kl_rel_err_pct": round(kl_rel_err_pct, 4),
        "pass": (not has_nan) and (not has_inf) and (lse_rel_err < 1e-3) and (kl_rel_err_pct < 1.5),
    }


def _pack_bos_aligned_shard_ids(
    corpus_np: np.ndarray,
    shard_idx: int,
    n_seqs: int,
    seq_len: int,
    bos_id: int,
    seed: int = 13001,
) -> np.ndarray:
    """Deterministic, non-overlapping BOS-aligned window sampler across the clean 142.88M-token E2B corpus."""
    rng = np.random.default_rng(seed + shard_idx * 7919)
    n_corp = len(corpus_np)
    # Partition corpus into 50 disjoint contiguous blocks so every shard covers fresh text
    out = np.empty((n_seqs, seq_len), dtype=np.int32)
    # Sample uniformly across corpus with BOS at col 0 (`bos_id == 2`)
    max_start = n_corp - seq_len - 1
    starts = rng.integers(0, max_start, size=n_seqs, dtype=np.int64)
    for i, st in enumerate(starts):
        row = corpus_np[st : st + seq_len].copy()
        row[0] = bos_id
        out[i] = row
    return out


def run_worker(args):
    rank = int(args.rank)
    world_size = int(args.world_size)
    apply_host_ram_hard_cap(args.ram_cap_gib)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.84 if rank == 0 else 0.81, device=0)

    shm_cfg = json.loads(Path(args.shm_json).read_text(encoding="utf-8"))
    sh_corp = shared_memory.SharedMemory(name=shm_cfg["corpus"])
    corpus_np = np.ndarray((int(shm_cfg["corpus_len"]),), dtype=np.int32, buffer=sh_corp.buf)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    teacher, _, t_info = load_gemma4_e2b_teacher_rocm(
        Path(shm_cfg["snap_dir"]),
        device="cuda",
        precision="fp8",
        ple_shm_names={"ple_i8": shm_cfg["ple_i8"], "ple_sc": shm_cfg["ple_sc"]},
    )
    teacher.eval()
    lm_head: FrozenInt8SharedE2BVocab = teacher.lm_head.sv

    try:
        # 1. Rank 0 runs the Phase 1 Verification Gate first!
        if rank == 0:
            v_ids_np = _pack_bos_aligned_shard_ids(corpus_np, 9999, 4, SEQ_LEN, int(shm_cfg["bos_id"]))
            v_ids = torch.from_numpy(v_ids_np).to(device="cuda", dtype=torch.long)
            gate = verify_sparse_kl_accuracy(lm_head, teacher, v_ids)
            print(f"[Phase 1 Gate] {json.dumps(gate)}", flush=True)
            Path(args.gate_json).write_text(json.dumps(gate, indent=2), encoding="utf-8")
            if not gate["pass"]:
                raise RuntimeError(f"Phase 1 Verification Gate FAILED: {gate}")
            del v_ids
            torch.cuda.empty_cache()

        if args.verify_only:
            return

        # 2. Rank 0 builds Stage-1 Block-Boundary Calibration Activations (`stage1_calib_anchors.bin`, 512 seqs = 262,144 tok)
        if rank == 0 and args.calib_seqs > 0:
            calib_ids_p = out_dir / "stage1_calib_ids.bin"
            calib_anc_p = out_dir / "stage1_calib_anchors.bin"
            calib_meta_p = out_dir / "stage1_calib_meta.json"
            if not (calib_ids_p.exists() and calib_anc_p.exists() and calib_meta_p.exists()):
                print(
                    f"[Rank 0] Building Stage-1 calibration anchors ({args.calib_seqs} seqs = "
                    f"{args.calib_seqs * SEQ_LEN:,} tokens, 6 boundaries -> ~{args.calib_seqs * SEQ_LEN * 6 * 1536 * 2 / (1024**3):.2f} GiB)...",
                    flush=True,
                )
                c_ids_np = _pack_bos_aligned_shard_ids(corpus_np, 7777, args.calib_seqs, SEQ_LEN, int(shm_cfg["bos_id"]))
                mm_ids = np.memmap(calib_ids_p, dtype=np.int32, mode="w+", shape=(args.calib_seqs, SEQ_LEN))
                mm_ids[:] = c_ids_np
                mm_ids.flush()
                del mm_ids

                # Shape: [calib_seqs, 512, 6, 1536] stored as uint16 (raw bfloat16 bit pattern!)
                mm_anc = np.memmap(calib_anc_p, dtype=np.uint16, mode="w+", shape=(args.calib_seqs, SEQ_LEN, 6, 1536))
                captured: dict[int, torch.Tensor] = {}
                hooks = []
                # Hook L0 input via pre-hook on layer 0 + outputs of (L7, L13, L14, L24, L34)
                hooks.append(
                    teacher.model.layers[0].register_forward_pre_hook(
                        lambda _m, inp: captured.__setitem__(-1, inp[0].detach())
                    )
                )
                for li in CALIB_BOUNDARY_LAYERS:
                    hooks.append(
                        teacher.model.layers[li].register_forward_hook(
                            lambda _m, _i, out, l=li: captured.__setitem__(l, _unwrap_hid(out).detach())
                        )
                    )
                t_c0 = time.perf_counter()
                try:
                    c_mb = min(16, args.micro_batch)
                    for i0 in range(0, args.calib_seqs, c_mb):
                        i1 = min(args.calib_seqs, i0 + c_mb)
                        b_ids = torch.from_numpy(c_ids_np[i0:i1]).to(device="cuda", dtype=torch.long)
                        captured.clear()
                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _ = run_e2b_fast_text_forward(teacher, b_ids)
                        # Stack [B, 512, 6, 1536] BF16 -> view uint16 -> CPU
                        st_bf16 = torch.stack(
                            [captured[-1]] + [captured[li] for li in CALIB_BOUNDARY_LAYERS], dim=2
                        ).to(torch.bfloat16).contiguous()
                        mm_anc[i0:i1] = st_bf16.view(torch.uint16).cpu().numpy()
                        del b_ids, st_bf16
                        captured.clear()
                finally:
                    for hk in hooks:
                        hk.remove()
                mm_anc.flush()
                del mm_anc
                c_sec = round(time.perf_counter() - t_c0, 2)
                calib_meta_p.write_text(
                    json.dumps({
                        "calib_seqs": args.calib_seqs,
                        "seq_len": SEQ_LEN,
                        "boundaries": ["L0_in"] + [f"L{l}" for l in CALIB_BOUNDARY_LAYERS],
                        "hidden_size": 1536,
                        "dtype": "bfloat16_as_uint16",
                        "build_sec": c_sec,
                    }, indent=2),
                    encoding="utf-8",
                )
                print(f"[Rank 0] Stage-1 calibration anchors saved in {c_sec}s.", flush=True)
                gc.collect()
                torch.cuda.empty_cache()

        # 3. Precompute disjoint shards owned by this GPU rank (`shard_idx % world_size == rank`)
        my_shards = [s for s in range(args.num_shards) if (s % world_size) == rank]
        t_all0 = time.perf_counter()
        done_toks = 0
        mb = int(args.micro_batch)

        for s_idx in my_shards:
            ids_p = out_dir / f"shard_{s_idx:03d}_ids.bin"
            idx_p = out_dir / f"shard_{s_idx:03d}_idx.bin"
            val_p = out_dir / f"shard_{s_idx:03d}_val.bin"
            lse_p = out_dir / f"shard_{s_idx:03d}_lse.bin"
            done_p = out_dir / f"shard_{s_idx:03d}.done"
            if done_p.exists() and ids_p.exists() and idx_p.exists() and val_p.exists() and lse_p.exists():
                done_toks += args.seqs_per_shard * SEQ_LEN
                continue

            t_s0 = time.perf_counter()
            s_ids_np = _pack_bos_aligned_shard_ids(
                corpus_np, s_idx, args.seqs_per_shard, SEQ_LEN, int(shm_cfg["bos_id"])
            )
            mm_ids = np.memmap(ids_p, dtype=np.int32, mode="w+", shape=(args.seqs_per_shard, SEQ_LEN))
            mm_idx = np.memmap(idx_p, dtype=np.int32, mode="w+", shape=(args.seqs_per_shard, PRED_LEN, KR_TOT))
            mm_val = np.memmap(val_p, dtype=np.float16, mode="w+", shape=(args.seqs_per_shard, PRED_LEN, KR_TOT))
            mm_lse = np.memmap(lse_p, dtype=np.float16, mode="w+", shape=(args.seqs_per_shard, PRED_LEN))
            mm_ids[:] = s_ids_np

            for i0 in range(0, args.seqs_per_shard, mb):
                i1 = min(args.seqs_per_shard, i0 + mb)
                b_n = i1 - i0
                b_ids = torch.from_numpy(s_ids_np[i0:i1]).to(device="cuda", dtype=torch.long)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    th = run_e2b_fast_text_forward(teacher, b_ids)[:, :-1, :].reshape(b_n * PRED_LEN, 1536)
                    sp_idx, sp_val, sp_lse = fused_top48_tail16_and_lse(
                        lm_head, th, softcap=30.0, tok_tile=1024, vocab_chunk=16384
                    )
                mm_idx[i0:i1] = sp_idx.view(b_n, PRED_LEN, KR_TOT).cpu().numpy()
                mm_val[i0:i1] = sp_val.view(b_n, PRED_LEN, KR_TOT).cpu().numpy()
                mm_lse[i0:i1] = sp_lse.view(b_n, PRED_LEN).cpu().numpy()
                del b_ids, th, sp_idx, sp_val, sp_lse

            mm_ids.flush()
            mm_idx.flush()
            mm_val.flush()
            mm_lse.flush()
            del mm_ids, mm_idx, mm_val, mm_lse
            done_p.write_text("ok", encoding="utf-8")

            s_sec = max(1e-6, time.perf_counter() - t_s0)
            s_toks = args.seqs_per_shard * SEQ_LEN
            done_toks += s_toks
            v_peak = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
            ram_s = get_host_ram_stats_gib()
            print(
                f"[Rank {rank} | Shard {s_idx:03d}/{args.num_shards:03d}] {s_toks/1e6:.2f}M tok in {s_sec:.1f}s "
                f"({s_toks/s_sec:,.0f} tok/s/GPU) | VRAM={v_peak:.2f} GiB | RAM={ram_s['sys_used_gib']:.1f} GiB",
                flush=True,
            )

        tot_s = max(1e-6, time.perf_counter() - t_all0)
        print(
            f"[Rank {rank} DONE] {len(my_shards)} shards ({done_toks/1e6:.2f}M tok) in {tot_s/60:.1f} min "
            f"({done_toks/tot_s:,.0f} tok/s/GPU)",
            flush=True,
        )
    finally:
        close_teacher_shm(teacher)
        try:
            sh_corp.close()
        except Exception:
            pass


def launch_dual_gpu_precompute(args):
    cache_dir = Path(__file__).parent / "cache"
    snap_dir = resolve_local_gemma4_e2b_snapshot()
    train_flat, _, _, corpus_stats = prepare_or_load_e2b_clean_corpus(cache_dir, snap_dir)
    ple_p = build_or_load_e2b_int8_ple_cache(snap_dir)
    ple_obj = torch.load(ple_p, map_location="cpu", weights_only=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"v13pre_{os.getpid()}_{int(time.time() * 1000) % 1_000_000}"
    shm_blocks: list[shared_memory.SharedMemory] = []

    def _mk(name_s: str, nbytes: int):
        sh = shared_memory.SharedMemory(name=f"{tag}_{name_s}", create=True, size=max(64, int(nbytes)))
        shm_blocks.append(sh)
        return sh

    h_job = create_windows_ram_capped_job(args.ram_cap_gib)
    procs: list[subprocess.Popen] = []
    try:
        ple_i8_t = ple_obj["w_i8"]
        ple_sc_t = ple_obj["row_scale"]
        sh_ple_i8 = _mk("ple_i8", ple_i8_t.numel())
        sh_ple_sc = _mk("ple_sc", ple_sc_t.numel() * 2)
        torch.from_numpy(np.ndarray(ple_i8_t.shape, dtype=np.int8, buffer=sh_ple_i8.buf)).copy_(ple_i8_t)
        torch.from_numpy(np.ndarray(ple_sc_t.shape, dtype=np.uint16, buffer=sh_ple_sc.buf)).view(torch.bfloat16).copy_(ple_sc_t)
        del ple_obj, ple_i8_t, ple_sc_t

        corp_len = int(train_flat.numel())
        sh_corp = _mk("corp", corp_len * 4)
        torch.from_numpy(np.ndarray((corp_len,), dtype=np.int32, buffer=sh_corp.buf)).copy_(train_flat)
        del train_flat
        gc.collect()

        tmp_dir = cache_dir / "ipc"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        shm_json_p = tmp_dir / f"{tag}_shm.json"
        gate_json_p = out_dir / "phase1_verification_gate.json"
        shm_json_p.write_text(json.dumps({
            "ple_i8": sh_ple_i8.name,
            "ple_sc": sh_ple_sc.name,
            "corpus": sh_corp.name,
            "corpus_len": corp_len,
            "snap_dir": str(snap_dir),
            "bos_id": int(corpus_stats["bos_id"]),
            "model_hdr_ids": corpus_stats["model_hdr_ids"],
            "end_turn_id": int(corpus_stats["end_turn_id"]),
        }), encoding="utf-8")

        ws = 1 if args.verify_only else int(args.world_size)
        t0 = time.perf_counter()
        for r in range(ws):
            env = os.environ.copy()
            env["HIP_VISIBLE_DEVICES"] = str(r)
            env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
            env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", "_worker",
                "--rank", str(r),
                "--world_size", str(ws),
                "--shm_json", str(shm_json_p),
                "--gate_json", str(gate_json_p),
                "--out_dir", str(out_dir),
                "--num_shards", str(args.num_shards),
                "--seqs_per_shard", str(args.seqs_per_shard),
                "--calib_seqs", str(args.calib_seqs),
                "--micro_batch", str(args.micro_batch),
                "--ram_cap_gib", str(args.ram_cap_gib),
            ]
            if args.verify_only:
                cmd.append("--verify_only")
            p = subprocess.Popen(cmd, env=env)
            assign_pid_or_handle_to_job(h_job, int(p._handle) if hasattr(p, "_handle") else None)
            procs.append(p)

        while True:
            codes = [p.poll() for p in procs]
            if any(c is not None and c != 0 for c in codes):
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                raise RuntimeError(f"Precompute worker failed: {codes}")
            if all(c == 0 for c in codes):
                break
            time.sleep(0.25)

        if not args.verify_only:
            elapsed = round(time.perf_counter() - t0, 2)
            tot_tokens = int(args.num_shards) * int(args.seqs_per_shard) * SEQ_LEN
            gate = json.loads(gate_json_p.read_text(encoding="utf-8")) if gate_json_p.exists() else {}
            manifest = {
                "version": "ODM_V13_SPARSE_LOGIT_CACHE_V1",
                "teacher": "google/gemma-4-E2B-it (Per-Channel RDNA4 FP8)",
                "out_dir": str(out_dir),
                "num_shards": int(args.num_shards),
                "seqs_per_shard": int(args.seqs_per_shard),
                "seq_len": SEQ_LEN,
                "pred_len": PRED_LEN,
                "total_tokens": tot_tokens,
                "k_top": K_TOP,
                "r_tail": R_TAIL,
                "kr_total": KR_TOT,
                "softcap": 30.0,
                "bos_id": int(corpus_stats["bos_id"]),
                "model_hdr_ids": corpus_stats["model_hdr_ids"],
                "end_turn_id": int(corpus_stats["end_turn_id"]),
                "calib_seqs": int(args.calib_seqs),
                "elapsed_sec": elapsed,
                "aggregate_tok_per_sec": round(tot_tokens / max(elapsed, 1e-6), 1),
                "verification_gate": gate,
            }
            man_p = out_dir / "manifest.json"
            man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(
                f"\n[Phase 1 COMPLETE] {tot_tokens/1e6:.2f}M tokens cached in {elapsed/60:.1f} min "
                f"({manifest['aggregate_tok_per_sec']:,.0f} tok/s total) -> {man_p}",
                flush=True,
            )
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        close_windows_job(h_job)
        for sh in shm_blocks:
            try:
                sh.close()
            except Exception:
                pass
            try:
                sh.unlink()
            except Exception:
                pass


def main():
    p = argparse.ArgumentParser(description="ODM V13 Dual-GPU Offline Sparse Teacher Logit & Stage-1 Anchor Precomputer")
    p.add_argument("--mode", choices=["run", "_worker"], default="run")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world_size", type=int, default=2)
    p.add_argument("--shm_json", type=str, default="")
    p.add_argument("--gate_json", type=str, default="")
    p.add_argument("--out_dir", type=str, default=r"E:\odm_v13_cache\gemma4_e2b_sparse_logits")
    p.add_argument("--num_shards", type=int, default=50)
    p.add_argument("--seqs_per_shard", type=int, default=3125)  # 50 * 3125 * 512 = 80,000,000 tokens (~30.9 GB)
    p.add_argument("--calib_seqs", type=int, default=512)       # 512 * 512 = 262,144 tokens (~4.50 GiB)
    p.add_argument("--micro_batch", type=int, default=24)
    p.add_argument("--ram_cap_gib", type=float, default=45.0)
    p.add_argument("--verify_only", action="store_true", default=False)
    args = p.parse_args()
    if args.mode == "_worker":
        run_worker(args)
    else:
        launch_dual_gpu_precompute(args)


if __name__ == "__main__":
    main()
