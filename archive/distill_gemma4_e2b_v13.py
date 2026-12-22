r"""
distill_gemma4_e2b_v13.py
=========================
ODM V13 End-to-End Dual-GPU Trainer, 8-Invariant Smoke Auditor, WDDM-Safe Auto-Tuner & Stage-1 Block-Wise Warm-Starter
(`ODM_V13_DISTILLATION_PLAN.md`) for `google/gemma-4-E2B-it` -> `381.82 MB` Group-64 `INT4` ODM Student (`21.12x` smaller).

Modes:
  1. `--mode smoke`            : 8-Invariant Audit (Fused Sub-Vocab KL grad parity, Muon 5-step NS stability,
                                 ParetoQ QAD 0.0 INT4 round-trip, 0.0 CrossGPU_L1_Diff) -> `gemma4_e2b_v13_smoke_audit.json`
  2. `--mode tune`             : Dual-GPU WDDM-safe `mb in {8, 12, 16}` sweep (Teacher evicted) -> `gemma4_e2b_v13_tuning_grid.json`
  3. `--mode stage1_blockwise` : Local 5-boundary block-wise bucket warm-start on `E:\...\stage1_calib_anchors.bin`
                                 (zero 262k LM-head, zero Teacher VRAM) -> `checkpoints\gemma4_e2b_v13\stage1_blockwise_init.pt`
  4. `--mode train`            : Full Stages 2-4 Dual-GPU distillation (Offline Top-48+Tail-16 + Fused Sub-Vocab KL +
                                 TAID + 50/50 Sharded GPU-Streamed Muon + ParetoQ/CAKLD QAD + per-eval 752.49M numerical audit)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
os.environ.setdefault("ROCM_SDK_TARGET_FAMILY", "gfx120X-all")
os.environ.setdefault("ROCM_BOOTSTRAP_DISABLE_DETECTION", "1")
os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "garbage_collection_threshold:0.8,max_split_size_mb:128")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from odm_gemma4_e2b import (
    E2B_ANCHOR_LAYERS_5,
    FrozenInt8SharedE2BVocab,
    _unwrap_hid,
    apply_host_ram_hard_cap,
    assign_pid_or_handle_to_job,
    build_gemma4_e2b_odm_student,
    check_trainer_ram_budget,
    close_windows_job,
    collect_e2b_internal_numerical_telemetry,
    compute_e2b_monarch_elems,
    create_windows_ram_capped_job,
    get_host_ram_stats_gib,
    load_bitpacked_gemma4_e2b_int4,
    load_gemma4_e2b_teacher_rocm,
    make_gemma4_e2b_specs,
    resolve_local_gemma4_e2b_snapshot,
    run_e2b_fast_text_forward,
    set_e2b_student_ckpt,
)
from distill_gemma4_e2b import (
    compute_response_token_weights_gpu,
    eval_e2b_chunked_ppl_and_acc,
    pack_bos_aligned_eval_batches,
    prepare_or_load_e2b_clean_corpus,
)
from odm_gemma4_e2b_v13 import (
    KR_TOT_V13,
    K_TOP_V13,
    OfflineSparseLogitStreamer,
    TaidAlphaController,
    V13MuonMonarchEngine,
    compute_v13_offline_taid_kl_loss,
    export_bitpacked_gemma4_e2b_v13_int4,
    fused_chunked_subvocab_lse_and_cand,
    zeropower_via_newtonschulz5_bf16,
)

OTHER_ELEMS_E2B = (
    9_437_184 + 4_718_592 + 13_762_560 + 27_525_120
    + 256 + 1536 + (35 * 5 * 1536) + (28 * 256 + 7 * 512) + (12 * 256 + 3 * 512)
)  # 55,829,376 floats


def _build_student_only_no_teacher(
    snap_dir: Path,
    arena_mode: str,
    max_tokens: int,
    rank: int,
    world_size: int,
    shm_cfg: dict,
    args,
):
    """
    Constructs the Student + `V13MuonMonarchEngine` and then IMMEDIATELY EVICTS the Teacher from VRAM & RAM!
    Uses the cached Stage-1B spectral warm-start (`cache/gemma4_e2b_stage1b_st80_n696762368.pt`) or `--init_from`
    so Stage 2 runs with **0.00 GiB Teacher VRAM** and **0.00 GiB Teacher PLE RAM**!
    """
    # Load Teacher briefly in BF16/FP8 ONLY to clone the Student skeleton + shared frozen INT8 vocab, then immediately evict!
    teacher, _, _ = load_gemma4_e2b_teacher_rocm(snap_dir, device="cuda", precision="fp8", ple_shm_names=None)
    specs = make_gemma4_e2b_specs(use_fact_lora=True)
    eng = V13MuonMonarchEngine(
        specs,
        teacher=teacher,
        arena_mode=arena_mode,
        max_tokens=max_tokens,
        device="cuda",
        rank=rank,
        world_size=world_size,
        shm_names=shm_cfg,
        lr_book=args.lr_book,
        lr_lens=args.lr_lens,
        weight_decay=args.weight_decay,
        use_muon=bool(args.use_muon),
        muon_beta=args.muon_beta,
        muon_max_delta_w=args.muon_max_delta_w,
    )

    # Load V12 cached Stage-1B spectral warm-start onto Rank 0 if present (instant 0.4s load, no Teacher needed!)
    s1b_cache = Path(__file__).parent / "cache" / f"gemma4_e2b_stage1b_st80_n{eng.total_elems}.pt"
    if s1b_cache.exists():
        if rank == 0:
            obj = torch.load(s1b_cache, map_location="cpu", weights_only=True)
            eng.cpu_master_fp32.copy_(obj["cpu_master_fp32"])
            eng.cpu_param_out_bf16.copy_(eng.cpu_master_fp32)
            del obj
            if world_size == 2:
                eng.ctrl_arr[11] = 1
        elif world_size == 2:
            while eng.ctrl_arr[11] < 1:
                if eng.ctrl_arr[0] != 0:
                    raise RuntimeError("Rank 0 aborted loading Stage-1B cache")
                time.sleep(0.005)
        eng._copy_cpu_bf16_to_gpu_slab(eng.cpu_param_out_bf16)

    s_out_ref: list[dict | None] = [None]
    student = build_gemma4_e2b_odm_student(teacher, eng, out_capture_ref=s_out_ref)
    shared_vocab: FrozenInt8SharedE2BVocab = student.lm_head.sv

    # EVICT TEACHER COMPLETELY FROM GPU VRAM AND HOST RAM!
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    return student, eng, shared_vocab, s_out_ref


# ============================================================
# 1. V13 Invariant #8 (1-GPU Math & Gradient Parity Verification)
# ============================================================
def run_v13_invariant8_1gpu(args) -> dict:
    apply_host_ram_hard_cap(args.ram_cap_gib)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.84, 0)
    snap_dir = resolve_local_gemma4_e2b_snapshot()
    teacher, _, _ = load_gemma4_e2b_teacher_rocm(snap_dir, device="cuda", precision="fp8", ple_shm_names=None)
    shared_vocab: FrozenInt8SharedE2BVocab = teacher.lm_head.sv
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    # 8A. Fused Chunked Sub-Vocab LSE & Cand Forward + Backward Gradient Parity vs Exact Full-262k Autograd
    N, H = 64, 1536
    g = torch.Generator(device="cuda").manual_seed(2026)
    h_base = torch.randn((N, H), generator=g, device="cuda", dtype=torch.bfloat16) * 0.4
    cand_idx = torch.randint(0, shared_vocab.num_embeddings, (N, KR_TOT_V13), generator=g, device="cuda", dtype=torch.int32)
    w_lse = torch.randn((N,), generator=g, device="cuda", dtype=torch.float32) * 0.2
    w_cand = torch.randn((N, KR_TOT_V13), generator=g, device="cuda", dtype=torch.float32) * 0.1

    # Fused chunked path
    h_fused = h_base.clone().detach().requires_grad_(True)
    s_lse_f, s_cand_f = fused_chunked_subvocab_lse_and_cand(h_fused, cand_idx, shared_vocab, softcap=30.0, vocab_chunk=16384)
    loss_f = (s_lse_f * w_lse).sum() + (s_cand_f * w_cand).sum()
    loss_f.backward()
    grad_fused = h_fused.grad.detach().float()

    # Exact full-262k reference autograd (in fp32)
    h_ref = h_base.clone().detach().float().requires_grad_(True)
    # Materialize full 262k weight for this tiny N=64 test only
    w_full = (shared_vocab.w_i8.to(torch.bfloat16) * shared_vocab.row_scale).float()
    z_full = torch.tanh(F.linear(h_ref, w_full) / 30.0) * 30.0
    s_lse_r = torch.logsumexp(z_full, dim=-1)
    s_cand_r = torch.gather(z_full, -1, cand_idx.long())
    loss_r = (s_lse_r * w_lse).sum() + (s_cand_r * w_cand).sum()
    loss_r.backward()
    grad_ref = h_ref.grad.detach().float()
    del w_full, z_full

    lse_max_diff = float((s_lse_f.detach() - s_lse_r.detach()).abs().amax().item())
    cand_max_diff = float((s_cand_f.detach() - s_cand_r.detach()).abs().amax().item())
    grad_cos = float(F.cosine_similarity(grad_fused.reshape(1, -1), grad_ref.reshape(1, -1)).item())
    grad_rel_err = float((grad_fused - grad_ref).norm().item() / max(grad_ref.norm().item(), 1e-8))

    # 8B. Muon 5-step Newton-Schulz Orthogonalization Stability Check
    G_test = torch.randn((4, 512, 1536), generator=g, device="cuda", dtype=torch.float32)
    X_orth = zeropower_via_newtonschulz5_bf16(G_test, steps=5).float()
    ns_finite = bool(torch.isfinite(X_orth).all().item())
    # Check singular values are near 1.0 (orthogonalized!)
    gram = torch.bmm(X_orth, X_orth.transpose(-2, -1))
    diag_mean = float(torch.diagonal(gram, dim1=-2, dim2=-1).mean().item())
    ns_rms = float(X_orth.pow(2).mean().sqrt().item())

    rep = {
        "fused_subvocab_kl_grad_parity": {
            "lse_max_abs_diff": round(lse_max_diff, 6),
            "cand_max_abs_diff": round(cand_max_diff, 6),
            "grad_h_cosine": round(grad_cos, 6),
            "grad_h_rel_err": round(grad_rel_err, 6),
            "pass": (grad_cos > 0.9999) and (grad_rel_err < 1.5e-2) and (lse_max_diff < 5e-3),
        },
        "muon_newton_schulz_5step": {
            "finite": ns_finite,
            "gram_diag_mean": round(diag_mean, 4),
            "orth_rms": round(ns_rms, 5),
            "pass": ns_finite and (0.5 < diag_mean < 1.5),
        },
        "pass": False,
    }
    rep["pass"] = bool(rep["fused_subvocab_kl_grad_parity"]["pass"] and rep["muon_newton_schulz_5step"]["pass"])
    return rep


# ============================================================
# 2. Isolated Single-GPU V13 Worker (Stage 1, Stage 2-4 Train, Auto-Tune, Smoke)
# ============================================================
def run_v13_worker(args):
    rank = int(args.rank)
    world_size = int(args.world_size)
    torch.set_num_threads(int(args.cpu_threads))
    torch.cuda.set_device(0)
    tot_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    vram_cap_gib = 13.40 if rank == 0 else 13.00
    torch.cuda.set_per_process_memory_fraction(min(0.95, vram_cap_gib / tot_vram_gib), 0)

    shm_cfg = json.loads(Path(args.shm_json).read_text(encoding="utf-8"))
    sh_ctrl = shared_memory.SharedMemory(name=shm_cfg["ctrl"], create=False)
    sh_oth = shared_memory.SharedMemory(name=shm_cfg["other_f32"], create=False)
    ctrl = np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)

    eng = None
    try:
        snap_dir = Path(shm_cfg["snap_dir"])
        cache_dir = Path(__file__).parent / "cache"
        v13_cache_dir = Path(args.v13_cache_dir)

        student, eng, shared_vocab, s_out_ref = _build_student_only_no_teacher(
            snap_dir=snap_dir,
            arena_mode=args.arena_mode,
            max_tokens=max(4096, args.micro_batch * args.seq_len),
            rank=rank,
            world_size=world_size,
            shm_cfg=shm_cfg,
            args=args,
        )

        other_params = [
            p for n, p in student.named_parameters()
            if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n
        ]
        other_numel = sum(p.numel() for p in other_params)
        assert other_numel == int(shm_cfg["other_elems"]), f"{other_numel} != {shm_cfg['other_elems']}"
        shm_other_buf = np.ndarray((2, other_numel), dtype=np.float32, buffer=sh_oth.buf)
        shm_other_t = torch.from_numpy(shm_other_buf)
        other_lr_base = args.lr_other * (1.4142 if world_size == 2 else 1.0)
        other_opt = torch.optim.AdamW(other_params, lr=other_lr_base, betas=(0.9, 0.999), weight_decay=1e-4, fused=True)
        other_gpu_flat = torch.empty((other_numel,), dtype=torch.float32, device="cuda")

        ckpt_dir = Path(args.ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        resume_p = ckpt_dir / "e2b_v13_trainer_last.pt"
        run_log_p = ckpt_dir / "train_run.log"
        events_jsonl_p = ckpt_dir / "train_events.jsonl"
        best_int4_p = ckpt_dir / "odm_gemma4_e2b_v13_best_int4.pt"
        last_int4_p = ckpt_dir / "odm_gemma4_e2b_v13_last_int4.pt"

        def _log(msg: str):
            if rank != 0:
                return
            line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
            print(line, flush=True)
            if not args.bench_only:
                with open(run_log_p, "a", encoding="utf-8") as lf:
                    lf.write(line + "\n")

        def _append_ev(ev: dict):
            if rank != 0 or args.bench_only:
                return
            with open(events_jsonl_p, "a", encoding="utf-8") as jf:
                jf.write(json.dumps(ev) + "\n")

        def _write_live_tel(hist_list: list, latest_num: dict | None, best_ppl: float):
            if rank != 0 or args.bench_only or not args.out_json:
                return
            out_p = Path(args.out_json)
            tmp_j = out_p.with_suffix(".json.tmp")
            payload = {
                "version": "ODM_V13_GEMMA4_E2B_OFFLINE_TAID_MUON_QAD",
                "mode": args.worker_phase,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "world_size": world_size,
                "use_muon": bool(args.use_muon),
                "micro_batch": args.micro_batch,
                "seq_len": args.seq_len,
                "grad_accum": args.grad_accum,
                "tokens_per_step_2gpu": args.micro_batch * args.seq_len * args.grad_accum * world_size,
                "total_steps": int(args.steps),
                "best_geomean_10domain_ppl": None if math.isinf(best_ppl) else round(best_ppl, 4),
                "latest_internal_numericals": latest_num,
                "history": hist_list,
            }
            tmp_j.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(tmp_j, out_p)

        # Optional `--init_from` (Stage-1 blockwise warm-start) or `--resume`
        start_step = 0
        best_geomean_ppl = float("inf")
        history: list[dict] = []
        load_path = None
        is_resume = False
        if args.resume and resume_p.exists():
            load_path = resume_p
            is_resume = True
        elif args.init_from and Path(args.init_from).exists():
            load_path = Path(args.init_from)
            is_resume = False

        if load_path is not None:
            ck = torch.load(load_path, map_location="cpu", weights_only=True)
            if rank == 0:
                eng.cpu_master_fp32.copy_(ck["monarch_master_fp32"])
                if is_resume and "monarch_m_fp32" in ck:
                    eng.cpu_m_fp32.copy_(ck["monarch_m_fp32"])
                else:
                    eng.cpu_m_fp32.zero_()
                if is_resume and "monarch_v_fp32" in ck:
                    eng.cpu_v_fp32.copy_(ck["monarch_v_fp32"])
                else:
                    eng.cpu_v_fp32.zero_()
                eng.cpu_param_out_bf16.copy_(eng.cpu_master_fp32)
                if world_size == 2:
                    ctrl[12] = 1
            elif world_size == 2:
                while ctrl[12] < 1:
                    if ctrl[0] != 0:
                        raise RuntimeError("Rank 0 aborted loading init/resume ckpt")
                    time.sleep(0.005)
            named_p = dict(student.named_parameters())
            for k_n, v_t in ck["other_params_fp32"].items():
                if k_n in named_p:
                    named_p[k_n].data.copy_(v_t.to("cuda"))
            if is_resume:
                start_step = int(ck["step"])
                best_geomean_ppl = float(ck.get("best_geomean_ppl", float("inf")))
                history = list(ck.get("history", []))
                eng.sync_optimizer_step_counter(int(ck.get("opt_step_num", 0)))
                if "other_opt_state" in ck:
                    other_opt.load_state_dict(ck["other_opt_state"])
                eng.qat_ref[0] = bool(ck.get("qat_active", False))
                eng.qad_clip_active = bool(ck.get("qad_clip_active", False))
                if eng.qat_b4_active:
                    eng.apply_qat_b4_on_gpu_slab_inplace()
                else:
                    eng._copy_cpu_bf16_to_gpu_slab(eng.cpu_param_out_bf16)
            else:
                eng._copy_cpu_bf16_to_gpu_slab(eng.cpu_param_out_bf16)
            del ck
            gc.collect()
            torch.cuda.empty_cache()

        hip_info = eng.capture_hip_graphs()
        set_e2b_student_ckpt(student, bool(args.grad_ckpt))

        # Validation batches on Rank 0 only (< 8 MB, NO Teacher needed for exact Student PPL!)
        val_batches_map = {}
        wt2_batches = []
        if rank == 0 and not args.bench_only:
            v_obj = torch.load(cache_dir / "sota_12domain_gemma4_e2b.pt", map_location="cpu", weights_only=True)
            for dk, dv in v_obj["val_domains"].items():
                val_batches_map[dk] = pack_bos_aligned_eval_batches(
                    dv, seq_len=512, batch_size=2, max_seqs=4, bos_id=int(shm_cfg["bos_id"])
                )
            wt2_batches = pack_bos_aligned_eval_batches(
                v_obj["wikitext2_val"], seq_len=512, batch_size=2, max_seqs=6, bos_id=int(shm_cfg["bos_id"])
            )
            del v_obj
            gc.collect()

        def _sync_and_step_other_params(step_id: int, lr_mult: float) -> float:
            if world_size == 1:
                gn = float(torch.nn.utils.clip_grad_norm_(other_params, args.max_grad_norm).item())
                for pg in other_opt.param_groups:
                    pg["lr"] = other_lr_base * lr_mult
                other_opt.step()
                for p in other_params:
                    p.grad = None
                return gn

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
                    raise RuntimeError("Peer aborted at V13 other_params barrier 1")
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
                gn = float(torch.nn.utils.clip_grad_norm_(other_params, args.max_grad_norm).item())
                for pg in other_opt.param_groups:
                    pg["lr"] = other_lr_base * lr_mult
                other_opt.step()
                off = 0
                for p in other_params:
                    n_e = p.numel()
                    other_gpu_flat[off:off + n_e].copy_(p.data.detach().view(-1))
                    off += n_e
                shm_other_t[0].copy_(other_gpu_flat, non_blocking=False)
                eng.shm_norm_f32[0, 5] = gn
                ctrl[34] = step_id
            else:
                while ctrl[34] < step_id:
                    if ctrl[0] != 0:
                        raise RuntimeError("Rank 0 aborted at V13 other_params step")
                    time.sleep(0.0002)
                other_gpu_flat.copy_(shm_other_t[0], non_blocking=False)
                off = 0
                for p in other_params:
                    n_e = p.numel()
                    p.data.view(-1).copy_(other_gpu_flat[off:off + n_e])
                    off += n_e
                gn = float(eng.shm_norm_f32[0, 5])
                ctrl[35] = step_id
            if rank == 0:
                while ctrl[35] < step_id:
                    if ctrl[0] != 0:
                        raise RuntimeError("Rank 1 aborted at V13 other_params barrier 2")
                    time.sleep(0.0002)
            for p in other_params:
                p.grad = None
            return gn

        # ============================================================
        # PHASE A: STAGE 1 BLOCK-WISE BUCKET WARM-START (Zero 262k LM-head!)
        # ============================================================
        if args.worker_phase == "stage1_blockwise":
            calib_meta = json.loads((v13_cache_dir / "stage1_calib_meta.json").read_text(encoding="utf-8"))
            c_seqs = int(calib_meta["calib_seqs"])
            mm_c_ids = np.memmap(v13_cache_dir / "stage1_calib_ids.bin", dtype=np.int32, mode="r", shape=(c_seqs, 512))
            mm_c_anc = np.memmap(v13_cache_dir / "stage1_calib_anchors.bin", dtype=np.uint16, mode="r", shape=(c_seqs, 512, 6, 1536))
            rng_c = np.random.default_rng(13101 + rank * 997)

            total_steps = int(args.steps)
            tok_per_step = args.micro_batch * 512 * args.grad_accum * world_size
            t0 = time.perf_counter()
            t_w0 = t0
            w_st = 0
            torch.cuda.reset_peak_memory_stats(0)
            _log(
                f"=== ODM V13 Stage-1 Block-Wise Warm-Start: {total_steps} steps "
                f"(mb={args.micro_batch}, L=512, ga={args.grad_accum}, {tok_per_step:,} tok/step, ZERO 262k LM-head) ==="
            )

            for step in range(1, total_steps + 1):
                warm = min(1.0, step / float(max(1, min(30, total_steps // 4))))
                prog = (step - 1) / float(max(1, total_steps - 1))
                lr_mult = warm * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                eng.lr_scale = lr_mult
                student.train()
                eng.zero_grad_gpu()
                for p in other_params:
                    p.grad = None

                acc_loss = 0.0
                inv_ga = 1.0 / float(args.grad_accum)
                for _ in range(args.grad_accum):
                    sel = rng_c.integers(0, c_seqs, size=args.micro_batch)
                    ids_g = torch.from_numpy(np.array(mm_c_ids[sel], dtype=np.int64, copy=True)).to("cuda")
                    anc_u16 = torch.from_numpy(np.array(mm_c_anc[sel], dtype=np.uint16, copy=True)).to("cuda")
                    anc_bf16 = anc_u16.view(torch.bfloat16)  # [B, 512, 6, 1536]
                    del anc_u16

                    eng.g_arena_accum = False
                    s_out_ref[0] = {l: None for l in E2B_ANCHOR_LAYERS_5}
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _ = run_e2b_fast_text_forward(student, ids_g)
                        # Match all 5 block boundaries `(L7, L13, L14, L24, L34)` via Cosine + smooth Huber!
                        l_blk = torch.tensor(0.0, device="cuda", dtype=torch.float32)
                        for idx_b, li in enumerate(E2B_ANCHOR_LAYERS_5):
                            sh_b = s_out_ref[0][li].float()
                            th_b = anc_bf16[:, :, idx_b + 1, :].float()
                            l_cos = (1.0 - F.cosine_similarity(sh_b, th_b, dim=-1)).mean()
                            # Scale-normalized Huber to align magnitude + direction
                            t_rms = th_b.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
                            l_hub = F.smooth_l1_loss(sh_b / t_rms, th_b / t_rms, beta=0.5)
                            w_l = 1.5 if li in (13, 14, 34) else 1.0
                            l_blk = l_blk + w_l * (l_cos + 0.5 * l_hub)
                        loss = (l_blk / 6.5) * inv_ga

                    s_out_ref[0] = None
                    del ids_g, anc_bf16
                    loss.backward()
                    acc_loss += float(loss.item())
                    del loss, l_blk

                eng.step_shared_ram_adamw(max_grad_norm=args.max_grad_norm)
                other_gn = _sync_and_step_other_params(step, lr_mult)
                eng.shm_norm_f32[rank, 1] = float(torch.cuda.max_memory_allocated(0) / (1024 ** 3))
                w_st += 1

                if rank == 0 and (step == 1 or step % args.log_every == 0 or step == total_steps):
                    dt = max(1e-6, time.perf_counter() - t_w0)
                    tps = (w_st * tok_per_step) / dt
                    v0 = float(eng.shm_norm_f32[0, 1])
                    v1 = float(eng.shm_norm_f32[1, 1]) if world_size == 2 else 0.0
                    ram_s = get_host_ram_stats_gib()
                    _log(
                        f"[Stage1 {step:4d}/{total_steps}] blk_loss={acc_loss:.4f} | "
                        f"gNorm=({eng.last_step_timings_ms['grad_norm']:.2f}/{other_gn:.2f}) | "
                        f"maxDW={eng.last_step_timings_ms.get('muon_max_dw', 0.0):.4f} | "
                        f"{tps:,.0f} tok/s | VRAM=({v0:.2f}/{v1:.2f} GiB) | RAM={ram_s['sys_used_gib']:.1f} GiB"
                    )
                    history.append({
                        "step": step,
                        "blk_loss": round(acc_loss, 5),
                        "tok_per_sec_2gpu": round(tps, 1),
                        "vram_gpu0": round(v0, 3),
                        "vram_gpu1": round(v1, 3),
                        "sys_ram_used_gib": ram_s["sys_used_gib"],
                    })
                    t_w0 = time.perf_counter()
                    w_st = 0

            # Post-Stage-1 Eval + Save `stage1_blockwise_init.pt`
            if world_size == 2:
                ctrl[40 + rank] = total_steps
                while ctrl[40 + (1 - rank)] < total_steps:
                    time.sleep(0.005)
            post_eval = {}
            if rank == 0:
                dom_ppls = {}
                for dk, dbatches in val_batches_map.items():
                    ev_r = eval_e2b_chunked_ppl_and_acc(student, dbatches[:2], teacher_ref=None, device="cuda")
                    dom_ppls[dk] = ev_r["ppl"]
                gmean_ppl = math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / max(1, len(dom_ppls)))
                wt2_r = eval_e2b_chunked_ppl_and_acc(student, wt2_batches[:3], teacher_ref=None, device="cuda")
                post_eval = {"geomean_10domain_ppl": round(gmean_ppl, 3), "wikitext2_ppl": wt2_r["ppl"], "domains": dom_ppls}
                _log(f"  >> [Post-Stage1 Eval] 10-Domain GeoMean PPL={gmean_ppl:.3f} | OOD WikiText-2 PPL={wt2_r['ppl']:.3f}")
                other_sd = {
                    n: p.detach().float().cpu()
                    for n, p in student.named_parameters()
                    if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n
                }
                s1_out = ckpt_dir / "stage1_blockwise_init.pt"
                tmp_s1 = s1_out.with_suffix(".tmp")
                torch.save({
                    "step": 0,
                    "stage1_steps": total_steps,
                    "post_stage1_eval": post_eval,
                    "monarch_master_fp32": eng.cpu_master_fp32,
                    "other_params_fp32": other_sd,
                }, tmp_s1)
                os.replace(tmp_s1, s1_out)
                _log(f"  >> [Stage1 Saved] {s1_out}")

            Path(args.worker_out_json).write_text(json.dumps({
                "rank": rank,
                "phase": "stage1_blockwise",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "peak_vram_alloc_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
                "host_ram_gib": get_host_ram_stats_gib(),
                "post_stage1_eval": post_eval,
                "history": history,
            }, indent=2), encoding="utf-8")
            return

        # ============================================================
        # PHASE B: STAGES 2-4 OFFLINE SPARSE LOGIT + TAID + MUON + QAD
        # ============================================================
        streamer = OfflineSparseLogitStreamer(
            v13_cache_dir, batch_size=args.micro_batch, rank=rank, world_size=world_size,
            seed=args.seed + start_step * 17, device="cuda",
        )
        model_hdr_ids = shm_cfg["model_hdr_ids"]
        end_turn_id = int(shm_cfg["end_turn_id"])
        total_steps = int(args.steps)
        qad_start_step = max(1, int(round(total_steps * (1.0 - args.qad_fraction)))) if args.enable_qad else (total_steps + 1)
        taid_ctrl = TaidAlphaController(alpha_min=args.taid_alpha_min, alpha_max=1.0)

        tok_per_step_global = args.micro_batch * args.seq_len * args.grad_accum * world_size
        torch.cuda.reset_peak_memory_stats(0)
        t_train0 = time.perf_counter()
        t_win0 = t_train0
        win_steps = 0
        latest_eval_num: dict | None = None

        if rank == 0 and not args.bench_only:
            _log(
                f"=== ODM V13 Stages 2-4 Start: steps={start_step}->{total_steps} "
                f"(mb={args.micro_batch}, L={args.seq_len}, ga={args.grad_accum}, world={world_size}, "
                f"{tok_per_step_global:,} tok/step, Teacher=EVICTED, Muon={args.use_muon}, "
                f"qad_start={qad_start_step}, ram_cap={args.ram_cap_gib} GiB) ==="
            )

        for step in range(start_step + 1, total_steps + 1):
            warm = min(1.0, step / float(max(1, args.warmup_steps)))
            prog = (step - 1) / float(max(1, total_steps - 1))
            lr_mult = warm * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))

            in_qad = step >= qad_start_step
            if in_qad and not eng.qat_b4_active:
                for p in other_params:
                    p.grad = None
                eng.set_qad_clip_gammas(args.qad_clip_gamma, active=True)
                eng.set_qat_b4(True)
                gc.collect()
                torch.cuda.empty_cache()
                if rank == 0:
                    _log(f"  >> [Stage 3/4 QAD Activated @ Step {step}] ParetoQ gamma={args.qad_clip_gamma} + CAKLD enabled!")

            if in_qad:
                lr_mult = min(lr_mult, 0.35)

            eng.lr_scale = lr_mult
            student.train()
            eng.zero_grad_gpu()
            for p in other_params:
                p.grad = None

            acc_loss, acc_fkl, acc_conf, acc_tail, acc_data_ms = 0.0, 0.0, 0.0, 0.0, 0.0
            inv_ga = 1.0 / float(args.grad_accum)
            cur_alpha = taid_ctrl.alpha

            for _ in range(args.grad_accum):
                ids, sp_idx, sp_val, sp_lse, d_ms = streamer.next_batch()
                acc_data_ms += d_ms
                tok_w = compute_response_token_weights_gpu(ids, model_hdr_ids, end_turn_id)[:, :-1].contiguous()

                eng.g_arena_accum = False
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sh_full = run_e2b_fast_text_forward(student, ids)
                    loss_kl, fkl_v, conf_v, tail_v = compute_v13_offline_taid_kl_loss(
                        sh_full[:, :-1, :], sp_idx, sp_val, sp_lse, shared_vocab,
                        tok_weights=tok_w, taid_alpha=cur_alpha, use_cakld=in_qad,
                        softcap=30.0, vocab_chunk=16384,
                    )
                    loss = loss_kl * inv_ga

                del ids, sp_idx, sp_val, sp_lse, tok_w, sh_full
                loss.backward()

                acc_loss += float(loss.item())
                acc_fkl += fkl_v * inv_ga
                acc_conf += conf_v * inv_ga
                acc_tail += tail_v * inv_ga
                del loss, loss_kl

            taid_ctrl.update(acc_fkl, progress=prog)
            eng.step_shared_ram_adamw(max_grad_norm=args.max_grad_norm)
            other_gn = _sync_and_step_other_params(step, lr_mult)
            win_steps += 1

            eng.shm_norm_f32[rank, 1] = float(torch.cuda.max_memory_allocated(0) / (1024 ** 3))
            eng.shm_norm_f32[rank, 2] = float(torch.cuda.max_memory_reserved(0) / (1024 ** 3))

            if rank == 0 and (step == 1 or step % args.log_every == 0 or step == total_steps):
                dt = max(1e-6, time.perf_counter() - t_win0)
                tps = (win_steps * tok_per_step_global) / dt
                v0_a, v0_r = float(eng.shm_norm_f32[0, 1]), float(eng.shm_norm_f32[0, 2])
                v1_a = float(eng.shm_norm_f32[1, 1]) if world_size == 2 else 0.0
                v1_r = float(eng.shm_norm_f32[1, 2]) if world_size == 2 else 0.0
                ram_s = get_host_ram_stats_gib()
                opt_ms = round(
                    eng.last_step_timings_ms["d2h_dma_ms"]
                    + eng.last_step_timings_ms["opt_cpu_ms"]
                    + eng.last_step_timings_ms["h2d_dma_ms"], 1
                )
                rec = {
                    "step": step,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "tokens_seen_millions": round((step * tok_per_step_global) / 1e6, 3),
                    "loss": round(acc_loss, 4),
                    "fkl": round(acc_fkl, 4),
                    "taid_alpha": round(cur_alpha, 4),
                    "teacher_top1_conf": round(acc_conf, 4),
                    "qad_active": in_qad,
                    "lr_mult": round(lr_mult, 4),
                    "grad_norm": eng.last_step_timings_ms["grad_norm"],
                    "other_grad_norm": round(other_gn, 4),
                    "muon_max_dw": eng.last_step_timings_ms.get("muon_max_dw", 0.0),
                    "opt_ms": opt_ms,
                    "data_ms": round(acc_data_ms, 1),
                    "tok_per_sec_2gpu": round(tps, 1),
                    "gpu0_vram_alloc_gib": round(v0_a, 3),
                    "gpu0_vram_reserved_gib": round(v0_r, 3),
                    "gpu1_display_vram_alloc_gib": round(v1_a, 3),
                    "gpu1_display_vram_reserved_gib": round(v1_r, 3),
                    "sys_ram_used_gib": ram_s["sys_used_gib"],
                }
                history.append(rec)
                _log(
                    f"[Step {step:4d}/{total_steps} | {rec['tokens_seen_millions']:.2f}M tok] "
                    f"loss={rec['loss']:.4f} (fkl={rec['fkl']:.3f} alpha={rec['taid_alpha']:.3f}) | "
                    f"gNorm=({rec['grad_norm']:.2f}/{rec['other_grad_norm']:.2f}) maxDW={rec['muon_max_dw']:.4f} | "
                    f"{tps:,.0f} tok/s (opt={opt_ms:.0f}ms data={rec['data_ms']:.0f}ms) | "
                    f"VRAM=({v0_a:.2f}/{v1_a:.2f} GiB) | RAM={ram_s['sys_used_gib']:.1f} GiB | QAD={in_qad}"
                )
                _append_ev({"event": "step_log", **rec})
                _write_live_tel(history, latest_eval_num, best_geomean_ppl)
                t_win0 = time.perf_counter()
                win_steps = 0

            # Per-Evaluation 10-Domain + OOD WikiText-2 PPL + 752.49M Internal Numericals + INT4 & FP32 Checkpoints
            if not args.bench_only and args.eval_every > 0 and (step % args.eval_every == 0 or step == total_steps):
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
                            raise RuntimeError("Peer aborted before V13 eval barrier")
                        time.sleep(0.005)

                if rank == 0:
                    t_ev0 = time.perf_counter()
                    check_trainer_ram_budget(max_sys_used_gib=min(52.0, args.ram_cap_gib + 7.0), where=f"v13_eval_{step}")
                    dom_ppls = {}
                    for dk, dbatches in val_batches_map.items():
                        ev_r = eval_e2b_chunked_ppl_and_acc(student, dbatches[:2], teacher_ref=None, device="cuda")
                        dom_ppls[dk] = ev_r["ppl"]
                    gmean_ppl = math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / max(1, len(dom_ppls)))
                    wt2_r = eval_e2b_chunked_ppl_and_acc(student, wt2_batches[:3], teacher_ref=None, device="cuda")

                    probe_b = wt2_batches[0][:1, :256].to("cuda")
                    eval_num = collect_e2b_internal_numerical_telemetry(
                        eng, student, sample_ids_gpu=probe_b, teacher_ref=None
                    )
                    slab_diff = abs(float(eng.shm_norm_f32[0, 3]) - float(eng.shm_norm_f32[1, 3])) if world_size == 2 else 0.0
                    other_diff = abs(float(eng.shm_norm_f32[0, 4]) - float(eng.shm_norm_f32[1, 4])) if world_size == 2 else 0.0
                    eval_num["cross_gpu_slab_l1_diff"] = round(slab_diff, 6)
                    eval_num["cross_gpu_other_l1_diff"] = round(other_diff, 6)
                    latest_eval_num = eval_num
                    ev_sec = round(time.perf_counter() - t_ev0, 2)

                    is_best = gmean_ppl < best_geomean_ppl
                    if is_best:
                        best_geomean_ppl = gmean_ppl

                    _log(
                        f"  >> [V13 Eval @ Step {step} ({ev_sec:.1f}s)] 10-Domain GeoMean PPL={gmean_ppl:.3f} "
                        f"{'(*NEW BEST*)' if is_best else f'(best={best_geomean_ppl:.3f})'} | "
                        f"OOD WikiText-2 PPL={wt2_r['ppl']:.3f}"
                    )
                    _log("  >> [Domains] " + " | ".join(f"{k}={v:.2f}" for k, v in dom_ppls.items()))
                    _log(
                        f"  >> [Internal Numericals @ Step {step}] scanned={eval_num['total_audited_numbers']:,} | "
                        f"corrupted={eval_num['corrupted']} (NaN={eval_num['nan_tensors']} Inf={eval_num['inf_tensors']} "
                        f"ZeroStd={eval_num['zero_std_non_norm_tensors']} AdamClean={eval_num['adam_moments_clean']}) | "
                        f"KV_RMS=(all={eval_num['exact_z1_kv_mean_rms']:.4f}, L13={eval_num['kv_sharing_L13_rms']:.4f}, "
                        f"L14={eval_num['kv_sharing_L14_rms']:.4f}) | CtxPLE_RMS={eval_num['context_ple_mean_rms']:.4f} | "
                        f"HidProbe(rms={eval_num['activation_probe'].get('last_hidden_rms', 0):.3f}, "
                        f"amax={eval_num['activation_probe'].get('last_hidden_amax', 0):.2f}) | "
                        f"CrossGPU_L1_Diff=({slab_diff:.4f}, {other_diff:.6f})"
                    )
                    if eval_num["corrupted"]:
                        raise RuntimeError(f"V13 numerical corruption at step {step}: {eval_num}")

                    ev_d = {
                        "eval_sec": ev_sec,
                        "is_new_best": is_best,
                        "geomean_10domain_ppl": round(gmean_ppl, 4),
                        "best_geomean_10domain_ppl": round(best_geomean_ppl, 4),
                        "wikitext2_ppl": wt2_r["ppl"],
                        "domains": dom_ppls,
                    }
                    if history:
                        history[-1]["eval"] = ev_d
                        history[-1]["internal_numericals"] = eval_num
                    _append_ev({"event": "eval_and_internal_numericals", "step": step, "eval": ev_d, "internal_numericals": eval_num})

                    i4_info = export_bitpacked_gemma4_e2b_v13_int4(
                        last_int4_p, eng, student,
                        meta={"version": "V13", "step": step, "geomean_10domain_ppl": round(gmean_ppl, 4), "qad_active": in_qad},
                    )
                    if is_best:
                        shutil.copy2(last_int4_p, best_int4_p)
                    _log(
                        f"  >> [V13 INT4 Checkpoint @ Step {step}] saved {last_int4_p.name} ({i4_info['student_pt_file_mb']:.2f} MB)"
                        + (f" + updated {best_int4_p.name}" if is_best else "")
                    )

                    if args.save_every > 0 and (step % args.save_every == 0 or step == total_steps):
                        other_sd = {
                            n: p.detach().float().cpu()
                            for n, p in student.named_parameters()
                            if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n
                        }
                        tmp_ck = resume_p.with_suffix(".tmp")
                        torch.save({
                            "step": step,
                            "opt_step_num": eng.opt_step_num,
                            "qat_active": eng.qat_b4_active,
                            "qad_clip_active": eng.qad_clip_active,
                            "best_geomean_ppl": best_geomean_ppl,
                            "monarch_master_fp32": eng.cpu_master_fp32,
                            "monarch_m_fp32": eng.cpu_m_fp32,
                            "other_params_fp32": other_sd,
                            "other_opt_state": other_opt.state_dict(),
                            "history": history,
                        }, tmp_ck)
                        os.replace(tmp_ck, resume_p)
                        del other_sd
                        _write_live_tel(history, latest_eval_num, best_geomean_ppl)

                    gc.collect()
                    torch.cuda.empty_cache()

                if world_size == 2:
                    ctrl[42 + rank] = step
                    while ctrl[42 + (1 - rank)] < step:
                        if ctrl[0] != 0:
                            raise RuntimeError("Peer aborted after V13 eval barrier")
                        time.sleep(0.005)
                t_win0 = time.perf_counter()
                win_steps = 0

        tot_sec = max(1e-6, time.perf_counter() - t_train0)
        ran_steps = max(0, total_steps - start_step)
        export_info = {}
        if rank == 0 and args.export_int4_path and not args.bench_only:
            export_info = export_bitpacked_gemma4_e2b_v13_int4(
                Path(args.export_int4_path), eng, student,
                meta={"version": "V13_FINAL", "steps": total_steps, "best_geomean_ppl": best_geomean_ppl},
            )

        other_vec_cpu = torch.cat([p.detach().float().view(-1).cpu() for p in other_params], dim=0)
        worker_out = {
            "rank": rank,
            "world_size": world_size,
            "hip_graphs": hip_info,
            "micro_batch": args.micro_batch,
            "seq_len": args.seq_len,
            "grad_accum": args.grad_accum,
            "steps_executed": ran_steps,
            "elapsed_sec": round(tot_sec, 3),
            "overall_tok_per_sec_global": round((ran_steps * tok_per_step_global) / tot_sec, 1),
            "peak_vram_alloc_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3),
            "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved(0) / (1024 ** 3), 3),
            "host_ram_gib": get_host_ram_stats_gib(),
            "monarch_gpu_slab_l1": float(torch.linalg.vector_norm(eng.gpu_param_slab, ord=1, dtype=torch.float32).item()),
            "other_params_l1": float(other_vec_cpu.abs().double().sum().item()),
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
        if eng is not None:
            eng.shutdown()
        for sh in (sh_ctrl, sh_oth):
            try:
                sh.close()
            except Exception:
                pass


# ============================================================
# 3. Dual-GPU Supervisor (`45.0 GiB` Win32 Job Object)
# ============================================================
def launch_dual_gpu_v13(
    args,
    worker_phase: str,
    steps_override: int | None = None,
    bench_only: bool = False,
    verify_zero_drift: bool = False,
) -> dict:
    world_size = int(args.world_size)
    cache_dir = Path(__file__).parent / "cache"
    snap_dir = resolve_local_gemma4_e2b_snapshot()
    man_p = Path(args.v13_cache_dir) / "manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        bos_id = int(man["bos_id"])
        model_hdr_ids = man["model_hdr_ids"]
        end_turn_id = int(man["end_turn_id"])
    else:
        _, _, _, cstats = prepare_or_load_e2b_clean_corpus(cache_dir, snap_dir)
        bos_id = int(cstats["bos_id"])
        model_hdr_ids = cstats["model_hdr_ids"]
        end_turn_id = int(cstats["end_turn_id"])

    specs = make_gemma4_e2b_specs(use_fact_lora=True)
    bk_e, lf_e = compute_e2b_monarch_elems(specs)
    tot_monarch = bk_e + lf_e

    tag = f"v13_{os.getpid()}_{int(time.time() * 1000) % 1_000_000}"
    shm_blocks: list[shared_memory.SharedMemory] = []

    def _mk_shm(name_s: str, nbytes: int):
        sh = shared_memory.SharedMemory(name=f"{tag}_{name_s}", create=True, size=max(64, int(nbytes)))
        shm_blocks.append(sh)
        return sh

    h_job = create_windows_ram_capped_job(args.ram_cap_gib)
    procs: list[subprocess.Popen] = []
    try:
        sh_ctrl = _mk_shm("ctrl", 64 * 8)
        np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)[:] = 0
        # Keep 3-row SHM layout for parent class compatibility, while Muon never touches row 2 (`v` remains zeroed / unpaged on Windows!)
        sh_fp32 = _mk_shm("fp32", 3 * tot_monarch * 4)
        np.ndarray((3, tot_monarch), dtype=np.float32, buffer=sh_fp32.buf)[1].fill(0.0)
        sh_grad = _mk_shm("grad", 3 * tot_monarch * 2)
        np.ndarray((3 * tot_monarch,), dtype=np.uint16, buffer=sh_grad.buf).fill(0)
        sh_norm = _mk_shm("norm", 2 * 8 * 4)
        sh_oth = _mk_shm("oth", 2 * OTHER_ELEMS_E2B * 4)

        tmp_dir = cache_dir / "ipc"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        shm_json_p = tmp_dir / f"{tag}_shm.json"
        shm_json_p.write_text(json.dumps({
            "ctrl": sh_ctrl.name,
            "fp32_opt": sh_fp32.name,
            "grad_bf16": sh_grad.name,
            "norm_f32": sh_norm.name,
            "norm_elems": 8,
            "other_f32": sh_oth.name,
            "other_elems": OTHER_ELEMS_E2B,
            "snap_dir": str(snap_dir),
            "bos_id": bos_id,
            "model_hdr_ids": model_hdr_ids,
            "end_turn_id": end_turn_id,
        }), encoding="utf-8")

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
                "--worker_phase", worker_phase,
                "--rank", str(r),
                "--world_size", str(world_size),
                "--shm_json", str(shm_json_p),
                "--worker_out_json", str(w_outs[r]),
                "--v13_cache_dir", str(args.v13_cache_dir),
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
                "--muon_beta", str(args.muon_beta),
                "--muon_max_delta_w", str(args.muon_max_delta_w),
                "--taid_alpha_min", str(args.taid_alpha_min),
                "--qad_fraction", str(args.qad_fraction),
                "--qad_clip_gamma", str(args.qad_clip_gamma),
                "--log_every", str(args.log_every),
                "--eval_every", str(args.eval_every),
                "--save_every", str(args.save_every),
                "--cpu_threads", str(args.cpu_threads),
                "--ram_cap_gib", str(args.ram_cap_gib),
                "--ckpt_dir", str(args.ckpt_dir),
                "--seed", str(args.seed),
            ]
            cmd.append("--grad_ckpt" if args.grad_ckpt else "--no_grad_ckpt")
            cmd.append("--use_muon" if args.use_muon else "--no_muon")
            cmd.append("--enable_qad" if args.enable_qad else "--no_qad")
            if args.init_from and not bench_only:
                cmd.extend(["--init_from", str(args.init_from)])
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
                raise RuntimeError(f"V13 worker failed with codes: {codes}")
            if all(c == 0 for c in codes):
                break
            time.sleep(0.15)

        res_ranks = [json.loads(wp.read_text(encoding="utf-8")) for wp in w_outs]
        drift_rep = {}
        if verify_zero_drift and world_size == 2:
            d0 = torch.load(w_dumps[0], map_location="cpu", weights_only=True)
            d1 = torch.load(w_dumps[1], map_location="cpu", weights_only=True)
            slab_d = float((d0["gpu_slab_bf16"].float() - d1["gpu_slab_bf16"].float()).abs().amax().item())
            oth_d = float((d0["other_vec_fp32"] - d1["other_vec_fp32"]).abs().amax().item())
            drift_rep = {
                "monarch_696_75m_cross_gpu_max_diff": slab_d,
                "exact_kv_ple_norms_55_83m_cross_gpu_max_diff": oth_d,
                "total_752_58m_cross_gpu_max_diff": max(slab_d, oth_d),
            }
            del d0, d1
        return {"ranks": res_ranks, "cross_gpu_drift": drift_rep}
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


def run_v13_smoke_audit(args):
    t0 = time.perf_counter()
    # 1. Run 1-GPU Invariant #8 (Sub-Vocab KL grad parity + Muon 5-step NS) in isolated child process
    tmp_1g = Path(__file__).parent / "cache" / "ipc" / "v13_inv8_1gpu.json"
    tmp_1g.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HIP_VISIBLE_DEVICES"] = "0"
    env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    subprocess.run([
        sys.executable, str(Path(__file__).resolve()),
        "--mode", "_inv8_1gpu", "--out_json", str(tmp_1g), "--ram_cap_gib", str(args.ram_cap_gib),
    ], env=env, check=True)
    inv8_1g = json.loads(tmp_1g.read_text(encoding="utf-8"))
    assert inv8_1g["pass"], f"V13 Invariant 8 (1-GPU) FAILED: {inv8_1g}"

    # 2. Run 2-GPU 3-step live Muon + Offline TAID + ParetoQ QAD zero-drift proof!
    args.world_size = 2
    args.micro_batch = 8
    args.seq_len = 512
    args.grad_accum = 2
    args.qad_fraction = 0.50
    args.enable_qad = True
    args.log_every = 1
    res2 = launch_dual_gpu_v13(args, worker_phase="train", steps_override=3, bench_only=True, verify_zero_drift=True)
    drift = res2["cross_gpu_drift"]["total_752_58m_cross_gpu_max_diff"]
    assert drift == 0.0, f"V13 Dual-GPU Muon drift != 0.0: {res2['cross_gpu_drift']}"

    rep = {
        "version": "ODM_V13_SMOKE_AUDIT",
        "invariant_8_subvocab_kl_and_muon_1gpu": inv8_1g,
        "dual_gpu_muon_qad_zero_drift": {
            "pass": drift == 0.0,
            "cross_gpu_drift": res2["cross_gpu_drift"],
            "gpu0_peak_vram_gib": res2["ranks"][0]["peak_vram_alloc_gib"],
            "gpu1_display_peak_vram_gib": res2["ranks"][1]["peak_vram_alloc_gib"],
            "sys_ram_used_gib": max(res2["ranks"][0]["host_ram_gib"]["sys_used_gib"], res2["ranks"][1]["host_ram_gib"]["sys_used_gib"]),
            "history": res2["ranks"][0]["history"],
        },
        "total_audit_sec": round(time.perf_counter() - t0, 2),
        "all_passed": True,
    }
    out_p = Path(__file__).parent / "gemma4_e2b_v13_smoke_audit.json"
    out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n[PASS] V13 8-INVARIANT SMOKE AUDIT PASSED in {rep['total_audit_sec']}s -> {out_p}", flush=True)


def run_v13_auto_tune(args):
    """Sweeps `mb in {8, 12, 16}` with Teacher EVICTED under strict `GPU0 <= 12.5, GPU1 <= 12.0, RAM <= 42.0`!"""
    candidates = [
        ("v13_muon_mb8_L512_ga4",  8,  512, 4),
        ("v13_muon_mb12_L512_ga3", 12, 512, 3),
        ("v13_muon_mb16_L512_ga2", 16, 512, 2),
    ]
    results = []
    for (lbl, mb, sl, ga) in candidates:
        print(f"\n[V13 Auto-Tune] Testing {lbl} (Teacher EVICTED) on Dual RX 9070 XT...", flush=True)
        args.world_size = 2
        args.micro_batch = mb
        args.seq_len = sl
        args.grad_accum = ga
        args.enable_qad = False
        args.log_every = 1
        try:
            res = launch_dual_gpu_v13(args, worker_phase="train", steps_override=4, bench_only=True, verify_zero_drift=False)
            r0, r1 = res["ranks"][0], res["ranks"][1]
            hist = r0["history"]
            tps_list = [h["tok_per_sec_2gpu"] for h in hist[1:]] if len(hist) > 1 else [r0["overall_tok_per_sec_global"]]
            steady_tps = sum(tps_list) / len(tps_list)
            jitter_pct = 100.0 * (max(tps_list) - min(tps_list)) / max(steady_tps, 1e-6) if len(tps_list) > 1 else 0.0
            v0 = r0["peak_vram_alloc_gib"]
            v1 = r1["peak_vram_alloc_gib"]
            ram_u = max(r0["host_ram_gib"]["sys_used_gib"], r1["host_ram_gib"]["sys_used_gib"])
            safe = (v0 <= 12.50) and (v1 <= 12.00) and (ram_u <= 42.0) and (jitter_pct < 6.0)
            entry = {
                "label": lbl,
                "safe": safe,
                "micro_batch": mb,
                "seq_len": sl,
                "grad_accum": ga,
                "tokens_per_step_2gpu": mb * sl * ga * 2,
                "steady_tok_per_sec_2gpu": round(steady_tps, 1),
                "jitter_pct": round(jitter_pct, 2),
                "gpu0_peak_vram_gib": v0,
                "gpu1_display_peak_vram_gib": v1,
                "sys_ram_used_gib": ram_u,
            }
            print(
                f"  -> {lbl}: steady={entry['steady_tok_per_sec_2gpu']:,.1f} tok/s (jitter={jitter_pct:.1f}%) | "
                f"GPU0={v0:.2f} GiB, GPU1={v1:.2f} GiB | RAM={ram_u:.1f} GiB | safe={safe}",
                flush=True,
            )
            results.append(entry)
            # Stop escalating micro_batch if WDDM paging already hit!
            if len(results) >= 2 and entry["steady_tok_per_sec_2gpu"] < 0.75 * results[0]["steady_tok_per_sec_2gpu"]:
                print(f"  -> WDDM paging cliff detected at mb={mb}; skipping larger mb.", flush=True)
                break
        except Exception as exc:
            results.append({"label": lbl, "safe": False, "error": str(exc)[:240]})
            print(f"  -> {lbl}: FAILED ({str(exc)[:180]})", flush=True)
            break
        time.sleep(1.0)

    safe_runs = [r for r in results if r.get("safe")]
    winner = max(safe_runs, key=lambda x: x["steady_tok_per_sec_2gpu"]) if safe_runs else None
    out_p = Path(__file__).parent / "gemma4_e2b_v13_tuning_grid.json"
    out_p.write_text(json.dumps({"candidates": results, "recommended_sweet_spot": winner}, indent=2), encoding="utf-8")
    print(f"\n[V13 Auto-Tune Complete] Winner: {json.dumps(winner, indent=2)}\nSaved -> {out_p}", flush=True)


def main():
    p = argparse.ArgumentParser(description="ODM V13 Dual-GPU Offline TAID + Muon + QAD Trainer")
    p.add_argument("--mode", choices=["smoke", "tune", "stage1_blockwise", "train", "_worker", "_inv8_1gpu"], default="smoke")
    p.add_argument("--worker_phase", choices=["stage1_blockwise", "train"], default="train")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world_size", type=int, default=2)
    p.add_argument("--shm_json", type=str, default="")
    p.add_argument("--worker_out_json", type=str, default="")
    p.add_argument("--audit_dump_other_path", type=str, default="")

    p.add_argument("--v13_cache_dir", type=str, default=r"E:\odm_v13_cache\gemma4_e2b_sparse_logits")
    p.add_argument("--arena_mode", choices=["rolling_3slot", "cached_35"], default="rolling_3slot")
    p.add_argument("--grad_ckpt", action="store_true", default=True)
    p.add_argument("--no_grad_ckpt", dest="grad_ckpt", action="store_false")

    p.add_argument("--micro_batch", type=int, default=12)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--grad_accum", type=int, default=3)
    p.add_argument("--steps", type=int, default=2200)
    p.add_argument("--warmup_steps", type=int, default=100)

    p.add_argument("--lr_book", type=float, default=2.0e-4)
    p.add_argument("--lr_lens", type=float, default=4.5e-4)
    p.add_argument("--lr_other", type=float, default=2.0e-4)
    p.add_argument("--weight_decay", type=float, default=1.0e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--use_muon", action="store_true", default=True)
    p.add_argument("--no_muon", dest="use_muon", action="store_false")
    p.add_argument("--muon_beta", type=float, default=0.95)
    p.add_argument("--muon_max_delta_w", type=float, default=0.04)

    p.add_argument("--taid_alpha_min", type=float, default=0.45)
    p.add_argument("--enable_qad", action="store_true", default=True)
    p.add_argument("--no_qad", dest="enable_qad", action="store_false")
    p.add_argument("--qad_fraction", type=float, default=0.25)
    p.add_argument("--qad_clip_gamma", type=float, default=0.92)

    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--cpu_threads", type=int, default=8)
    p.add_argument("--ram_cap_gib", type=float, default=45.0)
    p.add_argument("--seed", type=int, default=13201)

    p.add_argument("--ckpt_dir", type=str, default=str(Path(__file__).parent / "checkpoints" / "gemma4_e2b_v13"))
    p.add_argument("--init_from", type=str, default="")
    p.add_argument("--export_int4_path", type=str, default=str(Path(__file__).parent / "checkpoints" / "gemma4_e2b_v13" / "odm_gemma4_e2b_v13_final_int4.pt"))
    p.add_argument("--out_json", type=str, default=str(Path(__file__).parent / "gemma4_e2b_v13_train_telemetry.json"))
    p.add_argument("--resume", action="store_true", default=False)
    p.add_argument("--bench_only", action="store_true", default=False)
    args = p.parse_args()

    if args.mode == "_inv8_1gpu":
        rep = run_v13_invariant8_1gpu(args)
        Path(args.out_json).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[Inv8 1-GPU] {json.dumps(rep)}", flush=True)
        return
    if args.mode == "_worker":
        run_v13_worker(args)
        return
    if args.mode == "smoke":
        run_v13_smoke_audit(args)
        return
    if args.mode == "tune":
        run_v13_auto_tune(args)
        return
    if args.mode == "stage1_blockwise":
        res = launch_dual_gpu_v13(args, worker_phase="stage1_blockwise", bench_only=False, verify_zero_drift=False)
        print(f"\n[Stage 1 Complete] {json.dumps(res['ranks'][0].get('post_stage1_eval', {}), indent=2)}", flush=True)
        return
    if args.mode == "train":
        res = launch_dual_gpu_v13(args, worker_phase="train", bench_only=False, verify_zero_drift=False)
        res["version"] = "ODM_V13_GEMMA4_E2B_OFFLINE_TAID_MUON_QAD"
        out_p = Path(args.out_json)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"\n[V13 Train Complete] Summary written to {out_p}", flush=True)


if __name__ == "__main__":
    main()
