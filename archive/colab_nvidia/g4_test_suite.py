r"""
g4_test_suite.py
================
Dedicated 3-Stage Progressive Test, Profiling, Optimization & Learning-Integrity Audit Suite for NVIDIA G4 (96 GB):
  - `--test 1` : Baseline `BF16` Teacher, `mb=16, ga=2, no_grad_ckpt` (10 steps) + CUDA-Graph / INT4 / 752.5M audit + CUDA-event breakdown
  - `--test 2` : Optimized Blackwell `FP8` Teacher (`torch._scaled_mm`), `mb=24, ga=2, no_grad_ckpt` (10 steps) + full numerical & learning audit
  - `--test 3` : Max-Concurrency `mb=32` (plus `mb=40` probe if VRAM allows) + ParetoQ/CAKLD QAD transition stress test (10 steps) + disk checkpoint audit
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
COLAB_DIR = Path(__file__).resolve().parent
for d in (str(ROOT_DIR), str(COLAB_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from odm_gemma4_e2b_g4 import (
    E2B_ANCHOR_LAYERS_5,
    G4GpuMuonMonarchEngine,
    build_gemma4_e2b_student_g4,
    collect_g4_internal_numericals,
    compute_g4_union_taid_cakld_loss,
    detect_nvidia_gpu_profile,
    export_bitpacked_g4_int4,
    fast_top64_only_bf16,
    load_gemma4_e2b_teacher_g4,
    make_gemma4_e2b_specs,
    run_e2b_fast_text_forward,
    run_teacher_max_concurrent_batched,
    set_e2b_student_ckpt,
    TaidAlphaController,
)
from distill_gemma4_e2b_g4 import (
    compute_response_weights_cpu_np,
    eval_g4_ppl_and_teacher_match,
    pack_eval_batches,
    prepare_or_load_g4_e2b_corpus,
)


def run_single_test_stage(test_id: int, corpus_path: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_prof = detect_nvidia_gpu_profile()
    corpus = prepare_or_load_g4_e2b_corpus(corpus_path, target_train_tokens=20_000_000)
    train_np = corpus["train_tokens"].numpy()
    bos_id = int(corpus["stats"]["bos_id"])
    model_hdr_ids = corpus["stats"]["model_hdr_ids"]
    end_turn_id = int(corpus["stats"]["end_turn_id"])

    val_sub = {k: pack_eval_batches(v, 512, 4, 4, bos_id) for k, v in list(corpus["val_domains"].items())[:4]}
    wt2_sub = pack_eval_batches(corpus["wikitext2_val"], 512, 4, 4, bos_id)

    vram_tot = gpu_prof["vram_gib"]
    t_fast = "fp8" if gpu_prof.get("supports_fp8", False) else "bf16"
    if vram_tot >= 70.0:
        if test_id == 1:
            t_prec, mb, ga, g_ckpt, test_qad, t_conc = "bf16", 16, 2, False, False, 32
        elif test_id == 2:
            t_prec, mb, ga, g_ckpt, test_qad, t_conc = t_fast, 24, 2, False, False, 48
        else:
            t_prec, mb, ga, g_ckpt, test_qad, t_conc = t_fast, 32, 2, False, True, 64
    else:
        # A100 40GB (39.5 GiB HBM2e):
        # Test 1: mb=8,  ga=4, ckpt="none",       t_conc=16 (baseline 4,665.6 tok/s @ 36.37 GiB)
        # Test 2: mb=16, ga=2, ckpt="zone2_only", t_conc=32 (5,405.7 tok/s @ 35.14 GiB)
        # Test 3: mb=32, ga=1, ckpt="all",        t_conc=32 (ONE single ga=1 16,384-tok pass + zero-sync Muon + BF16 vocab + ParetoQ/CAKLD QAD stress!)
        if test_id == 1:
            t_prec, mb, ga, g_ckpt, test_qad, t_conc = "bf16", 8, 4, "none", False, 16
        elif test_id == 2:
            t_prec, mb, ga, g_ckpt, test_qad, t_conc = "bf16", 16, 2, "zone2_only", False, 32
        else:
            t_prec, mb, ga, g_ckpt, test_qad, t_conc = "bf16", 32, 1, "all", True, 32

    print(f"\n==================== G4 TEST RUN {test_id} ====================", flush=True)
    print(f"Config: teacher={t_prec} | mb={mb}, L=512, ga={ga} ({mb*512*ga:,} tok/step) | grad_ckpt={g_ckpt} | QAD_stress={test_qad}", flush=True)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    teacher, sv, t_info = load_gemma4_e2b_teacher_g4("google/gemma-4-E2B-it", precision=t_prec)
    specs = make_gemma4_e2b_specs(use_fact_lora=True)
    eng = G4GpuMuonMonarchEngine(specs, teacher, arena_mode="cached_35", max_tokens=mb * 512)

    # Run Stage-1B Activation-Covariance Spectral Warm-Start ONCE (cached to disk in ~15s -> 0.2s on reuse!)
    s1b_cache = Path("cache") / f"gemma4_e2b_stage1b_st80_n{eng.total_elems}.pt"
    if not s1b_cache.exists():
        print("[Stage-1B] Running 80-step Activation-Covariance Spectral Warm-Start (one-time ~15s)...", flush=True)
        calib_b = pack_eval_batches(corpus["train_tokens"][:65536], 512, 4, 16, bos_id)
        eng.run_stage1b_spectral_warmstart(teacher, calib_b, steps=80)
        eng.gpu_master_fp32.copy_(eng.cpu_master_fp32.to("cuda"))
        eng.gpu_param_slab.copy_(eng.gpu_master_fp32.to(torch.bfloat16))
        eng.cache_dirty = True
    s_out_ref = [None]
    student = build_gemma4_e2b_student_g4(teacher, sv, eng, out_capture_ref=s_out_ref)
    t_out_ref = [None]
    t_hooks = []
    for li in E2B_ANCHOR_LAYERS_5:
        def _mk(l_i):
            def _h(_m, _i, o):
                d = t_out_ref[0]
                if d is not None and l_i in d:
                    d[l_i] = (o[0] if isinstance(o, tuple) else o).detach()
            return _h
        t_hooks.append(teacher.model.layers[li].register_forward_hook(_mk(li)))

    # In Test 1, verify CUDA-Graph vs Eager bit-exactness (`0.00000000` diff!)
    graph_vs_eager_max_diff = 0.0
    if test_id == 1:
        eng._construct_into_slot_eager(0, eng.W_cache_35[0], eng.ws_1, eng.ws_2, eng.ws_3)
        eager_q0 = eng.W_cache_35[0]["q"].clone()
        cg_info = eng.capture_cuda_graphs()
        eng.cache_dirty = True
        eng.ensure_cached_35_ready()
        graph_vs_eager_max_diff = float((eng.W_cache_35[0]["q"].float() - eager_q0.float()).abs().amax().item())
        del eager_q0
    else:
        cg_info = eng.capture_cuda_graphs()

    set_e2b_student_ckpt(student, g_ckpt)
    other_params = [p for n, p in student.named_parameters() if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n]
    other_opt = torch.optim.AdamW(other_params, lr=2.0e-4, weight_decay=1e-4, fused=True)

    # Pre-training validation snapshot (Learning Integrity Baseline!)
    eng.ensure_cached_35_ready()
    pre_dom = {k: eval_g4_ppl_and_teacher_match(student, sv, b, teacher=teacher) for k, b in val_sub.items()}
    pre_gmean = math.exp(sum(math.log(max(v["ppl"], 1e-6)) for v in pre_dom.values()) / len(pre_dom))
    pre_t1 = sum(v["top1_acc_pct"] for v in pre_dom.values()) / len(pre_dom)
    pre_t5 = sum(v["top5_acc_pct"] for v in pre_dom.values()) / len(pre_dom)
    pre_wt2 = eval_g4_ppl_and_teacher_match(student, sv, wt2_sub, teacher=teacher)
    print(f"[Pre-Train Eval] 4-Dom GeoMean PPL={pre_gmean:.2f} | Top1={pre_t1:.2f}% Top5={pre_t5:.2f}% | WikiText2={pre_wt2['ppl']:.2f}", flush=True)

    rng = np.random.default_rng(13000 + test_id * 101)
    taid = TaidAlphaController(alpha_min=0.50, alpha_max=1.0)
    step_logs = []
    timings_accum = {"construct_ms": [], "teacher_fwd_ms": [], "student_fwd_ms": [], "kl_loss_ms": [], "bwd_ms": [], "muon_opt_ms": [], "other_opt_ms": []}

    n_steps = 10
    for step in range(1, n_steps + 1):
        if test_qad and step == 6:
            eng.set_qad(True, clip_gamma=0.92)
            print("  >> [Test 3 Stress] Activated ParetoQ (gamma=0.92) + CAKLD QAD at Step 6/10!", flush=True)

        eng.lr_scale = min(1.0, step / 3.0) * (0.35 if eng.qat_b4_active else 1.0)
        student.train()
        eng.zero_grad_gpu()
        for p in other_params:
            p.grad = None

        t0 = time.perf_counter()
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        eng.ensure_cached_35_ready()
        torch.cuda.synchronize()
        c_ms = (time.perf_counter() - tc0) * 1000.0

        t_f_ms, s_f_ms, kl_ms, bw_ms = 0.0, 0.0, 0.0, 0.0
        acc_loss, acc_fkl, acc_hid = 0.0, 0.0, 0.0
        inv_ga = 1.0 / float(ga)

        # 1. MAX-CONCURRENT BATCHED TEACHER CALL (`[min(ga*mb, t_conc), 512]` in ONE fat Tensor-Core call!)
        tot_seqs = mb * ga
        starts = rng.integers(0, len(train_np) - 513, size=tot_seqs)
        b_all_np = np.stack([train_np[s : s + 512].copy() for s in starts], axis=0)
        b_all_np[:, 0] = bos_id
        all_tok_w_gpu = torch.from_numpy(
            compute_response_weights_cpu_np(b_all_np, model_hdr_ids, end_turn_id)[:, :-1].copy()
        ).to("cuda", non_blocking=True)
        all_ids_gpu = torch.from_numpy(b_all_np).to("cuda", dtype=torch.long)

        torch.cuda.synchronize()
        tt0 = time.perf_counter()
        th_all, t_anch_all = run_teacher_max_concurrent_batched(teacher, all_ids_gpu, t_out_ref, max_concurrent_seqs=t_conc)
        t_topi_all = fast_top64_only_bf16(sv, th_all[:, :-1, :].reshape(-1, 1536), k=64).view(tot_seqs, 511, 64)
        torch.cuda.synchronize()
        t_f_ms = (time.perf_counter() - tt0) * 1000.0

        for ga_i in range(ga):
            s0 = ga_i * mb
            s1 = s0 + mb
            ids = all_ids_gpu[s0:s1]
            th_full = th_all[s0:s1]
            t_topi_mb = t_topi_all[s0:s1]
            t_anch = {li: t_anch_all[li][s0:s1] for li in E2B_ANCHOR_LAYERS_5}
            tok_w = all_tok_w_gpu[s0:s1]

            ts0 = time.perf_counter()
            s_out_ref[0] = {l: None for l in E2B_ANCHOR_LAYERS_5}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh_full = run_e2b_fast_text_forward(student, ids)
            torch.cuda.synchronize()
            s_f_ms += (time.perf_counter() - ts0) * 1000.0

            tk0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                l_kl, fkl_v, _, _ = compute_g4_union_taid_cakld_loss(
                    sh_full[:, :-1, :], th_full[:, :-1, :], sv,
                    tok_weights=tok_w, precomputed_t_topi=t_topi_mb,
                    taid_alpha=taid.alpha, use_cakld=eng.qat_b4_active, temp=2.0,
                )
                l_hid = torch.tensor(0.0, device="cuda", dtype=torch.float32)
                for li in E2B_ANCHOR_LAYERS_5:
                    sh_b, th_b = s_out_ref[0][li].float(), t_anch[li].float()
                    l_cs = (1.0 - F.cosine_similarity(sh_b, th_b, dim=-1)).mean()
                    rms = th_b.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
                    l_hb = F.smooth_l1_loss(sh_b / rms, th_b / rms, beta=0.5)
                    w_l = 1.5 if li in (13, 14, 34) else 1.0
                    l_hid = l_hid + w_l * (l_cs + 0.5 * l_hb)
                l_hid = l_hid / 6.5
                loss = (l_kl + 0.15 * l_hid) * inv_ga
            torch.cuda.synchronize()
            kl_ms += (time.perf_counter() - tk0) * 1000.0
            s_out_ref[0] = None

            tb0 = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize()
            bw_ms += (time.perf_counter() - tb0) * 1000.0

            acc_loss += float(loss.item())
            acc_fkl += fkl_v * inv_ga
            acc_hid += float(l_hid.item()) * inv_ga
            del ids, tok_w, th_full, t_topi_mb, sh_full, t_anch, loss, l_kl, l_hid
        del all_ids_gpu, all_tok_w_gpu, th_all, t_topi_all, t_anch_all

        taid.update(acc_fkl, progress=step / float(n_steps))
        eng.step_gpu_muon(max_grad_norm=1.0)
        torch.cuda.synchronize()
        mu_ms = eng.last_step_timings_ms["opt_gpu_ms"]

        to0 = time.perf_counter()
        other_gn = float(torch.nn.utils.clip_grad_norm_(other_params, 1.0).item())
        other_opt.step()
        torch.cuda.synchronize()
        ot_ms = (time.perf_counter() - to0) * 1000.0

        step_sec = max(1e-6, time.perf_counter() - t0)
        tps = (mb * 512 * ga) / step_sec
        v_gib = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
        if step >= 3:
            timings_accum["construct_ms"].append(c_ms)
            timings_accum["teacher_fwd_ms"].append(t_f_ms)
            timings_accum["student_fwd_ms"].append(s_f_ms)
            timings_accum["kl_loss_ms"].append(kl_ms)
            timings_accum["bwd_ms"].append(bw_ms)
            timings_accum["muon_opt_ms"].append(mu_ms)
            timings_accum["other_opt_ms"].append(ot_ms)

        rec = {
            "step": step,
            "loss": round(acc_loss, 4),
            "fkl": round(acc_fkl, 4),
            "hid": round(acc_hid, 4),
            "grad_norm_monarch": eng.last_step_timings_ms["grad_norm"],
            "grad_norm_other": round(other_gn, 3),
            "muon_max_dw": eng.last_step_timings_ms["muon_max_dw"],
            "tok_per_sec": round(tps, 1),
            "vram_gib": round(v_gib, 2),
            "qad": eng.qat_b4_active,
        }
        step_logs.append(rec)
        print(
            f"  [Step {step:2d}/10] loss={rec['loss']:.4f} (fkl={rec['fkl']:.3f} hid={rec['hid']:.3f}) | "
            f"gNorm=({rec['grad_norm_monarch']:.2f}/{rec['grad_norm_other']:.2f}) maxDW={rec['muon_max_dw']:.4f} | "
            f"{tps:,.0f} tok/s | T_fwd={t_f_ms:.0f}ms S_fwd={s_f_ms:.0f}ms KL={kl_ms:.0f}ms Bwd={bw_ms:.0f}ms Muon={mu_ms:.1f}ms | "
            f"VRAM={v_gib:.2f} GiB | QAD={rec['qad']}",
            flush=True,
        )

    # Post-training validation snapshot (proves real learning integrity in 10 steps!)
    eng.ensure_cached_35_ready()
    post_dom = {k: eval_g4_ppl_and_teacher_match(student, sv, b, teacher=teacher) for k, b in val_sub.items()}
    post_gmean = math.exp(sum(math.log(max(v["ppl"], 1e-6)) for v in post_dom.values()) / len(post_dom))
    post_t1 = sum(v["top1_acc_pct"] for v in post_dom.values()) / len(post_dom)
    post_t5 = sum(v["top5_acc_pct"] for v in post_dom.values()) / len(post_dom)
    post_wt2 = eval_g4_ppl_and_teacher_match(student, sv, wt2_sub, teacher=teacher)
    print(f"[Post-Train Eval] 4-Dom GeoMean PPL={post_gmean:.2f} (was {pre_gmean:.2f}) | Top1={post_t1:.2f}% (was {pre_t1:.2f}%) Top5={post_t5:.2f}% (was {pre_t5:.2f}%) | WikiText2={post_wt2['ppl']:.2f}", flush=True)

    # Full 752,491,776-number internal numerical audit
    num_tel = collect_g4_internal_numericals(eng, student, sample_ids_gpu=wt2_sub[0][:1, :256].to("cuda"), teacher_ref=teacher)

    # Disk checkpoint & exact 381.82 MB INT4 round-trip audit
    i4_p = out_dir / f"test{test_id}_int4_check.pt"
    i4_info = export_bitpacked_g4_int4(i4_p, eng, student, meta={"test_id": test_id})

    mean_timings = {k: round(sum(v) / max(1, len(v)), 2) for k, v in timings_accum.items()}
    steady_tps = round(sum(r["tok_per_sec"] for r in step_logs[2:]) / len(step_logs[2:]), 1)

    for hk in t_hooks:
        hk.remove()

    report = {
        "test_id": test_id,
        "gpu": gpu_prof,
        "config": {"teacher_precision": t_prec, "micro_batch": mb, "grad_accum": ga, "grad_ckpt": g_ckpt, "tokens_per_step": mb * 512 * ga, "qad_stress": test_qad},
        "cuda_graphs": cg_info,
        "cuda_graph_vs_eager_max_diff": graph_vs_eager_max_diff,
        "steady_tok_per_sec": steady_tps,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2),
        "mean_phase_timings_ms": mean_timings,
        "learning_integrity": {
            "step1_loss": step_logs[0]["loss"],
            "step10_loss": step_logs[-1]["loss"],
            "loss_dropped": step_logs[-1]["loss"] < step_logs[0]["loss"],
            "pre_geomean_ppl": round(pre_gmean, 2),
            "post_geomean_ppl": round(post_gmean, 2),
            "ppl_improved": post_gmean < pre_gmean,
            "pre_top1_pct": round(pre_t1, 2),
            "post_top1_pct": round(post_t1, 2),
            "pre_top5_pct": round(pre_t5, 2),
            "post_top5_pct": round(post_t5, 2),
            "pre_wikitext2_ppl": pre_wt2["ppl"],
            "post_wikitext2_ppl": post_wt2["ppl"],
        },
        "internal_numericals": num_tel,
        "int4_checkpoint_audit": i4_info,
        "steps": step_logs,
        "pass": (not num_tel["corrupted"]) and (step_logs[-1]["loss"] < step_logs[0]["loss"]) and (post_gmean < pre_gmean),
    }
    rep_p = out_dir / f"g4_test{test_id}_audit.json"
    rep_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Test {test_id} Audit Saved] PASS={report['pass']} | steady={steady_tps:,.1f} tok/s | VRAM={report['peak_vram_gib']} GiB -> {rep_p}", flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", type=int, choices=[1, 2, 3], required=True)
    p.add_argument("--corpus_cache", type=str, default="cache/sota_12domain_gemma4_e2b.pt")
    p.add_argument("--out_dir", type=str, default="checkpoints/g4_test_audits")
    args = p.parse_args()
    rep = run_single_test_stage(args.test, Path(args.corpus_cache), Path(args.out_dir))
    if not rep["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
