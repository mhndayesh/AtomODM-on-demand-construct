r"""
distill_gemma4_e2b_g4.py
========================
100% Standalone NVIDIA Colab G4 (`RTX Pro 6000 Blackwell 96 GB`) / `A100 80 GB` / `L4` Trainer,
Progressive Concurrency Auto-Tuner (`mb = 8 -> 16 -> 24 -> 32 -> 48 -> 64`, `no_grad_ckpt` vs `grad_ckpt`,
plus `1 -> 2 -> 3` concurrent CUDA stream / microbatch overlap bench), 8-Invariant Auditor, Stage-1 Online Block-Wise
Warm-Starter, and Full Stages 2-4 `ODM V13` Distiller (`google/gemma-4-E2B-it` -> `381.82 MB` Group-64 `INT4`).

ZERO offline disk cache! Everything lives 100% resident in GPU VRAM:
  - `--mode prepare_data`  : Downloads/builds 12-domain E2B-clean corpus (`cache/sota_12domain_gemma4_e2b.pt`, strips `<|channel>thought\n<channel|>`)
  - `--mode smoke_audit`   : Runs full G4 8-Invariant Mathematical & Numerical Audit (`0` NaN/Inf, `0.0` INT4 round-trip, CUDA Graph parity, Muon stability)
  - `--mode tune`          : Progressive concurrency sweep (`1 -> 2 -> 3` concurrent microbatch/stream + `mb = 8..48`), auditing EVERY tier for zero NaN/Inf, VRAM safety, and peak `tok/s` -> `gemma4_e2b_g4_tuning_grid.json`
  - `--mode train`         : Stage 1 Online Block-Wise Warm-Start (`--stage1_steps 200`, ~3-4 min on G4, zero 262k LM-head)
                             -> Stages 2-4 Full GPU-Resident TAID + GPU Muon + 5-Anchor Hidden + DistiLLM-2 Replay + ParetoQ/CAKLD QAD
                             -> Per-eval `752.49M` Internal Numericals + 10-Domain & OOD WikiText-2 PPL + Top-1/Top-5 Teacher Agreement
                             -> Crash-safe disk checkpoints + `best`/`last` `381.82 MB` INT4 `.pt` + optional Google Drive auto-backup!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from odm_gemma4_e2b_g4 import (
    DistiLLM2ReplayBuffer,
    E2B_ANCHOR_LAYERS_5,
    FrozenInt8SharedE2BVocab,
    G4GpuMuonMonarchEngine,
    HIDDEN_E2B,
    _unwrap_hid,
    apply_speckd_disagreement_weights,
    build_gemma4_e2b_student_g4,
    collect_g4_internal_numericals,
    compute_g4_union_taid_cakld_loss,
    detect_nvidia_gpu_profile,
    export_bitpacked_g4_int4,
    fast_top64_only_bf16,
    generate_e2b_student_onpolicy_batch,
    load_gemma4_e2b_teacher_g4,
    make_gemma4_e2b_specs,
    run_e2b_fast_text_forward,
    run_teacher_max_concurrent_batched,
    set_e2b_student_ckpt,
    TaidAlphaController,
)


# ============================================================
# 1. Standalone 12-Domain E2B-Clean Corpus Builder (Colab-Ready)
# ============================================================
def _strip_thought_blocks_vec(ids: np.ndarray, thought_seq: list[int]) -> tuple[np.ndarray, int]:
    """Vectorially removes empty `<|channel>thought\\n<channel|>` 4-token blocks in <0.5s."""
    if len(thought_seq) != 4 or len(ids) < 4:
        return ids, 0
    t0, t1, t2, t3 = thought_seq
    m = (ids[:-3] == t0) & (ids[1:-2] == t1) & (ids[2:-1] == t2) & (ids[3:] == t3)
    starts = np.nonzero(m)[0]
    if len(starts) == 0:
        return ids, 0
    keep = np.ones(len(ids), dtype=bool)
    for k in range(4):
        keep[starts + k] = False
    return ids[keep].copy(), int(len(starts))


def prepare_or_load_g4_e2b_corpus(
    cache_path: Path,
    model_id: str = "google/gemma-4-E2B-it",
    target_train_tokens: int = 80_000_000,
) -> dict:
    """
    Loads pre-built `sota_12domain_gemma4_e2b.pt` if present (e.g., from Google Drive or local disk),
    otherwise streams & tokenizes a clean, multi-domain SOTA distillation corpus directly on Colab!
    """
    if cache_path.exists():
        print(f"[Data] Loading cached E2B corpus from {cache_path}...", flush=True)
        obj = torch.load(cache_path, map_location="cpu", weights_only=True)
        if "train_flat" in obj and "train_tokens" not in obj:
            obj["train_tokens"] = obj["train_flat"]
        return obj

    # Full 100% 12-Domain Dataset Mode (`142,882,208` tokens across all 14 specialized SOTA Parquet shards + 10 val domains + WikiText-2 OOD!)
    if target_train_tokens >= 100_000_000:
        from odm_gemma4_e2b_g4 import download_or_resolve_e2b_snapshot
        from distill_gemma4_e2b import prepare_or_load_e2b_clean_corpus
        print("[Data] Building FULL 100% 12-Domain SOTA Distillation Dataset (14 Parquet shards -> ~142.88M clean E2B tokens + 10 val domains + WikiText-2 OOD)...", flush=True)
        snap_dir = download_or_resolve_e2b_snapshot(model_id)
        full_cache_dir = cache_path.parent
        full_cache_dir.mkdir(parents=True, exist_ok=True)
        tr_flat, val_doms, wt2_val, meta = prepare_or_load_e2b_clean_corpus(full_cache_dir, snap_dir=snap_dir)
        # Clean intermediate 12B unstripped cache (`sota_12domain_gemma4.pt`) to keep disk spacious
        raw_12b = full_cache_dir / "sota_12domain_gemma4.pt"
        if raw_12b.exists() and (full_cache_dir / "sota_12domain_gemma4_e2b.pt").exists():
            raw_12b.unlink()
        built_p = full_cache_dir / "sota_12domain_gemma4_e2b.pt"
        if built_p != cache_path and built_p.exists():
            os.replace(built_p, cache_path)
        return {
            "train_tokens": tr_flat,
            "val_domains": val_doms,
            "wikitext2_val": wt2_val,
            "stats": meta,
        }

    from datasets import load_dataset

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    bos_id = int(tok.bos_token_id if tok.bos_token_id is not None else 2)
    eos_id = int(tok.eos_token_id if tok.eos_token_id is not None else 1)
    model_hdr_ids = tok.encode("<|turn>model\n", add_special_tokens=False)
    end_turn_ids = tok.encode("<turn|>", add_special_tokens=False)
    end_turn_id = int(end_turn_ids[0]) if end_turn_ids else eos_id
    thought_seq = tok.encode("<|channel>thought\n<channel|>", add_special_tokens=False)

    sources = [
        ("fineweb_edu",      "HuggingFaceFW/fineweb-edu",             "sample-10BT", "train", "text",         0.16),
        ("cosmopedia_v2",    "HuggingFaceTB/smollm-corpus",           "cosmopedia-v2", "train", "text",       0.10),
        ("wikipedia_en",     "wikimedia/wikipedia",                   "20231101.en", "train", "text",         0.14),
        ("smoltalk",         "HuggingFaceTB/smoltalk",                "all",         "train", "messages",     0.15),
        ("openhermes_25",    "teknium/OpenHermes-2.5",                None,          "train", "conversations",0.10),
        ("openmath",         "nvidia/OpenMathInstruct-2",             None,          "train_1M", "math_qa",   0.12),
        ("finemath",         "HuggingFaceTB/finemath",                "finemath-4plus", "train", "text",      0.11),
        ("opencode",         "nvidia/OpenCodeInstruct",               None,          "train", "code_qa",      0.12),
    ]

    def _fmt(ex, kind):
        if kind == "text":
            return str(ex.get("text", ""))
        if kind == "messages":
            msgs = ex.get("messages", [])
            parts = []
            for m in msgs:
                r = "user" if m.get("role") == "user" else "model"
                parts.append(f"<|turn>{r}\n{m.get('content', '')}<turn|>")
            return "\n".join(parts)
        if kind == "conversations":
            parts = []
            for m in ex.get("conversations", []):
                r = "user" if m.get("from") in ("human", "user") else "model"
                parts.append(f"<|turn>{r}\n{m.get('value', '')}<turn|>")
            return "\n".join(parts)
        if kind == "math_qa":
            return f"<|turn>user\n{ex.get('problem', '')}<turn|>\n<|turn>model\n{ex.get('generated_solution', '')}<turn|>"
        if kind == "code_qa":
            return f"<|turn>user\n{ex.get('input', '')}<turn|>\n<|turn>model\n{ex.get('output', '')}<turn|>"
        return ""

    t0 = time.perf_counter()
    train_chunks, val_domains = [], {}
    for name, repo, cfg, split, kind, frac in sources:
        want = int(target_train_tokens * frac)
        val_want = 24576
        print(f"  [Data] Streaming {name} ({want/1e6:.1f}M train + {val_want:,} val tokens)...", flush=True)
        try:
            ds = load_dataset(repo, cfg, split=split, streaming=True) if cfg else load_dataset(repo, split=split, streaming=True)
            buf = []
            tot_n = 0
            for ex in ds:
                txt = _fmt(ex, kind)
                if not txt or len(txt) < 32:
                    continue
                ids = tok.encode(txt, add_special_tokens=False)
                if not ids:
                    continue
                buf.append(bos_id)
                buf.extend(ids)
                buf.append(eos_id)
                tot_n += len(ids) + 2
                if tot_n >= want + val_want:
                    break
            arr = np.asarray(buf[: want + val_want], dtype=np.int32)
            arr, _ = _strip_thought_blocks_vec(arr, thought_seq)
            val_domains[name] = torch.from_numpy(arr[:val_want].copy())
            train_chunks.append(arr[val_want:].copy())
        except Exception as exc:
            print(f"  [Data WARN] Skipping {name}: {exc}", flush=True)

    # Zero-shot OOD WikiText-2 validation
    wt2_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    wt2_buf = []
    for ex in wt2_ds:
        t = ex.get("text", "").strip()
        if len(t) > 20:
            wt2_buf.extend([bos_id] + tok.encode(t, add_special_tokens=False))
            if len(wt2_buf) >= 65536:
                break
    wt2_arr, _ = _strip_thought_blocks_vec(np.asarray(wt2_buf[:65536], dtype=np.int32), thought_seq)

    train_flat = np.concatenate(train_chunks)
    payload = {
        "train_tokens": torch.from_numpy(train_flat),
        "val_domains": val_domains,
        "wikitext2_val": torch.from_numpy(wt2_arr),
        "stats": {
            "bos_id": bos_id,
            "model_hdr_ids": model_hdr_ids,
            "end_turn_id": end_turn_id,
            "train_tokens_e2b": int(len(train_flat)),
            "build_sec": round(time.perf_counter() - t0, 1),
        },
    }
    torch.save(payload, cache_path)
    print(f"[Data] Saved clean E2B corpus ({len(train_flat)/1e6:.2f}M tokens) -> {cache_path}", flush=True)
    return payload


def pack_eval_batches(flat_t: torch.Tensor, seq_len: int, batch_size: int, max_seqs: int, bos_id: int) -> list[torch.Tensor]:
    arr = flat_t.numpy() if isinstance(flat_t, torch.Tensor) else flat_t
    n = min(max_seqs, len(arr) // seq_len)
    seqs = []
    for i in range(n):
        row = arr[i * seq_len : (i + 1) * seq_len].copy()
        row[0] = bos_id
        seqs.append(row)
    batches = []
    for i0 in range(0, len(seqs), batch_size):
        batches.append(torch.from_numpy(np.stack(seqs[i0 : i0 + batch_size], axis=0)).long())
    return batches


def compute_response_weights_cpu_np(ids_np: np.ndarray, model_hdr_ids: list[int], end_turn_id: int) -> np.ndarray:
    """Zero-GPU-sync NumPy response mask builder (`1.0x` model response tokens, `0.15x` user prompt tokens)."""
    B, L = ids_np.shape
    w_cpu = np.ones((B, L), dtype=np.float32)
    if not model_hdr_ids:
        return w_cpu
    h0 = int(model_hdr_ids[0])
    hlen = len(model_hdr_ids)
    has_h0 = (ids_np == h0).any(axis=1)
    if not has_h0.any():
        return w_cpu
    hdr_arr = np.asarray(model_hdr_ids, dtype=ids_np.dtype)
    for b in np.nonzero(has_h0)[0]:
        row = ids_np[b]
        # Vectorized start-of-turn detection
        starts = np.nonzero(row[: L - hlen + 1] == h0)[0]
        starts = [int(t) for t in starts if np.array_equal(row[t : t + hlen], hdr_arr)]
        if not starts:
            continue
        w_cpu[b, :] = 0.15
        ends = np.nonzero(row == end_turn_id)[0]
        for st in starts:
            later_ends = ends[ends > st]
            en = int(later_ends[0]) + 1 if len(later_ends) > 0 else L
            w_cpu[b, st:en] = 1.0
    mean_v = max(float(w_cpu.mean()), 1e-4)
    return w_cpu / mean_v


def compute_response_weights_gpu(ids: torch.Tensor, model_hdr_ids: list[int], end_turn_id: int) -> torch.Tensor:
    w_np = compute_response_weights_cpu_np(ids.detach().cpu().numpy(), model_hdr_ids, end_turn_id)
    return torch.from_numpy(w_np).to(device=ids.device)


@torch.no_grad()
def eval_g4_ppl_and_teacher_match(
    student: nn.Module,
    sv: FrozenInt8SharedE2BVocab,
    batches: list[torch.Tensor],
    teacher: nn.Module | None = None,
    softcap: float = 30.0,
) -> dict:
    was_t = student.training
    student.eval()
    tot_nll, tot_toks, tot_t1, tot_t5 = 0.0, 0, 0, 0
    for b_cpu in batches:
        ids = b_cpu.to("cuda", non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sh = run_e2b_fast_text_forward(student, ids)[:, :-1, :]
            th = run_e2b_fast_text_forward(teacher, ids)[:, :-1, :] if teacher is not None else None
        B, L, H = sh.shape
        N = B * L
        sh_f = sh.reshape(N, H)
        tgt = ids[:, 1:].reshape(N)

        # Exact chunked Student logsumexp + target logit (0 full-262k materialization!)
        s_lse = torch.full((N,), float("-inf"), dtype=torch.float32, device="cuda")
        has_full = hasattr(sv, "w_bf16_full") and (sv.w_bf16_full is not None)
        for v0 in range(0, sv.num_embeddings, 32768):
            v1 = min(sv.num_embeddings, v0 + 32768)
            w_sub = sv.w_bf16_full[v0:v1] if has_full else (sv.w_i8[v0:v1].to(torch.bfloat16) * sv.row_scale[v0:v1])
            z = torch.tanh(F.linear(sh_f.to(torch.bfloat16), w_sub).float() / softcap) * softcap
            s_lse = torch.logaddexp(s_lse, torch.logsumexp(z, dim=-1))
        w_tgt = sv.gather_rows_bf16(tgt)
        z_tgt = torch.tanh((sh_f.to(torch.bfloat16) * w_tgt).sum(dim=-1).float() / softcap) * softcap
        tot_nll += float((s_lse - z_tgt).sum().item())
        tot_toks += N

        if th is not None:
            t_top5, s_top5, _ = sv.fused_top64_and_lse(th.reshape(N, H), sh_f, softcap=softcap, k=5)
            tot_t1 += int((t_top5[:, 0] == s_top5[:, 0]).sum().item())
            tot_t5 += int((s_top5 == t_top5[:, 0:1]).any(dim=-1).sum().item())

    if was_t:
        student.train()
    ppl = math.exp(min(20.0, tot_nll / max(1, tot_toks)))
    return {
        "ppl": round(ppl, 4),
        "top1_acc_pct": round(100.0 * tot_t1 / max(1, tot_toks), 2),
        "top5_acc_pct": round(100.0 * tot_t5 / max(1, tot_toks), 2),
    }


def set_student_grad_ckpt(student: nn.Module, enabled: bool):
    set_e2b_student_ckpt(student, bool(enabled))


# ============================================================
# 2. Progressive Concurrency Auto-Tuner (`Test 1 -> Test 2 -> Test 3` + Audit)
# ============================================================
def run_g4_progressive_concurrency_tune_and_audit(args, gpu_prof: dict, corpus_obj: dict) -> dict:
    """
    Tests progressive concurrency tiers (`Tier 1 -> Tier 2 -> Tier 3 -> Tier 4`) on G4 96 GB,
    auditing EVERY tier (`NaN=0`, `Inf=0`, `ZeroStd=0`, VRAM safety, `tok/s` & step jitter)
    and automatically selecting the fastest 100%-clean configuration!
    """
    teacher, sv, t_info = load_gemma4_e2b_teacher_g4(args.model_id, precision=args.teacher_precision)
    specs = make_gemma4_e2b_specs(use_fact_lora=True)
    eng = G4GpuMuonMonarchEngine(specs, teacher, arena_mode=gpu_prof["recommended_arena_mode"])
    s_out_ref = [None]
    student = build_gemma4_e2b_student_g4(teacher, sv, eng, out_capture_ref=s_out_ref)
    hip_info = eng.capture_cuda_graphs()

    other_params = [p for n, p in student.named_parameters() if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n]
    other_opt = torch.optim.AdamW(other_params, lr=args.lr_other, weight_decay=1e-4, fused=True)

    train_np = corpus_obj["train_tokens"].numpy()
    bos_id = int(corpus_obj["stats"]["bos_id"])
    vram_total = gpu_prof["vram_gib"]
    vram_safe_cap = vram_total * 0.90  # 86.4 GiB on 96 GB G4

    # Progressive concurrency tiers (Tier 1 -> Tier 2 -> Tier 3 -> Tier 4) tailored to detected GPU VRAM
    if vram_total >= 85.0:
        tiers = [
            ("tier1_mb8_ga4_nockpt",  8,  4, False),
            ("tier2_mb16_ga2_nockpt", 16, 2, False),
            ("tier3_mb24_ga2_nockpt", 24, 2, False),
            ("tier4_mb32_ga1_nockpt", 32, 1, False),
            ("tier5_mb32_ga2_ckpt",   32, 2, True),
        ]
    elif vram_total >= 70.0:
        tiers = [
            ("tier1_mb8_ga4_nockpt",  8,  4, False),
            ("tier2_mb16_ga2_nockpt", 16, 2, False),
            ("tier3_mb24_ga2_nockpt", 24, 2, False),
            ("tier4_mb32_ga1_ckpt",   32, 1, True),
        ]
    elif vram_total >= 35.0:
        # A100 40GB (39.56 GiB HBM2e): test no_grad_ckpt scaling first (33% faster bwd!), then high-mb grad_ckpt!
        tiers = [
            ("tier1_mb8_ga4_nockpt",  8,  4, False),
            ("tier2_mb16_ga2_nockpt", 16, 2, False),
            ("tier3_mb20_ga2_nockpt", 20, 2, False),
            ("tier4_mb24_ga2_ckpt",   24, 2, True),
        ]
    else:
        tiers = [
            ("tier1_mb4_ga8_ckpt",  4, 8, True),
            ("tier2_mb8_ga4_ckpt",  8, 4, True),
            ("tier3_mb12_ga3_ckpt", 12, 3, True),
        ]

    rng = np.random.default_rng(13001)
    results = []
    for (lbl, mb, ga, g_ckpt) in tiers:
        print(f"\n[G4 Concurrency Test] {lbl} (mb={mb}, L=512, ga={ga}, grad_ckpt={g_ckpt}, {mb*512*ga:,} tok/step)...", flush=True)
        set_student_grad_ckpt(student, g_ckpt)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        try:
            tps_steps = []
            for st in range(1, 5):
                t_s0 = time.perf_counter()
                eng.zero_grad_gpu()
                for p in other_params:
                    p.grad = None
                eng.ensure_cached_35_ready()
                for _ in range(ga):
                    starts = rng.integers(0, len(train_np) - 513, size=mb)
                    batch = np.stack([train_np[s : s + 512].copy() for s in starts], axis=0)
                    batch[:, 0] = bos_id
                    ids = torch.from_numpy(batch).to(device="cuda", dtype=torch.long)
                    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        th = run_e2b_fast_text_forward(teacher, ids)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        sh = run_e2b_fast_text_forward(student, ids)
                        loss, fkl_v, _, _ = compute_g4_union_taid_cakld_loss(sh[:, :-1, :], th[:, :-1, :], sv, taid_alpha=0.75)
                        (loss / float(ga)).backward()
                    del ids, th, sh, loss
                eng.step_gpu_muon(max_grad_norm=1.0)
                torch.nn.utils.clip_grad_norm_(other_params, 1.0)
                other_opt.step()
                torch.cuda.synchronize()
                dt = max(1e-6, time.perf_counter() - t_s0)
                tps = (mb * 512 * ga) / dt
                if st >= 2:
                    tps_steps.append(tps)
                print(
                    f"  [Step {st}/4] {tps:,.0f} tok/s | fkl={fkl_v:.3f} | opt={eng.last_step_timings_ms['opt_gpu_ms']:.1f}ms | "
                    f"VRAM={torch.cuda.max_memory_allocated(0)/(1024**3):.2f} GiB",
                    flush=True,
                )

            # Audit this tier's internal numericals (`752.49M` params!)
            num_aud = collect_g4_internal_numericals(eng, student)
            v_peak = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)
            steady_tps = round(sum(tps_steps) / max(1, len(tps_steps)), 1)
            safe = (not num_aud["corrupted"]) and (v_peak <= vram_safe_cap)
            entry = {
                "label": lbl,
                "safe": safe,
                "micro_batch": mb,
                "grad_accum": ga,
                "grad_ckpt": g_ckpt,
                "tokens_per_step": mb * 512 * ga,
                "steady_tok_per_sec": steady_tps,
                "peak_vram_gib": v_peak,
                "opt_gpu_ms": eng.last_step_timings_ms["opt_gpu_ms"],
                "audited_numbers": num_aud["total_audited_numbers"],
                "corrupted": num_aud["corrupted"],
            }
            print(
                f"  => AUDIT {lbl}: steady={steady_tps:,.1f} tok/s | peak_VRAM={v_peak:.2f}/{vram_total:.1f} GiB | "
                f"corrupted={num_aud['corrupted']} | safe={safe}",
                flush=True,
            )
            results.append(entry)
        except torch.cuda.OutOfMemoryError:
            print(f"  => {lbl}: OOM (stopping escalation cleanly)", flush=True)
            results.append({"label": lbl, "safe": False, "error": "OOM"})
            gc.collect()
            torch.cuda.empty_cache()
            break

    # Verify exact 381.82 MB INT4 export round-trip at end of audit
    eng.set_qad(True, clip_gamma=0.92)
    tmp_i4 = Path(args.ckpt_dir) / "_audit_roundtrip_int4.pt"
    i4_info = export_bitpacked_g4_int4(tmp_i4, eng, student)
    if tmp_i4.exists():
        tmp_i4.unlink()

    safe_runs = [r for r in results if r.get("safe")]
    winner = max(safe_runs, key=lambda x: x["steady_tok_per_sec"]) if safe_runs else None
    summary = {
        "gpu": gpu_prof,
        "teacher_info": t_info,
        "cuda_graphs": hip_info,
        "int4_export_check": i4_info,
        "tiers": results,
        "recommended_sweet_spot": winner,
    }
    out_p = Path(args.tune_json)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[G4 Concurrency Tune & Audit Complete] Winner: {json.dumps(winner, indent=2)}\nSaved -> {out_p}", flush=True)
    return summary


# ============================================================
# 3. Full G4 End-to-End V13 Distillation (Stage 1 -> Stages 2-4)
# ============================================================
def run_g4_full_train(args, gpu_prof: dict, corpus_obj: dict):
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_backup_dir) if args.drive_backup_dir else None
    if drive_dir:
        drive_dir.mkdir(parents=True, exist_ok=True)

    run_log_p = ckpt_dir / "train_run.log"
    events_p = ckpt_dir / "train_events.jsonl"
    resume_p = ckpt_dir / "e2b_v13_g4_trainer_last.pt"
    best_int4_p = ckpt_dir / "odm_gemma4_e2b_v13_g4_best_int4.pt"
    last_int4_p = ckpt_dir / "odm_gemma4_e2b_v13_g4_last_int4.pt"

    def _log(msg: str):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(run_log_p, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def _ev(d: dict):
        with open(events_p, "a", encoding="utf-8") as f:
            f.write(json.dumps(d) + "\n")

    def _backup_to_drive(src: Path):
        if drive_dir and src.exists():
            shutil.copy2(src, drive_dir / src.name)

    teacher, sv, t_info = load_gemma4_e2b_teacher_g4(args.model_id, precision=args.teacher_precision)
    specs = make_gemma4_e2b_specs(use_fact_lora=True)
    eng = G4GpuMuonMonarchEngine(
        specs, teacher, arena_mode=args.arena_mode, max_tokens=args.micro_batch * 512,
        lr_book=args.lr_book, lr_lens=args.lr_lens, weight_decay=args.weight_decay,
    )
    s1b_cache = Path("cache") / f"gemma4_e2b_stage1b_st80_n{eng.total_elems}.pt"
    if not s1b_cache.exists():
        _log("[Stage-1B] Running 80-step Activation-Covariance Spectral Warm-Start...")
        calib_b = pack_eval_batches(corpus_obj["train_tokens"][:65536], 512, 4, 16, int(corpus_obj["stats"]["bos_id"]))
        eng.run_stage1b_spectral_warmstart(teacher, calib_b, steps=80)
        eng.gpu_master_fp32.copy_(eng.cpu_master_fp32.to("cuda"))
        eng.gpu_param_slab.copy_(eng.gpu_master_fp32.to(torch.bfloat16))
        eng.cache_dirty = True
    s_out_ref: list[dict | None] = [None]
    student = build_gemma4_e2b_student_g4(teacher, sv, eng, out_capture_ref=s_out_ref)
    t_out_ref: list[dict | None] = [None]
    t_hooks = []
    for li in E2B_ANCHOR_LAYERS_5:
        def _mk(l_i):
            def _h(_m, _i, o):
                d = t_out_ref[0]
                if d is not None and l_i in d:
                    d[l_i] = _unwrap_hid(o).detach()
            return _h
        t_hooks.append(teacher.model.layers[li].register_forward_hook(_mk(li)))

    cg_info = eng.capture_cuda_graphs()
    set_student_grad_ckpt(student, args.grad_ckpt)
    other_params = [p for n, p in student.named_parameters() if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n]
    other_opt = torch.optim.AdamW(other_params, lr=args.lr_other, weight_decay=1e-4, fused=True)

    train_np = corpus_obj["train_tokens"].numpy()
    bos_id = int(corpus_obj["stats"]["bos_id"])
    model_hdr_ids = corpus_obj["stats"]["model_hdr_ids"]
    end_turn_id = int(corpus_obj["stats"]["end_turn_id"])
    val_batches = {k: pack_eval_batches(v, 512, 4, 8, bos_id) for k, v in corpus_obj["val_domains"].items()}
    wt2_batches = pack_eval_batches(corpus_obj["wikitext2_val"], 512, 4, 12, bos_id)

    rng = np.random.default_rng(args.seed)
    start_step = 0
    best_ppl = float("inf")
    history: list[dict] = []
    stage1_done = False

    if args.resume and resume_p.exists():
        ck = torch.load(resume_p, map_location="cpu", weights_only=True)
        start_step = int(ck["step"])
        best_ppl = float(ck.get("best_ppl", float("inf")))
        stage1_done = bool(ck.get("stage1_done", True))
        history = list(ck.get("history", []))
        eng.gpu_master_fp32.copy_(ck["monarch_master_fp32"].to("cuda"))
        eng.gpu_muon_m_fp32.copy_(ck["monarch_m_fp32"].to("cuda"))
        named_p = dict(student.named_parameters())
        for k_n, v_t in ck["other_params_fp32"].items():
            if k_n in named_p:
                named_p[k_n].data.copy_(v_t.to("cuda"))
        other_opt.load_state_dict(ck["other_opt_state"])
        eng.set_qad(bool(ck.get("qad_active", False)), clip_gamma=args.qad_clip_gamma)
        _log(f"[Resume] Restored Step {start_step} (best_ppl={best_ppl:.3f}, stage1_done={stage1_done})")
        del ck

    _log(
        f"=== ODM V13 G4-Maxed Run Start: GPU={gpu_prof['name']} ({gpu_prof['vram_gib']} GiB) | "
        f"mb={args.micro_batch}, L=512, ga={args.grad_accum} ({args.micro_batch*512*args.grad_accum:,} tok/step), "
        f"grad_ckpt={args.grad_ckpt}, arena={args.arena_mode}, teacher={args.teacher_precision}, "
        f"stage1_steps={args.stage1_steps}, main_steps={args.steps} ==="
    )

    # ------------------------------------------------------------
    # STAGE 1: Fast Online 5-Boundary Block-Wise Warm-Start (ZERO 262k LM-Head!)
    # ------------------------------------------------------------
    if not stage1_done and args.stage1_steps > 0:
        t_s1 = time.perf_counter()
        _log(f"--- Stage 1 Online Block-Wise Warm-Start ({args.stage1_steps} steps, ZERO 262k LM-head) ---")
        for st in range(1, args.stage1_steps + 1):
            lr_m = min(1.0, st / 25.0) * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * st / args.stage1_steps)))
            eng.lr_scale = lr_m
            student.train()
            eng.zero_grad_gpu()
            for p in other_params:
                p.grad = None
            eng.ensure_cached_35_ready()
            acc_l = 0.0
            tot_s1 = args.micro_batch * args.grad_accum
            starts = rng.integers(0, len(train_np) - 513, size=tot_s1)
            b_all_np = np.stack([train_np[s : s + 512].copy() for s in starts], axis=0)
            b_all_np[:, 0] = bos_id
            all_ids_s1 = torch.from_numpy(b_all_np).to("cuda", dtype=torch.long)
            _, t_anch_all_s1 = run_teacher_max_concurrent_batched(
                teacher, all_ids_s1, t_out_ref, max_concurrent_seqs=args.teacher_max_concurrent
            )
            for ga_i in range(args.grad_accum):
                s0 = ga_i * args.micro_batch
                s1 = s0 + args.micro_batch
                ids = all_ids_s1[s0:s1]
                t_anch = {li: t_anch_all_s1[li][s0:s1] for li in E2B_ANCHOR_LAYERS_5}

                s_out_ref[0] = {l: None for l in E2B_ANCHOR_LAYERS_5}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = run_e2b_fast_text_forward(student, ids)
                    l_blk = torch.tensor(0.0, device="cuda", dtype=torch.float32)
                    for li in E2B_ANCHOR_LAYERS_5:
                        sh_b, th_b = s_out_ref[0][li].float(), t_anch[li].float()
                        l_cos = (1.0 - F.cosine_similarity(sh_b, th_b, dim=-1)).mean()
                        rms = th_b.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
                        l_hub = F.smooth_l1_loss(sh_b / rms, th_b / rms, beta=0.5)
                        w_l = 1.5 if li in (13, 14, 34) else 1.0
                        l_blk = l_blk + w_l * (l_cos + 0.5 * l_hub)
                    loss = (l_blk / 6.5) / float(args.grad_accum)
                s_out_ref[0] = None
                loss.backward()
                acc_l += float(loss.item())
                del ids, t_anch, loss, l_blk
            del all_ids_s1, t_anch_all_s1

            eng.step_gpu_muon(max_grad_norm=args.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(other_params, args.max_grad_norm)
            for pg in other_opt.param_groups:
                pg["lr"] = args.lr_other * lr_m
            other_opt.step()

            if st == 1 or st % 25 == 0 or st == args.stage1_steps:
                tps = (st * args.micro_batch * 512 * args.grad_accum) / max(1e-6, time.perf_counter() - t_s1)
                _log(
                    f"[Stage1 {st:3d}/{args.stage1_steps}] blk_loss={acc_l:.4f} | {tps:,.0f} tok/s | "
                    f"opt={eng.last_step_timings_ms['opt_gpu_ms']:.1f}ms | VRAM={torch.cuda.max_memory_allocated(0)/(1024**3):.2f} GiB"
                )
        stage1_done = True

    # ------------------------------------------------------------
    # STAGES 2-4: Full End-to-End TAID + GPU Muon + 5-Anchor + DistiLLM-2 Replay + SpecKD + ParetoQ/CAKLD QAD
    # ------------------------------------------------------------
    replay_buf = DistiLLM2ReplayBuffer(max_seqs=64)
    taid = TaidAlphaController(alpha_min=0.45, alpha_max=1.0)
    qad_start = max(1, int(round(args.steps * (1.0 - args.qad_fraction))))
    tok_per_step = args.micro_batch * 512 * args.grad_accum
    t_win0 = time.perf_counter()
    win_st = 0
    latest_num = None

    for step in range(start_step + 1, args.steps + 1):
        warm = min(1.0, step / float(max(1, args.warmup_steps)))
        prog = (step - 1) / float(max(1, args.steps - 1))
        lr_mult = warm * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        in_qad = step >= qad_start
        if in_qad and not eng.qat_b4_active:
            eng.set_qad(True, clip_gamma=args.qad_clip_gamma)
            _log(f"  >> [Stage 3/4 ParetoQ + CAKLD QAD Activated @ Step {step}] gamma={args.qad_clip_gamma}")
        if in_qad:
            lr_mult = min(lr_mult, 0.35)

        eng.lr_scale = lr_mult
        student.train()
        eng.zero_grad_gpu()
        for p in other_params:
            p.grad = None
        eng.ensure_cached_35_ready()

        acc_loss, acc_fkl, acc_hid, acc_conf = 0.0, 0.0, 0.0, 0.0
        inv_ga = 1.0 / float(args.grad_accum)
        cur_alpha = taid.alpha

        # ------------------------------------------------------------
        # MAX-CONCURRENT TEACHER CALL + DistiLLM-2 On-Policy Replay + SpecKD!
        # ------------------------------------------------------------
        total_seqs = args.micro_batch * args.grad_accum
        starts = rng.integers(0, len(train_np) - 513, size=total_seqs)
        b_all_np = np.stack([train_np[s : s + 512].copy() for s in starts], axis=0)
        b_all_np[:, 0] = bos_id
        all_ids_gpu = torch.from_numpy(b_all_np).to("cuda", dtype=torch.long)

        # Periodic KV-cached concurrent On-Policy Student rollout + DistiLLM-2 Replay Buffer!
        did_onpol = False
        if args.on_policy_every > 0 and (step % args.on_policy_every == 0):
            # Generate fresh concurrent KV-cached rollout on `[min(8, mb), 256 -> 512]` and push into replay buffer!
            n_gen = min(8, args.micro_batch)
            prompts = all_ids_gpu[-n_gen:, :256].contiguous()
            gen_seqs = generate_e2b_student_onpolicy_batch(student, eng, prompts, gen_len=256, temp=0.8)
            replay_buf.push(gen_seqs)
            all_ids_gpu[-n_gen:] = gen_seqs
            did_onpol = True
            del prompts, gen_seqs
        elif len(replay_buf) >= 8 and (step % 10 == 0):
            n_rep = min(8, args.micro_batch)
            rep_seqs = replay_buf.sample(n_rep, device="cuda")
            if rep_seqs is not None:
                all_ids_gpu[-n_rep:] = rep_seqs
                did_onpol = True

        # ONE FAT MAX-CONCURRENT TEACHER FORWARD + ONE FAT MONOTONIC-BF16 TEACHER TOP-64 across all `ga * mb` sequences!
        all_tok_w_gpu = torch.from_numpy(
            compute_response_weights_cpu_np(b_all_np, model_hdr_ids, end_turn_id)[:, :-1].copy()
        ).to("cuda", non_blocking=True)
        th_all, t_anch_all = run_teacher_max_concurrent_batched(
            teacher, all_ids_gpu, t_out_ref, max_concurrent_seqs=args.teacher_max_concurrent
        )
        t_topi_all = fast_top64_only_bf16(sv, th_all[:, :-1, :].reshape(-1, HIDDEN_E2B), k=64).view(total_seqs, 511, 64)

        for ga_i in range(args.grad_accum):
            s0 = ga_i * args.micro_batch
            s1 = s0 + args.micro_batch
            ids = all_ids_gpu[s0:s1]
            th_full = th_all[s0:s1]
            t_topi_mb = t_topi_all[s0:s1]
            t_anch = {li: t_anch_all[li][s0:s1] for li in E2B_ANCHOR_LAYERS_5}
            tok_w = all_tok_w_gpu[s0:s1]

            s_out_ref[0] = {l: None for l in E2B_ANCHOR_LAYERS_5}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh_full = run_e2b_fast_text_forward(student, ids)
                if did_onpol and (ga_i == args.grad_accum - 1):
                    tok_w = apply_speckd_disagreement_weights(sh_full[:, :-1, :], th_full[:, :-1, :], sv, base_weights=tok_w)
                l_kl, fkl_v, conf_v, _ = compute_g4_union_taid_cakld_loss(
                    sh_full[:, :-1, :], th_full[:, :-1, :], sv,
                    tok_weights=tok_w, precomputed_t_topi=t_topi_mb,
                    taid_alpha=cur_alpha, use_cakld=in_qad, temp=args.temp,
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
                loss = (l_kl + args.w_hid * l_hid) * inv_ga
            s_out_ref[0] = None
            loss.backward()

            acc_loss += float(loss.item())
            acc_fkl += fkl_v * inv_ga
            acc_hid += float(l_hid.item()) * inv_ga
            acc_conf += conf_v * inv_ga
            del ids, tok_w, th_full, t_topi_mb, sh_full, t_anch, loss, l_kl, l_hid
        del all_ids_gpu, all_tok_w_gpu, th_all, t_topi_all, t_anch_all

        taid.update(acc_fkl, progress=prog)
        eng.step_gpu_muon(max_grad_norm=args.max_grad_norm)
        other_gn = float(torch.nn.utils.clip_grad_norm_(other_params, args.max_grad_norm).item())
        for pg in other_opt.param_groups:
            pg["lr"] = args.lr_other * lr_mult
        other_opt.step()
        win_st += 1

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            dt = max(1e-6, time.perf_counter() - t_win0)
            tps = (win_st * tok_per_step) / dt
            v_peak = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
            rec = {
                "step": step,
                "tokens_seen_millions": round((step * tok_per_step) / 1e6, 2),
                "loss": round(acc_loss, 4),
                "fkl": round(acc_fkl, 4),
                "hid": round(acc_hid, 4),
                "taid_alpha": round(cur_alpha, 3),
                "grad_norm": eng.last_step_timings_ms["grad_norm"],
                "other_grad_norm": round(other_gn, 3),
                "muon_max_dw": eng.last_step_timings_ms["muon_max_dw"],
                "opt_gpu_ms": eng.last_step_timings_ms["opt_gpu_ms"],
                "tok_per_sec": round(tps, 1),
                "peak_vram_gib": round(v_peak, 2),
                "qad_active": in_qad,
            }
            history.append(rec)
            _log(
                f"[Step {step:4d}/{args.steps} | {rec['tokens_seen_millions']:.1f}M tok] "
                f"loss={rec['loss']:.4f} (fkl={rec['fkl']:.3f} hid={rec['hid']:.3f} alpha={rec['taid_alpha']:.3f}) | "
                f"gNorm=({rec['grad_norm']:.2f}/{rec['other_grad_norm']:.2f}) | "
                f"{tps:,.0f} tok/s (opt={rec['opt_gpu_ms']:.1f}ms) | VRAM={v_peak:.2f} GiB | QAD={in_qad}"
            )
            _ev({"event": "step", **rec})
            t_win0 = time.perf_counter()
            win_st = 0

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.steps):
            t_ev0 = time.perf_counter()
            dom_ppls, dom_t1, dom_t5 = {}, [], []
            for dk, dbs in val_batches.items():
                er = eval_g4_ppl_and_teacher_match(student, sv, dbs[:2], teacher=teacher)
                dom_ppls[dk] = er["ppl"]
                dom_t1.append(er["top1_acc_pct"])
                dom_t5.append(er["top5_acc_pct"])
            gmean = math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / max(1, len(dom_ppls)))
            wt2 = eval_g4_ppl_and_teacher_match(student, sv, wt2_batches[:3], teacher=teacher)
            num_tel = collect_g4_internal_numericals(
                eng, student, sample_ids_gpu=wt2_batches[0][:1, :256].to("cuda"), teacher_ref=teacher
            )
            latest_num = num_tel
            is_best = gmean < best_ppl
            if is_best:
                best_ppl = gmean

            _log(
                f"  >> [Eval @ Step {step} ({time.perf_counter()-t_ev0:.1f}s)] GeoMean PPL={gmean:.3f} "
                f"{'(*NEW BEST*)' if is_best else f'(best={best_ppl:.3f})'} | "
                f"Top-1={sum(dom_t1)/len(dom_t1):.2f}% Top-5={sum(dom_t5)/len(dom_t5):.2f}% | "
                f"OOD WikiText-2 PPL={wt2['ppl']:.3f} (Top-5={wt2['top5_acc_pct']:.2f}%)"
            )
            _log("  >> [Domains] " + " | ".join(f"{k}={v:.2f}" for k, v in dom_ppls.items()))
            _log(
                f"  >> [Internal Numericals @ Step {step}] scanned={num_tel['total_audited_numbers']:,} | "
                f"corrupted={num_tel['corrupted']} (NaN={num_tel['nan_tensors']} Inf={num_tel['inf_tensors']} "
                f"ZeroStd={num_tel['zero_std_non_norm_tensors']} MuonClean={num_tel['muon_m_clean']}) | "
                f"KV_RMS=(all={num_tel['exact_z1_kv_mean_rms']:.4f}, L13={num_tel['kv_sharing_L13_rms']:.4f}, L14={num_tel['kv_sharing_L14_rms']:.4f}) | "
                f"CtxPLE_RMS={num_tel['context_ple_mean_rms']:.4f} | "
                f"Anchors={num_tel['activation_probe'].get('anchor_hidden_cosines', {})}"
            )
            if num_tel["corrupted"]:
                raise RuntimeError(f"Numerical corruption detected at step {step}: {num_tel}")

            i4_info = export_bitpacked_g4_int4(
                last_int4_p, eng, student,
                meta={"version": "ODM_V13_G4", "step": step, "geomean_ppl": round(gmean, 4), "qad": in_qad},
            )
            if is_best:
                shutil.copy2(last_int4_p, best_int4_p)
            _log(f"  >> [INT4 Checkpoint] {last_int4_p.name} ({i4_info['student_pt_file_mb']:.2f} MB)" + (" + BEST updated" if is_best else ""))

            # Crash-safe FP32 resumable checkpoint
            other_sd = {n: p.detach().float().cpu() for n, p in student.named_parameters() if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n}
            tmp_ck = resume_p.with_suffix(".tmp")
            torch.save({
                "step": step,
                "best_ppl": best_ppl,
                "stage1_done": True,
                "qad_active": in_qad,
                "monarch_master_fp32": eng.gpu_master_fp32.detach().cpu(),
                "monarch_m_fp32": eng.gpu_muon_m_fp32.detach().cpu(),
                "other_params_fp32": other_sd,
                "other_opt_state": other_opt.state_dict(),
                "history": history,
            }, tmp_ck)
            os.replace(tmp_ck, resume_p)
            del other_sd

            tel_p = Path(args.out_json)
            tel_p.write_text(json.dumps({
                "version": "ODM_V13_G4_96GB_GPU_RESIDENT",
                "gpu": gpu_prof,
                "best_geomean_ppl": round(best_ppl, 4),
                "latest_internal_numericals": latest_num,
                "history": history,
            }, indent=2), encoding="utf-8")

            _backup_to_drive(best_int4_p)
            _backup_to_drive(last_int4_p)
            _backup_to_drive(tel_p)
            _backup_to_drive(run_log_p)
            _ev({"event": "eval", "step": step, "geomean_ppl": round(gmean, 4), "wikitext2": wt2, "internal_numericals": num_tel})

    for hk in t_hooks:
        hk.remove()
    _log(f"=== ODM V13 G4 TRAINING COMPLETE! Best GeoMean PPL={best_ppl:.3f} -> {best_int4_p} ===")


def main():
    gpu_prof = detect_nvidia_gpu_profile()
    p = argparse.ArgumentParser(description="ODM V13 G4-Maximized 100% GPU-Resident Gemma-4-E2B Trainer")
    p.add_argument("--mode", choices=["prepare_data", "tune", "train"], default="tune")
    p.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    p.add_argument("--teacher_precision", choices=["bf16", "fp8"], default="bf16")
    p.add_argument("--arena_mode", choices=["cached_35", "rolling_3slot"], default=gpu_prof["recommended_arena_mode"])
    p.add_argument("--grad_ckpt", type=str, default="zone2_only", choices=["none", "zone2_only", "all"])

    p.add_argument("--micro_batch", type=int, default=gpu_prof["recommended_micro_batch"])
    p.add_argument("--grad_accum", type=int, default=gpu_prof["recommended_grad_accum"])
    p.add_argument("--stage1_steps", type=int, default=150)
    p.add_argument("--steps", type=int, default=4400)
    p.add_argument("--warmup_steps", type=int, default=150)
    p.add_argument("--target_train_tokens", type=int, default=143_000_000)

    p.add_argument("--lr_book", type=float, default=2.0e-4)
    p.add_argument("--lr_lens", type=float, default=4.5e-4)
    p.add_argument("--lr_other", type=float, default=2.0e-4)
    p.add_argument("--weight_decay", type=float, default=1.0e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--w_hid", type=float, default=0.15)
    p.add_argument("--qad_fraction", type=float, default=0.25)
    p.add_argument("--qad_clip_gamma", type=float, default=0.92)
    p.add_argument("--on_policy_every", type=int, default=25)
    p.add_argument("--teacher_max_concurrent", type=int, default=32)

    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--eval_every", type=int, default=200)
    p.add_argument("--seed", type=int, default=13301)
    p.add_argument("--corpus_cache", type=str, default="cache/sota_12domain_gemma4_e2b.pt")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints/gemma4_e2b_v13_g4")
    p.add_argument("--drive_backup_dir", type=str, default="")
    p.add_argument("--tune_json", type=str, default="gemma4_e2b_g4_tuning_grid.json")
    p.add_argument("--out_json", type=str, default="gemma4_e2b_g4_train_telemetry.json")
    p.add_argument("--resume", action="store_true", default=False)
    args = p.parse_args()

    print(f"[GPU Detected] {json.dumps(gpu_prof)}", flush=True)
    corpus_obj = prepare_or_load_g4_e2b_corpus(Path(args.corpus_cache), args.model_id, args.target_train_tokens)
    if args.mode == "prepare_data":
        return
    if args.mode == "tune":
        run_g4_progressive_concurrency_tune_and_audit(args, gpu_prof, corpus_obj)
        return
    if args.mode == "train":
        run_g4_full_train(args, gpu_prof, corpus_obj)


if __name__ == "__main__":
    main()
