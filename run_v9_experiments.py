"""
run_v9_experiments.py
---------------------
Dual-GPU Isolated-Process Zero-P2P Exact-DDP Runner for ODM V9 Upgrades:
  1. `--mode qat_v8_12k`:
       Loads our finished Step-12,000 V8 FP32 master checkpoint (`65.43 MB` `PTQ_B8_L4` = `16.91` 7-domain PPL),
       measures naive Per-Row `PTQ_B4_L4` vs Group-64 `PTQ_B4_L4`, runs `500` Dual-GPU low-LR `QAT_B4_L4` polish steps
       (`4.10M` tokens), and exports + round-trip verifies a real `~37.2 MB` (`22.6x` smaller!) bit-packed `INT4-Book + INT4-Lens` model.
  2. `--mode train_v9`:
       Trains & benchmarks any combination of:
         - `--asymmetric 1` (`K_attn = 2, b_attn = 8` + `K_mlp = 4, b_gu = 16, b_down = 32`)
         - `--fact_lora 1` (SVD-initialized per-layer MLP Fact Residual `U_l @ V_l`, `r_gu = 16, r_down = 32`, `0` extra GEMMs)
         - `--engram 1` (`131,072 x 128` System-RAM Token Bigram/Trigram Engram Fact Dictionary, `0.0 MB` permanent VRAM table)
         - `--qat_last_steps N` (Group-64 `INT4` Straight-Through QAT polish exporting `~39.0 MB` `QAT_B4_L4` Brain + `8.5 MB` INT4 RAM Engram!)
"""

import argparse
import json
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["OMP_NUM_THREADS"] = "12"
os.environ["MKL_NUM_THREADS"] = "12"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(12)

from odm_monarch_core import (
    QWEN3_LOCAL_PATH,
    quantize_per_row_symmetric,
    collect_input_covariances,
    stage1b_upgraded_warmstart,
    tokenize_split_flat,
    pack_eval_batches,
    RandomSpanPinnedStreamer,
    eval_teacher_agreement,
    _unwrap_hid,
)
from pilot_v7_fused_dual import (
    patch_qwen3_layer_for_v7,
    eval_ppl_v7,
    create_kill_on_close_job,
    assign_proc_to_job,
    close_job_object,
)
from fast_monarch_gen import patch_qwen3_fused_rmsnorm
from distill_v8_full import (
    build_or_load_full_8source_corpus,
    compute_hybrid_union_kl_gkd_loss,
    eval_all_7domains_ppl,
)
from odm_v9_engram_asym_qat import (
    fake_quant_int4_g64_inplace_or_out,
    make_v9_bucket_specs,
    build_v9_orig_banks,
    compute_v9_shm_elem_counts,
    V9AsymMonarchEngine,
    SystemRamEngramDictionary,
    ContextGatedEngramInjector,
    V9LayerWrapper,
    attach_engram_prehook_to_qwen3,
    export_bitpacked_v9_b4_l4,
    load_bitpacked_v9_b4_l4,
    V9HipGraphGenerator,
)
from odm_v9_1_deepseek_engram import (
    make_v9_1_bucket_specs,
    build_or_load_canonical_token_map,
    DeepSeekSystemRamEngram,
    DeepSeekPLECollisionGateInjector,
    attach_deepseek_engram_prehook,
    V9_1HipGraphGenerator,
)


def set_v9_ckpt(student, flag: bool):
    for lyr in student.model.layers:
        lyr.ckpt_active = flag


@torch.no_grad()
def load_v8_fp32_ckpt_into_v9_uniform(ckpt_path: Path, engine: V9AsymMonarchEngine, student, device="cuda"):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for m in engine.buckets_meta:
        bname = m["name"]
        st = engine.bucket_store[bname]
        src = ckpt["monarch_buckets"][bname]
        for kb in range(m["n_books_bkt"]):
            st["book"][kb].data.copy_(src["book"][kb].to(device))
        for k in range(engine.n_groups):
            for ln in ("A", "B", "C", "D"):
                st[ln][k].data.copy_(src[ln][k].to(device))
    named = dict(student.named_parameters())
    for n, t in ckpt["rmsnorms"].items():
        if n in named:
            named[n].data.copy_(t.to(device))
    engine.build_all_sync()
    return ckpt["meta"]


@torch.no_grad()
def eval_v9_quant_mode_7domains(student, engine: V9AsymMonarchEngine, engram: SystemRamEngramDictionary | None,
                                domain_val_batches: dict, mode: str, device="cuda"):
    """
    Non-destructively evaluates 7-domain geometric-mean PPL under:
      - `mode == 'per_row_b4_l4'` : naive 1-scale-per-row INT4 Books + block INT4 Lenses
      - `mode == 'g64_b4_l4'`     : Group-64 INT4 Books + Group-64 INT4 Lenses (+ FactLoRA + Engram)
      - `mode == 'b8_l4'`         : Per-row INT8 Books + Group-64 INT4 Lenses (+ FactLoRA + Engram)
    Restores exact FP32 master weights afterward!
    """
    engine.wait_all_async_idle()
    prev_qat = engine.qat_b4_active
    engine.qat_b4_active = False

    backups = []
    for m in engine.buckets_meta:
        st = engine.bucket_store[m["name"]]
        for kb in range(m["n_books_bkt"]):
            pb = st["book"][kb]
            backups.append((pb, pb.data.detach().cpu().clone()))
            if mode == "per_row_b4_l4":
                for mi in range(m["M"]):
                    pb.data[mi].copy_(quantize_per_row_symmetric(pb.data[mi], bits=4))
            elif mode == "g64_b4_l4":
                pb.data.copy_(fake_quant_int4_g64_inplace_or_out(pb.data, 64))
            elif mode == "b8_l4":
                for mi in range(m["M"]):
                    pb.data[mi].copy_(quantize_per_row_symmetric(pb.data[mi], bits=8))
        for k in range(engine.n_groups):
            for ln in ("A", "B", "C", "D"):
                pl = st[ln][k]
                backups.append((pl, pl.data.detach().cpu().clone()))
                pl.data.copy_(fake_quant_int4_g64_inplace_or_out(pl.data, 64))
            if m["fact_rank"] > 0:
                for fn in ("U", "V"):
                    pf = st[fn][k]
                    backups.append((pf, pf.data.detach().cpu().clone()))
                    pf.data.copy_(fake_quant_int4_g64_inplace_or_out(pf.data, 64))

    eng_backup = None
    if engram is not None:
        eng_backup = engram.weight_cpu.clone()
        engram.quantize_table_int4_inplace()

    engine.build_all_sync()
    try:
        gm, doms = eval_all_7domains_ppl(student, domain_val_batches, device=device)
    finally:
        for p_t, cpu_c in backups:
            p_t.data.copy_(cpu_c.to(p_t.device))
        if engram is not None and eng_backup is not None:
            engram.weight_cpu.copy_(eng_backup)
        engine.qat_b4_active = prev_qat
        engine.build_all_sync()
    return gm, doms


@torch.no_grad()
def sample_v9_onpolicy_draft(student, fast_gen: V9HipGraphGenerator, seed_batch: torch.Tensor,
                             prefix_len: int = 192, gen_len: int = 64):
    was_train = student.training
    was_ckpt = bool(student.model.layers[0].ckpt_active)
    student.eval()
    set_v9_ckpt(student, False)
    fast_gen.refresh_norm_weights()

    flat_seed = seed_batch.reshape(-1)
    b_conc = min(fast_gen.max_B, flat_seed.numel() // prefix_len)
    prefixes = flat_seed[:b_conc * prefix_len].view(b_conc, prefix_len)
    try:
        draft_ids = fast_gen.generate(prefixes, max_new_tokens=gen_len, do_sample=True, temperature=0.85, top_p=0.95)
    finally:
        if was_ckpt:
            set_v9_ckpt(student, True)
        if was_train:
            student.train()
    return draft_ids


def audit_v9_integrity(engine: V9AsymMonarchEngine, student, engram: SystemRamEngramDictionary | None):
    engine.wait_all_async_idle()
    nan_cnt, inf_cnt, zero_std_cnt, total_nums = 0, 0, 0, 0
    param_l1 = 0.0
    all_p = [p for grp in engine.group_params for p in grp] + [p for p in student.parameters() if p.requires_grad]
    for p in all_p:
        d = p.data.float()
        total_nums += d.numel()
        if torch.isnan(d).any().item():
            nan_cnt += 1
        if torch.isinf(d).any().item():
            inf_cnt += 1
        if d.numel() > 16 and d.std().item() == 0.0:
            zero_std_cnt += 1
        param_l1 += float(d.abs().double().sum().item())
    for s in engine.slabs_W.values():
        total_nums += s.numel()
        if torch.isnan(s).any().item():
            nan_cnt += 1
        if torch.isinf(s).any().item():
            inf_cnt += 1
    if engram is not None:
        ew = engram.weight_cpu
        total_nums += ew.numel()
        if torch.isnan(ew).any().item():
            nan_cnt += 1
        if torch.isinf(ew).any().item():
            inf_cnt += 1
    return {
        "total_numbers_scanned": total_nums,
        "nan_tensors": nan_cnt,
        "inf_tensors": inf_cnt,
        "zero_std_tensors": zero_std_cnt,
        "param_l1": round(param_l1, 3),
        "corrupted": (nan_cnt > 0 or inf_cnt > 0),
    }


def run_v9_worker(args, shm_names: dict | None = None):
    t_start = time.perf_counter()
    device = "cuda"
    rank = args.rank
    world_size = args.world_size
    vram_cap = args.vram_cap_gb if rank == 0 else min(args.vram_cap_gb, 9.2)
    torch.cuda.set_per_process_memory_fraction(min(0.80, vram_cap / 16.0))

    local_tok_per_step = args.micro_batch * args.seq_len
    global_tok_per_step = local_tok_per_step * world_size

    if rank == 1:
        time.sleep(1.2)

    tokenizer = AutoTokenizer.from_pretrained(QWEN3_LOCAL_PATH)
    teacher = AutoModelForCausalLM.from_pretrained(QWEN3_LOCAL_PATH, dtype=torch.bfloat16).to(device)
    patch_qwen3_fused_rmsnorm(teacher)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    cache_path = Path(__file__).parent / "cache" / "sota_full_8source_v2_qwen3.pt"
    train_flat, val_domains, _ = build_or_load_full_8source_corpus(cache_path, tokenizer, teacher, device=device)

    domain_val_batches = {
        dname: pack_eval_batches(vflat, seq_len=args.seq_len, batch_size=2, max_seqs=8)
        for dname, vflat in val_domains.items()
    }
    fast_val_batches = [b[0] for b in domain_val_batches.values() if len(b) > 0]
    calib_batches = pack_eval_batches(train_flat[:24 * args.seq_len], seq_len=args.seq_len, batch_size=1, max_seqs=20)

    is_qat_v8_mode = (args.mode == "qat_v8_12k")
    use_v9_1 = False if is_qat_v8_mode else bool(args.v9_1_deepseek)
    use_asym = False if is_qat_v8_mode else bool(args.asymmetric)
    use_fact_lora = False if is_qat_v8_mode else bool(args.fact_lora)
    use_engram = False if is_qat_v8_mode else (bool(args.engram) or use_v9_1)

    specs = (
        make_v9_1_bucket_specs(use_mlp_fact_lora=use_fact_lora)
        if use_v9_1
        else make_v9_bucket_specs(asymmetric=use_asym, use_mlp_fact_lora=use_fact_lora)
    )

    streamer = RandomSpanPinnedStreamer(
        train_flat, batch_size=args.micro_batch, seq_len=args.seq_len,
        device=device, seed=7001 + rank * 1009,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    student = AutoModelForCausalLM.from_pretrained(QWEN3_LOCAL_PATH, dtype=torch.float32)
    n_layers = len(student.model.layers)
    orig_banks = build_v9_orig_banks(teacher, specs, n_layers=n_layers)

    eng_ref, s_out_ref, eng_buf_ref = [None], [None], [None]
    inject_layers = ({2, 9, 16, 23} if use_v9_1 else {6, 13, 20, 26}) if use_engram else set()
    for l in range(n_layers):
        patch_qwen3_layer_for_v7(student.model.layers[l], eng_ref, l)
        if l in inject_layers:
            inj = DeepSeekPLECollisionGateInjector(1024, 128) if use_v9_1 else ContextGatedEngramInjector(1024, 256)
        else:
            inj = None
        student.model.layers[l] = V9LayerWrapper(student.model.layers[l], eng_ref, l, s_out_ref, eng_buf_ref, injector=inj)

    student.model.embed_tokens = teacher.model.embed_tokens
    if hasattr(student, "lm_head"):
        student.lm_head = teacher.lm_head
    patch_qwen3_fused_rmsnorm(student)
    student = student.to(device)
    orig_banks = orig_banks.to(device)

    t_stage1_s, avg_cos = 0.0, 0.0
    if rank == 0 and not is_qat_v8_mode:
        R_factors, t_cov = collect_input_covariances(teacher, calib_batches, device=device)
        t_s1, avg_cos = stage1b_upgraded_warmstart(
            orig_banks, teacher, R_factors, steps=args.stage1_steps,
            lr_book=1.5e-3, lr_lens=8.0e-3, device=device,
        )
        t_stage1_s = t_cov + t_s1
        del R_factors
        torch.cuda.empty_cache()

    engine = V9AsymMonarchEngine(
        orig_banks, specs, teacher=(teacher if (use_fact_lora and not is_qat_v8_mode) else None),
        n_layers=n_layers, n_groups=4, max_tokens=local_tok_per_step,
        device=device, dtype=torch.bfloat16,
        rank=rank, world_size=world_size, shm_names=shm_names,
        qat_b4_active=is_qat_v8_mode,
    )
    eng_ref[0] = engine
    student.engine = engine
    del orig_banks
    torch.cuda.empty_cache()

    engram = None
    if use_engram:
        if use_v9_1:
            canon_map, _ = build_or_load_canonical_token_map(tokenizer, Path(__file__).parent / "cache")
            engram = DeepSeekSystemRamEngram(
                canon_map, slots_per_head=32_768, head_dim=64, lr=3.0e-3,
                rank=rank, world_size=world_size,
                shm_engram_name=(shm_names["engram"] if (world_size == 2 and shm_names is not None) else None),
                ctrl_arr=engine.ctrl_arr,
            )
            attach_deepseek_engram_prehook(student, engram, eng_buf_ref)
        else:
            engram = SystemRamEngramDictionary(
                num_slots=131_072, dim=128, lr=3.0e-3,
                rank=rank, world_size=world_size,
                shm_engram_name=(shm_names["engram"] if (world_size == 2 and shm_names is not None) else None),
                ctrl_arr=engine.ctrl_arr,
            )
            attach_engram_prehook_to_qwen3(student, engram, eng_buf_ref)

    pre_qat_baselines = {}
    if rank == 0 and is_qat_v8_mode:
        v8_best = Path(__file__).parent / "checkpoints" / "sota8_full_12k_k4b8" / "best_monarch_qwen3_v8.pt"
        engine.qat_b4_active = False
        load_v8_fp32_ckpt_into_v9_uniform(v8_best, engine, student, device=device)
        bf16_gm, bf16_doms = eval_all_7domains_ppl(student, domain_val_batches, device=device)
        row4_gm, row4_doms = eval_v9_quant_mode_7domains(student, engine, None, domain_val_batches, "per_row_b4_l4", device=device)
        g64_4_gm, g64_4_doms = eval_v9_quant_mode_7domains(student, engine, None, domain_val_batches, "g64_b4_l4", device=device)
        pre_qat_baselines = {
            "v8_12k_bf16_7dom_ppl": bf16_gm,
            "v8_12k_naive_per_row_ptq_b4_l4_7dom_ppl": row4_gm,
            "v8_12k_naive_per_row_ptq_b4_l4_by_domain": row4_doms,
            "v8_12k_group64_ptq_b4_l4_7dom_ppl": g64_4_gm,
            "v8_12k_group64_ptq_b4_l4_by_domain": g64_4_doms,
        }
        print(f"[Pre-QAT V8-12k Baselines] BF16={bf16_gm:.2f} | Naive Per-Row INT4 Books={row4_gm:.2f} | Group-64 PTQ INT4 Books={g64_4_gm:.2f}", flush=True)
        engine.qat_b4_active = True
        engine.build_all_sync()

    other_p = [p for p in student.parameters() if p.requires_grad]
    lr_extra_base = 2.5e-4 * (1.4142 if world_size == 2 else 1.0)
    other_opt = torch.optim.AdamW(other_p, lr=lr_extra_base, weight_decay=0.0, fused=True)

    # Broadcast initial weights from Rank 0 -> Rank 1 via SHM
    if world_size == 2 and shm_names is not None:
        sh_init = shared_memory.SharedMemory(name=shm_names["init"], create=False)
        all_monarch_p = [p for grp in engine.group_params for p in grp]
        tot_init_elems = sum(p.numel() for p in all_monarch_p) + sum(p.numel() for p in other_p)
        init_arr = np.ndarray((tot_init_elems,), dtype=np.float32, buffer=sh_init.buf)
        if rank == 0:
            off = 0
            for p in all_monarch_p + other_p:
                n = p.numel()
                init_arr[off:off + n] = p.data.detach().cpu().numpy().reshape(-1)
                off += n
            engine.ctrl_arr[1] = 1
        else:
            while engine.ctrl_arr[1] == 0:
                if engine.ctrl_arr[0] != 0:
                    sh_init.close()
                    return
                time.sleep(0.005)
            off = 0
            with torch.no_grad():
                for p in all_monarch_p + other_p:
                    n = p.numel()
                    p.data.copy_(torch.from_numpy(init_arr[off:off + n]).view_as(p.data).to(device))
                    off += n
            engine.ctrl_arr[1] = 2
        if rank == 0:
            while engine.ctrl_arr[1] != 2:
                if engine.ctrl_arr[0] != 0:
                    sh_init.close()
                    return
                time.sleep(0.005)
        sh_init.close()

    engine.build_all_sync()
    stage1b_fast_ppl = 0.0
    if rank == 0:
        stage1b_fast_ppl = eval_ppl_v7(student, fast_val_batches, device=device)
        print(f"=== V9 RUN [{args.tag}] | mode={args.mode} | asym={use_asym} | fact_lora={use_fact_lora} | engram={use_engram} | steps={args.steps} ===")
        print(f"[Start Check] Stage-1B ({t_stage1_s:.1f}s, cos={avg_cos:.4f}) Fast 7-Domain PPL = {stage1b_fast_ppl:.2f}\n", flush=True)
    else:
        _ = eval_ppl_v7(student, fast_val_batches[:2], device=device)

    if world_size == 2 and engine.ctrl_arr is not None:
        if rank == 0:
            engine.ctrl_arr[22] = 1
        else:
            while engine.ctrl_arr[22] == 0 and engine.ctrl_arr[0] == 0:
                time.sleep(0.002)

    total_steps = args.steps
    qat_start_step = 1 if is_qat_v8_mode else (total_steps - args.qat_last_steps + 1 if args.qat_last_steps > 0 else total_steps + 1)
    polish_start = 1 if is_qat_v8_mode else int(round(total_steps * 0.75))
    warmup_steps = 20 if is_qat_v8_mode else min(120, max(10, total_steps // 20))

    anchor_layers = [3, 6, 10, 13, 17, 20, 24, 27]
    anchor_set = set(anchor_layers)
    eval_history = []
    fast_gen = None
    onpolicy_steps_run = 0
    onpolicy_toks_acc = 0

    torch.cuda.reset_peak_memory_stats()
    student.train()
    set_v9_ckpt(student, True)
    torch.cuda.empty_cache()
    cs = torch.cuda.current_stream()
    torch.cuda.synchronize()
    t_loop0 = time.perf_counter()
    eval_pause_s = 0.0

    try:
        for step in range(1, total_steps + 1):
            engine.cur_step = step

            # Switch on live Group-64 INT4 QAT when reaching `qat_start_step`!
            if step == qat_start_step and not engine.qat_b4_active:
                engine.wait_all_async_idle()
                engine.qat_b4_active = True
                if engram is not None:
                    engram.qat_b4_active = True
                engine.build_all_sync()
                if rank == 0:
                    print(f"  >>> [Step {step}/{total_steps}] Activated Live Group-64 INT4 QAT (`QAT_B4_L4`)! <<<", flush=True)

            if is_qat_v8_mode:
                # Smooth low-LR QAT fine-tuning schedule (`0.12x -> 0.025x` peak LR)
                if step <= warmup_steps:
                    sc = 0.12 * (step / float(warmup_steps))
                else:
                    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                    sc = 0.025 + 0.095 * 0.5 * (1.0 + math.cos(math.pi * prog))
                w_rev = 0.20
                w_cos, w_hub = 2.0, 0.4
                is_onpolicy = (step % 20 == 0)
            else:
                if step <= warmup_steps:
                    sc = step / float(warmup_steps)
                else:
                    prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                    sc = 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))
                if step <= polish_start:
                    w_rev = 0.04
                    w_cos, w_hub = 2.5, 0.5
                    is_onpolicy = False
                else:
                    up = (step - polish_start) / float(max(1, total_steps - polish_start))
                    w_rev = 0.04 + 0.21 * up
                    w_cos, w_hub = 2.0, 0.4
                    is_onpolicy = (args.onpolicy_every > 0 and ((step - polish_start) % args.onpolicy_every == 0))

            engine.lr_scale = sc
            other_opt.param_groups[0]["lr"] = lr_extra_base * sc
            if engram is not None:
                engram.lr_scale = sc

            raw_batch, _ = streamer.next_gpu_batch(cs)
            if is_onpolicy:
                engine.wait_all_async_idle()
                if fast_gen is None:
                    gen_cls = V9_1HipGraphGenerator if use_v9_1 else V9HipGraphGenerator
                    fast_gen = gen_cls(student, engram_dict=engram, max_batch_size=16, max_seq_len=320, device=device)
                input_ids = sample_v9_onpolicy_draft(student, fast_gen, raw_batch, prefix_len=192, gen_len=64)
                onpolicy_steps_run += 1
                onpolicy_toks_acc += input_ids.numel() * world_size
            else:
                input_ids = raw_batch

            other_opt.zero_grad(set_to_none=True)

            t_out_dict = {}
            def _make_thook(lid):
                def _fn(m, inp, out):
                    t_out_dict[lid] = _unwrap_hid(out).detach()
                return _fn
            thk = [teacher.model.layers[l].register_forward_hook(_make_thook(l)) for l in anchor_layers]
            try:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    th_last = teacher.model(input_ids=input_ids, use_cache=False).last_hidden_state.detach()
            finally:
                for h in thk:
                    h.remove()

            s_out_list = [None] * n_layers
            s_out_ref[0] = s_out_list
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh_last = student.model(input_ids=input_ids, use_cache=False).last_hidden_state
            s_out_ref[0] = None
            for l_drop in range(n_layers):
                if l_drop not in anchor_set:
                    s_out_list[l_drop] = None

            cos_terms, hub_terms = [], []
            for l_i in anchor_layers:
                sf = s_out_list[l_i].float()
                tf = t_out_dict[l_i].float()
                cos_terms.append(1.0 - F.cosine_similarity(sf, tf, dim=-1).mean())
                t_rms = tf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
                hub_terms.append(F.smooth_l1_loss(sf / t_rms, tf / t_rms, beta=1.0))
            del t_out_dict, s_out_list

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                act_loss = w_cos * (sum(cos_terms) / len(anchor_layers)) + w_hub * (sum(hub_terms) / len(anchor_layers))
                logit_loss, fkl_det, rjsd_det, halluc_pct = compute_hybrid_union_kl_gkd_loss(
                    sh_last, th_last, student.lm_head, teacher.lm_head,
                    w_rev=w_rev, beta_rev=0.20, temp=2.0,
                )
                loss = logit_loss + act_loss

            loss.backward()

            # Sync & step extra GPU params (`RMSNorm`s + `ContextGatedEngramInjector`s)
            if world_size == 2 and engine.ctrl_arr is not None:
                peer = 1 - rank
                while engine.ctrl_arr[18 + peer] < step - 1:
                    if engine.ctrl_arr[0] != 0:
                        raise RuntimeError("Peer abort")
                    time.sleep(0.0001)
                flat_g = torch.cat([p.grad.reshape(-1) for p in other_p]).detach().cpu().numpy()
                n_tot_norm = flat_g.size
                engine.shm_norm_f32[rank, :n_tot_norm] = flat_g
                engine.ctrl_arr[16 + rank] = step
                while engine.ctrl_arr[16 + peer] < step:
                    if engine.ctrl_arr[0] != 0:
                        raise RuntimeError("Peer abort")
                    time.sleep(0.00015)
                avg_g = torch.from_numpy(0.5 * (engine.shm_norm_f32[0, :n_tot_norm] + engine.shm_norm_f32[1, :n_tot_norm])).to(device)
                gn = torch.linalg.vector_norm(avg_g)
                avg_g.mul_((1.0 / gn.clamp(min=1e-8)).clamp(max=1.0))
                off = 0
                with torch.no_grad():
                    for p in other_p:
                        n = p.numel()
                        p.grad.copy_(avg_g[off:off + n].view_as(p.grad))
                        off += n
                other_opt.step()
                engine.ctrl_arr[18 + rank] = step
            else:
                nn.utils.clip_grad_norm_(other_p, 1.0, foreach=True)
                other_opt.step()

            # Sparse System-RAM Engram AdamW update (`0.0 MB` permanent VRAM!)
            if engram is not None:
                engram.step_sparse_ram_adamw(step_num=step)

            if rank == 0 and (step == 1 or step % args.log_every == 0 or step == total_steps):
                active_el = max(1e-6, (time.perf_counter() - t_loop0) - eval_pause_s)
                done_toks = (step - onpolicy_steps_run) * global_tok_per_step + onpolicy_toks_acc
                tok_s = done_toks / active_el
                vram_g = torch.cuda.max_memory_allocated() / (1024 ** 3)
                qtag = "QAT4" if engine.qat_b4_active else "FP/BF16"
                print(f"  [{active_el:6.1f}s] [{qtag}] St {step:4d}/{total_steps} | LRx={sc:.3f} | "
                      f"FKL={float(fkl_det):.3f} RJSD={float(rjsd_det):.3f} Act={float(act_loss.detach()):.3f} "
                      f"Halluc={float(halluc_pct):.1f}% | VRAM={vram_g:.2f}G | {tok_s:,.0f} tok/s", flush=True)

            do_eval_now = (
                args.eval_every > 0
                and (step % args.eval_every == 0 or step == total_steps or step == 250 or step == (qat_start_step - 1))
            )
            if do_eval_now:
                te0 = time.perf_counter()
                engine.wait_all_async_idle()
                if world_size == 2 and engine.ctrl_arr is not None:
                    engine.ctrl_arr[36 + rank] = step
                    while engine.ctrl_arr[36 + (1 - rank)] < step:
                        if engine.ctrl_arr[0] != 0:
                            raise RuntimeError("Peer abort before eval")
                        time.sleep(0.005)
                if rank == 0:
                    cur_gm, cur_doms = eval_all_7domains_ppl(student, domain_val_batches, device=device)
                    eval_history.append({
                        "step": step,
                        "qat_b4_active": engine.qat_b4_active,
                        "tokens_trained": step * global_tok_per_step,
                        "geom_mean_7domain_ppl": cur_gm,
                        "domain_ppls": cur_doms,
                    })
                    print(f"    ==> [Eval @ Step {step}/{total_steps} | QAT4={engine.qat_b4_active}] "
                          f"7-Domain GeomMean PPL = {cur_gm:.2f} | Per-Domain = {cur_doms}\n", flush=True)
                    student.train()
                    set_v9_ckpt(student, True)
                    if world_size == 2 and engine.ctrl_arr is not None:
                        engine.ctrl_arr[38] = step
                else:
                    while engine.ctrl_arr[38] < step:
                        if engine.ctrl_arr[0] != 0:
                            raise RuntimeError("Peer abort during eval")
                        time.sleep(0.01)
                eval_pause_s += (time.perf_counter() - te0)

    finally:
        streamer.close()

    engine.wait_all_async_idle()
    active_train_s = max(1e-6, (time.perf_counter() - t_loop0) - eval_pause_s)
    total_toks = (total_steps - onpolicy_steps_run) * global_tok_per_step + onpolicy_toks_acc
    eff_tok_s = total_toks / active_train_s
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)
    audit = audit_v9_integrity(engine, student, engram)

    if rank == 1:
        r1_out = Path(__file__).parent / f"_tmp_v9_r1_{args.tag}.json"
        r1_out.write_text(json.dumps({"rank1_peak_vram_gib": peak_vram, "rank1_audit": audit}, indent=2))
        engine.shutdown()
        if engram is not None:
            engram.close()
        return

    # Rank 0 Comprehensive Final Export, Round-Trip Bit-Pack Unpack Eval & OOD WikiText Eval!
    ckpt_dir = Path(__file__).parent / "checkpoints" / args.tag
    packed_b4_path = ckpt_dir / "packed_qat_b4_l4_monarch_qwen3_v9.pt"

    # Measure BF16 (master), B8_L4, and Exported + Round-Trip Unpacked B4_L4!
    engine.qat_b4_active = False
    if engram is not None:
        engram.qat_b4_active = False
    engine.build_all_sync()
    final_bf16_gm, final_bf16_doms = eval_all_7domains_ppl(student, domain_val_batches, device=device)
    final_b8_gm, final_b8_doms = eval_v9_quant_mode_7domains(student, engine, engram, domain_val_batches, "b8_l4", device=device)

    pack_sizes = export_bitpacked_v9_b4_l4(
        packed_b4_path, engine, student, engram,
        meta={"tag": args.tag, "steps": total_steps, "asymmetric": use_asym, "fact_lora": use_fact_lora, "engram": use_engram},
    )
    # Round-trip unpack directly from disk `.pt` file to prove real disk-loaded `B4_L4` accuracy!
    load_bitpacked_v9_b4_l4(packed_b4_path, engine, student, engram, device=device)
    unpacked_b4_gm, unpacked_b4_doms = eval_all_7domains_ppl(student, domain_val_batches, device=device)

    sota_agree_batches = [b for blist in domain_val_batches.values() for b in blist[:4]]
    agree_b4 = eval_teacher_agreement(student, teacher, sota_agree_batches, device=device)

    # Generate 6-domain samples directly from the round-trip unpacked `QAT_B4_L4` checkpoint!
    gen_samples = []
    student.eval()
    set_v9_ckpt(student, False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    gen_prompts = [
        ("general_ai", "In computer science and artificial intelligence, large language models are"),
        ("history", "The history of the Roman Empire began when Augustus became the first"),
        ("chat_explain", "<|im_start|>user\nExplain clearly in three short points how photosynthesis works in plants.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ("math_cot", "<|im_start|>user\nA train travels 180 km in 3 hours. At the same speed, how far will it travel in 5 hours? Show your steps.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ("python_code", "<|im_start|>user\nWrite a clean Python function `is_palindrome(s: str) -> bool` that checks if a string is a palindrome.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ("ocean_geo", "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions, extending from"),
    ]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for dom_k, pr_txt in gen_prompts:
            inp_g = tokenizer(pr_txt, return_tensors="pt").to(device)
            gid = student.generate(**inp_g, max_new_tokens=64, do_sample=False, repetition_penalty=1.10, pad_token_id=pad_id)[0]
            gen_samples.append({
                "domain": dom_k,
                "prompt": pr_txt,
                "unpacked_b4_l4_continuation": tokenizer.decode(gid[inp_g["input_ids"].size(1):], skip_special_tokens=True).strip(),
            })

    ood_wt2 = {}
    if args.eval_wikitext_ood:
        hf_tok_p = Path(r"C:\projects\api\hf.txt")
        hf_tok = hf_tok_p.read_text(encoding="utf-8").strip() if hf_tok_p.exists() else None
        ds_wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", token=hf_tok)
        wt2_test_b = pack_eval_batches(tokenize_split_flat(ds_wt2["test"], tokenizer), seq_len=args.seq_len, batch_size=2, max_seqs=16)
        ood_wt2 = {
            "wikitext2_test_unpacked_b4_l4_ppl": round(eval_ppl_v7(student, wt2_test_b, device=device), 2),
            "wikitext2_test_agreement": eval_teacher_agreement(student, teacher, wt2_test_b, device=device),
        }

    summary = {
        "tag": args.tag,
        "mode": args.mode,
        "config": {
            "v9_1_deepseek_ple": use_v9_1,
            "asymmetric": use_asym,
            "fact_lora": use_fact_lora,
            "system_ram_engram": use_engram,
            "steps": total_steps,
            "qat_last_steps": (total_steps if is_qat_v8_mode else args.qat_last_steps),
        },
        "total_tokens": total_toks,
        "active_train_sec": round(active_train_s, 2),
        "effective_tok_s": round(eff_tok_s, 1),
        "peak_vram_gpu0_gib": round(peak_vram, 2),
        "stage1b_fast_7dom_ppl": round(stage1b_fast_ppl, 2),
        "pre_qat_baselines": pre_qat_baselines,
        "bitpacked_b4_l4_sizes_mb": {
            **pack_sizes,
            "brain_compression_vs_840mb": round(840.0 / max(1e-6, pack_sizes["brain_raw_mb"]), 2),
        },
        "final_7domain_perplexity": {
            "bf16_master_geom_mean": final_bf16_gm,
            "bf16_master_by_domain": final_bf16_doms,
            "ptq_b8_l4_geom_mean": final_b8_gm,
            "ptq_b8_l4_by_domain": final_b8_doms,
            "unpacked_disk_b4_l4_geom_mean": unpacked_b4_gm,
            "unpacked_disk_b4_l4_by_domain": unpacked_b4_doms,
        },
        "unpacked_b4_l4_teacher_agreement_7domains": agree_b4,
        "ood_wikitext": ood_wt2,
        "unpacked_b4_l4_generations": gen_samples,
        "eval_history": eval_history,
        "rank0_audit": audit,
    }
    out_json = Path(__file__).parent / f"v9_result_{args.tag}.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\n=== V9 SUMMARY [{args.tag}] ===")
    print(f"  Disk Bit-Packed B4_L4 Brain : {pack_sizes['brain_file_mb']:.2f} MB ({pack_sizes['brain_raw_mb']:.2f} MB raw = {840.0/pack_sizes['brain_raw_mb']:.2f}x smaller than 840 MB!)")
    if use_engram:
        print(f"  System-RAM Engram (INT4)    : {pack_sizes['engram_ram_file_mb']:.2f} MB (0.0 MB permanent VRAM!)")
    print(f"  7-Domain GeomMean PPL       : BF16={final_bf16_gm:.2f} | B8_L4={final_b8_gm:.2f} | Unpacked B4_L4={unpacked_b4_gm:.2f}")
    print(f"  Unpacked B4_L4 Agreement    : Top-1={agree_b4['top1_agreement_pct']:.2f}% | Top-5={agree_b4['top5_agreement_pct']:.2f}%")
    print(f"  Saved JSON                  : {out_json}\n", flush=True)

    engine.shutdown()
    if engram is not None:
        engram.close()


def launch_dual_gpu_v9(args):
    use_v9_1 = (args.mode != "qat_v8_12k") and bool(args.v9_1_deepseek)
    specs = (
        make_v9_1_bucket_specs(use_mlp_fact_lora=(False if args.mode == "qat_v8_12k" else bool(args.fact_lora)))
        if use_v9_1
        else make_v9_bucket_specs(
            asymmetric=(False if args.mode == "qat_v8_12k" else bool(args.asymmetric)),
            use_mlp_fact_lora=(False if args.mode == "qat_v8_12k" else bool(args.fact_lora)),
        )
    )
    extra_gpu_elems = 4_000_000 if (args.mode != "qat_v8_12k" and (args.engram or use_v9_1)) else 131_072
    _, max_grp_elems, norm_elems, init_elems = compute_v9_shm_elem_counts(specs, 28, 4, extra_gpu_params=extra_gpu_elems)

    pid_tag = f"v9_{os.getpid()}"
    sh_ctrl = shared_memory.SharedMemory(name=f"{pid_tag}_ctrl", create=True, size=64 * 8)
    sh_grad = shared_memory.SharedMemory(name=f"{pid_tag}_grad", create=True, size=2 * 2 * max_grp_elems * 2)
    sh_norm = shared_memory.SharedMemory(name=f"{pid_tag}_norm", create=True, size=2 * norm_elems * 4)
    sh_init = shared_memory.SharedMemory(name=f"{pid_tag}_init", create=True, size=init_elems * 4)
    sh_list = [sh_ctrl, sh_grad, sh_norm, sh_init]

    eng_shm_name = ""
    if args.mode != "qat_v8_12k" and (args.engram or use_v9_1):
        req_eng_bytes = (
            DeepSeekSystemRamEngram.required_shm_bytes(32_768, 64)
            if use_v9_1
            else SystemRamEngramDictionary.required_shm_bytes(131_072, 128)
        )
        sh_eng = shared_memory.SharedMemory(name=f"{pid_tag}_eng", create=True, size=req_eng_bytes)
        sh_list.append(sh_eng)
        eng_shm_name = sh_eng.name

    np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)[:] = 0
    job = create_kill_on_close_job()
    procs = []
    r1_tmp = Path(__file__).parent / f"_tmp_v9_r1_{args.tag}.json"
    if r1_tmp.exists():
        r1_tmp.unlink()

    try:
        for r in (0, 1):
            env = os.environ.copy()
            env["HIP_VISIBLE_DEVICES"] = str(r)
            env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
            env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
            cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--worker", "--rank", str(r), "--world_size", "2",
                "--mode", args.mode, "--steps", str(args.steps),
                "--asymmetric", str(args.asymmetric), "--fact_lora", str(args.fact_lora),
                "--engram", str(args.engram), "--v9_1_deepseek", str(args.v9_1_deepseek),
                "--qat_last_steps", str(args.qat_last_steps),
                "--stage1_steps", str(args.stage1_steps), "--seq_len", str(args.seq_len),
                "--micro_batch", str(args.micro_batch), "--eval_every", str(args.eval_every),
                "--log_every", str(args.log_every), "--onpolicy_every", str(args.onpolicy_every),
                "--eval_wikitext_ood", str(args.eval_wikitext_ood),
                "--vram_cap_gb", str(args.vram_cap_gb), "--tag", args.tag,
                "--shm_ctrl", sh_ctrl.name, "--shm_grad", sh_grad.name,
                "--shm_norm", sh_norm.name, "--shm_init", sh_init.name,
                "--shm_engram", eng_shm_name, "--norm_elems", str(norm_elems),
            ]
            p = subprocess.Popen(cmd, env=env)
            assign_proc_to_job(job, p)
            procs.append(p)

        while True:
            codes = [p.poll() for p in procs]
            if all(c is not None for c in codes):
                break
            for idx, c in enumerate(codes):
                if c is not None and c != 0:
                    np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)[0] = 1
                    for p_other in procs:
                        if p_other.poll() is None:
                            p_other.terminate()
                    raise RuntimeError(f"V9 worker rank {idx} exited with code {c}")
            time.sleep(0.25)

        if any(p.returncode != 0 for p in procs):
            raise RuntimeError(f"V9 workers exited with {[p.returncode for p in procs]}")

        out_json = Path(__file__).parent / f"v9_result_{args.tag}.json"
        if out_json.exists() and r1_tmp.exists():
            d0 = json.loads(out_json.read_text())
            d1 = json.loads(r1_tmp.read_text())
            d0.update(d1)
            d0["dual_gpu_l1_abs_diff"] = round(abs(d0["rank0_audit"]["param_l1"] - d1["rank1_audit"]["param_l1"]), 6)
            out_json.write_text(json.dumps(d0, indent=2))
            r1_tmp.unlink()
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", type=str, default="train_v9", choices=["qat_v8_12k", "train_v9"])
    ap.add_argument("--gpus", type=int, default=2, choices=[1, 2])
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--asymmetric", type=int, default=1)
    ap.add_argument("--fact_lora", type=int, default=1)
    ap.add_argument("--engram", type=int, default=1)
    ap.add_argument("--v9_1_deepseek", type=int, default=0)
    ap.add_argument("--qat_last_steps", type=int, default=0)
    ap.add_argument("--stage1_steps", type=int, default=180)
    ap.add_argument("--seq_len", type=int, default=2048)
    ap.add_argument("--micro_batch", type=int, default=2)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--onpolicy_every", type=int, default=25)
    ap.add_argument("--eval_wikitext_ood", type=int, default=1)
    ap.add_argument("--vram_cap_gb", type=float, default=9.5)
    ap.add_argument("--tag", type=str, default="v9_test")

    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world_size", type=int, default=1)
    ap.add_argument("--shm_ctrl", type=str, default="")
    ap.add_argument("--shm_grad", type=str, default="")
    ap.add_argument("--shm_norm", type=str, default="")
    ap.add_argument("--shm_init", type=str, default="")
    ap.add_argument("--shm_engram", type=str, default="")
    ap.add_argument("--norm_elems", type=int, default=131072)
    args = ap.parse_args()

    if args.worker or args.gpus == 1:
        shm_names = None
        if args.world_size == 2:
            shm_names = {
                "ctrl": args.shm_ctrl, "grad": args.shm_grad,
                "norm": args.shm_norm, "init": args.shm_init,
                "engram": args.shm_engram, "norm_elems": args.norm_elems,
            }
        run_v9_worker(args, shm_names=shm_names)
    else:
        launch_dual_gpu_v9(args)


if __name__ == "__main__":
    main()
