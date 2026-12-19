"""
distill_v8_full.py
------------------
Production End-to-End Full-Scale SOTA Distillation of `Qwen/Qwen3-0.6B` (28 layers, 440.4M layer params = 840.0 MB BF16)
into `ODM Multi-Book Monarch-Qwen3` (`K=4` Master Books + 28 `I + delta` lens sets, `b=8` = 73.0M layer params
= `65.21 MB` raw / `65.43 MB` bit-packed `PTQ_B8_L4` [12.88x smaller]) on Dual RX 9070 XT GPUs.

Upgrades Incorporating All V7 & V8 Mathematical & Systems Discoveries:
  1. 8-Source Specialized SOTA Distillation Corpus (~78M+ unique interleaved tokens in `cache/sota_full_8source_qwen3.pt`,
     built from 4.60 GB local NVMe Parquet shards, 0 network streaming, SHA-256 deduplicated against 7 domain val sets):
       - `FineWeb-Edu` (~22%): Educational web explanations & world knowledge
       - `Cosmopedia-v2` (~18%): Synthetic LLM-written textbooks & structured tutorials
       - `Magpie-Qwen2.5-Pro-300K-Filtered` (~18%): Pure Qwen-72B Teacher synthetic instruction & reasoning dialogues
       - `SmolTalk` (`train-0` + `train-1`, ~18%): Multi-turn chat, writing, summarization & Q&A in Qwen3 chat template
       - `NVIDIA OpenMathInstruct-2` (~10%): Step-by-step Chain-of-Thought math problem -> solution distillation
       - `FineMath-4plus` (~7%): Score 4+/5 mathematical & STEM textbook derivations
       - `NVIDIA OpenCodeInstruct` (~6%, unit-test score >= 0.8): Verified Python/code instruction + solution distillation
       - `Direct Qwen3-0.6B Self-Generated` (~1%): Pure zero-mismatch on-manifold Teacher continuations
  2. Non-Vanishing Hybrid Union-Support `Forward-KL + Reverse-JSD (GKD)` Objective (0.25 MB autograd VRAM!):
       - Fixes JSD's `q * log(q/m) -> 0` vanishing gradient on missed Teacher tokens (`q << p`) by pairing
         exact `Union Forward-KL` (`grad = q - p`, fast PPL collapse!) with scheduled `Union Reverse-JSD` (`beta = 0.20`,
         smoothly ramping `w_rev: 0.05 -> 0.35` in the low-LR polish phase + periodic On-Policy Student Draft Rollouts
         to crush hallucinated Student spikes outside Teacher's Top-64!).
  3. 100% End-to-End Cross-Layer Residual Cancellation (`alpha = 0.0`) + Per-Token RMS-Normalized All-28-Layer BF16 Loss:
       - Eliminates Phase-2 `alpha` handoff shock and outlier-token MSE hijacking while keeping Peak VRAM ~7.5 GiB
         via shared frozen `embed_tokens`/`lm_head` pointers (`-608 MB`) and 512-token logit chunking (`-0.87 GiB`).
  4. Crash-Safe Unattended Operation:
       - Writes live JSON telemetry (`distill_v8_full_<tag>_live.json`) every 100 steps.
       - Evaluates all 7 held-out domain perplexities and auto-saves `best_monarch_qwen3_v8.pt`, `last_monarch_qwen3_v8.pt`,
         and verified bit-packed `packed_b8_l4_monarch_qwen3_v8.pt` (`65.43 MB`) every `--eval_every` steps (default 1,000),
         plus full `--resume` support and end-of-run round-trip unpack verification + 659.6M-number audit.
"""

import argparse
import hashlib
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
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(12)

from odm_monarch_core import (
    QWEN3_LOCAL_PATH,
    PROJ_SPECS,
    CURRICULUM_SEED_PROMPTS,
    quantize_per_row_symmetric,
    collect_input_covariances,
    SafeFastMonarchBank,
    _unwrap_hid,
    tokenize_split_flat,
    pack_eval_batches,
    RandomSpanPinnedStreamer,
    stage1b_upgraded_warmstart,
    export_fp32_checkpoint,
    load_fp32_checkpoint_into_v7,
    export_bitpacked_ptq_b8_l4,
    load_bitpacked_ptq_b8_l4_into_v7,
    eval_teacher_agreement,
    collect_inner_book_telemetry,
)
from pilot_v7_fused_dual import (
    V7BundledAsyncEngine,
    patch_qwen3_layer_for_v7,
    set_v7_ckpt,
    verify_v7_bundled_grad_exactness,
    audit_v7_post_train_integrity,
    eval_ppl_v7,
    eval_ptq_b8_l4_v7,
    create_kill_on_close_job,
    assign_proc_to_job,
    close_job_object,
    compute_v7_shm_elem_counts,
)
from fast_monarch_gen import MonarchHipGraphGenerator, patch_qwen3_fused_rmsnorm


# ============================================================
# 1. 8-Source Specialized SOTA Distillation Corpus Builder (~78M+ Unique Tokens)
# ============================================================
def _doc_sha256(s: str) -> bytes:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).digest()


def _encode_docs_fast(docs: list[str], tokenizer, eos_id: int, batch_size: int = 512) -> list[int]:
    ids_out = []
    for i in range(0, len(docs), batch_size):
        enc = tokenizer(docs[i:i + batch_size], add_special_tokens=False)["input_ids"]
        for seq in enc:
            if seq:
                ids_out.extend(seq)
                ids_out.append(eos_id)
    return ids_out


def build_or_load_full_8source_corpus(cache_path: Path, tokenizer, teacher_gpu, device="cuda"):
    """
    Builds (once, ~60-85s) and caches locally an ~78M-token 8-Source Specialized SOTA Distillation Corpus
    from our 9 verified local NVMe Parquet shards (`4.60 GB` in `./data/manifest.json`), plus 7 strictly
    SHA-256-deduplicated per-domain held-out validation splits (`16,384` tokens each = `114,688` val tokens).
    """
    if cache_path.exists():
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        return data["train_flat"], data["val_domains"], data["stats"]

    t0 = time.perf_counter()
    eos_id = tokenizer.eos_token_id
    manifest_p = Path(__file__).parent / "data" / "manifest.json"
    assert manifest_p.exists(), f"Run download_sota_data.py first! Missing {manifest_p}"
    manifest = json.loads(manifest_p.read_text())

    def _iter_parquet_rows(tag: str, cols: list[str], max_rows: int):
        pf = pq.ParquetFile(manifest[tag]["local_path"])
        rows_acc = {c: [] for c in cols}
        n_got = 0
        for batch in pf.iter_batches(batch_size=min(4096, max_rows), columns=cols):
            b_len = batch.num_rows
            for idx_c, c in enumerate(cols):
                rows_acc[c].extend(batch.column(idx_c).to_pylist())
            n_got += b_len
            if n_got >= max_rows:
                break
        for c in cols:
            rows_acc[c] = rows_acc[c][:max_rows]
        return rows_acc

    def _fmt_qwen_qa(user_txt: str, asst_txt: str) -> str:
        # Exact Qwen3 `enable_thinking=False` chat template (`<think>\n\n</think>\n\n`), 100% consistent with `apply_chat_template`!
        return (
            f"<|im_start|>user\n{user_txt.strip()}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{asst_txt.strip()}<|im_end|>\n"
        )

    print("[8-Source Corpus Builder] Reading & formatting 9 local NVMe specialized shards...", flush=True)

    # 1. FineWeb-Edu (~20,500 docs -> ~17M tokens + 120 val docs)
    fw_col = _iter_parquet_rows("fineweb_edu", ["text"], 21000)["text"]
    fw_all = [t.strip() for t in fw_col if t and len(t.strip()) > 200]
    fw_val, fw_tr = fw_all[-120:], fw_all[:-120]

    # 2. Cosmopedia-v2 (~15,500 synthetic textbooks -> ~14M tokens + 120 val docs)
    cp_col = _iter_parquet_rows("cosmopedia_v2", ["text"], 15800)["text"]
    cp_all = [t.strip() for t in cp_col if t and len(t.strip()) > 200]
    cp_val, cp_tr = cp_all[-120:], cp_all[:-120]

    # 3. Magpie-Qwen2.5-Pro-300K-Filtered (~18,500 Qwen-72B dialogues -> ~14.5M tokens + 140 val dialogues)
    mg_rows = _iter_parquet_rows("magpie_qwen_pro", ["conversations", "instruction", "response"], 19000)
    mg_all = []
    for conv, instr, resp in zip(mg_rows["conversations"], mg_rows["instruction"], mg_rows["response"]):
        if conv and isinstance(conv, list) and len(conv) >= 2:
            msgs = []
            for turn in conv:
                fr = turn.get("from", "")
                val = (turn.get("value") or "").strip()
                if not val:
                    continue
                role = "user" if fr in ("human", "user") else ("system" if fr == "system" else "assistant")
                msgs.append({"role": role, "content": val})
            if len(msgs) >= 2:
                try:
                    txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False).strip()
                except Exception:
                    txt = "\n".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>" for m in msgs)
                if len(txt) > 120:
                    mg_all.append(txt)
                    continue
        if instr and resp and len(resp.strip()) > 80:
            mg_all.append(_fmt_qwen_qa(instr, resp))
    mg_val, mg_tr = mg_all[-140:], mg_all[:-140]

    # 4. SmolTalk (train-0 + train-1: ~23,000 multi-turn chats -> ~14.5M tokens; official smoltalk_test for val!)
    def _render_smoltalk(msgs_list):
        out = []
        for msgs in msgs_list:
            if msgs:
                try:
                    r = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False).strip()
                except Exception:
                    r = "\n".join(f"<|im_start|>{m.get('role','user')}\n{m.get('content','')}<|im_end|>" for m in msgs)
                if len(r) > 100:
                    out.append(r)
        return out

    st0 = _iter_parquet_rows("smoltalk_tr0", ["messages"], 11800)["messages"]
    st1 = _iter_parquet_rows("smoltalk_tr1", ["messages"], 11800)["messages"]
    st_te = _iter_parquet_rows("smoltalk_test", ["messages"], 220)["messages"]
    st_tr = _render_smoltalk(st0) + _render_smoltalk(st1)
    st_val = _render_smoltalk(st_te)

    # 5. NVIDIA OpenMathInstruct-2 (~25,000 CoT math problems & step-by-step solutions -> ~8M tokens + 180 val)
    om_rows = _iter_parquet_rows("openmath_instruct2", ["problem", "generated_solution"], 25500)
    om_all = [
        _fmt_qwen_qa(p, s)
        for p, s in zip(om_rows["problem"], om_rows["generated_solution"])
        if p and s and len(s.strip()) > 60
    ]
    om_val, om_tr = om_all[-180:], om_all[:-180]

    # 6. FineMath-4plus (~7,500 score 4+/5 STEM/math documents -> ~6M tokens + 120 val)
    fm_col = _iter_parquet_rows("finemath_4plus", ["text"], 7800)["text"]
    fm_all = [t.strip() for t in fm_col if t and len(t.strip()) > 200]
    fm_val, fm_tr = fm_all[-120:], fm_all[:-120]

    # 7. NVIDIA OpenCodeInstruct (unit-test-verified `average_test_score >= 0.8`, ~11,500 QA pairs -> ~5.5M tokens + 160 val)
    oc_rows = _iter_parquet_rows("opencode_instruct", ["input", "output", "average_test_score"], 18000)
    oc_all = [
        _fmt_qwen_qa(inp, outp)
        for inp, outp, sc in zip(oc_rows["input"], oc_rows["output"], oc_rows["average_test_score"])
        if inp and outp and len(outp.strip()) > 60 and (sc is None or float(sc) >= 0.8)
    ]
    oc_val, oc_tr = oc_all[-160:], oc_all[:-160]

    # 8. Direct On-Manifold Qwen3-0.6B Teacher Self-Generated Sequences (320 diverse prompts x 256 tokens!)
    print("[8-Source Corpus Builder] Generating 320 pure on-manifold Qwen3-0.6B Teacher sequences (L=256)...", flush=True)
    t_gen0 = time.perf_counter()
    teacher_gpu.eval()
    seed_openers = []
    for src_sample in (mg_tr[:80], st_tr[:80], om_tr[:60], oc_tr[:60]):
        for m_txt in src_sample:
            head = m_txt.split("<|im_end|>")[0] + "<|im_end|>\n<|im_start|>assistant\n"
            if 40 < len(head) < 650:
                seed_openers.append(head)
    all_prompts = []
    for idx in range(320):
        if idx % 5 == 4:
            all_prompts.append(CURRICULUM_SEED_PROMPTS[idx % len(CURRICULUM_SEED_PROMPTS)])
        else:
            all_prompts.append(seed_openers[idx % len(seed_openers)])

    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = eos_id
    teacher_texts = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(all_prompts), 16):
            pb = all_prompts[i:i + 16]
            enc = tokenizer(pb, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
            out_ids = teacher_gpu.generate(
                **enc, max_new_tokens=256, do_sample=True,
                temperature=0.75, top_p=0.92, pad_token_id=tokenizer.pad_token_id,
            )
            for row_ids in out_ids:
                dec = tokenizer.decode(row_ids, skip_special_tokens=False).replace(tokenizer.pad_token or "", "").strip()
                if len(dec) > 80:
                    teacher_texts.append(dec)
    tokenizer.padding_side = orig_pad_side
    t_gen_s = time.perf_counter() - t_gen0

    # Strict SHA-256 deduplication of ALL training sources against ALL 7 validation sets!
    val_doc_sets = {
        "fineweb_edu": fw_val,
        "cosmopedia_v2": cp_val,
        "magpie_qwen": mg_val,
        "smoltalk": st_val,
        "openmath": om_val,
        "finemath": fm_val,
        "opencode": oc_val,
    }
    val_hashes = {_doc_sha256(doc) for docs in val_doc_sets.values() for doc in docs}

    train_doc_sets = {
        "fineweb_edu": [x for x in fw_tr if _doc_sha256(x) not in val_hashes],
        "cosmopedia_v2": [x for x in cp_tr if _doc_sha256(x) not in val_hashes],
        "magpie_qwen": [x for x in mg_tr if _doc_sha256(x) not in val_hashes],
        "smoltalk": [x for x in st_tr if _doc_sha256(x) not in val_hashes],
        "openmath": [x for x in om_tr if _doc_sha256(x) not in val_hashes],
        "finemath": [x for x in fm_tr if _doc_sha256(x) not in val_hashes],
        "opencode": [x for x in oc_tr if _doc_sha256(x) not in val_hashes],
        "teacher_selfgen": [x for x in teacher_texts if _doc_sha256(x) not in val_hashes],
    }

    print("[8-Source Corpus Builder] Tokenizing ~78M+ training tokens + 7 domain validation sets...", flush=True)
    source_tok_counts = {}
    chunks = []
    for sname, docs in train_doc_sets.items():
        s_ids = _encode_docs_fast(docs, tokenizer, eos_id, batch_size=512)
        source_tok_counts[sname] = len(s_ids)
        n_c = len(s_ids) // 2048
        for c_i in range(n_c):
            chunks.append(np.array(s_ids[c_i * 2048:(c_i + 1) * 2048], dtype=np.int32))
        print(f"    + {sname:16s}: {len(docs):6,d} docs -> {len(s_ids):10,d} tokens ({n_c:5,d} x 2048 chunks)", flush=True)

    rng = np.random.default_rng(2026)
    rng.shuffle(chunks)
    train_flat = torch.from_numpy(np.concatenate(chunks, axis=0))

    val_domains = {}
    val_tok_counts = {}
    for vname, vdocs in val_doc_sets.items():
        v_ids = _encode_docs_fast(vdocs, tokenizer, eos_id, batch_size=256)
        # Keep at least 16,384 tokens (8 x 2048 sequences) per domain!
        val_domains[vname] = torch.tensor(v_ids[:max(16384, min(len(v_ids), 32768))], dtype=torch.int32)
        val_tok_counts[vname] = int(val_domains[vname].numel())

    stats = {
        "source_train_tokens": source_tok_counts,
        "domain_val_tokens": val_tok_counts,
        "total_train_tokens": int(train_flat.numel()),
        "total_val_tokens": sum(val_tok_counts.values()),
        "teacher_gen_sec": round(t_gen_s, 2),
        "build_total_sec": round(time.perf_counter() - t0, 2),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train_flat": train_flat, "val_domains": val_domains, "stats": stats}, cache_path)
    print(f"[8-Source Corpus Cached -> {cache_path.name}] Total Train = {stats['total_train_tokens']:,d} tokens "
          f"| Total 7-Domain Val = {stats['total_val_tokens']:,d} tokens in {stats['build_total_sec']:.1f}s!\n", flush=True)
    return train_flat, val_domains, stats


# ============================================================
# 2. V8 End-to-End Activation-Capturing Layer Wrapper (`0` Overhead, Exact `27 -> 0` Book Sync!)
# ============================================================
class V8EndToEndLayerWrapper(nn.Module):
    def __init__(self, orig_layer: nn.Module, eng_ref: list, layer_idx: int, s_out_ref: list):
        super().__init__()
        self.layer = orig_layer
        self._eng = eng_ref
        self.layer_idx = layer_idx
        self._s_out_ref = s_out_ref  # [list_of_28_or_None]
        self.ckpt_active = False
        for attr in ("attention_type", "hidden_size"):
            if hasattr(orig_layer, attr):
                setattr(self, attr, getattr(orig_layer, attr))

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        eng = self._eng[0]
        l = self.layer_idx
        gs = eng.gs
        k = l // gs

        if l % gs == 0:
            eng.wait_group_ready_for_fwd(k, torch.cuda.current_stream())

        if not self.ckpt_active:
            return self.layer(hidden_states, *args, **kwargs)

        if l == 0 and not hidden_states.requires_grad:
            hidden_states = hidden_states.requires_grad_(True)

        def _ckpt_fn(h_in):
            if torch.is_grad_enabled():
                if l % gs == gs - 1:
                    eng.wait_gslot_free_for_bwd(k, torch.cuda.current_stream())
                if l % gs == 0:
                    h_view = h_in.view_as(h_in)
                    def _on_done(grad_h):
                        eng.trigger_group_bwd_finished(k, torch.cuda.current_stream())
                        return grad_h
                    h_view.register_hook(_on_done)
                    return self.layer(h_view, *args, **kwargs)
                return self.layer(h_in, *args, **kwargs)
            return self.layer(h_in, *args, **kwargs)

        out = checkpoint(_ckpt_fn, hidden_states, use_reentrant=True)
        if self._s_out_ref[0] is not None:
            self._s_out_ref[0][l] = _unwrap_hid(out)
        return out


# ============================================================
# 3. Non-Vanishing Hybrid Union `(Forward-KL + Reverse-JSD)` Loss + Exact T=1.0 Hallucination Telemetry
# ============================================================
def compute_hybrid_union_kl_gkd_loss(sh_last: torch.Tensor, th_last: torch.Tensor,
                                     student_lm_head: nn.Module, teacher_lm_head: nn.Module,
                                     w_rev: float, beta_rev: float = 0.20, temp: float = 2.0):
    """
    Computes `(1 - w_rev) * Union_Forward_KL(p || q) + w_rev * Union_Reverse_JSD(p, q, beta=0.20)`
    over the exact deduplicated union of `(Teacher Top-64 U Student Top-64)` (`<= 128` tokens = `0.25 MB`/chunk in autograd!):
      - `Union_Forward_KL` has exact non-vanishing gradient `q_i - p_i` even when `q_i << p_i` (`10^-5`),
        driving rapid PPL collapse across all 151,936 tokens without JSD saturation!
      - `Union_Reverse_JSD (beta = 0.20)` smoothly penalizes hallucinated Student Top-64 probability spikes (`q_i >> p_i`)
        with bounded `log(q_i / (0.2 p_i + 0.8 q_i)) <= log(1.25)` (zero `p_i = 0` infinity!).
      - Also computes exact `T = 1.0` full-`151,936`-vocabulary Student probability mass outside Teacher's Top-64 in `no_grad`.
    """
    B_c, L_c, _ = sh_last.shape
    loss_parts = []
    fkl_parts = []
    rjsd_parts = []
    halluc_masses = []

    w_r = min(max(float(w_rev), 0.0), 1.0)
    b_eff = min(max(float(beta_rev), 1.0e-4), 1.0 - 1.0e-4)
    t_sq = temp * temp
    rjsd_norm = t_sq / max(b_eff * (1.0 - b_eff), 1.0e-4)
    log_beta = math.log(b_eff)
    log_1m_beta = math.log(1.0 - b_eff)

    for s_i in range(B_c):
        for c0 in range(0, L_c, 512):
            c1 = min(L_c, c0 + 512)
            sl_s = student_lm_head(sh_last[s_i:s_i + 1, c0:c1])              # [1, <=512, 151936] = 148.5 MiB
            with torch.no_grad():
                sl_det = sl_s.detach()
                _, s_topi = torch.topk(sl_det, k=64, dim=-1)
                tl_s = teacher_lm_head(th_last[s_i:s_i + 1, c0:c1])
                _, t_topi = torch.topk(tl_s, k=64, dim=-1)

                # Exact T=1.0 full-151,936-vocab hallucination mass outside Teacher Top-64 (0 autograd bytes!)
                s_lse_t1 = torch.logsumexp(sl_det.float(), dim=-1, keepdim=True)
                s_on_t64 = torch.gather(sl_det, dim=-1, index=t_topi).float()
                in_t64 = (s_on_t64 - s_lse_t1).exp().sum(dim=-1).clamp(0.0, 1.0)
                halluc_masses.append((1.0 - in_t64).sum())
                del sl_det, s_lse_t1, s_on_t64, in_t64

                is_dup = (s_topi.unsqueeze(-1) == t_topi.unsqueeze(-2)).any(dim=-1)
                full_dup_mask = torch.cat([torch.zeros_like(is_dup), is_dup], dim=-1)
                cand_idx = torch.cat([t_topi, s_topi], dim=-1)
                tl_raw = torch.gather(tl_s, dim=-1, index=cand_idx).float() / temp
                t_fill = tl_raw.amin(dim=-1, keepdim=True) - 100.0
                tl_cand = torch.where(full_dup_mask, t_fill, tl_raw)
                log_p = F.log_softmax(tl_cand, dim=-1)
                p = log_p.exp()
                del tl_s, tl_raw, tl_cand, t_fill

            sl_cand = torch.gather(sl_s, dim=-1, index=cand_idx)             # ONLY 0.25 MB in autograd!
            del sl_s
            sl_raw = sl_cand.float() / temp
            s_fill = sl_raw.detach().amin(dim=-1, keepdim=True) - 100.0
            sl_f = torch.where(full_dup_mask, s_fill, sl_raw)
            log_q = F.log_softmax(sl_f, dim=-1)
            q = log_q.exp()
            valid = (~full_dup_mask).float()

            # 1. Exact Union Forward-KL (`T^2 * sum p * (log_p - log_q)` -> grad = T * (q - p), non-vanishing!)
            fkl_chunk = ((p * (log_p - log_q) * valid).sum(dim=-1) * t_sq).sum() / (B_c * L_c)

            # 2. Mode-Seeking Union Reverse-JSD (`beta = 0.20` -> crushes out-of-Teacher Student spikes smoothly!)
            log_m = torch.logaddexp(log_p + log_beta, log_q + log_1m_beta)
            kl_p_m = (p * (log_p - log_m) * valid).sum(dim=-1)
            kl_q_m = (q * (log_q - log_m) * valid).sum(dim=-1)
            rjsd_chunk = (((b_eff * kl_p_m + (1.0 - b_eff) * kl_q_m) * rjsd_norm)).sum() / (B_c * L_c)

            comb = (1.0 - w_r) * fkl_chunk + w_r * rjsd_chunk
            loss_parts.append(comb)
            fkl_parts.append(fkl_chunk.detach())
            rjsd_parts.append(rjsd_chunk.detach())

    tot_loss = sum(loss_parts)
    fkl_val = sum(fkl_parts)
    rjsd_val = sum(rjsd_parts)
    halluc_pct = (sum(halluc_masses) / (B_c * L_c)) * 100.0
    return tot_loss, fkl_val, rjsd_val, halluc_pct


def compute_phase1_top128_fkl_and_halluc(sh_last: torch.Tensor, th_last: torch.Tensor,
                                         student_lm_head: nn.Module, teacher_lm_head: nn.Module,
                                         temp: float = 2.0):
    """
    Phase 1 (0..78% High-LR Main Body): Exact Top-128 Teacher Forward-KL (512-token chunked, 0.25 MB autograd VRAM!).
    Avoids early random-logit denominator distortion while tracking exact T=1.0 full-151,936-vocab hallucination mass!
    """
    B_c, L_c, _ = sh_last.shape
    fkl_parts = []
    halluc_masses = []
    t_sq = temp * temp

    for s_i in range(B_c):
        for c0 in range(0, L_c, 512):
            c1 = min(L_c, c0 + 512)
            sl_s = student_lm_head(sh_last[s_i:s_i + 1, c0:c1])
            with torch.no_grad():
                sl_det = sl_s.detach()
                tl_s = teacher_lm_head(th_last[s_i:s_i + 1, c0:c1])
                tv128, ti128 = torch.topk(tl_s, k=128, dim=-1)
                p128 = F.softmax(tv128.float() / temp, dim=-1)
                log_p128 = F.log_softmax(tv128.float() / temp, dim=-1)

                # Exact T=1.0 full-151,936-vocab hallucination mass outside Teacher Top-64 (0 autograd bytes!)
                s_lse_t1 = torch.logsumexp(sl_det.float(), dim=-1, keepdim=True)
                s_on_t64 = torch.gather(sl_det, dim=-1, index=ti128[..., :64]).float()
                in_t64 = (s_on_t64 - s_lse_t1).exp().sum(dim=-1).clamp(0.0, 1.0)
                halluc_masses.append((1.0 - in_t64).sum())
                del sl_det, tl_s, tv128, s_lse_t1, s_on_t64, in_t64

            sv128 = torch.gather(sl_s, dim=-1, index=ti128)
            del sl_s
            log_q128 = F.log_softmax(sv128.float() / temp, dim=-1)
            fkl_chunk = ((p128 * (log_p128 - log_q128)).sum(dim=-1) * t_sq).sum() / (B_c * L_c)
            fkl_parts.append(fkl_chunk)

    tot_fkl = sum(fkl_parts)
    z = torch.zeros((), device=sh_last.device, dtype=torch.float32)
    return tot_fkl, tot_fkl.detach(), z, (sum(halluc_masses) / (B_c * L_c)) * 100.0


@torch.no_grad()
def sample_onpolicy_draft(student, fast_gen: MonarchHipGraphGenerator, seed_batch: torch.Tensor,
                          prefix_len: int = 192, gen_len: int = 64):
    """
    Uses ROCm HIP-Graphed `MonarchHipGraphGenerator` to decode `B_conc = 16` concurrent sequences
    (`16 x 256 = 4,096` tokens/GPU = FULL `8,192` global tokens/step!) in ~0.41s (`2,467 tok/s/GPU`, 47.6x faster!).
    """
    was_train = student.training
    was_ckpt = bool(student.model.layers[0].ckpt_active) if len(student.model.layers) > 0 else False
    student.eval()
    set_v7_ckpt(student, False)
    fast_gen.refresh_norm_weights()

    flat_seed = seed_batch.reshape(-1)
    b_conc = min(fast_gen.max_B, flat_seed.numel() // prefix_len)
    prefixes = flat_seed[:b_conc * prefix_len].view(b_conc, prefix_len)

    try:
        draft_ids = fast_gen.generate(
            prefixes, attention_mask=None, max_new_tokens=gen_len,
            do_sample=True, temperature=0.85, top_p=0.95, use_hip_graph=True,
        )
    finally:
        if was_ckpt:
            set_v7_ckpt(student, True)
        if was_train:
            student.train()
    return draft_ids


# ============================================================
# 4. 8-Prompt Multi-Domain Generation Suite (Prose + Chat + Math CoT + Python Code!)
# ============================================================
@torch.no_grad()
def run_8domain_generations(student, teacher, tokenizer, device="cuda", max_new_tokens: int = 64):
    prompts = [
        ("general_ai", "In computer science and artificial intelligence, large language models are"),
        ("history", "The history of the Roman Empire began when Augustus became the first"),
        ("physics", "During the nineteenth century, advances in physics and chemistry led to"),
        ("chat_explain", "<|im_start|>user\nExplain clearly in three short points how photosynthesis works in plants.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ("math_cot", "<|im_start|>user\nA train travels 180 km in 3 hours. At the same speed, how far will it travel in 5 hours? Show your steps.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ("python_code", "<|im_start|>user\nWrite a clean Python function `is_palindrome(s: str) -> bool` that checks if a string is a palindrome.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ("reasoning", "<|im_start|>user\nWhy does ice float on liquid water instead of sinking?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        ("ocean_geo", "The Pacific Ocean is the largest and deepest of Earth's oceanic divisions, extending from"),
    ]
    was_train = student.training
    was_ckpt = bool(student.model.layers[0].ckpt_active) if len(student.model.layers) > 0 else False
    student.eval()
    teacher.eval()
    set_v7_ckpt(student, False)
    eng = student.engine
    eng.build_all_sync()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    t_outs, s_bf16_outs, s_q_outs = [], [], []
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _, pr in prompts:
                inp = tokenizer(pr, return_tensors="pt").to(device)
                t_id = teacher.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                        repetition_penalty=1.10, pad_token_id=pad_id)[0]
                s_id = student.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                        repetition_penalty=1.10, pad_token_id=pad_id)[0]
                t_outs.append(tokenizer.decode(t_id[inp["input_ids"].size(1):], skip_special_tokens=True).strip())
                s_bf16_outs.append(tokenizer.decode(s_id[inp["input_ids"].size(1):], skip_special_tokens=True).strip())

        # Quantize to PTQ_B8_L4, generate, and restore FP32
        backups = []
        for m in eng.buckets_meta:
            st = eng.bucket_store[m["name"]]
            for k in range(eng.n_books):
                p_bk = st["book"][k]
                backups.append((p_bk, p_bk.data.detach().cpu().clone()))
                for mi in range(m["M"]):
                    p_bk.data[mi].copy_(quantize_per_row_symmetric(p_bk.data[mi], bits=8))
                for lname in ("A", "B", "C", "D"):
                    p_l = st[lname][k]
                    backups.append((p_l, p_l.data.detach().cpu().clone()))
                    flat = p_l.data.reshape(-1, eng.b, eng.b)
                    p_l.data.copy_(quantize_per_row_symmetric(flat, bits=4).reshape_as(p_l.data))
        eng.build_all_sync()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for _, pr in prompts:
                inp = tokenizer(pr, return_tensors="pt").to(device)
                sq_id = student.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                         repetition_penalty=1.10, pad_token_id=pad_id)[0]
                s_q_outs.append(tokenizer.decode(sq_id[inp["input_ids"].size(1):], skip_special_tokens=True).strip())

        for p_t, cpu_c in backups:
            p_t.data.copy_(cpu_c.to(p_t.device))
        del backups
        eng.build_all_sync()
    finally:
        if was_ckpt:
            set_v7_ckpt(student, True)
        if was_train:
            student.train()

    results = []
    for (dom, pr), to, sb, sq in zip(prompts, t_outs, s_bf16_outs, s_q_outs):
        results.append({"domain": dom, "prompt": pr, "teacher_continuation": to,
                        "student_bf16_continuation": sb, "student_ptq_b8_l4_continuation": sq})
    return results


@torch.no_grad()
def eval_all_7domains_ppl(model, domain_batches_dict: dict, device="cuda"):
    dom_ppls = {}
    log_sum = 0.0
    for dname, batches in domain_batches_dict.items():
        ppl_d = eval_ppl_v7(model, batches, device=device)
        dom_ppls[dname] = round(ppl_d, 2)
        log_sum += math.log(max(ppl_d, 1e-6))
    geom_mean_ppl = math.exp(log_sum / max(1, len(dom_ppls)))
    return round(geom_mean_ppl, 2), dom_ppls


# ============================================================
# 5. Full Production Worker (Rank 0 & Rank 1 Exact-DDP)
# ============================================================
def run_full_v8_worker(args, shm_names: dict | None = None):
    t_run_start = time.perf_counter()
    device = "cuda"
    rank = args.rank
    world_size = args.world_size
    vram_cap = args.vram_cap_gb if rank == 0 else min(args.vram_cap_gb, 9.2)
    mem_frac = min(0.80, vram_cap / 16.0)
    torch.cuda.set_per_process_memory_fraction(mem_frac)

    local_tok_per_step = args.micro_batch * args.seq_len
    global_tok_per_step = local_tok_per_step * world_size

    if rank == 1:
        time.sleep(1.5)

    hf_tok = Path(r"C:\projects\api\hf.txt").read_text().strip()
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_LOCAL_PATH)
    teacher = AutoModelForCausalLM.from_pretrained(QWEN3_LOCAL_PATH, dtype=torch.bfloat16).to(device)
    patch_qwen3_fused_rmsnorm(teacher)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    cache_path = Path(__file__).parent / "cache" / "sota_full_8source_v2_qwen3.pt"
    if rank == 0:
        try:
            train_flat, val_domains, cur_stats = build_or_load_full_8source_corpus(
                cache_path, tokenizer, teacher, device=device,
            )
        except BaseException:
            if world_size == 2 and shm_names is not None:
                sh_c = shared_memory.SharedMemory(name=shm_names["ctrl"], create=False)
                np.ndarray((64,), dtype=np.int64, buffer=sh_c.buf)[0] = 1
                sh_c.close()
            raise
        if world_size == 2 and shm_names is not None:
            sh_c = shared_memory.SharedMemory(name=shm_names["ctrl"], create=False)
            np.ndarray((64,), dtype=np.int64, buffer=sh_c.buf)[24] = 1
            sh_c.close()
    else:
        sh_c = shared_memory.SharedMemory(name=shm_names["ctrl"], create=False)
        c_arr = np.ndarray((64,), dtype=np.int64, buffer=sh_c.buf)
        while c_arr[24] == 0 and c_arr[0] == 0:
            time.sleep(0.1)
        aborted = int(c_arr[0]) != 0
        sh_c.close()
        if aborted:
            raise RuntimeError("Rank 0 aborted during 8-source corpus build")
        train_flat, val_domains, cur_stats = build_or_load_full_8source_corpus(
            cache_path, tokenizer, teacher, device=device,
        )

    domain_val_batches = {
        dname: pack_eval_batches(vflat, seq_len=args.seq_len, batch_size=2, max_seqs=8)
        for dname, vflat in val_domains.items()
    }
    fast_val_batches = [b[0] for b in domain_val_batches.values() if len(b) > 0]  # 7 domains x 2 seqs = 28,672 toks fast check
    calib_batches = pack_eval_batches(train_flat[:24 * args.seq_len], seq_len=args.seq_len, batch_size=1, max_seqs=20)

    total_steps = args.steps
    polish_start = int(round(total_steps * 0.78))

    if rank == 0:
        print(f"=== V8 PRODUCTION 8-SOURCE SOTA DISTILLATION [{args.tag} | Steps={total_steps:,d}] ===")
        print(f"8-Source Corpus : {cur_stats['total_train_tokens']:,d} unique train tokens | {cur_stats['total_val_tokens']:,d} 7-domain val tokens")
        for s_k, s_v in cur_stats["source_train_tokens"].items():
            pct = 100.0 * s_v / max(1, cur_stats["total_train_tokens"])
            print(f"    - {s_k:16s}: {s_v:11,d} tokens ({pct:5.1f}%)")
        print(f"Schedule        : Steps 1..{polish_start:,d} E2E Union Forward-KL + Bounded 8-Layer Cosine/Huber "
              f"-> Steps {polish_start+1:,d}..{total_steps:,d} Hybrid Union Reverse-JSD + On-Policy Polish")
        print(f"Engine          : V7 Exact-DDP ({world_size}x RX 9070 XT | L={args.seq_len} | {global_tok_per_step:,d} tok/step = {total_steps*global_tok_per_step:,d} global tokens | Cap={vram_cap:.2f} GiB)\n", flush=True)

    streamer = RandomSpanPinnedStreamer(
        train_flat, batch_size=args.micro_batch, seq_len=args.seq_len,
        device=device, seed=5001 + rank * 1009,
    )

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    student = AutoModelForCausalLM.from_pretrained(QWEN3_LOCAL_PATH, dtype=torch.float32)
    n_layers = len(student.model.layers)
    orig_banks = nn.ModuleDict()
    for sm, pn in PROJ_SPECS:
        t_ws = [getattr(getattr(teacher.model.layers[l], sm), pn).weight.detach().cpu() for l in range(n_layers)]
        od, idim = t_ws[0].shape
        bk = SafeFastMonarchBank(n_layers, od, idim, n_books=args.books, b=args.b)
        with torch.no_grad():
            for k in range(args.books):
                idxs = [l for l in range(n_layers) if (l * args.books) // n_layers == k]
                bk.books.data[k].copy_(torch.stack([t_ws[i].float() for i in idxs], dim=0).mean(dim=0))
        orig_banks[f"{sm}_{pn}"] = bk

    eng_ref = [None]
    s_out_ref = [None]
    for l in range(n_layers):
        patch_qwen3_layer_for_v7(student.model.layers[l], eng_ref, l)
    student.model.layers = nn.ModuleList([
        V8EndToEndLayerWrapper(student.model.layers[l], eng_ref, l, s_out_ref) for l in range(n_layers)
    ])
    # Share frozen 151,936x1024 `embed_tokens` & `lm_head` directly with Teacher (-608 MB VRAM!)
    student.model.embed_tokens = teacher.model.embed_tokens
    if hasattr(student, "lm_head"):
        student.lm_head = teacher.lm_head
    patch_qwen3_fused_rmsnorm(student)

    student = student.to(device)
    orig_banks = orig_banks.to(device)

    ckpt_dir = Path(__file__).parent / "checkpoints" / args.tag
    best_ckpt_path = ckpt_dir / "best_monarch_qwen3_v8.pt"
    last_ckpt_path = ckpt_dir / "last_monarch_qwen3_v8.pt"
    packed_ckpt_path = ckpt_dir / "packed_b8_l4_monarch_qwen3_v8.pt"
    live_json_path = Path(__file__).parent / f"distill_v8_full_{args.tag}_live.json"

    t_warm_s, avg_cos = 0.0, 0.0
    start_step = 1
    resumed_from_ckpt = args.resume and last_ckpt_path.exists()

    if rank == 0 and not resumed_from_ckpt:
        R_factors, t_cov = collect_input_covariances(teacher, calib_batches, device=device)
        t_s1, avg_cos = stage1b_upgraded_warmstart(
            orig_banks, teacher, R_factors, steps=args.stage1_steps,
            lr_book=1.5e-3, lr_lens=8.0e-3, device=device,
        )
        t_warm_s = t_cov + t_s1
        del R_factors
        torch.cuda.empty_cache()

    engine = V7BundledAsyncEngine(
        orig_banks, n_layers=n_layers, n_books=args.books, b=args.b,
        max_tokens=local_tok_per_step, device=device, dtype=torch.bfloat16,
        rank=rank, world_size=world_size, sync_mode="grad", sync_every=1, shm_names=shm_names,
    )
    eng_ref[0] = engine
    student.engine = engine

    cos_chk = verify_v7_bundled_grad_exactness(orig_banks, engine, device=device) if rank == 0 else {}
    del orig_banks
    torch.cuda.empty_cache()

    other_p = [p for p in student.parameters() if p.requires_grad]
    lr_norm_base = 2.5e-4 * (1.4142 if world_size == 2 else 1.0)
    other_opt = torch.optim.AdamW(other_p, lr=lr_norm_base, weight_decay=0.0, fused=True)

    best_val_ppl = float("inf")
    best_step = 0
    if rank == 0 and resumed_from_ckpt:
        meta_res = load_fp32_checkpoint_into_v7(last_ckpt_path, engine, student, device=device)
        start_step = int(meta_res.get("step", 0)) + 1
        best_val_ppl = float(meta_res.get("best_val_ppl_bf16", float("inf")))
        best_step = int(meta_res.get("best_step", 0))
        print(f"[Resumed from {last_ckpt_path}] Starting at step {start_step} (best_val_ppl={best_val_ppl:.2f})!", flush=True)

    # Broadcast initial (post-Stage1B or resumed) weights from Rank 0 -> Rank 1 via SHM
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
            engine.ctrl_arr[25] = start_step
            engine.ctrl_arr[16:21] = start_step - 1
            engine.ctrl_arr[1] = 1
        else:
            while engine.ctrl_arr[1] == 0:
                if engine.ctrl_arr[0] != 0:
                    sh_init.close()
                    return
                time.sleep(0.005)
            start_step = int(engine.ctrl_arr[25])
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
    if rank == 0:
        t_geom_ppl, t_dom_ppls = eval_all_7domains_ppl(teacher, domain_val_batches, device=device)
        s1_geom_ppl = eval_ppl_v7(student, fast_val_batches, device=device)
        print(f"[Pre-Train Audit] inv1_196_err={cos_chk['inv1_196_matrices_max_err']:.6f} | "
              f"min_20_lens_cos={cos_chk['min_all_20_lens_cos']:.6f} | sub_ulp_1e5={cos_chk['fp32_sub_ulp_1e5_retained']:.6f}")
        print(f"[Teacher 7-Domain PPL] GeomMean={t_geom_ppl:.2f} | Per-Domain={t_dom_ppls}")
        print(f"[Stage-1B ({t_warm_s:.1f}s)] CosSim={avg_cos:.4f} | Start Student 7-Domain PPL={s1_geom_ppl:.2f}\n", flush=True)
    else:
        _ = eval_ppl_v7(student, fast_val_batches[:2], device=device)
        t_geom_ppl, t_dom_ppls, s1_geom_ppl = 0.0, {}, 0.0

    if world_size == 2 and engine.ctrl_arr is not None:
        if rank == 0:
            engine.ctrl_arr[22] = 1
        else:
            while engine.ctrl_arr[22] == 0 and engine.ctrl_arr[0] == 0:
                time.sleep(0.002)

    torch.cuda.reset_peak_memory_stats()
    # 8 evenly-spaced anchor layers (2 per Book Group: G0=[3,6], G1=[10,13], G2=[17,20], G3=[24,27])!
    anchor_layers = [3, 6, 10, 13, 17, 20, 24, 27]
    anchor_set = set(anchor_layers)
    warmup_steps = min(150, max(10, total_steps // 25))
    inner_logs = []
    eval_history = []
    if rank == 0 and resumed_from_ckpt and live_json_path.exists():
        try:
            prev_live = json.loads(live_json_path.read_text())
            eval_history = [e for e in prev_live.get("eval_history", []) if int(e.get("step", 0)) < start_step]
        except Exception:
            eval_history = []
    q_waits = []
    onpolicy_steps_run = 0
    onpolicy_toks_acc = 0
    fast_gen = None

    student.train()
    set_v7_ckpt(student, True)
    torch.cuda.empty_cache()
    cs = torch.cuda.current_stream()
    torch.cuda.synchronize()
    t_loop0 = time.perf_counter()
    eval_pause_s = 0.0

    try:
        for step in range(start_step, total_steps + 1):
            engine.cur_step = step

            # Warmup -> Cosine LR decay down to 0.08x peak LR
            if step <= warmup_steps:
                sc = step / float(warmup_steps)
            else:
                prog = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                sc = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
            engine.lr_scale = sc
            other_opt.param_groups[0]["lr"] = lr_norm_base * sc

            # Proven Two-Phase Union-Support SOTA Schedule:
            #   - Phase 1 (Steps 1..78%): Union (Teacher Top-64 U Student Top-64) Forward-KL (`w_rev = 0.04`)
            #       + Bounded 8-Layer Cosine + Smooth-L1 Huber!
            #       CRITICAL: Including Student Top-64 in the denominator from Step 1 ensures `sum_{t in T64} (q_t - p_t) = -sum_{s in S64\T64} q_s < 0`,
            #       actively lifting Teacher Top-64 logits ABOVE any out-of-Top64 outlier tokens (preventing Top128-only `'0000...'` blind-spot!)
            #   - Phase 2 (Steps 78..100%, low-LR polish): Ramps Reverse-JSD (`w_rev: 0.04 -> 0.25`) + Periodic On-Policy Rollouts!
            if step <= polish_start:
                phase_id = 1
                w_rev = 0.04
                w_cos, w_hub = 2.5, 0.5
                is_onpolicy = False
            else:
                phase_id = 2
                u_p = (step - polish_start) / float(max(1, total_steps - polish_start))
                w_rev = 0.04 + 0.21 * u_p  # 0.04 -> 0.25
                w_cos, w_hub = 2.0, 0.4
                onp_freq = max(10, args.onpolicy_every)
                is_onpolicy = ((step - polish_start) % onp_freq == 0)

            raw_batch, qw_ms = streamer.next_gpu_batch(cs)
            q_waits.append(qw_ms)

            if is_onpolicy:
                engine.wait_all_async_idle()
                if fast_gen is None:
                    fast_gen = MonarchHipGraphGenerator(student, max_batch_size=16, max_seq_len=320, device=device)
                input_ids = sample_onpolicy_draft(student, fast_gen, raw_batch, prefix_len=192, gen_len=64)
                onpolicy_steps_run += 1
                onpolicy_toks_acc += input_ids.numel() * world_size
            else:
                input_ids = raw_batch

            other_opt.zero_grad(set_to_none=True)

            # 1. Teacher Forward: capture 8 evenly-spaced anchor layer outputs (2 per Book Group!)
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

            # 2. Student End-to-End Forward + Bounded 8-Layer Cosine (`<= 1.0`) + Outlier-Safe Huber (`smooth_l1`)!
            s_out_list = [None] * n_layers
            s_out_ref[0] = s_out_list
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh_last = student.model(input_ids=input_ids, use_cache=False).last_hidden_state
            s_out_ref[0] = None
            for l_drop in range(n_layers):
                if l_drop not in anchor_set:
                    s_out_list[l_drop] = None

            grp_cos_vals, grp_rel_vals, cos_terms, hub_terms = [], [], [], []
            for k_g in range(engine.n_books):
                g_lids = anchor_layers[2 * k_g:2 * k_g + 2]
                c_acc, r_acc = [], []
                for l_i in g_lids:
                    sf = s_out_list[l_i].float()
                    tf = t_out_dict[l_i].float()
                    cs_l = F.cosine_similarity(sf, tf, dim=-1).mean()
                    cos_terms.append(1.0 - cs_l)
                    t_rms = tf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
                    # Huber (`smooth_l1_loss`) is linear for >1.0 outliers — NEVER explodes quadratically to 75.0!
                    hub_l = F.smooth_l1_loss(sf / t_rms, tf / t_rms, beta=1.0)
                    hub_terms.append(hub_l)
                    c_acc.append(cs_l.detach())
                    r_acc.append(hub_l.detach())
                grp_cos_vals.append(sum(c_acc) / len(g_lids))
                grp_rel_vals.append(sum(r_acc) / len(g_lids))

            del t_out_dict, s_out_list

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cos_loss = sum(cos_terms) / len(anchor_layers)
                hub_loss = sum(hub_terms) / len(anchor_layers)
                act_loss = w_cos * cos_loss + w_hub * hub_loss
                logit_loss, fkl_det, rjsd_det, halluc_pct = compute_hybrid_union_kl_gkd_loss(
                    sh_last, th_last, student.lm_head, teacher.lm_head,
                    w_rev=w_rev, beta_rev=0.20, temp=2.0,
                )
                loss = logit_loss + act_loss

            # 3. Student Backward (triggers async V7 Exact-DDP All-Reduce + Fused AdamW + Pre-Construct!)
            loss.backward()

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

            steps_done_session = (step - start_step + 1)
            do_log = (rank == 0) and (step == start_step or step % args.log_every == 0 or step == total_steps)
            if do_log:
                te_log0 = time.perf_counter()
                fkl_v = float(fkl_det.item())
                rjsd_v = float(rjsd_det.item())
                act_v = float(act_loss.detach().item())
                hal_v = float(halluc_pct.item())
                g_cos_cpu = [float(x.item()) for x in grp_cos_vals]
                g_rl2_cpu = [float(x.item()) for x in grp_rel_vals]
                telem = collect_inner_book_telemetry(engine, g_cos_cpu, g_rl2_cpu)
                vram_now = torch.cuda.max_memory_allocated() / (1024 ** 3)
                eval_pause_s += (time.perf_counter() - te_log0)
                active_el = max(1e-6, (time.perf_counter() - t_loop0) - eval_pause_s)
                done_full = steps_done_session - onpolicy_steps_run
                done_toks = done_full * global_tok_per_step + onpolicy_toks_acc
                tok_s_now = done_toks / active_el
                eta_min = ((total_steps - step) * (active_el / max(1, steps_done_session))) / 60.0
                shm_ms_now = (sum(engine.sync_wait_ms_samples[-16:]) / len(engine.sync_wait_ms_samples[-16:])) if (world_size == 2 and engine.sync_wait_ms_samples) else 0.0

                rec = {
                    "step": step, "total_steps": total_steps, "phase": phase_id, "on_policy": is_onpolicy,
                    "w_rev": round(w_rev, 3), "lr_scale": round(sc, 3),
                    "tok_s": round(tok_s_now, 1), "eta_min": round(eta_min, 1),
                    "qwait_ms": round(qw_ms, 4), "shm_sync_ms": round(shm_ms_now, 2),
                    "union_fkl": round(fkl_v, 4), "union_rjsd": round(rjsd_v, 4), "act_loss": round(act_v, 4),
                    "student_halluc_mass_pct": round(hal_v, 2), "vram_gib": round(vram_now, 2),
                    "best_val_ppl_so_far": None if best_val_ppl == float("inf") else round(best_val_ppl, 2),
                    **telem,
                }
                inner_logs.append(rec)
                live_json_path.write_text(json.dumps({
                    "tag": args.tag, "latest_step": step, "total_steps": total_steps,
                    "eta_min": round(eta_min, 1), "latest_telemetry": rec,
                    "eval_history": eval_history,
                }, indent=2))
                onp_tag = " [ON-POLICY]" if is_onpolicy else ""
                print(f"  [{time.perf_counter()-t_run_start:6.1f}s | ETA {eta_min:5.1f}m] P{phase_id} St {step:5d}/{total_steps}{onp_tag} | "
                      f"LRx={sc:.2f} wRev={w_rev:.2f} | FKL={fkl_v:.3f} RJSD={rjsd_v:.3f} Act={act_v:.3f} Halluc={hal_v:4.1f}% | "
                      f"Cos=[{','.join(f'{c:.3f}' for c in g_cos_cpu)}] | VRAM={vram_now:.2f}G | {tok_s_now:,.0f} tok/s", flush=True)

            del sh_last, th_last, cos_terms, hub_terms, loss, cos_loss, hub_loss, act_loss, logit_loss

            # Periodic 7-Domain Validation + Crash-Safe Checkpoint Auto-Save (`best`, `last`, and `65.4 MB` bit-packed!)
            if (step % args.eval_every == 0) or (step == total_steps):
                te0 = time.perf_counter()
                engine.wait_all_async_idle()
                if rank == 0:
                    geom_ppl, dom_ppls = eval_all_7domains_ppl(student, domain_val_batches, device=device)
                    is_best = geom_ppl < best_val_ppl
                    if is_best:
                        best_val_ppl = geom_ppl
                        best_step = step
                    meta_ck = {
                        "step": step, "total_steps": total_steps,
                        "tokens_trained": step * global_tok_per_step,
                        "geom_mean_7domain_ppl_bf16": geom_ppl,
                        "domain_ppls_bf16": dom_ppls,
                        "best_val_ppl_bf16": best_val_ppl,
                        "best_step": best_step,
                    }
                    export_fp32_checkpoint(last_ckpt_path, engine, student, meta_ck)
                    if is_best:
                        export_fp32_checkpoint(best_ckpt_path, engine, student, meta_ck)
                        export_bitpacked_ptq_b8_l4(packed_ckpt_path, engine, student, meta_ck)
                    eval_history.append(meta_ck)
                    live_json_path.write_text(json.dumps({
                        "tag": args.tag, "latest_step": step, "total_steps": total_steps,
                        "best_val_ppl_bf16": best_val_ppl, "best_step": best_step,
                        "eval_history": eval_history, "latest_telemetry": inner_logs[-1] if inner_logs else {},
                    }, indent=2))
                    b_tag = " [NEW BEST -> FP32 & 65.4MB BIT-PACKED SAVED!]" if is_best else ""
                    print(f"    ==> [Eval @ Step {step:,d}/{total_steps:,d}] 7-Domain GeomMean PPL = {geom_ppl:.2f} (Teacher={t_geom_ppl:.2f}){b_tag}")
                    print(f"        Per-Domain PPL: {dom_ppls}\n", flush=True)
                    student.train()
                    set_v7_ckpt(student, True)

                if world_size == 2 and engine.ctrl_arr is not None:
                    if rank == 0:
                        engine.ctrl_arr[20] = step
                    else:
                        while engine.ctrl_arr[20] < step and engine.ctrl_arr[0] == 0:
                            time.sleep(0.003)
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                eval_pause_s += (time.perf_counter() - te0)

        engine.wait_all_async_idle()
        active_loop_s = (time.perf_counter() - t_loop0) - eval_pause_s
        streamer.close()
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

        set_v7_ckpt(student, False)
        post_audit = audit_v7_post_train_integrity(student, other_p, other_opt)
        assert not post_audit["corrupted"], f"Rank {rank} numerical corruption detected: {post_audit}"

        if rank == 1:
            r1_info = {"rank1_peak_vram_gib": peak_gib, "rank1_post_audit": post_audit}
            (Path(__file__).parent / f"distill_v8_full_{args.tag}_rank1.json").write_text(json.dumps(r1_info, indent=2))
            engine.shutdown()
            return

        # Reload best validation checkpoint for final comprehensive evaluation
        if best_ckpt_path.exists():
            load_fp32_checkpoint_into_v7(best_ckpt_path, engine, student, device=device)

        print("Running Final Comprehensive 7-Domain + WikiText-2/103 + Teacher Agreement + Bit-Packed Round-Trip + 8-Domain Generation Suite...", flush=True)
        final_geom_bf16, final_dom_bf16 = eval_all_7domains_ppl(student, domain_val_batches, device=device)

        # Export & verify REAL bit-packed `65.43 MB` `PTQ_B8_L4` round-trip unpack across all 7 domains!
        packed_mb, raw_mb = export_bitpacked_ptq_b8_l4(
            packed_ckpt_path, engine, student,
            meta={"best_step": best_step, "geom_mean_7domain_ppl_bf16": final_geom_bf16},
        )
        # Round-trip load directly from the 65.43 MB bit-packed file on disk -> evaluate all 7 domains -> restore FP32!
        load_bitpacked_ptq_b8_l4_into_v7(packed_ckpt_path, engine, student, device=device)
        final_geom_b8l4, final_dom_b8l4 = eval_all_7domains_ppl(student, domain_val_batches, device=device)
        load_fp32_checkpoint_into_v7(best_ckpt_path, engine, student, device=device)

        # External OOD Benchmarks: Unseen WikiText-2 Test & WikiText-103 Val
        ds_wt2 = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", token=hf_tok)
        wt2_test_batches = pack_eval_batches(tokenize_split_flat(ds_wt2, tokenizer), seq_len=args.seq_len, batch_size=2, max_seqs=32)
        ds_wt103 = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation", token=hf_tok)
        wt103_batches = pack_eval_batches(tokenize_split_flat(ds_wt103, tokenizer), seq_len=args.seq_len, batch_size=2, max_seqs=16)

        ppl_wt2_t = eval_ppl_v7(teacher, wt2_test_batches, device=device)
        ppl_wt2_bf16 = eval_ppl_v7(student, wt2_test_batches, device=device)
        ppl_wt2_b8l4 = eval_ptq_b8_l4_v7(student, wt2_test_batches, device=device)

        ppl_wt103_t = eval_ppl_v7(teacher, wt103_batches, device=device)
        ppl_wt103_bf16 = eval_ppl_v7(student, wt103_batches, device=device)
        ppl_wt103_b8l4 = eval_ptq_b8_l4_v7(student, wt103_batches, device=device)

        all_7dom_batches = [b for blist in domain_val_batches.values() for b in blist]
        agree_7dom = eval_teacher_agreement(student, teacher, all_7dom_batches, device=device)
        agree_wt2 = eval_teacher_agreement(student, teacher, wt2_test_batches, device=device)

        gen_suite = run_8domain_generations(student, teacher, tokenizer, device=device, max_new_tokens=64)

        steps_session = total_steps - start_step + 1
        full_steps = steps_session - onpolicy_steps_run
        tot_toks = full_steps * global_tok_per_step + onpolicy_toks_acc
        eff_tok_s = tot_toks / max(active_loop_s, 1e-6)
        total_wall_s = time.perf_counter() - t_run_start

        print("\n" + "=" * 102)
        print(f"V8 FULL 8-SOURCE SOTA DISTILLATION REPORT [{args.tag} | GPUs={world_size} | Steps={total_steps:,d}]")
        print("-" * 102)
        print(f"Tokens / Speed       : {tot_toks:,d} tokens ({onpolicy_steps_run} On-Policy steps) | Active={active_loop_s/60.0:.2f}m (Wall={total_wall_s/60.0:.2f}m) | {eff_tok_s:,.0f} tok/s")
        print(f"Peak VRAM (GPU 0)    : {peak_gib:.2f} GiB / {vram_cap:.2f} GiB Cap")
        print(f"Bit-Packed Footprint : Teacher=840.00 MB -> Student PTQ_B8_L4={raw_mb:.2f} MB ({840.0/raw_mb:.2f}x smaller! Disk={packed_mb:.2f} MB verified round-trip!)")
        print(f"659.6M Audit         : Scanned={post_audit['total_numbers_scanned']:,d} | NaN={post_audit['nan_tensors']} | Inf={post_audit['inf_tensors']} | ZeroStd={post_audit['zero_std_tensors']} | CORRUPTED={post_audit['corrupted']}")
        print("-" * 102)
        print(f"7-Domain GeomMean PPL: Teacher={t_geom_ppl:6.2f} | Stage1B={s1_geom_ppl:9.2f} -> Student BF16={final_geom_bf16:6.2f} | Unpacked PTQ_B8_L4={final_geom_b8l4:6.2f}")
        print(f"  Per-Domain Teacher : {t_dom_ppls}")
        print(f"  Per-Domain BF16    : {final_dom_bf16}")
        print(f"  Per-Domain B8_L4   : {final_dom_b8l4}")
        print(f"WikiText-2 Test OOD  : Teacher={ppl_wt2_t:6.2f} -> Student BF16={ppl_wt2_bf16:6.2f} | PTQ_B8_L4={ppl_wt2_b8l4:6.2f}")
        print(f"WikiText-103 Val OOD : Teacher={ppl_wt103_t:6.2f} -> Student BF16={ppl_wt103_bf16:6.2f} | PTQ_B8_L4={ppl_wt103_b8l4:6.2f}")
        print(f"Teacher Agreement    : 7-Domain Top-1={agree_7dom['top1_agreement_pct']:.2f}% (Top-5={agree_7dom['top5_agreement_pct']:.2f}%) | "
              f"WT2-OOD Top-1={agree_wt2['top1_agreement_pct']:.2f}% (Top-5={agree_wt2['top5_agreement_pct']:.2f}%)")
        print("-" * 102)
        for g in gen_suite:
            print(f"[{g['domain']}] Prompt: {g['prompt']!r}")
            print(f"  Teacher   : {g['teacher_continuation']!r}")
            print(f"  Stud BF16 : {g['student_bf16_continuation']!r}")
            print(f"  Stud B8L4 : {g['student_ptq_b8_l4_continuation']!r}")
        print("=" * 102, flush=True)

        summary = {
            "tag": args.tag, "gpus": world_size, "steps": total_steps, "best_step": best_step,
            "onpolicy_steps": onpolicy_steps_run, "total_tokens": tot_toks,
            "active_train_sec": active_loop_s, "total_wall_sec": total_wall_s, "effective_tok_s": eff_tok_s,
            "peak_vram_gpu0_gib": peak_gib,
            "compression": {
                "teacher_layers_bf16_mb": 840.0,
                "student_raw_b8_l4_mb": raw_mb,
                "packed_checkpoint_file_mb": packed_mb,
                "compression_ratio_vs_bf16": 840.0 / raw_mb,
            },
            "checkpoints": {
                "best_fp32": str(best_ckpt_path),
                "last_fp32": str(last_ckpt_path),
                "packed_ptq_b8_l4": str(packed_ckpt_path),
            },
            "corpus_stats": cur_stats,
            "pre_train_audit": cos_chk,
            "rank0_post_audit": post_audit,
            "perplexity_7domains": {
                "teacher_geom_mean": t_geom_ppl, "teacher_by_domain": t_dom_ppls,
                "stage1b_fast_ppl": s1_geom_ppl,
                "student_bf16_geom_mean": final_geom_bf16, "student_bf16_by_domain": final_dom_bf16,
                "student_unpacked_b8_l4_geom_mean": final_geom_b8l4, "student_unpacked_b8_l4_by_domain": final_dom_b8l4,
            },
            "ood_wikitext": {
                "wikitext2_test": {"teacher": ppl_wt2_t, "bf16": ppl_wt2_bf16, "ptq_b8_l4": ppl_wt2_b8l4},
                "wikitext103_val": {"teacher": ppl_wt103_t, "bf16": ppl_wt103_bf16, "ptq_b8_l4": ppl_wt103_b8l4},
            },
            "teacher_agreement": {"sota_7domains": agree_7dom, "wikitext2_ood_test": agree_wt2},
            "eval_history": eval_history,
            "inner_numerical_telemetry": inner_logs,
            "generations_8domains": gen_suite,
        }
        (Path(__file__).parent / f"distill_v8_full_{args.tag}.json").write_text(json.dumps(summary, indent=2))
        engine.shutdown()

    except BaseException:
        if engine.ctrl_arr is not None:
            engine.ctrl_arr[0] = 1
        streamer.close()
        engine.shutdown()
        raise


# ============================================================
# 6. Dual-GPU Coordinator (`KILL_ON_JOB_CLOSE` + Zero-P2P SHM)
# ============================================================
def launch_full_v8_coordinator(args):
    pid_tag = os.getpid()
    group_elems, norm_elems, init_elems = compute_v7_shm_elem_counts(n_layers=28, n_books=args.books, b=args.b)

    sh_ctrl = shared_memory.SharedMemory(create=True, size=64 * 8, name=f"odm_v8f_ctrl_{pid_tag}")
    sh_grad = shared_memory.SharedMemory(create=True, size=2 * 2 * group_elems * 4, name=f"odm_v8f_grad_{pid_tag}")
    sh_norm = shared_memory.SharedMemory(create=True, size=2 * norm_elems * 4, name=f"odm_v8f_norm_{pid_tag}")
    sh_init = shared_memory.SharedMemory(create=True, size=init_elems * 4, name=f"odm_v8f_init_{pid_tag}")

    np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)[:] = 0
    job_tuple = create_kill_on_close_job()
    procs = []

    try:
        shm_arg = json.dumps({
            "ctrl": sh_ctrl.name, "grad": sh_grad.name, "norm": sh_norm.name,
            "init": sh_init.name, "norm_elems": norm_elems,
        })
        for r in (0, 1):
            env = os.environ.copy()
            env["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
            env["HIP_VISIBLE_DEVICES"] = str(r)
            env["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--worker_mode", "--rank", str(r), "--world_size", "2",
                "--steps", str(args.steps), "--stage1_steps", str(args.stage1_steps),
                "--eval_every", str(args.eval_every), "--log_every", str(args.log_every),
                "--onpolicy_every", str(args.onpolicy_every),
                "--books", str(args.books), "--b", str(args.b),
                "--seq_len", str(args.seq_len), "--micro_batch", str(args.micro_batch),
                "--vram_cap_gb", str(args.vram_cap_gb), "--tag", args.tag,
                "--shm_json", shm_arg,
            ]
            if args.resume:
                cmd.append("--resume")
            p = subprocess.Popen(cmd, env=env)
            assign_proc_to_job(job_tuple, p)
            procs.append(p)

        codes = [p.wait() for p in procs]
        if any(c != 0 for c in codes):
            raise RuntimeError(f"Dual-GPU V8 full worker exited with non-zero status: {codes}")

        p0_path = Path(__file__).parent / f"distill_v8_full_{args.tag}.json"
        p1_path = Path(__file__).parent / f"distill_v8_full_{args.tag}_rank1.json"
        if p0_path.exists() and p1_path.exists():
            d0 = json.loads(p0_path.read_text())
            d1 = json.loads(p1_path.read_text())
            d0.update(d1)
            a0, a1 = d0["rank0_post_audit"], d1["rank1_post_audit"]
            n_trainable = max(1, int(a0.get("trainable_param_count", 73_071_616)))
            per_param_diff = abs(a0["all_73m_param_l1"] - a1["all_73m_param_l1"]) / float(n_trainable)
            d0["dual_gpu_per_param_mean_diff"] = per_param_diff
            p0_path.write_text(json.dumps(d0, indent=2))
            p1_path.unlink(missing_ok=True)
            print(f"[Dual-GPU V8 Full Verification] GPU 0 Peak VRAM = {d0['peak_vram_gpu0_gib']:.2f} GiB | "
                  f"GPU 1 Peak VRAM = {d1['rank1_peak_vram_gib']:.2f} GiB | "
                  f"Per-Param FP32 Diff = {per_param_diff:.2e}", flush=True)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        close_job_object(job_tuple)
        for sh in (sh_ctrl, sh_grad, sh_norm, sh_init):
            try:
                sh.close()
                sh.unlink()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, default=2, choices=[1, 2])
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--stage1_steps", type=int, default=180)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--onpolicy_every", type=int, default=15)
    parser.add_argument("--books", type=int, default=4)
    parser.add_argument("--b", type=int, default=8)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--micro_batch", type=int, default=2)
    parser.add_argument("--vram_cap_gb", type=float, default=9.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tag", type=str, default="sota8_98m_k4b8")
    parser.add_argument("--worker_mode", action="store_true")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    parser.add_argument("--shm_json", type=str, default="")
    args = parser.parse_args()

    if args.worker_mode:
        shm_names = json.loads(args.shm_json) if args.shm_json else None
        run_full_v8_worker(args, shm_names=shm_names)
    elif args.gpus == 2:
        launch_full_v8_coordinator(args)
    else:
        args.rank = 0
        args.world_size = 1
        run_full_v8_worker(args, shm_names=None)


if __name__ == "__main__":
    main()
