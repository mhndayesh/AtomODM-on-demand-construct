"""
distill_gemma4_12b_colab.py
===========================
Standalone Single-GPU NVIDIA Google Colab (`A100 40GB/80GB`, `L4 24GB` / "G4", `H100`, `16GB`)
Distillation, Group-64 `INT4` QAT, Auto-Tuner & 7-Invariant `1.31B`-Number Audit for:
  `google/gemma-4-12B-it` (`48` layers, `20.79 GB` BF16 layers)
    -> `620.42 MB` raw Group-64 `INT4` ODM V9.1 Brain (`33.51x` smaller!)
    +  `34.00 MB` Group-64 `INT4` DeepSeek/PLE Collision-Immune `8`-Head Canonical Engram.

Modes:
  1. `--mode prep_data`   : Downloads `Gemma-4-12B-it` QAT snapshot + builds canonical token map (`262k -> 192k`)
                            + builds 12-domain distillation corpus (`sota_12domain_gemma4.pt`).
  2. `--mode smoke_audit` : Full Single-GPU 7-Invariant Mathematical, CUDA-Graph, Round-Trip & `1.31B` No-Corruption Audit.
  3. `--mode auto_tune`   : Live NVIDIA GPU `(micro_batch, seq_len, grad_accum, wave_k)` throughput & VRAM profiler.
  4. `--mode train`       : Full Single-GPU 48-Layer Wave-`K` Distillation + Group-64 `INT4` QAT with crash-safe
                            Google Drive checkpointing (`--save_dir`), `--resume_colab_ckpt`, and `--resume_2gpu_dir`
                            (resumes directly from local Dual-GPU Windows ROCm Step-100 shards!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import shutil
import threading
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from odm_gemma4_12b_colab_nvidia import (
    ENGRAM_INJECT_48,
    FULL_LAYERS_8,
    GEMMA4_QAT_REPO,
    STUDENT_PRESETS,
    CpuBackedParamOptimizer,
    DeepSeekColabEngram,
    Gemma4NvidiaColabMonarchEngine,
    apply_host_ram_hard_cap,
    attach_deepseek_engram_prehook,
    build_gemma4_colab_student,
    build_or_load_gemma4_canonical_map,
    check_host_ram_headroom,
    collect_gemma4_internal_numerical_telemetry,
    compute_gemma4_odm_total_elems,
    configure_nvidia_cuda_fast_backends,
    export_bitpacked_gemma4_v9_1_b4_l4,
    get_gemma4_student_preset,
    get_hf_token_colab,
    load_bitpacked_gemma4_v9_1_b4_l4,
    load_colab_trainer_checkpoint,
    load_from_2gpu_stage_shards,
    load_gemma4_12b_qat_teacher_nvidia,
    make_gemma4_12b_v9_1_specs,
    offload_teacher_packed_layers_to_cpu_,
    preunpack_teacher_layers_bf16_,
    resolve_gemma4_snapshot,
    run_gemma4_stage_forward,
    save_colab_trainer_checkpoint,
    select_vram_aware_colab_config,
)


QUARTILE_ANCHORS_48 = (11, 23, 35, 47)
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


# ============================================================
# 1. Standalone 12-Domain SOTA Distillation Data Prep & `<bos>`-Aligned Streamer
# ============================================================
def _doc_sha256(s: str) -> bytes:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).digest()


def fmt_gemma4_turn_qa(user_txt: str, model_txt: str, sys_txt: str | None = None) -> str:
    parts = []
    if sys_txt and sys_txt.strip():
        parts.append(f"<|turn>system\n{sys_txt.strip()}<turn|>")
    parts.append(f"<|turn>user\n{user_txt.strip()}<turn|>")
    parts.append(f"<|turn>model\n<|channel>thought\n<channel|>{model_txt.strip()}<turn|>\n")
    return "\n".join(parts)


def fmt_gemma4_prose_doc(doc_txt: str, topic_hint: str = "Write a clear, detailed reference text on this topic.") -> str:
    first_line = doc_txt.strip().splitlines()[0][:96].strip(" #:-")
    prompt = f"Write a detailed, accurate passage about: {first_line}" if len(first_line) >= 8 else topic_hint
    return (
        f"<|turn>user\n{prompt}<turn|>\n"
        f"<|turn>model\n<|channel>thought\n<channel|>{doc_txt.strip()}<turn|>\n"
    )


def fmt_gemma4_messages(msgs) -> str | None:
    if not msgs or not isinstance(msgs, (list, tuple)):
        return None
    parts = []
    has_user, has_model = False, False
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role_raw = (m.get("role") or m.get("from") or "").strip().lower()
        content = (m.get("content") or m.get("value") or "").strip()
        if not content:
            continue
        if role_raw in ("user", "human"):
            has_user = True
            parts.append(f"<|turn>user\n{content}<turn|>")
        elif role_raw in ("assistant", "model", "gpt"):
            has_model = True
            if content.startswith("<|channel>thought"):
                parts.append(f"<|turn>model\n{content}<turn|>")
            else:
                parts.append(f"<|turn>model\n<|channel>thought\n<channel|>{content}<turn|>")
        elif role_raw == "system":
            parts.append(f"<|turn>system\n{content}<turn|>")
    if not (has_user and has_model) or len(parts) < 2:
        return None
    return "\n".join(parts) + "\n"


def _encode_docs_fast(docs: list[str], tokenizer, bos_id: int, batch_size: int = 1024) -> list[int]:
    ids_out = []
    for i in range(0, len(docs), batch_size):
        enc = tokenizer(docs[i:i + batch_size], add_special_tokens=False)["input_ids"]
        for seq in enc:
            if seq:
                ids_out.append(bos_id)
                ids_out.extend(seq)
    return ids_out


def ensure_all_14_distill_shards(data_dir: Path, hf_tok: str | None) -> dict:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    api = HfApi(token=hf_tok)
    if "fineweb_edu" in existing and Path(existing["fineweb_edu"]["local_path"]).exists():
        fw_file = existing["fineweb_edu"]["remote_file"]
    else:
        fw_info = api.dataset_info("HuggingFaceFW/fineweb-edu", files_metadata=True)
        s10 = [s.rfilename for s in fw_info.siblings if "sample/10BT" in s.rfilename and s.rfilename.endswith(".parquet")]
        fw_file = sorted(s10)[0] if s10 else "data/CC-MAIN-2024-10/train-00000-of-00045.parquet"

    targets = [
        ("fineweb_edu",          "HuggingFaceFW/fineweb-edu",                     fw_file),
        ("cosmopedia_v2",        "HuggingFaceTB/cosmopedia-v2",                   "cosmopedia-v2/train-00000-of-00104.parquet"),
        ("wikipedia_en",         "wikimedia/wikipedia",                           "20231101.en/train-00000-of-00041.parquet"),
        ("tulu3_sft",            "allenai/tulu-3-sft-mixture",                    "data/train-00000-of-00006.parquet"),
        ("openthoughts3_direct", "HuggingFaceTB/smoltalk2",                       "SFT/OpenThoughts3_1.2M_no_think_no_think-00000-of-00003.parquet"),
        ("science_thoughts",     "HuggingFaceTB/smoltalk2",                       "SFT/Mixture_of_Thoughts_science_no_think-00000-of-00001.parquet"),
        ("openhermes_25",        "HuggingFaceTB/smoltalk2",                       "SFT/OpenHermes_2.5_no_think-00000-of-00002.parquet"),
        ("smoltalk_tr0",         "HuggingFaceTB/smoltalk",                        "data/all/train-00000-of-00009.parquet"),
        ("smoltalk_tr1",         "HuggingFaceTB/smoltalk",                        "data/all/train-00001-of-00009.parquet"),
        ("smoltalk_test",        "HuggingFaceTB/smoltalk",                        "data/all/test-00000-of-00001.parquet"),
        ("magpie_qwen_pro",      "Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered", "data/train-00000-of-00005.parquet"),
        ("openmath_instruct2",   "nvidia/OpenMathInstruct-2",                     "data/train-00000-of-00032.parquet"),
        ("finemath_4plus",       "HuggingFaceTB/finemath",                        "finemath-4plus/train-00000-of-00064.parquet"),
        ("opencode_instruct",    "nvidia/OpenCodeInstruct",                       "data/train-00000-of-00050.parquet"),
    ]

    def _dl(item):
        tag, repo, rfile = item
        if tag in existing and Path(existing[tag]["local_path"]).exists():
            p = Path(existing[tag]["local_path"])
            pf = pq.ParquetFile(p)
            return tag, repo, rfile, str(p.resolve()), existing[tag]["size_mb"], pf.metadata.num_rows, pf.schema_arrow.names
        out_p = hf_hub_download(
            repo_id=repo, filename=rfile, repo_type="dataset",
            local_dir=str(data_dir / tag), token=hf_tok,
        )
        p = Path(out_p).resolve()
        mb = round(p.stat().st_size / (1024 ** 2), 2)
        pf = pq.ParquetFile(p)
        return tag, repo, rfile, str(p), mb, pf.metadata.num_rows, pf.schema_arrow.names

    manifest = dict(existing)
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_dl, t) for t in targets]
        for f in as_completed(futs):
            tag, repo, rfile, lp, mb, nr, cols = f.result()
            manifest[tag] = {"repo": repo, "remote_file": rfile, "local_path": lp, "size_mb": mb, "num_rows": nr, "columns": cols}

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_or_load_gemma4_12domain_corpus(cache_dir: Path, tokenizer, hf_tok: str | None = None,
                                         data_dir: Path | None = None, corpus_scale: float = 1.0):
    """
    Loads pre-built `sota_12domain_gemma4.pt` from `cache_dir` (or `../cache` if present), or builds it from the
    14 specialized HuggingFace Parquet shards (`corpus_scale=1.0` -> `143.7M` tokens; `0.25..0.5` -> fast Colab subset).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if abs(corpus_scale - 1.0) < 1e-6 else f"_scale{int(round(corpus_scale * 100))}"
    cache_path = cache_dir / f"sota_12domain_gemma4{suffix}.pt"
    alt_full = Path(__file__).parent.parent / "cache" / "sota_12domain_gemma4.pt"

    if cache_path.exists():
        obj = torch.load(cache_path, map_location="cpu", weights_only=True)
        return obj["train_flat"], obj["val_domains"], obj["wikitext2_val"], obj["stats"]
    if abs(corpus_scale - 1.0) < 1e-6 and alt_full.exists():
        obj = torch.load(alt_full, map_location="cpu", weights_only=True)
        return obj["train_flat"], obj["val_domains"], obj["wikitext2_val"], obj["stats"]

    from datasets import load_dataset
    import pyarrow.parquet as pq

    t0 = time.perf_counter()
    if data_dir is None:
        parent_data = Path(__file__).parent.parent / "data"
        data_dir = parent_data if (parent_data / "manifest.json").exists() else (cache_dir.parent / "data")
    manifest = ensure_all_14_distill_shards(data_dir, hf_tok)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2
    sc = max(0.10, min(float(corpus_scale), 1.0))

    def _scaled(n_full: int, min_rows: int = 1200) -> int:
        return max(min_rows, int(round(n_full * sc)))

    def _iter_pq(tag: str, cols: list[str], max_rows: int):
        pf = pq.ParquetFile(manifest[tag]["local_path"])
        acc = {c: [] for c in cols}
        n_got = 0
        for batch in pf.iter_batches(batch_size=min(4096, max_rows), columns=cols):
            for ic, c in enumerate(cols):
                acc[c].extend(batch.column(ic).to_pylist())
            n_got += batch.num_rows
            if n_got >= max_rows:
                break
        for c in cols:
            acc[c] = acc[c][:max_rows]
        return acc

    print(f"[Colab 12-Domain Corpus | scale={sc:.2f}] Formatting 14 specialized distillation Parquet shards...", flush=True)
    fw_all = [fmt_gemma4_prose_doc(t) for t in _iter_pq("fineweb_edu", ["text"], _scaled(16500))["text"] if t and len(t.strip()) > 200]
    fw_val, fw_tr = fw_all[-120:], fw_all[:-120]

    cp_all = [fmt_gemma4_prose_doc(t) for t in _iter_pq("cosmopedia_v2", ["text"], _scaled(12800))["text"] if t and len(t.strip()) > 200]
    cp_val, cp_tr = cp_all[-120:], cp_all[:-120]

    wp_rows = _iter_pq("wikipedia_en", ["title", "text"], _scaled(14500))
    wp_all = [
        fmt_gemma4_turn_qa(f"Write an encyclopedic Wikipedia article on {ti.strip()}.", f"# {ti.strip()}\n\n{tx.strip()}")
        for ti, tx in zip(wp_rows["title"], wp_rows["text"])
        if ti and tx and len(tx.strip()) > 250
    ]
    wp_val, wp_tr = wp_all[-120:], wp_all[:-120]

    tu_all = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("tulu3_sft", ["messages"], _scaled(18500))["messages"]) if x and len(x) > 100]
    tu_val, tu_tr = tu_all[-150:], tu_all[:-150]

    ot_all = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("openthoughts3_direct", ["messages"], _scaled(13000))["messages"]) if x and len(x) > 120]
    ot_val, ot_tr = ot_all[-140:], ot_all[:-140]

    sc_all = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("science_thoughts", ["messages"], _scaled(14500))["messages"]) if x and len(x) > 100]
    sc_val, sc_tr = sc_all[-150:], sc_all[:-150]

    oh_all = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("openhermes_25", ["messages"], _scaled(22500))["messages"]) if x and len(x) > 100]
    oh_val, oh_tr = oh_all[-150:], oh_all[:-150]

    mg_rows = _iter_pq("magpie_qwen_pro", ["conversations", "instruction", "response"], _scaled(14500))
    mg_all = []
    for conv, instr, resp in zip(mg_rows["conversations"], mg_rows["instruction"], mg_rows["response"]):
        txt = fmt_gemma4_messages(conv) if conv else None
        if not txt and instr and resp and len(resp.strip()) > 80:
            txt = fmt_gemma4_turn_qa(instr, resp)
        if txt and len(txt) > 120:
            mg_all.append(txt)
    mg_val, mg_tr = mg_all[-140:], mg_all[:-140]

    st0 = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("smoltalk_tr0", ["messages"], _scaled(10000))["messages"]) if x and len(x) > 100]
    st1 = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("smoltalk_tr1", ["messages"], _scaled(10000))["messages"]) if x and len(x) > 100]
    st_tr = st0 + st1
    st_val = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("smoltalk_test", ["messages"], 250)["messages"]) if x and len(x) > 100]

    om_rows = _iter_pq("openmath_instruct2", ["problem", "generated_solution"], _scaled(22500))
    om_all = [fmt_gemma4_turn_qa(p, s) for p, s in zip(om_rows["problem"], om_rows["generated_solution"]) if p and s and len(s.strip()) > 60]
    om_val, om_tr = om_all[-180:], om_all[:-180]

    fm_all = [fmt_gemma4_prose_doc(t, "Provide a rigorous step-by-step mathematical explanation.") for t in _iter_pq("finemath_4plus", ["text"], _scaled(7200))["text"] if t and len(t.strip()) > 200]
    fm_val, fm_tr = fm_all[-120:], fm_all[:-120]

    oc_rows = _iter_pq("opencode_instruct", ["input", "output", "average_test_score"], _scaled(17500))
    oc_all = [
        fmt_gemma4_turn_qa(inp, outp)
        for inp, outp, sc_v in zip(oc_rows["input"], oc_rows["output"], oc_rows["average_test_score"])
        if inp and outp and len(outp.strip()) > 60 and (sc_v is None or float(sc_v) >= 0.8)
    ]
    oc_val, oc_tr = oc_all[-160:], oc_all[:-160]

    val_doc_sets = {
        "fineweb_edu": fw_val, "cosmopedia_v2": cp_val, "wikipedia_en": wp_val,
        "tulu3_sft": tu_val, "openthoughts3": ot_val, "science_thoughts": sc_val,
        "openhermes_25": oh_val, "smoltalk": st_val, "openmath": om_val, "opencode": oc_val,
    }
    val_hashes = {_doc_sha256(doc) for docs in val_doc_sets.values() for doc in docs}
    for d in (mg_val + fm_val):
        val_hashes.add(_doc_sha256(d))

    raw_train_sets = {
        "fineweb_edu": fw_tr, "cosmopedia_v2": cp_tr, "wikipedia_en": wp_tr,
        "tulu3_sft": tu_tr, "openthoughts3": ot_tr, "science_thoughts": sc_tr,
        "openhermes_25": oh_tr, "magpie_pro": mg_tr, "smoltalk": st_tr,
        "openmath": om_tr, "finemath": fm_tr, "opencode": oc_tr,
    }
    train_doc_sets = {k: [x for x in docs if _doc_sha256(x) not in val_hashes] for k, docs in raw_train_sets.items()}

    source_tok_counts = {}
    chunks = []
    span_len = 2048
    for sname, docs in train_doc_sets.items():
        ts = time.perf_counter()
        s_ids = _encode_docs_fast(docs, tokenizer, bos_id, batch_size=1024)
        source_tok_counts[sname] = len(s_ids)
        n_c = len(s_ids) // span_len
        if n_c > 0:
            arr = np.asarray(s_ids[:n_c * span_len], dtype=np.int32).reshape(n_c, span_len)
            chunks.append(arr)
        print(f"  + {sname:18s}: {len(docs):6,d} docs -> {len(s_ids):10,d} tokens ({n_c:5,d} x 2048 spans) in {time.perf_counter()-ts:.1f}s", flush=True)

    all_spans = np.concatenate(chunks, axis=0)
    rng = np.random.default_rng(202612)
    rng.shuffle(all_spans)
    train_flat = torch.from_numpy(all_spans.reshape(-1).copy())

    val_domains, val_tok_counts = {}, {}
    for vname, vdocs in val_doc_sets.items():
        v_ids = _encode_docs_fast(vdocs, tokenizer, bos_id, batch_size=256)
        val_domains[vname] = torch.tensor(v_ids[:max(16384, min(len(v_ids), 24576))], dtype=torch.int32)
        val_tok_counts[vname] = int(val_domains[vname].numel())

    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", token=hf_tok)
    wt_paras = [x["text"].strip() for x in wt_ds if x["text"] and len(x["text"].strip()) > 60]
    wt_docs = [fmt_gemma4_prose_doc("\n\n".join(wt_paras[i:i + 4]), "Write an encyclopedic reference passage.") for i in range(0, len(wt_paras), 4)]
    wt_ids = _encode_docs_fast(wt_docs, tokenizer, bos_id, batch_size=256)
    wikitext2_val = torch.tensor(wt_ids[:min(len(wt_ids), 65536)], dtype=torch.int32)

    stats = {
        "tokenizer_vocab_size": len(tokenizer),
        "corpus_scale": sc,
        "source_train_tokens": source_tok_counts,
        "domain_val_tokens": val_tok_counts,
        "wikitext2_ood_tokens": int(wikitext2_val.numel()),
        "total_train_tokens": int(train_flat.numel()),
        "total_val_tokens": sum(val_tok_counts.values()),
        "num_train_sources": len(source_tok_counts),
        "num_val_domains": len(val_tok_counts),
        "build_total_sec": round(time.perf_counter() - t0, 2),
    }
    torch.save({"train_flat": train_flat, "val_domains": val_domains, "wikitext2_val": wikitext2_val, "stats": stats}, cache_path)
    print(f"[Colab Corpus Cached -> {cache_path}] Train={stats['total_train_tokens']:,d} tok | Val={stats['total_val_tokens']:,d} tok in {stats['build_total_sec']:.1f}s!", flush=True)
    return train_flat, val_domains, wikitext2_val, stats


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
    """Async pinned-RAM -> GPU batch streamer (`<bos>` at index 0, support for fast deterministic resume via `start_step`)."""
    def __init__(self, flat_ids: torch.Tensor, batch_size: int, seq_len: int,
                 device: str = "cuda", seed: int = 8101, bos_id: int = 2,
                 prefetch: int = 6, skip_batches: int = 0):
        self.arr, self.starts, self.ends = extract_doc_spans_without_bos(flat_ids, bos_id=bos_id)
        self.n_docs = int(self.starts.size)
        assert self.n_docs > 0
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.seed = seed
        self.bos_id = bos_id
        self.skip_batches = max(0, int(skip_batches))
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
        # Fast-forward RNG if resuming mid-run so we draw fresh unseen batches!
        for _ in range(self.skip_batches * self.batch_size * 3):
            rng.integers(0, self.n_docs)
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
# 2. Softcap-30 Zero-Alloc 262k Evaluation, Union-KL Loss & Single-GPU 48-Layer Wave-`K` Engine
# ============================================================
@torch.no_grad()
def eval_hidden_last_chunked_nll(lm_head: nn.Module, h_last: torch.Tensor, ids: torch.Tensor,
                                 chunk_toks: int = 128, softcap: float = 30.0) -> tuple[float, int]:
    sh_h = h_last[:, :-1, :].reshape(-1, h_last.size(-1))
    sh_y = ids[:, 1:].reshape(-1)
    n_t = sh_y.numel()
    tot_nll = 0.0
    inv_cap = 1.0 / softcap
    for c0 in range(0, n_t, chunk_toks):
        c1 = min(n_t, c0 + chunk_toks)
        raw_bf16 = lm_head(sh_h[c0:c1])
        logits = raw_bf16.float()
        del raw_bf16
        logits.mul_(inv_cap).tanh_().mul_(softcap)
        tot_nll += float(F.cross_entropy(logits, sh_y[c0:c1], reduction="sum").item())
        del logits
    return tot_nll, n_t


@torch.no_grad()
def eval_gemma4_chunked_ppl(model: nn.Module, batches: list[torch.Tensor],
                            device: str = "cuda", chunk_toks: int = 128, softcap: float = 30.0) -> float:
    was_train = model.training
    model.eval()
    tot_nll, tot_tok = 0.0, 0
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


@torch.no_grad()
def _student_only_topk(shared_lm_head: nn.Module, sh_2d: torch.Tensor,
                       softcap: float = 30.0, k: int = 5, tok_subtile: int = 4096) -> torch.Tensor:
    """Single-pass fat Tensor-Core top-`k` over the `262k` INT8 vocab for Student only (used when Teacher top-1 is cached!)."""
    sv = shared_lm_head.sv
    N = sh_2d.size(0)
    dev = sh_2d.device
    sh_bf = sh_2d.to(torch.bfloat16)
    s_vals = torch.full((N, k), -1.0e9, dtype=torch.float32, device=dev)
    s_idx = torch.zeros((N, k), dtype=torch.long, device=dev)
    step = 32768
    buf_all = sv._scratch.view(-1)[:step * sv.embedding_dim].view(step, sv.embedding_dim)
    inv_cap = 1.0 / softcap

    for v0 in range(0, sv.num_embeddings, step):
        v1 = min(sv.num_embeddings, v0 + step)
        n_v = v1 - v0
        w_sub = buf_all[:n_v]
        w_sub.copy_(sv.w_i8[v0:v1].to(torch.bfloat16))
        w_sub.mul_(sv.row_scale[v0:v1])
        for n0 in range(0, N, tok_subtile):
            n1 = min(N, n0 + tok_subtile)
            sl_tile = torch.tanh(torch.matmul(sh_bf[n0:n1], w_sub.t()).float().mul_(inv_cap)).mul_(softcap)
            sv_k, si_k = torch.topk(sl_tile, k=k, dim=-1)
            del sl_tile
            si_k.add_(v0)
            if v0 == 0:
                s_vals[n0:n1].copy_(sv_k)
                s_idx[n0:n1].copy_(si_k)
            else:
                cat_sv = torch.cat([s_vals[n0:n1], sv_k], dim=-1)
                cat_si = torch.cat([s_idx[n0:n1], si_k], dim=-1)
                top_sv, spos = torch.topk(cat_sv, k=k, dim=-1)
                s_vals[n0:n1].copy_(top_sv)
                s_idx[n0:n1].copy_(torch.gather(cat_si, dim=-1, index=spos))
    return s_idx


@torch.no_grad()
def eval_single_gpu_gemma4(student: nn.Module, teacher: nn.Module, engine: Gemma4NvidiaColabMonarchEngine,
                           engram: DeepSeekColabEngram, eng_buf_ref: list,
                           domain_batches: dict[str, list[torch.Tensor]],
                           ood_batches: list[torch.Tensor], device: str = "cuda",
                           chunk_toks: int = 128, softcap: float = 30.0,
                           teacher_top1_cache: dict | None = None) -> dict:
    """
    Concurrent-batched single-GPU 48-layer 10-domain + OOD WikiText-2 evaluation:
      - Runs full concurrent `[eval_batch_size, 1024]` batches (`6..8` sequences simultaneously!).
      - Caches static Teacher validation argmax IDs (`~240 KB` RAM) on the first evaluation so all subsequent
        evaluations skip the 48-layer Teacher forward completely (`>2x` faster periodic evals!).
    """
    set_gemma4_ckpt(student, False)
    student.eval()
    if engine.cache_all_48_layers:
        engine.populate_all_48_cached_layers()

    def _run_domain_forward(ids: torch.Tensor) -> torch.Tensor:
        if not engine.double_buffer_arena or (engine.cache_all_48_layers and engine._cache_48_valid):
            return run_gemma4_stage_forward(student, 0, 48, input_ids=ids, apply_final_norm=True)
        # Dual-stream ping-pong prefetch even during evaluation on A100-40GB / L4-24GB!
        tm = student.model
        h = tm.embed_tokens(ids)
        seq_len = h.size(1)
        pos_ids = torch.arange(seq_len, device=h.device).unsqueeze(0)
        ltypes = tm.config.layer_types
        pos_embs = {lt: tm.rotary_emb(h, pos_ids, lt) for lt in tm.unique_layer_types}
        engine.manual_layer_mode = True
        try:
            engine.prefetch_layer_async(0)
            engine.prefetch_layer_async(1)
            for l in range(48):
                engine.construct_single_layer(l)
                h = _unwrap_hid(tm.layers[l](h, shared_kv_states=None, position_embeddings=pos_embs[ltypes[l]],
                                             attention_mask=None, position_ids=pos_ids, past_key_values=None))
                engine.mark_layer_slot_consumed(l)
                engine.prefetch_layer_async(l + 2)
        finally:
            engine.manual_layer_mode = False
        return tm.norm(h)

    def _run_batches(tag_key: str, batches: list[torch.Tensor], check_agree: bool):
        tot_nll, tot_tok = 0.0, 0
        t1_hits, t5_hits, ag_tok = 0, 0, 0
        for b_idx, b_cpu in enumerate(batches):
            ids = b_cpu.to(device=device, dtype=torch.long)
            B_c, L_c = ids.shape
            N_c = B_c * L_c
            eng_buf_ref[0] = engram.fetch_batch_embeddings(ids, need_grad=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh_last = _run_domain_forward(ids)
                nll, nt = eval_hidden_last_chunked_nll(student.lm_head, sh_last, ids, chunk_toks=chunk_toks, softcap=softcap)
                tot_nll += nll
                tot_tok += nt
                if check_agree:
                    sf = sh_last.reshape(N_c, HIDDEN_DIM)
                    ckey = (tag_key, b_idx)
                    if teacher_top1_cache is not None and ckey in teacher_top1_cache:
                        t_arg = teacher_top1_cache[ckey].to(device)
                        s_top5 = _student_only_topk(student.lm_head, sf, softcap=softcap, k=5)
                    else:
                        th_last = run_gemma4_stage_forward(teacher, 0, 48, input_ids=ids, apply_final_norm=True)
                        tf = th_last.reshape(N_c, HIDDEN_DIM)
                        t_top5, s_top5, _ = student.lm_head.fused_top64_and_lse(tf, sf, softcap=softcap, k=5, tok_subtile=4096)
                        t_arg = t_top5[:, 0]
                        if teacher_top1_cache is not None:
                            teacher_top1_cache[ckey] = t_arg.detach().cpu()
                        del th_last, t_top5
                    t1_hits += int((s_top5[:, 0] == t_arg).sum().item())
                    t5_hits += int((s_top5 == t_arg.unsqueeze(-1)).any(dim=-1).sum().item())
                    ag_tok += N_c
                    del t_arg, s_top5
            eng_buf_ref[0] = None
            del sh_last
        return math.exp(min(tot_nll / max(1, tot_tok), 25.0)), t1_hits, t5_hits, ag_tok

    dom_ppls = {}
    t1_tot, t5_tot, ag_tot = 0, 0, 0
    for d_idx, (dname, dbatches) in enumerate(domain_batches.items()):
        ppl, h1, h5, nt = _run_batches(dname, dbatches, check_agree=(d_idx < 5))
        dom_ppls[dname] = round(ppl, 2)
        t1_tot += h1
        t5_tot += h5
        ag_tot += nt

    ood_ppl, _, _, _ = _run_batches("__ood_wt2__", ood_batches, check_agree=False)
    set_gemma4_ckpt(student, True)
    student.train()
    gc.collect()
    torch.cuda.empty_cache()

    gm = round(math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / max(1, len(dom_ppls))), 2)
    return {
        "geom_mean_10domain_ppl": gm,
        "domain_ppls": dom_ppls,
        "wikitext2_ood_ppl": round(ood_ppl, 2),
        "teacher_top1_pct": round(100.0 * t1_tot / max(1, ag_tot), 2),
        "teacher_top5_pct": round(100.0 * t5_tot / max(1, ag_tot), 2),
        "agreement_tokens": ag_tot,
    }


class _CandidateLogitsFn(torch.autograd.Function):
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
        sub_tok = 4096 if N_tot >= 4096 else 2048
        t_topi, s_topi, s_lse_t1 = shared_lm_head.fused_top64_and_lse(
            th_flat, sh_flat.detach(), softcap=softcap, k=64, tok_subtile=sub_tok,
        )
        is_dup = (s_topi.unsqueeze(-1) == t_topi.unsqueeze(-2)).any(dim=-1)
        full_dup_mask = torch.cat([torch.zeros_like(is_dup), is_dup], dim=-1)
        cand_idx = torch.cat([t_topi, s_topi], dim=-1)

    eff_chunk = max(chunk_toks, 1024) if N_tot >= 4096 else chunk_toks
    loss_parts, fkl_parts, rjsd_parts, halluc_masses = [], [], [], []
    for c0 in range(0, N_tot, eff_chunk):
        c1 = min(N_tot, c0 + eff_chunk)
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


def compute_anchor_loss_and_grad(s_h_det: torch.Tensor, t_h_det: torch.Tensor,
                                 grad_scale: float) -> tuple[float, float, torch.Tensor]:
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
        (raw_l * grad_scale).backward()
    return float(raw_l.detach().item()), round(float(cos_val.detach().item()), 4), sh_leaf.grad.detach().to(s_h_det.dtype)


def capture_teacher_48_wave_cat(teacher: nn.Module, cat_ids: torch.Tensor,
                                anchors: tuple[int, ...] = QUARTILE_ANCHORS_48) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """
    Executes ONE single massive concurrent `[B_wave, L]` Teacher forward across all 48 layers (`4,096..32,768` concurrent
    tokens in 1 Tensor-Core + FlashAttention-2 sweep!). Returns `(th_wave [B_wave, L, H], t_quarts {a: [B_wave, L, H]})`.
    """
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
            th_cat = run_gemma4_stage_forward(teacher, 0, 48, input_ids=cat_ids, apply_final_norm=True).detach()
    finally:
        for h in hooks:
            h.remove()
    return th_cat, t_quarts


def capture_teacher_48_wave(teacher: nn.Module, ids_list: list[torch.Tensor],
                            anchors: tuple[int, ...] = QUARTILE_ANCHORS_48) -> tuple[list[torch.Tensor], list[dict]]:
    K = len(ids_list)
    cat_ids = ids_list[0] if K == 1 else torch.cat(ids_list, dim=0)
    th_cat, t_quarts = capture_teacher_48_wave_cat(teacher, cat_ids, anchors=anchors)
    if K == 1:
        return [th_cat], [t_quarts]
    th_list = [c.contiguous() for c in th_cat.chunk(K, dim=0)]
    del th_cat
    tq_list = [{} for _ in range(K)]
    for a in anchors:
        ach = t_quarts[a].chunk(K, dim=0)
        for m in range(K):
            tq_list[m][a] = ach[m]
    del t_quarts
    return th_list, tq_list


def merge_engram_micro_grads(engram: DeepSeekColabEngram, ga_list: list[tuple[torch.Tensor, torch.Tensor]]):
    dev = engram.table_device
    if not ga_list:
        engram._merged_ga_override = (
            torch.zeros((0,), dtype=torch.int64, device=dev),
            torch.zeros((0, engram.dim), dtype=torch.float32, device=dev),
        )
        return
    if len(ga_list) == 1:
        engram._merged_ga_override = ga_list[0]
        return
    cat_u = torch.cat([u.to(dev) for u, _ in ga_list], dim=0)
    cat_g = torch.cat([g.to(dev) for _, g in ga_list], dim=0)
    mu, inv_m = torch.unique(cat_u, sorted=True, return_inverse=True)
    mg = torch.zeros((mu.numel(), engram.dim), dtype=torch.float32, device=dev)
    mg.index_add_(0, inv_m, cat_g)
    engram._merged_ga_override = (mu, mg)


def execute_single_gpu_48layer_step(ga: int, wave_k: int,
                                    teacher: nn.Module | None,
                                    student: nn.Module,
                                    engine: Gemma4NvidiaColabMonarchEngine,
                                    engram: DeepSeekColabEngram,
                                    norm_inj_params: list[nn.Parameter],
                                    norm_opt: torch.optim.Optimizer,
                                    eng_buf_ref: list,
                                    batch_provider_fn,
                                    w_rev: float = 0.10,
                                    qat_on: bool = False,
                                    hid_weight: float = 2.0,
                                    bwd_chunk_seqs: int = 0,
                                    precomputed_teacher_fn=None) -> dict:
    """
    Maximum-Concurrency Single-GPU NVIDIA (`G4 96GB Blackwell` / `A100 40GB & 80GB` / `L4 24GB`) 48-Layer Wave Step:
      1. Concurrent Teacher Wave Forward: ONE single `[B_wave, L]` call (`4,096..32,768` concurrent tokens; `0` INT4
         unpacks when `cache_teacher_bf16=True` on `G4 96GB` & `A100 80GB`!).
      2. Concurrent Student Wave Forward: ONE single `[B_wave, L, 3840]` call per layer (zero inner microbatch loop!),
         overlapping Layer `l + 2` Monarch construction concurrently on `engine.construct_stream` (`double_buffer_arena`)!
      3. Single-Pass Wave `262k` Union-KL: Dequantizes the `262,144` vocab **ONCE** across all `B_wave * L` tokens!
      4. Concurrent Student Wave Backward: Reuses **both `L47` and `L46` at `0.00 ms`** on turnaround, overlaps Layer `l - 2`
         Monarch construction on `construct_stream`, and runs fat `bwd_chunk_seqs` concurrent backward GEMMs/FlashAttn!
      5. On-GPU Global L2-Clipped AdamW (`gpu_fp32` / async 3-stream `gpu_hybrid_fp32`) + Sparse Engram AdamW!
    """
    t_step0 = time.perf_counter()
    norm_opt.zero_grad(set_to_none=True)
    engine.zero_grad_gpu()
    engine.set_qat_b4(qat_on)
    engram.qat_b4_active = qat_on

    if engine.cache_all_48_layers:
        engine.populate_all_48_cached_layers()

    eff_wk = max(1, min(int(wave_k), int(ga)))
    waves = [list(range(m0, min(ga, m0 + eff_wk))) for m0 in range(0, ga, eff_wk)]
    anchors = QUARTILE_ANCHORS_48

    kl_acc, fkl_acc, rjsd_acc, hid_mean_acc, hal_acc = 0.0, 0.0, 0.0, 0.0, 0.0
    tfwd_ms, sfwd_ms, kl_ms, sbwd_ms, qwait_ms = 0.0, 0.0, 0.0, 0.0, 0.0
    qcos_last = {}
    engram_ga_list = []
    last_ids = None
    tm = student.model
    layer_types = tm.config.layer_types

    for m_list in waves:
        K = len(m_list)
        wave_frac = float(K) / float(ga)
        anchor_grad_scale = float(hid_weight) * wave_frac / float(len(anchors))
        anchor_mean_scale = wave_frac / float(len(anchors))

        ids_list = []
        for m_idx in m_list:
            ids_m, qw = batch_provider_fn(m_idx)
            ids_list.append(ids_m)
            last_ids = ids_m
            qwait_ms += qw
        cat_ids = ids_list[0] if K == 1 else torch.cat(ids_list, dim=0)
        del ids_list
        B_wave, seq_len = cat_ids.shape

        # 1. Single Concurrent `[B_wave, L]` 48-Layer Teacher Wave Forward
        t0 = time.perf_counter()
        if precomputed_teacher_fn is not None:
            th_l, tq_l = precomputed_teacher_fn(m_list)
            th_wave = th_l[0] if K == 1 else torch.cat(th_l, dim=0)
            t_q_wave = {a: (tq_l[0][a] if K == 1 else torch.cat([tq_l[j][a] for j in range(K)], dim=0)) for a in anchors}
            del th_l, tq_l
        else:
            assert teacher is not None
            th_wave, t_q_wave = capture_teacher_48_wave_cat(teacher, cat_ids, anchors=anchors)
        torch.cuda.synchronize()
        tfwd_ms += (time.perf_counter() - t0) * 1000.0

        # 2. Single Concurrent `[B_wave, L, 3840]` 48-Layer Student Wave Forward + Dual-Stream Ping-Pong Prefetch!
        t1 = time.perf_counter()
        e_wave = engram.fetch_batch_embeddings(cat_ids, need_grad=True)
        e_ctx = engram._active_ctx
        engram._active_ctx = None

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_wave = tm.embed_tokens(cat_ids).detach().to(torch.bfloat16)
            position_ids = torch.arange(seq_len, device=h_wave.device).unsqueeze(0)
            pos_embs = {lt: tm.rotary_emb(h_wave, position_ids, lt) for lt in tm.unique_layer_types}

        del cat_ids
        h_saved: list[torch.Tensor | None] = [None] * 48
        q_grads: dict[int, torch.Tensor | None] = {a: None for a in anchors}

        engine.manual_layer_mode = True
        try:
            engine.prefetch_layer_async(0)
            engine.prefetch_layer_async(1)
            for l in range(48):
                engine.construct_single_layer(l)
                pe = pos_embs[layer_types[l]]
                lyr = tm.layers[l]
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h_saved[l] = h_wave
                    eng_buf_ref[0] = e_wave
                    out_w = _unwrap_hid(
                        lyr(
                            h_wave,
                            shared_kv_states=None,
                            position_embeddings=pe,
                            attention_mask=None,
                            position_ids=position_ids,
                            past_key_values=None,
                        )
                    )
                    h_wave = out_w.detach().to(torch.bfloat16)
                # Note: For `l = 46` and `l = 47`, `l + 2 >= 48` is a no-op so BOTH `L46` (slot 0) and `L47` (slot 1)
                # stay resident in `W_arena_pair` for `0.00 ms` dual-turnaround reuse at the start of Backward!
                engine.mark_layer_slot_consumed(l)
                engine.prefetch_layer_async(l + 2)

                if l in anchors:
                    raw_a, cos_a, g_a = compute_anchor_loss_and_grad(h_wave, t_q_wave[l], grad_scale=anchor_grad_scale)
                    q_grads[l] = g_a
                    t_q_wave[l] = None
                    hid_mean_acc += raw_a * anchor_mean_scale
                    qcos_last[f"L{l}"] = cos_a
        finally:
            engine.manual_layer_mode = False
            eng_buf_ref[0] = None

        torch.cuda.synchronize()
        sfwd_ms += (time.perf_counter() - t1) * 1000.0

        # 3. Single-Pass Wave Softcap-30 `262k` Union-KL (Dequantizes 262k Vocab ONCE across all `B_wave * L` tokens!)
        t_kl0 = time.perf_counter()
        with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h48_leaf = h_wave.detach().requires_grad_(True)
            sh_last_wave = student.model.norm(h48_leaf)
            kl_l, fkl_v, rjsd_v, hal_v = compute_gemma4_hybrid_union_kl_loss(
                sh_last_wave, th_wave, student.lm_head, w_rev=w_rev, temp=2.0,
            )
            (kl_l * wave_frac).backward()
        grad_h_wave = h48_leaf.grad.detach().to(torch.bfloat16)
        kl_acc += float(kl_l.detach().item()) * wave_frac
        fkl_acc += fkl_v * wave_frac
        rjsd_acc += rjsd_v * wave_frac
        hal_acc += hal_v * wave_frac
        del h48_leaf, sh_last_wave, kl_l, h_wave, th_wave, t_q_wave
        torch.cuda.synchronize()
        kl_ms += (time.perf_counter() - t_kl0) * 1000.0

        # 4. Concurrent `bwd_chunk_seqs` 48-Layer Wave Backward + Dual-Stream Ping-Pong Prefetch!
        tb0 = time.perf_counter()
        eff_bwd_seqs = B_wave if (bwd_chunk_seqs <= 0 or bwd_chunk_seqs >= B_wave) else int(bwd_chunk_seqs)
        engine.manual_layer_mode = True
        try:
            for l in range(47, -1, -1):
                if engine.active_arena_layer != l:
                    engine.construct_single_layer(l)
                pe = pos_embs[layer_types[l]]
                lyr = tm.layers[l]

                if l in q_grads and q_grads[l] is not None:
                    grad_h_wave.add_(q_grads[l])
                    q_grads[l] = None

                h_layer_all = h_saved[l]
                h_saved[l] = None
                assert h_layer_all is not None

                if eff_bwd_seqs >= B_wave:
                    engine.g_arena_accum = False
                    h_in = h_layer_all.detach().requires_grad_(True)
                    del h_layer_all
                    eng_buf_ref[0] = e_wave
                    with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out_b = _unwrap_hid(
                            lyr(
                                h_in,
                                shared_kv_states=None,
                                position_embeddings=pe,
                                attention_mask=None,
                                position_ids=position_ids,
                                past_key_values=None,
                            )
                        )
                    torch.autograd.backward(out_b, grad_h_wave.to(out_b.dtype))
                    grad_h_wave = h_in.grad.detach().to(torch.bfloat16)
                    del out_b, h_in
                else:
                    next_grad_chunks = []
                    for c_idx, s0 in enumerate(range(0, B_wave, eff_bwd_seqs)):
                        s1 = min(B_wave, s0 + eff_bwd_seqs)
                        engine.g_arena_accum = (c_idx > 0)
                        h_in = h_layer_all[s0:s1].detach().requires_grad_(True)
                        eng_buf_ref[0] = e_wave[s0:s1]
                        with torch.enable_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out_c = _unwrap_hid(
                                lyr(
                                    h_in,
                                    shared_kv_states=None,
                                    position_embeddings=pe,
                                    attention_mask=None,
                                    position_ids=position_ids,
                                    past_key_values=None,
                                )
                            )
                        torch.autograd.backward(out_c, grad_h_wave[s0:s1].to(out_c.dtype))
                        next_grad_chunks.append(h_in.grad.detach().to(torch.bfloat16))
                        del out_c, h_in
                    del h_layer_all, grad_h_wave
                    grad_h_wave = torch.cat(next_grad_chunks, dim=0)
                    del next_grad_chunks

                engine.g_arena_accum = False
                engine.finish_single_layer_backward(l, None)
                engine.mark_layer_slot_consumed(l)
                engine.prefetch_layer_async(l - 2)
        finally:
            engine.manual_layer_mode = False
            engine.g_arena_accum = False
            eng_buf_ref[0] = None

        if e_ctx is not None:
            engram._active_ctx = e_ctx
            eg = engram.collect_active_unique_grad()
            engram._active_ctx = None
            if eg is not None:
                engram_ga_list.append((e_ctx[0], eg))
        del grad_h_wave, h_saved, q_grads, e_wave, e_ctx
        torch.cuda.synchronize()
        sbwd_ms += (time.perf_counter() - tb0) * 1000.0

    # 5. Global L2 Gradient Clipping + On-GPU AdamW + Norms/PLE AdamW + Sparse Engram AdamW
    engine.step_adamw(max_grad_norm=1.0)
    torch.nn.utils.clip_grad_norm_(norm_inj_params, max_norm=1.0)
    norm_opt.step()
    norm_opt.zero_grad(set_to_none=True)

    merge_engram_micro_grads(engram, engram_ga_list)
    engram.step_sparse_adamw()

    v_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    v_res = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 3)
    wall_ms = (time.perf_counter() - t_step0) * 1000.0
    tot_loss = kl_acc + float(hid_weight) * hid_mean_acc

    return {
        "tot_loss": round(tot_loss, 4),
        "union_fkl": round(fkl_acc, 4),
        "union_rjsd": round(rjsd_acc, 4),
        "hid_align": round(hid_mean_acc, 4),
        "halluc_pct": round(hal_acc, 2),
        "quartile_cosines": {f"L{a}": qcos_last.get(f"L{a}", 0.0) for a in anchors},
        "grad_norm_odm": engine.last_step_timings_ms["grad_norm"],
        "tfwd_ms": round(tfwd_ms, 1),
        "sfwd_ms": round(sfwd_ms, 1),
        "kl_ms": round(kl_ms, 1),
        "sbwd_ms": round(sbwd_ms, 1),
        "qwait_ms": round(qwait_ms, 3),
        "opt_gpu_ms": engine.last_step_timings_ms["opt_gpu_ms"],
        "dma_ms": engine.last_step_timings_ms["dma_ms"],
        "step_wall_ms": round(wall_ms, 1),
        "vram_alloc_gib": v_alloc,
        "vram_res_gib": v_res,
        "last_ids": last_ids,
    }


# ============================================================
# 3. Mode A: `--mode prep_data`
# ============================================================
def run_prep_data(args):
    hf_tok = get_hf_token_colab()
    cache_dir = Path(args.cache_dir)
    snap_dir = resolve_gemma4_snapshot(hf_token=hf_tok)
    print(f"[Model Snapshot Ready] {snap_dir}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True)
    _, cstats = build_or_load_gemma4_canonical_map(tokenizer, cache_dir)
    print(f"[Canonical Map Ready] {cstats['orig_vocab_size']:,d} -> {cstats['canonical_vocab_size']:,d} "
          f"(-{cstats['compression_reduction_pct']}% collision reduction)", flush=True)
    build_or_load_gemma4_12domain_corpus(cache_dir, tokenizer, hf_tok=hf_tok, corpus_scale=args.corpus_scale)


# ============================================================
# 4. Mode B: `--mode smoke_audit` (Full Single-GPU 7-Invariant + `1.31B` No-Corruption Audit!)
# ============================================================
def run_colab_7invariant_smoke_audit(args):
    t_all = time.perf_counter()
    device = "cuda"
    ram_cap_info = apply_host_ram_hard_cap(args.ram_cap_gb)
    hw_info = configure_nvidia_cuda_fast_backends(0)
    print(f"=== [Host RAM Hard Cap] {ram_cap_info} ===", flush=True)
    if args.vram_cap_gb > 0:
        tot_gb = hw_info["total_vram_gib"]
        if args.vram_cap_gb < tot_gb:
            torch.cuda.set_per_process_memory_fraction(min(0.96, args.vram_cap_gb / tot_gb))

    hf_tok = get_hf_token_colab()
    cache_dir = Path(args.cache_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    snap_dir = resolve_gemma4_snapshot(hf_token=hf_tok)
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True)
    canon_map, canon_stats = build_or_load_gemma4_canonical_map(tokenizer, cache_dir)
    train_flat, _, wt2_val, corpus_stats = build_or_load_gemma4_12domain_corpus(
        cache_dir, tokenizer, hf_tok=hf_tok, corpus_scale=args.corpus_scale,
    )

    print(f"=== [NVIDIA / CUDA Environment] {hw_info['gpu_name']} ({hw_info['total_vram_gib']} GiB, {hw_info['compute_capability']}) | "
          f"Tier={hw_info['detected_tier']} | TritonCompile={hw_info['triton_compile_enabled']} | FlashSDP={hw_info['flash_sdp_enabled']} ===", flush=True)

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": hw_info,
        "canonical_map": canon_stats,
        "corpus_summary": {
            "total_train_tokens": corpus_stats["total_train_tokens"],
            "total_val_tokens": corpus_stats["total_val_tokens"],
            "num_sources": corpus_stats["num_train_sources"],
        },
    }

    print("\n=== [INVARIANT 1 & 4] Frozen QAT INT4 Gemma-4-12B Teacher Coherence, Softcap-30 & Stage-Split Parity ===", flush=True)
    teacher, snap_dir, t_info = load_gemma4_12b_qat_teacher_nvidia(snap_dir, device=device, hf_token=hf_tok)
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

        t_s0 = run_gemma4_stage_forward(teacher, 0, 24, input_ids=small_ids, apply_final_norm=False)
        t_s1 = run_gemma4_stage_forward(teacher, 24, 48, hidden_in=t_s0, apply_final_norm=True)
        stage_split_err = float((th_sm.float() - t_s1.float()).abs().max().item())
    print(f"  Softcap-30 exactness: cos={softcap_cos:.7f} max_err={softcap_err:.6f} | 2-Stage split diff = {stage_split_err:.8f}", flush=True)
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

    # Prepare 5-step Invariant-7 batches; on >= 20 GiB GPUs (L4 24GB, A100 40/80GB), keep Teacher 100% co-resident!
    # On <= 16 GiB GPUs (e.g. T4 or local 16 GB WDDM test), pre-capture the 10 microbatch Teacher targets on CPU
    # before releasing Teacher's 5.8 GiB layers so the 16 GiB card still audits all 48 Student layers + 1.31B numbers!
    co_resident_teacher = (hw_info["total_vram_gib"] >= 20.0) and (args.vram_cap_gb <= 0 or args.vram_cap_gb >= 20.0)
    ga_smoke = 2
    smoke_seq_len = 512 if not co_resident_teacher else 1024
    smoke7_batches = pack_bos_aligned_eval_batches(train_flat[:2_097_152], seq_len=smoke_seq_len, batch_size=1, max_seqs=12)
    assert len(smoke7_batches) >= 5 * ga_smoke

    ple_cfg = get_gemma4_student_preset(args.student_preset)
    if args.engram_slots_per_head > 0:
        ple_cfg["engram_slots_per_head"] = int(args.engram_slots_per_head)
    if args.engram_head_dim > 0:
        ple_cfg["engram_head_dim"] = int(args.engram_head_dim)
    specs = make_gemma4_12b_v9_1_specs(use_mlp_fact_lora=True, preset=args.student_preset)
    tot_odm_elems = sum(compute_gemma4_odm_total_elems(specs))

    eng_ref, s_out_ref, eng_buf_ref = [None], [None], [None]
    student = build_gemma4_colab_student(
        teacher, snap_dir, eng_ref, s_out_ref, eng_buf_ref,
        device=device, ple_cfg=ple_cfg,
    )

    precomp_th = None
    if not co_resident_teacher:
        precomp_th = []
        for b_cpu in smoke7_batches[:5 * ga_smoke]:
            th_l, tq_l = capture_teacher_48_wave(teacher, [b_cpu.to(device)], anchors=QUARTILE_ANCHORS_48)
            precomp_th.append((th_l[0].cpu(), {a: tq_l[0][a].cpu() for a in QUARTILE_ANCHORS_48}))
        # Offload Teacher's 5.8 GiB packed INT4 buffers to CPU RAM BEFORE allocating `2.51B` `large` Student slabs on <= 16 GiB GPUs!
        offload_teacher_packed_layers_to_cpu_(teacher)
        s1b_name = f"gemma4_12b_stage1b_st{args.stage1b_steps}_n{tot_odm_elems}.pt"
        s1b_fast = cache_dir / s1b_name
        alt_s1b = Path(__file__).parent.parent / "cache" / s1b_name
        if not s1b_fast.exists() and not alt_s1b.exists():
            tmp_eng = Gemma4NvidiaColabMonarchEngine(specs, teacher=teacher, opt_backend="cpu_fp32", cache_dir=cache_dir)
            tmp_eng.run_stage1b_spectral_warmstart(teacher, [], steps=args.stage1b_steps)
            del tmp_eng
        for l in range(48):
            tl = teacher.model.layers[l]
            if hasattr(tl, "self_attn"):
                tl.self_attn.forward = None
            if hasattr(tl, "mlp"):
                tl.mlp.forward = None
            teacher.model.layers[l] = nn.Identity()
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n=== [INVARIANT 2] Building NVIDIA Colab ODM V9.1 Engine (`preset={args.student_preset}`, `{tot_odm_elems:,d}` floats), Capturing 96 CUDA Graphs & Auditing All 328 Matrices ===", flush=True)
    vram_auto = select_vram_aware_colab_config(
        hw_info["total_vram_gib"], specs, ple_cfg=ple_cfg,
        opt_backend=args.opt_backend, engram_device=args.engram_device,
        cache_all_48_layers=(None if args.cache_48_layers < 0 else bool(args.cache_48_layers)),
    )
    eff_opt = vram_auto["opt_backend"] if co_resident_teacher or args.opt_backend != "auto" else "cpu_fp32"
    engine = Gemma4NvidiaColabMonarchEngine(
        specs, teacher=teacher, max_tokens=(4096 if co_resident_teacher else 1024), device=device, dtype=torch.bfloat16,
        lr_book=args.lr_book, lr_lens=args.lr_lens, opt_backend=eff_opt,
        cache_all_48_layers=(vram_auto["cache_all_48_layers"] if co_resident_teacher else False),
        cache_dir=cache_dir,
    )
    eng_ref[0] = engine
    if co_resident_teacher:
        s1b_stats = engine.run_stage1b_spectral_warmstart(teacher, smoke7_batches[:2], steps=args.stage1b_steps)
    else:
        s1b_stats = engine.run_stage1b_spectral_warmstart(teacher, [], steps=args.stage1b_steps)

    # Verify 0-VRAM CPU Engram invariant first, then switch to recommended Engram device (`cuda` on G4/A100-80GB, `cpu` on L4/16GB)
    vram_before_eng = torch.cuda.memory_allocated()
    engram_cpu_test = DeepSeekColabEngram(
        canon_map, slots_per_head=ple_cfg["engram_slots_per_head"], head_dim=ple_cfg["engram_head_dim"], table_device="cpu",
    )
    engram_cpu_perm_vram_bytes = torch.cuda.memory_allocated() - vram_before_eng
    assert engram_cpu_perm_vram_bytes == 0
    eff_eng_dev = vram_auto["engram_device"] if args.engram_device == "auto" else args.engram_device
    if not co_resident_teacher:
        eff_eng_dev = "cpu"
    engram = engram_cpu_test if eff_eng_dev == "cpu" else DeepSeekColabEngram(
        canon_map, slots_per_head=ple_cfg["engram_slots_per_head"], head_dim=ple_cfg["engram_head_dim"], table_device=eff_eng_dev,
    )
    prehook_handle = attach_deepseek_engram_prehook(student, engram, eng_buf_ref)

    cuda_graph_info = engine.capture_cuda_graphs(range(48))
    print(f"  Captured 48-layer NVIDIA CUDA Graphs (`CUDAGraph`): {cuda_graph_info} | OptBackend={engine.opt_backend}", flush=True)

    checked_matrices, max_recon_err = 0, 0.0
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
                for mi in range(M):
                    Lr_mi = torch.roll(L0[mi], shifts=(m["shift_r"], m["shift_c"]), dims=(0, 1))
                    A_m = eye_b + gv["A"][li_loc, mi]
                    Bt_m = (eye_b + gv["B"][li_loc, mi]).transpose(-1, -2).contiguous()
                    C_m = gv["C"][li_loc, mi]
                    Dt_m = gv["D"][li_loc, mi].transpose(-1, -2).contiguous()
                    t1 = torch.bmm(A_m, L0[mi].view(nbo, b, idim)).reshape(od, idim)
                    w1 = torch.bmm(t1.view(od, nbi, b).transpose(0, 1), Bt_m).transpose(0, 1).reshape(od, idim)
                    del t1
                    t2 = torch.bmm(C_m, Lr_mi.view(nbo, b, idim)).reshape(od, idim)
                    del Lr_mi
                    w2 = torch.bmm(t2.view(od, nbi, b).transpose(0, 1), Dt_m).transpose(0, 1).reshape(od, idim)
                    del t2
                    w_ref = w1 + w2
                    del w1, w2
                    if m["fact_rank"] > 0:
                        w_ref = w_ref + (gv["U"][li_loc, mi] @ gv["V"][li_loc, mi])
                    r0 = m["c0"] + mi * od
                    w_got = engine.get_w_slice(m["slab"], r0, r0 + od, idim, layer_idx=l)
                    w_ref.sub_(w_got).abs_()
                    max_recon_err = max(max_recon_err, float(w_ref.max().item()))
                    del w_ref
                    checked_matrices += 1
    torch.cuda.empty_cache()
    print(f"  Verified {checked_matrices}/328 CUDA-Graphed reconstructed matrices across all 48 layers: max_err = {max_recon_err:.8f}", flush=True)
    assert checked_matrices == 328 and max_recon_err <= 2.5e-3
    report["inv2_328_matrix_recon"] = {
        "pass": True,
        "cuda_graphs": cuda_graph_info,
        "matrices_verified": checked_matrices,
        "max_abs_err": max_recon_err,
        "engram_cpu_permanent_vram_bytes": engram_cpu_perm_vram_bytes,
    }

    print("\n=== [INVARIANT 3] On-GPU `gpu_grad_slab` Analytic Backward vs Pure FP32 Autograd & CUDAGraph==Eager Parity ===", flush=True)
    saved_master = engine.materialize_master_fp32_on_cpu().clone()
    g_rng = torch.Generator().manual_seed(999)
    for m in engine.buckets_meta:
        cmv = m["cpu_master_views"]
        cmv["A"].normal_(0.0, 0.02, generator=g_rng)
        cmv["B"].normal_(0.0, 0.02, generator=g_rng)
    engine.sync_cpu_master_to_active_backend()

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
        cos_cpu = kw_p["position_embeddings"][0].detach().cpu().float()
        sin_cpu = kw_p["position_embeddings"][1].detach().cpu().float()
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
    cuda_graph_vs_eager_diff = float((g_eag_ref.float() - engine.gpu_grad_slab.cpu().float()).abs().max().item())
    del g_arena_bak, g_eag_ref

    print(f"  Verified {len(grad_cosines)} analytic-vs-FP32-autograd cosines: min_cos = {min_g_cos:.6f} | CUDAGraph-vs-Eager diff = {cuda_graph_vs_eager_diff:.8f}", flush=True)
    assert min_g_cos >= 0.9985 and cuda_graph_vs_eager_diff == 0.0
    engine.zero_grad_gpu()
    engine.cpu_master_fp32.copy_(saved_master)
    engine.sync_cpu_master_to_active_backend()
    del saved_master

    report["inv3_analytic_vs_autograd_grads"] = {
        "pass": True,
        "min_cosine": min_g_cos,
        "cuda_graph_vs_eager_bwd_diff": cuda_graph_vs_eager_diff,
        "engram_grad_norm": round(float(rolling_engram_g.norm().item()), 6),
        "all_cosines": grad_cosines,
    }

    print("\n=== [INVARIANT 5 & 6] Bit-Pack Group-64 INT4 Round-Trip (`620.42 MB` Brain = `33.51x` Smaller!) ===", flush=True)
    tmp_ckpt = save_dir / "smoke_test" / "packed_qat_b4_l4_gemma4_12b_v9_1.pt"
    pack_stats = export_bitpacked_gemma4_v9_1_b4_l4(tmp_ckpt, engine, student, engram, meta={"smoke_colab": True})
    print(f"  Exported Bit-Packed INT4 Brain: {pack_stats}", flush=True)
    engine.set_qat_b4(True)
    engine.construct_single_layer(5)
    w_qat_ref = engine.get_w_slice("gu", 0, 30720, 3840, layer_idx=5).detach().cpu().clone()
    engine.qat_b4_active = False
    load_bitpacked_gemma4_v9_1_b4_l4(tmp_ckpt, engine, student, engram)
    engine.construct_single_layer(5)
    w_unpacked = engine.get_w_slice("gu", 0, 30720, 3840, layer_idx=5).detach().cpu().clone()
    roundtrip_err = float((w_qat_ref.float() - w_unpacked.float()).abs().max().item())
    print(f"  Group-64 INT4 QAT -> Disk `.pt` -> Unpack Round-Trip Slab Error = {roundtrip_err:.8f}", flush=True)
    assert roundtrip_err == 0.0
    del w_qat_ref, w_unpacked
    report["inv5_6_bitpack_b4_l4"] = {"pass": True, "pack_stats": pack_stats, "roundtrip_slab_err": roundtrip_err}

    # Remove `student.model` prehook before Wave-`K` manual-layer training!
    prehook_handle.remove()

    print("\n=== [INVARIANT 7] Live Single-GPU 48-Layer Wave-K 5-Step Smoke + QAT + `1.31B` Internal Scan ===", flush=True)
    norm_inj_params = [p for p in student.parameters() if p.requires_grad]
    norm_opt = (
        torch.optim.AdamW(norm_inj_params, lr=args.lr_lens, weight_decay=0.0, fused=True)
        if hw_info["total_vram_gib"] >= 20.0
        else CpuBackedParamOptimizer(norm_inj_params, lr=args.lr_lens, weight_decay=0.0)
    )
    student.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    step_logs = []
    last_res = None
    for st in range(1, 6):
        qat_on = (st >= 4)
        base_m = (st - 1) * ga_smoke
        pre_fn = None
        if precomp_th is not None:
            def _make_pre(bm=base_m):
                def _fn(m_list):
                    th_o, tq_o = [], []
                    for m_i in m_list:
                        th_c, tq_c = precomp_th[bm + m_i]
                        th_o.append(th_c.to(device))
                        tq_o.append({a: tq_c[a].to(device) for a in QUARTILE_ANCHORS_48})
                    return th_o, tq_o
                return _fn
            pre_fn = _make_pre()

        last_res = execute_single_gpu_48layer_step(
            ga=ga_smoke, wave_k=(2 if co_resident_teacher else 1),
            teacher=(teacher if co_resident_teacher else None),
            student=student, engine=engine, engram=engram,
            norm_inj_params=norm_inj_params, norm_opt=norm_opt, eng_buf_ref=eng_buf_ref,
            batch_provider_fn=(lambda m_i, bm=base_m: (smoke7_batches[bm + m_i].to(device), 0.0)),
            w_rev=0.10, qat_on=qat_on, precomputed_teacher_fn=pre_fn,
        )
        ram_info = get_host_ram_stats_gib()
        tok_s = (ga_smoke * smoke_seq_len) / max(last_res["step_wall_ms"] / 1000.0, 1e-5)
        rec = {k: v for k, v in last_res.items() if k != "last_ids"}
        rec["step"] = st
        rec["qat_b4_active"] = qat_on
        rec["tok_s_1gpu"] = round(tok_s, 1)
        rec["host_ram"] = ram_info
        step_logs.append(rec)
        print(
            f"  [Colab 1-GPU Smoke Step {st}/5 | {tok_s:5.0f} tok/s | QAT={int(qat_on)}] "
            f"loss={last_res['tot_loss']:.3f} (FKL={last_res['union_fkl']:.3f} Hid={last_res['hid_align']:.3f} Hal={last_res['halluc_pct']:.1f}%) | "
            f"qCos={last_res['quartile_cosines']} | gN={last_res['grad_norm_odm']:.3f} | "
            f"wall={last_res['step_wall_ms']:.0f}ms (Tf={last_res['tfwd_ms']:.0f} Sf={last_res['sfwd_ms']:.0f} "
            f"KL={last_res['kl_ms']:.0f} Sb={last_res['sbwd_ms']:.0f} Opt={last_res['opt_gpu_ms']:.0f} DMA={last_res['dma_ms']:.0f}ms) | "
            f"VRAM={last_res['vram_alloc_gib']:.2f}/{last_res['vram_res_gib']:.2f} GiB | RAM={ram_info['proc_rss_gib']:.1f} GiB",
            flush=True,
        )

    inner_telem = collect_gemma4_internal_numerical_telemetry(engine, student, engram, sample_ids_gpu=last_res["last_ids"])
    print(f"  [Unified 1.31B Scan] scanned={inner_telem['total_numbers_scanned']:,d} | NaN={inner_telem['nan_tensors']} | "
          f"Inf={inner_telem['inf_tensors']} | zero_std={inner_telem['zero_std_tensors']} | corrupted={inner_telem['corrupted']}", flush=True)
    assert not inner_telem["corrupted"] and inner_telem["zero_std_tensors"] == 0

    report["inv7_single_gpu_48layer_5step_smoke"] = {
        "pass": True,
        "co_resident_teacher_48layers": co_resident_teacher,
        "opt_backend": engine.opt_backend,
        "engram_device": str(engram.table_device),
        "stage1b": s1b_stats,
        "smoke_steps": step_logs,
        "internal_numerical_telemetry": inner_telem,
        "total_audit_sec": round(time.perf_counter() - t_all, 2),
    }
    out_json = save_dir / "colab_gemma4_12b_smoke_audit.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL 7 INVARIANTS PASSED (SINGLE-GPU NVIDIA COLAB) in {report['inv7_single_gpu_48layer_5step_smoke']['total_audit_sec']}s -> {out_json} ===", flush=True)


# ============================================================
# 5. Mode C: `--mode auto_tune` (Live NVIDIA `A100` / `L4` Throughput & VRAM Profiler)
# ============================================================
def run_colab_auto_tune(args):
    device = "cuda"
    ram_cap_info = apply_host_ram_hard_cap(args.ram_cap_gb)
    hw_info = configure_nvidia_cuda_fast_backends(0)
    print(f"=== [Host RAM Hard Cap] {ram_cap_info} ===", flush=True)
    rec_prof = hw_info["recommended_profile"]
    hf_tok = get_hf_token_colab()
    cache_dir = Path(args.cache_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    snap_dir = resolve_gemma4_snapshot(hf_token=hf_tok)
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True)
    canon_map, _ = build_or_load_gemma4_canonical_map(tokenizer, cache_dir)
    train_flat, _, _, _ = build_or_load_gemma4_12domain_corpus(cache_dir, tokenizer, hf_tok=hf_tok, corpus_scale=args.corpus_scale)

    teacher, snap_dir, _ = load_gemma4_12b_qat_teacher_nvidia(snap_dir, device=device, hf_token=hf_tok)
    ple_cfg = get_gemma4_student_preset(args.student_preset)
    if args.engram_slots_per_head > 0:
        ple_cfg["engram_slots_per_head"] = int(args.engram_slots_per_head)
    if args.engram_head_dim > 0:
        ple_cfg["engram_head_dim"] = int(args.engram_head_dim)
    specs = make_gemma4_12b_v9_1_specs(use_mlp_fact_lora=True, preset=args.student_preset)
    eng_ref, s_out_ref, eng_buf_ref = [None], [None], [None]

    vram_auto = select_vram_aware_colab_config(
        hw_info["total_vram_gib"], specs, ple_cfg=ple_cfg,
        opt_backend=args.opt_backend, engram_device=args.engram_device,
        cache_all_48_layers=(None if args.cache_48_layers < 0 else bool(args.cache_48_layers)),
        cache_teacher_bf16=(None if args.cache_teacher_bf16 < 0 else bool(args.cache_teacher_bf16)),
        double_buffer_arena=(None if args.double_buffer_arena < 0 else bool(args.double_buffer_arena)),
    )
    eff_opt = vram_auto["opt_backend"]
    eff_eng = vram_auto["engram_device"]
    eff_cache48 = vram_auto["cache_all_48_layers"]
    eff_t_bf16 = vram_auto["cache_teacher_bf16"]
    eff_db = vram_auto["double_buffer_arena"]

    engine = Gemma4NvidiaColabMonarchEngine(
        specs, teacher=teacher, max_tokens=16384 if hw_info["total_vram_gib"] >= 70.0 else 8192,
        device=device, dtype=torch.bfloat16,
        lr_book=args.lr_book, lr_lens=args.lr_lens, opt_backend=eff_opt,
        cache_all_48_layers=eff_cache48, double_buffer_arena=eff_db, cache_dir=cache_dir,
    )
    eng_ref[0] = engine
    student = build_gemma4_colab_student(teacher, snap_dir, eng_ref, s_out_ref, eng_buf_ref, device=device, ple_cfg=ple_cfg)
    engram = DeepSeekColabEngram(
        canon_map, slots_per_head=ple_cfg["engram_slots_per_head"], head_dim=ple_cfg["engram_head_dim"], table_device=eff_eng,
    )
    if eff_t_bf16:
        t_up = preunpack_teacher_layers_bf16_(teacher)
        print(f"  [Pre-Unpacked 48 Teacher Layers -> Pure BF16] {t_up}", flush=True)
    engine.capture_cuda_graphs(range(48))
    norm_inj_params = [p for p in student.parameters() if p.requires_grad]
    norm_opt = (
        torch.optim.AdamW(norm_inj_params, lr=args.lr_lens, weight_decay=0.0, fused=True)
        if hw_info["total_vram_gib"] >= 20.0
        else CpuBackedParamOptimizer(norm_inj_params, lr=args.lr_lens, weight_decay=0.0)
    )
    student.train()

    tier = hw_info["detected_tier"]
    if tier == "G4_BLACKWELL_96GB":
        candidates = [(6, 1024, 4, 4, 12), (8, 1024, 4, 4, 16), (8, 1024, 4, 4, 32)]
    elif tier == "A100_80GB_OR_H100":
        candidates = [(4, 1024, 6, 6, 8), (6, 1024, 4, 4, 8), (6, 1024, 4, 4, 12)]
    elif tier == "A100_40GB":
        candidates = [(4, 1024, 6, 2, 4), (6, 1024, 4, 2, 6), (8, 1024, 3, 2, 8)]
    elif tier == "L4_24GB":
        candidates = [(2, 1024, 8, 2, 2), (3, 1024, 6, 2, 2), (3, 1024, 6, 2, 3)]
    else:
        candidates = [(1, 1024, 8, 1, 1)]

    print(f"=== Benchmarking NVIDIA {hw_info['gpu_name']} ({hw_info['total_vram_gib']} GiB | opt={engine.opt_backend} | cache48={engine.cache_all_48_layers} | teacher_bf16={eff_t_bf16} | db_arena={engine.double_buffer_arena}) ===", flush=True)
    results = []
    for mb, sl, ga, wk, bcs in candidates:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tok_per_step = mb * sl * ga
        batches_c = pack_bos_aligned_eval_batches(train_flat[:8_388_608], seq_len=sl, batch_size=mb, max_seqs=3 * ga + 2)
        try:
            step_ms_l, opt_ms_l = [], []
            res_last = None
            for rep in range(3):
                res_last = execute_single_gpu_48layer_step(
                    ga=ga, wave_k=wk, teacher=teacher, student=student, engine=engine, engram=engram,
                    norm_inj_params=norm_inj_params, norm_opt=norm_opt, eng_buf_ref=eng_buf_ref,
                    batch_provider_fn=(lambda m_i, r_i=rep: (batches_c[r_i * ga + m_i].to(device), 0.0)),
                    w_rev=0.10, qat_on=False, bwd_chunk_seqs=bcs,
                )
                if rep >= 1:
                    step_ms_l.append(res_last["step_wall_ms"])
                    opt_ms_l.append(res_last["opt_gpu_ms"] + res_last["dma_ms"])
            avg_ms = sum(step_ms_l) / len(step_ms_l)
            tok_s = tok_per_step / (avg_ms / 1000.0)
            row = {
                "status": "OK",
                "gpu_name": hw_info["gpu_name"],
                "opt_backend": engine.opt_backend,
                "cache_all_48_layers": engine.cache_all_48_layers,
                "cache_teacher_bf16": eff_t_bf16,
                "double_buffer_arena": engine.double_buffer_arena,
                "micro_batch": mb, "seq_len": sl, "grad_accum": ga, "wave_k": wk, "bwd_chunk_seqs": bcs,
                "concurrent_wave_tokens": mb * wk * sl,
                "global_tok_per_step": tok_per_step,
                "avg_step_ms": round(avg_ms, 1),
                "avg_opt_total_ms": round(sum(opt_ms_l) / len(opt_ms_l), 1),
                "tok_s_1gpu": round(tok_s, 1),
                "peak_vram_alloc_gib": res_last["vram_alloc_gib"],
                "peak_vram_res_gib": res_last["vram_res_gib"],
            }
            results.append(row)
            print(f"  [OK mb={mb} L={sl} ga={ga} wk={wk} bwd={bcs} (wave={mb*wk*sl:,d} tok | step={tok_per_step:,d} tok)] "
                  f"{tok_s:6.1f} tok/s | step={avg_ms:.0f}ms (Opt={row['avg_opt_total_ms']:.0f}ms) | "
                  f"VRAM={row['peak_vram_alloc_gib']:.2f}/{row['peak_vram_res_gib']:.2f} GiB", flush=True)
        except torch.cuda.OutOfMemoryError as e:
            gc.collect()
            torch.cuda.empty_cache()
            results.append({"status": "OOM", "micro_batch": mb, "seq_len": sl, "grad_accum": ga, "wave_k": wk, "bwd_chunk_seqs": bcs, "err": str(e)[:160]})
            print(f"  [OOM mb={mb} L={sl} ga={ga} wk={wk} bwd={bcs}] Recovered cleanly.", flush=True)

    out_p = save_dir / "colab_tuning_grid.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved NVIDIA Colab tuning grid -> {out_p}", flush=True)


# ============================================================
# 6. Mode D: `--mode train` (Full Unattended NVIDIA Colab Trainer + Google Drive Resume!)
# ============================================================
def detect_checkpoint_student_preset(args, ckpt_dir: Path) -> str | None:
    """Peeks at resumed checkpoint metadata / book counts so `compact`, `large`, and `xlarge` checkpoints never shape-mismatch."""
    auto_colab_state = ckpt_dir / "last_colab_trainer_state.pt"
    colab_p = Path(args.resume_colab_ckpt) if args.resume_colab_ckpt else (auto_colab_state if (args.auto_resume and auto_colab_state.exists()) else None)
    if colab_p is not None and colab_p.exists():
        obj = torch.load(colab_p, map_location="cpu", weights_only=True)
        if obj.get("student_preset") in STUDENT_PRESETS:
            return str(obj["student_preset"])
        n_el = int(obj["master_fp32"].numel())
        for pname in STUDENT_PRESETS:
            if sum(compute_gemma4_odm_total_elems(make_gemma4_12b_v9_1_specs(True, preset=pname))) == n_el:
                return pname
    if args.resume_2gpu_dir:
        s0_p = Path(args.resume_2gpu_dir) / "last_stage0_fp32.pt"
        if s0_p.exists():
            s0 = torch.load(s0_p, map_location="cpu", weights_only=True)
            k_tot = int(s0["buckets_f32"]["slide_q"]["book"].size(0)) * 2
            for pname, pcfg in STUDENT_PRESETS.items():
                if int(pcfg["k_slide"]) == k_tot:
                    return pname
    if args.resume_int4_ckpt and Path(args.resume_int4_ckpt).exists():
        pay = torch.load(Path(args.resume_int4_ckpt), map_location="cpu", weights_only=True)
        mp = pay.get("meta", {}).get("student_preset")
        if mp in STUDENT_PRESETS:
            return str(mp)
        k_tot = int(pay["monarch_buckets_b4_l4"]["slide_q"]["book"][2][0])
        for pname, pcfg in STUDENT_PRESETS.items():
            if int(pcfg["k_slide"]) == k_tot:
                return pname
    return None


def apply_hardware_profile_defaults(args, hw_info: dict, specs: list, ple_cfg: dict):
    """Applies VRAM-aware `G4-96GB` / `A100-80GB` / `A100-40GB` / `L4-24GB` defaults for the active `student_preset`."""
    prof_map = {
        "g4_96gb":   {"micro_batch": 8, "seq_len": 1024, "grad_accum": 4, "wave_k": 4, "bwd_chunk_seqs": 16, "eval_batch_size": 8},
        "a100_80gb": {"micro_batch": 6, "seq_len": 1024, "grad_accum": 4, "wave_k": 4, "bwd_chunk_seqs": 8,  "eval_batch_size": 8},
        "a100_40gb": {"micro_batch": 6, "seq_len": 1024, "grad_accum": 4, "wave_k": 2, "bwd_chunk_seqs": 6,  "eval_batch_size": 6},
        "l4_24gb":   {"micro_batch": 2, "seq_len": 1024, "grad_accum": 8, "wave_k": 2, "bwd_chunk_seqs": 2,  "eval_batch_size": 4},
    }
    rec = hw_info["recommended_profile"] if args.hw_profile == "auto" else prof_map.get(args.hw_profile, hw_info["recommended_profile"])
    eff_vram = args.vram_cap_gb if (args.vram_cap_gb > 0 and args.vram_cap_gb < hw_info["total_vram_gib"]) else hw_info["total_vram_gib"]

    vram_cfg = select_vram_aware_colab_config(
        eff_vram, specs, ple_cfg=ple_cfg,
        opt_backend=args.opt_backend,
        engram_device=args.engram_device,
        cache_all_48_layers=(None if args.cache_48_layers < 0 else bool(args.cache_48_layers)),
        cache_teacher_bf16=(None if args.cache_teacher_bf16 < 0 else bool(args.cache_teacher_bf16)),
        double_buffer_arena=(None if args.double_buffer_arena < 0 else bool(args.double_buffer_arena)),
    )
    args.opt_backend = vram_cfg["opt_backend"]
    args.engram_device = vram_cfg["engram_device"]
    args.cache_48_layers = int(vram_cfg["cache_all_48_layers"])
    args.cache_teacher_bf16 = int(vram_cfg["cache_teacher_bf16"])
    args.double_buffer_arena = int(vram_cfg["double_buffer_arena"])

    if args.micro_batch <= 0:
        args.micro_batch = rec["micro_batch"]
    if args.seq_len <= 0:
        args.seq_len = rec["seq_len"]
    if args.grad_accum <= 0:
        args.grad_accum = rec["grad_accum"]
    if args.wave_k <= 0:
        args.wave_k = rec["wave_k"]
    if args.bwd_chunk_seqs <= 0:
        args.bwd_chunk_seqs = rec.get("bwd_chunk_seqs", args.micro_batch)
    if args.eval_batch_size <= 0:
        args.eval_batch_size = rec.get("eval_batch_size", 4)


def run_colab_train(args):
    t_run0 = time.perf_counter()
    device = "cuda"
    ram_cap_info = apply_host_ram_hard_cap(args.ram_cap_gb)
    sys_ram_cap = ram_cap_info["sys_ram_cap_gib"]
    hw_info = configure_nvidia_cuda_fast_backends(0)
    print(f"=== [Host RAM Hard Cap] {ram_cap_info} ===", flush=True)

    save_dir = Path(args.save_dir)
    ckpt_dir = save_dir / f"gemma4_12b_{args.tag}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    live_json_p = save_dir / f"gemma4_12b_live_{args.tag}.json"

    det_preset = detect_checkpoint_student_preset(args, ckpt_dir)
    if det_preset is not None and det_preset != args.student_preset:
        print(f"  [Auto-Detected Checkpoint Preset] Switching --student_preset '{args.student_preset}' -> '{det_preset}' to match resumed checkpoint!", flush=True)
        args.student_preset = det_preset

    ple_cfg = get_gemma4_student_preset(args.student_preset)
    if args.engram_slots_per_head > 0:
        ple_cfg["engram_slots_per_head"] = int(args.engram_slots_per_head)
    if args.engram_head_dim > 0:
        ple_cfg["engram_head_dim"] = int(args.engram_head_dim)
    specs = make_gemma4_12b_v9_1_specs(use_mlp_fact_lora=True, preset=args.student_preset)
    apply_hardware_profile_defaults(args, hw_info, specs, ple_cfg)

    if args.vram_cap_gb > 0 and args.vram_cap_gb < hw_info["total_vram_gib"]:
        torch.cuda.set_per_process_memory_fraction(min(0.96, args.vram_cap_gb / hw_info["total_vram_gib"]))

    hf_tok = get_hf_token_colab()
    cache_dir = Path(args.cache_dir)
    tot_odm_elems = sum(compute_gemma4_odm_total_elems(specs))
    est_brain_mb = round((tot_odm_elems * 34.0 / 64.0) / (1024 ** 2), 2)
    est_eng_mb = round((8 * ple_cfg["engram_slots_per_head"] * ple_cfg["engram_head_dim"] * 34.0 / 64.0) / (1024 ** 2), 2)

    print(
        f"=== [ODM V9.1 NVIDIA Colab Trainer] GPU={hw_info['gpu_name']} ({hw_info['total_vram_gib']} GiB, {hw_info['compute_capability']}, {hw_info['sm_count']} SMs) | "
        f"preset={args.student_preset} ({est_brain_mb} MB INT4 Brain + {est_eng_mb} MB INT4 Engram + {len(ple_cfg['ple_inject_layers'])}-Layer PLE) | "
        f"tier={hw_info['detected_tier']} | opt={args.opt_backend} | engram={args.engram_device} | "
        f"cache48={bool(args.cache_48_layers)} | teacher_bf16={bool(args.cache_teacher_bf16)} | db_arena={bool(args.double_buffer_arena)} | "
        f"mb={args.micro_batch} L={args.seq_len} ga={args.grad_accum} wk={args.wave_k} bwd_seqs={args.bwd_chunk_seqs} "
        f"(wave={args.micro_batch * args.wave_k * args.seq_len:,d} concurrent tok | step={args.micro_batch * args.seq_len * args.grad_accum:,d} tok) | "
        f"save_dir={ckpt_dir} ===",
        flush=True,
    )

    snap_dir = resolve_gemma4_snapshot(hf_token=hf_tok)
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), use_fast=True)
    canon_map, _ = build_or_load_gemma4_canonical_map(tokenizer, cache_dir)
    train_flat, val_domains, wt2_val, _ = build_or_load_gemma4_12domain_corpus(
        cache_dir, tokenizer, hf_tok=hf_tok, corpus_scale=args.corpus_scale,
    )

    teacher, snap_dir, _ = load_gemma4_12b_qat_teacher_nvidia(snap_dir, device=device, hf_token=hf_tok)
    eng_ref, s_out_ref, eng_buf_ref = [None], [None], [None]

    max_tok_cap = max(4096, args.bwd_chunk_seqs * args.seq_len)
    est_host_ram_need = (4.0 * tot_odm_elems + (4.0 * tot_odm_elems if args.opt_backend == "cpu_fp32" else 0.0)
                         + (12.0 * 8 * ple_cfg["engram_slots_per_head"] * ple_cfg["engram_head_dim"] if args.engram_device == "cpu" else 0.0)) / (1024 ** 3)
    check_host_ram_headroom(
        sys_ram_cap, extra_needed_gib=est_host_ram_need, where="engine_and_engram_alloc",
        proc_ram_cap_gib=ram_cap_info["trainer_proc_cap_gib"],
    )
    engine = Gemma4NvidiaColabMonarchEngine(
        specs, teacher=teacher, max_tokens=max_tok_cap, device=device, dtype=torch.bfloat16,
        lr_book=args.lr_book, lr_lens=args.lr_lens, opt_backend=args.opt_backend,
        cache_all_48_layers=bool(args.cache_48_layers),
        double_buffer_arena=bool(args.double_buffer_arena),
        cache_dir=cache_dir,
    )
    eng_ref[0] = engine

    torch.manual_seed(202612)
    torch.cuda.manual_seed_all(202612)
    student = build_gemma4_colab_student(
        teacher, snap_dir, eng_ref, s_out_ref, eng_buf_ref,
        device=device, ple_cfg=ple_cfg,
    )
    engram = DeepSeekColabEngram(
        canon_map, slots_per_head=ple_cfg["engram_slots_per_head"],
        head_dim=ple_cfg["engram_head_dim"], lr=3.0e-3, table_device=args.engram_device,
    )
    norm_inj_params = [p for p in student.parameters() if p.requires_grad]
    norm_opt = (
        torch.optim.AdamW(norm_inj_params, lr=args.lr_lens, weight_decay=0.0, fused=True)
        if hw_info["total_vram_gib"] >= 20.0
        else CpuBackedParamOptimizer(norm_inj_params, lr=args.lr_lens, weight_decay=0.0)
    )

    # Handle Resume Paths (`--resume_colab_ckpt` > auto-resume in `ckpt_dir` > `--resume_2gpu_dir` > `--resume_int4_ckpt` > Stage-1B)
    start_step = 0
    best_10dom_ppl = float("inf")
    eval_history = []
    s1b_stats = {"skipped_due_to_resume": True}

    auto_colab_state = ckpt_dir / "last_colab_trainer_state.pt"
    colab_resume_p = Path(args.resume_colab_ckpt) if args.resume_colab_ckpt else (auto_colab_state if (args.auto_resume and auto_colab_state.exists()) else None)

    if colab_resume_p is not None and colab_resume_p.exists():
        r_info = load_colab_trainer_checkpoint(colab_resume_p, engine, student, norm_opt, engram)
        start_step = r_info["step"]
        best_10dom_ppl = r_info["best_10domain_ppl"]
        eval_history = r_info["eval_history"]
        print(f"  [Resumed Colab Trainer State <- {colab_resume_p}] step={start_step}/{args.steps} | best_10dom_ppl={best_10dom_ppl}", flush=True)
    elif args.resume_2gpu_dir:
        r2_info = load_from_2gpu_stage_shards(Path(args.resume_2gpu_dir), engine, student, engram)
        start_step = args.start_step if args.start_step >= 0 else r2_info["resumed_step"]
        engine.opt_step_num = start_step
        print(f"  [Merged & Resumed 2-GPU Whole-Layer Split Shards <- {args.resume_2gpu_dir}] start_step={start_step}/{args.steps} | {r2_info}", flush=True)
    elif args.resume_int4_ckpt:
        meta_i4 = load_bitpacked_gemma4_v9_1_b4_l4(Path(args.resume_int4_ckpt), engine, student, engram)
        start_step = args.start_step if args.start_step >= 0 else int(meta_i4.get("step", 0))
        engine.opt_step_num = start_step
        print(f"  [Resumed Bit-Packed 620.42 MB INT4 Checkpoint <- {args.resume_int4_ckpt}] start_step={start_step}/{args.steps}", flush=True)
    else:
        cal_b = pack_bos_aligned_eval_batches(train_flat[:1_048_576], seq_len=512, batch_size=2, max_seqs=4)
        s1b_stats = engine.run_stage1b_spectral_warmstart(teacher, cal_b, steps=args.stage1b_steps)

    if bool(args.cache_teacher_bf16):
        t_up_info = preunpack_teacher_layers_bf16_(teacher)
        print(f"  [Zero-Unpack BF16 Teacher Enabled] {t_up_info}", flush=True)

    cuda_graph_stats = engine.capture_cuda_graphs(range(48))
    set_gemma4_ckpt(student, True)
    student.train()
    base_vram_gib = round(torch.cuda.memory_allocated() / (1024 ** 3), 3)

    # Dynamic Free-VRAM Safety & Concurrency Clamp (guarantees zero OOM even if Colab allocates a fractional vGPU slice!)
    eff_total_vram = args.vram_cap_gb if (args.vram_cap_gb > 0 and args.vram_cap_gb < hw_info["total_vram_gib"]) else hw_info["total_vram_gib"]
    avail_act_gib = max(1.2, eff_total_vram * 0.90 - base_vram_gib)
    seq_scale = float(args.seq_len) / 1024.0
    wave_seqs_cur = args.micro_batch * min(args.wave_k, args.grad_accum)
    est_need_gib = (0.390 * wave_seqs_cur + 0.340 * args.bwd_chunk_seqs) * seq_scale + 0.45
    if est_need_gib > avail_act_gib:
        while args.bwd_chunk_seqs > 1 and ((0.390 * wave_seqs_cur + 0.340 * args.bwd_chunk_seqs) * seq_scale + 0.45) > avail_act_gib:
            args.bwd_chunk_seqs = max(1, args.bwd_chunk_seqs // 2)
        while args.wave_k > 1 and ((0.390 * (args.micro_batch * args.wave_k) + 0.340 * args.bwd_chunk_seqs) * seq_scale + 0.45) > avail_act_gib:
            args.wave_k = max(1, args.wave_k - 1)
        print(f"  [Auto-VRAM Safety Clamp] Adjusted wave_k={args.wave_k}, bwd_chunk_seqs={args.bwd_chunk_seqs} to fit {avail_act_gib:.2f} GiB free VRAM!", flush=True)

    print(f"  [Single-GPU 48-Layer Engine Ready] Base VRAM = {base_vram_gib:.2f} / {eff_total_vram:.2f} GiB "
          f"(Free Activation Budget = {avail_act_gib:.2f} GiB) | CUDAGraphs={cuda_graph_stats}", flush=True)

    ev_bs = max(1, min(int(args.eval_batch_size), 6))
    wt_bs = max(1, min(int(args.eval_batch_size), 8))
    domain_val_batches = {
        dname: pack_bos_aligned_eval_batches(vflat, seq_len=min(args.seq_len, 1024), batch_size=ev_bs, max_seqs=max(1, 6 // ev_bs))
        for dname, vflat in val_domains.items()
    }
    wt2_batches = pack_bos_aligned_eval_batches(wt2_val, seq_len=min(args.seq_len, 1024), batch_size=wt_bs, max_seqs=max(1, 8 // wt_bs))
    teacher_eval_top1_cache: dict = {}

    streamer = BosAlignedPinnedStreamer(
        train_flat, batch_size=args.micro_batch, seq_len=args.seq_len,
        device=device, seed=8101, prefetch=max(6, args.grad_accum + 2),
        skip_batches=start_step * args.grad_accum,
    )

    global_tok_step = args.micro_batch * args.seq_len * args.grad_accum
    qat_start_step = max(1, args.steps - args.qat_last_steps + 1) if args.qat_last_steps > 0 else (args.steps + 1)

    if args.eval_step0 and start_step == 0:
        ev0 = eval_single_gpu_gemma4(
            student, teacher, engine, engram, eng_buf_ref, domain_val_batches, wt2_batches,
            device=device, teacher_top1_cache=teacher_eval_top1_cache,
        )
        ev0["step"] = 0
        eval_history.append(ev0)
        print(f"[Step 0 Post-Stage1B Eval] 10-Dom PPL = {ev0['geom_mean_10domain_ppl']} | OOD WT2 = {ev0['wikitext2_ood_ppl']} | "
              f"Teacher Match Top1={ev0['teacher_top1_pct']}% Top5={ev0['teacher_top5_pct']}%", flush=True)

    torch.cuda.reset_peak_memory_stats()
    step_logs = []
    t_train0 = time.perf_counter()
    last_res = None

    def _write_live_telemetry(cur_step: int, status_str: str = "RUNNING"):
        done_this_session = max(0, cur_step - start_step)
        el_s = max(time.perf_counter() - t_train0, 1e-4)
        live_obj = {
            "tag": args.tag,
            "status": status_str,
            "gpu_name": hw_info["gpu_name"],
            "opt_backend": engine.opt_backend,
            "engram_device": str(engram.table_device),
            "cache_all_48_layers": engine.cache_all_48_layers,
            "current_step": cur_step,
            "resumed_from_step": start_step,
            "total_steps": args.steps,
            "tokens_trained_so_far": cur_step * global_tok_step,
            "target_total_tokens": args.steps * global_tok_step,
            "session_avg_tok_s": round((done_this_session * global_tok_step) / el_s, 1) if done_this_session > 0 else 0.0,
            "session_elapsed_min": round(el_s / 60.0, 2),
            "eta_min": round(((args.steps - cur_step) * (el_s / max(1, done_this_session))) / 60.0, 2) if done_this_session > 0 else None,
            "best_10domain_ppl": round(best_10dom_ppl, 2) if best_10dom_ppl < 1e18 else None,
            "eval_history": eval_history,
            "recent_steps": step_logs[-25:],
        }
        tmp_lp = live_json_p.with_suffix(".tmp")
        tmp_lp.write_text(json.dumps(live_obj, indent=2), encoding="utf-8")
        tmp_lp.replace(live_json_p)

    try:
        for step in range(start_step + 1, args.steps + 1):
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
            last_res = execute_single_gpu_48layer_step(
                ga=args.grad_accum, wave_k=args.wave_k,
                teacher=teacher, student=student, engine=engine, engram=engram,
                norm_inj_params=norm_inj_params, norm_opt=norm_opt, eng_buf_ref=eng_buf_ref,
                batch_provider_fn=(lambda _m: streamer.next_batch()),
                w_rev=w_rev, qat_on=qat_on, bwd_chunk_seqs=args.bwd_chunk_seqs,
            )

            step_tok_s = global_tok_step / max(last_res["step_wall_ms"] / 1000.0, 1e-5)
            if step == (start_step + 1) or step % args.log_every == 0 or step == args.steps:
                ram = get_host_ram_stats_gib()
                rec = {k: v for k, v in last_res.items() if k != "last_ids"}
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
                    f"wall={last_res['step_wall_ms']:.0f}ms (Tf={last_res['tfwd_ms']:.0f} Sf={last_res['sfwd_ms']:.0f} "
                    f"KL={last_res['kl_ms']:.0f} Sb={last_res['sbwd_ms']:.0f} Opt={last_res['opt_gpu_ms']:.0f} DMA={last_res['dma_ms']:.0f}ms) | "
                    f"VRAM={last_res['vram_alloc_gib']:.2f}/{last_res['vram_res_gib']:.2f} GiB | RAM={ram['proc_rss_gib']:.1f} GiB",
                    flush=True,
                )

            do_eval = (step % args.eval_every == 0) or (step == args.steps)
            do_save = do_eval or (args.save_every > 0 and step % args.save_every == 0)
            is_new_best = False

            if do_eval:
                ev = eval_single_gpu_gemma4(
                    student, teacher, engine, engram, eng_buf_ref, domain_val_batches, wt2_batches,
                    device=device, teacher_top1_cache=teacher_eval_top1_cache,
                )
                ev["step"] = step
                eval_history.append(ev)
                if ev["geom_mean_10domain_ppl"] < best_10dom_ppl:
                    best_10dom_ppl = ev["geom_mean_10domain_ppl"]
                    is_new_best = True
                _write_live_telemetry(step)
                print(
                    f"  >>> [Colab Eval @ Step {step}] 10-Domain PPL = {ev['geom_mean_10domain_ppl']} "
                    f"| OOD WikiText-2 = {ev['wikitext2_ood_ppl']} | Teacher Match Top1={ev['teacher_top1_pct']}% Top5={ev['teacher_top5_pct']}% "
                    f"{'[NEW BEST!]' if is_new_best else ''}",
                    flush=True,
                )

            if do_save and step < args.steps:
                last_i4_p = ckpt_dir / "last_packed_qat_b4_l4_gemma4_12b_v9_1.pt"
                export_bitpacked_gemma4_v9_1_b4_l4(
                    last_i4_p, engine, student, engram,
                    meta={"tag": args.tag, "step": step, "qat_b4_active": qat_on, "best_10domain_ppl": best_10dom_ppl},
                )
                if is_new_best:
                    best_i4_p = ckpt_dir / "best_packed_qat_b4_l4_gemma4_12b_v9_1.pt"
                    shutil.copy2(last_i4_p, best_i4_p)
                    last_eng_p = last_i4_p.with_name(last_i4_p.stem + "_ram_engram_int4.pt")
                    best_eng_p = best_i4_p.with_name(best_i4_p.stem + "_ram_engram_int4.pt")
                    if last_eng_p.exists():
                        shutil.copy2(last_eng_p, best_eng_p)
                if args.save_resumable_state:
                    sv_sec = save_colab_trainer_checkpoint(
                        auto_colab_state, step, engine, student, norm_opt, engram, best_10dom_ppl, eval_history,
                    )
                    print(f"  [Saved Resumable Colab Checkpoint -> {auto_colab_state.name} in {sv_sec}s]", flush=True)
                gc.collect()

        # Final Export, Resumable Save, `1.31B` Internal Scan & Disk-Unpacked INT4 Verification!
        train_elapsed = time.perf_counter() - t_train0
        done_steps = max(1, args.steps - start_step)
        avg_tok_s = (done_steps * global_tok_step) / max(train_elapsed, 1e-4)

        final_ckpt = ckpt_dir / "packed_qat_b4_l4_gemma4_12b_v9_1.pt"
        pack_info = export_bitpacked_gemma4_v9_1_b4_l4(
            final_ckpt, engine, student, engram,
            meta={"tag": args.tag, "steps": args.steps, "global_tok_per_step": global_tok_step},
        )
        if args.save_resumable_state:
            save_colab_trainer_checkpoint(auto_colab_state, args.steps, engine, student, norm_opt, engram, best_10dom_ppl, eval_history)

        sample_ids = last_res["last_ids"] if last_res is not None else wt2_batches[0].to(device)
        inner_audit = collect_gemma4_internal_numerical_telemetry(engine, student, engram, sample_ids_gpu=sample_ids)

        unpacked_int4_eval = None
        if args.qat_last_steps > 0:
            load_bitpacked_gemma4_v9_1_b4_l4(final_ckpt, engine, student, engram)
            engine.qat_b4_active = False
            engram.qat_b4_active = False
            unpacked_int4_eval = eval_single_gpu_gemma4(
                student, teacher, engine, engram, eng_buf_ref, domain_val_batches, wt2_batches,
                device=device, teacher_top1_cache=teacher_eval_top1_cache,
            )
            print(
                f"  >>> [Disk-Unpacked Group-64 INT4 (`{pack_info['brain_monarch_raw_int4_mb']} MB` Brain = "
                f"`{pack_info['layer_compression_ratio_vs_bf16']}x` Smaller!)] "
                f"10-Domain PPL = {unpacked_int4_eval['geom_mean_10domain_ppl']} | OOD WT2 = {unpacked_int4_eval['wikitext2_ood_ppl']} "
                f"| Top1={unpacked_int4_eval['teacher_top1_pct']}% Top5={unpacked_int4_eval['teacher_top5_pct']}%",
                flush=True,
            )

        _write_live_telemetry(args.steps, status_str="COMPLETED")
        summary = {
            "tag": args.tag,
            "model": GEMMA4_QAT_REPO,
            "student_preset": args.student_preset,
            "ple_config": ple_cfg,
            "architecture": "Single-GPU NVIDIA CUDA Unified 48-Layer Wave-Bundled ODM V9.1 + DeepSeek/PLE Engram",
            "hardware": hw_info,
            "opt_backend": engine.opt_backend,
            "engram_device": str(engram.table_device),
            "cache_all_48_layers": engine.cache_all_48_layers,
            "resumed_from_step": start_step,
            "steps": args.steps,
            "micro_batch": args.micro_batch,
            "seq_len": args.seq_len,
            "grad_accum": args.grad_accum,
            "wave_k": args.wave_k,
            "global_tokens_per_step": global_tok_step,
            "total_tokens_trained": args.steps * global_tok_step,
            "steady_avg_tok_s": round(avg_tok_s, 1),
            "total_wall_sec": round(time.perf_counter() - t_run0, 2),
            "peak_vram_alloc_gib": last_res["vram_alloc_gib"] if last_res else base_vram_gib,
            "peak_vram_res_gib": last_res["vram_res_gib"] if last_res else base_vram_gib,
            "stage1b": s1b_stats,
            "bitpacked_int4": pack_info,
            "eval_history": eval_history,
            "unpacked_int4_final_eval": unpacked_int4_eval,
            "internal_numerical_telemetry": inner_audit,
            "step_logs": step_logs,
        }
        res_p = save_dir / f"gemma4_12b_colab_result_{args.tag}.json"
        res_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n=== NVIDIA COLAB TRAINING COMPLETE -> {res_p} ===", flush=True)
    finally:
        streamer.close()


def main():
    default_cache = Path(__file__).parent / "cache"
    default_save = Path(__file__).parent / "checkpoints"

    ap = argparse.ArgumentParser(description="Standalone NVIDIA Colab (G4 96GB Blackwell / A100 40GB & 80GB / L4 24GB) Gemma-4-12B -> Scaled ODM V9.1 + SwiGLU PLE Trainer")
    ap.add_argument("--mode", type=str, default="smoke_audit", choices=["prep_data", "smoke_audit", "auto_tune", "train"])
    ap.add_argument("--student_preset", type=str, default="large", choices=["large", "xlarge", "compact"],
                    help="large (DEFAULT: 1.27 GB INT4 Brain + 136 MB Engram + 8-layer SwiGLU PLE), xlarge (1.98 GB Brain + 204 MB Engram + 12-layer SwiGLU PLE), compact (legacy 620.4 MB Brain + 34 MB Engram)")
    ap.add_argument("--hw_profile", type=str, default="auto", choices=["auto", "g4_96gb", "a100_80gb", "a100_40gb", "l4_24gb", "custom"])
    ap.add_argument("--opt_backend", type=str, default="auto", choices=["auto", "gpu_fp32", "gpu_fp32_mbf16", "gpu_hybrid_fp32", "gpu_kahan_bf16", "cpu_fp32"])
    ap.add_argument("--engram_device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--cache_48_layers", type=int, default=-1, help="-1=auto (True on >=70 GiB G4-96GB & A100-80GB), 0=False, 1=True")
    ap.add_argument("--cache_teacher_bf16", type=int, default=-1, help="-1=auto (True on >=70 GiB G4-96GB & A100-80GB -> 0 Teacher INT4 unpacks!), 0=False, 1=True")
    ap.add_argument("--double_buffer_arena", type=int, default=-1, help="-1=auto (True on A100-40GB & L4-24GB -> dual-stream construct overlap!), 0=False, 1=True")

    ap.add_argument("--tag", type=str, default="colab_v9_1")
    ap.add_argument("--cache_dir", type=str, default=str(default_cache))
    ap.add_argument("--save_dir", type=str, default=str(default_save), help="Point to /content/drive/MyDrive/odm_gemma4_12b on Colab!")
    ap.add_argument("--corpus_scale", type=float, default=1.0, help="1.0 = full 143.7M-tok 12-domain corpus; 0.25..0.5 = fast Colab subset")

    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--micro_batch", type=int, default=0, help="0 = auto from NVIDIA GPU tier (8 on G4-96GB, 6 on A100-80GB/40GB, 2 on L4)")
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--grad_accum", type=int, default=0, help="0 = auto from NVIDIA GPU tier (4 on G4/A100, 8 on L4)")
    ap.add_argument("--wave_k", type=int, default=0, help="0 = auto concurrent wave bundle (4 on G4-96GB/A100-80GB = 1 single wave/step!, 2 on A100-40GB/L4)")
    ap.add_argument("--bwd_chunk_seqs", type=int, default=0, help="0 = auto concurrent sequences per backward call (16 on G4-96GB, 8 on A100-80GB, 6 on A100-40GB)")
    ap.add_argument("--eval_batch_size", type=int, default=0, help="0 = auto concurrent eval batch size (8 on G4/A100-80GB, 6 on A100-40GB, 4 on L4)")
    ap.add_argument("--vram_cap_gb", type=float, default=0.0, help="0 = use full NVIDIA GPU VRAM; >0 = optional allocator cap")
    ap.add_argument("--ram_cap_gb", type=float, default=0.0, help="0 = auto hard System RAM cap (80% of physical RAM + Win32 Job Object process memory cap on Windows!)")

    ap.add_argument("--lr_book", type=float, default=2.0e-4)
    ap.add_argument("--lr_lens", type=float, default=4.5e-4)
    ap.add_argument("--stage1b_steps", type=int, default=40)
    ap.add_argument("--qat_last_steps", type=int, default=150)
    ap.add_argument("--engram_slots_per_head", type=int, default=0, help="0 = auto from --student_preset (262,144 for large/xlarge; 131,072 for compact)")
    ap.add_argument("--engram_head_dim", type=int, default=0, help="0 = auto from --student_preset (128 for large, 192 for xlarge, 64 for compact)")
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--eval_step0", type=int, default=1)

    ap.add_argument("--auto_resume", type=int, default=1, help="Automatically resume if last_colab_trainer_state.pt exists in save_dir")
    ap.add_argument("--save_resumable_state", type=int, default=1, help="Save full optimizer+master state to Google Drive for Colab timeouts")
    ap.add_argument("--resume_colab_ckpt", type=str, default="")
    ap.add_argument("--resume_2gpu_dir", type=str, default="", help="Path to local 2-GPU checkpoint dir (merges last_stage0_fp32.pt + last_stage1_fp32.pt)")
    ap.add_argument("--resume_int4_ckpt", type=str, default="", help="Path to 620.42 MB bit-packed INT4 .pt checkpoint")
    ap.add_argument("--start_step", type=int, default=-1, help="Optional override for starting step when resuming 2-GPU or INT4 checkpoints")
    args = ap.parse_args()

    if args.mode == "prep_data":
        run_prep_data(args)
    elif args.mode == "smoke_audit":
        run_colab_7invariant_smoke_audit(args)
    elif args.mode == "auto_tune":
        run_colab_auto_tune(args)
    elif args.mode == "train":
        run_colab_train(args)


if __name__ == "__main__":
    main()
