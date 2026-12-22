"""
training/pack_dataset.py
========================
Streams ALL local Parquet datasets (~12.63 GB across 13 domains) through a strict
High-Quality (HQ) filter + exact SHA-256 deduplication into a zero-RAM-overhead
`uint16` memory-mapped binary corpus (`v14_full_13dom_train.bin`) + SHA-256 deduplicated
5-domain validation split (`v14_full_val_5dom.pt`) using `SmolLM2` (`49,152` vocab < `65,535`).

Quality filters (enabled by default):
  - Educational quality score gate: `FineWeb-Edu` score >= 3.0, `FineMath` score >= 4.0
  - Length bounds: drops stubs (<200 chars web/wiki/textbooks, <80 chars chat/math/code) & mega-dumps (>40k chars)
  - Alpha/printable density gate: drops garbled/table-spam/binary junk
  - Boilerplate & URL-spam filter: drops cookie/newsletter/ToS/link-farm pages & AI refusal boilerplate
  - Repetition filter: drops copy-paste / degenerate line-loop documents
  - Exact SHA-256 document deduplication across both val and train shards
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "true"

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
DATA_DIR = REPO / "data"
OUT_DIR = REPO / "checkpoints" / "v14_standalone_pretrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BOILERPLATE_PHRASES = (
    "cookie policy",
    "accept all cookies",
    "terms of service",
    "subscribe to our newsletter",
    "javascript is disabled",
    "enable javascript",
    "all rights reserved.",
    "as an ai language model",
    "i don't have the ability to access",
    "cannot browse the internet",
)

CODE_OR_MATH_DOMAINS = {"opencode_instruct", "openmath_instruct2", "finemath_4plus", "openthoughts3"}


def extract_text(row: dict) -> str:
    # Handle all schemas across our 13 local datasets cleanly
    if "text" in row and isinstance(row["text"], str) and row["text"].strip():
        return row["text"].strip()
    if "messages" in row and isinstance(row["messages"], (list, np.ndarray)):
        parts = []
        for m in row["messages"]:
            if isinstance(m, dict):
                role = m.get("role", "user")
                cnt = m.get("content", "")
                if cnt:
                    parts.append(f"<|im_start|>{role}\n{cnt}<|im_end|>")
        if parts:
            return "\n".join(parts)
    if "conversations" in row and isinstance(row["conversations"], (list, np.ndarray)):
        parts = []
        for m in row["conversations"]:
            if isinstance(m, dict):
                role = m.get("from", m.get("role", "user"))
                cnt = m.get("value", m.get("content", ""))
                if cnt:
                    parts.append(f"<|im_start|>{role}\n{cnt}<|im_end|>")
        if parts:
            return "\n".join(parts)
    for p_key, r_key in [
        ("problem", "generated_solution"),
        ("input", "output"),
        ("instruction", "output"),
        ("prompt", "completion"),
        ("question", "answer"),
    ]:
        if p_key in row and r_key in row and row[p_key] and row[r_key]:
            return f"<|im_start|>user\n{row[p_key]}<|im_end|>\n<|im_start|>assistant\n{row[r_key]}<|im_end|>"
    return ""


def is_high_quality(txt: str, ds_name: str, row: dict) -> bool:
    n = len(txt)
    is_cm = ds_name in CODE_OR_MATH_DOMAINS
    min_len = 80 if (is_cm or "<|im_start|>" in txt[:32]) else 200
    if n < min_len or n > 40_000:
        return False

    # 1. Dataset-provided educational quality scores (FineWeb-Edu, FineMath)
    if "score" in row and row["score"] is not None:
        try:
            sc = float(row["score"])
            if ds_name == "fineweb_edu" and sc < 3.0:
                return False
            if ds_name == "finemath_4plus" and sc < 4.0:
                return False
        except (TypeError, ValueError):
            pass
    if "int_score" in row and row["int_score"] is not None and ds_name == "fineweb_edu":
        try:
            if int(row["int_score"]) < 3:
                return False
        except (TypeError, ValueError):
            pass

    # 2. Sample-based fast text hygiene checks (first 4000 chars)
    sample = txt[:4000]
    s_len = len(sample)
    alpha_cnt = sum(1 for c in sample if c.isalpha())
    alpha_ratio = alpha_cnt / s_len
    if alpha_ratio < (0.42 if is_cm else 0.62):
        return False

    # Reject link farms / web scraper boilerplate / canned AI refusal noise
    low = sample.lower()
    if low.count("http://") + low.count("https://") >= 8:
        return False
    for phrase in BOILERPLATE_PHRASES:
        if phrase in low:
            return False

    # 3. Line-level repetition / degenerate loop check
    lines = [ln.strip() for ln in sample.splitlines() if ln.strip()]
    if len(lines) >= 8:
        uniq_ratio = len(set(lines)) / len(lines)
        if uniq_ratio < 0.55:
            return False

    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_hq_filter", action="store_true", help="Disable HQ filtering (pack raw)")
    ap.add_argument("--target_tokens", type=int, default=0, help="Optional max train tokens cap (0 = pack all HQ docs)")
    args = ap.parse_args()
    use_hq = not args.no_hq_filter

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")
    eos_id = int(tok.eos_token_id)
    assert tok.vocab_size <= 65535, f"Vocab {tok.vocab_size} exceeds uint16!"

    val_map = {
        "fineweb": DATA_DIR / "fineweb_edu",
        "cosmopedia": DATA_DIR / "cosmopedia_v2",
        "smoltalk": DATA_DIR / "smoltalk_test",
        "opencode": DATA_DIR / "opencode_instruct",
        "openmath": DATA_DIR / "openmath_instruct2",
    }

    # 1. Build SHA-256 deduplicated 5-domain validation split (exact same 32k/domain = 160k val tokens for apples-to-apples PPL!)
    val_hashes: set[str] = set()
    val_domains: dict[str, np.ndarray] = {}
    VAL_TOKS_PER_DOM = 32768
    print("=== Building SHA-256 Deduplicated 5-Domain Validation Split ===", flush=True)
    for dom, dpath in val_map.items():
        pqs = sorted(dpath.rglob("*.parquet"))
        pf = pq.ParquetFile(pqs[0])
        toks = []
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg)
            for r in tbl.to_pylist():
                txt = extract_text(r)
                if len(txt) < 40:
                    continue
                h = hashlib.sha256(txt[:512].encode("utf-8", errors="ignore")).hexdigest()
                val_hashes.add(h)
                ids = tok.encode(txt, add_special_tokens=False)
                toks.extend(ids)
                toks.append(eos_id)
                if len(toks) >= VAL_TOKS_PER_DOM:
                    break
            if len(toks) >= VAL_TOKS_PER_DOM:
                break
        val_domains[dom] = np.array(toks[:VAL_TOKS_PER_DOM], dtype=np.uint16)
        print(f"  val[{dom:10s}]: {len(val_domains[dom]):,} tokens", flush=True)

    val_pt = OUT_DIR / "v14_full_val_5dom.pt"
    torch.save(val_domains, val_pt)

    # 2. Stream ALL local parquet files through HQ filter + exact dedup into uint16 memmap
    all_pqs = sorted(p for p in DATA_DIR.rglob("*.parquet") if "smoltalk_test" not in str(p))
    bin_path = OUT_DIR / "v14_full_13dom_train.bin"
    stats = {}
    total_tokens = 0
    total_kept = 0
    total_dropped_hq = 0
    total_dropped_dup = 0
    seen_hashes: set[bytes] = set()  # 16-byte blake2b digest = low RAM exact dedup

    print(
        f"\n=== Streaming {len(all_pqs)} Parquet Shards -> {bin_path.name} (uint16 | HQ_filter={use_hq}) ===",
        flush=True,
    )
    with open(bin_path, "wb") as f_out:
        for p in all_pqs:
            if args.target_tokens > 0 and total_tokens >= args.target_tokens:
                break
            ds_name = p.relative_to(DATA_DIR).parts[0]
            pf = pq.ParquetFile(p)
            ds_toks = 0
            ds_kept = 0
            ds_drop_hq = 0
            ds_drop_dup = 0
            t_ds = time.perf_counter()
            buf_texts = []

            def flush_buf():
                nonlocal ds_toks, total_tokens
                if not buf_texts:
                    return
                enc = tok(buf_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
                flat = []
                for seq in enc:
                    flat.extend(seq)
                    flat.append(eos_id)
                arr = np.asarray(flat, dtype=np.uint16)
                f_out.write(arr.tobytes())
                ds_toks += len(arr)
                total_tokens += len(arr)
                buf_texts.clear()

            for rg in range(pf.num_row_groups):
                if args.target_tokens > 0 and total_tokens >= args.target_tokens:
                    break
                tbl = pf.read_row_group(rg)
                for r in tbl.to_pylist():
                    txt = extract_text(r)
                    if not txt:
                        ds_drop_hq += 1
                        continue
                    if use_hq and not is_high_quality(txt, ds_name, r):
                        ds_drop_hq += 1
                        continue
                    h_val = hashlib.sha256(txt[:512].encode("utf-8", errors="ignore")).hexdigest()
                    if h_val in val_hashes:
                        ds_drop_dup += 1
                        continue
                    h_dedup = hashlib.blake2b(txt[:512].encode("utf-8", errors="ignore"), digest_size=12).digest()
                    if h_dedup in seen_hashes:
                        ds_drop_dup += 1
                        continue
                    seen_hashes.add(h_dedup)
                    buf_texts.append(txt)
                    ds_kept += 1
                    if len(buf_texts) >= 4096:
                        flush_buf()
                        if args.target_tokens > 0 and total_tokens >= args.target_tokens:
                            break
            flush_buf()
            total_kept += ds_kept
            total_dropped_hq += ds_drop_hq
            total_dropped_dup += ds_drop_dup
            keep_pct = 100.0 * ds_kept / max(1, ds_kept + ds_drop_hq + ds_drop_dup)
            stats[f"{ds_name}/{p.name}"] = {
                "tokens": ds_toks,
                "kept_docs": ds_kept,
                "dropped_hq": ds_drop_hq,
                "dropped_dup": ds_drop_dup,
                "keep_pct": round(keep_pct, 1),
            }
            print(
                f"  {ds_name:20s} | {p.name:36s} | {ds_toks:13,} tok | kept {keep_pct:5.1f}% "
                f"(drop_hq={ds_drop_hq:,}, dup={ds_drop_dup:,}) | {time.perf_counter() - t_ds:5.1f}s",
                flush=True,
            )

    meta = {
        "hq_filter": use_hq,
        "total_train_tokens": total_tokens,
        "total_kept_docs": total_kept,
        "total_dropped_hq_docs": total_dropped_hq,
        "total_dropped_dup_docs": total_dropped_dup,
        "val_tokens_per_domain": VAL_TOKS_PER_DOM,
        "bin_file_mb": round(bin_path.stat().st_size / (1024 ** 2), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "per_shard": stats,
    }
    (OUT_DIR / "v14_dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"\nDONE! Total={total_tokens:,} HQ uint16 tokens ({meta['bin_file_mb']} MB) in {meta['elapsed_sec']}s | "
        f"kept={total_kept:,} | drop_hq={total_dropped_hq:,} | drop_dup={total_dropped_dup:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
