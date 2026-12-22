"""
pack_v14_full_dataset.py
========================
Streams ALL 13 local Parquet datasets (`5.80 GB`) into a single zero-RAM-overhead
`uint16` memory-mapped binary corpus (`v14_full_13dom_train.bin`) + SHA-256 deduplicated
5-domain validation split (`v14_full_val_5dom.pt`) using `SmolLM2` (`49,152` vocab < `65,535`).
Memory-safe: streams row-groups in chunks so host RAM stays < 2 GiB!
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
DATA_DIR = REPO / "data"
OUT_DIR = REPO / "checkpoints" / "v14_standalone_pretrain"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
    for p_key, r_key in [("problem", "generated_solution"), ("input", "output"), ("instruction", "output"), ("prompt", "completion"), ("question", "answer")]:
        if p_key in row and r_key in row and row[p_key] and row[r_key]:
            return f"<|im_start|>user\n{row[p_key]}<|im_end|>\n<|im_start|>assistant\n{row[r_key]}<|im_end|>"
    return ""


def main():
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

    # 1. Build SHA-256 deduplicated 5-domain validation split (32k tokens per domain = 160k val tokens)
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
            cols = tbl.column_names
            py_rows = tbl.to_pylist()
            for r in py_rows:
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

    # 2. Stream ALL local parquet files into uint16 binary file (skipping val hashes!)
    all_pqs = sorted(p for p in DATA_DIR.rglob("*.parquet") if "smoltalk_test" not in str(p))
    bin_path = OUT_DIR / "v14_full_13dom_train.bin"
    stats = {}
    total_tokens = 0
    skipped_val = 0

    print(f"\n=== Streaming {len(all_pqs)} Parquet Shards -> {bin_path.name} (uint16) ===", flush=True)
    with open(bin_path, "wb") as f_out:
        for p in all_pqs:
            ds_name = p.relative_to(DATA_DIR).parts[0]
            pf = pq.ParquetFile(p)
            ds_toks = 0
            t_ds = time.perf_counter()
            buf_texts = []
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg)
                for r in tbl.to_pylist():
                    txt = extract_text(r)
                    if len(txt) < 30:
                        continue
                    h = hashlib.sha256(txt[:512].encode("utf-8", errors="ignore")).hexdigest()
                    if h in val_hashes:
                        skipped_val += 1
                        continue
                    buf_texts.append(txt)
                    if len(buf_texts) >= 2048:
                        enc = tok(buf_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
                        flat = []
                        for seq in enc:
                            flat.extend(seq)
                            flat.append(eos_id)
                        arr = np.asarray(flat, dtype=np.uint16)
                        f_out.write(arr.tobytes())
                        ds_toks += len(arr)
                        buf_texts.clear()
            if buf_texts:
                enc = tok(buf_texts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
                flat = []
                for seq in enc:
                    flat.extend(seq)
                    flat.append(eos_id)
                arr = np.asarray(flat, dtype=np.uint16)
                f_out.write(arr.tobytes())
                ds_toks += len(arr)
                buf_texts.clear()
            total_tokens += ds_toks
            stats[f"{ds_name}/{p.name}"] = ds_toks
            print(f"  {ds_name:22s} | {ds_toks:13,} tokens | {time.perf_counter() - t_ds:5.1f}s", flush=True)

    meta = {
        "total_train_tokens": total_tokens,
        "skipped_val_dedup_docs": skipped_val,
        "val_tokens_per_domain": VAL_TOKS_PER_DOM,
        "bin_file_mb": round(bin_path.stat().st_size / (1024 ** 2), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "per_shard_tokens": stats,
    }
    (OUT_DIR / "v14_dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nDONE! Total={total_tokens:,} uint16 tokens ({meta['bin_file_mb']} MB) in {meta['elapsed_sec']}s | dedup_skipped={skipped_val}", flush=True)


if __name__ == "__main__":
    main()
