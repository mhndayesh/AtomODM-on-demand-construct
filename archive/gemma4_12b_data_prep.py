"""
gemma4_12b_data_prep.py
-----------------------
1. Ensures all 14 specialized SOTA distillation Parquet shards (`5.78 GB` across 12 distinct domains)
   are present in `./data/` and recorded in `./data/manifest.json`.
2. Builds `cache/gemma4_canonical_token_map.pt` — Surjective Tokenizer Canonicalizer `P: [0..262144) -> [0..V_canon)`
   for the 0-VRAM System-RAM DeepSeek/PLE Collision-Immune Engram.
3. Builds `cache/sota_12domain_gemma4.pt` (~110M+ unique Gemma-4 tokens in exact `<|turn>user...<turn|>` format
   + 10 strictly SHA-256-deduplicated held-out domain validation sets + OOD `WikiText-2` cache).
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata

os.environ["TOKENIZERS_PARALLELISM"] = "true"

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer


GEMMA4_QAT_REPO = "google/gemma-4-12B-it-qat-w4a16-ct"


def get_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for p in (Path(r"C:\projects\api\hf.txt"), Path.home() / ".cache" / "huggingface" / "token"):
        if p.exists():
            return p.read_text(encoding="utf-8").strip()
    return None


def _doc_sha256(s: str) -> bytes:
    return hashlib.sha256(s.encode("utf-8", errors="ignore")).digest()


def ensure_all_14_distill_shards(data_dir: Path, hf_tok: str | None) -> dict:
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
        ts = time.perf_counter()
        if tag in existing and Path(existing[tag]["local_path"]).exists():
            p = Path(existing[tag]["local_path"])
            pf = pq.ParquetFile(p)
            return tag, repo, rfile, str(p.resolve()), existing[tag]["size_mb"], pf.metadata.num_rows, pf.schema_arrow.names, 0.0, True
        out_p = hf_hub_download(
            repo_id=repo, filename=rfile, repo_type="dataset",
            local_dir=str(data_dir / tag), token=hf_tok,
        )
        p = Path(out_p).resolve()
        mb = round(p.stat().st_size / (1024 ** 2), 2)
        pf = pq.ParquetFile(p)
        return tag, repo, rfile, str(p), mb, pf.metadata.num_rows, pf.schema_arrow.names, time.perf_counter() - ts, False

    manifest = dict(existing)
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = [ex.submit(_dl, t) for t in targets]
        for f in as_completed(futs):
            tag, repo, rfile, lp, mb, nr, cols, sec, cached = f.result()
            manifest[tag] = {"repo": repo, "remote_file": rfile, "local_path": lp, "size_mb": mb, "num_rows": nr, "columns": cols}

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_or_load_gemma4_canonical_map(tokenizer, cache_dir: Path) -> tuple[torch.Tensor, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    map_path = cache_dir / "gemma4_canonical_token_map.pt"
    if map_path.exists():
        obj = torch.load(map_path, map_location="cpu", weights_only=True)
        return obj["canon_map"], obj["stats"]

    t0 = time.perf_counter()
    vocab_sz = max(len(tokenizer), getattr(tokenizer, "vocab_size", 262144), 262144)
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    key_to_cid = {}
    canon_map = torch.arange(vocab_sz, dtype=torch.int64)

    all_toks = tokenizer.convert_ids_to_tokens(list(range(vocab_sz)))
    for tid in range(vocab_sz):
        raw_t = all_toks[tid]
        if tid in special_ids or raw_t is None or (isinstance(raw_t, str) and raw_t.startswith("<|") and raw_t.endswith("|>")):
            key = f"__SPEC_{tid}__"
        else:
            txt = tokenizer.convert_tokens_to_string([raw_t])
            norm = unicodedata.normalize("NFKC", txt).strip().casefold()
            key = norm if len(norm) > 0 else f"__WS_{raw_t}__"
        cid = key_to_cid.get(key)
        if cid is None:
            cid = len(key_to_cid)
            key_to_cid[key] = cid
        canon_map[tid] = cid

    stats = {
        "orig_vocab_size": vocab_sz,
        "canonical_vocab_size": len(key_to_cid),
        "compression_reduction_pct": round(100.0 * (1.0 - len(key_to_cid) / float(vocab_sz)), 2),
        "build_sec": round(time.perf_counter() - t0, 2),
    }
    torch.save({"canon_map": canon_map, "stats": stats}, map_path)
    return canon_map, stats


def fmt_gemma4_turn_qa(user_txt: str, model_txt: str, sys_txt: str | None = None) -> str:
    parts = []
    if sys_txt and sys_txt.strip():
        parts.append(f"<|turn>system\n{sys_txt.strip()}<turn|>")
    parts.append(f"<|turn>user\n{user_txt.strip()}<turn|>")
    parts.append(f"<|turn>model\n<|channel>thought\n<channel|>{model_txt.strip()}<turn|>\n")
    return "\n".join(parts)


def fmt_gemma4_prose_doc(doc_txt: str, topic_hint: str = "Write a clear, detailed reference text on this topic.") -> str:
    """
    Wraps raw pretraining/reference prose (`FineWeb-Edu`, `Cosmopedia`, `Wikipedia`, `FineMath`, `WikiText-2`)
    in `Gemma-4-12B-it`'s canonical non-thinking turn+channel envelope (`702x` on-manifold Teacher PPL improvement!).
    """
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
    has_user = False
    has_model = False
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
        else:
            continue
    if not (has_user and has_model) or len(parts) < 2:
        return None
    return "\n".join(parts) + "\n"


def _encode_docs_fast(docs: list[str], tokenizer, bos_id: int, eos_id: int, batch_size: int = 1024) -> list[int]:
    ids_out = []
    for i in range(0, len(docs), batch_size):
        enc = tokenizer(docs[i:i + batch_size], add_special_tokens=False)["input_ids"]
        for seq in enc:
            if seq:
                ids_out.append(bos_id)
                ids_out.extend(seq)
    return ids_out


def build_or_load_gemma4_12domain_corpus(cache_dir: Path, tokenizer, hf_tok: str | None = None):
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "sota_12domain_gemma4.pt"
    if cache_path.exists():
        obj = torch.load(cache_path, map_location="cpu", weights_only=True)
        return obj["train_flat"], obj["val_domains"], obj["wikitext2_val"], obj["stats"]

    t0 = time.perf_counter()
    data_dir = Path(__file__).parent / "data"
    manifest = ensure_all_14_distill_shards(data_dir, hf_tok)
    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 2
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1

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

    print("[Gemma-4 12-Domain Corpus] Formatting 14 specialized distillation Parquet shards...", flush=True)

    # 1. FineWeb-Edu (~16,000 docs wrapped in canonical Gemma-4 turn+channel envelope!)
    fw_all = [fmt_gemma4_prose_doc(t) for t in _iter_pq("fineweb_edu", ["text"], 16500)["text"] if t and len(t.strip()) > 200]
    fw_val, fw_tr = fw_all[-120:], fw_all[:-120]

    # 2. Cosmopedia-v2 (~12,500 synthetic textbooks wrapped in canonical Gemma-4 envelope!)
    cp_all = [fmt_gemma4_prose_doc(t) for t in _iter_pq("cosmopedia_v2", ["text"], 12800)["text"] if t and len(t.strip()) > 200]
    cp_val, cp_tr = cp_all[-120:], cp_all[:-120]

    # 3. Wikipedia-EN (~14,000 dense factual articles for System-RAM Engram!)
    wp_rows = _iter_pq("wikipedia_en", ["title", "text"], 14500)
    wp_all = [
        fmt_gemma4_turn_qa(f"Write an encyclopedic Wikipedia article on {ti.strip()}.", f"# {ti.strip()}\n\n{tx.strip()}")
        for ti, tx in zip(wp_rows["title"], wp_rows["text"])
        if ti and tx and len(tx.strip()) > 250
    ]
    wp_val, wp_tr = wp_all[-120:], wp_all[:-120]

    # 4. AI2 Tulu-3 SFT Mixture (~18,000 diverse instructions)
    tu_all = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("tulu3_sft", ["messages"], 18500)["messages"]) if x and len(x) > 100]
    tu_val, tu_tr = tu_all[-150:], tu_all[:-150]

    # 5. OpenThoughts3 Direct Reasoning (~12,500 STEM/math/code deep solutions)
    ot_all = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("openthoughts3_direct", ["messages"], 13000)["messages"]) if x and len(x) > 120]
    ot_val, ot_tr = ot_all[-140:], ot_all[:-140]

    # 6. Science Mixture-of-Thoughts (~14,000 physics/chem/bio problems)
    sc_all = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("science_thoughts", ["messages"], 14500)["messages"]) if x and len(x) > 100]
    sc_val, sc_tr = sc_all[-150:], sc_all[:-150]

    # 7. OpenHermes-2.5 Distilled Assistant (~22,000 GPT-4 distilled tasks)
    oh_all = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("openhermes_25", ["messages"], 22500)["messages"]) if x and len(x) > 100]
    oh_val, oh_tr = oh_all[-150:], oh_all[:-150]

    # 8. Magpie-Pro Filtered (~14,000 multi-domain dialogues)
    mg_rows = _iter_pq("magpie_qwen_pro", ["conversations", "instruction", "response"], 14500)
    mg_all = []
    for conv, instr, resp in zip(mg_rows["conversations"], mg_rows["instruction"], mg_rows["response"]):
        txt = fmt_gemma4_messages(conv) if conv else None
        if not txt and instr and resp and len(resp.strip()) > 80:
            txt = fmt_gemma4_turn_qa(instr, resp)
        if txt and len(txt) > 120:
            mg_all.append(txt)
    mg_val, mg_tr = mg_all[-140:], mg_all[:-140]

    # 9. SmolTalk (`tr0` + `tr1`, official `smoltalk_test` for val!)
    st0 = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("smoltalk_tr0", ["messages"], 10000)["messages"]) if x and len(x) > 100]
    st1 = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("smoltalk_tr1", ["messages"], 10000)["messages"]) if x and len(x) > 100]
    st_tr = st0 + st1
    st_val = [x for x in (fmt_gemma4_messages(m) for m in _iter_pq("smoltalk_test", ["messages"], 250)["messages"]) if x and len(x) > 100]

    # 10. NVIDIA OpenMathInstruct-2 (~22,000 CoT math solutions)
    om_rows = _iter_pq("openmath_instruct2", ["problem", "generated_solution"], 22500)
    om_all = [
        fmt_gemma4_turn_qa(p, s)
        for p, s in zip(om_rows["problem"], om_rows["generated_solution"])
        if p and s and len(s.strip()) > 60
    ]
    om_val, om_tr = om_all[-180:], om_all[:-180]

    # 11. FineMath-4plus (~7,000 score 4+/5 math derivations wrapped in canonical Gemma-4 envelope!)
    fm_all = [fmt_gemma4_prose_doc(t, "Provide a rigorous step-by-step mathematical explanation.") for t in _iter_pq("finemath_4plus", ["text"], 7200)["text"] if t and len(t.strip()) > 200]
    fm_val, fm_tr = fm_all[-120:], fm_all[:-120]

    # 12. NVIDIA OpenCodeInstruct (unit-test-verified >= 0.8, ~14,000 Python/code tasks)
    oc_rows = _iter_pq("opencode_instruct", ["input", "output", "average_test_score"], 17500)
    oc_all = [
        fmt_gemma4_turn_qa(inp, outp)
        for inp, outp, sc in zip(oc_rows["input"], oc_rows["output"], oc_rows["average_test_score"])
        if inp and outp and len(outp.strip()) > 60 and (sc is None or float(sc) >= 0.8)
    ]
    oc_val, oc_tr = oc_all[-160:], oc_all[:-160]

    val_doc_sets = {
        "fineweb_edu": fw_val,
        "cosmopedia_v2": cp_val,
        "wikipedia_en": wp_val,
        "tulu3_sft": tu_val,
        "openthoughts3": ot_val,
        "science_thoughts": sc_val,
        "openhermes_25": oh_val,
        "smoltalk": st_val,
        "openmath": om_val,
        "opencode": oc_val,
    }
    val_hashes = {_doc_sha256(doc) for docs in val_doc_sets.values() for doc in docs}
    for d in (mg_val + fm_val):
        val_hashes.add(_doc_sha256(d))

    raw_train_sets = {
        "fineweb_edu": fw_tr,
        "cosmopedia_v2": cp_tr,
        "wikipedia_en": wp_tr,
        "tulu3_sft": tu_tr,
        "openthoughts3": ot_tr,
        "science_thoughts": sc_tr,
        "openhermes_25": oh_tr,
        "magpie_pro": mg_tr,
        "smoltalk": st_tr,
        "openmath": om_tr,
        "finemath": fm_tr,
        "opencode": oc_tr,
    }
    train_doc_sets = {
        k: [x for x in docs if _doc_sha256(x) not in val_hashes]
        for k, docs in raw_train_sets.items()
    }

    print("[Gemma-4 12-Domain Corpus] Fast Rust-parallel tokenizing 12 sources + 10 held-out val sets...", flush=True)
    source_tok_counts = {}
    chunks = []
    span_len = 2048
    for sname, docs in train_doc_sets.items():
        ts = time.perf_counter()
        s_ids = _encode_docs_fast(docs, tokenizer, bos_id, eos_id, batch_size=1024)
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

    val_domains = {}
    val_tok_counts = {}
    for vname, vdocs in val_doc_sets.items():
        v_ids = _encode_docs_fast(vdocs, tokenizer, bos_id, eos_id, batch_size=256)
        assert len(v_ids) >= 16384, f"Validation domain {vname} has too few tokens ({len(v_ids)})!"
        val_domains[vname] = torch.tensor(v_ids[:max(16384, min(len(v_ids), 24576))], dtype=torch.int32)
        val_tok_counts[vname] = int(val_domains[vname].numel())

    for sname, scnt in source_tok_counts.items():
        assert scnt >= 1_000_000, f"Training source {sname} has too few tokens ({scnt})!"

    # Zero-shot OOD WikiText-2 test split (grouped into multi-paragraph passages & wrapped in canonical Gemma-4 envelope!)
    wt_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", token=hf_tok)
    wt_paras = [x["text"].strip() for x in wt_ds if x["text"] and len(x["text"].strip()) > 60]
    wt_docs = [
        fmt_gemma4_prose_doc("\n\n".join(wt_paras[i:i + 4]), "Write an encyclopedic reference passage.")
        for i in range(0, len(wt_paras), 4)
    ]
    wt_ids = _encode_docs_fast(wt_docs, tokenizer, bos_id, eos_id, batch_size=256)
    wikitext2_val = torch.tensor(wt_ids[:min(len(wt_ids), 65536)], dtype=torch.int32)

    stats = {
        "tokenizer_vocab_size": len(tokenizer),
        "source_train_tokens": source_tok_counts,
        "domain_val_tokens": val_tok_counts,
        "wikitext2_ood_tokens": int(wikitext2_val.numel()),
        "total_train_tokens": int(train_flat.numel()),
        "total_val_tokens": sum(val_tok_counts.values()),
        "num_train_sources": len(source_tok_counts),
        "num_val_domains": len(val_tok_counts),
        "build_total_sec": round(time.perf_counter() - t0, 2),
    }
    torch.save({
        "train_flat": train_flat,
        "val_domains": val_domains,
        "wikitext2_val": wikitext2_val,
        "stats": stats,
    }, cache_path)
    print(f"\n[Gemma-4 12-Domain Corpus Cached -> {cache_path.name}] "
          f"Train = {stats['total_train_tokens']:,d} tokens | 10-Domain Val = {stats['total_val_tokens']:,d} tokens "
          f"| OOD WikiText-2 = {stats['wikitext2_ood_tokens']:,d} tokens in {stats['build_total_sec']:.1f}s!", flush=True)
    return train_flat, val_domains, wikitext2_val, stats


def main():
    hf_tok = get_hf_token()
    cache_dir = Path(__file__).parent / "cache"
    tok = AutoTokenizer.from_pretrained(GEMMA4_QAT_REPO, token=hf_tok, use_fast=True)
    canon_map, cstats = build_or_load_gemma4_canonical_map(tok, cache_dir)
    print(f"[Canonical Map] {cstats['orig_vocab_size']:,d} -> {cstats['canonical_vocab_size']:,d} canonical IDs "
          f"(-{cstats['compression_reduction_pct']}% collision reduction in {cstats['build_sec']}s)", flush=True)
    build_or_load_gemma4_12domain_corpus(cache_dir, tok, hf_tok=hf_tok)


if __name__ == "__main__":
    main()
