"""
download_sota_data.py
---------------------
Downloads our full 7-Dataset (>1.6-Billion-token) Specialized SOTA Distillation Corpus
directly into `./data/` (git-ignored) from Hugging Face using parallel connections,
skipping any shards already verified on disk:
  1. `FineWeb-Edu` (`sample/10BT`, ~2.05 GB / ~700M educational web tokens)
  2. `Cosmopedia-v2` (`train-00000`, ~1.12 GB / ~380M synthetic textbook tokens)
  3. `SmolTalk` (`train-00000`, `train-00001`, `test-00000`, ~526 MB / ~180M multi-turn chat tokens)
  4. `Magpie-Qwen2.5-Pro-300K-Filtered` (`train-00000`, Qwen-family Teacher synthetic instruction & reasoning distillation!)
  5. `NVIDIA OpenMathInstruct-2` (`train-00000`, step-by-step Chain-of-Thought math distillation!)
  6. `FineMath-4plus` (`train-00000`, 273 MB highest-grade 4+/5 mathematical & STEM textbook reasoning!)
  7. `NVIDIA OpenCodeInstruct` (`train-00000`, 127 MB synthetic code instruction + explanation + verified solution distillation!)
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import time

from huggingface_hub import HfApi, hf_hub_download
import pyarrow.parquet as pq


def main():
    t0 = time.perf_counter()
    api_key_file = Path(r"C:\projects\api\hf.txt")
    hf_tok = os.environ.get("HF_TOKEN") or (
        api_key_file.read_text(encoding="utf-8").strip() if api_key_file.exists() else None
    )
    data_dir = Path(__file__).parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = data_dir / "manifest.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    api = HfApi(token=hf_tok)
    if "fineweb_edu" in existing and Path(existing["fineweb_edu"]["local_path"]).exists():
        fw_file = existing["fineweb_edu"]["remote_file"]
    else:
        fw_info = api.dataset_info("HuggingFaceFW/fineweb-edu", files_metadata=True)
        sample_10bt = [s.rfilename for s in fw_info.siblings if "sample/10BT" in s.rfilename and s.rfilename.endswith(".parquet")]
        fw_file = sorted(sample_10bt)[0] if sample_10bt else "data/CC-MAIN-2024-10/train-00000-of-00045.parquet"

    targets = [
        ("fineweb_edu",        "HuggingFaceFW/fineweb-edu",                     fw_file),
        ("cosmopedia_v2",      "HuggingFaceTB/cosmopedia-v2",                   "cosmopedia-v2/train-00000-of-00104.parquet"),
        ("smoltalk_tr0",       "HuggingFaceTB/smoltalk",                        "data/all/train-00000-of-00009.parquet"),
        ("smoltalk_tr1",       "HuggingFaceTB/smoltalk",                        "data/all/train-00001-of-00009.parquet"),
        ("smoltalk_test",      "HuggingFaceTB/smoltalk",                        "data/all/test-00000-of-00001.parquet"),
        ("magpie_qwen_pro",    "Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered", "data/train-00000-of-00005.parquet"),
        ("openmath_instruct2", "nvidia/OpenMathInstruct-2",                     "data/train-00000-of-00032.parquet"),
        ("finemath_4plus",     "HuggingFaceTB/finemath",                        "finemath-4plus/train-00000-of-00064.parquet"),
        ("opencode_instruct",  "nvidia/OpenCodeInstruct",                       "data/train-00000-of-00050.parquet"),
    ]

    print(f"Ensuring all 9 specialized SOTA distillation Parquet shards exist in {data_dir} ...", flush=True)

    def _dl(item):
        tag, repo, rfile = item
        ts = time.perf_counter()
        if tag in existing and Path(existing[tag]["local_path"]).exists():
            p = Path(existing[tag]["local_path"])
            pf = pq.ParquetFile(p)
            cols = pf.schema_arrow.names
            return tag, repo, rfile, str(p), existing[tag]["size_mb"], existing[tag]["num_rows"], cols, 0.0, True
        out_p = hf_hub_download(
            repo_id=repo, filename=rfile, repo_type="dataset",
            local_dir=str(data_dir / tag), token=hf_tok,
        )
        p = Path(out_p)
        mb = p.stat().st_size / (1024 ** 2)
        pf = pq.ParquetFile(p)
        nrows = pf.metadata.num_rows
        cols = pf.schema_arrow.names
        return tag, repo, rfile, str(p), mb, nrows, cols, time.perf_counter() - ts, False

    manifest = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_dl, t) for t in targets]
        for f in as_completed(futs):
            tag, repo, rfile, local_p, mb, nrows, cols, sec, cached = f.result()
            status = "CACHED" if cached else f"{sec:5.1f}s"
            print(f"  [{status:6s}] {tag:19s} | {mb:7.1f} MB | {nrows:9,d} rows | cols={cols}", flush=True)
            manifest[tag] = {
                "repo": repo, "remote_file": rfile, "local_path": local_p,
                "size_mb": round(mb, 2), "num_rows": nrows, "columns": cols,
            }

    tot_mb = sum(x["size_mb"] for x in manifest.values())
    tot_rows = sum(x["num_rows"] for x in manifest.values())
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"\n=== ALL 9 SHARDS READY in {time.perf_counter()-t0:.1f}s: {tot_mb:,.1f} MB ({tot_rows:,d} rows) -> {manifest_path} ===", flush=True)


if __name__ == "__main__":
    main()
