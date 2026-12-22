"""
training/download_rich_corpus.py
================================
Downloads additional high-density world-knowledge, textbook, encyclopedia, and clean chat
shards into `data/` using parallel threads (reads HF token from C:\\projects\\api\\hf.txt).
Adds ~7.5 GB of rich educational & encyclopedic Parquet shards to double our corpus from
2.41B -> ~5.5B unique high-quality tokens!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
from huggingface_hub import hf_hub_download

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
DATA = REPO / "data"
TOKEN = Path(r"C:\projects\api\hf.txt").read_text(encoding="utf-8").strip().splitlines()[0].strip()

SHARDS = [
    # FineWeb-Edu 10BT sample (high-density web world knowledge & science)
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/001_00000.parquet", DATA / "fineweb_edu"),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/002_00000.parquet", DATA / "fineweb_edu"),
    # Cosmopedia-v2 (synthetic high-density textbooks, stories & explanations)
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00001-of-00104.parquet", DATA / "cosmopedia_v2"),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2/train-00002-of-00104.parquet", DATA / "cosmopedia_v2"),
    # Wikipedia EN (factual encyclopedia)
    ("wikimedia/wikipedia", "20231101.en/train-00001-of-00041.parquet", DATA / "wikipedia_en"),
    ("wikimedia/wikipedia", "20231101.en/train-00002-of-00041.parquet", DATA / "wikipedia_en"),
]


def fetch_one(repo_id: str, filename: str, local_dir: Path) -> str:
    local_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    p = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_dir),
        token=TOKEN,
    )
    sz_mb = Path(p).stat().st_size / (1024 ** 2)
    return f"  OK {repo_id}/{filename} ({sz_mb:.1f} MB in {time.perf_counter()-t0:.1f}s)"


def main():
    print(f"=== Downloading {len(SHARDS)} rich world-knowledge & textbook shards in parallel ===", flush=True)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_one, r, f, d) for r, f, d in SHARDS]
        for fut in as_completed(futs):
            try:
                print(fut.result(), flush=True)
            except Exception as e:
                print(f"  WARN shard failed: {type(e).__name__}: {str(e)[:160]}", flush=True)
    print(f"=== Rich corpus download finished in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
