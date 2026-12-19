# On-Demand Construct Model (ODM) — Multi-Book Monarch

**On-the-Spot Layer Reconstruction Transformer**: instead of storing $N$ separate dense layer weight matrices in memory, ODM stores $K \ll N$ shared **Master Books** (`L_0 .. L_{K-1}`) plus $N$ tiny `I + Δ` block-diagonal **Lenses** (`A_l, B_l, C_l, D_l`) and constructs each layer on demand:

$$W_l = A_l \, L_{b(l)} \, B_l^\top + C_l \, \operatorname{roll}(L_{b(l)}) \, D_l^\top, \qquad A_l = I + \Delta_{A,l}, \; B_l = I + \Delta_{B,l}$$

Applied to **`Qwen/Qwen3-0.6B`** (`28` layers, `840.0 MB` BF16 layer weights → **`K = 4` `INT8` Master Books + `28` `INT4` `Δ`-Lenses = `65.43 MB` bit-packed `PTQ_B8_L4` [`12.88×` smaller]**):
- **Accuracy (`12,000` steps / `98.30M` tokens across 8 specialized distillation datasets):**
  - **`16.71` (`BF16`) / `16.91` (`65.43 MB` `PTQ_B8_L4`)** 7-domain geometric-mean perplexity vs Teacher `5.61` (**only `1.2%` quantization gap**; `3.37` `OpenCode`, `5.36` `OpenMath`, `9.39` `Magpie-Qwen`, `15.15` `SmolTalk`).
  - **`65.92%` Top-1 / `86.91%` Top-5** exact next-token agreement with `Qwen3-0.6B` across `114,632` unseen validation tokens (`151,936`-token vocabulary), plus strong zero-shot OOD generalization on unseen `WikiText-2/103` (`70.02%` Top-5).
- **Throughput (Dual AMD Radeon RX 9070 XT, Windows ROCm 10.0):**
  - **Distillation Training:** **`8,841 tok/s` steady / `8,706 tok/s` overall** (including `176` HIP-Graphed `B = 16` On-Policy rollouts) at `7.32–8.11 GiB` VRAM per GPU (`3.49e-10` cross-GPU FP32 parameter diff across `659.6M` audited numbers).
  - **ROCm HIP-Graph Generation (`MonarchHipGraphGenerator`):** **`92.2×` speedup** over HuggingFace `.generate()` (`64/64` exact greedy token parity): **`230.7 tok/s` (`B=1`)**, **`2,467.2 tok/s/GPU` (`B=16`)**, and **`4,779.5 tok/s` on 1 GPU / `9,558.9 tok/s` across 2 GPUs (`B=64`)** at `7.71 GiB` VRAM.

---

## Repository Structure (Latest Optimized Production Stack)

- **[`odm_monarch_core.py`](odm_monarch_core.py)** — Core `I + Δ` Multi-Book Monarch bank (`SafeFastMonarchBank`), activation-covariance & `Stage-1B` spectral warm-start, 3-tier `Disk → <=40 GB int32 RAM → Pinned → GPU` data streamers, `FP32` & **`65.43 MB` bit-packed `PTQ_B8_L4`** (`INT8` books + `2×INT4`-per-`uint8` lenses + `BF16` scales) checkpoint exporters/loaders, and Teacher agreement / inner-book telemetry helpers.
- **[`pilot_v7_fused_dual.py`](pilot_v7_fused_dual.py)** — Optimized **Fused-Slab (`QKV` + `GateUp`) + `14×` Shape-Bundled Async Backward + C++ Fused AdamW + Isolated-Process Zero-P2P Shared-RAM Exact-DDP Dual-GPU Engine** (`V7BundledAsyncEngine`) with `659.6M`-number numerical integrity verification.
- **[`fast_monarch_gen.py`](fast_monarch_gen.py)** — **`92.2×` ROCm HIP-Graph Concurrent Generator (`MonarchHipGraphGenerator`)** + single-kernel C++ `F.rms_norm` & native GQA `enable_gqa=True` SDPA patchers.
- **[`distill_v8_full.py`](distill_v8_full.py)** — **Production V8 8-Source SOTA Distiller**: end-to-end Dual-GPU curriculum builder (`96.45M` SHA-256-deduplicated tokens), Union `(Teacher Top-64 ∪ Student Top-64)` Forward-KL → Low-LR Reverse-JSD (`GKD`), bounded 8-layer Cosine + Huber loss, HIP-Graphed `B = 16` On-Policy rollouts, `--resume` support, and 7-domain + OOD evaluation suite.
- **[`download_sota_data.py`](download_sota_data.py)** — Parallel 9-shard specialized SOTA distillation dataset downloader (`FineWeb-Edu`, `Cosmopedia-v2`, `SmolTalk`, `Magpie-Qwen2.5-Pro`, `NVIDIA OpenMathInstruct-2`, `FineMath-4plus`, `NVIDIA OpenCodeInstruct`).
- **Documentation & Benchmarks:**
  - **[`REPORT.md`](REPORT.md)** — Full mathematical formulation, architecture evolution, capacity & quantization proofs, and final `12,000`-step (`98.30M`-token) benchmark tables.
  - **[`CHAIN_OF_THOUGHTS.md`](CHAIN_OF_THOUGHTS.md)** — Research decision tree documenting every hypothesis, dead branch, and verified systems/distillation breakthrough.
  - **[`TRAINING_RECIPE.md`](TRAINING_RECIPE.md)** — Locked Windows ROCm 10.0 Dual RX 9070 XT (`gfx1201`) training & HIP-Graph generation recipe.
  - **[`distill_v8_full_sota8_full_12k_k4b8.json`](distill_v8_full_sota8_full_12k_k4b8.json)** & **[`fast_monarch_gen_bench.json`](fast_monarch_gen_bench.json)** — Complete `12,000`-step distillation telemetry and HIP-Graph concurrency benchmark JSONs.

---

## Quick Start (Windows ROCm / RDNA4 `gfx1201`)

Always enable `TORCH_BLAS_PREFER_HIPBLASLT=1` to unlock RDNA4 WMMA matrix cores (`17×` BF16 GEMM speedup):

```powershell
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:PYTORCH_HIP_ALLOC_CONF = "garbage_collection_threshold:0.8,max_split_size_mb:128"

# 1. Download the 9 specialized SOTA distillation shards into ./data/
python download_sota_data.py

# 2. Run full Dual-GPU 8-source SOTA distillation (spawns isolated GPU 0 & GPU 1 workers under a Job Object)
python distill_v8_full.py --gpus 2 --steps 12000 --eval_every 1000 --tag sota8_full_12k_k4b8

# 3. Benchmark 92.2x ROCm HIP-Graph concurrent generation (B = 1..64)
$env:HIP_VISIBLE_DEVICES = "0"
python fast_monarch_gen.py
```
