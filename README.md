# On-Demand Construct Model (ODM) — Multi-Book Monarch

**On-the-Spot Layer Reconstruction Transformer**: instead of storing $N$ separate dense layer weight matrices in memory, ODM stores $K \ll N$ shared **Master Books** (`L_0 .. L_{K-1}`) plus $N$ tiny `I + Δ` block-diagonal **Lenses** (`A_l, B_l, C_l, D_l`) and constructs each layer on demand:

$$W_l = A_l \, L_{b(l)} \, B_l^\top + C_l \, \mathrm{roll}(L_{b(l)}) \, D_l^\top, \qquad A_l = I + \Delta_{A,l}, \; B_l = I + \Delta_{B,l}$$

Applied to **`Qwen/Qwen3-0.6B`** (`28` layers, `840.0 MB` BF16 layer weights):
- **Group-64 `INT4` Master-Book QAT (`QAT_B4_L4`, `37.21 MB` `.pt` file = `22.71×` smaller than `840.0 MB`):**
  - **`17.32` 7-domain PPL** (`3.31` `OpenCode`, `5.12` `OpenMath`, `9.16` `Magpie-Qwen`, `15.43` `SmolTalk`, `44.05` `Cosmopedia`) and **`65.50%` Top-1 / `86.69%` Top-5** Teacher agreement (`70.58%` zero-shot Top-5 on unseen `WikiText-2`).
- **`PTQ_B8_L4` (`INT8` Books + `INT4` Lenses, `65.43 MB` `.pt` file = `12.88×` smaller):**
  - **`16.71` (`BF16`) / `16.91` (`65.43 MB` `PTQ_B8_L4`)** 7-domain PPL vs Teacher `5.61` (`1.2%` quantization gap) and **`65.92%` Top-1 / `86.91%` Top-5** Teacher agreement.
- **Locked V9.1 Upgrade (`0 MB`-VRAM DeepSeek `Engram` / Qwen4 `PLE` System-RAM Fact Dictionary + Folded SVD MLP Residuals + `QAT_B4_L4`):**
  - Pairs a **`45.35 MB` raw `INT4` Brain (`18.52×` smaller)** with an **`8.50 MB` `INT4` System-RAM N-Gram Table (`0 bytes` permanent GPU VRAM**: `-27.39%` canonical tokenizer compression + `8`-head collision-canceling prime hashes + $\bar{q}_t^\top \bar{k}_t$ dot-product collision gate + Layer-2 causal `Conv1D`), accelerating Step-2,000 convergence by **`-20.9%` (`86.45 → 68.41` PPL)** and beating unquantized `BF16` V8 by Step 3,000 (`44.62` vs `44.99` `BF16`; `5.73` `OpenCode` & `8.27` `OpenMath` already in `4-bit`).
- **Throughput (Dual AMD Radeon RX 9070 XT, Windows ROCm 10.0):**
  - **Distillation Training (`Qwen3-0.6B`):** **`8,841 tok/s` steady / `8,706 tok/s` overall** (including `176` HIP-Graphed `B = 16` On-Policy rollouts) at `7.32–8.11 GiB` VRAM per GPU (`3.49e-10` cross-GPU FP32 parameter diff across `659.6M` audited numbers).
  - **ROCm HIP-Graph Generation (`MonarchHipGraphGenerator`):** **`92.2×` speedup** over HuggingFace `.generate()` (`64/64` exact greedy token parity): **`230.7 tok/s` (`B=1`)**, **`2,467.2 tok/s/GPU` (`B=16`)**, and **`4,779.5 tok/s` on 1 GPU / `9,558.9 tok/s` across 2 GPUs (`B=64`)** at `7.71 GiB` VRAM.

Applied to **`google/gemma-4-12B-it-qat-w4a16-ct`** (`48` layers, `262,144`-word vocab, `20,791.5 MB` BF16 layer weights → **`620.42 MB` raw `INT4` ODM V9.1 Brain [`33.51×` smaller; `656.81 MB` `.pt` file]** + **`34.0 MB` `1,048,576`-slot `0`-VRAM System-RAM Engram**):
- **2-GPU Whole-Layer Split Wave-1F1B (`GPU 0: L0..23`, `GPU 1: L24..47`, `0` tensor parallelism, `0` P2P):**
  - **Throughput:** **`525.8 tok/s` (`ga=8`) / `568.3 tok/s` live (`ga=12`, `24,576` tok/step) end-to-end**, **`709.8 tok/s` steady-state wave** (`6.31T–8.52T param-tok/s` — `1.19×–1.61×` more matrix math/s than `Qwen3-0.6B`!) at **`9.91 / 9.23 GiB` VRAM** and **`18.1 GiB` RAM/worker**.
  - **Stack:** `674` C++ fused `F.rms_norm`s (`autocast(enabled=False)`), **`96` ROCm HIP Graphs (`torch.cuda.CUDAGraph`, `2.00 MiB` pool, `0.00000000` diff vs Eager)**, `Wave-K=2` layer-outer bundling, `8`-slot shared-RAM ring, Stage-1 drain D2H overlap, and GPU-accelerated Group-64 `INT4` QAT.
  - **7/7 Invariant & `1.31B`-Number Audit:** `0.00000000` 2-stage split diff, `328/328` HIP-Graphed matrices (`max_err = 0.00195`), `60/60` grad cosines (`min_cos = 0.999422`), `0.00000000` `INT4` round-trip error, and **`1,310,689,024` numbers scanned → `NaN=0, Inf=0, zero_std=0, corrupted=False`**.
  - **Live 1,000-Step Run (`24.58M` tokens):** `full_2gpu_v9_1_25m` currently running (`gemma4_12b_live_full_2gpu_v9_1_25m.json`) with automatic periodic `best`/`last` `620.42 MB` `INT4` checkpointing every `100` steps.

---

## Repository Structure (Latest Optimized Production Stack)

- **[`distill_gemma4_12b.py`](distill_gemma4_12b.py)**, **[`odm_gemma4_12b_v9_1.py`](odm_gemma4_12b_v9_1.py)**, & **[`gemma4_12b_data_prep.py`](gemma4_12b_data_prep.py)** — **`20×` Scale-Up to `Gemma-4-12B` (`620.42 MB` `INT4`, `33.51×` smaller)**: 2-GPU whole-layer split Wave-1F1B pipeline (`GPU 0: L0..23 Books 0..1` | `GPU 1: L24..47 Books 2..3`), `96` ROCm HIP Graphs, `674` fused `F.rms_norm`s, fused `[Teacher; Student]` `262k` softcap-30 Union-KL, `192,308`-ID canonical map (`-26.64%`), and `143.71M`-token 12-domain distillation corpus.
- **[`odm_v9_1_deepseek_engram.py`](odm_v9_1_deepseek_engram.py)**, **[`odm_v9_engram_asym_qat.py`](odm_v9_engram_asym_qat.py)**, & **[`run_v9_experiments.py`](run_v9_experiments.py)** — **LOCKED FINAL V9.1 ARCHITECTURE & GROUP-64 `INT4` QAT STACK**: `K = 4` Master Books + wider `16×16`/`32×32` MLP Lenses + Folded SVD MLP Fact Residuals (`0` extra GEMMs) + `0 MB`-VRAM Collision-Immune System-RAM Engram (Tokenizer Canonicalizer + `8`-Head Prime Hashes + $\bar{q}_t^\top \bar{k}_t$ Dot-Product Collision Gate + Layer-2 `Conv1D`) + bit-exact Group-64 `INT4` Straight-Through QAT (`37.21 MB` [`22.71×`] on V8; `45.35 MB` Brain + `8.50 MB` RAM Engram on V9.1) + `V9_1HipGraphGenerator`.
- **[`odm_monarch_core.py`](odm_monarch_core.py)** — Core `I + Δ` Multi-Book Monarch bank (`SafeFastMonarchBank`), activation-covariance & `Stage-1B` spectral warm-start, 3-tier `Disk → <=40 GB int32 RAM → Pinned → GPU` data streamers, `FP32` & **`65.43 MB` bit-packed `PTQ_B8_L4`** (`INT8` books + `2×INT4`-per-`uint8` lenses + `BF16` scales) checkpoint exporters/loaders, and Teacher agreement / inner-book telemetry helpers.
- **[`pilot_v7_fused_dual.py`](pilot_v7_fused_dual.py)** — Optimized **Fused-Slab (`QKV` + `GateUp`) + `14×` Shape-Bundled Async Backward + C++ Fused AdamW + Isolated-Process Zero-P2P Shared-RAM Exact-DDP Dual-GPU Engine** (`V7BundledAsyncEngine`) with `659.6M`-number numerical integrity verification.
- **[`fast_monarch_gen.py`](fast_monarch_gen.py)** — **`92.2×` ROCm HIP-Graph Concurrent Generator (`MonarchHipGraphGenerator`)** + single-kernel C++ `F.rms_norm` & native GQA `enable_gqa=True` SDPA patchers.
- **[`distill_v8_full.py`](distill_v8_full.py)** — **Production V8 8-Source SOTA Distiller**: end-to-end Dual-GPU curriculum builder (`96.45M` SHA-256-deduplicated tokens), Union `(Teacher Top-64 ∪ Student Top-64)` Forward-KL → Low-LR Reverse-JSD (`GKD`), bounded 8-layer Cosine + Huber loss, HIP-Graphed `B = 16` On-Policy rollouts, `--resume` support, and 7-domain + OOD evaluation suite.
- **[`download_sota_data.py`](download_sota_data.py)** — Parallel 9-shard specialized SOTA distillation dataset downloader (`FineWeb-Edu`, `Cosmopedia-v2`, `SmolTalk`, `Magpie-Qwen2.5-Pro`, `NVIDIA OpenMathInstruct-2`, `FineMath-4plus`, `NVIDIA OpenCodeInstruct`).
- **Documentation & Benchmarks:**
  - **[`PAPER_DRAFT.md`](PAPER_DRAFT.md)** — Working paper draft (`v0.3`) covering `Qwen3-0.6B` (`V8/V9/V9.1`) and `Gemma-4-12B` (`620.42 MB` `INT4`, `33.51×` smaller).
  - **[`REPORT.md`](REPORT.md)** — Full mathematical formulation, architecture evolution, capacity & quantization proofs, and final `Qwen3-0.6B` + `Gemma-4-12B` benchmark tables.
  - **[`CHAIN_OF_THOUGHTS.md`](CHAIN_OF_THOUGHTS.md)** — Research decision tree documenting every hypothesis, dead branch, and verified systems/distillation breakthrough.
  - **[`TRAINING_RECIPE.md`](TRAINING_RECIPE.md)** — Locked Windows ROCm 10.0 Dual RX 9070 XT (`gfx1201`) training & HIP-Graph generation recipe (including Section 6: `Gemma-4-12B` 2-GPU Whole-Layer Split Wave-1F1B).
  - **[`gemma4_12b_smoke_audit.json`](gemma4_12b_smoke_audit.json)**, **[`gemma4_12b_tuning_grid.json`](gemma4_12b_tuning_grid.json)**, & **[`gemma4_12b_result_pilot_2gpu_v9_1.json`](gemma4_12b_result_pilot_2gpu_v9_1.json)** — Complete `Gemma-4-12B` 7-invariant audit, 12-config tuning progression, and 32-step pilot telemetry.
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

# 4. Gemma-4-12B (620.42 MB INT4, 33.51x smaller) 7-invariant audit & 2-GPU Wave-1F1B distillation
python distill_gemma4_12b.py --mode smoke_audit --vram_cap_gb 13.4
python distill_gemma4_12b.py --mode train --tag full_2gpu_v9_1_25m --steps 1000 --qat_last_steps 200 --micro_batch 2 --seq_len 1024 --grad_accum 12 --cpu_threads 12 --eval_every 100
```
