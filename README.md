# On-Demand Construct Model (ODM) — `V14 Standalone` Pure-`BF16` FuncGen (`V3b` Latest Release)

> **Latest Release: `ODM V14 Standalone` (`V3b` + Masked Chat SFT + Native Fused RDNA4 `hiprtc` Unpack Kernel — 100% Teacher-Free Pure-`BF16` LM, `169.63 MB` Total Standalone / `79.38 MB` 32-Layer FuncGen Body [`7.94×` smaller than `630 MB` dense], Zero Quantization)** — Pretrained from scratch on **`500.04M` tokens** (`15,260` steps, 13 domains) at **`24,537 tok/s`** (`+83%` over V1, `8.89 GiB` VRAM/GPU, **`CrossGPU_Diff = 0.00e+00`**, **`NaN = 0`**, **`reload_diff = 0.0`**) reaching **`7.617` 5-Domain Val PPL** (`opencode = 2.286`, `openmath = 2.761`, `smoltalk = 5.763`, `cosmopedia = 19.165`, `fineweb = 36.773`), then **Assistant-Only Masked ChatML SFT** (`24,000` clean chats, `26,060 tok/s`, `Chat-Val PPL 8.347 → 7.723`). With our **native fused RDNA4 (`gfx1201`) HIP C++ unpack kernel (`hip_v14_fused_unpack.py`, `330 µs/layer` = `6.8×` faster than eager!)**, **V14 BEATS dense HF `SmolLM2-360M-Instruct` (`724 MB`) on BOTH speed AND VRAM** at `B=1` (**`72.2` vs `53.1 tok/s`, `+36%`**, `0.484` vs `0.769 GiB`), `B=64` (**`3,642` vs `3,353 tok/s`, `+8.6%`**, `-39%` VRAM), `B=512` (**`15,948` vs `15,475 tok/s`**, `-356 MB` VRAM), and **`B=1,024` (`20,089.3` vs `16,640.4 tok/s` = `+20.7%` FASTER & `-781 MB` LESS VRAM!)** — while holding **only 1 layer (`19.7 MB`)** in VRAM at a time!

**V14 Pure-`BF16` On-Demand Functional Reconstruction Equation (`Scalar 3-Base Soft-Mix + 8×8 Monarch Adapters + Folded r=16 Per-Layer SVD`):**

$$W_l = A_l \Big(\sum_{k=1}^{3} \alpha_{l,k} B_k\Big) B_l^\top + C_l \,\mathrm{roll}\!\Big(\sum_{k=1}^{3} \beta_{l,k} B_k\Big) D_l^\top + U_l V_l, \qquad A_l = I + \Delta_{A,l}, \; B_l = I + \Delta_{B,l}$$

- **Active Clean Root Stack (`archive/` holds all 23 retired V1–V13 & early V14 scripts):**
  - **[`hip_v14_fused_unpack.py`](hip_v14_fused_unpack.py)** — Native RDNA4 (`gfx1201`) fused HIP C++ unpack kernel compiled at runtime via bundled `hiprtc0715.dll` + `.hsaco` disk cache (`~2 ms` reload, zero MSVC/Triton needed): **`330 µs/layer` (`10.40 ms` for all 32 layers vs `70.79 ms` eager = `6.8×` faster)**, `cos = 0.999992`.
  - **[`odm_v14_standalone.py`](odm_v14_standalone.py)**, **[`odm_v14_standalone_v2.py`](odm_v14_standalone_v2.py)**, & **[`odm_v14_standalone_v3.py`](odm_v14_standalone_v3.py)** — Standalone Teacher-free pure-`BF16` V14 model (`Sandwich Post-Sublayer RMSNorms + Per-Head QK-Norm`, `1×/step` cached dense `w_cache` + `PrecastAll` `bases`/`norms`/`embed`, fused analytical CE+z-loss) + **`V14HipGraphGenerator`** (zero-copy pure-`BF16` loader, built-in ChatML `chat()` with `<|im_end|>` stopping, auto-switching `vector_first` HIP Graph / fused-HIP 1-layer-at-a-time decode, optional `kv_dtype="fp8"` & `prefetch_next_layer=True`).
  - **[`pretrain_v14_standalone_v3.py`](pretrain_v14_standalone_v3.py)** *(with shared utilities in [`pretrain_v14_standalone.py`](pretrain_v14_standalone.py))* & **[`sft_v14_chat.py`](sft_v14_chat.py)** — **`24,537–26,060 tok/s`** Dual-GPU Exact-DDP pretrainer & assistant-only masked ChatML SFT (`8.70–8.89 GiB` VRAM/GPU, `45 GiB` Job-Object RAM cap, bounded pinned prefetcher, L3-tiled 20-thread sync, `evaluate_5dom_fast`, stateful `opt.pt` + `--resume_opt`).
  - **[`eval_v14_standalone.py`](eval_v14_standalone.py)**, **[`eval_v14_vs_smollm2_10chat.py`](eval_v14_vs_smollm2_10chat.py)**, **[`bench_v14_vs_hfsmol_inference.py`](bench_v14_vs_hfsmol_inference.py)**, **[`audit_v14_standalone.py`](audit_v14_standalone.py)**, & **[`pack_v14_full_dataset.py`](pack_v14_full_dataset.py)** — Standalone HIP-Graph evaluator, 2-GPU 10-prompt chat duel, 2-GPU `B = 1..1,024` max-concurrency inference benchmark, 7-point pre-flight audit, and `2.41B`-token 13-domain `uint16` memmap packer.
  - **[`V14_ISSUES_AND_FIXES.md`](V14_ISSUES_AND_FIXES.md)** — Complete log of every V14 issue & fix (Phase 1 → Test 1–3 → V1 → V2 → V3b → Zero-Copy Inference & `B >= 64` 1-Layer Decode).

### V14 Standalone Final Results (`169.63 MB` Pure `BF16`, ZERO Teacher, ZERO Quantization)

| Stage / Benchmark | Metric | ODM V14 Standalone (`169.6 MB`) | HF `SmolLM2-360M-Instruct` (`724 MB`) |
| :--- | :--- | :---: | :---: |
| **Pretraining (`500.04M` tok, 13 dom)** | 5-Domain Val PPL (`opencode` / `openmath`) | **`7.617`** (`2.286` / `2.761`) @ `24,537 tok/s` | `4,000,000M` (4T) tokens |
| **ChatML SFT (`24k` clean chats)** | Held-Out Chat-Val PPL | **`8.347 → 7.723`** @ `26,060 tok/s` (`8.70 GiB`) | — |
| **Inference `B = 1` (Single Chat)** | Speed / Peak VRAM (`vector_first` HIP Graph) | **`72.2 tok/s`** \| **`0.484 GiB`** (**`+36%` faster, `-37%` VRAM!**) | `53.1 tok/s` \| `0.769 GiB` |
| **Inference `B = 64` Concurrent** | Speed / Peak VRAM (Fused HIP 1-layer `330 µs/L`) | **`3,641.6 tok/s`** \| **`0.740 GiB`** (**`+8.6%` faster, `-39%` VRAM!**) | `3,353.0 tok/s` \| `1.215 GiB` |
| **Inference `B = 256` Concurrent** | Speed / Peak VRAM (Fused HIP 1-layer `330 µs/L`) | `11,182.4 tok/s` \| **`2.155 GiB`** (`95%` speed, `-419 MB` VRAM) | `11,759.4 tok/s` \| `2.574 GiB` |
| **Inference `B = 512` Concurrent** | Speed / Peak VRAM (Fused HIP 1-layer `330 µs/L`) | **`15,948.4 tok/s`** \| **`4.036 GiB`** (**`+3.1%` faster, `-356 MB` VRAM!**) | `15,475.4 tok/s` \| `4.392 GiB` |
| **Inference `B = 1,024` Concurrent** | Speed / Peak VRAM (Fused HIP 1-layer `330 µs/L`) | **`20,089.3 tok/s`** \| **`7.238 GiB`** (**`+20.7%` FASTER, `-781 MB` VRAM!!**) | `16,640.4 tok/s` \| `8.019 GiB` |
| **Inference `B = 2,048` (1× GPU 0, BF16 KV)** | Speed / Peak VRAM (`14.5 GiB` cap, 512-slice prefill) | **`13,715.0 tok/s`** \| **`13.653 GiB`** (**PASS!**) | **OOM** (`>14.43 GiB` cap, even w/ chunked static KV!) |
| **Inference `B = 2,048` (1× GPU 0, 8-bit FP8 KV\*)** | Speed / Peak VRAM (Fused HIP 1-layer + `fp8` KV) | `15,287.4 tok/s` \| **`7.422 GiB`** (`-296 MB`) | `16,817.5 tok/s` \| `7.718 GiB` |
| **Inference `B = 3,072` (1× GPU 0, 8-bit FP8 KV\*)** | Speed / Peak VRAM (Fused HIP 1-layer + `fp8` KV) | **`15,693.1 tok/s`** \| **`10.794 GiB`** (`93.4%` speed, `-224 MB`) | `16,807.0 tok/s` \| `11.018 GiB` |
| **Inference `B = 3,584` (1× GPU 0, 8-bit FP8 KV\*)** | Speed / Peak VRAM (Fused HIP 1-layer + `fp8` KV, max 1-GPU!) | **`15,384.9 tok/s`** \| **`12.480 GiB`** (`91.7%` speed, `-225 MB`) | `16,782.0 tok/s` \| `12.705 GiB` |

*\*Note: For `B >= 2,048` max-concurrency sweeps (`v14_vs_hfsmol_kv8_bench.json`), **both** models switched KV cache from `BF16` (`6.25 MB/user`) to **8-bit `FP8 E4M3` (`3.125 MB/user`)** to stay inside the single-GPU `13.6 GiB` WDDM-safe VRAM cap (`B = 4,096` hits the `13.6 GiB` cap on both models). Model weights remain 100% pure `BF16`.*

---

### Previous Milestone Archive (`V1–V13`, Scripts Preserved in [`archive/`](archive/))

> **`ODM V13` (`google/gemma-4-E2B-it` → `381.83 MB` Group-64 `INT4` `.pt`, `21.12×` smaller — Full `4,400`-Step / `144.18M`-Token 12-Domain Run Completed)** — **`57.644` 10-Domain GeoMean PPL (`L=512`) / `50.750` (`L=1024`, beating V12's `51.899`)**, **`85.06%` Top-5 / `63.08%` Top-1 (`63.13%` peak) exact Teacher agreement across a `262,144`-token vocabulary** (`+6.43%` Top-5 & `+7.65%` Top-1 over V12), **`960.212` (`L=512`) / `701.089` (`L=1024`) Zero-Shot OOD `WikiText-2` PPL (`77.76%–77.98%` Top-5)**, **`4.20` (`L=1024`) / `4.93` (`L=512`) `OpenCode` PPL**, **`6.25` (`L=1024`) / `6.82` (`L=512`) `OpenMath` PPL**, **`0.000` disk-unpacked `INT4` reload parity**, **`18/18` clean `752,491,776`-parameter numerical audits (`NaN=0, Inf=0, ZeroStd=0`)**, and **`6,041 tok/s` peak (`5,954 tok/s` QAD bench / `5,560 tok/s` incl. on-policy GKD / `5,257 tok/s` incl. live 4-bit QAD)** on a single `NVIDIA A100-SXM4-40GB` at **`28.82 / 39.49 GiB` VRAM** (`100%` GPU-resident, zero disk cache).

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
  - **Standalone NVIDIA Colab (`G4 96GB / A100 / L4`) Stack (`V11`, [`colab_nvidia/`](colab_nvidia/)):** Native CUDA Graphs, `scaled_1b` / `scaled_1.7b` Student presets, fused GPU AdamW / PagedAdamW8bit, and `RLIMIT_AS` RAM guard.

Applied to **`google/gemma-4-E2B-it`** (**`V12` Latest Production Stack**: `35` hybrid layers [`28` sliding `w=512` + `7` global, `20` KV-shared layers from `L13`/`L14`], `262,144`-word vocab, `8,060.24 MB` non-vocab BF16 Teacher → **`381.82 MB` Group-64 `INT4` `.pt` [`21.12×` smaller]**):
- **Dual-GPU Zero-P2P Exact-DDP + RDNA4 Per-Channel `FP8` Teacher + `rolling_3slot` Async Prefetch Arena:**
  - **Throughput:** **`2,415.7 tok/s` steady (`2,422 tok/s` peak, `5.19×` speedup)** at `mb = 8` per GPU (`16` concurrent `L = 512` sequences, `32,768 tok/step`), **`GPU 0 = 9.35 GiB`**, **`Display GPU 1 = 8.93 GiB`** (zero WDDM paging), and **`39.35 GiB` total System RAM** under a Win32 `45.0 GiB` Job-Object hard cap.
  - **Architecture Surgery:** Drops `4.375 GiB` unigram PLE from the Student (`get_per_layer_inputs -> None`, compressed to a single `2.19 GiB` Shared-RAM `INT8` table for the Teacher at **`0.00 GiB` GPU VRAM**), fine-tunes E2B's built-in `20.92 MB` `INT4` Context-PLE, protects all `15` Zone-1 `1-KV-head` `(k_proj, v_proj)` incl. KV-sharing sources `L13` & `L14` (`7.17 MB` `INT4`), captures `70` ROCm HIP Graphs (`35` construct + `35` backward), runs `100%` mask-free causal SDPA at `L = 512`, and executes 50/50 sharded C++ AVX-512 `AdamW(fused=True)` + per-evaluation `752.58M`-number internal numerical audits.
  - **7/7 Invariant Audit ([`gemma4_e2b_smoke_audit.json`](gemma4_e2b_smoke_audit.json)):** `0` spurious `<|channel>thought\n<channel|>` tags (`206,488` stripped), `0.995225` `FP8`-vs-`BF16` Teacher cosine, `0.0` `cached_35`-vs-`rolling_3slot` diff, `0.999992` / `0.999984` `L13`/`L14` checkpointed KV grad cosines, `0.999929` KV-cached decode cosine, `0.0` `INT4` export→reload diff, and **`0.0` (`0.00e+00`) cross-GPU drift across all `752,491,776` Student numbers**.
- **100% GPU-Resident Zero-Cache `V13` NVIDIA (`A100 40/80GB` / `Colab G4 96GB`) Stack & Full `144.18M`-Token Run ([`colab_nvidia/odm_gemma4_e2b_g4.py`](colab_nvidia/odm_gemma4_e2b_g4.py), [`colab_nvidia/distill_gemma4_e2b_g4.py`](colab_nvidia/distill_gemma4_e2b_g4.py)):**
  - **Throughput (`A100-SXM4-40GB`, `28.82 / 39.49 GiB` VRAM):** **`6,041 tok/s` peak (`5,954.0 tok/s` Test-3 QAD audit, `6,966 tok/s` Stage-1 warm-start, `5,560 tok/s` steady incl. on-policy GKD rollouts, `5,257 tok/s` steady incl. live 4-bit ParetoQ QAD)** — **`2.65×` faster than Dual RX 9070 XT** via `70` native CUDA Graphs (`cached_35`), `32`-sequence (`16,384`-tok) concurrent Teacher batches, `0.04 ms` GPU-resident `INT8` Teacher PLE, pre-dequantized `BF16` `262k` shared vocab, pure-`BF16` Top-64 Union-KL (`533 → 140.8 ms`), and zero-sync fused-lens GPU 5-step Newton-Schulz Muon (`191 ms/step`).
  - **Final `4,400`-Step (`144.18M`-Token, 12-Domain) Unpacked `381.83 MB` `INT4` Results ([`colab_nvidia/gemma4_e2b_a100_train_telemetry.json`](colab_nvidia/gemma4_e2b_a100_train_telemetry.json), [`colab_nvidia/gemma4_e2b_v13_final_audit.json`](colab_nvidia/gemma4_e2b_v13_final_audit.json)):** **`57.644` 10-Domain GeoMean PPL (`L=512`) / `50.750` (`L=1024`)**, **`85.06%` Top-5 / `63.08%` Top-1 (`63.13%` peak) `262k`-vocab Teacher agreement**, **`960.212` (`L=512`) / `701.089` (`L=1024`) OOD `WikiText-2` PPL (`77.76%` Top-5)**, **`0.000` disk-unpacked `INT4` parity**, and **`18/18` corruption-free `752,491,776`-number audits**.

---

## Repository Structure (Latest Optimized Production Stack — `V13`)

- **[`colab_nvidia/distill_gemma4_e2b_g4.py`](colab_nvidia/distill_gemma4_e2b_g4.py)**, **[`colab_nvidia/odm_gemma4_e2b_g4.py`](colab_nvidia/odm_gemma4_e2b_g4.py)**, & **[`colab_nvidia/ODM_Gemma4_E2B_V13_Colab_G4.ipynb`](colab_nvidia/ODM_Gemma4_E2B_V13_Colab_G4.ipynb)** — **`V13` Latest Release (`Gemma-4-E2B` → `381.83 MB` `INT4`, `21.12×` smaller, `6,041 tok/s` peak on single `A100 40GB`, `85.06%` `262k` Top-5 Teacher agreement)**: 100% GPU-resident Teacher + `INT8` PLE + pre-dequantized `BF16` `262k` vocab + zero-sync fused-lens GPU Muon + `70` CUDA Graphs + TAID + On-Policy GKD + ParetoQ/CAKLD Group-64 `INT4` QAD (`g4_test1..3_audit.json`, `gemma4_e2b_a100_train_telemetry.json`, `gemma4_e2b_v13_final_audit.json`). Also includes local offline-cache V13 scripts ([`precompute_v13_teacher_logits.py`](precompute_v13_teacher_logits.py), [`odm_gemma4_e2b_v13.py`](odm_gemma4_e2b_v13.py), [`distill_gemma4_e2b_v13.py`](distill_gemma4_e2b_v13.py)).
- **[`distill_gemma4_e2b.py`](distill_gemma4_e2b.py)** & **[`odm_gemma4_e2b.py`](odm_gemma4_e2b.py)** — **`V12` Windows ROCm Dual-GPU Stack (`Gemma-4-E2B` → `381.82 MB` `INT4`, `2,415.7 tok/s` steady / `2,422 tok/s` peak)**: RDNA4 `209.7 TFLOPS` Per-Channel `FP8` Teacher (`2.335 GiB` VRAM), `0`-VRAM Shared-RAM `INT8` Teacher PLE, `rolling_3slot` async prefetch arena, `70` ROCm HIP Graphs, protected `L13`/`L14` KV-sharing + fine-tuned Context-PLE, `45.0 GiB` Win32 Job-Object RAM cap, and per-eval `752.58M`-number internal numerical telemetry.
- **[`colab_nvidia/`](colab_nvidia/)** — **`V11` Standalone NVIDIA CUDA (`RTX Pro 6000 G4 96GB` / `A100` / `L4`) `Gemma-4-12B` Port**: CUDA Graphs, `scaled_1b` / `scaled_1.7b` Student presets, fused GPU AdamW, and `RLIMIT_AS` RAM guard.

- **[`distill_gemma4_12b.py`](distill_gemma4_12b.py)**, **[`odm_gemma4_12b_v9_1.py`](odm_gemma4_12b_v9_1.py)**, & **[`gemma4_12b_data_prep.py`](gemma4_12b_data_prep.py)** — **`20×` Scale-Up to `Gemma-4-12B` (`620.42 MB` `INT4`, `33.51×` smaller)**: 2-GPU whole-layer split Wave-1F1B pipeline (`GPU 0: L0..23 Books 0..1` | `GPU 1: L24..47 Books 2..3`), `96` ROCm HIP Graphs, `674` fused `F.rms_norm`s, fused `[Teacher; Student]` `262k` softcap-30 Union-KL, `192,308`-ID canonical map (`-26.64%`), and `143.71M`-token 12-domain distillation corpus.
- **[`odm_v9_1_deepseek_engram.py`](odm_v9_1_deepseek_engram.py)**, **[`odm_v9_engram_asym_qat.py`](odm_v9_engram_asym_qat.py)**, & **[`run_v9_experiments.py`](run_v9_experiments.py)** — **LOCKED FINAL V9.1 ARCHITECTURE & GROUP-64 `INT4` QAT STACK**: `K = 4` Master Books + wider `16×16`/`32×32` MLP Lenses + Folded SVD MLP Fact Residuals (`0` extra GEMMs) + `0 MB`-VRAM Collision-Immune System-RAM Engram (Tokenizer Canonicalizer + `8`-Head Prime Hashes + $\bar{q}_t^\top \bar{k}_t$ Dot-Product Collision Gate + Layer-2 `Conv1D`) + bit-exact Group-64 `INT4` Straight-Through QAT (`37.21 MB` [`22.71×`] on V8; `45.35 MB` Brain + `8.50 MB` RAM Engram on V9.1) + `V9_1HipGraphGenerator`.
- **[`odm_monarch_core.py`](odm_monarch_core.py)** — Core `I + Δ` Multi-Book Monarch bank (`SafeFastMonarchBank`), activation-covariance & `Stage-1B` spectral warm-start, 3-tier `Disk → <=40 GB int32 RAM → Pinned → GPU` data streamers, `FP32` & **`65.43 MB` bit-packed `PTQ_B8_L4`** (`INT8` books + `2×INT4`-per-`uint8` lenses + `BF16` scales) checkpoint exporters/loaders, and Teacher agreement / inner-book telemetry helpers.
- **[`pilot_v7_fused_dual.py`](pilot_v7_fused_dual.py)** — Optimized **Fused-Slab (`QKV` + `GateUp`) + `14×` Shape-Bundled Async Backward + C++ Fused AdamW + Isolated-Process Zero-P2P Shared-RAM Exact-DDP Dual-GPU Engine** (`V7BundledAsyncEngine`) with `659.6M`-number numerical integrity verification.
- **[`fast_monarch_gen.py`](fast_monarch_gen.py)** — **`92.2×` ROCm HIP-Graph Concurrent Generator (`MonarchHipGraphGenerator`)** + single-kernel C++ `F.rms_norm` & native GQA `enable_gqa=True` SDPA patchers.
- **[`distill_v8_full.py`](distill_v8_full.py)** — **Production V8 8-Source SOTA Distiller**: end-to-end Dual-GPU curriculum builder (`96.45M` SHA-256-deduplicated tokens), Union `(Teacher Top-64 ∪ Student Top-64)` Forward-KL → Low-LR Reverse-JSD (`GKD`), bounded 8-layer Cosine + Huber loss, HIP-Graphed `B = 16` On-Policy rollouts, `--resume` support, and 7-domain + OOD evaluation suite.
- **[`download_sota_data.py`](download_sota_data.py)** — Parallel 9-shard specialized SOTA distillation dataset downloader (`FineWeb-Edu`, `Cosmopedia-v2`, `SmolTalk`, `Magpie-Qwen2.5-Pro`, `NVIDIA OpenMathInstruct-2`, `FineMath-4plus`, `NVIDIA OpenCodeInstruct`).
- **Documentation & Benchmarks:**
  - **[`ISSUES_AND_FIXES_V1_TO_V12.md`](ISSUES_AND_FIXES_V1_TO_V12.md)** — Complete master engineering catalogue of every issue, bug, bottleneck, crash, and fix across `V1` through `V12` (12 dedicated per-version audits).
  - **[`gemma4_e2b_smoke_audit.json`](gemma4_e2b_smoke_audit.json)** & **[`gemma4_e2b_tuning_grid.json`](gemma4_e2b_tuning_grid.json)** — `V12` `Gemma-4-E2B` 7-invariant audit (`0.0` cross-GPU drift across `752.5M` numbers) and Dual-GPU `2,415.7 tok/s` auto-tune grid.
  - **[`PAPER_DRAFT.md`](PAPER_DRAFT.md)** — Working paper draft (`v0.3`) covering `Qwen3-0.6B` (`V8/V9/V9.1`) and `Gemma-4-12B` (`620.42 MB` `INT4`, `33.51×` smaller).
  - **[`REPORT.md`](REPORT.md)** — Full mathematical formulation, architecture evolution, capacity & quantization proofs, and final `Qwen3-0.6B` + `Gemma-4-12B` benchmark tables.
  - **[`CHAIN_OF_THOUGHTS.md`](CHAIN_OF_THOUGHTS.md)** — Research decision tree documenting every hypothesis, dead branch, and verified systems/distillation breakthrough.
  - **[`TRAINING_RECIPE.md`](TRAINING_RECIPE.md)** — Locked Windows ROCm 10.0 Dual RX 9070 XT (`gfx1201`) training & HIP-Graph generation recipe (including Section 6: `Gemma-4-12B` 2-GPU Whole-Layer Split Wave-1F1B).
  - **[`gemma4_12b_smoke_audit.json`](gemma4_12b_smoke_audit.json)**, **[`gemma4_12b_tuning_grid.json`](gemma4_12b_tuning_grid.json)**, & **[`gemma4_12b_result_pilot_2gpu_v9_1.json`](gemma4_12b_result_pilot_2gpu_v9_1.json)** — Complete `Gemma-4-12B` 7-invariant audit, 12-config tuning progression, and 32-step pilot telemetry.
  - **[`distill_v8_full_sota8_full_12k_k4b8.json`](distill_v8_full_sota8_full_12k_k4b8.json)** & **[`fast_monarch_gen_bench.json`](fast_monarch_gen_bench.json)** — Complete `12,000`-step distillation telemetry and HIP-Graph concurrency benchmark JSONs.

---

## Quick Start — Active `ODM V14 Standalone` (Windows ROCm / RDNA4 `gfx1201`)

Always enable `TORCH_BLAS_PREFER_HIPBLASLT=1` to unlock RDNA4 WMMA matrix cores (`17×` BF16 GEMM speedup):

```powershell
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:PYTORCH_HIP_ALLOC_CONF = "garbage_collection_threshold:0.9,max_split_size_mb:256"

# 1. Pack all 13 local domains into the 2.41B-token zero-RAM uint16 NVMe memmap
python pack_v14_full_dataset.py

# 2. Run 7-point pre-flight math, gradient, reload & HIP-Graph parity audit
$env:HIP_VISIBLE_DEVICES = "0"
python audit_v14_standalone.py

# 3. Full Dual-GPU Exact-DDP Pure-BF16 V3b Pretraining (24.5k tok/s, 8.89 GiB VRAM/GPU, 45 GiB RAM cap)
python pretrain_v14_standalone_v3.py --name v14_full_standalone_500m --gpus 2 --steps 15260 --eval_every 500 --mb 4 --ga 4 --seq_len 1024 --lr 1e-3 --base_lr_mult 0.5

# 4. Assistant-Only Masked ChatML SFT (24k clean chats, 26.0k tok/s, <10 min)
python sft_v14_chat.py --steps 750 --eval_every 150 --mb 8 --ga 4 --lr 1.5e-4

# 5. Concurrent 2-GPU 10-Prompt Everyday Chat Duel vs HF SmolLM2-360M-Instruct
python eval_v14_vs_smollm2_10chat.py

# 6. Concurrent 2-GPU Max-Concurrency Inference Benchmark (B = 1..1,024, 128 new tokens)
python bench_v14_vs_hfsmol_inference.py
```
