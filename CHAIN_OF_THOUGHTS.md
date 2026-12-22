# Chain of Thoughts — Research Tree

> **Status Legend:** `[WIN]` Keep/build on · `[PARTIAL]` Useful insight, limited scope · `[DEAD]` Tested & stopped · `[NEXT]` Open branch to test

---

## Master Thought
**Can we replace or compress standard Transformers using continuous physics / weight-reconstruction equations so we get strong reasoning and real depth without storing all $N$ full layers in VRAM?**

---

### Branch 1: Pure Physics RLAN (Zero Softmax, Zero Cross-Entropy) `[DEAD]`
*Idea:* Replace attention & cross-entropy with Hamiltonian physics (`q, p`), `1/r` context gravity `V_ctx`, and Poincaré wall-crossing.
- **1.1 Original `ToyRLAN` vs `ToyTransformer`** ([rlan_vs_transformer.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/rlan_vs_transformer.py)) `[PARTIAL]`
  - Result: `72.5%` vs TF `100.0%`; 5.6× slower train (`112s` vs `20s`).
  - Diagnosis ([diagnose_rlan.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/diagnose_rlan.py)): `UP/DOWN = 100%`, `STEP2 = 95.8%`, **`ALT = 0.0%`**. `V_ctx` was `1.5%` dead weight; `autograd.grad` caused 6× slowdown.
- **1.2 `CleanRLAN`: Drop `autograd.grad` + Analytic Potential + Gyroscopic `J_skew`** ([rlan_ablation.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/rlan_ablation.py)) `[PARTIAL]`
  - Result: 2.8× faster (`42.8s`), `ALT` broke `0% → 11.1%`, but zero-hysteresis walls caused chatter (`21/80` long outputs).
- **1.3 `RLAN v3 / v4 / v5`: Elastic Recoil + Schmitt Hysteresis + Disentangled Phase `phi`** ([rlan_v3.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/rlan_v3.py), [rlan_v4.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/rlan_v4.py), [rlan_v5.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/rlan_v5.py)) `[DEAD]`
  - Result: `UP/DOWN = 100%`, `ALT` capped at `16.7%`.
  - Why dead: Open-loop particle state superposes `a + b` inside nonlinear `V_mem(q)`; flat wall-crossing can't match softmax + CE on discrete symbol copying.

---

### Branch 2: Import RLAN Physics into a Transformer `[PARTIAL]`
*Idea:* Keep Causal Softmax Attention + CE; add RLAN's looped depth, `(q, p)` momentum, and `J_skew`.
- **2.1 `SympLooped` (1 shared layer × 6 ticks + Conservative FFN)** ([test_symplectic_transformer.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/test_symplectic_transformer.py)) `[PARTIAL]`
  - Bench 1 (`UP/DOWN/ALT/STEP2`): **`100.0%`** at `45K` params (62% smaller than 2L TF).
  - Bench 2 (Pointer Chasing): **`25.2%` ID** vs `LoopedTF 54.2%` vs `2L TF 41.0%`.
  - Why dropped: Symmetric FFN + unconditional momentum smeared discrete pointer hops.
- **2.2 `GatedSympTF` (Asymmetric FFN + Learned Damping Gate $\beta(q)$)** ([test_gated_looped.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/test_gated_looped.py)) `[DEAD]`
  - Bench 1: `100.0%` (vs `LoopedTF 97.5%`).
  - Bench 2: `28.5%` ID vs **`LoopedTF 43.8%`**. Extra recurrent state overfit more than plain `LoopedTF`.
- **2.3 Vanilla `LoopedTF` (1 shared layer × 6 ticks)** `[PARTIAL]`
  - Real win on multi-hop reasoning (`54.2%` vs `41.0%` with half params), **but** identical weights across all ticks hits a factual/knowledge density ceiling.

---

### Branch 3: On-the-Spot Layer Reconstruction on a *Frozen* Model `[DEAD]`
*Idea:* Keep 1 default base `L0` + fit compact per-layer equations $T_n(L_0) \approx W_n$ *after* training a normal LLM.
- **3.1 Post-Training Monarch Fit on Frozen 6L TF (FP32)** ([test_layer_reconstructor.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/test_layer_reconstructor.py)) `[DEAD]`
  - Result (`2.96×` smaller): ID dropped `48.6% → 24.8%` (MSE) / `39.2%` (+Distill); fixed-seed `L0` dropped to `18.0%`.
- **3.2 Pipeline A: Train Dense FP32 → Quantize INT4 → Fit Monarch + Grid Snap** ([bench_ood_and_quant.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_ood_and_quant.py)) `[DEAD]`
  - Result (`5.1×` smaller): Only `24.95%` exact INT4 grid snap; ID dropped `22.5% → 16.7%`, OOD5 `15.3% → 12.3%`.
- **3.3 Bit-Exact Lossless Entropy Coding (`DFloat11`-style)** `[PARTIAL — SIDE NOTE]`
  - Works on frozen BF16 LLMs (`0` bit loss), but hard-capped by Shannon entropy at `~1.4–1.5×` smaller (not an equation).
- **Why Branch 3 died:** Frozen independent layers have high cross-layer entropy; no compact post-hoc equation can reconstruct them 1-to-1 without loss.

---

### Branch 4: Native Equation Training (`W_n = f(L0, n)` from Scratch) `[WIN]`
*Idea:* Train natively inside a full-rank structured equation so `W_n` is **1-to-1 exact by definition** and reconstructed on the spot.
- **4.1 High-Entropy Capacity Test (8L, 2,048 random facts)** ([bench_native_equations.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_native_equations.py)) `[WIN]`
  - `Dense` (`1.58M`): `100.0%` recall.
  - `Monarch` (`464K`, `3.40×` smaller): **`100.0%`** recall.
  - `Kronecker` (`536K`, `2.95×` smaller): **`100.0%`** recall (fastest train).
  - `BasisBank + Monarch` (`529K`, `2.98×` smaller): **`100.0%`** recall (lowest loss `0.0003`, fastest infer).
- **4.2 Pipeline B: Native Equation (12L) → Quantize Equation Params to INT4 → BF16 Inference** ([bench_ood_and_quant.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_ood_and_quant.py)) `[WIN]`
  - **Zero accuracy drop at INT4** across all three equations (`~18×–20.4×` smaller than FP16 Dense).
  - `Monarch + INT4` (`20.4×` smaller) beat FP32 & INT4 Dense on both OOD5 and OOD6.
- **4.3 Stress Test: 12L Autoregressive Stateful Interpreter + Zero-Materialization** ([stress_test_monarch.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/stress_test_monarch.py)) `[WIN]`
  - `Dense` (`5.32M`, `4.0×` at INT4): `49.3%` ID Tok / `15.7%` Seq / `36.3%` OOD6 / `30.8%` OOD8.
  - `Monarch b=8` (`1.04M`, `20.4×` at INT4): `40.4%` ID Tok (`max_diff=2.59e-4`) `[PARTIAL]` — too loose, memorized like Dense.
  - `Monarch b=4 + Rank4` (`896K`, `23.8×` at INT4): `43.5%` ID Tok (`max_diff=2.65e-4`) `[DEAD]` — low-rank residual broke regularization.
  - **`Monarch b=4` (Pure, `748K`, `28.4×` at INT4):** **`76.7%` FP32 / `73.9%` INT4 ID Tok (`42.5%` Seq) / `50.1%` OOD6 / `42.3%` OOD8** `[WIN]`.
  - **Zero-Materialization (`W_n @ x` without allocating `W_n`):** verified exact (`max_diff = 9.82e-5`).

---

### Branch 5: Multi-Book Monarch `(K Master Books, N Lenses, Block Size b)` & Capacity/Overhead Limits `[PARTIAL -> NEXT]`
*Idea:* Measure exact raw knowledge capacity (`16,384` random keys × 8 random tokens = `917.5 Kbits` pure entropy) and synchronized per-step GPU overhead (`ms/step`).
- **5.1 Capacity Wall: Dense vs 1-Book (`K=1`) vs 3-Book (`K=3`) Monarch** ([bench_capacity_wall.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_capacity_wall.py)) `[WIN on FP32 / WALL on PTQ INT4]`
  - `Dense` (`5.32M`, `0.17 b/p`): FP32 **`100.0%` Tok / `100.0%` Fact** (`917.4 Kb`) → PTQ INT4 **`97.6%` Tok / `82.8%` Fact** (`901.1 Kb`).
  - `3-Book Monarch` (`1.63M`, `3.26×`, `0.56 b/p`): FP32 **`100.0%` Tok / `100.0%` Fact** (`917.3 Kb`) → PTQ INT4 **`44.6%` Tok / `0.2%` Fact** (`375.6 Kb`).
  - `1-Book Monarch` (`748K`, `7.10×`, `1.22 b/p`): FP32 **`99.98%` Tok / `99.81%` Fact** (`913.8 Kb`, **`1.22 bits/param`!**) → PTQ INT4 **`15.9%` Tok / `0.0%` Fact** (collapsed!).
  - **Root causes found:**
    1. *Identity-diagonal outlier bug:* `A_n, B_n` had `1.0` on diagonal vs `~0.08` off-diagonals; INT4 scale `1.0/7=0.143` rounded off-diagonals to `0.0`, erasing the lenses!
    2. *Triple multiplicative noise:* Quantizing `A`, `L0`, `B` all to INT4 multiplies rounding errors `(A+ε₁)(L0+ε₂)(B+ε₃)` on densely packed facts (`0.56–1.22 bits/param`).
- **5.2 Synchronized Per-Step Overhead (RX 9070 XT)** ([bench_overhead.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_overhead.py)) `[MEASURED]`
  - `Dense (12L)`: `50.15 ms/step` train | `9.71 ms` prefill BF16 | `9.50 ms` decode `B=1`.
  - `Monarch b=4` (Materialized `W_n`): `124.84 ms` (`2.49×`) train | `29.51 ms` (`3.04×`) prefill | `28.90 ms` (`3.04×`) decode.
  - `Monarch b=4` (Zero-Mat eager PyTorch): `284.22 ms` (`5.67×`) train | `36.25 ms` (`3.73×`) prefill | `34.05 ms` (`3.58×`) decode (kernel-launch bound at small `d=192`).
- **5.3 Quantization Fixes on 917.5 Kbit Capacity Wall** ([bench_monarch_quant_fix.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_monarch_quant_fix.py)) `[WIN — SOLVED!]`
  - **5.3a `I + Δ` Residual Lens Fix alone (`PTQ_INT4_ALL`):** `K=1` `15.9% → 27.7%`; `K=3` `44.6% → 75.2%` (+30.6%).
  - **5.3b `PTQ_B8_L4` (INT8 Master Book + INT4 `Δ`-Lenses, ZERO retraining!)** `[WIN]`:
    - `K=1` (**`17.36×`** vs FP16 Dense): **`98.87%` Tok / `91.35%` Fact** (`900.9 Kb`) — **beats Dense INT4 (`97.6% / 82.8%`) at 4.3× smaller VRAM!**
    - `K=3` (**`7.10×`** vs FP16 Dense): **`100.00%` Tok / `100.00%` Fact** (`917.2 Kb`) — literally lossless!
    - *(Key insight: shared Master Book `L0` amplifies 4-bit noise 12×, so `B4_L8` fails on PTQ, while `B8_L4` works cleanly!)*
  - **5.3c `QAT_INT4_ALL` (25 epochs STE fake-INT4 on everything)** `[WIN on K=3]`:
    - `K=3` (**`12.76×`** vs FP16 Dense): **`99.79%` Tok / `98.32%` Fact** (`912.0 Kb`) — pure 4-bit everything, **3.2× smaller than Dense INT4 and +15.5% higher full-fact accuracy!**
    - `K=1` (**`27.16×`** vs FP16 Dense): `27.7% → 59.7%` Tok (`47 → 645 Kb`) — approaches physical 4-bit entropy limit at `1.22 bits/param`.
- **5.4 Custom Fused Kernel / `torch.compile` for Monarch Block-Diag Ops** `[NEXT]`
  - Eliminate the `2.5×–3.0×` eager PyTorch kernel-launch overhead.
- **5.5 MoE-Style Book Routing (token-dependent book selection through layer lenses)** `[NEXT]`

---

### Branch 6: Real LLM Distillation — `Qwen3-0.6B` → Multi-Book Monarch `[VERIFIED -> READY]`
*Idea:* Distill frozen `Qwen3-0.6B` (28 layers, `440.4M` layer params = `840 MB` BF16) into a drop-in `Monarch-Qwen3` (`K` Master Books + 28 `I + Δ` Monarch lenses) using hidden-state alignment + chunked vocab KL divergence, then apply `PTQ_B8_L4`.
- **6.1 Code & End-to-End Verification** ([distill_qwen3_monarch.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/distill_qwen3_monarch.py)) `[VERIFIED]`
  - `K=4, b=8`: `62.9M` books + `10.1M` lenses = **`73.0M` layer params (`6.03×` structural)** → **`64.8 MB` at `B8_L4` (`12.96×` smaller than BF16!)**.
  - Unoptimized baseline: `278.7 ms/step` (`B=2, L=128` = `918 tok/s`), `8.07 GiB` VRAM.
- **6.2 Speed & Weight-Distillation Optimization** ([bench_qwen3_fast_distill.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_qwen3_fast_distill.py)) `[WIN — 3.4x FASTER!]`
  - **Batched 28-layer `FastMonarchQwenBank`** (caches BF16 & rolled books once per step, contiguous 4D lens tensors) + **Top-64 Sparse KL** + **4-layer hooks** (`B=8, L=256 = 2,048 tok/step`): **`627–663 ms/step = 3,090 tok/s` on 1 GPU (`~6,200 tok/s` on 2 GPUs — `3.4×` faster!)**, `11.65 GiB` peak VRAM.
  - **Shortcut 1+2 (Top-256 `eigh` Activation Covariance + Batched Weight Distill):** `5.8s` cov collection + `35.4s` for 150 steps across all 28 layers (zero Teacher passes) dropped Student PPL `32.3M → 977K` (33× drop in 35s), and 20 fast Stage-2 steps (~13s) dropped it another 35× to `27.9K`.
  - **Key finding:** Frozen Qwen3 layers have low cross-layer weight cosine (`0.149` after Stage 1B) because Qwen wasn't trained to share books—so Stage 1B is a fast 35s warm-start, while **Stage 2 (real text KL + hidden-state distillation)** must do the real heavy lifting.
- **6.3 5-Minute Dual-GPU Pilot & Full Idle/Data Telemetry** ([pilot_qwen3_distill.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_qwen3_distill.py)) `[MEASURED -> BOTTLENECK FOUND]`
  - **Data & H2D speeds:** Disk→RAM `2.3–2.6s`; 1-core tokenization `531K tok/s` (`5.23s` for `2.78M` toks); Model RAM→VRAM `2.15–6.43 GB/s`; Batch H2D `0.31 ms`; Prefetch `QueueWait = 0.013 ms` (0% CPU queue wait).
  - **GPU 0 (`K=4, b=8`, 182 steps, `373K` toks):** `1,578 tok/s` (`1,298 ms/step`), `12.34 GiB` VRAM. WikiText-2 PPL: `29.8M` (init) → `390K` (Stage 1B) → **`7,388` (BF16) / `7,506` (`PTQ_B8_L4` — only 1.6% gap!)**.
  - **GPU 1 (`K=2, b=8`, 211 steps, `432K` toks):** `1,809 tok/s` (`1,132 ms/step`), `11.87 GiB` VRAM. WikiText-2 PPL: `118.3M` → `5.75M` → **`9,516` (BF16) / `10,024` (`PTQ_B8_L4`)**.
  - **Exact root cause of GPU idle dips:** Phase breakdown showed `Teacher = 56 ms (4%)` vs **`Student Fwd = 367 ms (28%) + Student Bwd = 862 ms (67%)`**. Reconstructing layers 1-by-1 launched ~1,600 tiny `8×8` `bmm` kernels/step—under-filling the 64 RX 9070 XT CUs and doubling latency (`662 ms → 1,298 ms`) under Windows WDDM dual-GPU kernel-launch contention!
- **6.4 Turbo v2: Full 28-Layer Step Materialization + `B=16` Teacher Mega-Burst (`mem_frac=0.82/0.80`)** ([pilot_qwen3_v2_turbo.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_qwen3_v2_turbo.py)) `[DEAD — UNSAFE VRAM / CRASHED PC]`
  - **What worked:** Multi-core Rust batch tokenization jumped `531K → 3.14M tok/s` (`5.2s → 0.89s`).
  - **Why it crashed at Step 4:** Materializing all 28 layers + autograd intermediates simultaneously (`+3.4 GiB`) on top of `B=16` 151,936-vocab Teacher logits (`+2.7 GiB`) + `mem_frac=0.82/0.80` pushed both RX 9070 XTs past Windows WDDM's ~13.8 GiB eviction cliff simultaneously (`c10_hip.dll!FreeCudaMemoryCallbacksRegistry` / `empty_strided_cuda` in `task-293.log` while GPU 1 choked at `Bwd=1990ms`), triggering a hard crash/shutdown.
  - **Hard Safety Rule Going Forward:** Never materialize all 28 layers simultaneously; keep `mem_frac <= 0.70` (`<= 11.2 GiB` hard cap, target `< 8.5 GiB` actual peak); always verify single-GPU peak VRAM on GPU 0 alone before running dual-GPU.
- **6.5 Safe Low-VRAM Fast Pipeline (`<= 9.9 GiB` Hard Cap, Single-GPU Verified)** ([pilot_qwen3_v3_safe.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_qwen3_v3_safe.py)) `[PARTIAL -> SUPERSEDED BY 6.6]`
  - `Config A (no ckpt)`: `8.74 GiB` Peak VRAM, `1,913 tok/s`. `Config B (grad_ckpt)`: `4.20 GiB`, `1,031 tok/s`.
- **6.6 Fixed-Reserved 72 MB Rolling Ping-Pong Arena + 28-Thread Always-Ready CPU Worker Pool** ([rolling_arena_qwen3.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/rolling_arena_qwen3.py)) `[WIN — BEST ENGINE!]`
  - **Architecture:** Pre-reserves **2 fixed ping-pong layer slots + scratchpad (`72.0 MB` fixed forever)**; writes Layer `l+1` **100% in-place** (`torch.bmm(..., out=...)`, **`0 bytes` dynamic allocation!**) on `recon_stream` while Layer `l` works on `compute_stream` and Layer `l-1`'s slot is released (`checkpoint(..., use_reentrant=True)`).
  - **CPU/H2D pipeline (i7-14700F, 28 threads):** 16 OMP threads + 8-worker parallel tokenizer (`2.84M tok/s`) + 6 always-ready CPU data workers + 4 pre-reserved pinned-RAM slots + 2 pre-reserved GPU slots on `h2d_stream` → **`QueueWait = 0.0021 ms` (2.1 µs!)**.
  - **Verified Results (`B=8, L=256 = 2,048 tok/step`):**
    - **Peak VRAM:** **`4.80 GiB`** (down from `12.34 GiB` in Pilot 1 — **`9.0 GiB` below WDDM cliff!**)
    - **Steady Speed:** **`2,484 tok/s`** (`824.4 ms/step` — **57% faster** than Pilot 1's `1,578 tok/s` and **2.4× faster** than standard `grad_ckpt`'s `1,031 tok/s`!)
    - **Learning Verified (37 steps / 30s):** `KL: 7.20 → 2.60`, `Hid: 0.70 → 0.38`, `PPL: 304.5K → 18,967 (BF16) / 17,848 (PTQ_B8_L4)`.
- **6.7 Clean 5-Minute Full-Context (`L = 2,048`) Pilot on `WikiText-103` (~118M Tokens)** ([pilot_clean_fullctx.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_clean_fullctx.py)) `[WIN — PRODUCTION-READY PIPELINE]`
  - **Setup:** NVMe memory-mapped `WikiText-103` (`1.80M` rows, opened in `2.78s`, `0.13s` prep), 6 streaming multi-core CPU workers (`356K tok/s/worker` = `2.1M tok/s` capacity), `L=2,048` context, `micro_B=1 × grad_accum=2 = 4,096 tok/step`, `72.0 MB` fixed ping-pong arena.
  - **5-Min Telemetry (`293.9s`, `138` steps, `565,248` tokens):**
    - **Throughput:** **`2,374 tok/s`** rock-steady (`Step 30: 2,357` → `Step 135: 2,374 tok/s`).
    - **Peak VRAM:** **`5.07 GiB` training / `6.00 GiB` with eval** (`7.8 GiB` below WDDM cliff!).
    - **Idle & Data Wait:** `QueueWait = 0.0027 ms` (`2.7 µs`); `Opt + HostGap = 15.7 ms / 1,725.4 ms` (**`0.9%` host+opt gap, `99.1%` active GPU compute**: `Teacher 124.6ms | SFwd 371.6ms | SBwd 1213.6ms`).
    - **WikiText-103 (`L=2048`) PPL:** Teacher `18.19` | Stage1B `1.35M` → Step 45 `21.3K` → Step 90 `10.3K` → Final BF16 **`10,134`** | **`PTQ_B8_L4 = 10,252` (`1.16%` gap, `64.8 MB` vs `840 MB`)**.
- **6.8 V4 Production 3-Tier Capped Pipeline (`40 GB` RAM Cap) + Bidirectional Analytic Arena Backward (`micro_B=2, L=2048`)** ([pilot_v4_3tier_analytic.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v4_3tier_analytic.py)) `[WIN — FASTEST FULL-CONTEXT ENGINE]`
  - **Upgrades:**
    1. *3-Tier Data System:* Disk → `int32` RAM Slab (`<= 40.0 GB` cap; cached `60,000 × 2,048 = 122.9M` toks in **`468.8 MB`** and dropped Disk workers to **`0% CPU`**) → 2 Pinned `int32` Slots → 2 GPU Slots (`QueueWait = 0.0030 ms`).
    2. *Custom Analytic `MonarchArenaLinearFn` + Bidirectional Rolling Prefetch (`90.0 MB` fixed arena):* Verified `0.999995–1.000000` gradient cosine match vs PyTorch autograd; zero autograd graph for weight reconstruction; `micro_B=2, grad_accum=1` (`4,096 tok/step` in 1 pass) + sliced `lm_head`.
  - **5-Min Results (`291.3s`, `189` steps, `774,144` tokens):**
    - **Speed:** **`3,240 tok/s` (`1,264.4 ms/step` vs `1,725.4 ms/step` — `+36.5%` faster!)** (`StudentFwd: 371.6 → 285.7 ms`, `StudentBwd: 1,213.6 → 989.1 ms`, async wall saves another `130 ms`).
    - **Peak VRAM:** **`6.12 GiB` / `9.50 GiB` Cap** (`7.7 GiB` below WDDM cliff).
    - **WikiText-103 (`L=2048`) PPL:** Dropped nearly **3× lower** in the same 5 minutes: **`10,134 → 3,707.3 (BF16)`** | **`PTQ_B8_L4 = 3,696.0` (slightly better than BF16!)**.
- **6.9 V5 Saved 28-Layer Forward→Backward Cache (`840 MB` Detached BF16, Zero Backward Recon)** ([pilot_v5_cached28_analytic.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v5_cached28_analytic.py)) `[WIN — 2x FASTER STUDENT FWD]`
  - **5-Min Results (`286.9s`, `199` steps, `815,104` tokens):** **`3,361 tok/s`** (`1,218.6 ms/step`), `6.99 GiB` train VRAM (`7.30 GiB` w/ eval).
  - **Phase Breakdown Exposed Next Bottleneck:** `Build28 = 82.9 ms` | `Teacher = 118.6 ms` | **`StudentFwd = 152.0 ms` (cut in half from `285.7 ms`!)** | `StudentBwd = 943.7 ms` (`~490 ms` of which is 1,568 per-layer lens/book grad `bmm`s).
- **6.10 V6 Book-Boundary Backward-Synced Async Worker (`worker_stream`: Batched Lens Grad + Fused AdamW + Pre-Construct Next Step's Layers During Backward!)** ([pilot_v6_booksync_async.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v6_booksync_async.py)) `[WIN — FASTEST ENGINE OVERALL: 4,393 TOK/S!]`
  - **Core Mechanism:** Synced to `K=4` Book boundaries (`Layers 21, 14, 7, 0` — 7 layers per book). The instant Backward finishes the bottom layer of Book Group `k`, `worker_stream` asynchronously runs: (a) batched 7-layer analytic `(dBook_k, dA, dB, dC, dD)` projection (`0.999988–0.999995` cosine match vs PyTorch autograd), (b) per-group norm clip + AdamW step, and (c) in-place pre-construction of **next step's** 7 layers — completely overlapping with remaining Backward & next step's Teacher Forward!
  - **5-Min Results (`286.8s`, `256` steps, `1,048,576` tokens trained on `WikiText-103`, `L=2,048`, `micro_B=2`):**
    - **Steady Throughput:** **`4,393 tok/s`** (`932.4 ms/step` — **`+30.7%` faster than V5**, **`+35.6%` faster than V4**, and **`+85.0%` faster** than the `2,374 tok/s` rolling baseline!).
    - **Phase Breakdown (`compute_stream`):** **`Build28 = 0.0 ms` (100% hidden!)** | `Teacher = 162.6 ms` *(overlaps Group 0 async rebuild)* | `StudentFwd = 143.1 ms` | **`StudentBwd(GEMM) = 621.7 ms`** *(cut nearly in HALF from `1,213.6 ms` in 6.7 and down `-322 ms` from V5's `943.7 ms`!)*.
    - **Peak VRAM & Queue Wait:** **`7.38 GiB / 9.50 GiB` Cap** (`1,386.0 MB` pre-reserved arena, `0 bytes` dynamic alloc), `QueueWait = 0.0025 ms`, `RAMSlab = 468.8 MB / 40.0 GB` (`0%` disk worker CPU once 100% cached).
    - **WikiText-103 (`L=2048`) PPL:** **`BF16 = 3,761.0` | `PTQ_B8_L4 = 3,567.2`** *(best 5-minute `PTQ_B8_L4` PPL up to V6, at `64.8 MB` vs `840.0 MB` = `12.96×` smaller!)*.
- **6.11 V7 Fused-Slabs + 14× Shape-Bundled Async + C++ Fused AdamW (`Option 1`) & Dual-GPU Isolated-Process Zero-P2P Shared-RAM Engine (`Option 1 + Option 2`)** ([pilot_v7_fused_dual.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v7_fused_dual.py)) `[WIN — 4,478 TOK/S ON 1 GPU (PPL 2,959) & 8,555 TOK/S (8,785 PEAK STEADY) ACROSS 2 GPUs!]`
  - **Option 1 (`--gpus 1` — Fused `QKV`/`GateUp` Slabs + 14× Bundled Projections + C++ `fused=True` AdamW):**
    - Merges `(q, k, v)` into 1 `[4096, 1024]` WMMA GEMM (`FusedQKVGemmFn`) and `(gate, up)` into 1 `[6144, 1024]` WMMA GEMM (`FusedGateUpGemmFn`) across Forward, Checkpoint Recompute, and Backward (`784` → `448` fat GEMMs/step, `0` dynamic `cat` allocs).
    - Stacks identical-shape Monarch projections (`k+v` = `14` matrices, `gate+up` = `14` matrices) into 5 zero-malloc buckets (`0.999987–0.999995` grad cosine match) and replaces 245 Python optimizer launches/group with **1 C++ `AdamW(..., fused=True)` kernel** + removes per-step `.item()` GPU-CPU stalls.
    - **5-Min 1-GPU Results (`284.6s`, `261` steps, `1,069,056` tokens):** **`4,478 tok/s`** (`914.7 ms/step`, `StudentFwd = 134.0 ms`), `7.94 GiB` Peak VRAM, **`WikiText-103 PPL: BF16 = 3,052.6 | PTQ_B8_L4 = 2,959.4`** *(first 5-minute run breaking `< 3,000` PPL!)*.
  - **Option 1 + Option 2 Combined — Initial Local-SGD (`--gpus 2 --sync_every 4`, BF16 Param Buffer):** `[PARTIAL — CAUGHT BF16 MASTER-WEIGHT TRUNCATION BUG!]`
    - Hit `8,555 tok/s` (`2.03M` toks), **but** numerical audit caught `_allreduce_group_params_shm` packing **FP32 master weights** into a `bfloat16` shared buffer every 4 steps—stripping the bottom 16 mantissa bits off small AdamW updates (`< 2.3e-4`) and stalling 5-minute PPL at `4,155.9` vs 1-GPU's `2,959.4`!
  - **6.12 FINAL VERIFIED ENGINE — V7 Exact-DDP Dual-GPU (`--gpus 2 --sync_mode grad`, Pure FP32 Master Weights + 659.6M-Number Audit)** ([pilot_v7_fused_dual.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v7_fused_dual.py)) `[FINAL PRODUCTION WIN — 8,487 TOK/S (8,738 STEADY) & PPL 2,264.8 @ PTQ_B8_L4!]`
    - **Fix:** Switched default Dual-GPU sync to **Exact Every-Step DDP Gradient All-Reduce (`--sync_mode grad`, `sync_every = 1`)** over Zero-P2P Shared RAM (`36.5 MB` BF16 *gradients* averaged per Book Group asynchronously on `_bg_thread` + `worker_stream` during Backward, while `p.data`, `exp_avg`, and `exp_avg_sq` remain **100% untouched 32-bit FP32** on GPU!). Also upgraded `--sync_mode param_fp32` to full `float32`.
    - **Full 659,620,053-Number Numerical Audit (`CORRUPTED = False`):**
      - All `28 × 7 = 196` reconstructed layer matrices vs reference: **`max_abs_err = 0.000000`** (bit-for-bit match).
      - All 5 bundled buckets (`q`, `kv`[14×], `o`, `gu`[14×], `down`) vs PyTorch `autograd`: **`0.999987 – 1.000000`** cosine match; `1e-5` sub-ULP FP32 retention **`= 0.000010`**.
      - Post-train scan (`73.07M` FP32 params + `146.14M` FP32 AdamW states + `440.40M` BF16 28-layer slabs = `659,620,053` numbers): **`NaN = 0 | Inf = 0 | ZeroStd = 0`**, `GPU 0` vs `GPU 1` per-param FP32 diff **`= 2.92e-8` (< 0.25 FP32 machine epsilon)**.
    - **5-Min Verified Final Benchmark (`285.4s`, `245` steps × `8,192` = `2,007,040` global tokens trained):**
      - **Throughput:** **`8,487 tok/s` overall (`8,738 tok/s` post-warmup steady, `965.3 ms/step`, `Build28 = 0.0 ms`, `StudentFwd = 132.0 ms`, `StudentBwd = 619.2 ms`)**.
      - **Peak VRAM:** **`GPU 0 = 8.02 GiB` | `GPU 1 = 7.91 GiB`** (`~5.9 GiB` below Windows WDDM cliff on both cards).
      - **WikiText-103 (`L=2,048`) PPL:** **`BF16 = 2,322.49` | `PTQ_B8_L4 = 2,264.82`** *(best 5-minute perplexity of ALL runs — `64.8 MB` vs `840.0 MB` = `12.96×` smaller!)*.

---

## Branch 7: Full Multi-Epoch Distillation Baseline (`Qwen3-0.6B` → `4-Book Monarch-Qwen3`) `[RETIRED BASELINE — PRESERVED FOR REFERENCE]`
- **7.1 [RETIRED BASELINE] 5-Epoch `WikiText-2` (`2.54M` Unique / `12.74M` Trained Tokens) Baseline + Bit-Packed `65.4 MB` Export** ([distill_v7_baseline.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/distill_v7_baseline.py), [baseline_v7_wikitext2_5ep_k4b8.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/baseline_v7_wikitext2_5ep_k4b8.json)) `[RETIRED — SUPERSEDED BY V8 SOTA CURRICULUM; PRESERVED AS HISTORICAL BASELINE (67.05% TOP-5 / 45.20% TOP-1 TEACHER MATCH & 213.8 OOD PPL AT 65.4 MB)]`
  - **Note on Vocab CE Memory Guard:** Testing full-vocab FP32 `F.cross_entropy` alongside Top-64 KL tripped our `9.50 GiB` hard VRAM safety guard cleanly at Step 1 (`+1.16 GiB/seq` autograd allocation); replacing it with **Top-128 Sparse Teacher KL (`1.0 MB` VRAM) + 8-Layer `CosLoss + NormedMSE`** kept VRAM flat at **`8.22 / 8.15 GiB`** across all `1,555` steps (`24.80 min` active training at **`8,561 tok/s`**).
  - **Epoch-by-Epoch `WikiText-2` Validation PPL Curve (`L = 2,048`):**
    - `Stage-1B (49.9s, CosSim=0.1823)`: `5,228,691.91`
    - `Epoch 1 (2.55M toks)`: `2,168.35`
    - `Epoch 2 (5.10M toks)`: `881.55`
    - `Epoch 3 (7.64M toks)`: `628.65`
    - `Epoch 4 (10.19M toks)`: `369.64`
    - `Epoch 5 (12.74M toks)`: **`286.66`** *(still descending steeply at the end of Epoch 5 with zero overfitting!)*
  - **Comprehensive Post-Distillation Evaluation (`Teacher 840.0 MB` vs `Student Bit-Packed 65.21 MB` [`12.88×` smaller; `65.43 MB` `.pt` file on disk]):**
    - **Unseen `WikiText-2 Test` (`300,909` tokens):** Teacher `22.46` → **`Student BF16 = 293.40` | `Student PTQ_B8_L4 = 338.72`**.
    - **Out-of-Distribution `WikiText-103 Validation` (`32,768` unseen broader tokens):** Teacher `20.70` → **`Student BF16 = 213.77` | `Student PTQ_B8_L4 = 245.37`** *(even lower PPL on unseen `WikiText-103`, confirming true language transfer rather than dataset memorization!)*.
    - **Next-Token Agreement with `Qwen3-0.6B` Teacher (across `151,936`-token vocabulary on `300,909` unseen Test tokens):** **`45.20%` Top-1 Exact Match | `67.05%` Top-5 Match**!
    - **Generation Quality:** Produces grammatical English Wikipedia-style sentences with proper punctuation and syntax in both `BF16` and `65.4 MB` `PTQ_B8_L4` (limited only by `WikiText-2`'s ~600-article factual breadth).
    - **Full 659,620,053-Number Post-Train Audit:** **`NaN = 0 | Inf = 0 | ZeroStd = 0 | CORRUPTED = False` | `GPU 0 vs GPU 1 Per-Param FP32 Diff = 0.00e+00` (`0.0` literal bit-for-bit equality across both GPUs!)**.

---

## Branch 8: Modern SOTA 4-Source Curriculum + `LoLCATs` Scheduled Teacher-Forcing + Union-Support `GKD`
- **8.1 Local 3.70 GB (`>1.25B` Token) SOTA Dataset Download + V8 3-Phase Engine + 100% CPU-Only Mathematical Smoke Audit** ([download_sota_data.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/download_sota_data.py), [pilot_v8_sota_curriculum.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v8_sota_curriculum.py), [smoke_audit_v8_cpu.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/smoke_audit_v8_cpu.py), [v8_cpu_smoke_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v8_cpu_smoke_audit.json)) `[CODE + CPU SMOKE AUDIT PASS — STANDING BY FOR GPU GO-AHEAD]`
  - **Local NVMe SOTA Dataset (`./data/`, `3,698.9 MB`, `1,389,219` rows, git-ignored):**
    - `FineWeb-Edu` (`sample/10BT/000_00000.parquet`: `2,053.1 MB`, `726,000` educational docs)
    - `Cosmopedia-v2` (`train-00000`: `1,120.0 MB`, `376,289` synthetic textbooks)
    - `SmolTalk` (`train-00000` + `train-00001` + `test-00000`: `525.8 MB`, `286,930` multi-turn Q&A/reasoning/code chats)
    - Plus on-manifold `Qwen3-0.6B` Teacher Self-Generated sequences built into `pilot_v8_sota_curriculum.py`.
  - **CPU-Only Mathematical Audit (`0%` GPU / `0 MB` VRAM, `HIP_VISIBLE_DEVICES=-1`):**
    - `alpha = 1.0` (`LoLCATs` Layer-Wise Teacher-Forcing): **`0.00000000` forward input error**, **`0.00000000` upstream gradient leak into `Books 0..2`**, balanced all-book grads `[3.76, 3.62, 3.81, 3.54]`, exact `[3, 2, 1, 0]` Book hook order!
    - `alpha = 0.5` → `0.0` Scheduled Blend: verified upstream residual-canceling gradients `[4.65, 7.98, 15.31, 28.12]` and `0.00000000` equivalence to un-wrapped chain at `alpha = 0.0`.
    - Fisher-Normalized Union-Support `GKD` (`Teacher Top-64 ∪ Student Top-64`, `1.0 MB` VRAM): constant Fisher gradient norm across `beta ∈ {0.85, 0.50, 0.20}` (`0.02198 / 0.02188 / 0.02256`), extreme-logit finite, and crushed planted out-of-Top64 hallucination mass **`94.89% → 0.00%`**.
- **8.2 500-Step (`4.02M` Token) Dual-GPU V8 Pilot + Full Inner-Numerical X-Ray Telemetry** ([pilot_v8_sota_curriculum.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v8_sota_curriculum.py), [v8_sota_pilot_500st_v8_sota.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v8_sota_pilot_500st_v8_sota.json)) `[PARTIAL — HUGE DATA/VRAM/GKD WINS + EXPOSED WHY LONG TEACHER-FORCING DAMPENS MULTI-BOOK MONARCH!]`
  - **Systems, VRAM & 659.6M-Number Audit Wins:**
    - Sharing frozen `embed_tokens`/`lm_head` with Teacher (`-608 MB`), direct BF16 all-28-layer residual loss (`-1.75 GiB`), and 512-token chunked Union-`GKD` (`-0.87 GiB`) dropped Dual-GPU Peak VRAM to **`GPU 0 = 7.52 GiB` | `GPU 1 = 6.26 GiB`** (`6.41 GiB` in Phase 1!) at **`8,265 tok/s`** (`7,940 tok/s` overall including 11 sequential 64-token On-Policy rollouts; `QWait = 0.004 ms`, `SHMSync = 5.33 ms`).
    - **659,620,053-Number Audit:** `NaN = 0 | Inf = 0 | ZeroStd = 0 | UpstreamLeak@a=1.0 = 0.00000000 | Per-Param FP32 Diff = 5.81e-10 | CORRUPTED = False`.
  - **What Worked (`[WIN]`):**
    1. **4-Source SOTA Curriculum (`8.59M` cached tokens from our `3.70 GB` local shards):** Dropped Teacher PPL (`21.35` vs `23.75`) and immediately eliminated `WikiText-2`'s 1910s encyclopedia hallucinations (*mushrooms / British Army / Route 160*), producing domain-aligned continuations (*data/design/structure* for LLMs; *government/ministry/politics* for Augustus) in just `4.02M` tokens (`27.09%` Top-1 / `45.83%` Top-5 Teacher match on unseen SOTA-Val).
    2. **Phase 3 Union-Support Reverse-`GKD` (`beta = 0.20`) + On-Policy Rollouts (`Steps 326..500`):** Crushed out-of-Top64 Student hallucination mass **`71.9% → 36.6%`**, raised unassisted 28-layer cosine alignment `[0.672, 0.645, 0.602, 0.702] → [0.730, 0.715, 0.700, 0.771]`, and slashed PPL **`8×` (`26,885 → 3,384.5 BF16 / 3,616.5 PTQ_B8_L4`)** in just 175 low-LR (`0.35× → 0.12×`) steps!
  - **What the Inner Numericals Exposed (`[DEAD / OVERKILL]` — Holding `alpha > 0` Teacher-Forcing Past Warmup):**
    - At `Phase 1 (Steps 1..100, alpha = 1.0)`: Single-step Teacher-forced layer cosines hit **`[0.914, 0.958, 0.955, 0.973]`**, yet unassisted `alpha = 0.0` PPL at Step 100 was **`556,931`** (proving single layers cannot see or cancel upstream `~4%` shared-Book compression residuals when `alpha = 1.0`).
    - At `Phase 2 (Steps 125..250, alpha = 0.89 → 0.33)`: Blending `alpha * t_in + (1 - alpha) * s_prev` damped cross-layer gradients by `(1 - alpha)^k`, starving **`Books 0, 1, 2` to `gB = [0.02, 0.00, 0.02, 0.50]`** for 150 steps while consuming 65% of the Cosine LR budget!
    - **Actionable Synthesis for Production Runs:** Keep **V8's 4-Source SOTA Curriculum + `7.52/6.26 GiB` Shared-Head Engine + All-28-Layer BF16 Residual Loss + Union-Support Forward→Reverse `GKD` (`beta: 0.85 → 0.20`) + On-Policy Rollouts**, with **`alpha = 0.0` (full End-to-End cross-layer residual cancellation from Step 1, or `<= 20` warmup steps)** so all 4 Master Books get `[0.50, 0.50, 0.50, 0.50]` gradient drive during peak learning rate!
  - **[ACTIVE — VERIFIED] Branch 8.3: Final Deep Audit Sweep (`audit_final_sweep.py`, `pilot_v7_fused_dual.py`, `distill_v7_baseline.py`, `pilot_v8_sota_curriculum.py`)**
    - Swept all V7/V8 code, saved `65.43 MB` bit-packed checkpoint, and `8.59M`-token SOTA curriculum cache for logical, leak, and numerical edge cases; caught and patched 7 subtle issues:
      1. **Geometric vs Arithmetic `denom_msq` in V8 Phase 2:** Replaced `alpha * t_upd + (1-alpha) * t_full` (`21×` jump at `alpha=0.9` that starved `Books 0..2`) with log-space geometric `(t_upd ** alpha) * (t_full ** (1-alpha))` + `15% / 45%` phase split → restored Phase-2 `gB = [0.49, 0.20, 0.35, 0.50] → [0.50, 0.50, 0.50, 0.50]` and cut 12-step smoke PPL **in half** (`5,424.57`, `5,406.88` `PTQ_B8_L4`) at `6.99 / 6.84 GiB` VRAM!
      2. **Single-GPU H2D Stream Race (`RandomSpanPinnedStreamer`):** Added `slot_read_events` + `32 KB` `clone()` on `compute_stream` before `h2d_stream` stages the next ping-pong batch (`0` overwrite hazard in 1-GPU async mode) and extended `max_start` to `numel - seq_len + 1`.
      3. **Union-`GKD` Numerical Hardening & True `T=1.0` Full-Vocab Hallucination Metric:** Clamped boundary `beta in [1e-4, 1-1e-4]`, replaced fixed `-1e4` duplicate fill with scale-invariant `min - 100.0` (verified finite under `-50,000` logits & 100% duplicate Top-64), and switched `halluc_pct` to exact `T=1.0` full-151,936-vocab out-of-Top-64 mass in `no_grad` (`0` autograd VRAM).
      4. **`PTQ_B8_L4` BF16 Scale Underflow Immunity + Unpack Loader:** Verified saved `65.43 MB` `packed_b8_l4_monarch_qwen3_wt2.pt` unpacks with `0` zero/subnormal scales (`max_rel_err <= 4.8e-4`); upgraded scale storage to `bfloat16` (`2` bytes, zero subnormal underflow down to `1e-38`) and added `load_bitpacked_ptq_b8_l4_into_v7`.
      5. **Dynamic Dual-GPU SHM Sizing:** Replaced hardcoded `K=4, b=8` buffer sizes with `compute_v7_shm_elem_counts(n_layers, n_books, b)` and `trainable_param_count`.
      6. **Exception-Safe Hook/Mode/Handle Cleanup:** Wrapped all forward hooks in `try ... finally: h.remove()`, restored `(training, ckpt_active)` inside `eval_ppl_v7` / `eval_ptq_b8_l4_v7` / `eval_teacher_agreement`, and closed Windows `JobObject` handles via `close_job_object` in `finally:`.
      7. **SHA-256 Train/Val Document Deduplication Guard:** Audited `sota_curriculum_qwen3_local4src.pt` (`0` padding runs, `0` content document overlaps) and added SHA-256 val-hash filtering in `build_or_load_sota_curriculum`.
  - **[ACTIVE — VERIFIED] Branch 8.4: 500-Step V8 Rerun (`pilot_500st_v8_fixed`) & 4-Phase High-LR Mode-Covering → Low-LR Reverse-`GKD` Schedule** ([v8_sota_pilot_500st_v8_fixed.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v8_sota_pilot_500st_v8_fixed.json), [pilot_v8_sota_curriculum.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v8_sota_curriculum.py))
    - **500-Step Rerun Results (`3.97M` tokens, `18` On-Policy rollouts, `GPU 0 = 7.52 GiB / GPU 1 = 6.84 GiB`, `659.6M` Audit `CORRUPTED = False`, `Per-Param FP32 Diff = 1.49e-7`):**
      - **Phase 1+2 Geometric Norm Win (`Step 225`):** Unassisted `alpha = 0.0` SOTA-Val PPL reached **`9,973.80` at Step 225** (**`2.7×` lower PPL in `100` fewer steps** than `26,885.6` at Step 325 of `pilot_500st_v8_sota`!).
      - **Phase 3 High-LR Reverse-JSD Mode-Collapse Discovery (`Steps 226..500`):** Jumping straight to aggressive mode-seeking Reverse-JSD (`beta = 0.20`) at Step 225 while `lr_scale` was still high (`0.693`) shocked early books (`Cos` dipped `[0.630, 0.613] → [0.557, 0.582]` at Step 250) and induced sharp digit mode-collapse (`'1900000000...'` in BF16 greedy decode, ending at `5,732.04` BF16 / `6,159.94` `PTQ_B8_L4` vs `3,384.54` when `beta = 0.20` waited until `lr_scale < 0.40` at Step 325!). Meanwhile, our new exact `T=1.0` full-`151,936`-vocab hallucination metric dropped steadily from `99.18%` (Step 225) → `84.28%` (Step 500).
      - **Locked 4-Phase Schedule in `pilot_v8_sota_curriculum.py`:** `P1 (0..15%)` LoLCATs (`alpha=1.0, beta=0.90`) → `P2 (15..35%)` Geometric Blend (`alpha: 1→0, beta: 0.90→0.80`) → **`P3A (35..80%)` High-LR End-to-End Mode-Covering (`alpha=0.0, beta: 0.80→0.50`)** → **`P3B (80..100%)` Low-LR Mode-Seeking Reverse-`GKD` + On-Policy Polish (`alpha=0.0, beta=0.25`)**.

  - **[FINAL PRODUCTION WIN] Branch 8.5: `92.2×` ROCm HIP-Graph Concurrent Generator (`MonarchHipGraphGenerator`) + Fused C++ `F.rms_norm` & Native GQA SDPA** ([fast_monarch_gen.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/fast_monarch_gen.py), [fast_monarch_gen_bench.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/fast_monarch_gen_bench.json), [TRAINING_RECIPE.md](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/TRAINING_RECIPE.md))
    - **Diagnosis:** HuggingFace `model.generate()` ran at `51.8 tok/s` (`19.3 ms/tok`) due to ~500 WDDM Python kernel launches/token, dynamic `DynamicCache` `torch.cat`, and FP32 residual upcasting inside `Qwen3RMSNorm`. PyPI `triton-windows` is CUDA-only, **but** PyTorch `2.13.0+rocm10.0.0` natively supports **`torch.cuda.CUDAGraph` (ROCm HIP Graphs)**, C++ `F.rms_norm`, and `F.scaled_dot_product_attention(..., enable_gqa=True)`.
    - **Result (`64/64` exact greedy token parity vs HuggingFace `.generate()` at `7.71 GiB` Peak VRAM):**
      - `B = 1` HIP-Graph: **`230.7 tok/s`** (`4.33 ms/step`, **`4.5×`** vs HF)
      - `B = 16` HIP-Graph (used for On-Policy rollouts): **`2,467.2 tok/s/GPU` (`4,934.5 tok/s` Dual-GPU, `47.6×`)**
      - `B = 64` HIP-Graph: **`4,779.5 tok/s` on 1 GPU / `9,558.9 tok/s` across 2 GPUs (`92.2×` speedup!)**
    - **Training Speed & VRAM Upgrade:** Patching all 113 `Qwen3RMSNorm` modules with C++ `F.rms_norm` + `enable_gqa=True` cut Phase-1 Dual-GPU VRAM to **`7.32–7.49 GiB`** and boosted steady Dual-GPU distillation speed from `8,345 tok/s` to **`8,841 tok/s`** (`926 ms/step`). Locked down permanently in [TRAINING_RECIPE.md](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/TRAINING_RECIPE.md), venv `TRAINING_RECIPE.md`, and global `rocm-dual-gpu-training` skill.
  - **[FINAL PRODUCTION WIN] Branch 8.6: Full `12,000`-Step (`98,304,000`-Token) 8-Source Production SOTA Distillation (`Qwen3-0.6B` `840 MB` → `65.43 MB` Bit-Packed `Monarch-Qwen3`)** ([odm_monarch_core.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_monarch_core.py), [distill_v8_full.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/distill_v8_full.py), [download_sota_data.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/download_sota_data.py), [distill_v8_full_sota8_full_12k_k4b8.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/distill_v8_full_sota8_full_12k_k4b8.json))
    - **200-Step Pilot Discoveries That Unlocked Full Convergence (`pilot_200st_8src_v1..v3`):**
      1. Pure JSD vanishes when $q \ll p$ ($q \log(q/m) \to 0$, `7,200×` suppressed pull on missed Teacher tokens), while `Top128-only` Teacher Forward-KL has zero net sum $\sum_{j \in \text{T128}}(q_j - p_j) = 0$ against out-of-Top128 outlier spikes (`'000...'`). Combining **Union `(Teacher Top-64 ∪ Student Top-64)` Forward-KL (`w_rev = 0.04`)** in Phase 1 (`0..78%`) with **Low-LR Union Reverse-JSD (`w_rev: 0.04 → 0.25`) + HIP-Graphed `B=16` On-Policy Rollouts** in Phase 2 (`78..100%`) eliminated both failure modes (`3.6×` lower 200-step PPL: `15,886 → 4,416.7`).
      2. Replaced unbounded early quadratic activation MSE (`74.8` at Step 1) with **Bounded 8-Anchor-Layer Cosine (`<= 1.0`) + Outlier-Linear Huber `F.smooth_l1_loss`**, aligned all math/code templates to Qwen3's native `<think>\n\n</think>\n\n` format, and fixed `--resume` fresh-SHM `ctrl_arr[16:21] = start_step - 1` step-counter initialization.
    - **8-Source Production Corpus (`96.45M` unique interleaved `int32` train tokens + `229.4K` SHA-256-deduplicated 7-domain val tokens from `4.60 GB` / `2.09M` local rows):** `FineWeb-Edu` (`21.74M`), `SmolTalk` (`20.47M`), `Magpie-Qwen2.5-Pro` (`16.40M`), `FineMath-4plus` (`11.67M`), `Cosmopedia-v2` (`10.96M`), `NVIDIA OpenMathInstruct-2` (`9.91M`), `NVIDIA OpenCodeInstruct` [unit-test `>= 0.8`] (`5.21M`), `Qwen3-0.6B Self-Gen` (`97.1K`).
    - **Full `12,000`-Step (`98.30M`-Token) Execution & `659,620,053`-Number Integrity Audit:**
      - **Throughput & VRAM:** **`8,841.2 tok/s` steady Phase 1 / `8,706.2 tok/s` overall** (including `176` HIP-Graphed `B=16` concurrent On-Policy rollout steps!), **`GPU 0 = 7.32–8.11 GiB` | `GPU 1 = 7.87 GiB`**.
      - **Dual-GPU Audit (`659,620,053` numbers/GPU):** **`NaN = 0 | Inf = 0 | ZeroStd = 0 | CORRUPTED = False | Per-Param FP32 Diff = 3.49e-10`**.
    - **Final Step `12,000` Accuracy (`Teacher 840.0 MB` vs `Student BF16` vs Unpacked `65.43 MB` Bit-Packed `PTQ_B8_L4` [`12.88×` smaller]):**
      - **7-Domain GeomMean PPL:** `16,790,322` (Stage-1B) → `384.23` (1k) → `86.45` (2k) → `44.99` (3k) → `37.23` (4k) → `27.63` (5k) → `24.95` (6k) → `21.56` (7k) → `19.80` (8k) → `18.79` (9k) → `17.23` (10k) → **`16.71` (`BF16`) | `16.91` (`65.43 MB` `PTQ_B8_L4`)** vs Teacher `5.61` (**only `1.2%` quantization gap!**).
      - **Per-Domain (`Teacher` → `Student BF16` | `65.43 MB PTQ_B8_L4`):** `OpenCode` `2.29` → **`3.24 | 3.37`**, `OpenMath` `3.20` → **`5.13 | 5.36`**, `Magpie-Qwen` `3.24` → **`8.80 | 9.39`**, `SmolTalk` `5.22` → **`14.79 | 15.15`**, `FineMath` `5.82` → **`22.81 | 22.46`**, `Cosmopedia-v2` `10.02` → **`41.87 | 44.14`**, `FineWeb-Edu` `24.30` → **`176.08 | 155.24`**.
      - **Next-Token Agreement with `Qwen3-0.6B` Teacher (`151,936` vocab):** **`65.92%` Top-1 Exact Match | `86.91%` Top-5 Match** across `114,632` unseen 7-domain validation tokens!
      - **Zero-Shot OOD `WikiText` (`0` `WikiText` tokens in V8 training!):** **`277.72` `PTQ_B8_L4` on `WikiText-2 Test` (`46.60%` Top-1 / `70.02%` Top-5)** and **`226.46` `PTQ_B8_L4` on `WikiText-103 Val`** — beating the retired 5-epoch *in-domain* `WikiText-2` V7 baseline (`338.72` / `245.37`, `45.20%` / `67.05%`) completely zero-shot!

---

## Branch 9: Group-64 `INT4` Master-Book QAT (`37.21 MB`, `22.71×` Smaller), Brain–Fact Separation, & V9.1 DeepSeek `Engram` / Qwen4 `PLE` System-RAM Memory

- **9.1 `[FINAL QUANTIZATION WIN]` Group-64 `INT4` Straight-Through QAT (`QAT_B4_L4`) on Full 12k V8 Model (`65.43 MB` → `37.21 MB`, `22.71×` Smaller than `840.0 MB`!)** ([odm_v9_engram_asym_qat.py](odm_v9_engram_asym_qat.py), [run_v9_experiments.py](run_v9_experiments.py), [v9_result_v8_12k_qat_b4_l4_500st.json](v9_result_v8_12k_qat_b4_l4_500st.json))
  - **Why Old 4-Bit Master Books Hurt & How We Fixed It:** Naive per-row `INT4` Books (`1` scale across `1024–3072` columns) degraded 7-domain PPL from `16.71` (`BF16`) → `20.20`. Switching to **Group-64 Symmetric `INT4` (`bfloat16` scales, `0.00000000` float mismatch vs bit-packed `.pt`)** cut pre-QAT PPL immediately to **`17.43`**, and **500 Dual-GPU Exact-DDP QAT steps (`8,201 tok/s`)** polished the disk-unpacked **`37.21 MB`** `.pt` file (`36.99 MB` raw layers = **`22.71×` smaller than `840.0 MB`**) to **`17.32` 7-domain PPL** and **`86.69%` Top-5 / `65.50%` Top-1** Teacher agreement — *beating* `65.43 MB` `PTQ_B8_L4` on `OpenCode` (`3.31` vs `3.37`), `OpenMath` (`5.12` vs `5.36`), `Magpie-Qwen` (`9.16` vs `9.39`), `Cosmopedia` (`44.05` vs `44.14`), and zero-shot `WikiText-2` Top-5 (`70.58%` vs `70.02%`)!
- **9.2 `[PARTIAL / KEY ATTRIBUTION]` 4-Arm 250-Step Controlled Attribution & `3,000`-Step V9 Run** ([v9_result_v9_ablate1_uniform_250st.json](v9_result_v9_ablate1_uniform_250st.json), [v9_result_v9_ablate2_asym_250st.json](v9_result_v9_ablate2_asym_250st.json), [v9_result_v9_ablate3_asym_factlora_250st.json](v9_result_v9_ablate3_asym_factlora_250st.json), [v9_result_v9_full_asym_engram_qat_3000st.json](v9_result_v9_full_asym_engram_qat_3000st.json))
  - **Arm 1 (`Uniform K_attn=4, K_mlp=4, b=8`):** Step-250 PPL = `3,857.67`.
  - **Arm 2 (`Asymmetric K_attn=2, b_gu=16, b_down=32`):** `[DEAD FOR K_attn=2]` Step-250 PPL = `6,214.61` (`Stage-1B cos` dropped `0.1823 → 0.1458`: sharing 1 Attention Book across 14 layers starves early-vs-mid RoPE head diversity while saving only `1.7 MB` at `INT4`).
  - **Arm 3 (`+ Folded SVD MLP Fact Residual r=16/32`, `0` extra runtime GEMMs):** `[WIN]` Slashed Step-250 PPL from `6,214.61 → 3,987.43`.
  - **Arm 4 (`+ 0-VRAM System-RAM Bigram/Trigram Engram`, `8.50 MB` `INT4` in RAM):** `[BIG WIN]` Crushed Step-250 PPL to **`2,820.67` (`-26.9%` vs Uniform V8; `-32.0%` `FineWeb-Edu`, `-31.3%` `Cosmopedia`, `-46.5%` `SmolTalk`, `-39.9%` `OpenCode`)** and beat V8 by **`-20.5%` at Step `2,000` (`68.77` vs `86.45`)**, finishing Step `3,000` at `53.25` unpacked `INT4` (`76.58%` Top-5, `5.85` `OpenCode`).
- **9.3 `[FINAL ARCHITECTURE WIN]` V9.1: Restored `K_attn = 4` + Collision-Immune DeepSeek `Engram` / Qwen4 `PLE` System-RAM Memory** ([odm_v9_1_deepseek_engram.py](odm_v9_1_deepseek_engram.py), [v9_result_v9_1_deepseek_k4_engram_qat_3000st.json](v9_result_v9_1_deepseek_k4_engram_qat_3000st.json))
  - **4 DeepSeek/Qwen4-PLE Upgrades (`0.0 MB` permanent VRAM, iso-memory `8.50 MB` `INT4` System-RAM table, `549.7M` audited numbers/GPU, `0.000` cross-GPU L1 diff!):**
    1. **Tokenizer Canonicalizer** $x'_t = \mathcal{P}(x_t)$ (`151,936 → 110,323` canonical IDs = **`-27.39%` collision reduction**).
    2. **`8`-Head Disjoint Prime Hashes** (`4` Bigram + `4` Trigram `32,768 × 64` sub-tables, $1/\sqrt{4}$ collision-canceling sum).
    3. **Key–Query Dot-Product Collision Gate** $\alpha_{t,m} = \sigma((\bar{q}_{t,m}^\top \bar{k}_{t,m}/\sqrt{32})\tau_m + b_m)$.
    4. **Causal Width-4 Depthwise `Conv1D` + Early Layer-2 Injection** (`Layers [2, 9, 16, 23]`).
  - **Result (`3,000` Steps = `24.58M` Tokens, `45.35 MB` raw `INT4` Brain [`18.52×` smaller] + `8.50 MB` `INT4` System-RAM Engram):**
    - **Step `2,000`:** **`68.41` PPL (`-20.9%` lower than V8's `86.45`**, `-36.3%` on `Cosmopedia` `284.0` vs `446.1`, `-28.3%` on `Magpie` `52.8` vs `73.6`)!
    - **Step `3,000`:** **`44.62` `BF16` PPL (beats V8's unquantized `44.99`!)** and **`46.00` disk-unpacked `INT4` PPL (`-13.6%` better than V9's `53.25` across ALL 7 domains + `-11.2%` on OOD `WikiText-2`, `77.68%` Top-5 / `56.09%` Top-1 Teacher match, and `4-bit` V9.1 ALREADY beats `BF16` V8 on `OpenCode` `5.73`, `OpenMath` `8.27`, and `FineMath` `54.65`!)**.

---

## 11. Scaling `20×` Larger to `Gemma-4-12B`: Whole-Layer Split, Bottleneck Profiling, Wave-1F1B & ROCm HIP Graphs

- **Initial Dead Branch — Packing `12B Teacher + 12B Student` onto 1 GPU:** Hit `12.78/13.33 GiB`, triggering Windows WDDM PCIe paging and OOM at Step 4.
  - *Pivot:* **2-GPU Whole-Layer Split at `Layer 23 | 24`** (`num_kv_shared_layers == 0`, 100% disjoint Master Books `0..1` vs `2..3`, `0` tensor parallelism, `0` P2P) dropped base VRAM to `7.49 GiB`/GPU with `0.00000000` split error.
- **Bottleneck Profiling (`mb=2, L=1024`, `329.3 tok/s` baseline):** CUDA event profiling revealed `8×` redundant Student layer construction (`4` fwd + `4` bwd recompute), `4×` redundant Monarch backward, `4×` redundant Teacher INT4 unpack, a `3.28s` 2-slot pipeline stall, and CPU `INT4` QAT contention (`421–2,500 ms` vs `53 ms` GPU).
  - *Fixes:* Layer-outer `Wave-K=2` bundling + V7 top-layer turnaround reuse (`0.00 ms` on `L23/L47`) + `8`-slot shared-RAM ring + Stage-1 drain D2H overlap + GPU `INT4` QAT (`pack_int4_g64_tensor_rocm_exact` for `0.00000000` parity) lifted speed **`329.3 → 485.7 tok/s`** (`631.2 tok/s` steady wave).
- **Windows WDDM Post-Eval Paging Trap Caught During 32-Step Pilot:** Steps 1–16 ran at `482–484 tok/s`, then Step-16 `eval` left `+0.51 GiB` cached `lm_head` blocks on Display GPU 1 (`10.70 → 11.21 GiB` reserved), dropping Steps 17–32 to `129 tok/s`.
  - *Fix:* Switched `eval_2stage_gemma4` agreement checks to zero-alloc `fused_top64_and_lse(k=5)` + `gc.collect(); torch.cuda.empty_cache()` after every eval.
- **C++ Fused `F.rms_norm` AMP Trap & `96` ROCm HIP Graphs:**
  - Wrapping `F.rms_norm` inside `with torch.amp.autocast("cuda", enabled=False):` was essential because PyTorch AMP silently promotes `F.rms_norm` outputs to `float32` (`stage_split_diff: 1.14 → 0.00000000`).
  - Capturing all `48` owned construct/Monarch-backward sequences per GPU into `torch.cuda.CUDAGraph`s (`2.00 MiB` shared pool, `0.00000000` diff vs Eager) boosted throughput to **`525.8 tok/s` (`ga=8`) / `568.3 tok/s` live (`ga=12`, `~710 tok/s` steady wave = `8.52T param-tok/s`)** at **`9.91 / 9.23 GiB` VRAM** (`Wave-K=3` serialized to 1 in-flight wave at `323.3 tok/s` and was rejected).


---

## 12. V11 NVIDIA Colab Port & V12 `Gemma-4-E2B` Native RDNA4 `FP8` + `rolling_3slot` Max-Concurrency Stack (`2,415.7 tok/s`)

- **V11 (`colab_nvidia/`):** Built a standalone NVIDIA CUDA (`G4 96GB / A100 / L4`) port of `Gemma-4-12B` with `scaled_1b` / `scaled_1.7b` Student presets, GPU fused optimizers, and `RLIMIT_AS` RAM cap.
- **V12 (`odm_gemma4_e2b.py`, `distill_gemma4_e2b.py`):** Pivoted local Dual RX 9070 XT training to **`google/gemma-4-E2B-it`** (`35` layers → **`381.82 MB` Group-64 `INT4` `.pt`, `21.12×` smaller** than `8,060.24 MB` non-vocab Teacher) so both GPUs run 100% Zero-P2P Exact-DDP (`0 ms` pipeline bubble) under a `45.0 GiB` Win32 Job-Object RAM cap:
  - Dropped `4.375 GiB` unigram PLE from the Student (`0`-VRAM `2.19 GiB` Shared-RAM `INT8` table for the Teacher), kept built-in Context-PLE (`20.92 MB` `INT4`), and protected all `15` Zone-1 `1-KV-head` `(k_proj, v_proj)` including KV-sharing sources `L13` & `L14` (`7.17 MB` `INT4`).
  - Eliminated the `5,987 ms` ROCm masked-SDPA backward bottleneck by aligning `L = 512 == sliding_window` (`100%` mask-free `is_causal=True` Flash/SDPA), paired Per-Channel RDNA4 `FP8` Teacher (`209.7 TFLOPS`, `2.335 GiB`) with `rolling_3slot` (`[prev, curr, next]`) async prefetch + `70` HIP Graphs + monotonic raw-`BF16` `262k` `topk` + sharded C++ `AdamW(fused=True)`, lifting Dual-GPU speed **`467 → 2,415.7 tok/s` steady (`2,422 tok/s` peak, `5.19×`)** at `9.35 / 8.93 GiB` VRAM and `39.35 GiB` RAM with **`0.0` cross-GPU drift** across `752,491,776` numbers.
  - Catalogue of every bug, bottleneck, and fix from `V1` through `V13` recorded in [ISSUES_AND_FIXES_V1_TO_V12.md](ISSUES_AND_FIXES_V1_TO_V12.md).

---

## 13. V13 Full `144.18M`-Token `Gemma-4-E2B` A100 Convergence (`85.06%` `262k` Top-5) & Qualitative Capacity Diagnosis

- **100% GPU-Resident Zero-Cache NVIDIA Port (`colab_nvidia/odm_gemma4_e2b_g4.py`, `distill_gemma4_e2b_g4.py`):**
  - Co-located `BF16` Teacher, GPU-resident `INT8` PLE (`0.04 ms` gather), pre-dequantized `0.75 GiB` `BF16` `262k` shared vocab, `cached_35` (`3.36 GiB`, `70` CUDA Graphs), pure-`BF16` Top-64 Union-KL (`533 → 140.8 ms`), and zero-sync fused-lens GPU 5-step Newton-Schulz Muon (`365 → 191 ms`) inside **`28.82 / 39.49 GiB` VRAM** on a single `A100-SXM4-40GB`, reaching **`6,041 tok/s` peak (`5,954` w/ live QAD, `5,560` w/ on-policy GKD, `5,257` w/ live 4-bit QAD — `2.65×` faster than Dual RX 9070 XT)**.
  - Solved Colab's detached-subprocess idle timeout via **Multi-Kernel WebSocket `Keepalive v3`** (executing 1-ms pings across all `3/3` active kernels including `Untitled2.ipynb`'s primary `/api/sessions` kernel every `115–145s`), completing `4,400` steps (`144.18M` tokens across all 12 domains + `4.92M` Stage-1) in `7h 43m` with zero disconnects.
- **Final Verified Unpacked `381.83 MB` `INT4` Results (`v13.0`, `c01ca9c`):**
  - **`57.644` 10-Domain GeoMean PPL (`L=512`, `0.000` disk-reload diff) / `50.750` (`L=1024`, beating V12's `51.899`)**, **`85.06%` Top-5 / `63.08%` Top-1 (`63.13%` peak) `262k`-vocab Teacher match**, `4.20` `OpenCode`, `6.25` `OpenMath`, `960.2` (`L=512`) / `701.1` (`L=1024`) OOD `WikiText-2` (`77.76%` Top-5), and `18/18` clean `752,491,776`-number audits.
- **5-Prompt Concurrent 2-GPU Duel (`eval_gemma4_e2b_5prompt_duel.py`, `584001d`):**
  - `381.83 MB` V13 Student ran **`2×` faster** than the `8,060 MB` Teacher (`131–140 tok/s` vs `68.4 tok/s`), reproduced clean Python (`is_palindrome` with `re.sub` + `[::-1]`) and Markdown/LaTeX structure, **but exposed the `21×` hard-assigned `INT4` capacity wall** on 2-variable algebra (`S+L=40, 3S+5L=156`) and world-knowledge explanations (`"blue color of the sun"`, `"The Mind is the Mind"`).

---

## 14. Branch 14 (`ODM V14` Hypothesis): Pure-`BF16` Shared Master Base Sets + Per-Layer Learned Functional Reconstruction (`FuncGen`)

- **Core Hypothesis (User Insight):** Instead of squeezing 35 layers into hard-assigned `INT4` books (where 4-bit rounding noise on a shared book echoes across every layer using it, and layers cannot blend across books), store a small bank of **high-precision shared Master Base Sets** (`K = 3` in pure `BF16`, zero quantization) plus **per-layer learned functions** `f_l(B_1, B_2, B_3)` that reproduce full-precision `BF16` layers on the spot (`0` dense layers stored on disk or persistently in VRAM).
- **Phase 1 `[PROVED]` — Pure Mathematical & Capacity Stress-Test (`bench_funcgen_math_stress.py`, `funcgen_math_stress_results.json`):**
  1. **Stress Test 1 (32-Layer Weight Matrix & Singular-Value Spectrum Reconstruction, `16.0 MB` Dense `BF16` Target):**
     - `A. V13 Hard 4-Book INT4` (`0.80 MB`, `20.1×`): `rel_err = 0.5288 | cos = 0.8482 | sv_err = 0.1382 | 0.756 ms/L`
     - `B. 3-Base BF16 Soft-Mix` (`2.02 MB`, `7.9×`): **`rel_err = 0.4495 | cos = 0.8931 | sv_err = 0.1019 | 0.759 ms/L`** (`-15.0%` error, `-26.3%` spectral error at identical build latency!)
     - `C. 3-Base BF16 Soft-Mix + Elementwise Nonlinearity (silu/sin)` (`2.04 MB`, `7.8×`): `rel_err = 0.4490 | cos = 0.8934 | sv_err = 0.1015` (tiny `0.0005` gain because weights have small `std ~ 0.04` where `silu`/`sin` are nearly linear — confirming cross-base soft mixing + high base precision are the dominant levers!).
     - `D. Iso-MB Control: 6-Base INT8 Soft-Mix` (`2.09 MB`, `7.7×`): `rel_err = 0.4223 | cos = 0.9064 | sv_err = 0.0922` (proves `2×` more `INT8` bases beats `BF16` at identical MB; user chose to validate **Pure `BF16` only** first in Phase 2).
  2. **Stress Test 2 (12-Layer High-Entropy Random Fact Capacity — `4,096` Uncompressible Facts):**
     - `A. V13 Hard 4-Book INT4`: `45.26%` exact recall (`1,854 / 4,096`) — reproduces V13's exact capacity wall!
     - `B/C/D (3-Base BF16 / 6-Base INT8 Soft-Mix)`: **`100.00%` exact recall (`4,096 / 4,096`)**, `0` NaN/Inf!
  3. **ROCm Systems Catch During Phase 1:** `torch.einsum("k,kij->ij")` and 1D-vector `torch.matmul([K], [K, 262144])` hit slow unfused ROCm/GEMV fallbacks; replacing with fused broadcast multiply-sum `(a_w * B_all).sum(dim=0)` restored **`0.759 ms/layer`** build speed.
- **Phase 2 `[VERIFIED WIN]` — Pure-`BF16` Controlled Shootout on `HuggingFaceTB/SmolLM2-360M-Instruct` (`32` uniform layers, `630.0 MB` dense `BF16` layers, [bench_smollm2_bf16_funcgen.py](bench_smollm2_bf16_funcgen.py), [smollm2_360m_bf16_funcgen_results.json](smollm2_360m_bf16_funcgen_results.json)):**
  - **Teacher Baseline (`630.0 MB` `BF16` layers):** `5-Domain GeoMean PPL = 4.95` (`smoltalk = 3.35`, `opencode = 2.65`, `openmath = 2.91`, `cosmopedia = 6.77`, `fineweb = 17.02`).
  - **Arm 1 (`hard_4book_bf16`, `88.90 MB`, `7.09×` smaller — 4 hard-assigned `BF16` books):**
    - `Step 100`: `1,054.14` PPL (`26.68%` Top-5) → `Step 250`: `150.55` PPL (`50.52%` Top-5) → **`Step 500` (`4.1M` toks, disk-reloaded on-the-spot `88.90 MB`): `74.150` PPL (`37.15%` Top-1 / `59.33%` Top-5)** (`smoltalk = 74.07`, `opencode = 18.98`, `openmath = 16.26`, `cosmopedia = 262.30`, `fineweb = 373.95`; `6,211 tok/s`).
  - **Arm 2 (`soft_3base_bf16`, `70.15 MB`, `8.98×` smaller — `21.1%` SMALLER than Arm 1! — ONLY `3` shared `BF16` Master Base Sets + `32` per-layer learned soft-mix functions `(α_l, β_l)`):**
    - `Step 100`: **`731.27` PPL (`-30.6%` lower!)** (`30.77%` Top-5) → `Step 250`: **`123.49` PPL (`-18.0%` lower!)** (`52.89%` Top-5) → **`Step 500` (`4.1M` toks, disk-reloaded on-the-spot `70.15 MB`, `0.001` diff!): `64.549` PPL (`-12.95%` LOWER PPL WITH `21.1%` LESS MEMORY!! `38.20%` Top-1 / `61.13%` Top-5)**, beating Arm 1 across **ALL 5 domains (`smoltalk = 61.12 [-17.5%]`, `opencode = 15.81 [-16.7%]`, `openmath = 14.54 [-10.6%]`, `cosmopedia = 228.50 [-12.9%]`, `fineweb = 349.06 [-6.6%]`; `5,396 tok/s`)**!
  - **Key Scientific Conclusion (`ODM V14` Locked Upgrade):** Replacing hard-assigned layer-to-book partitions (`L0..7 → B0`) with **continuous per-layer learned soft-mix functions `(α_l, β_l)` over all shared high-precision `BF16` Master Base Sets** simultaneously **shrinks model size (`-21.1%`) AND improves accuracy (`-13.0%` PPL across all domains)** with **`0.001` exact disk-to-on-the-spot reload parity** and zero dense layers stored on disk. Ready for Phase 3 full-scale `BF16` training on `SmolLM3-3B` or `Gemma-4-E2B`.
- **Phase 2.5 `[ACTIVE]` — Pure-`BF16` V14 Upgrade Ablations & Audited Folded-SVD Runs (`SmolLM2-360M-Instruct`, [bench_smollm2_v14_upgrades.py](bench_smollm2_v14_upgrades.py), [bench_smollm2_v14_turbo.py](bench_smollm2_v14_turbo.py)):**
  - **Arm A (`v14_1_blockmix_bf16`, `70.54 MB` disk, `6,956 tok/s`, `12.46 GiB` VRAM) `[REJECTED]`:** Replacing scalar `(α_l, β_l)` with per-block mixing weights `[N, nbo, K]` finished at **`70.037` PPL** (`37.53%` Top-1 / `60.04%` Top-5) — worse than Phase 2's simpler **Scalar 3-Base (`64.549` PPL)** because hundreds of independent block scalars per layer receive weaker, noisier gradients over 500 steps.
  - **Arm B (`v14_2_blockmix_hadamard_bf16`, `70.61 MB` disk, `5,770 tok/s`, `8.25 GiB` VRAM w/ `_build_4` checkpointing) `[REJECTED]`:** Adding a non-zero initial cross-base Hadamard product (`M1_norm ⊙ M2`) destabilized early training and finished at **`111.069` PPL** (`32.77%` Top-1 / `54.14%` Top-5).
  - **Key Speed & Audit Catches Applied to Turbo Runs (`Arm C r=8` & `Arm D r=16`):**
    1. Pure-BF16 `_build_4` activation checkpointing saved **~4.5 GiB VRAM** on Display GPU 1 (`8.25–8.31 GiB` vs `12.46–12.51 GiB`).
    2. Top-64 KL without exact full-vocab `logsumexp` normalizer (`log_Z`) allowed non-Top-64 logits to drift (`10k+` PPL); fixed and verified that on SmolLM2's smaller `49k` vocab, chunked exact full-`49k` KL is **both faster on ROCm (`+18%`) and unbiased on tail tokens** (`topk(64)` remains reserved for `128k–262k` vocabs).
    3. Pre-solved residual SVD (`U_l, V_l`) requires a 2-stage Warm-Start (120 joint MSE steps *first*, then exact top-`r` residual SVD) + 25-step linear LR warmup with gentler `lr=3e-4` on `(U, V)` so Step-1 Adam does not scramble the factors.
    4. **Resource Rule (User Directive):** Focus 100% on the new pure-`BF16` V14 architecture only—stop rerunning older baselines.
  - **Final Verified Pure-`BF16` Turbo Results (`500` steps = `4.1M` tokens, on-the-spot disk reload, zero dense layers stored):**
    - **Arm C (`v14_3_scalar_svd8_turbo_bf16`, `74.84 MB` on disk, `8.43×` smaller, `6,672 tok/s`, `12.51 GiB` VRAM):**
      - Warm-Start cosine: `{'qkv': 0.5754, 'o': 0.5303, 'gu': 0.4973, 'dn': 0.5118}` (`41.93s`).
      - `Step 100`: `420.04` PPL → `Step 250`: `98.95` PPL → **`Step 500` (disk-reloaded, `diff=0.003`): `57.408` PPL (`38.90%` Top-1 / `62.14%` Top-5)** (`smoltalk=54.04`, `opencode=14.48`, `openmath=12.89`, `cosmopedia=206.27`, `fineweb=299.86`) — **`-11.1%` lower PPL** than Phase 2's `64.549`!
    - **Arm D (`v14_4_scalar_svd16_turbo_bf16`, `79.53 MB` on disk, `7.94×` smaller, `6,173 tok/s`, `8.31 GiB` VRAM w/ `ckpt_build`) `[WINNER]`:**
      - Warm-Start cosine: `{'qkv': 0.5754, 'o': 0.5303, 'gu': 0.5153, 'dn': 0.5308}` (`43.30s`).
      - `Step 100`: `362.87` PPL → `Step 250`: `90.61` PPL → **`Step 500` (disk-reloaded, `diff=0.006`): `54.399` PPL (`39.42%` Top-1 / `62.80%` Top-5)** (`smoltalk=51.30`, `opencode=13.45`, `openmath=12.34`, `cosmopedia=197.20`, `fineweb=283.77`) — **`-15.7%` lower PPL** than Phase 2's `64.549` and **`-26.6%` lower** than Hard 4-Book `74.150`!
  - **Honest Real-Output Check ([eval_v14_real_prompts.py](eval_v14_real_prompts.py), [v14_turbo_real_prompts.json](v14_turbo_real_prompts.json)):**
    - On 4 greedy prompts (`96` tokens, pure `on_the_spot_mode = True`, `10.7 tok/s` ungraphed eager), **after only `500` steps (`4.1M` tokens, ~3% of a full run)**, neither `r=8` nor `r=16` answers correctly yet—both fall into greedy repetition loops (`"convert the function to the function..."`, `"cups of cups of cups..."`), though `r=16` already recovers Python fence/`.lower()` syntax and topic words (`coffee cups`).
    - Meanwhile, the `SmolLM2-360M-Instruct` Teacher *itself* missed the coffee-shop algebra and the pound-of-steel riddle, confirming that for a real full-budget distillation run, scaling the winning **Scalar 3-Base + Folded `r=16` SVD** recipe to **`SmolLM3-3B`** (already cached locally) is far better than over-investing in a 360M teacher.
- **Core Evaluation Principle (User Insight — Correctness Over Similarity):**
  > **Weight similarity (cosine) is NOT the objective — real output correctness is.**
  - Because `FuncGen` is a **new architecture**, its reconstructed weight matrices do not need to look numerically identical to a dense Teacher's matrices to compute the right answer (and conversely, higher weight cosine alone does *not* guarantee correct reasoning, code, or math).
  - **Locked Evaluation Standard for V14+:**
    1. **Cosine similarity** is used **only** as a quick Warm-Start sanity check (confirming initialization isn't collapsed/random).
    2. **Primary judgment = Real generated outputs** tested side-by-side against the Teacher on concrete prompts (Python code that actually runs, math with the right final number, factual/reasoning explanations that are genuinely right—not just fluent-looking).
    3. **Secondary quantitative checks = Held-out multi-domain PPL + Top-1/Top-5 accuracy** on unseen validation text (measuring real next-token correctness, not weight resemblance).

---

## 15. Branch 15 (`ODM V14 Standalone`): 100% Teacher-Free From-Scratch Pretraining (`169.6 MB` Pure `BF16`) + Vector-First HIP-Graph Inference

- **Architecture & Systems ([odm_v14_standalone.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_v14_standalone.py), [pretrain_v14_standalone.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pretrain_v14_standalone.py), [eval_v14_standalone.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/eval_v14_standalone.py)):**
  - Completely removed Teacher & external HuggingFace model dependency: **`169.63 MB`** standalone `.pt` (`79.38 MB` 32-layer V14 FuncGen body [`7.94×` smaller than `630 MB` dense] + `90.00 MB` tied trainable `embed_tokens`/`lm_head` + `0.25 MB` fused C++ `F.rms_norm` weights).
  - **Full `2.41B`-Token Zero-RAM Local Corpus ([pack_v14_full_dataset.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pack_v14_full_dataset.py)):** Streamed all `5.80 GB` (13 domains: `FineWeb-Edu`, `Cosmopedia-v2`, `Tulu3`, `SmolTalk`, `OpenMath2`, `Wikipedia EN`, `FineMath 4+`, `OpenThoughts3`, `Nemotron Chat`, `OpenHermes 2.5`, `Magpie Pro`, `OpenCode`, `Science Thoughts`) into **`2,408,187,179` `uint16` tokens** (`4.59 GB` NVMe `np.memmap`, `307` val docs SHA-256 deduplicated).
  - **Vector-First Factorized Decode + ROCm HIP Graph (`V14HipGraphGenerator`):** Never materializes dense `W_l` during single-token decode (`0.0 MB` temporary layer buffer, `0.999987–0.999990` cosine vs dense build, `32/32` exact token parity).
- **Pre-Flight + 3 Progressive Test Runs & Internal Numerical Audits:**
  - **Pre-Flight Audit (`7/7 PASS`, [v14_preflight_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_preflight_audit.json)):** `ce_diff = 4.77e-7`, `h_grad_cos = 1.000000`, `36/36` live params (`Dead = 0, NaN = 0`), `0.000000` BF16 reload diff, `32/32` HIP-Graph token parity.
  - **Test Run 1 (`100` steps, 1-GPU, [v14_test1_1gpu_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_test1_1gpu_audit.json)) `[CAUGHT & FIXED RESIDUAL BLOWUP]`:** Hit `9,896 tok/s` steady (`12.26 GiB`, `5Dom PPL = 1,006.3`, `NaN = 0`), **but internal X-Ray caught residual-stream activation RMS exploding `2.4 → 138.2` at Step 50**. Fixed by adding Gemma-style **Sandwich Post-Sublayer RMSNorms** (init `1/sqrt(32)`) + **Per-Head QK-Norm** (`+0.12 MB`).
  - **Test Run 2 (`250` steps = `4.1M` toks, Dual-GPU Exact-DDP, [v14_test2_2gpu_ddp_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_test2_2gpu_ddp_audit.json)) `[PASS]`:** Residual RMS slashed **18×** (`138.2 → 7.44`, `L0=0.36, L15=4.54, L31=7.44`), **`CrossGPU_Diff = 0.00e+00`** (bit-for-bit FP32 parity!), `VRAM = 8.84 GiB/GPU`, `5Dom PPL = 335.16`, `NaN = 0`. Caught `542 ms/step` sync bottleneck.
  - **Test Run 3 (`1,000` steps = `16.4M` toks, Dual-GPU Exact-DDP + `45 GiB` Windows Job-Object RAM cap + Bounded Pinned Prefetcher, [v14_test3_eval_verify.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_test3_eval_verify.json)) `[PASS + CAUGHT CONTIGUOUS QK-NORM HIP-GRAPH FIX]`:**
    - Smooth zero-teacher convergence: `238.61` (250) → `104.72` (500) → `60.99` (750) → **`48.911` 5-Domain PPL at Step 1,000** (`openmath = 9.92`, `opencode = 15.38`, `smoltalk = 47.64`, `cosmopedia = 183.69`, `fineweb = 209.81`; `RMS = [0.40, 2.94, 5.50]`, `SVD_gu = 0.0905`, `VRAM = 8.81 GiB`, `NaN = 0`, `11,836 tok/s`).
    - Caught non-contiguous `q_norm`/`k_norm` inside HIP-Graph capture; fixed by applying `F.rms_norm` before `.transpose(1, 2)` → verified standalone reload (`48.911` PPL, `0.000` diff) + **`65.9 tok/s` `B=1` HIP-Graph decode at ONLY `0.839 GiB` total standalone VRAM!**
- **Full Production Pretraining Run `[LAUNCHED — AUTO-MONITORED EVERY 30 MIN]`:**
  - `v14_full_standalone_500m`: **`15,260` steps × `32,768` global tok/step (`mb=4, ga=4, L=1024`) = `500.04M` tokens** across all 13 domains (`2.41B` memmap), `45 GiB` Job-Object RAM cap, `14.5 / 13.0 GiB` GPU caps, periodic `best`/`last`/`opt` checkpoints + live JSON X-Ray every `500` steps.
  - **V1 Milestones (`Steps 0 → 6,000`, `196.6M` tokens, ZERO Teacher):** `5Dom PPL` dropped monotonically `52.02 (500) → 25.98 (1k) → 19.76 (1.5k) → 16.67 (2k) → 14.86 (2.5k) → 13.82 (3k) → 12.91 (3.5k) → 12.17 (4k) → 11.71 (4.5k) → 11.20 (5k) → 10.79 (5.5k) → 10.438 (6k)` at `13,386 tok/s`, `8.90 GiB` VRAM, `NaN = 0`.
  - **V2 Turbo Engine Upgrade at Step `6,000` ([odm_v14_standalone_v2.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_v14_standalone_v2.py), [pretrain_v14_standalone_v2.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pretrain_v14_standalone_v2.py), [v14_v2_audit_40st_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_v2_audit_40st_audit.json)) `[VERIFIED +61% SPEEDUP]`:**
    - Non-destructive V2 copy implementing `1×/step` cached BF16 dense weights + exact single chain-rule build-backward (cuts `256` layer rebuilds/step → `32` fwd + `32` bwd), fused analytical CE+z-loss (eliminates 16× `189 MB` casts/allocs + 32 `.item()` syncs), 0.5M-float L3-tiled 20-thread sync, and stateful `opt.pt` saving.
    - **40-Step Dual-GPU A/B Audit (`6,000 → 6,040`):** **`21,535 tok/s`** steady (**`+61%` faster** than V1's `13,386 tok/s`), **`8.95 GiB` VRAM**, **`5Dom PPL = 10.123`** (down cleanly from `10.438`), **`CrossGPU_Diff = 0.00e+00`**, **`reload_diff = 0.0`**, **`NaN = 0`**; resumed full `500M` run from Step `6,000` on V2.
  - **V3b Pure-`BF16` Engine Upgrade at Step `7,000` (`9.852` Single-Digit PPL!) ([odm_v14_standalone_v3.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_v14_standalone_v3.py), [pretrain_v14_standalone_v3.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pretrain_v14_standalone_v3.py), [V14_ISSUES_AND_FIXES.md](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/V14_ISSUES_AND_FIXES.md), [v14_v3b_audit_40st_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_v3b_audit_40st_audit.json)) `[VERIFIED +70% SPEEDUP]`:**
    - External deep audit caught 3 unimplemented pre-casts in V2 (`norms_bf` discarded, `bases` cast 64×/step = `11.3 GB`, `embed` cast 4×/step) plus dropped post-eval `empty_cache()` and `40×` eval rebuilds.
    - Fixed all 3 pre-casts ONCE/step (`PrecastAll`), added `evaluate_5dom_fast` (`1×` build/eval: `12.6s → 2.5s`), restored `empty_cache()`, and verified via 40-step A/B audit (`chunk_tokens=2048` and extra pre-pack sync regressed to `20.5k tok/s` and were reverted to `chunk=1024`!).
    - **Verified V3b Audit (`7,000 → 7,040`, exact `--resume_opt` with `opt_loaded = True`):** **`22,716 tok/s`** steady (**`+70%` over V1**, **`8.89 GiB` VRAM**), **`5Dom PPL = 9.527`**, **`CrossGPU_Diff = 0.00e+00`**, **`reload_diff = 0.0`**, **`NaN = 0`**, **`RMS = [0.37, 1.02, 4.45]`**. Resumed full `500M` run (`7,000 → 15,260`) on V3b; archived all 23 retired V1–V13 & early V14 scripts into `archive/`.
  - **FINAL `500M`-Token Standalone Completion (`Step 15,260 / 15,260`, [v14_full_standalone_500m_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_full_standalone_500m_audit.json), [v14_full_standalone_500m_eval.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_full_standalone_500m_eval.json)) `[100% COMPLETE — ZERO TEACHER]`:**
    - **Throughput & Integrity:** **`24,537 tok/s`** steady (`24,159 tok/s` overall across `7,000 → 15,260`, **`+83%` over V1**), **`8.89 GiB` VRAM/GPU**, **`CrossGPU_Diff = 0.00e+00`**, **`reload_diff = 0.0`**, **`NaN = 0 / Inf = 0`**, **`RMS = [0.33, 0.77, 3.81]`**, **`SVD_gu = 40.6%`**, **`Disk = 169.63 MB`**.
    - **Final 5-Domain Val PPL (`0.21` epochs of `2.41B` corpus):** **`7.617`** (**`opencode = 2.286`**, **`openmath = 2.761`** — beating dense `SmolLM2-360M` on both Code & Math from scratch!, `smoltalk = 5.763`, `cosmopedia = 19.165`, `fineweb = 36.773`).
    - **Standalone Vector-First HIP-Graph Inference:** **`64.0 tok/s` (`B=1`) at ONLY `0.839 GiB` total standalone VRAM**.
    - **Honest Real-Output Check:** In native `<|im_start|>` chat format, already generates typed Python + Google docstrings (`def is_palindrome(s: str) -> bool:`) and identifies the right algebra strategy on `3x + 5 = 20` (`"The constant term is 5... Subtract"`), while world-knowledge factual explanations (`sky is blue`) still loop/repeat and need continuation (`500M → 1B–2.4B` tokens via `--resume_opt`).
  - **Assistant-Only Masked ChatML SFT ([sft_v14_chat.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/sft_v14_chat.py), [v14_chat_sft_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_chat_sft_audit.json), [v14_chat_sft_vs_smollm2_10chat_duel.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_chat_sft_vs_smollm2_10chat_duel.json)) `[COMPLETE]`:**
    - Curated `24,000` clean everyday conversations (`12k` SmolTalk + `6k` OpenHermes 2.5 + `6k` Tulu3; code dumps & false refusals filtered out) formatted with standard `<|im_start|>system/user/assistant ... <|im_end|>` tags and assistant-only loss masking (including `<|im_end|>` stop tokens).
    - Ran `750` Dual-GPU V3b steps (`26,060 tok/s`, `8.70 GiB` VRAM/GPU, `NaN = 0`): **Chat-Val PPL dropped monotonically `8.347 → 8.088 → 7.927 → 7.828 → 7.745 → 7.723`**.
    - Added built-in `V14HipGraphGenerator.chat()` + `stop_token_ids` stopping in [odm_v14_standalone.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_v14_standalone.py): eliminated the false refusal on Prompt #7 (polite 28-token sick-day note with clean `<|im_end|>` stop) and stopped naturally on 4/10 everyday chat prompts (`28–107` tokens).
  - **Zero-Copy Pure-`BF16` Inference & Auto-Switching `B=1..1,024` Max-Concurrency Benchmark ([bench_v14_vs_hfsmol_inference.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_v14_vs_hfsmol_inference.py), [v14_vs_hfsmol_inference_bench.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_vs_hfsmol_inference_bench.json)) `[HUGE ARCHITECTURE PROOF]`:**
    - Removed duplicate `_bases_bf` / `emb_bf` inference copies (`inference_bf16=True` + zero-copy `.view()`), cutting `B=1` peak VRAM **`0.844 → 0.484 GiB` (`-42.7%`)**.
    - Caught high-batch HIP-Graph pool + `6×`-FLOP `vector_first` VRAM bloat at `B=512..1024`; implemented **two-regime auto-switching decode** (`B <= 32` → `vector_first` HIP Graph [`0.0 MB` dense layers]; `B >= 64` → `layer_by_layer` 1-layer-at-a-time on-demand build [`19.7 MB` temp, dropped immediately, zero graph pool]).
    - **Concurrent 2-GPU Result (GPU 0: HF `SmolLM2-360M-Instruct` `724 MB` vs GPU 1: V14 Standalone `169.6 MB`, `128` new tokens):**
      - **`B = 1` (Single Chat):** **V14 WINS BOTH speed (`72.2` vs `53.1 tok/s`, `+36%`) AND VRAM (`0.484` vs `0.769 GiB`, `-37%`)!**
      - **`B = 64 → 1,024`:** V14 `B=512` jumped `3.30×` (`1,633 → 5,389 tok/s`, `-684 MB` VRAM) and **`B = 1,024` hit `9,210.2 tok/s` at `7.821 GiB`** — **LESS VRAM than HF `SmolLM2-360M` (`8.019 GiB`) at EVERY batch size from `B = 1` to `B = 1,024`!**
      - **`B = 2,048` Apples-to-Apples Single-GPU Ceiling Test (GPU 0, `14.5 GiB` cap, `BF16` KV):** With `512`-user chunked prefill + static KV cache, **V14 PASSED `B = 2,048` at `13,715.0 tok/s` (`149.33 ms/step`) and `13.653 GiB` VRAM** (zero WDDM RAM paging), while **HF `SmolLM2-360M-Instruct` (`724 MB`) OOM'd at `14.25 GiB` BOTH with `model.generate()` AND with the exact same `512`-user chunked prefill + static KV cache** — proving the `554 MB` weight savings physically unlocks a higher concurrency tier on 16 GB hardware!
      - **`B = 2,048 → 3,584` 8-Bit (`FP8 E4M3`) KV-Cache Max-Concurrency Sweep ([bench_v14_vs_hfsmol_kv8.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/bench_v14_vs_hfsmol_kv8.py), [v14_vs_hfsmol_kv8_bench.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_vs_hfsmol_kv8_bench.json)):** Switched KV cache to **8-bit `FP8 E4M3`** (`3.125 MB/user` @ `seq_len=160`, `2×` smaller KV) on **both** models (weights still 100% pure `BF16`) under GPU 0's `13.6 GiB` WDDM-safe cap:
        - **V14 Standalone (`169.6 MB`):** `B=2,048` → `10,631.7 tok/s` (`7.403 GiB`) | **`B=3,072` → `12,006.6 tok/s` (`10.775 GiB`)** | **`B=3,584` → `9,512.4 tok/s` (`12.460 GiB`)** | `B=4,096` > `13.6 GiB` cap.
        - **HF `SmolLM2-360M` (`724 MB`):** **`B=2,048` → `16,817.5 tok/s` (`7.718 GiB`)** | `B=3,072` → `16,807.0 tok/s` (`11.018 GiB`) | `B=3,584` → `16,782.0 tok/s` (`12.705 GiB`) | `B=4,096` OOM (`13.263 GiB + 384 MiB`).
        - **Takeaway:** V14 hits **`81.6%`** of dense peak throughput (`13,715` vs `16,818 tok/s`) while using **LESS VRAM than HF `SmolLM2-360M` at EVERY single batch size from `B = 1` through `B = 3,584`** and never holding more than **1 layer (`19.7 MB`)** in VRAM!
  - **Native RDNA4 (`gfx1201`) Fused HIP C++ Unpack Kernel via Bundled `hiprtc0715.dll` ([hip_v14_fused_unpack.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/hip_v14_fused_unpack.py), [v14_fused_hip_4mode_bench.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/v14_fused_hip_4mode_bench.json)) `[HISTORIC BREAKTHROUGH — BEATS DENSE SMOLLM2 ON BOTH SPEED (+20.7%) AND VRAM (-781 MB) AT B=1,024!]`:**
    - Discovered PyTorch Windows ROCm bundles `hiprtc0715.dll` + `amdhip64_7.dll` inside `_rocm_sdk_core\bin`, enabling runtime HIP C++ kernel compilation directly from Python via `ctypes` with **zero Visual Studio / zero Triton** + on-disk `.hsaco` caching (`~2 ms` reload).
    - Fused the entire V14 equation (`3-Base Mix + Roll + 8×8 Monarch A/B/C/D + Folded r=16 SVD`) into **1 single GPU kernel per matrix** (`cos = 0.999992`, `0.000000` parity between 1-layer and 2-layer prefetch), slashing unpack time **`6.8×`**: **`2,208 µs → 330 µs/layer`** (**`70.79 ms → 10.40 ms`** for all 32 layers!).
    - **4-Mode Fused HIP Benchmark (`13.6 GiB` cap, GPU 0):**
      - **`1-Layer Fused HIP + BF16 KV` (WINNER):** **`B=64` → `3,641.6 tok/s`** (`0.740 GiB`, beats dense HF `3,353 tok/s` & `1.215 GiB`!) | `B=256` → `11,182.4 tok/s` (`2.155 GiB`) | **`B=512` → `15,948.4 tok/s`** (`4.036 GiB`, beats dense HF `15,475 tok/s`!) | **`B=1,024` → `20,089.3 tok/s` (`50.97 ms`, `7.238 GiB` — `+20.7%` FASTER & `-781 MB` LESS VRAM than dense HF `SmolLM2-360M`'s `16,640.4 tok/s` & `8.019 GiB`!!)**.
      - **`1-Layer Fused HIP + 8-Bit FP8 KV`:** `B=2,048` → `15,287.4 tok/s` (`7.422 GiB`) | **`B=3,072` → `15,693.1 tok/s`** (`10.794 GiB`, `93.4%` of dense peak!) | `B=3,584` → `15,384.9 tok/s` (`12.480 GiB`).
      - **`2-Layer Async Prefetch (prefetch_next_layer=True)`:** Exact `0.000000` parity, `+19 MiB` VRAM, slightly slower than 1-layer fused (`19,361` vs `20,089 tok/s` at `B=1024`) because `330 µs/layer` fused unpack is now faster than cross-stream WDDM event overhead! Kept as optional flag (`False` default).
