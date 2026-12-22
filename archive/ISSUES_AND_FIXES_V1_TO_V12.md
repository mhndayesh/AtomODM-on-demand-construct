# Complete Catalogue of Issues, Bugs, Bottlenecks, Crashes & Fixes (V1 → V13)

> **Master Engineering Ledger — On-Demand Construct Model (ODM) / Multi-Book Monarch Project**
> Swept version-by-version across 13 dedicated audits covering every source file, archived pilot script, JSON telemetry log, and numerical invariant from **V1 (`ToyRLAN`)** through **V13 (`google/gemma-4-E2B-it` 100% GPU-Resident Zero-Cache NVIDIA A100/G4 Stack — Full `144.18M`-Token Run Completed)**.

---

## Table of Contents
1. [V1 — Pure Physics RLAN & Looped/Symplectic Transformers (Branches 1 & 2)](#v1--pure-physics-rlan--loopedsymplectic-transformers-branches-1--2)
2. [V2 — Frozen Post-Hoc Reconstruction vs. Native Monarch Equations & INT4 Capacity Wall (Branches 3, 4 & 5)](#v2--frozen-post-hoc-reconstruction-vs-native-monarch-equations--int4-capacity-wall-branches-3-4--5)
3. [V3 — Initial Qwen3-0.6B Monarch Distillation, Turbo v2 WDDM Crash & Safe Rolling Ping-Pong Arena (Branches 6.1–6.7)](#v3--initial-qwen3-06b-monarch-distillation-turbo-v2-wddm-crash--safe-rolling-ping-pong-arena-branches-6167)
4. [V4 — 3-Tier 40 GB RAM-Capped Pipeline & Bidirectional Analytic Arena Backward (Branch 6.8)](#v4--3-tier-40-gb-ram-capped-pipeline--bidirectional-analytic-arena-backward-branch-68)
5. [V5 — Detached 840 MB 28-Layer Forward→Backward Cache (Branch 6.9)](#v5--detached-840-mb-28-layer-forwardbackward-cache-branch-69)
6. [V6 — Book-Boundary Backward-Synced Async Worker Stream Engine (Branch 6.10)](#v6--book-boundary-backward-synced-async-worker-stream-engine-branch-610)
7. [V7 — Fused QKV/GateUp Slabs, Dual-GPU Zero-P2P Shared-RAM Exact-DDP & BF16 Master-Weight Truncation Fix (Branches 6.11–7.1)](#v7--fused-qkvgateup-slabs-dual-gpu-zero-p2p-shared-ram-exact-ddp--bf16-master-weight-truncation-fix-branches-61171)
8. [V8A — SOTA 4-Source Curriculum, LoLCATs Teacher-Forcing Starvation, 7-Bug Deep Audit Sweep & Reverse-JSD Mode-Collapse (Branches 8.1–8.4)](#v8a--sota-4-source-curriculum-lolcats-teacher-forcing-starvation-7-bug-deep-audit-sweep--reverse-jsd-mode-collapse-branches-8184)
9. [V8B — 92.2×–94.5× ROCm HIP-Graph Concurrent Generator, Fused C++ RMSNorm & 12,000-Step 8-Source Production Run (Branches 8.5–8.6)](#v8b--922x945x-rocm-hip-graph-concurrent-generator-fused-c-rmsnorm--12000-step-8-source-production-run-branches-8586)
10. [V9 & V9.1 — Group-64 INT4 Master-Book QAT, Asymmetric K_attn=2 Ablation & Collision-Immune DeepSeek/PLE System-RAM Engram (Branches 9.1–9.3)](#v9--v91--group-64-int4-master-book-qat-asymmetric-k_attn2-ablation--collision-immune-deepseekple-system-ram-engram-branches-9193)
11. [V10 — Scaling 20× to Gemma-4-12B Local Dual-GPU Whole-Layer Split, Wave-1F1B, Post-Eval WDDM Paging Fix & 96 ROCm HIP Graphs (Branch 11)](#v10--scaling-20x-to-gemma-4-12b-local-dual-gpu-whole-layer-split-wave-1f1b-post-eval-wddm-paging-fix--96-rocm-hip-graphs-branch-11)
12. [V11 — NVIDIA Colab (G4 96GB / A100 / L4) Standalone Port, Scaled Student Presets, GPU Optimizers & Hard 45 GiB Host RAM Cap](#v11--nvidia-colab-g4-96gb--a100--l4-standalone-port-scaled-student-presets-gpu-optimizers--hard-45-gib-host-ram-cap)
13. [V12 — Gemma-4-E2B Surgery, KV-Sharing L13/L14 Protection, Built-In Context-PLE, Per-Channel RDNA4 FP8 Teacher & Dual-GPU Rolling-3Slot Max-Concurrency Stack](#v12--gemma-4-e2b-surgery-kv-sharing-l13l14-protection-built-in-context-ple-per-channel-rdna4-fp8-teacher--dual-gpu-rolling-3slot-max-concurrency-stack)
14. [V13 — 100% GPU-Resident Zero-Cache NVIDIA A100/G4 Stack, Zero-Sync Fused-Lens GPU Muon, Pure-BF16 Top-64 KL, Multi-Kernel Colab Keepalive & Full 144.2M-Token Convergence](#v13--100-gpu-resident-zero-cache-nvidia-a100g4-stack-zero-sync-fused-lens-gpu-muon-pure-bf16-top-64-kl-multi-kernel-colab-keepalive--full-1442m-token-convergence)

---

## V1 — Pure Physics RLAN & Looped/Symplectic Transformers (Branches 1 & 2)

**Files Audited:** [rlan_vs_transformer.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/rlan_vs_transformer.py), [diagnose_rlan.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/diagnose_rlan.py), [rlan_ablation.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/rlan_ablation.py), [rlan_v3.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/rlan_v3.py), [rlan_v4.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/rlan_v4.py), [rlan_v5.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/rlan_v5.py), [test_symplectic_transformer.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/test_symplectic_transformer.py), [test_gated_looped.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/test_gated_looped.py).

1. **Second-Order `autograd.grad` Slowdown (`5.6×–6×` Train, `9.6×–11×` Infer):**
   - *Symptom:* `ToyRLAN` trained in `112–120s` vs `ToyTransformer`'s `20.0s` and inferred in `581–668ms` vs `60.8ms`.
   - *Root Cause:* Inside the 16-step rollout loop, `ToyRLAN.forward()` called `torch.autograd.grad(H.sum(), q, create_graph=self.training)`, differentiating through a 2nd-order graph across 16 ticks (and requiring `enable_grad()` during inference).
   - *Fix:* `CleanRLAN` replaced the MLP potential + `autograd.grad` with an analytic potential $V(q, c) = \sum \mathrm{softplus}(W_v q + W_c c + b_v)$ with closed-form gradient `F.linear(torch.sigmoid(pre), self.wv.weight.t())`, cutting training time **`112–120s → 42.8s` (`2.8×` faster)** and removing `enable_grad()` from inference.
2. **Dead `1/r` Context Gravity `V_ctx` (`1.5%` Gradient Share) & Entangled Prompt Init:**
   - *Symptom:* `diagnose_rlan.py` measured `||grad_q V_ctx|| = 0.043` vs `||grad_q V_mem|| = 2.752` (`1.5%` gradient share).
   - *Root Cause:* Because $V_{\text{ctx}} \propto 1/r$, its force decays as $1/r^2$ as particle radius grows (`||q|| ~ 19`), while `init_q/init_p` ingested the full flattened prompt `[a, b, op]`, allowing `V_mem(q)` to memorize pairs directly and leak `b` onto `UP/DOWN/STEP2`.
   - *Fix:* Replaced `1/r` gravity with scale-invariant additive conditioning (`CleanRLAN`), then op-only initialization + bounded `tanh` relevance (`RLANv3`), per-position gating `op_pos_gate` (`RLANv4`), and content-free positional keys driven by a unit-norm skew-symmetric phase clock `phi` (`RLANv5`).
3. **Complete Collapse on Alternating Copy (`ALT = 0.0%`, `18/18` Short Outputs):**
   - *Root Cause:* Weak pre-tick reset penalty (`tick-1` weighted `4.0`, zero penalty at `tick-2`) failed to pull `s[a], s[b] < 0` between repeated emissions `[a, b, a, b]`, and purely damped conservative dynamics lacked rotational/recoil terms.
   - *Fix:* Added skew-symmetric gyroscopic coupling `J_skew = J_raw - J_raw.t()` (`p^T J p == 0`), raised pre-tick reset weights (`tick-1: 4.0 → 16.0`, `tick-2: 6.0`), and added elastic wall recoil + learned phase kick (`RLANv3`), lifting `ALT` `0.0% → 11.1% → 16.7%`.
4. **Oversized `V_confine` & `tanh` Force Saturation:**
   - *Root Cause:* `0.05 * ||q||^2` + hard `-5.0 * tanh(grad_q / 5.0)` saturated large forces.
   - *Fix:* Removed both in `CleanRLAN` and `v3–v5`.
5. **Fixed Emit Ticks & Fragile Momentum Halting:**
   - *Root Cause:* Hardcoded `emit_ticks = [3, 7, 11, 15]` and fragile `p.norm() < 0.08` early exit. Fixed to deterministic 16-tick rollouts in `CleanRLAN`–`v5`.
6. **Zero-Hysteresis Wall Chatter (`21/80` Outputs `> 4` Tokens in `CleanRLAN`):**
   - *Root Cause:* Naive zero-crossing `(s_prev <= 0) & (s_next > 0)` chattered repeatedly across `s = 0` under gyroscopic oscillation.
   - *Fix:* Added a **Schmitt-trigger hysteresis latch** (`h_fire` / `-h_arm` re-arming deadband in `RLANv3/v4/v5`) + squared-hinge intrusion suppression (`RLANv4`).
7. **Dropped Metric-Gradient Term & Unused `ln_p` (`CleanRLAN`–`v5`):**
   - *Detail:* Analytic step omitted `-0.5 * grad_q(g_inv * p^2)` curvature force; `RLANv5` instantiated an unused `self.ln_p = nn.LayerNorm(d)`.
8. **Fundamental Open-Loop Superposition Wall (`ALT` Capped at `16.7%` → Branch 1 `[DEAD]`):**
   - *Root Cause:* Continuous particle state `(q, p)` superposes `a + b` inside nonlinear `V_mem(q)`, `tanh` context sums linearly without winner-take-all slot isolation, and flat Poincaré walls cannot match Softmax + Cross-Entropy on discrete symbol copying.
   - *Pivot:* Moved to Branch 2 (restoring Causal Softmax Attention + CE).
9. **`SympLooped` Pointer-Chasing Collapse (`25.2%` ID vs `LoopedTF 54.2%`):**
   - *Root Cause:* Symmetric conservative FFN (`F.linear(sigmoid(wv(q)), wv.weight.t())`) lacked asymmetric read→write expressivity, and unconditional 2nd-order momentum smeared sharp discrete pointer overwrites (`cur = perm[cur]`).
10. **`GatedSympTF` Recurrent Overfitting (`28.5%` ID vs `LoopedTF 43.8%` → `[DEAD]`):**
    - *Root Cause:* Extra recurrent momentum state `p` + gating parameters (`74.3K` vs `61.7K`) overfit more than 1st-order `LoopedTF`, plus RNG stream-shift sensitivity across multi-model benchmark scripts.
11. **Vanilla `LoopedTF` Factual/Knowledge Density Ceiling (`W_l = W_base`):**
    - *Root Cause:* Strict weight tying across all ticks scales reasoning depth (`54.2%` vs `41.0%` 2L TF at half params) but caps distinct parameter storage at $O(d^2)$ instead of $O(N d^2)$.
    - *Pivot:* Motivated **distinct per-layer on-demand weight reconstruction** $W_n = f(L_0, n)$ in V2!

---

## V2 — Frozen Post-Hoc Reconstruction vs. Native Monarch Equations & INT4 Capacity Wall (Branches 3, 4 & 5)

**Files Audited:** [test_layer_reconstructor.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/test_layer_reconstructor.py), [bench_native_equations.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/bench_native_equations.py), [bench_ood_and_quant.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/bench_ood_and_quant.py), [stress_test_monarch.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/stress_test_monarch.py), [bench_capacity_wall.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/bench_capacity_wall.py), [bench_overhead.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/bench_overhead.py), [bench_monarch_quant_fix.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/bench_monarch_quant_fix.py).

1. **Post-Hoc Frozen-Layer Monarch Reconstruction Collapse (Branch 3.1 `[DEAD]`):**
   - *Symptom:* Fitting Monarch onto a frozen 6L Transformer (`48.6%` ID) dropped ID accuracy to `24.8%` (MSE, `b=4`, `2.96×`) / `39.2%` (+Distill), and `18.0%` with fixed-seed `L0`.
   - *Root Cause:* Independently trained dense layers have high cross-layer entropy with no shared basis structure.
   - *Fix:* Abandoned post-hoc fitting on frozen models in favor of **native/distilled equation training** (`Pipeline B`).
2. **Pipeline A (`Dense → INT4 → Fit Monarch + Grid Snap`) Collapse (`24.95%` Exact Snap Match, Branch 3.2 `[DEAD]`):**
   - *Root Cause:* `75.05%` of reconstructed weights missed the ±0.5 scale INT4 grid cells (`ID: 22.5% → 16.7%`). *(Also caught a `PAPER_DRAFT.md` wording inversion where `24.95%` match rate was referred to as snap error.)*
   - *Fix:* Reversed order to **Pipeline B (`Train Inside Monarch Equation First → Quantize Equation Params to INT4 Second`)** → zero accuracy drop (`19.6% → 20.2%` ID, `16.4% → 16.8%` OOD6 at `20.4×` compression!).
3. **Lossless Entropy Coding (`DFloat11`-Style) Shannon Ceiling (`~1.4–1.5×`):**
   - *Root Cause:* Bit-exact lossless coding on high-entropy BF16 mantissas/exponents cannot reach `10×–30×` compression.
4. **Slow `BasisBank` `einsum` (`4.1×` Slower) & Minor `Kronecker` INT4 OOD6 Dip:**
   - *Fix:* Standardized on **Multi-Book Rolled Monarch** ($W_l = A_l L_{b(l)} B_l^\top + C_l \mathrm{roll}(L_{b(l)}) D_l^\top$), which outperformed both in compression and OOD generalization.
5. **Loose `b=8` Memorization & `b=4 + Rank4` Regularization Breakdown on Toy Algorithmic Trace (Branch 4.3):**
   - *Symptom:* On mod-16 autoregressive execution, `Monarch b=8` (`40.4%` INT4) and `Monarch b=4 + Rank4` (`43.5%` INT4) memorized shallowly like Dense (`49.3%`), whereas pure `Monarch b=4` (`28.4×` smaller) jumped to **`76.7%` FP32 / `73.9%` INT4 ID (`50.1%` OOD6)** by forcing cross-layer circuit sharing.
6. **Identity-Diagonal `1.0` Outlier Bug — Complete INT4 Lens Erasure (`0.0%` Fact Recall in Branch 5.1!):**
   - *Symptom:* On `917.5 Kbits` pure random fact recall, `1-Book Monarch` (`1.22 bits/param`) collapsed from **`99.98%` Tok / `99.81%` Fact (FP32) → `15.9%` Tok / `0.0%` Fact (PTQ INT4)**!
   - *Root Cause:* Storing `A_n = I + Δ` as a single matrix placed `1.0` on the diagonal vs `~0.08` learned off-diagonals; symmetric INT4 (`scale = 1.0 / 7 = 0.143`) rounded every off-diagonal `< 0.0715` to **exact `0.0`**, erasing the lenses back to `I`!
   - *Fix:* **`BlockDiagResidual` (`A_l = I + Δ_A`, `B_l = I + Δ_B`)**: froze `I` outside quantization and quantized **only `Δ`**, immediately recovering `+30.6%` token accuracy on `K=3` even before mixed precision.
7. **Triple Multiplicative INT4 Noise & Shared-Book `12×` Error Amplification (`PTQ_B4_L8` Fail vs `PTQ_B8_L4` & `QAT_INT4_ALL` Win):**
   - *Root Cause:* Quantizing `A`, `L0`, `B` all to naive PTQ INT4 multiplies errors $(A+\varepsilon_1)(L_0+\varepsilon_2)(B+\varepsilon_3)$, and 4-bit noise on shared Master Book `L0` echoes across every layer sharing `L0` (`PTQ_B4_L8` failed).
   - *Fix:*
     - **Zero-Retrain PTQ (`PTQ_B8_L4`):** Keep shared Master Books in `INT8` and `Δ`-Lenses in `INT4` → `K=1` (`17.36×`) hit **`98.87%` Tok / `91.35%` Fact** (beating Dense INT4 `82.82%` at `4.3×` smaller VRAM!), and `K=3` (`7.10×`) hit **`100.00% / 100.00%`**!
     - **Pure 4-Bit Everything (`QAT_INT4_ALL`):** Straight-Through Estimator QAT adapted weights to 4-bit multiplicative rounding (`K=3`, `12.76×`: **`99.79%` Tok / `98.32%` Fact**; later upgraded to Group-64 INT4 QAT in V9!).
8. **Eager PyTorch Zero-Materialization Kernel-Launch Overhead (`5.67×` Slower Train, Branch 5.2):**
   - *Root Cause:* Transforming `B*L = 8,192` activation rows through tiny `bmm`/permute kernels twice per layer was `5.67×` slower than Dense (`284.2 ms` vs `50.2 ms`), proving **on-demand weight construction `W_l` into a reusable arena + dense GEMM** (`2.49×` eager, later `~1.0×` with HIP Graphs!) is strictly faster for batched LLM training/prefill.

---

## V3 — Initial Qwen3-0.6B Monarch Distillation, Turbo v2 WDDM Crash & Safe Rolling Ping-Pong Arena (Branches 6.1–6.7)

**Files Audited:** [distill_qwen3_monarch.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/distill_qwen3_monarch.py), [bench_qwen3_fast_distill.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/bench_qwen3_fast_distill.py), [pilot_qwen3_distill.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_qwen3_distill.py), [pilot_qwen3_v2_turbo.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_qwen3_v2_turbo.py), [pilot_qwen3_v3_safe.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_qwen3_v3_safe.py), [rolling_monarch_qwen3.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/rolling_monarch_qwen3.py), [rolling_arena_qwen3.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/rolling_arena_qwen3.py), [pilot_clean_fullctx.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_clean_fullctx.py).

1. **Unoptimized Eager Baseline (`918 tok/s` @ `8.07 GiB` VRAM) & Full-`151,936`-Vocab KL Explosion (Branch 6.1):**
   - *Root Cause:* Full `[B, L, 151936]` softmax/KL + `output_hidden_states=True` (29 hidden tensors) + 28 per-layer `books[k].to(dtype)` & `torch.roll` allocations + `copy.deepcopy(teacher)` memory duplication.
   - *Fix (Branch 6.2):* **Top-64 Sparse KL** (`2,374×` narrower than full vocab) + 4 strategic layer hooks `[6, 13, 20, 27]` + contiguous 4D lens tensors → **`3,090 tok/s` (`3.4×` faster)**.
2. **3D `F.kl_div(..., reduction="batchmean")` `256×` Loss-Inflation Bug (Branch 6.2 → 6.3):**
   - *Root Cause:* PyTorch's `batchmean` on a 3D `[B, L, 64]` tensor divides only by `B` instead of `B * L`, inflating KL gradients `256×` (`L=256`).
   - *Fix:* Switched to `reduction="sum" * (T * T) / (B * L)`.
3. **Low Frozen `Qwen3-0.6B` Cross-Layer Weight Cosine (`0.149`) & Orthogonal Mean-Book Init:**
   - *Root Cause:* Pretrained Qwen3 layers were never constrained to share Master Books; simple weight-MSE warm-start plateaued at `0.149` cosine.
   - *Fix:* Added **Top-256 `eigh` Activation-Covariance Weighted Stage-1B Warm-Start** (`32.3M → 977K` PPL in `35s`) as a fast initializer while letting **Stage-2 real-text KL + hidden-state distillation** drive cross-layer alignment.
4. **Single-Core Python Tokenization (`531K tok/s`) & Dynamic `.pin_memory()` `hipHostRegister` Churn:**
   - *Fix:* Multi-core Rust batch tokenization (`531K → 3.14M tok/s`, `5.9×` faster) + pre-allocated static pinned ring slots (`0` runtime `hipHostRegister` calls).
5. **Dual-GPU WDDM Kernel-Launch Contention (`~1,600` Tiny `8×8` `bmm`s Doubling Latency `662 → 1,298 ms`, Branch 6.3):**
   - *Root Cause:* Phase telemetry proved CPU/H2D wait was `0.013 ms`, while 1,600 tiny per-layer `bmm` launches under-filled the 64 RX 9070 XT CUs and contended on Windows WDDM's submission queue (`1,578 tok/s`, `12.34 GiB`).
6. **CRITICAL — `Turbo v2` Hard PC Crash Past Windows WDDM `~13.8 GiB` Physical Eviction Cliff (Branch 6.4 `[DEAD]`):**
   - *Symptom:* Hard PC crash/shutdown at Step 4 (`c10_hip.dll!FreeCudaMemoryCallbacksRegistry` / `empty_strided_cuda` while GPU 1 choked at `Bwd = 1,990 ms`).
   - *Root Cause:* Materializing all 28 layers *with autograd graph* (`+3.4 GiB`) + `B=16` `151,936`-vocab Teacher mega-burst logits (`+2.7 GiB`) + `mem_frac = 0.82 / 0.80` pushed both 16 GB GPUs past Windows WDDM's `~13.8 GiB` eviction cliff simultaneously.
   - *Permanent Safety Rule Established:* Strict WDDM VRAM allocator caps (`<= 13.4 GiB` GPU 0, `<= 13.0 GiB` Display GPU 1; `< 9.5 GiB` on Qwen3), zero autograd graph retained across full-model weight materialization, and single-GPU VRAM verification before every dual-GPU launch.
7. **Standard `gradient_checkpointing` Throughput Cliff (`1,031 tok/s`, `1.86×` Slowdown in Branch 6.5) & Prototype `record_stream` / `deepcopy(Event)` Bugs:**
   - *Fix (Branch 6.6 — `rolling_arena_qwen3.py`):* **Fixed-Reserved `72.0 MB` 2-Slot In-Place Ping-Pong Rolling Arena** (`torch.bmm(..., out=...)`, **`0 bytes` dynamic allocation!**) unpacking Layer `l+1` on `recon_stream` concurrently with Layer `l` on `compute_stream` (`slot_ready_events` / `slot_free_events`), plus forcing `hidden_states.requires_grad_(True)` at `l=0` (frozen embeddings) and CPU `state_dict` swap instead of `deepcopy` → **`4.80 GiB` VRAM** (`-7.54 GiB`!) at **`2,484 tok/s`** (`2.4×` faster than standard `grad_ckpt`, `QueueWait = 2.1 µs`), scaled to `L = 2,048` full-context `WikiText-103` in Branch 6.7 (`2,374 tok/s`, `5.07 GiB` train VRAM).

---

## V4 — 3-Tier 40 GB RAM-Capped Pipeline & Bidirectional Analytic Arena Backward (Branch 6.8)

**Files Audited:** [pilot_v4_3tier_analytic.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_v4_3tier_analytic.py), [pilot_v4_gpu0_v4_3tier.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_v4_gpu0_v4_3tier.json).

1. **Continuous Streaming Disk/Tokenizer CPU Overhead:**
   - *Fix:* **`ThreeTierCappedDataSystem` (`<= 40.0 GB` RAM Cap)**: Tier 1 caches `60,000 × 2,048 = 122.9M` tokens into a **`468.75 MB` `int32` RAM slab** (halving PCIe size vs `int64`) and puts all 6 disk workers permanently to sleep (**`0%` CPU**); Tier 2 stages into 2 static pinned `int32` slots; Tier 3 DMAs into 2 GPU slots on `h2d_stream` (`QueueWait = 0.0030 ms`).
2. **Autograd Graph Overhead Inside Checkpointed Monarch Recompute (`StudentBwd = 1,213.6 ms`):**
   - *Fix:* **Custom Analytic `MonarchArenaLinearFn` + `BidirectionalFixedArena` (`90.0 MB` fixed)**:
     - Forward prefetches `l + 1` on `recon_stream` under `@torch.no_grad()` (`0` autograd graph for reconstruction).
     - Backward prefetches **`l - 1`** on `recon_stream`, reuses `W` in `slots[l % 2]`, computes closed-form analytic gradients `(dX, dBook, dA, dB, dC, dD)` in-place (`0.999995–1.000000` cosine vs PyTorch autograd), and releases `l % 2` via an `h_view = h_in.view_as(h_in)` backward hook.
3. **Full-Batch `[2, 2048, 151936]` `lm_head` Logit Spike (`+1.24 GiB`):**
   - *Fix:* Sliced `lm_head` **1 sequence at a time** (`1.24 → 0.62 GiB`), unlocking `micro_B=2, grad_accum=1` (`4,096 tok/step` in 1 pass) at **`6.12 GiB` Peak VRAM** and boosting speed **`+36.5%` (`2,374 → 3,240 tok/s`)** while cutting 5-min PPL `2.73×` (`10,134 → 3,707`).

---

## V5 — Detached 840 MB 28-Layer Forward→Backward Cache (Branch 6.9)

**Files Audited:** [pilot_v5_cached28_analytic.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_v5_cached28_analytic.py), [pilot_v5_gpu0_v5_cached28.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_v5_gpu0_v5_cached28.json).

1. **Double Per-Step Layer Reconstruction (`StudentFwd = 285.7 ms`):**
   - *Fix:* **`Cached28FixedArena` (`840.0 MB` detached `@torch.no_grad()` 28-layer BF16 cache + `336 MB` batched scratch)**: builds all 28 layers **once per step** in `28` batched `bmm`s (`Build28 = 82.9 ms`, zero autograd graph so no `Turbo v2` crash!), cutting `StudentFwd` nearly in half (**`285.7 → 152.0 ms`**) and lifting speed to **`3,361 tok/s`** at `6.99 GiB` train VRAM.
2. **Exposed Next Bottleneck (`StudentBwd = 943.7 ms` = `77.4%` of Step):**
   - *Root Cause:* `1,960` per-layer analytic `bmm` calls (`~490 ms`) + `196` `layer_to_book[l].item()` host-device syncs + synchronous `82.9 ms` `Build28` were all serialized on `compute_stream`.

---

## V6 — Book-Boundary Backward-Synced Async Worker Stream Engine (Branch 6.10)

**Files Audited:** [pilot_v6_booksync_async.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_v6_booksync_async.py), [pilot_v6_gpu0_v6_booksync.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_v6_gpu0_v6_booksync.json).

1. **Serial `Build28` (`82.9 ms`) + Per-Layer Backward `bmm` Stall (`~490 ms`):**
   - *Fix:* **`BookSyncedAsyncEngine` (`worker_stream` synced to `K=4` Book boundaries `Layers 21, 14, 7, 0`)**:
     - `compute_stream` runs **only 2 dense WMMA GEMMs** per projection (`dX` and `G_l = dY^T @ X` into ping-pong `group_G[k % 2]`).
     - The instant Backward exits the bottom layer of Book Group `k`, `worker_stream` asynchronously runs: (a) **batched 7-layer analytic `(dBook_k, dA, dB, dC, dD)`** (`0.999988–0.999995` cosine), (b) early `gslot_free_ev[slot]` release, (c) per-group `0.5` norm clip + FP32 Adam update, and (d) **in-place pre-construction of next step's 7 layers**!
   - *Stream Race Hazards Solved:* 3-way event protocol (`group_recon_ready_ev[k]` RAW guard, `group_bwd_done_ev[k]` RAW/WAW guard, `gslot_free_ev[k % 2]` WAR guard) + explicit `hidden_states.requires_grad_(True)` at `l=0` so Group 0's backward hook always fires.
   - *Result:* **`Build28 = 0.0 ms` (100% hidden!)**, `StudentBwd` cut from `943.7 → 621.7 ms`, throughput jumped **`+30.7%` (`3,361 → 4,393 tok/s`)** at `7.38 GiB` VRAM!
2. **Remaining V6 Quirks Identified for V7:** Python-looped per-tensor Adam (`~175` launches/group, no decoupled weight decay), unfused 7-projection layer GEMMs (`784`/step), and per-step `.item()` loss syncs.

---

## V7 — Fused QKV/GateUp Slabs, Dual-GPU Zero-P2P Shared-RAM Exact-DDP & BF16 Master-Weight Truncation Fix (Branches 6.11–7.1)

**Files Audited:** [pilot_v7_fused_dual.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/pilot_v7_fused_dual.py), [distill_v7_baseline.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/distill_v7_baseline.py) + 4 JSON logs.

1. **`784` Skinny GEMMs/Step, Unbundled `k+v`/`gate+up` Projections, Python Optimizer Loops & `.item()` Stalls:**
   - *Fix (Option 1):* Merged `(q, k, v)` into `FusedQKVGemmFn` (`[4096, 1024]`) and `(gate, up)` into `FusedGateUpGemmFn` (`[6144, 1024]`) with fixed `80 MB` backward concat buffers (`784 → 448` fat GEMMs, `0` dynamic `cat`); bundled `kv` (`14×`) and `gu` (`14×`) Monarch projections; replaced 245 Python optimizer ops/group with **1 C++ `torch.optim.AdamW(fused=True)`**; restricted `.item()` to logging steps → **`4,478 tok/s` on 1 GPU (`PPL 2,959.4`)**.
2. **Windows ROCm Dual-GPU P2P / Single-Process Multi-Thread Display-Freeze Hazard:**
   - *Fix (Option 2):* Two strictly isolated single-GPU child processes (`HIP_VISIBLE_DEVICES=0` and `1`, `0` P2P) under a Win32 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` Job Object, communicating exclusively through 4 lock-free `multiprocessing.shared_memory` segments (`odm_v7_*`).
3. **CRITICAL — The `BF16` Master-Weight Truncation Bug in Local-SGD (`dual_v7_opt12`):**
   - *Symptom:* Dual-GPU `--sync_every 4` ran at `8,555 tok/s` (`2×` more tokens than 1 GPU) yet PPL stalled at **`4,155.9` vs 1-GPU's `2,959.4`**!
   - *Root Cause:* `_allreduce_group_params_shm` averaged **FP32 master weights** through a `bfloat16` shared buffer (`ULP ≈ 2.3e-4` at `~0.03` weight scale), stripping the bottom **16 mantissa bits** off every small AdamW step (`< 2.3e-4`) and destroying sub-ULP accumulation!
   - *Fix:* Switched to **Exact Every-Step DDP `BF16` Gradient All-Reduce (`--sync_mode grad`, `sync_every = 1`)** asynchronously on `_bg_thread` + `worker_stream` while keeping `p.data`, `exp_avg`, and `exp_avg_sq` **100% untouched 32-bit FP32** (`1e-5` sub-ULP probe retained `9.999989e-6`; `659.6M`-number audit `NaN=0, Inf=0, ZeroStd=0`, cross-GPU diff `2.92e-8` / `0.00e+00`) → **`8,487 tok/s` (`8,738` steady)** and slashed 5-min PPL nearly **2×** (`4,205.6 → 2,264.8` `PTQ_B8_L4`)!
4. **Full-Vocab FP32 `F.cross_entropy` `+1.16 GiB/seq` VRAM Guard Trip & Narrow `WikiText-2` Domain Hallucinations (Branch 7.1):**
   - *Fix:* Dropped `GroundTruth_CE` (`+2.32 GiB` peak) in favor of **Top-128 Sparse Teacher KL (`1.0 MB` VRAM)** + 8-layer `CosLoss + NormedMSE` (`8.22 / 8.15 GiB` flat across `1,555` steps at `8,561 tok/s`, reaching `213.8` OOD `WT-103` PPL & `67.05%` Top-5 match at `65.43 MB`), and identified `WikiText-2`'s ~600-article encyclopedia bias (*genus / British Army / Route 160*), motivating V8's multi-domain SOTA curriculum.

---

## V8A — SOTA 4-Source Curriculum, LoLCATs Teacher-Forcing Starvation, 7-Bug Deep Audit Sweep & Reverse-JSD Mode-Collapse (Branches 8.1–8.4)

**Files Audited:** [pilot_v8_sota_curriculum.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/pilot_v8_sota_curriculum.py), [smoke_audit_v8_cpu.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/smoke_audit_v8_cpu.py), [audit_final_sweep.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/local_archive/audit_final_sweep.py) + 4 JSON logs.

1. **Out-of-Top64 Blind Spot (`>94%` Unpenalized Student Hallucination Mass):**
   - *Fix:* **512-Token Chunked Fisher-Normalized Union-Support `GKD` `(Teacher Top-64 ∪ Student Top-64)`** (`0.25 MB`/chunk VRAM, `-0.87 GiB` saved) + shared frozen Teacher/Student `embed_tokens`/`lm_head` (`-608 MB`) → crushed planted out-of-Top64 hallucination mass to `0.00%` in CPU audit and cut Dual-GPU VRAM to `7.52 / 6.26 GiB`.
2. **Holding `alpha > 0` `LoLCATs` Layer-Wise Teacher-Forcing Past Warmup (`[DEAD / OVERKILL]`):**
   - *Symptom:* Single-step Teacher-forced layer cosines hit `0.91–0.97` at Step 100 (`alpha=1.0`), yet unassisted `alpha=0.0` PPL was **`556,931`**, and Phase-2 blending (`alpha * t_in + (1-alpha) * s_prev`) damped upstream gradients by `(1 - alpha)^k`, starving **`Books 0..2` to `gB = [0.02, 0.00, 0.02, 0.50]`** for 150 steps!
   - *Fix:* Full **End-to-End (`alpha = 0.0`)** training so all 4 Master Books receive balanced `[0.50, 0.50, 0.50, 0.50]` cross-layer residual-canceling gradients from peak LR.
3. **ALL 7 Subtle Bugs Caught & Patched in `audit_final_sweep.py` (Branch 8.3):**
   - **Bug 3a (Arithmetic `denom_msq` `21×` Jump):** Replaced `alpha * t_upd + (1-alpha) * t_full` (`20.9×` spike at `alpha=0.9`) with log-space geometric `(t_upd ** alpha) * (t_full ** (1-alpha))` (`12.3×` gradient preservation, `2.7×` lower Step-225 PPL).
   - **Bug 3b (1-GPU `RandomSpanPinnedStreamer` H2D Overwrite Race & Off-by-One):** Added `slot_read_events` + `32 KB` `.clone()` fence before `h2d_stream` reuse and fixed `max_start = numel - seq_len + 1`.
   - **Bug 3c (Union-`GKD` Fixed `-1e4` Duplicate Fill & Boundary `beta ∈ {0, 1}`):** Replaced `-1e4` with scale-invariant `amin - 100.0` (verified under `-50,000` logits & 100% duplicate Top-64), clamped `beta ∈ [1e-4, 1-1e-4]`, and upgraded `halluc_pct` to exact `T=1.0` full-`151,936`-vocab mass in `no_grad`.
   - **Bug 3d (`PTQ_B8_L4` `FP16` Zero-Scale Subnormal Underflow):** `1e-8 / 7 = 1.43e-9` underflowed to `0.0` in `float16`; upgraded bit-packed scales to **`bfloat16`** (`1e-38` range, `0` zero scales) and added `load_bitpacked_ptq_b8_l4_into_v7`.
   - **Bug 3e (Hardcoded `K=4, b=8` SHM Buffer Sizes):** Added dynamic `compute_v7_shm_elem_counts(n_layers, n_books, b)`.
   - **Bug 3f (Exception Leaks on Forward Hooks, Eval Flags & Win32 `JobObject`):** Wrapped hooks/modes in `try ... finally:` and added `close_job_object()` cleanup.
   - **Bug 3g (Train/Val Document Overlap Guard):** Added strict `SHA-256` document-level val-hash deduplication across all curriculum sources (`0%` leakage).
4. **High-LR Reverse-JSD Digit Mode-Collapse (`'1900000000...'` at `lr_scale = 0.693`, Branch 8.4):**
   - *Root Cause:* Switching to sharp mode-seeking Reverse-JSD (`beta = 0.20`) while LR was still `0.693×` shocked early books and collapsed greedy decode into `'1900000000...'` (`5,732` PPL vs `3,384` when delayed).
   - *Fix:* Locked the rule: **keep mode-covering Forward-KL (`w_rev <= 0.05`) throughout high-LR training (`0..75–78%`), and ramp Reverse-JSD + On-Policy rollouts ONLY in the final low-LR polish phase (`lr_scale < 0.35–0.40`)**.

---

## V8B — 92.2×–94.5× ROCm HIP-Graph Concurrent Generator, Fused C++ RMSNorm & 12,000-Step 8-Source Production Run (Branches 8.5–8.6)

**Files Audited:** [fast_monarch_gen.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/fast_monarch_gen.py), [odm_monarch_core.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_monarch_core.py), [distill_v8_full.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/distill_v8_full.py), [download_sota_data.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/download_sota_data.py), [distill_v8_full_sota8_full_12k_k4b8.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/distill_v8_full_sota8_full_12k_k4b8.json).

1. **HuggingFace `.generate()` `50.1–51.8 tok/s` Bottleneck, `Qwen3RMSNorm` FP32 Stream Bloat & Missing `triton-windows` on ROCm:**
   - *Root Cause:* ~500 WDDM Python launches/token, `DynamicCache` `torch.cat` + `repeat_kv` copies, `113` `Qwen3RMSNorm` modules upcasting residuals to FP32 (`~2,000` extra launches/step), and PyPI `triton-windows` being CUDA-only.
   - *Fix:*
     - `patch_qwen3_fused_rmsnorm` (`F.rms_norm` on all 113 norms, `0.999997` grad cosine) + native `F.scaled_dot_product_attention(..., enable_gqa=True)` → training speed jumped **`8,345 → 8,841.9 tok/s`** at `7.32–7.49 GiB` VRAM!
     - **`MonarchHipGraphGenerator` (`torch.cuda.CUDAGraph` on ROCm 10.0)**: static KV cache + static GPU RoPE/mask indexing captured into 1 HIP Graph (`64/64` exact greedy token parity, **`2,467 tok/s/GPU` @ `B=16`** for On-Policy rollouts, **`4,737–4,780 tok/s/GPU` = `9,559 tok/s` Dual-GPU @ `B=64` [`92.2×–94.5×` speedup]**!).
2. **Pure JSD Vanishing Gradient (`7,200×` Suppressed Pull When $q \ll p$) & `Top128-Only` Forward-KL Zero-Sum Blind Spot:**
   - *Root Cause:* Pure JSD has $q \log(q/m) \to 0$ on missed Teacher modes (`7,200×` weaker pull than FKL), while `Top128-only` FKL sums to zero over Teacher tokens and ignores out-of-Top128 `'000...'` spikes.
   - *Fix:* **Hybrid Union `(Teacher Top-64 ∪ Student Top-64)` Forward-KL (`w_rev = 0.04`)** in Phase 1 (`0..78%`) → **Low-LR Union Reverse-JSD (`w_rev: 0.04 → 0.25`) + `B=16` HIP-Graph On-Policy Rollouts** in Phase 2 (`78..100%`) (`3.6×` lower 200-step PPL: `15,886 → 4,416.7`).
3. **Unbounded Early Quadratic Activation MSE (`74.8` at Step 1 Hijacking Grad Clip):**
   - *Fix:* Replaced with **8-Anchor Bounded Cosine (`<= 1.0`) + Outlier-Linear Huber `F.smooth_l1_loss(beta=1.0)`** (`Step-1 act_loss: 74.8 → 3.25`).
4. **Qwen3 `<think>\n\n</think>\n\n` Chat-Template Alignment & `--resume` Fresh-SHM Step-Counter Deadlock:**
   - *Fix:* Formatted all QA/math/code turns with Qwen3's exact non-thinking `<think>\n\n</think>\n\n` prefix, and initialized `ctrl_arr[16:21] = start_step - 1` before barrier release on `--resume` (`12,000` steps / `98.30M` tokens finished at **`16.71` BF16 / `16.91` `65.43 MB` `PTQ_B8_L4` PPL [`86.91%` Top-5 match, `3.49e-10` cross-GPU diff]**!).

---

## V9 & V9.1 — Group-64 INT4 Master-Book QAT, Asymmetric K_attn=2 Ablation & Collision-Immune DeepSeek/PLE System-RAM Engram (Branches 9.1–9.3)

**Files Audited:** [odm_v9_engram_asym_qat.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_v9_engram_asym_qat.py), [odm_v9_1_deepseek_engram.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_v9_1_deepseek_engram.py), [run_v9_experiments.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/run_v9_experiments.py) + 6 JSON logs.

1. **Naive Per-Row `INT4` Master Books Degrading PPL (`16.71 → 20.20`, `+20.9%`):**
   - *Root Cause:* One scale across `1024–3072` columns lets a single channel outlier coarsen an entire shared Master-Book row across 7 layers.
   - *Fix:* **Bit-Exact Group-64 Symmetric `INT4` (`[-7..+7]` + `bfloat16` group scales, `0.00000000` float diff vs disk-packed `.pt`)** + 500-step Dual-GPU QAT (`8,201 tok/s`) → **`37.21 MB` (`22.71×` smaller than `840 MB`) at `17.32` PPL & `86.69%` Top-5** (beating `65.43 MB` `PTQ_B8_L4` on `OpenCode`, `OpenMath`, `Magpie`, and `WikiText-2` Top-5!).
2. **Asymmetric `K_attn = 2` Ablation Regression (`3,857.7 → 6,214.6` PPL, `[DEAD]`):**
   - *Root Cause:* Sharing 1 Attention Book across 14 layers dropped Stage-1B cosine `0.1823 → 0.1458` and starved early-vs-mid RoPE head specialization while saving only `1.73 MB` at INT4.
   - *Fix:* Restored **`K_attn = 4`** in V9.1 while keeping wider MLP lenses (`b_gu=16, b_down=32`) + **Folded SVD MLP `Fact-LoRA (U_l @ V_l)` (`r=16/32`)** folded via `baddbmm_` (`0` extra runtime GEMMs, cutting Step-250 PPL `6,214.6 → 3,987.4`). *(Also documented a latent `cpu_recon_queued[k+1].clear()` guard detail in V9's `asymmetric=False` branch, superseded cleanly by V9.1.)*
3. **Raw Hash-Collision Noise, Un-Canonicalized BPE Variants, `L=1` Conv1D Padding Bug & `16,384` Sparse-Row Cap in Basic V9 Engram:**
   - *Fix (V9.1 DeepSeek `Engram` + Qwen4 `PLE` System-RAM Memory, `0.0 MB` permanent VRAM, `8.50 MB` INT4 RAM):*
     1. **Surjective Tokenizer Canonicalizer** $\mathcal{P}(x_t)$ (NFKC + strip + casefold): `151,936 → 110,323` IDs (**`-27.39%` collisions**).
     2. **`8`-Head Disjoint 31-Bit Overflow-Safe Prime Hashes** (`4` Bigram + `4` Trigram sub-tables, $0.5 \times \sum$ variance reduction).
     3. **Key–Query Dot-Product Collision-Detector Gate** $\alpha_{t,m} = \sigma((\bar{q}^\top \bar{k}/\sqrt{32})\tau_m + b_m)$ slamming shut on off-topic hash collisions.
     4. **Causal Width-4 Depthwise `Conv1D` + Early Layer-2 Injection (`[2, 9, 16, 23]`)** with a **6-token rolling CPU tail window** guaranteeing exact **`L=1` decode padding invariance**, plus raising `max_sparse_rows` from `16,384` → **`262,144`**.
   - *Result (`3,000` steps):* **`44.62` BF16 PPL** (beating unquantized V8 `44.99`!) and **`46.00` disk-unpacked `INT4` PPL (`-13.6%` better than V9 across all 7 domains, `0.000` cross-GPU L1 diff)**.

---

## V10 — Scaling 20× to Gemma-4-12B Local Dual-GPU Whole-Layer Split, Wave-1F1B, Post-Eval WDDM Paging Fix & 96 ROCm HIP Graphs (Branch 11)

**Files Audited:** [gemma4_12b_data_prep.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/gemma4_12b_data_prep.py), [odm_gemma4_12b_v9_1.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_gemma4_12b_v9_1.py), [distill_gemma4_12b.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/distill_gemma4_12b.py) + 4 JSON logs.

1. **CUDA-Only `compressed-tensors`/Marlin Teacher Failure & `int32`-Shift Unpack Bloat on ROCm:**
   - *Fix:* Pure-PyTorch `uint8`/`int8` byte-split Group-32 INT4 unpacker (`23×` less transient VRAM) into a reusable `240 MB` scratch buffer, stripping vision/audio towers (`6.93 GiB` full Teacher, `37.255` WikiText-2 PPL).
2. **Unmaterialized `meta`-Device Rotary Buffers:** Re-instantiated `rotary_emb` on real GPU (`meta_left == 0`).
3. **`rocSOLVER` `+1.4 GiB` Permanent VRAM & Slow `15360×3840` SVD:** Built `gpu_wmma_svd_lowrank` (heavy matmuls on RDNA4 WMMA cores, tiny `<=48`-col QR/SVD on CPU; `-1.4 GiB` VRAM, `15×` faster).
4. **Stage-1B OOM on `15360×3840` GeGLU MLPs:** Zero-autograd analytic Stage-1B (`gpu_param_slab` storage resized to `0` temporarily, `<= 1,536` subsampled tokens → top-256 `R_l` factors, `< 1s` cached reload).
5. **Raw Prose `702×` Off-Manifold Teacher PPL & Interior `<bos>` Tokens:** Wrapped all 14 Parquet shards (`143.7M` tokens) in Gemma-4's `<|turn>user...<turn|>\n<|turn>model\n<|channel>thought\n<channel|>...<turn|>` envelope and packed `<bos>` strictly at index `0` (`0` interior `<bos>`).
6. **`262,144`-Vocab VRAM (`1.88 GiB` × 2) & `2,800 ms` Per-Chunk `lm_head` + `w_cand` Autograd Bloat (`0.94–3.75 GiB`):**
   - *Fix:* Unified `0.94 GiB` Per-Row `INT8` `FrozenInt8SharedGemma4Vocab` + 1-pass `32,768`-row tiled `fused_top64_and_lse` (`~90 ms`) + `_CandidateLogitsFn` saving only `256 KB` `c_idx` (`0` saved `w_cand`).
7. **1-GPU `12.78 / 13.33 GiB` WDDM Paging & Step-4 OOM:**
   - *Fix:* **Exact Disjoint 2-GPU Whole-Layer Split at `Layer 23 | 24`** (`GPU 0: L0..23, Books 0..1`; `GPU 1: L24..47, Books 2..3`; `0` tensor parallelism, `0` P2P, **`0.00000000` split error**, `7.57 GiB` base VRAM/GPU).
8. **Per-Layer PCIe D2H Gradient Stalls:** Kept gradients 100% on-GPU in `gpu_grad_slab` (`1.14 GiB`/GPU, `25×` faster backward) with a single `178 ms` D2H DMA at step end.
9. **`8×` Redundant Layer Construction, `4×` Redundant Backward/Unpack, `3.28s` 2-Slot Ring Stall & CPU QAT Contention (`421–2,500 ms`):**
   - *Fix:* Layer-outer **`Wave-K=2` bundling** + V7 `L23/L47` `0.00 ms` turnaround reuse + `8`-slot SHM ring + Stage-1 drain D2H overlap + **GPU Group-64 `INT4` QAT (`53 ms`, `pack_int4_g64_tensor_rocm_exact` = `0.00000000` `.pt` parity)** + C++ `AdamW(fused=True)` (`-9.6 GiB` host RAM). *(Also rejected `L=1536` [`92.4 tok/s` WDDM cliff] and `Wave-K=3` [`323.3 tok/s` serialization] via live grid tuning.)*
10. **`max_sparse_rows = 262,144` Overflow, Post-Eval `pipe.ctrl[10:26]` Reset & Dual-Slot Engram Prehook Conflict:** All patched and verified.
11. **Step-16 Post-Eval `+0.51 GiB` Display-GPU WDDM Paging Collapse (`482 → 125 tok/s`):**
    - *Root Cause:* Eval `lm_head` blocks pushed Display GPU 1 reserved VRAM `10.70 → 11.21 GiB`.
    - *Fix:* Zero-alloc `fused_top64_and_lse(k=5)` agreement check + `gc.collect(); torch.cuda.empty_cache()` after every eval → flat `9.23 / 10.21 GiB` through Step 100!
12. **`F.rms_norm` AMP `FP32` Auto-Promotion Trap (`1.14 → 0.00000000` Stage-Split Diff) & `96` ROCm HIP Graphs:**
    - *Fix:* Wrapped `F.rms_norm` in `with torch.amp.autocast("cuda", enabled=False):` and captured `48` construct/backward HIP Graphs per GPU (`2.0 MiB` pool), reaching **`568.3 tok/s` live (`~710 tok/s` steady wave)** on `12B` (`620.42 MB` INT4 Brain, `33.51×` smaller).

---

## V11 — NVIDIA Colab (G4 96GB / A100 / L4) Standalone Port, Scaled Student Presets, GPU Optimizers & Hard 45 GiB Host RAM Cap

**Files Audited:** [odm_gemma4_12b_colab_nvidia.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/odm_gemma4_12b_colab_nvidia.py), [distill_gemma4_12b_colab.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/distill_gemma4_12b_colab.py), [colab_gemma4_12b_smoke_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/colab_gemma4_12b_smoke_audit.json), [README_COLAB.md](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/README_COLAB.md).

1. **FlashAttention-2 `head_dim = 512 > 256` Crash on Global Layers:**
   - *Fix:* Kept `_attn_implementation = "sdpa"` with `is_causal=True, attn_mask=None, enable_gqa=True` when `q_len <= sw`, auto-routing the `40` `hd=256` sliding layers to **NVIDIA FlashAttention-2** and the `8` `hd=512` global layers to **Mem-Efficient Tensor-Core SDPA**, plus `TF32`, safe Linux Triton `@maybe_torch_compile`, `96` CUDA Graphs, and `cache_all_48_layers` + `preunpack_teacher_layers_bf16_` on `>= 70 GiB` GPUs (`G4 96GB`, `A100 80GB`).
2. **Weak Colab vCPU Bottleneck & Student Capacity Scaling (`compact` `620 MB` → `large` `1,270.6 MB` + SwiGLU Width-6 60-Group PLE → `xlarge` `1,979.8 MB`):**
   - *Fix:* Built 5 VRAM-aware optimizer backends (`gpu_fp32`, `gpu_fp32_mbf16` [saving `9.3–14.6 GiB` HBM with `0` PCIe], `gpu_hybrid_fp32` [3-stream `128 MiB` pinned ring], `gpu_kahan_bf16`, and chunked `cpu_fp32`), `select_vram_aware_colab_config`, and `detect_checkpoint_student_preset`.
3. **Runtime Bugs Caught & Fixed During Scaling & Audit:**
   - Dangling loop variable `eng_t` holding `2.28 GiB` in multi-backend parity test → isolated helper scope + `empty_cache()`.
   - `678 MiB` FP32 diff & `4.67 GiB` `.to(bfloat16)` full-slab temporaries → in-place `sub_().abs_()` + GPU `vector_norm(..., dtype=float32)` + `8.39M`-float chunked streaming.
   - Lingering `0.57 GiB` `norm_inj_params` `.grad` before QAT transition → `norm_opt.zero_grad(set_to_none=True)` post-step and pre-QAT.
   - **Host RAM Freeze Hazard (`~53 GB` Host RAM + `10.3 GB` non-pageable `pin_memory()` + `.clone()` checkpoint spike on `2.51B` `large` preset):** Fixed immediately by capping pinned staging at **`<= 128 MiB`**, removing `.clone()` on checkpoint save (`-10.0 to -13.5 GB` spike), and installing **`apply_host_ram_hard_cap`** (64-bit `ctypes.c_void_p` Win32 Job Object enforcing **`<= 45.0 GiB` max trainer memory on Windows** + Linux cgroup v1/v2 container RAM detection on Colab).
   - **`co_resident_teacher` Scope Bug Caught in V11 Subagent Audit:** Replaced undefined `co_resident_teacher` reference in `run_colab_auto_tune` & `run_colab_train` with `hw_info["total_vram_gib"] >= 20.0` in both workspace and `C:\projects\odc` copies.
   - **Colab CLI Discovery:** Confirmed `--gpu G4` requires standard memory shape (no `--high-mem`) and Colab enforces 1 concurrent GPU runtime per account while `[live-a100]` is active.

---

## V12 — Gemma-4-E2B Surgery, KV-Sharing L13/L14 Protection, Built-In Context-PLE, Per-Channel RDNA4 FP8 Teacher & Dual-GPU Rolling-3Slot Max-Concurrency Stack

**Files Audited:** [odm_gemma4_e2b.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/odm_gemma4_e2b.py), [distill_gemma4_e2b.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/distill_gemma4_e2b.py).

1. **`meta`-Device `embed_scale`/`rotary_emb` Buffers, Dead `layers.15..34` Safetensors KV Keys & Zone-2 `2×` Double-Wide MLP (`12288` vs `6144`):**
   - *Root Cause:* Loading `google/gemma-4-E2B-it` (`35` layers) via `meta` left `rotary_emb` and `embed_scale` unmaterialized; `model.safetensors` ships dead unused `k_proj/v_proj/k_norm` tensors on KV-shared `Layers 15..34`; and `Layers 15..34` double MLP intermediate width from `6144` to `12288`.
   - *Fix:* Materialized `rotary_emb` & `embed_scale` (`sqrt(1536)` and `16.0`), skipped dead Zone-2 KV keys + vision/audio towers (`0.89 GiB`), and designed `12` Zone-Matched Monarch + Folded-SVD buckets (`696.76M` floats = `353.01 MB` INT4).
2. **Dropping `4.375 GiB` `embed_tokens_per_layer` Without Losing Per-Layer Adaptation (No External Engram Needed!):**
   - *Root Cause:* Live surgical ablation proved `Gemma-4-E2B` already has `35` built-in `per_layer_input_gate` + `per_layer_projection` adapters (`41.29M` params = `20.92 MB` INT4), while `embed_tokens_per_layer` (`[262144, 8960]`) bloats by `4.375 GiB` BF16.
   - *Fix:* Dropped `embed_tokens_per_layer` from the Student (`get_per_layer_inputs -> None`) while fine-tuning its built-in Context-PLE in `QatAwareLinear`, and stored the Teacher's table **once** in `SharedMemory` as Per-Row `INT8` (`2.19 GiB` shared RAM, **`0.00 GiB` VRAM**, **`8.9 ms`** `torch.unique` GPU lookup).
3. **Zero-Drift KV-Sharing Protection (`L0..14` Rank-Full `1-KV-Head` + Un-Checkpointed `L13` & `L14` Sources):**
   - *Root Cause:* `L13` supplies `(K, V)` to all `16` upper sliding layers and `L14` supplies `(K, V)` to all `4` upper global layers; wrapping `L13/L14` in `no_grad` activation checkpointing would detach `shared_kv_states` and sever gradients from `L15..34` into `L13/L14`! Moreover, all `15` `1-KV-head` Zone-1 `(k_proj, v_proj)` matrices total only `14.16M` params (`7.17 MB` INT4).
   - *Fix:* Kept all `15` Zone-1 `(k_proj, v_proj)` 100% rank-full in `QatAwareLinear`, excluded `L13 & L14` from checkpointing (`checkpoint(..., use_reentrant=False)` on the remaining 33 layers), and anchored `(L7, L13, L14, L24, L34)` — verified `> 0.9999` checkpointed gradient cosine on `L13`, `L14`, and Context-PLE!
4. **Spurious `<|channel>thought\n<channel|>` Chat-Template Mismatch & Prompt Loss Dilution:**
   - *Fix:* Stripped all empty `<|channel>thought\n<channel|>` blocks from the `143.7M`-token corpus in `< 2.5s` via vectorized NumPy (`0` remaining) and weighted user prompts at `0.15×` vs model answers at `1.00×`.
5. **Fused `[Q; K; V]` / `[Gate; Up]` `FP8` Dynamic-Range Loss:**
   - *Fix:* **Per-Output-Channel RDNA4 IEEE `FP8` (`torch.float8_e4m3fn` + `torch._scaled_mm` at `209.7 TFLOPS` + BF16 row scale)**, cutting Teacher layer VRAM `3.50 → 1.79 GiB` with `> 0.995` hidden-state cosine vs pure BF16.
6. **7 Runtime Bugs & Speed Bottlenecks Caught & Fixed Live During E2B Audit & Profiling:**
   - **(6a) `eval_batches` `batch_size=2` Rollout Shape Assertion:** Student `L=1` KV-decode matched full-sequence forward at **`0.999936` cosine** and `381.8 MB` INT4 export→reload matched to **`0.00000000`**; fixed hardcoded `(4, 64)` test assertion to `(p_roll.size(0), 64)`.
   - **(6b) 2-GPU Cached Stage-1B `ctrl[11]` Early-Return Deadlock:** Set `ctrl[11] = 1` alongside `ctrl[10] = 1` in `_fast_load_master_cache` and populated Rank-1 sentinel `_s1b_cos_after`.
   - **(6c) Post-Run `2.60 GiB` `.float().abs().double().sum()` OOM Caught by `13.00 GiB` Display-GPU Cap:** Replaced with `0`-extra-VRAM `torch.linalg.vector_norm(eng.gpu_param_slab, ord=1, dtype=torch.float32)`.
   - **(6d) `L = 1024 > sliding_window (512)` Explicit-Mask GQA SDPA Backward Fallback (`5,987 ms` → `1,795 ms`):** Packing at **`L = 512`** (`q_len <= sw`) keeps all 35 layers on mask-free `is_causal=True` SDPA (`3.3×` faster backward, `2×` faster forward).
   - **(6e) `cached_35` (`+3.39 GiB`) Touching Windows WDDM's `~13.8 GiB` Silent PCIe-Swapping Cliff:** Switched default to **`rolling_3slot` (`[prev, curr, next]` async `prefetch_stream` + `70` HIP Graphs)**, dropping VRAM to **`7.48–8.36 GiB`** (`> 5 GiB` below WDDM cliff) and unlocking massive concurrent batches (`mb = 8..12` per GPU = `16..24` concurrent sequences across 2 GPUs).
   - **(6f) `2,002 ms` Python AdamW Loop & `1,256` Per-Tensor `other_params` PCIe Round-Trips:** Bound native C++ AVX-512 OpenMP `torch.optim.AdamW(fused=True)` directly onto each rank's 50% `SharedMemory` shard (`~120 ms`, `16×` faster) and coalesced all `314` `other_params` into **1 contiguous `213 MiB` vector DMA** (`0.00e+00` cross-GPU ULP drift).
   - **(6g) Slow FP32 Softcap-30 `topk` Across `262,144` Vocab (`1,185 ms`):** Exploited strict monotonicity of `30 * tanh(z / 30)` to run `topk(k=64)` directly on raw `BF16` `2048`-token fat WMMA tiles, skipping `1.07B` Teacher `tanh` ops and halving `topk` bandwidth.

    - **Final Verified Dual-GPU Throughput (`Dual RX 9070 XT`, `gemma4_e2b_tuning_grid.json` & `gemma4_e2b_smoke_audit.json`):**
      - **Before V12 speed fixes:** `467 tok/s`
      - **After V12 speed fixes (`fp8_rolling3_ckpt_mb8_L512_ga4` — `16` concurrent sequences across 2 GPUs, `32,768 tok/step`):** **`2,415.7 tok/s` steady (`2,422 tok/s` peak)** — a **`5.19×` speedup**, with **`GPU 0 = 9.35 GiB`**, **`Display GPU 1 = 8.93 GiB`**, **`System RAM = 39.35 GiB` (`<= 45.0 GiB` OS Job-Object cap)**, **`7/7` Smoke Audit PASS**, and **`0.00e+00` (`0.0`) cross-GPU drift** across all `752,491,776` Student numbers (`mb=12` confirmed as the WDDM paging boundary at `10.22 GiB` allocated where throughput drops to `823–1,144 tok/s`).

---

## V13 — 100% GPU-Resident Zero-Cache NVIDIA A100/G4 Stack, Zero-Sync Fused-Lens GPU Muon, Pure-BF16 Top-64 KL, Multi-Kernel Colab Keepalive & Full 144.2M-Token Convergence

**Files Audited:** [odm_gemma4_e2b_g4.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/odm_gemma4_e2b_g4.py), [distill_gemma4_e2b_g4.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/distill_gemma4_e2b_g4.py), [precompute_v13_teacher_logits.py](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/precompute_v13_teacher_logits.py), [g4_test1_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/g4_test1_audit.json), [g4_test2_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/g4_test2_audit.json), [g4_test3_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/g4_test3_audit.json), [gemma4_e2b_a100_train_telemetry.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/gemma4_e2b_a100_train_telemetry.json), [gemma4_e2b_v13_final_audit.json](file:///C:/Users/mhnda/.gemini/antigravity/scratch/rlan_benchmark/colab_nvidia/gemma4_e2b_v13_final_audit.json).

1. **Pre-Flight Signature & Attribute Fixes (`E2B_ANCHOR_LAYERS_5`, `set_e2b_student_ckpt`, `w_i8_cpu`):**
   - Defined `E2B_ANCHOR_LAYERS_5 = (7, 13, 14, 24, 34)` in `odm_gemma4_e2b.py`; aligned `precompute_v13_teacher_logits.py` with `load_gemma4_e2b_teacher_rocm`'s 3-tuple return (`0.67%` sparse-vs-full-`262k` KL error, `98.76%` Top-48 probability mass); added 3-mode `set_e2b_student_ckpt` (`"none" | "zone2_only" | "all"`) in `odm_gemma4_e2b_g4.py`; and mapped `cpu_ple_mod.w_i8_cpu` / `row_scale_cpu` into `GpuResidentInt8PerLayerEmbed` (`2.19 GiB` VRAM, `0.04 ms` `torch.unique` gather).
2. **Colab G4 Pool `HTTP 503` / `--high-mem 400` & Ampere `sm_80` `FP8` Guard:**
   - When Colab's G4 pool returned `503 Service Unavailable`, attached directly to the live `NVIDIA A100-SXM4-40GB` (`39.49 GiB` HBM2e) session via an isolated `colab --config` state file without interrupting the runtime, and auto-guarded `torch._scaled_mm` `FP8` (`sm_89+` only) to `312-TFLOPS` Ampere `BF16` Tensor Cores.
3. **5 Bottlenecks Caught & Fixed After A100 Test Run 1 (`4,665.6 → 5,405.7 tok/s`):**
   - **(3a) `2.60 GiB` `CUDACachingAllocator` Flush Warning in `step_gpu_muon` & Post-Eval `m_buf.pow(2)`:** Full-slab `grad_f32 = gpu_grad_slab.float()` and `m_buf.pow(2)` allocated `2.60 GiB` temporaries near `36.4 GiB` VRAM. Replaced with `0`-extra-VRAM `torch.linalg.vector_norm(..., ord=2, dtype=torch.float32)` + `32M`-element chunked in-place momentum updates (`0` allocator flushes across the entire 4,400-step run).
   - **(3b) Wasted `262,144`-Vocab `FP32` `logsumexp` Inside Union Top-64 Discovery (`533 ms → 211 ms`):** `compute_g4_union_taid_cakld_loss` already normalizes over the `<= 128`-token union candidate set; replaced `fused_top64_and_lse` during training with `fast_top64_only_bf16` (`4 × 65,536`-row pure-`BF16` GEMMs).
   - **(3c) Uncached `Stage-1B` Spectral Warm-Start:** Enabled `/content/odm_v13/cache/gemma4_e2b_stage1b_st80_n696762368.pt`, cutting 10-step eval PPL by **`-26.5%` (`4,169.04 → 3,064.90`)**.
   - **(3d) Selective `zone2_only` vs. `all` Activation Checkpointing:** Freed `8.24 GiB` activation VRAM (`36.37 → 28.13 GiB`), unlocking `32`-sequence (`16,384`-token) max-concurrent Teacher batches.
4. **4 Additional Speedups Caught & Fixed After A100 Test Run 2 (`5,405.7 → 6,041 tok/s` Peak / `5,954.0 tok/s` w/ Live 4-Bit QAD):**
   - **(4a) `76` Inner-Loop `.item()` CPU-GPU Pipeline Syncs in `step_gpu_muon` (`365 → 261 → 191 ms`):** Replaced scalar `.item()` norm divisions with pure device-tensor normalization and fused `[n_layers * n_blocks, b, b]` lens orthogonalization across layers.
   - **(4b) `16×` Per-Step `INT8 → BF16` Shared-Vocab Dequantization (`211 → 140.8 ms`, `3.79×` Faster KL):** Pre-dequantized `[262144, 1536]` shared vocab once into a contiguous `0.75 GiB` `BF16` HBM2e buffer (`promote_shared_vocab_to_bf16_inplace`).
   - **(4c) Single-Unpack `cached_35` Reuse Across `grad_accum` & Checkpoint Recompute:** Verified `0` duplicate Monarch reconstructions across micro-batches.
5. **8-Domain `80M` Subset Catch → Full 14-Shard, 12-Domain `143.71M`-Token Corpus (`142.88M` Clean E2B Tokens):**
   - Caught immediately at Step 1 launch (`"all data set?"`): wired `prepare_or_load_e2b_clean_corpus` (`gemma4_12b_data_prep.py` + `distill_gemma4_e2b.py`) into `distill_gemma4_e2b_g4.py`, tokenizing all `12` domains (`143,708,160` raw / `142,882,208` clean E2B tokens + `245,760` 10-Domain Val + `65,536` OOD `WikiText-2`) on A100 in `91.3s`.
6. **Colab Notebook-Kernel Idle Disconnect Hazard (`Keepalive v1 → v2 → v3`):**
   - *Root Cause:* Detached training (`start_new_session=True`) leaves Jupyter kernels in `execution_state: "idle"`. Mere HTTP `GET /api/kernels` (`v1`) does not advance `last_activity`, and CLI `colab exec` (`v2`) only advances the CLI kernel while leaving the browser's `/api/sessions` `Untitled2.ipynb` kernel (`54d1c1a7`) idle!
   - *Fix (`Keepalive v3`):* Refreshed `runtime_proxy_info` via `list_assignments()` and executed a 1-ms Python cell via `ColabRuntime(url, token, kernel_id=kid)` (`_own_kernel=False`, `stop(shutdown_kernel=False)`) across **all `3/3` active kernels** every `115–145s`, keeping `Untitled2.ipynb` alive continuously across the entire **`7h 43m` (`4,400`-step)** production run with **zero disconnects**.
7. **Gemma-4 `<|turn>` vs. Gemma-2/3 `<start_of_turn>` Chat-Template Audit Catch:**
   - Caught during standalone qualitative generation verification: Gemma-4 uses `<|turn>user\n...<turn|>\n<|turn>model\n` (stripping empty `<|channel>thought\n<channel|>` for `E2B`), not `<start_of_turn>`. Using `tok.apply_chat_template(..., add_generation_prompt=True)` immediately produced clean Python `binary_search` code and structured Markdown/LaTeX answers from the standalone `381.83 MB` `INT4` `.pt` file (**`57.644` PPL @ `L=512`, `50.750` PPL @ `L=1024`, `85.06%` Top-5 Teacher agreement, `0.000` disk-unpacked `INT4` parity, `18/18` corruption-free `752,491,776`-parameter audits**).
