# ODM V13 End-to-End Distillation Master Plan
**Target:** `google/gemma-4-E2B-it` (FP8 Teacher) $\rightarrow$ `381.82 MB` Group-64 `INT4` ODM Student (`21.12×` compression)  
**Hardware:** Local Windows 11 PC — Dual AMD Radeon RX 9070 XT (`16 GB × 2`, `gfx1201`), `64 GB` Host RAM  
**Goal:** Cut full distillation wall-clock time by **~2.5×–3×** (from `~17.5 h` in V12 down to **`~5–6.5 h`**) while achieving **equal or lower 10-Domain GeoMean PPL, lower OOD WikiText-2 PPL, and sharper INT4 generation**.

---

## 1. Why V13? (V12 Baseline vs. V13 Target)

| Dimension | Proven **ODM V12** (Current Baseline) | Planned **ODM V13** |
| :--- | :--- | :--- |
| **Teacher Execution** | Online `FP8` + `262k` GEMM on every microbatch (`2.34 GiB` VRAM + `2.19 GiB` RAM PLE) | **Offline Importance-Sampled Top-K Cache** on SSD $\rightarrow$ **Teacher evicted from VRAM** |
| **Student 262k LM-Head** | Full `[4096, 262144]` BF16 GEMM every microbatch (`2.15 GiB` VRAM) | **Fused Chunked / Sub-Vocab KL** (only gathers active `K+R` indices + chunked `logsumexp`) |
| **Warm-Start** | End-to-end from Step 0 (`Step 2 PPL = 19,758`) | **Stage 1 Block-Wise Bucket Alignment** (~20–30 min, zero 262k LM-head) |
| **Distillation Loss** | Fixed `Forward-KL` $\rightarrow$ `Reverse-JSD` ramp + fresh GKD rollout every 25 steps | **TAID** (ICLR 2025 Spotlight) + **DistiLLM-2** Replay Buffer + **SpecKD** token filter |
| **Optimizer** | CPU `AdamW` across all `752.5M` params (2 states: `m, v`) | **Muon** on 2D hyper-buckets (1 state, `~2×` faster convergence, fewer INT4 outliers) + `AdamW` on 1D/PLE |
| **Quantization-Aware Stage** | Standard STE QAT in final 20% of steps | **QAD** (ParetoQ / BitDistiller learnable clipping + Confidence-Aware KL) in final 25% |
| **Safe Micro-Batch (`mb`)** | `mb = 8` (`9.35 / 8.92 GiB` VRAM; `mb = 12` hits WDDM paging cliff) | **`mb = 12–16`** (freed `2.34 GiB` Teacher + `~1.8 GiB` logit tensor stays well below WDDM cliff) |
| **Steady Throughput** | `~2,280 tok/s` | **`~3,400 – 4,200 tok/s`** |
| **Steps / Total Time** | `4,400` steps / **~17.5 hours** | `~2,000 – 2,200` steps / **~5 – 6.5 hours** (+ 1-time ~2h reusable Teacher cache pass) |

---

## 2. Resource Inventory & Hard Constraints

### Compute & Memory (Verified Local Machine)
* **GPUs:** `2× AMD Radeon RX 9070 XT` (`16 GB` VRAM each, RDNA4 `gfx1201`, BF16 WMMA `115.7–127.6 TFLOPS`, FP8 `209.7 TFLOPS`).
* **Mandatory ROCm Environment Variables (Every Process):**
  * `TORCH_BLAS_PREFER_HIPBLASLT=1` *(mandatory — unlocks 17× RDNA4 WMMA matrix cores)*
  * `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.8,max_split_size_mb:128`
* **Multi-GPU Safety Rule:** Always **2 isolated single-GPU Python processes** (`HIP_VISIBLE_DEVICES=0` and `1`), **zero GPU-to-GPU P2P**, exact CPU-staged gradient all-reduce (`CrossGPU_L1_Diff == 0.0`).
* **Hard VRAM Ceiling (Windows WDDM Anti-Paging):**
  * Secondary GPU 0: **`<= 13.4 GiB`**
  * Main Display GPU 1: **`<= 13.0 GiB`**
* **Hard Host RAM Ceiling (`64 GB` total):**
  * Trainer total working set: **`<= 45.0 GiB`**, enforced via 64-bit Win32 Job Object (`KILL_ON_JOB_CLOSE`).
  * Internal numerical scans must stay chunked (`16M`-element slices) so evals cause `0 GiB` RAM spikes.

### Storage (Verified Free Space)
* **`C:\`** — `802.3 GB` free (hosts repo, venv, checkpoints, logs).
* **`E:\`** — `476.6 GB` free (nearly empty — **recommended home for V13 offline Teacher logit shards** so `C:\` stays clean and disk reads don't contend with Windows OS I/O).

### Software & Pre-Existing Assets (Zero Redownload Required)
* **Python Venv:** `C:\Users\mhnda\.venvs\ai-training-rocm-windows\Scripts\python.exe`
* **Repo Root:** `C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark`
* **Git Remote:** `https://github.com/mhndayesh/on-demand-construct-ODM.git` (V12 tagged at `v12.0` / `8ef65b4`)
* **Teacher Model:** `google/gemma-4-E2B-it` (local Hugging Face cache) + pre-built `cache\gemma4_e2b_teacher_ple_int8.pt`
* **Tokenized Training Data:** `cache\sota_12domain_gemma4_e2b.pt` + 15 raw datasets in `data\` (`opencode_instruct`, `openmath_instruct2`, `openthoughts3_direct`, `science_thoughts`, `cosmopedia_v2`, `finemath_4plus`, `fineweb_edu`, `magpie_qwen_pro`, `nemotron_chat`, `openhermes_25`, `smoltalk_*`, `tulu3_sft`, `wikipedia_en`)
* **V12 Baseline Checkpoints (Do Not Overwrite):** `checkpoints\gemma4_e2b_odm\`

---

## 3. Where Everything Will Live (Clean File Layout)

Keep **V12 files untouched** so V12 remains a reproducible baseline. All V13 work goes into dedicated V13 files and directories:

```text
C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark\
├── ODM_V13_DISTILLATION_PLAN.md        # This master plan
├── precompute_v13_teacher_logits.py    # [NEW] Dual-GPU Teacher-only offline sparse logit + anchor cache builder
├── odm_gemma4_e2b_v13.py               # [NEW] V13 engine: Fused Sub-Vocab KL, TAID, Muon, Block-Wise stage, CAKLD/ParetoQ QAD
├── distill_gemma4_e2b_v13.py           # [NEW] V13 end-to-end Dual-GPU trainer (Stages 1–4 + 8-invariant smoke audit + auto-tune)
├── gemma4_e2b_v13_smoke_audit.json     # [GEN] 8/8 invariant verification report
├── gemma4_e2b_v13_tuning_grid.json     # [GEN] Dual-GPU WDDM-safe batch/speed sweep
├── gemma4_e2b_v13_train_telemetry.json # [GEN] Live atomic telemetry + 752.49M numerical audit
└── checkpoints\gemma4_e2b_v13\         # [GEN] All V13 checkpoints & logs
    ├── train_run.log                   # Full human-readable log
    ├── train_events.jsonl              # Structured per-step & per-eval metrics
    ├── stage1_blockwise_init.pt        # Saved Stage-1 bucket warm-start
    ├── e2b_v13_trainer_last.pt         # Crash-safe FP32 resume checkpoint
    ├── odm_gemma4_e2b_v13_best_int4.pt # Best 381.82 MB Group-64 INT4 export
    └── odm_gemma4_e2b_v13_final_int4.pt# Final 381.82 MB Group-64 INT4 export

E:\odm_v13_cache\gemma4_e2b_sparse_logits\   # [GEN] Reusable offline Teacher cache (~35–45 GB total)
├── manifest.json                       # Exact token count, K, R, sha256, sequence layout
├── logits_shard_000.bin ...            # Memory-mapped Top-64 + 64 importance-sampled tail logits (uint32 idx + fp16 val + fp16 lse)
└── stage1_calib_anchors.pt             # ~8M-token calibration activations for Stage-1 block-wise warm-start (~4–6 GB)
```

---

## 4. What We Keep From V12 vs. What We Upgrade in V13

### Proven V12 Foundations (Keep 100%)
1. **Student Architecture (`381.82 MB` INT4):** 12 Zone-Matched Monarch + Folded-SVD hyper-buckets, fine-tuned Context-PLE (`20.92 MB`), rank-full QAT protection on all 15 Zone-1 `1-KV-head` `(k_proj, v_proj)` incl. KV-sharing sources `L13` & `L14` (`7.17 MB`), unigram PLE dropped (`get_per_layer_inputs -> None`).
2. **ROCm Systems Stack:** `L = 512` mask-free causal SDPA (`is_causal=True, attn_mask=None`), `70` ROCm HIP Graphs (`35` construct + `35` backward), `rolling_3slot` (`[prev, curr, next]`) async prefetch arena, zero-P2P Exact DDP.
3. **Full Observability:** Per-eval (`--eval_every 200`) `752,491,776`-parameter chunked internal numerical audit (`NaN=0`, `Inf=0`, `ZeroStd=0`, `CrossGPU_L1_Diff == 0.0`, `L13`/`L14` KV RMS, 5-anchor cosines).

### 5 Core V13 Algorithmic & Systems Upgrades
1. **Unbiased Offline Sparse Logits (ACL 2025 *Sparse Logit Sampling* + Multiverse 2026):**
   * Per token position, store: **Top-64 deterministic tokens** + **64 importance-sampled tail tokens** (`128` tokens total, `uint32` index + `fp16` logit + `fp16` exact Teacher `logsumexp` + sampling log-prob).
   * Storage for `100M` training tokens: `100M × 128 × 6 bytes ≈ 76 GB` (or `~38 GB` with `K=48 + R=16 = 64` tokens/pos — easily fits on `E:\` `476 GB` free!).
   * **Zero Teacher VRAM** during Stage 2 training. Reusable forever across any future Student architecture tweak.
2. **Fused Chunked / Sub-Vocab Student KL (CCE / Liger-Style):**
   * Never materialize `[B*L, 262144]` in VRAM.
   * Compute exact Student `logsumexp` in vocab chunks of `16,384` (tiny `[B*L, 16384]` scratch buffer, `~128 MB` instead of `2.15 GB`), and compute exact logits + gradients **only** on the `64–128` cached Teacher indices via `W_head[idx]`.
3. **Stage-1 Block-Wise Local Warm-Start (EMNLP 2026 *Layer-wise Curriculum Learning*):**
   * Before full-network backprop, train each of the **12 ODM hyper-buckets** locally to match the Teacher's block outputs on `stage1_calib_anchors.pt` (`~8M` tokens, cached hidden states).
   * Zero 262k LM-head math, zero 35-layer backprop, ~20–30 minutes total. Student enters Stage 2 at `PPL ~30–60` instead of `19,758`.
4. **TAID Loss (ICLR 2025 Spotlight) + DistiLLM-2 Replay Buffer + SpecKD:**
   * Replace static `Forward-KL → Reverse-JSD` with **TAID**:
     $$\mathcal{T}_t = \text{Softmax}\big((1 - \alpha_t)\,\text{sg}(\log Q_S) + \alpha_t \log P_T\big)$$
     where $\alpha_t$ rises adaptively as student KL drops.
   * In Stage 3 (final 15% polish), reload FP8 Teacher briefly to run **SpecKD-filtered on-policy rollouts** stored in a rolling **DistiLLM-2 replay buffer** (cutting rollout generation cost by ~4×).
5. **Muon Optimizer on 2D Buckets + ParetoQ/BitDistiller QAD:**
   * Use **50/50 sharded Muon** (5-step Newton-Schulz orthogonalized momentum, single FP32 momentum buffer) for all 2D Monarch / Folded-SVD matrices (`~697M` params) $\rightarrow$ **saves `~2.8 GiB` host RAM** vs AdamW and cuts convergence steps by `~1.7×–2.0×`.
   * Keep `AdamW(fused=True)` for 1D norms, biases, Context-PLE, and rank-full `k/v` protections.
   * Final 25% of steps: **QAD** with learnable per-group clipping scales + **Confidence-Aware KL (CAKLD)**.

---

## 5. End-to-End Execution Pipeline (Step-by-Step)

### Phase 0 — Baseline Lock & Preflight (~10 min)
* [ ] Confirm V12 run status (`checkpoints\gemma4_e2b_odm\train_run.log` + `gemma4_e2b_train_telemetry.json`) and record V12's final (or best) **10-Domain GeoMean PPL** and **OOD WikiText-2 PPL** as the official bar to beat.
* [ ] Create `E:\odm_v13_cache\gemma4_e2b_sparse_logits\` and `checkpoints\gemma4_e2b_v13\`.
* [ ] Verify `E:\` sequential read/write speed (`>= 500 MB/s` needed; at `4,000 tok/s × 384 B/tok`, Stage 2 only needs **`1.5 MB/s`** of disk bandwidth — trivial for any SSD!).

### Phase 1 — One-Time Offline Teacher Cache Build (~1.5 – 2.5 hours, Dual-GPU, Reusable Forever)
* **Script:** `precompute_v13_teacher_logits.py`
* **How:** Run `google/gemma-4-E2B-it` (`FP8`, `2` isolated GPU processes splitting shards 50/50, `mb=32`, `L=512`, `torch.inference_mode()`).
* **Outputs on `E:\odm_v13_cache\gemma4_e2b_sparse_logits\`:**
  1. `logits_shard_*.bin` — `~80M–100M` tokens of `K=48` Top-K + `R=16` Importance-Sampled tail tokens (`~30–38 GB` total).
  2. `stage1_calib_anchors.pt` — `~4M–8M` tokens of Teacher hidden inputs/outputs at bucket boundaries (`~4–6 GB`) for Stage-1 local warm-start.
* **Verification Gate:** Check `0` NaN/Inf in cached logits, verify exact `logsumexp` reconstruction error `< 1e-3`, verify importance-sampled KL matches full-262k KL within `< 1%` on a 1,024-token test batch.

### Phase 2 — Build V13 Engine & Run 8-Invariant Smoke Audit (~20 min)
* **Scripts:** `odm_gemma4_e2b_v13.py` + `distill_gemma4_e2b_v13.py --mode smoke`
* **8 Mandatory Invariants (All Must PASS Before Training):**
  1. All 7 V12 invariants (no spurious thought tags, FP8-vs-BF16 cosine, `rolling_3slot` bit-exactness, `L13`/`L14` KV grad cosines, KV decode cosine, `0.0` INT4 round-trip diff, `0.0` cross-GPU drift).
  2. **New V13 Invariant #8 (Offline Sub-Vocab KL & Muon Parity):**
     * Fused Chunked Sub-Vocab KL forward & backward gradients match full-262k FP32 reference within `< 1e-3` cosine `> 0.9999`.
     * Muon 5-step Newton-Schulz update produces `0` NaNs, stays bounded (`max |ΔW| < 0.05`), and maintains `CrossGPU_L1_Diff == 0.0` across all `752.49M` params.

### Phase 3 — Dual-GPU WDDM-Safe Auto-Tune (~10 min)
* **Command:** `distill_gemma4_e2b_v13.py --mode tune`
* **Sweep:** With the Teacher evicted from VRAM, test `mb ∈ {8, 12, 16}` at `L = 512` (keeping `ga` adjusted to hold `32,768` tok/step effective batch).
* **Lock Rule:** Pick the highest-throughput config where **GPU 0 `<= 12.5 GiB`**, **Display GPU 1 `<= 12.0 GiB`**, **Host RAM `<= 42.0 GiB`**, and **zero WDDM paging cliff** (step-time variance `< 3%`).

### Phase 4 — Stage 1: Block-Wise Bucket Warm-Start (~20 – 30 min)
* **Command:** `distill_gemma4_e2b_v13.py --mode stage1_blockwise`
* **How:** Sequentially/locally align each of the 12 ODM hyper-buckets + Context-PLE against `stage1_calib_anchors.pt` using Muon + local MSE/Cosine loss (zero 262k LM-head, zero full 35-layer backprop).
* **Output:** `checkpoints\gemma4_e2b_v13\stage1_blockwise_init.pt`.
* **Verification Gate:** Immediate post-Stage-1 10-Domain eval must drop initial PPL from `~19,758` down to **`< 150`** before Stage 2 even begins.

### Phase 5 — Stages 2–4: Full End-to-End V13 Distillation (~4.5 – 6 hours, Unattended)
* **Command:** `distill_gemma4_e2b_v13.py --mode train --init_from checkpoints\gemma4_e2b_v13\stage1_blockwise_init.pt`
* **Schedule (`2,200` total steps = `72.1M` tokens, equivalent to `~144M+` AdamW tokens under Muon + Stage-1 warm-start):**
  * **Steps `0 → 1,650` (75% — Stage 2, Teacher Evicted, Peak Speed `~3,600–4,200 tok/s`):**
    * Offline Importance-Sampled Top-K + Fused Chunked Sub-Vocab KL + **TAID** adaptive $\alpha_t$ + **Muon** on 2D buckets + `AdamW` on 1D/PLE.
  * **Steps `1,650 → 2,200` (Final 25% — Stage 3/4, QAD + Selective On-Policy Polish):**
    * Enable **ParetoQ / BitDistiller QAD** (learnable group clipping + Confidence-Aware KL).
    * Reload FP8 Teacher **only** for periodic **SpecKD + DistiLLM-2 replay-buffered** on-policy polish (every 50 steps, replaying cached student rollouts in between so throughput stays `> 3,000 tok/s`).
* **Logging & Safety:**
  * Every `25` steps: write speed, loss, TAID $\alpha_t$, VRAM, RAM to `train_run.log` + `train_events.jsonl` + atomic `gemma4_e2b_v13_train_telemetry.json`.
  * Every `200` steps: full 10-Domain + OOD WikiText-2 eval + `752.49M` chunked internal numerical audit + save `odm_gemma4_e2b_v13_best_int4.pt` (`381.82 MB`) & `e2b_v13_trainer_last.pt`.

### Phase 6 — Final Audit, V12 vs. V13 Comparison & GitHub Release (~15 min)
* [ ] Run qualitative generation check (code, math, reasoning, chat) on `odm_gemma4_e2b_v13_best_int4.pt` (`381.82 MB`) vs `odm_gemma4_e2b_best_int4.pt`.
* [ ] Verify `corrupted = False` (`NaN=0, Inf=0, ZeroStd=0, CrossGPU_L1_Diff == 0.0`).
* [ ] Compare wall-clock hours, tok/s, 10-Domain GeoMean PPL, Top-1/Top-5, and OOD WikiText-2 PPL side-by-side against V12.
* [ ] Update `README.md`, `REPORT.md`, `TRAINING_RECIPE.md`, `ISSUES_AND_FIXES_V1_TO_V12.md` (extend to V13), commit, tag `v13.0`, and push to GitHub.

---

## 6. Risk Matrix & Safeguards

| Risk | Why It Could Happen | Built-In V13 Safeguard |
| :--- | :--- | :--- |
| **WDDM Display Paging Cliff** | Pushing `mb` too high after evicting Teacher | Phase 3 Auto-Tune enforces GPU 1 `<= 12.0 GiB` and rejects any `mb` with `>3%` step jitter. |
| **Host RAM Spike (`> 45 GiB`)** | Loading large logit shards into RAM | Use `numpy.memmap` / bounded `<= 2`-batch disk prefetch + Win32 Job Object hard cap (`45.0 GiB`). |
| **Muon Instability on Folded-SVD / Monarch** | Orthogonalized updates too large for low-rank factors | Phase 2 Smoke Invariant #8 validates Newton-Schulz scale & gradient norm clipping; 1D/PLE/KV-protected layers stay on `AdamW`. |
| **Offline Top-K Calibration Bias** | Pure Top-K drops long tail of 262k vocab | Always include `R=16` importance-sampled tail tokens + exact Teacher `logsumexp` (ACL 2025). |
| **Overwriting V12 Work** | Shared paths or checkpoint names | All V13 scripts, caches (`E:\odm_v13_cache`), and checkpoints (`checkpoints\gemma4_e2b_v13`) are 100% isolated. |

---

## 7. Promotion Gate (When V13 Officially Replaces V12)

V13 is promoted to the new flagship release **only if** it meets all 4 criteria:
1. **Speed:** Total training time (Stage 1 + Stages 2–4) is **$\ge 2.0\times$ faster** than V12 (`<= 8.5 h`, target `5–6.5 h`).
2. **Quality:** Final 10-Domain GeoMean PPL and OOD WikiText-2 PPL are **equal or better** than V12's best checkpoint.
3. **Integrity:** `0` NaN/Inf/ZeroStd across all `752,491,776` numbers, `CrossGPU_L1_Diff == 0.0`, and exact `381.82 MB` Group-64 INT4 round-trip.
4. **System Health:** Peak Host RAM `<= 45.0 GiB`, Peak VRAM `<= 13.4 / 13.0 GiB`, zero display freezes.
