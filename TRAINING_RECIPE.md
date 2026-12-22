# Locked Windows ROCm 10.0 Dual RX 9070 XT Training, Distillation & HIP-Graph Generation Recipe

**Stack Venv:** `C:\Users\mhnda\.venvs\ai-training-rocm-windows` (`torch 2.13.0+rocm10.0.0`, `hip 7.15.26333`, `transformers 5.18.0`, `datasets 5.0.1`, `accelerate 1.15.0`)  
**Hardware:** Intel Core i7-14700F (`20C/28T`), 64 GB RAM, Dual AMD Radeon RX 9070 XT (`16 GB × 2`, RDNA4 `gfx1201`)  
**Reference Repo:** `C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark` (`distill_v8_full.py`, `fast_monarch_gen.py`, `pilot_v7_fused_dual.py`)

---

## 1. Mandatory Process Isolation & Environment Flags

Never run multi-GPU inside one process or GPU-to-GPU P2P copies on Windows WDDM ROCm (causes PCIe/display freezes). Always spawn **two isolated single-GPU processes** under a Windows `OwnedJob` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000`):

```powershell
# Per-worker environment (Rank 0 -> GPU 0, Rank 1 -> GPU 1)
$env:HIP_VISIBLE_DEVICES = "<0 or 1>"
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"   # CRITICAL: Overrides system ROCBLAS_USE_HIPBLASLT=0 (17x BF16 WMMA unlock: 127 TFLOPS vs 7.4 TFLOPS!)
$env:PYTORCH_HIP_ALLOC_CONF = "garbage_collection_threshold:0.8,max_split_size_mb:128"
```

- **WDDM Anti-Eviction VRAM Caps:** Always call `torch.cuda.set_per_process_memory_fraction(...)` strictly below Windows WDDM's `~13.8 GiB` cliff (`<= 9.5–13.5 GiB` on secondary GPU 0; `<= 9.2–13.2 GiB` on display GPU 1).
- **Host RAM Cap (`64 GB` System):** Pre-tokenize corpora into flat `int32` caches (`4 bytes/token`: `96.4M` tokens = `368 MB` RAM) + `2`-slot pinned-memory H2D DMA prefetcher (`QWait ~ 0.004 ms`), guarded by `slot_read_events` before ping-pong slot reuse.

---

## 2. Locked High-Throughput Kernel Stack (`~8,850 tok/s` Dual-GPU Distillation at `7.32 GiB` VRAM)

1. **C++ Fused `F.rms_norm` (Eliminates `~2,000` Kernel Launches/Step & `2×` FP32 Stream Bloat):**
   - Stock HuggingFace `Qwen3RMSNorm` upcasts `[B, L, D]` to FP32 and multiplies by FP32 `self.weight`, leaving the residual stream in 32-bit FP32 across all 28 layers.
   - Replace every `*RMSNorm` (`input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `model.norm` — `113` modules) with `F.rms_norm(x, (dim,), mod.weight.to(x.dtype), eps)` (`dx/dw` cosine `= 0.999997` vs stock while keeping master `mod.weight` in FP32).
2. **Native C++ GQA SDPA (`enable_gqa=True`):**
   - Call `F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=attn.scaling, enable_gqa=True)` directly on the `8` KV heads (`0` `repeat_kv` 2× KV memory copies across Forward, Checkpoint Recompute, and Backward).
3. **Fused Projection Slabs & Shape-Bundled Async Worker (`pilot_v7_fused_dual.py`):**
   - Merge `(q, k, v)` into one `[4096, 1024]` WMMA GEMM and `(gate, up)` into one `[6144, 1024]` WMMA GEMM with custom `autograd.Function`s writing weight gradients directly into a 2-slot ping-pong `slabs_G` arena (`0` autograd graph overhead).
   - Overlap per-Book-Group (`Layers 21, 14, 7, 0`) gradient projection, Shared-RAM All-Reduce, `torch.optim.AdamW(..., fused=True)`, and next-step layer pre-construction on a background `worker_stream` (`Build28 = 0.0 ms` exposed!).
4. **Pure-FP32 Master-Weight Exact-DDP Over Shared RAM (`0.00e+00` Drift):**
   - Communicate `bfloat16` *gradients* via `multiprocessing.shared_memory`, compute commutative FP32 `(g0 + g1) * 0.5` + deterministic 1D `torch.linalg.vector_norm` clipping on both ranks, and step **pure FP32 master weights & FP32 AdamW `(exp_avg, exp_avg_sq)`** on each GPU. *(Never average parameters in BF16 — strips 16 mantissa bits off updates `< 2.3e-4`!)*
5. **Memory-Bounded Vocab & Teacher/Student Sharing:**
   - Share frozen `embed_tokens` and `lm_head` pointers between Teacher and Student on the same GPU (`-608 MB` VRAM) and chunk `[B, L, 151936]` vocab projections into `<= 512`-token slices (`-0.87 GiB` Peak VRAM).

---

## 3. Locked SOTA Cross-Architecture Distillation Objective (`distill_v8_full.py`)

- **Data Mix (8 Specialized Sources, Unified `<think>\n\n</think>\n\n` Qwen3 Direct-Answer Template, SHA-256 Val-Deduplicated):**
  `FineWeb-Edu` (~22.5%) + `SmolTalk` (~21.2%) + `Magpie-Qwen2.5-Pro` (~17.0%) + `FineMath-4plus` (~12.1%) + `Cosmopedia-v2` (~11.4%) + `OpenMathInstruct-2` (~10.3%) + `OpenCodeInstruct` (`test_score >= 0.8`, ~5.4%) + `Teacher Self-Gen` (~0.1%).
- **Loss Function (Avoids JSD Vanishing-Gradient & TopK-Only Blind-Spot Traps):**
  1. **Union-Support `(Teacher Top-64 ∪ Student Top-64)` Hybrid Forward-KL + Reverse-JSD (`0.25 MB` autograd VRAM):**
     - **Why Union from Step 1:** `Top128-only` `log_softmax` has zero net gradient sum over Teacher tokens (`sum(q - p) = 0`), leaving random out-of-Top128 Student outlier spikes untouched (`'0000...'`). Including `Student Top-64` in the candidate union ensures `sum_{t in T64}(q_t - p_t) = -sum_{s in S64 \ T64} q_s < 0`, actively lifting Teacher modes above all Student hallucinations from Step 1.
     - **Why Forward-KL (`w_rev = 0.04`) → Low-LR Reverse-JSD (`w_rev: 0.04 → 0.25` in final 22%):** Pure JSD vanishes as `q * log(q/m) → 0` when `q << p`; Union Forward-KL provides non-vanishing `q - p` pull during high-LR convergence, while Reverse-JSD (`beta = 0.20`) + On-Policy rollouts polish away remaining hallucinations once LR cools (`< 0.30×`).
  2. **Bounded 8-Anchor-Layer Cosine (`2.5 * (1 - cos)`) + Outlier-Safe Huber (`0.5 * F.smooth_l1_loss(s/t_rms, t/t_rms)`):**
     - Never use unbounded quadratic `||s - t||^2 / rms^2` (explodes to `> 70` on early `6×` norm overshoots and hijacks gradient clipping).
- **Bit-Packed Quantization (`PTQ_B8_L4`, `12.88×` Compression: `840.0 MB → 65.21 MB` raw / `65.43 MB` `.pt`):**
  - `INT8` symmetric per-row Master Books + `2 × INT4`-per-`uint8` per-`8×8`-block `I + Δ` residual lenses with **`bfloat16` 2-byte scales** (immune to `float16` zero/subnormal underflow down to `1.17e-38`).

---

## 4. Locked ROCm HIP-Graph + High-Concurrency Generation Recipe (`92.2×` Speedup, `fast_monarch_gen.py`)

- **Note on Windows ROCm Compilers:** PyPI `triton-windows` is CUDA-only (`pytorch-triton-rocm` is not yet distributed on Windows PyPI), **but native ROCm HIP Graphs (`torch.cuda.CUDAGraph`) ARE fully functional in `torch 2.13.0+rocm10.0.0`**!
- **Recipe (`MonarchHipGraphGenerator`):**
  1. Pre-build `slabs_W` (`engine.build_all_sync()`), pre-cast all `113` RMSNorm weights to `bfloat16`, precompute `[max_L, 128]` `(cos, sin)` tables, and pre-allocate static KV caches `[28, max_B, 8, max_L, 128]`.
  2. Inside the decode step, use static GPU-resident indexing (`cos_table.index_select(0, rope_pos_buf)` and `k_cache[l].index_copy_(2, slot_buf, k)`) + static attention bias `mask_buf`, and capture all 28 layers + `lm_head` into **one `torch.cuda.CUDAGraph`**.
  3. Batch concurrent requests (`B = 8..64`) on each card to saturate RDNA4 `16×16` WMMA matrix cores (`64/64` exact greedy token match vs HuggingFace `.generate()` at `7.71 GiB` VRAM):
     - HuggingFace `.generate()` (`B = 1`): `51.8 tok/s` (`19.30 ms/tok`)
     - **HIP-Graph `B = 1`:** **`230.7 tok/s`** (`4.33 ms/tok`, **`4.5×`**)
     - **HIP-Graph `B = 16`:** **`2,467.2 tok/s` 1-GPU / `4,934.5 tok/s` 2-GPU** (`6.48 ms/step`, **`47.6×`**)
     - **HIP-Graph `B = 64`:** **`4,779.5 tok/s` 1-GPU / `9,558.9 tok/s` 2-GPU** (`13.39 ms/step`, **`92.2×`**)

---

## 5. Locked ODM V9.1 Architecture, System-RAM Engram, Group-64 `INT4` QAT & `>=2B` Pure-`BF16` Scaling Recipe

1. **ODM V9.1 Backbone Allocation (`odm_v9_1_deepseek_engram.py`, `odm_v9_engram_asym_qat.py`):**
   - **Never cut Attention below `K_attn = 4` Master Books** (`K_attn = 2` drops Stage-1B cosine `0.182 → 0.146` and hurts PPL `+61%` while saving `< 2 MB` at `INT4`).
   - Keep **`K_attn = 4, b_attn = 8`** on Attention (`q`, `k+v`, `o`) and **`K_mlp = 4, b_gu = 16, b_down = 32`** + **Folded SVD MLP Fact Residuals (`r_gu = 16, r_down = 32`, initialized from `SVD(W_teacher - W_monarch)` and folded via `baddbmm_` into `slabs_W` = `0` extra runtime GEMMs)**.
2. **Collision-Immune `0 MB`-VRAM System-RAM Engram (`DeepSeek Engram` / `Qwen4 PLE` Design):**
   - Keep the entire N-gram fact table (`262,144 × 64` or larger) in **OS Shared System RAM (`0` permanent GPU VRAM bytes)**, streaming only deduplicated batch rows (`<= 2 MB`) over pinned PCIe DMA and updating only touched rows via sparse System-RAM AdamW.
   - Always enable all 4 collision-immunity primitives:
     1. **Surjective Tokenizer Canonicalization** $x'_t = \mathcal{P}(x_t)$ (NFKC + strip + casefold → `-27.39%` Qwen3 vocab collision reduction).
     2. **`K = 8` Disjoint Prime Hashes** (`4` Bigram + `4` Trigram sub-tables summed by `1/sqrt(4)`).
     3. **Key–Query Dot-Product Collision Gate** $\alpha_{t,m} = \sigma((\bar{q}_{t,m}^\top \bar{k}_{t,m} / \sqrt{32})\tau_m + b_m)$ across `16` head groups.
     4. **Causal Width-4 Depthwise `Conv1D` + Early Layer-2 Injection** (`Layers [2, 9, 16, 23]`).
3. **Bit-Exact Group-64 `INT4` Straight-Through QAT (`QAT_B4_L4`, `~18.5×–29×` Layer Compression):**
   - Partition every Master Book, Lens, Fact Residual, and Engram row into `[-1, 64]` blocks with `bfloat16` scales (`fake_quant_int4_g64_inplace_or_out` == `pack_int4_g64_tensor` with `0.00000000` float error). Activate live STE QAT for the final `~10–17%` low-LR steps (`65.43 MB → 37.21 MB` [`22.71×` smaller] on V8 with `86.69%` Top-5 Teacher match).
4. **Pure-`BF16` + Kahan-Compensated Master Weights for `2B–8B` Models (`No Full-FP32 Model Copies`):**
   - Load both Teacher and Student directly in `dtype=torch.bfloat16` (never instantiate `float32` full models for `>= 1.7B`).
   - Replace `FP32` master weights (`12–16 bytes/param`) with **`BF16` master weights + `BF16` Kahan compensation residual (`c_p`) + `BF16` AdamW moments (`8 bytes/param` total, `0` sub-ULP underflow)**, and use **Rolling Book-Group Slabs** (materializing only `1` Book Group = `N/4` layers at a time) when `N * p_layer > 3 GB` (`3B–8B` models).

---

## 6. Scaling to `12B` (`google/gemma-4-12B-it-qat-w4a16-ct`): 2-GPU Whole-Layer Split Wave-1F1B, Fused `F.rms_norm`, `96` ROCm HIP Graphs & GPU `INT4` QAT

*Scripts:* [distill_gemma4_12b.py](distill_gemma4_12b.py), [odm_gemma4_12b_v9_1.py](odm_gemma4_12b_v9_1.py), [gemma4_12b_data_prep.py](gemma4_12b_data_prep.py)

1. **Exact Disjoint Whole-Layer Split (`0` Tensor Parallelism, `0` P2P, `0.00000000` Split Diff):**
   - Split strictly by **whole layers** at the natural Master-Book boundary `Layer 23 | 24` (`config.text_config.num_kv_shared_layers == 0`):
     - **GPU 0 (`HIP_VISIBLE_DEVICES=0`):** Layers `0..23` (`24` intact QAT Teacher layers + `Books 0..1`, `Lenses/SVD 0..23`, PLE Gates `[2, 14]`, Quartiles `[11, 23]`).
     - **GPU 1 (`HIP_VISIBLE_DEVICES=1`):** Layers `24..47` (`24` intact QAT Teacher layers + `Books 2..3`, `Lenses/SVD 24..47`, PLE Gates `[26, 38]`, Quartiles `[35, 47]`, Softcap-30 `262k` Union-KL).
   - Connect the two isolated single-GPU processes over an `8`-slot CPU `multiprocessing.shared_memory` activation/gradient ring (`720 MB` ring + `1,048,576`-slot `0`-VRAM System-RAM Engram = `1.59 GiB` shared RAM) with `timeBeginPeriod(1)` + `4,000`-iter spin-wait handoffs and pinned `pin_a`/`pin_b` DMA buffers.
   - **Never** use `torch.cuda.set_per_process_memory_fraction` alone to avoid WDDM paging when both cards run simultaneously: keep active reserved VRAM **`<= 10.8 GiB` per GPU** (`mb=2, L=1024` runs at `9.91 / 10.40 GiB` GPU 0, `9.23 / 10.21 GiB` GPU 1; `mb=2, L=1536` hits `12.16 GiB` and triggers WDDM paging collapse `252 → 92 tok/s`).
2. **Layer-Outer `Wave-K=2` Bundling + V7 Top-Layer Turnaround Reuse + Stage-1 Drain D2H Overlap:**
   - Because weights are frozen across `grad_accum` microbatches, open each layer **once** for a `K=2` microbatch pair (`4,096` tok/wave) — unpacking Teacher Group-32 `INT4` **once**, constructing Student `W_arena` (`461.25 MB` BF16) **once**, reusing top layer `L23`/`L47` at `0.00 ms` on backward turnaround, accumulating `dW` in-place via `addmm_(beta=1.0)`, and calling `finish_single_layer_backward` **once**.
   - Stage 1 finishes its last wave `~2.0s` before Stage 0 drains: call `prepare_stage_grads_d2h()` + `merge_engram_micro_grads()` immediately to hide Stage 1's `178 ms` D2H DMA and Engram merge inside Stage 0's drain window.
   - Keep `max_sparse_rows = 262_144` in `DeepSeekSystemRamEngram` to handle `ga >= 8` (`16,384–24,576` tok/step) without assertion overflows, and run `gc.collect(); torch.cuda.empty_cache()` at the end of every `eval_2stage_gemma4` call so cached `lm_head` blocks never push Display GPU 1 into WDDM paging (`10.70 → 11.21 GiB` caused a `3.8×` slowdown before this fix).
3. **C++ Fused `F.rms_norm` Under `autocast(enabled=False)` (`674` Modules):**
   - `Gemma-4-12B` has `7` RMSNorms/layer (`input`, `post_attn`, `pre_ffn`, `post_ffn`, `q_norm`, `k_norm`, `v_norm` = `337` Teacher + `337` Student).
   - **Critical AMP Trap:** `F.rms_norm` is on PyTorch's automatic FP32-promotion list inside `torch.amp.autocast("cuda", dtype=torch.bfloat16)` — leaving it unwrapped silently promotes `h_23` to `float32` and breaks `0.00000000` stage-split parity (`diff = 1.14`). Always wrap `F.rms_norm` inside `with torch.amp.autocast("cuda", enabled=False):`.
4. **Single-Call ROCm HIP Graphs (`torch.cuda.CUDAGraph`) & GPU-Accelerated Group-64 `INT4` QAT:**
   - Capture all `24` owned `construct_single_layer` and `24` owned `finish_single_layer_backward` sequences per GPU into `torch.cuda.CUDAGraph`s sharing one `graph_pool_handle()` (`48` graphs/GPU = `2.00 MiB` total pool VRAM, `3.0s` capture, **`0.00000000` diff vs Eager**).
   - Stream `cpu_master_fp32` in `128 MB` pinned chunks through reusable `ws_1` (`0` extra VRAM) for GPU Group-64 `INT4` fake-quantization (`53 ms` compute vs `421–2,500 ms` CPU) and align `export_bitpacked` / `merge_two_stages_and_export_b4_l4` onto the identical ROCm kernel (`pack_int4_g64_tensor_rocm_exact`) for **`0.00000000` live-QAT → disk `.pt` → unpack parity**.
5. **Measured Production Performance (`Dual RX 9070 XT`, `12` OpenMP threads/worker, `35.8 GiB` worker RAM `<= 40 GiB`):**
   - `ga=6` (`12,288` tok/step): `483.9 tok/s` end-to-end (`25.4s`/step), `709.8 tok/s` steady wave.
   - `ga=8` (`16,384` tok/step): **`525.8 tok/s`** end-to-end (`31.2s`/step), **`709.8 tok/s` steady wave**.
   - `ga=12` (`24,576` tok/step, live `full_2gpu_v9_1_25m`): **`568.3 tok/s`** end-to-end (`43.3s`/step), **`~710 tok/s` steady wave** (`9.91 / 9.23 GiB` VRAM).


---

## 7. Latest V12 Production Stack: `google/gemma-4-E2B-it` (`381.82 MB` `INT4`, `21.12×` Smaller, `2,415.7 tok/s` Dual-GPU)

*Scripts:* [distill_gemma4_e2b.py](distill_gemma4_e2b.py), [odm_gemma4_e2b.py](odm_gemma4_e2b.py) | *Master Bug/Fix Catalogue:* [ISSUES_AND_FIXES_V1_TO_V12.md](ISSUES_AND_FIXES_V1_TO_V12.md)

1. **Architecture Surgery for `Gemma4ForConditionalGeneration` (`E2B` Hybrid 35-Layer Backbone):**
   - **Drop `4.375 GiB` Unigram PLE from Student (`0.00 GiB` VRAM Shared-RAM `INT8` for Teacher):** Override Student `get_per_layer_inputs -> None` while fine-tuning E2B's built-in `41.29M`-param Context-PLE (`20.92 MB` `INT4`). Compress the Teacher's `[262144, 8960]` `embed_tokens_per_layer` once into `2.19 GiB` Per-Row `INT8` OS `SharedMemory` (`0` GPU VRAM, `8.9 ms` `torch.unique` lookup).
   - **Zone-Matched 12-Bucket Monarch + Protected KV-Sharing Sources (`L13` & `L14`):** Layers `L15..L34` share `K, V` directly from `L13` (sliding) and `L14` (global); keep all `15` Zone-1 `1-KV-head` `(k_proj, v_proj)` rank-full via `QatAwareLinear` (`7.17 MB` `INT4`) and anchor hidden losses at `(L7, L13, L14, L24, L34)`.
   - **Strip Spurious Empty `<|channel>thought\n<channel|>` Blocks (`206,488` Removed in `0.59s`):** Vectorially remove `[100, 45518, 107, 101]` from chat turns so `E2B` matches its native `enable_thinking=False` template, pack BOS-aligned windows (`col 0 == 2`), and down-weight user prompt tokens (`0.15×` vs `1.00×` model responses).
2. **RDNA4 Max-Concurrency Dual-GPU Recipe (`2,415.7 tok/s` Steady / `2,422 tok/s` Peak under `45.0 GiB` Win32 Job-Object RAM Cap):**
   - **Per-Output-Channel RDNA4 `FP8` Teacher (`torch.float8_e4m3fn` + `torch._scaled_mm`, `209.7 TFLOPS`):** `2.335 GiB` Teacher+vocab VRAM (`0.995225` cosine vs `BF16`).
   - **`L = 512` 100% Mask-Free Causal SDPA + `rolling_3slot` (`[prev, curr, next]`) Async Prefetch Arena + `70` HIP Graphs:** Matches E2B's `sliding_window = 512` so SDPA runs `is_causal=True, attn_mask=None` across all `35` layers (`3.3×` faster backward), keeping total VRAM at **`9.35 GiB` (GPU 0) / `8.93 GiB` (Display GPU 1)** at `mb = 8` (`16` concurrent sequences across 2 GPUs, `32,768 tok/step`).
   - **Monotonic Raw-`BF16` `2048`-Token `262k` Top-64 + 50/50 Sharded C++ `AdamW(fused=True)` + Coalesced `213 MiB` DMA + Per-Eval `752.58M` Internal Numericals:** Delivers **`0.0` (`0.00e+00`) cross-GPU drift** across all `752,491,776` numbers and logs full internal numericals & `best`/`last` `381.82 MB` `INT4` checkpoints at every evaluation.

---

## 8. Locked V13 100% GPU-Resident Zero-Cache NVIDIA (`A100 40/80GB` / `Colab G4 96GB`) Recipe (`6,041 tok/s` Peak, `28.82 GiB` VRAM, `85.06%` `262k` Top-5)

*Scripts:* [colab_nvidia/odm_gemma4_e2b_g4.py](colab_nvidia/odm_gemma4_e2b_g4.py), [colab_nvidia/distill_gemma4_e2b_g4.py](colab_nvidia/distill_gemma4_e2b_g4.py), [colab_nvidia/ODM_Gemma4_E2B_V13_Colab_G4.ipynb](colab_nvidia/ODM_Gemma4_E2B_V13_Colab_G4.ipynb)

1. **100% GPU-Resident Footprint Inside `28.82 GiB` on `A100-SXM4-40GB` (`39.49 GiB` HBM2e, `10.67 GiB` Free Headroom):**
   - **Teacher + GPU-Resident `INT8` PLE + Pre-Dequantized `BF16` `262k` Shared Vocab:** Guard `FP8` `torch._scaled_mm` automatically on Ampere (`sm_80` → `312 TFLOPS` `BF16` Teacher), promote Teacher's `[262144, 8960]` `INT8` PLE (`2.19 GiB`) to HBM2e (`0.04 ms` `torch.unique` gather, `0` PCIe), and pre-dequantize `[262144, 1536]` shared vocab (`0.75 GiB` `BF16`, `promote_shared_vocab_to_bf16_inplace`) to eliminate `16×` per-step `INT8 → BF16` dequant passes.
   - **`cached_35` Arena (`3.36 GiB`) + `70` Native NVIDIA CUDA Graphs + `grad_ckpt="all"` + `mb=32, ga=2` (`32,768 tok/step`):** Unpacks all `35` Monarch layers **once per optimizer step** (`0` duplicate Monarch reconstructions across `ga=2` micro-batches or checkpoint recomputes) while letting the Teacher run fat `32`-sequence (`16,384`-token) `torch.inference_mode()` Tensor-Core batches.
2. **Zero-Sync Fused-Lens GPU Muon (`191 ms/step`) + Pure-`BF16` Monotonic Top-64 Union-KL (`140.8 ms`):**
   - Keep `696.76M` `FP32` Monarch master weights (`2.60 GiB`) and `FP32` Muon momentum (`2.60 GiB`) in VRAM, compute L2 norms with `0`-extra-VRAM `torch.linalg.vector_norm(..., ord=2, dtype=torch.float32)` + `32M`-float chunked momentum updates (`0` `CUDACachingAllocator` flushes), and eliminate all `76` inner-loop `.item()` CPU-GPU pipeline syncs in 5-step Newton-Schulz orthogonalization (`365 → 191 ms`, `219 ms` with live 4-bit QAD).
   - Strip unused `262k` `FP32` `logsumexp` from Union Top-64 discovery (`fast_top64_only_bf16`: `4 × 65,536`-row pure-`BF16` Tensor-Core GEMMs → `533 → 140.8 ms`, `3.79×` faster).
3. **4-Stage Curriculum (`57.644` PPL @ `L=512` / `50.750` @ `L=1024`, `85.06%` Top-5, `0.000` `INT4` Disk Parity):**
   - **Stage 1B (80 steps, cached):** Activation-covariance spectral warm-start (`gemma4_e2b_stage1b_st80_n696762368.pt`).
   - **Stage 1 (150 steps @ `6,966 tok/s`):** Online block-wise hidden alignment (`blk_loss: 0.4604 → 0.1824`, `0` `262k` LM-head overhead).
   - **Stages 2–3 (`Steps 1..3,520` @ `5,560 tok/s`):** `262k` Union-Support TAID ($\alpha_t: 0.450 \to 0.869$) + 5-anchor hidden alignment `(L7, L13, L14, L24, L34)` + On-Policy Student self-rollout GKD every `25` steps.
   - **Stage 4 (`Steps 3,521..4,400` @ `5,257 tok/s`):** Live **ParetoQ (`gamma = 0.92`) + CAKLD Group-64 `INT4` QAD** (`0.000` float diff vs. bit-packed `381.83 MB` `odm_gemma4_e2b_v13_g4_best_int4.pt`).
4. **Multi-Kernel Colab Session Keepalive (`Keepalive v3`):**
   - When running detached subprocesses on Google Colab, REST `GET /api/kernels` alone does **not** advance Jupyter's `last_activity` timestamp, and `colab exec` defaults to a separate CLI kernel while leaving the browser notebook's `/api/sessions` kernel idle. Refresh `runtime_proxy_info` via `list_assignments()` and execute a 1-ms WebSocket ping across **every** `kernel_id` in `/api/kernels` (`ColabRuntime(..., kernel_id=kid)`, `_own_kernel=False`, `stop(shutdown_kernel=False)`) every `115–145s` to sustain uninterrupted `7.7h+` runs.

## Evaluation Principle (V14+ New-Architecture Standard)
- **Correctness Over Similarity:** Weight similarity (cosine) is **only** a quick Warm-Start sanity check—never the success metric. A new architecture does not need teacher-like weights to produce right answers, and high weight similarity does not guarantee correct outputs.
- **How every candidate must be judged:**
  1. **Real generated outputs** side-by-side on concrete prompts (working code, right math, correct facts/reasoning).
  2. **Held-out multi-domain PPL & Top-1 / Top-5 accuracy** on unseen validation text.
  3. **Resource focus:** Iterate only on the active Pure-`BF16` V14 architecture; retired baselines live in `archive/`.

## Active V14 Standalone Pure-`BF16` Pretraining, Chat SFT & Auto-Switching Inference Recipe (`V3b` — `24.5k–26.0k tok/s`)
- **Active Root Files Only (retired V1–V13 scripts & early test JSONs archived in `archive/`):**
  - Model & Auto-Switching On-Demand Inference: `odm_v14_standalone.py`, `odm_v14_standalone_v2.py`, `odm_v14_standalone_v3.py`
  - Pretrainer & Masked Chat SFT (`24.5k–26.0k tok/s`, Dual-GPU Exact-DDP, `8.70–8.89 GiB` VRAM, `45 GiB` Job-Object RAM cap): `pretrain_v14_standalone_v3.py`, `sft_v14_chat.py` (with shared helpers in `pretrain_v14_standalone.py`)
  - Evaluation, Benchmarking & Audit: `eval_v14_standalone.py`, `eval_v14_vs_smollm2_10chat.py`, `bench_v14_vs_hfsmol_inference.py`, `audit_v14_standalone.py`, `pack_v14_full_dataset.py`
- **Mandatory V3b Training Flags & Rules:**
  - `TORCH_BLAS_PREFER_HIPBLASLT=1`, `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:256`
  - `1×/step` cached dense `w_cache` + `PrecastAll` (`bases`, `norms`, shared `embed_bf` cast ONCE/step) + `chunk_tokens=1024` fused analytical CE (keep `1024` for RDNA4 64 MB Infinity Cache!) + `evaluate_5dom_fast` + post-eval `empty_cache()`.
  - Always resume with **both** `--resume <last.pt>` and `--resume_opt <opt.pt>` for exact zero-ramp AdamW continuation.
- **Locked Pure-`BF16` On-Demand Inference Rules (`V14HipGraphGenerator`):**
  - Always load with `V14StandaloneLM.load_standalone_bf16(path, device, inference_bf16=True)` so zero-copy BF16 views avoid duplicate weight buffers (`0.484 GiB` at `B=1`).
  - Use `gen.chat(tokenizer, user_message)` (standard ChatML tags + immediate `<|im_end|>` / EOS stop).
  - **Two-Regime Auto-Switch (`decode_mode="auto"`):**
    - **`B <= 32` (`vector_first` + ROCm HIP Graph):** `0.0 MB` dense layers materialized → **`72.2 tok/s` at `0.484 GiB`** (beats HF `SmolLM2-360M` on both speed `+36%` and VRAM `-37%`).
    - **`B >= 64` (`layer_by_layer` + Native Fused RDNA4 `hiprtc` Unpack Kernel, `hip_v14_fused_unpack.py`):** Compiles a single native `gfx1201` HIP C++ kernel via bundled `hiprtc0715.dll` (zero MSVC/Triton, `.hsaco` disk-cached for `~2 ms` reload), unpacking 1 layer (`19.7 MB`) in **`330 µs`** (`10.40 ms` / 32L = `6.8×` faster than eager!) → hits **`20,089.3 tok/s` at `B=1,024` (`7.238 GiB` — `+20.7%` FASTER & `-781 MB` LESS VRAM than dense HF `SmolLM2-360M`!)** and **`15,693 tok/s` at `B=3,072`** with `kv_dtype="fp8"` (`10.794 GiB`). Keep `prefetch_next_layer=False` as default (with `330 µs/L` fused unpack, 1-layer beats 2-layer prefetch by `2–13%` and saves `19 MiB`).
