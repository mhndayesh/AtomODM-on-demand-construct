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
