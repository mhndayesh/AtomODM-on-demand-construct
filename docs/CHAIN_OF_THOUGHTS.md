# Atom ODC — Architecture & Engineering Chain of Thoughts

> **Scope:** Complete decision tree for the active **`Atom ODC` (Atom On-Demand Construct)** Pure-`BF16` architecture (`Math Proof → SmolLM2 BF16 Shootout → Standalone 500M Pretraining → Training Speedups → ChatML SFT → Zero-Copy & Auto-Switching Inference → 8-Bit FP8 KV → Native Fused RDNA4 hiprtc Unpack Kernel`).
> For the earlier **`V1–V13`** research journey (`Qwen3-0.6B`, `Gemma-4-12B`, `Gemma-4-E2B`, `INT4` QAT/QAD, Engram/PLE), see [`archive/CHAIN_OF_THOUGHTS_V1_TO_V13.md`](../archive/CHAIN_OF_THOUGHTS_V1_TO_V13.md).

---

## 1. Core Hypothesis: Pure-`BF16` Shared Master Bases + Per-Layer Learned Functional Reconstruction (`FuncGen`)
- **Problem Diagnosed in V13:** Hard-assigned `INT4` shared books (`21×` compression) hit a hard factual/algebra capacity wall because 4-bit rounding noise on a shared book echoes across every layer using it, and layers cannot blend across books.
- **V14 Idea:** Store a small bank of **high-precision Pure-`BF16` Shared Master Base Sets (`K = 3`, zero quantization)** plus **per-layer learned functions** $f_l(B_1, B_2, B_3)$ that construct full-precision `BF16` layers on demand (`0` dense layers stored on disk or persistently in VRAM):
  $$W_l = A_l \Big(\sum_{k=1}^{3} \alpha_{l,k} B_k\Big) B_l^\top + C_l \,\mathrm{roll}\!\Big(\sum_{k=1}^{3} \beta_{l,k} B_k\Big) D_l^\top + U_l V_l$$
- **Core Evaluation Principle (Correctness Over Similarity):** Weight similarity (cosine) is used **only** as a Warm-Start sanity check — **real output correctness** + **held-out PPL** are the sole true metrics.

## 2. Phase 1 & Phase 2 Proofs (`SmolLM2-360M` Pure-`BF16` Shootout)
- **Phase 1 Math & Capacity Stress-Test (`archive/bench_funcgen_math_stress.py`):**
  - On 32-layer spectral reconstruction: 3-Base `BF16` Soft-Mix cut relative error `-15.0%` and singular-value error `-26.3%` vs hard 4-book `INT4`.
  - On 4,096 uncompressible random facts: Hard 4-book `INT4` stalled at `45.26%` recall; 3-Base `BF16` Soft-Mix achieved **`100.00%` exact recall (`4,096 / 4,096`)**.
- **Phase 2 Pure-`BF16` Architecture Shootout (`archive/bench_smollm2_bf16_funcgen.py`):**
  - **Winner:** **Scalar 3-Base Soft-Mix + `8×8` Monarch Adapters + Folded `r = 16` Per-Layer MLP SVD** (`79.38 MB` body = `7.94×` smaller than `630 MB` dense) beat Per-Block Mix (`70.0` PPL) and Non-Zero Hadamard (`111.1` PPL), reaching `54.4` PPL cleanly.

## 3. Standalone Teacher-Free `500M`-Token Pretraining (`V1 → V2 → V3b`)
- **100% Teacher-Free Standalone Model ([`odm_v14_standalone.py`](odm_v14_standalone.py)):**
  - Total standalone `.pt` = **`169.63 MB`** (`79.38 MB` 32-layer body + `90.00 MB` tied embeddings + `0.25 MB` RMSNorms).
  - Packed all `5.80 GB` (13 local domains) into **`2,408,187,179` `uint16` tokens** (`4.59 GB` NVMe `np.memmap`, [`pack_v14_full_dataset.py`](pack_v14_full_dataset.py)).
- **Pre-Flight & Progressive Numerical Audits:**
  - **Pre-Flight (`7/7 PASS`, [`v14_preflight_audit.json`](v14_preflight_audit.json)):** `ce_diff = 0.00`, `h_grad_cos = 1.000000`, `40/40` live params (`Dead = 0, NaN = 0`), `0.000000` BF16 reload diff, `32/32` HIP-Graph token parity.
  - **Test 1 → Fixed Residual Explosion:** Internal X-Ray caught residual RMS growing `2.4 → 138.2`. Adding **Gemma-style Sandwich Post-Sublayer RMSNorms (`1/sqrt(32)`) + Per-Head QK-Norm** slashed L31 RMS **`18×` (`138.2 → 3.81` at Step `15,260`)**.
  - **Test 3 → Fixed HIP-Graph QK-Norm:** Applying `F.rms_norm` on contiguous `[B, S, H, hd]` before `.transpose(1, 2)` eliminated `hipErrorLaunchFailure` inside HIP Graph capture.
- **Training Engine Speed Evolution (`13,386 → 24,537 tok/s`, `+83%`, `8.89 GiB` VRAM/GPU):**
  - **V1 (`Steps 0 → 6,000`):** `13,386 tok/s`, `5Dom PPL` dropped `52.02 → 10.438`. Bottlenecked by `256` layer rebuilds/step (`32L × 2 ckpt × 4 ga`).
  - **V2 (`Step 6,000 → 7,000`):** Added `1×/step` step-local cached dense `w_cache` + single chain-rule build-backward + fused analytical CE+z-loss → **`21,535 tok/s` (`+61%`)**, `CrossGPU_Diff = 0.00e+00`, `reload_diff = 0.0`.
  - **V3b (`Step 7,000 → 15,260`, [`pretrain_v14_standalone_v3.py`](pretrain_v14_standalone_v3.py)):** Fixed 3 missing V2 pre-casts (`PrecastAll`: `bases`, `norms`, shared `embed_bf` cast ONCE/step), kept `chunk_tokens = 1024` (RDNA4 64 MB Infinity Cache sweet spot; `2048` regressed), added `evaluate_5dom_fast` (`1×` build/eval) + post-eval `empty_cache()` + exact `--resume_opt` → **`24,537 tok/s` (`+83%` over V1)**!
- **Final `500.04M`-Token Result (`Step 15,260`, [`v14_full_standalone_500m_audit.json`](v14_full_standalone_500m_audit.json)):**
  - **`7.617` 5-Domain Val PPL** (`opencode = 2.286`, `openmath = 2.761`, `smoltalk = 5.763`, `cosmopedia = 19.165`, `fineweb = 36.773`), `RMS = [0.33, 0.77, 3.81]`, `SVD_gu = 40.6%`, `CrossGPU_Diff = 0.00e+00`, `NaN = 0`.

## 4. Assistant-Only Masked ChatML SFT ([`sft_v14_chat.py`](sft_v14_chat.py))
- Curated `24,000` clean everyday conversations (`12k` SmolTalk + `6k` OpenHermes 2.5 + `6k` Tulu3; code dumps & false refusals filtered out) formatted with standard `<|im_start|>system/user/assistant ... <|im_end|>` tags and assistant-only loss masking (including `<|im_end|>` stop tokens).
- Ran `750` Dual-GPU V3b steps (`26,060 tok/s`, `8.70 GiB` VRAM/GPU, `NaN = 0`): **Chat-Val PPL dropped monotonically `8.347 → 7.723`** ([`v14_chat_sft_audit.json`](v14_chat_sft_audit.json)).
- Built `V14HipGraphGenerator.chat()` + `stop_token_ids` directly into `odm_v14_standalone.py`: eliminated false refusal on Prompt #7 and achieved clean natural `<|im_end|>` stops ([`v14_chat_sft_vs_smollm2_10chat_duel.json`](v14_chat_sft_vs_smollm2_10chat_duel.json)).

## 5. Inference Evolution: Zero-Copy → Two-Regime Auto-Switch → 8-Bit FP8 KV → Native Fused RDNA4 `hiprtc` Unpack Kernel (`20,089 tok/s`!)
1. **Zero-Copy Pure-`BF16` Inference (`0.844 → 0.484 GiB` at `B = 1`):** Removed duplicate `_bases_bf` and `emb_bf` copies via `inference_bf16=True` + zero-copy `.view()`. At `B = 1`, **V14 beat HF `SmolLM2-360M` on both speed (`72.2` vs `53.1 tok/s`, `+36%`) and VRAM (`0.484` vs `0.769 GiB`, `-37%`)**.
2. **Two-Regime Auto-Switch (`B <= 32` Vector-First / `B >= 64` 1-Layer-At-A-Time):** Caught `vector_first` hitting a `6×`-FLOP wall and HIP-Graph pool bloat at `B = 512..1,024`. Switching `B >= 64` to strictly **1-layer-at-a-time on-demand build (`19.7 MB` temp, dropped immediately)** + `512`-user chunked prefill cut VRAM **below HF `SmolLM2-360M` at every batch size** and let **V14 PASS `B = 2,048` on 1 GPU (`13,715 tok/s`, `13.653 GiB`) where HF `SmolLM2-360M` OOM'd even with the exact same chunked static KV!**
3. **8-Bit (`FP8 E4M3`) KV Cache (`kv_dtype="fp8"`, [`bench_v14_vs_hfsmol_kv8.py`](bench_v14_vs_hfsmol_kv8.py)):** Halved KV cache (`6.25 → 3.125 MB/user`) with `1,024`-user chunked SDPA dequant under the `13.6 GiB` WDDM-safe cap, unlocking **`3,584` simultaneous conversations on 1× 16 GB GPU** while keeping model weights 100% pure `BF16`.
4. **Native Fused RDNA4 (`gfx1201`) HIP C++ Unpack Kernel ([`hip_v14_fused_unpack.py`](hip_v14_fused_unpack.py), [`v14_fused_hip_4mode_bench.json`](v14_fused_hip_4mode_bench.json)) `[HISTORIC WIN]`:**
   - Compiled a single fused HIP C++ kernel directly from Python via AMD's bundled `hiprtc0715.dll` + `.hsaco` disk cache (`~2 ms` reload, zero Visual Studio/Triton), collapsing unpack latency **`6.8×`**: **`2,208 µs → 330 µs/layer`** (**`70.79 ms → 10.40 ms`** for all 32 layers, `cos = 0.999992`, `0.000000` parity).
   - **Result:** **V14 BEATS dense HF `SmolLM2-360M` (`724 MB`) on BOTH speed AND VRAM** at `B = 1` (`+36%` speed, `-37%` VRAM), `B = 64` (`+8.6%` speed, `-39%` VRAM), `B = 512` (`+3.1%` speed, `-356 MB` VRAM), and **`B = 1,024` (`20,089.3` vs `16,640.4 tok/s` = `+20.7%` FASTER & `-781 MB` LESS VRAM!)** — and hits **`15,693 tok/s` at `B = 3,072`** (`10.794 GiB`, `fp8` KV).
5. **Prefetch-Ahead Analysis (`prefetch_next_layer=True` optional flag):** Verified bit-exact `0.000000` parity (`+19 MiB` VRAM), but with `330 µs/layer` fused unpack on a single already-saturated GPU, 64 cross-stream WDDM event syncs cost more than `0.33 ms/layer` — proving **strictly 1-layer-at-a-time (`19.7 MB` live) + fused HIP unpack** is both the **fastest** and **lowest-VRAM** single-GPU design!
