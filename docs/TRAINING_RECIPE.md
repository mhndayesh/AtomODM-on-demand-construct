# ODM `V14 Standalone` — Windows ROCm Dual RX 9070 XT Training, SFT & Fused-HIP Inference Recipe

> **Scope:** Latest **`ODM V14 Standalone` Pure-`BF16` (`V3b` + Chat SFT + Native Fused RDNA4 `hiprtc` Unpack Kernel)** recipe only. For the full historical `V1–V13` recipes (`Qwen3-0.6B`, `Gemma-4-12B`, `Gemma-4-E2B`, Colab A100/G4), see [`archive/TRAINING_RECIPE_V1_TO_V13.md`](../archive/TRAINING_RECIPE_V1_TO_V13.md).

---

## 1. Mandatory Windows ROCm (`gfx1201`) Hardware Safety & Performance Invariants
1. **Unlock RDNA4 WMMA Matrix Cores (`17×` Speedup):**
   - Always set `TORCH_BLAS_PREFER_HIPBLASLT=1` in every training, eval, and inference process.
2. **Zero Multi-Threaded 2-GPU / Zero P2P:**
   - Never share 2 GPUs in one Python process or use direct GPU-to-GPU P2P copies on Windows ROCm. Always spawn two isolated single-GPU processes (`HIP_VISIBLE_DEVICES=0` and `1`) under a Windows `OwnedJob` (`KILL_ON_JOB_CLOSE`) communicating via host shared-memory (`multiprocessing.shared_memory`).
3. **Windows WDDM VRAM & Host RAM Caps:**
   - Keep allocator caps strictly below Windows WDDM's `~13.8 GiB` eviction cliff (`<= 13.6 GiB` on non-display GPU 0, `<= 11.5–13.0 GiB` on Display GPU 1) with `PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:256`.
   - Enforce a `45 GiB` Win32 Job-Object RAM hard cap on training jobs, use `np.memmap` (`uint16`) + bounded `<= 2`-batch pinned prefetcher, and never use `save_on_cpu()`.
4. **Native RDNA4 (`gfx1201`) Runtime HIP C++ Kernel Fusion (No Visual Studio / No Triton Needed):**
   - PyTorch Windows ROCm bundles `hiprtc0715.dll` and `amdhip64_7.dll` inside `<venv>\Lib\site-packages\_rocm_sdk_core\bin`. Compile custom header-free HIP C++ kernels at runtime via `ctypes` (`--offload-arch=gfx1201 -O3`), cache the `.hsaco` binary on disk (`.hip_cache/`, `~2 ms` reload), and launch directly onto PyTorch's `tensor.data_ptr()` + `torch.cuda.current_stream().cuda_stream`.

---

## 2. Pretraining & Chat SFT Recipe (`V3b` — `24.5k–26.0k tok/s`, `8.70–8.89 GiB` VRAM/GPU)
- **Model (`odm_v14_standalone.py`, `169.63 MB` Pure `BF16`):**
  - `32` layers, `d = 960`, `d_ff = 2,560`, `15` Q / `5` KV heads (`hd = 64`), `vocab = 49,152` (tied `embed_tokens`/`lm_head`), `K = 3` shared Pure-`BF16` Master Bases, `8×8` Monarch adapters (`dA, dB, C, D`), folded `r = 16` MLP SVD (`gu`/`dn`), Gemma-style Sandwich Post-Sublayer RMSNorms (init `1/sqrt(32)`), and Per-Head QK-Norm.
- **V3b Pure-`BF16` Training Optimizations (`odm_v14_standalone_v3.py`, `pretrain_v14_standalone_v3.py`):**
  - `1×/step` step-local cached dense `w_cache` + exact single chain-rule build-backward (cuts `256` layer rebuilds/step → `32` fwd + `32` bwd; zero drift from exact math).
  - `PrecastAll`: pre-cast `bases`, all 7 `norms`, and shared `embed_bf` ONCE per optimizer step.
  - Fused analytical CE + z-loss with **`chunk_tokens = 1024`** (fits RDNA4's `64 MB` Infinity Cache; do NOT increase to `2048`).
  - `evaluate_5dom_fast` (`1×` build/eval) + post-eval `gc.collect(); torch.cuda.empty_cache()`.
  - L3-tiled 20-thread Exact-DDP sync (`CrossGPU_Diff = 0.00e+00`) + stateful `opt.pt` (`--resume <last.pt> --resume_opt <opt.pt>` for exact zero-ramp continuation).
- **Masked ChatML SFT (`sft_v14_chat.py`):**
  - Curates `24,000` clean everyday conversations (`12k` SmolTalk + `6k` OpenHermes 2.5 + `6k` Tulu3; code dumps & false refusals filtered out) formatted with `<|im_start|>system/user/assistant ... <|im_end|>` and **assistant-only loss masking** (including `<|im_end|>` stop tokens).
  - Runs `750` steps (`mb=8, ga=4, L=512, lr=1.5e-4`) at `26,060 tok/s`, `8.70 GiB` VRAM/GPU → Chat-Val PPL **`8.347 → 7.723`**.

---

## 3. Pure-`BF16` On-Demand Inference Recipe (`V14HipGraphGenerator` + `hip_v14_fused_unpack.py`)
- **Always load with `V14StandaloneLM.load_standalone_bf16(path, device, inference_bf16=True)`** so zero-copy BF16 views avoid duplicate weight buffers (`0.484 GiB` at `B = 1`).
- **Chat with `gen.chat(tokenizer, user_message)`** for standard ChatML tags and immediate `<|im_end|>` / EOS stopping.
- **Two-Regime Auto-Switch (`decode_mode="auto"`, `use_fused_hip=True`, `prefetch_next_layer=False`):**
  - **`B <= 32` (`vector_first` + ROCm HIP Graph):** `0.0 MB` dense layers materialized → **`72.2 tok/s` at `0.484 GiB`** (`+36%` faster & `-37%` less VRAM than dense `SmolLM2-360M`).
  - **`B >= 64` (`layer_by_layer` + Native Fused `hiprtc` Unpack Kernel, `330 µs/layer`):** Builds strictly **1 layer (`19.7 MB`) at a time** into reusable scratch buffers, runs all `B` distinct conversations through it via WMMA GEMMs (with `512`-user chunked prefill), and overwrites/drops it immediately → **`20,089.3 tok/s` at `B = 1,024` (`7.238 GiB`, `+20.7%` faster & `-781 MB` less VRAM than dense `SmolLM2-360M`!)**.
  - **Optional `kv_dtype="fp8"` (`torch.float8_e4m3fn`, `3.125 MB/user`):** Halves KV cache with `1,024`-user chunked SDPA dequant to reach **`3,584` simultaneous users on 1× 16 GB GPU** (`15,693 tok/s` peak at `B = 3,072`, `10.794 GiB`).
  - **Keep `prefetch_next_layer=False` as default:** With `330 µs/layer` fused unpack, 1-layer sequential beats 2-layer cross-stream prefetch on every batch size (`2–13%` faster, `-19 MiB` less VRAM) because 64 WDDM cross-stream event syncs cost more than `0.33 ms/layer` on a single saturated GPU.

---

## 4. Evaluation Principle (Correctness Over Similarity)
- **Weight cosine similarity is only a Warm-Start sanity check — never the success metric.**
- Judge every model on: (1) **real generated outputs** (correct facts, runnable code, right math, clean `<|im_end|>` stopping), (2) **held-out multi-domain PPL**, and (3) **measured VRAM, throughput, and numerical integrity (`NaN = 0`, `reload_diff = 0.0`)**.
