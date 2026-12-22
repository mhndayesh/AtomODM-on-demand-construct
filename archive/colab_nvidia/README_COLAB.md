# Gemma-4-12B -> Scaled `1.27 GB` `INT4` ODM V9.1 + `8`-Layer SwiGLU PLE — Standalone NVIDIA Colab (`G4 96GB` / `A100` / `L4`) Suite

This `colab_nvidia/` directory is a **100% standalone, NVIDIA-optimized copy** of the `Gemma-4-12B` On-Demand Construct Model (ODM V9.1 + DeepSeek/Qwen4 SwiGLU `PLE` + Collision-Immune `8`-Head Canonical `Engram`) training & QAT stack. None of the Windows Dual-GPU ROCm scripts in the repository root were modified.

---

## Student + SwiGLU PLE + Canonical Engram Capacity Presets (`--student_preset`)

Because ODM constructs only 2 rolling ping-pong layer slots (`0.90 GiB` fixed scratch) at inference time and keeps the Canonical Engram in `0`-VRAM System RAM, **constructed GEMM shapes (`[30720, 3840]`, `[8192, 3840]`, `[8704, 3840]`) and inference throughput stay virtually identical** across presets while per-layer expressive freedom and factual capacity scale dramatically:

| Preset | Group-64 `INT4` Brain (`vs 20.79 GB` BF16) | Monarch Books (`slide / full / mlp`) | Block Lenses (`attn / gu / down`) | MLP SVD Residuals (`gu / down`) | System-RAM `INT4` Engram (`8` Heads) | DeepSeek / Qwen4 `PLE` Injectors |
|---|---|---|---|---|---|---|
| **`large` (DEFAULT)** | **`1,270.6 MB` (`16.4x` smaller, `2.51B` floats)** | **`K = 8 / 4 / 8`** (`5 / 2 / 6` lyrs/book) | **`b = 16 / 32 / 64`** | **`r = 48 / 96`** | **`136.0 MB`** (`2.10M x 128`, `cat=256`) | **`8` Layers** (`[2,8,14,20,26,32,38,44]`), **Width-6 Conv1D + `60x64` Gate + SwiGLU `768` Adapter (`147.5M` params)** |
| **`xlarge`** | **`1,979.8 MB` (`10.5x` smaller, `3.91B` floats)** | **`K = 10 / 4 / 12`** (`4 / 2 / 4` lyrs/book) | **`b = 16 / 32 / 64`** | **`r = 64 / 128`** | **`204.0 MB`** (`2.10M x 192`, `cat=384`) | **`12` Layers** (`[2,6,10,...,46]`), **Width-6 Conv1D + `60x64` Gate + SwiGLU `1024` Adapter (`294M` params)** |
| **`compact`** *(legacy)* | `620.4 MB` (`33.5x` smaller, `1.22B` floats) | `K = 4 / 2 / 4` (`10 / 4 / 12` lyrs/book) | `b = 8 / 16 / 32` | `r = 16 / 32` | `34.0 MB` (`1.05M x 64`, `cat=128`) | `4` Layers (`[2,14,26,38]`), Width-4 Conv1D + `32x32` Gate + Linear `val_proj` (`100%` Step-100 compatible) |

> **Cross-Session Colab Resume Guarantee:** `--student_preset` defaults deterministically to **`large`** (not hardware-dependent shapes), so you can start training on a **`G4 96GB`** today and resume the exact same Google Drive checkpoint on an **`A100 40GB` or `A100 80GB`** tomorrow with zero shape mismatch!

---

## VRAM-Aware Auto-Detected NVIDIA Hardware Profiles (`--hw_profile auto` with Default `large` Preset)

| Colab GPU | VRAM | Auto-Selected On-GPU Optimizer | Teacher / Student Caching | Concurrent Wave Tokens (`1` Call!) | Backward Call Tokens | Global `tok/step` |
|---|---|---|---|---|---|---|
| **`G4` (`RTX PRO 6000 Blackwell`)** | `96 GB` (`89.4 GiB`) | **`gpu_fp32_mbf16`** (`FP32` master + `BF16` `m,v` in HBM, **`0` PCIe bytes!**) + `cuda` Engram | **48-Layer Student HBM Cache (`0` bwd constructs!)** | **`32,768` tok** (`32 x 1024`, `1` wave/step!) | **`16,384` tok** (`16 x 1024`) | **`32,768`** |
| **`A100 80GB` / `H100 80GB`** | `80 GB` (`79.3 GiB`) | **`gpu_fp32_mbf16`** (`FP32` master + `BF16` `m,v` in HBM, **`0` PCIe bytes!**) + `cuda` Engram | **48-Layer Student HBM Cache (`0` bwd constructs!)** | **`24,576` tok** (`24 x 1024`, `1` wave/step!) | **`8,192` tok** (`8 x 1024`) | **`24,576`** |
| **`A100 40GB` / `G4 48GB`** | `40–48 GB` | **3-Stream Async `gpu_hybrid_fp32`** (`BF16` `m,v` on GPU + streamed pinned `FP32` master) + `0`-VRAM CPU Engram | **Dual-Stream Ping-Pong `W_arena[0/1]` (`construct_stream` overlaps `l+2`/`l-2` + `L47 & L46` `0.00 ms` turnaround!)** | **`12,288` tok** (`12 x 1024`, `2` waves/step) | **`6,144` tok** (`6 x 1024`) | **`24,576`** |
| **`L4 24GB` / `G4 24GB`** | `24 GB` (`22.5 GiB`) | `cpu_fp32` (for `large`) or `gpu_hybrid_fp32` (for `compact`) + `0`-VRAM CPU Engram | **Dual-Stream Ping-Pong `W_arena[0/1]` + `96` `CUDAGraph`s** | **`2,048–4,096` tok** | **`1,024–2,048` tok** | **`16,384`** |

---

## Quick Start Commands on Colab (`G4` or `A100` — Identical Command!)

```bash
# 1. Prep model + canonical map + 12-domain corpus into Google Drive (run once)
python -u distill_gemma4_12b_colab.py \
    --mode prep_data \
    --cache_dir /content/drive/MyDrive/odm_gemma4_12b_colab/cache

# 2. Verify all 7 mathematical invariants + 2.79B-number no-corruption audit (`large` preset)
python -u distill_gemma4_12b_colab.py \
    --mode smoke_audit \
    --student_preset large \
    --cache_dir /content/drive/MyDrive/odm_gemma4_12b_colab/cache \
    --save_dir /content/drive/MyDrive/odm_gemma4_12b_colab/checkpoints

# 3. Train Scaled `large` Student + 8-Layer SwiGLU PLE + 136 MB Engram (auto-detects G4 96GB / A100 80GB / A100 40GB!)
python -u distill_gemma4_12b_colab.py \
    --mode train \
    --student_preset large \
    --hw_profile auto \
    --tag full_colab_v9_1_large \
    --steps 1000 \
    --qat_last_steps 150 \
    --cache_dir /content/drive/MyDrive/odm_gemma4_12b_colab/cache \
    --save_dir /content/drive/MyDrive/odm_gemma4_12b_colab/checkpoints
```

### Legacy Step-100 Dual-GPU Checkpoint Compatibility

If `--resume_2gpu_dir` points to your local Windows Step-100 shards (`compact` preset), the trainer **automatically detects** `compact` from the shard shapes so it resumes cleanly without manual flags.
