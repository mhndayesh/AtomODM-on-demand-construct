# Atom ODC — On-Demand Construct Language Model

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-AtomODC--on--demand--construct-FFD21E?style=for-the-badge)](https://huggingface.co/mhndayesh/AtomODC-on-demand-construct)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-00F0C8?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![Precision: Pure BF16](https://img.shields.io/badge/Precision-Pure_BF16_(Zero_Quantization)-38BDF8?style=for-the-badge)](#)

**`Atom ODC` is a 100% Teacher-Free, Pure-`BF16` Language Model (`169.6 MB`, Zero Quantization) that constructs each transformer layer on demand in `330 µs` — beating dense `SmolLM2-360M` (`724 MB`) on BOTH speed (`+20.7%` to `+36%`) AND VRAM (`-781 MB` / `-37%`) while holding only 1 layer (`19.7 MB`) in memory at a time.**

> **Pretrained Weights & Model Card on Hugging Face:** [`mhndayesh/AtomODC-on-demand-construct`](https://huggingface.co/mhndayesh/AtomODC-on-demand-construct) (`atom_odc_500m_chat_sft_bf16.pt` & `atom_odc_500m_base_bf16.pt`, `169.63 MB` each, Pure `BF16`, zero quantization)

---

## Abstract

Standard LLMs store every transformer layer as a separate dense weight matrix on disk and keep all layers permanently loaded in GPU VRAM (`630 MB` for 32 layers of a 360M model). **`Atom ODC`** replaces all 32 dense layers with **3 shared Pure-`BF16` Master Bases** plus tiny per-layer learned functions (`8×8` Monarch adapters + folded rank-16 MLP SVD = **`79.38 MB` total body, `7.94×` smaller, zero quantization**).

During inference, `Atom ODC` never stores dense layers on disk or permanently in VRAM:
- **Low traffic (`B ≤ 32`, `BF16` KV):** Computes directly against the 3 shared bases (`0.0 MB` layers built) inside a single ROCm HIP Graph.
- **High traffic (`B > 32`):** A custom **native RDNA4 (`gfx1201`) fused HIP C++ kernel** (`atom_odc_fused_hip.py`, compiled at runtime via `hiprtc` with zero external compiler) unpacks **1 layer (`19.7 MB`) in `330 µs`** (`1` fused kernel per matrix × `4` matrices), serves all concurrent users through it, and immediately overwrites/drops it before moving to the next layer. *(Both fused HIP and pure-PyTorch non-fused modes are supported in `atom_odc.py` via `use_fused_hip=True/False`.)*

### 26-Second Animated Explainer (Normal Dense AI vs. Atom: On-Demand Construction)

https://github.com/user-attachments/assets/84c5f9cf-8ba1-4fd6-a46a-b0a3347ef74f

---

## Bottom Line (1× AMD RX 9070 XT 16 GB, Pure `BF16` Weights)

| Metric | **Atom ODC** | HF `SmolLM2-360M-Instruct` (Dense) | Bottom Line |
| :--- | :---: | :---: | :--- |
| **Total Model Size (Disk / Weights)** | **`169.6 MB`** (`79.4 MB` 32-layer body) | `724.0 MB` (`630.0 MB` 32-layer body) | **`4.3×` smaller total (`7.94×` smaller body)** |
| **Live Layers Held in VRAM** | **`0 MB`** (`B ≤ 32`) / **`19.7 MB`** (`1` layer) | `630.0 MB` (all `32` layers always resident) | **Never holds multi-layer dense weights** |
| **Layer Unpack Time (Fused HIP)** | **`330 µs / layer`** (`10.4 ms` / 32 layers) | — | **`6.8×` faster** than non-fused PyTorch (`70.8 ms`) |
| **Single Chat (`B = 1`, `BF16` KV)** | **`72.2 tok/s`** \| **`0.484 GiB` VRAM** | `53.1 tok/s` \| `0.769 GiB` VRAM | **`+36%` faster & `-37%` less VRAM** |
| **High Concurrency (`B = 1,024`, `BF16` KV)** | **`20,089.3 tok/s`** \| **`7.238 GiB` VRAM** | `16,640.4 tok/s` \| `8.019 GiB` VRAM | **`+20.7%` faster & `-781 MB` less VRAM** |
| **1-GPU `BF16` Ceiling (`B = 2,048`)** | **`13,715.0 tok/s`** \| **`13.653 GiB`** (**PASS**) | **OOM** (even w/ chunked static KV) | **Fits `2,048` users where dense OOMs** |
| **Max 1-GPU Concurrency (`B = 3,584`, `FP8` KV\*)** | **`15,384.9 tok/s`** \| **`12.480 GiB`** | `16,782.0 tok/s` \| `12.705 GiB` | **`15,693 tok/s` peak @ `B=3,072`, less VRAM** |
| **From-Scratch Training (`500M` tok + Chat SFT)** | **`7.617` Val PPL** \| **`7.723` Chat PPL** | `4,000,000M` (4T) tokens | **`24.5k–26.0k tok/s`** (2× RX 9070 XT, 0 Teacher) |

*\*Note: For `B >= 2,048` under the `13.6 GiB` WDDM-safe cap, **both** models switched KV cache to **8-bit `FP8 E4M3`** (`3.125 MB/user`). Model weights stay 100% pure `BF16`.*

---

## How It Works (Architecture Visuals)

### 1. On-Demand Layer Construction (1 Layer at a Time)

![Atom ODC — On-Demand Layer Construction](assets/arch_on_demand_construction.png)

**Reconstruction Equation** (per matrix bank; `U_l V_l` applied on MLP `gu`/`dn` banks with `r = 16`):

$$W_l = A_l \Big(\sum_{k=1}^{3} \alpha_{l,k} B_k\Big) B_l^\top + C_l \,\mathrm{roll}\!\Big(\sum_{k=1}^{3} \beta_{l,k} B_k\Big) D_l^\top + U_l V_l, \qquad A_l = I + \Delta_{A,l}, \; B_l = I + \Delta_{B,l}$$

### 2. Automatic Two-Regime Inference Engine (`AtomODCGenerator`)

![Atom ODC — Automatic Two-Regime Inference Engine](assets/arch_two_regime_engine.png)

---

## Full Concurrency Measurements (1× RX 9070 XT 16 GB, `160` Tokens)

| Concurrency (`B`) | KV Cache | **Atom ODC Fused HIP (`169.6 MB`)** | HF `SmolLM2-360M` (`724 MB`) | VRAM Saved |
| :---: | :---: | :---: | :---: | :---: |
| **`1`** | `BF16` | **`72.2 tok/s`** \| `13.85 ms` \| **`0.484 GiB`** | `53.1 tok/s` \| `18.83 ms` \| `0.769 GiB` | **`-37.1%`** |
| **`64`** | `BF16` | **`3,641.6 tok/s`** \| `17.57 ms` \| **`0.740 GiB`** | `3,353.0 tok/s` \| `19.09 ms` \| `1.215 GiB` | **`-39.1%`** |
| **`256`** | `BF16` | `11,182.4 tok/s` \| `22.89 ms` \| **`2.155 GiB`** | `11,759.4 tok/s` \| `21.77 ms` \| `2.574 GiB` | **`-419 MB`** |
| **`512`** | `BF16` | **`15,948.4 tok/s`** \| `32.10 ms` \| **`4.036 GiB`** | `15,475.4 tok/s` \| `33.08 ms` \| `4.392 GiB` | **`-356 MB`** |
| **`1,024`** | `BF16` | **`20,089.3 tok/s`** \| `50.97 ms` \| **`7.238 GiB`** | `16,640.4 tok/s` \| `61.54 ms` \| `8.019 GiB` | **`-781 MB`** |
| **`2,048`** | `BF16` *(14.5 GiB cap)* | **`13,715.0 tok/s`** \| `149.33 ms` \| **`13.653 GiB`** | **OOM** (`>14.43 GiB` cap) | **Atom ODC fits!** |
| **`2,048`** | `FP8`\* | `15,287.4 tok/s` \| `133.97 ms` \| **`7.422 GiB`** | `16,817.5 tok/s` \| `121.78 ms` \| `7.718 GiB` | **`-296 MB`** |
| **`3,072`** | `FP8`\* | **`15,693.1 tok/s`** \| `195.75 ms` \| **`10.794 GiB`** | `16,807.0 tok/s` \| `182.78 ms` \| `11.018 GiB` | **`-224 MB`** |
| **`3,584`** | `FP8`\* | **`15,384.9 tok/s`** \| `232.96 ms` \| **`12.480 GiB`** | `16,782.0 tok/s` \| `213.56 ms` \| `12.705 GiB` | **`-225 MB`** |

---

## Quick Start (NVIDIA CUDA & AMD ROCm)

> **Running Note — Fused Kernel Works Best:** Always keep the fused unpack kernel enabled (`use_fused_hip=True`, default) for maximum throughput — it cuts layer unpacking by **`6.8×`** (`2,208 µs → 330 µs/layer`) and automatically selects **`atom_odc_fused_triton.py`** on **NVIDIA CUDA / Linux** or **`atom_odc_fused_hip.py`** on **AMD ROCm**, falling back cleanly to pure PyTorch if neither is available.

### 1. Run Chat / Benchmark Anywhere (NVIDIA CUDA or AMD ROCm — Auto-Downloads Weights)
```bash
pip install -r requirements.txt
# Interactive chat (auto-downloads 169.6 MB pure-BF16 checkpoint from Hugging Face)
python run_chat.py

# Quick B=1 & B=64 speed + VRAM benchmark on your GPU
python run_chat.py --bench
```

### 2. Standard NVIDIA CUDA Training Pipeline (RTX 30/40/50, L4, A100, H100, Colab)
```bash
# Optional: install triton for the fused NVIDIA unpack kernel (included with PyTorch on Linux)
# Single-GPU smoke test or full pretraining / fine-tuning on any uint16 token .bin memmap:
python training/train_nvidia.py --smoke
python training/train_nvidia.py --data_bin /path/to/tokens.bin --steps 15260 --mb 4 --ga 4 --seq_len 1024 --lr 1e-3

# Multi-GPU NVIDIA NCCL DDP (e.g. 4 GPUs):
torchrun --nproc_per_node=4 training/train_nvidia.py --data_bin /path/to/tokens.bin --steps 15260 --mb 4 --ga 2
```

### 3. Original AMD ROCm (`gfx1201` Dual RX 9070 XT) Training Pipeline
```powershell
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:PYTORCH_HIP_ALLOC_CONF = "garbage_collection_threshold:0.9,max_split_size_mb:256"

# Pack 13 local domains into 2.41B-token zero-RAM uint16 NVMe memmap
python training/pack_dataset.py

# Full Dual-GPU Exact-DDP Pretraining (24.5k tok/s, 8.89 GiB VRAM/GPU)
python training/pretrain.py --name v14_full_standalone_500m --gpus 2 --steps 15260 --eval_every 500 --mb 4 --ga 4 --seq_len 1024 --lr 1e-3 --base_lr_mult 0.5

# Masked ChatML SFT (24k clean chats, 26.0k tok/s)
python training/sft_chat.py --steps 750 --eval_every 150 --mb 8 --ga 4 --lr 1.5e-4
```

---

## Clean Repository Structure

| Folder / Root | Contents |
| :--- | :--- |
| **Root (Core `Atom ODC` — AMD, NVIDIA & Non-Fused)** | [`atom_odc.py`](atom_odc.py) *(core model + auto-dispatch engine)*, [`atom_odc_fused_hip.py`](atom_odc_fused_hip.py) *(AMD RDNA4 `hiprtc` fused kernel)*, [`atom_odc_fused_triton.py`](atom_odc_fused_triton.py) *(NVIDIA CUDA / Linux Triton fused kernel)*, [`run_chat.py`](run_chat.py) *(1-command chat & bench runner)*, [`requirements.txt`](requirements.txt) |
| **[`training/`](training/)** | [`train_nvidia.py`](training/train_nvidia.py) *(standard NVIDIA CUDA single/multi-GPU DDP)*, [`pretrain.py`](training/pretrain.py) *(AMD ROCm Dual-GPU)*, [`sft_chat.py`](training/sft_chat.py), [`pack_dataset.py`](training/pack_dataset.py), [`atom_odc_train_v2.py`](training/atom_odc_train_v2.py), [`atom_odc_train_v3.py`](training/atom_odc_train_v3.py), [`pretrain_common.py`](training/pretrain_common.py) |
| **[`benchmarks/`](benchmarks/)** | [`audit_v14_standalone.py`](benchmarks/audit_v14_standalone.py), [`eval_v14_standalone.py`](benchmarks/eval_v14_standalone.py), [`eval_v14_vs_smollm2_10chat.py`](benchmarks/eval_v14_vs_smollm2_10chat.py), [`bench_v14_vs_hfsmol_inference.py`](benchmarks/bench_v14_vs_hfsmol_inference.py), [`bench_v14_vs_hfsmol_kv8.py`](benchmarks/bench_v14_vs_hfsmol_kv8.py) |
| **[`audits/`](audits/)** | All verified audit, chat duel & concurrency benchmark JSONs |
| **[`assets/`](assets/)** | [`arch_on_demand_construction.png`](assets/arch_on_demand_construction.png), [`arch_two_regime_engine.png`](assets/arch_two_regime_engine.png) |
| **[`docs/`](docs/)** | [`TRAINING_RECIPE.md`](docs/TRAINING_RECIPE.md), [`CHAIN_OF_THOUGHTS.md`](docs/CHAIN_OF_THOUGHTS.md), [`ISSUES_AND_FIXES.md`](docs/ISSUES_AND_FIXES.md) |
| **[`archive/`](archive/)** | Full historical research archive (`V1–V13` scripts, `colab_nvidia/`, `CHAIN_OF_THOUGHTS_V1_TO_V13.md`, `TRAINING_RECIPE_V1_TO_V13.md`, `ISSUES_AND_FIXES_V1_TO_V12.md`, `REPORT.md`, `PAPER_DRAFT.md`) |
