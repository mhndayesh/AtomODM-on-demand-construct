# Atom ODC — On-Demand Construct Language Model

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-AtomODC--on--demand--construct-FFD21E?style=for-the-badge)](https://huggingface.co/mhndayesh/AtomODC-on-demand-construct)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-00F0C8?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![Precision: Pure BF16](https://img.shields.io/badge/Precision-Pure_BF16_(Zero_Quantization)-38BDF8?style=for-the-badge)](#)

**`Atom ODC` is a Pure-`BF16` On-Demand Construct Language Model (`169.6 MiB` / `177.9 MB`, Zero Quantization) that constructs each transformer layer on demand in `330 µs` (`7.56×` smaller 32-layer body, `4.07×` smaller standalone vs. `690.1 MiB` / `723.6 MB` Dense `360M`) — saving `518 MiB` VRAM across every batch size, hitting `96.8%` of Same-Engine Dense speed at `B=3,072`, beating Same-Engine Dense by `+89.9%` (`1.90×`) at `B=3,584`, and outperforming standard HF `SmolLM2-360M` by `+20.5%` to `+43.1%` while holding at most 1 layer (`18.75 MiB`) in memory at a time.**

> **Pretrained Weights & Model Card on Hugging Face:** [`mhndayesh/AtomODC-on-demand-construct`](https://huggingface.co/mhndayesh/AtomODC-on-demand-construct) (`atom_odc_500m_chat_sft_bf16.pt` & `atom_odc_500m_base_bf16.pt`, `169.63 MiB` each, Pure `BF16`, zero quantization)

---

## Abstract

Standard LLMs store every transformer layer as a separate dense weight matrix on disk and keep all layers permanently loaded in GPU VRAM (`600.00 MiB` / `629.15 MB` for 32 layers of a 360M model). **`Atom ODC`** replaces all 32 dense layers with **3 shared Pure-`BF16` Master Bases** (`56.25 MiB`, fitting inside a `64 MB` L3 Infinity Cache) plus tiny per-layer learned functions (`8×8` Monarch adapters + folded rank-16 MLP SVD = **`79.38 MiB` total body, `7.56×` smaller in strict unit-matched `MiB`, zero quantization**).

During inference, `Atom ODC` never stores dense layers on disk or permanently in VRAM:
- **Low traffic (`B ≤ 8` fused / `B ≤ 32` non-fused, `BF16` KV):** Computes directly against the 3 shared bases (`0.0 MiB` layers built) inside a single ROCm HIP / CUDA Graph (`76.0 tok/s @ 0.425 GiB`).
- **High traffic (`B > 8` fused):** A custom **native RDNA4 (`gfx1201`) fused HIP C++ kernel** (`atom_odc_fused_hip.py`, compiled at runtime via `hiprtc` with zero external compiler; `atom_odc_fused_triton.py` on NVIDIA CUDA) unpacks **1 layer (`18.75 MiB` / `19.66 MB`) in `330 µs`** (`1` fused kernel per matrix × `4` matrices), serves all concurrent users through it, and immediately overwrites/drops it before moving to the next layer. *(Both fused HIP/Triton and pure-PyTorch non-fused modes are supported in `atom_odc.py` via `use_fused_hip=True/False`, plus `decode_mode="prematerialized_dense"` for apples-to-apples same-engine dense comparisons.)*

### 26-Second Animated Explainer (Normal Dense AI vs. Atom: On-Demand Construction)

https://github.com/user-attachments/assets/84c5f9cf-8ba1-4fd6-a46a-b0a3347ef74f

---

## Bottom Line (1× AMD RX 9070 XT 16 GB, Pure `BF16` Weights, Unified Binary `MiB`)

| Metric | **Atom ODC** | Same-Engine Dense (`690.2 MiB`) | HF `SmolLM2-360M` (`690.1 MiB`) | Bottom Line |
| :--- | :---: | :---: | :---: | :--- |
| **Total Model Size (Pure `BF16`)** | **`169.62 MiB`** (`79.38 MiB` body) | `690.24 MiB` (`600.00 MiB` body) | `690.12 MiB` (`723.6 MB` dec.) | **`4.07×` smaller total (`7.56×` smaller body)** |
| **Live Layers Held in VRAM** | **`0 MiB`** (`B ≤ 8`) / **`18.75 MiB`** (`1`L) | `600.00 MiB` (`32`L resident) | `600.00 MiB` (`32`L resident) | **Constant `-518 MiB` VRAM saved** |
| **Layer Unpack Time (Fused HIP / Triton)** | **`330 µs / layer`** (`10.4 ms` / 32L) | `0 ms` (pre-materialized) | — | **`6.8×` faster** than eager PyTorch (`70.8 ms`) |
| **Single Chat (`B = 1`, `BF16` KV)** | **`76.0 tok/s`** \| **`0.425 GiB`** | `181.8 tok/s` \| `0.929 GiB` | `53.1 tok/s` \| `0.769 GiB` | **`-54.3%` VRAM vs SE & `+43.1%` speed vs HF** |
| **High Concurrency (`B = 1,024`, `BF16` KV)** | **`20,057.0 tok/s`** \| **`7.387 GiB`** | `25,117.4 tok/s` \| `7.893 GiB` | `16,640.4 tok/s` \| `8.019 GiB` | **`+20.5%` vs HF (`+10.3 ms` unpack vs SE)** |
| **1-GPU `BF16` Ceiling (`B = 2,048`, `14.5G`)** | **`13,715.0 tok/s`** \| **`13.653 GiB`** | **OOM** (`>14.16 GiB`) | **OOM** (`>14.43 GiB`) | **Fits `2,048` `BF16` users where Dense OOMs** |
| **High Batch (`B = 3,072`, `FP8` KV\*)** | **`15,542.7 tok/s`** \| **`10.944 GiB`** | `16,063.8 tok/s` \| `11.450 GiB` | `16,807.0 tok/s` \| `11.018 GiB` | **`96.8%` of Same-Engine Dense speed (`-3.2%`)** |
| **WDDM Cliff (`B = 3,584`, `FP8` KV\*, `13.6G`)** | **`11,136.8 tok/s`** \| **`12.631 GiB`** | `5,864.5 tok/s` \| `13.137 GiB` | `16,782.0 tok/s` *(14.5G cap)* | **`+89.9%` (`1.90×`) faster than Same-Engine!** |
| **Zero-Atomic Fused Pretraining** | **`6.190` 5-Dom PPL** (`2.10B` tok) | — | — | **`28.9k tok/s`** (2× 9070 XT) \| **`88.8k tok/s`** (Blackwell) |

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

## Full 3-Way Concurrency Measurements (1× RX 9070 XT 16 GB, `32+128` Tokens, Isolated Subprocesses)

| Concurrency (`B`) | KV Cache | **Atom ODC (`169.6 MiB`)** | **Same-Engine Dense (`690.2 MiB`)** | HF `SmolLM2-360M` (`690.1 MiB`) | Same-Engine VRAM Saved |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `BF16` | **`76.0 tok/s`** \| **`0.425 GiB`** | `181.8 tok/s` \| `0.929 GiB` | `53.1 tok/s` \| `0.769 GiB` | **`-54.3%` (`-516 MiB`)** |
| **`32`** | `BF16` | **`1,765.1 tok/s`** \| **`0.653 GiB`** | `2,287.0 tok/s` \| `1.159 GiB` | — | **`-43.7%` (`-518 MiB`)** |
| **`64`** | `BF16` | **`3,516.9 tok/s`** \| **`0.890 GiB`** | `4,483.4 tok/s` \| `1.394 GiB` | `3,353.0 tok/s` \| `1.215 GiB` | **`-36.2%` (`-516 MiB`)** |
| **`256`** | `BF16` | `11,175.0 tok/s` \| **`2.305 GiB`** | `21,109.1 tok/s` \| `2.811 GiB` | `11,759.4 tok/s` \| `2.574 GiB` | **`-518 MiB`** |
| **`512`** | `BF16` | **`15,923.5 tok/s`** \| **`4.186 GiB`** | `23,850.9 tok/s` \| `4.691 GiB` | `15,475.4 tok/s` \| `4.392 GiB` | **`-517 MiB`** |
| **`1,024`** | `BF16` | **`20,057.0 tok/s`** \| **`7.387 GiB`** | `25,117.4 tok/s` \| `7.893 GiB` | `16,640.4 tok/s` \| `8.019 GiB` | **`-518 MiB`** |
| **`2,048`** | `BF16` *(14.5G cap)* | **`13,715.0 tok/s`** \| **`13.653 GiB`** | **OOM** (`>14.16 GiB`) | **OOM** (`>14.43 GiB`) | **Atom ODC fits!** |
| **`2,048`** | `FP8`\* | `15,298.7 tok/s` \| **`7.572 GiB`** | `16,595.9 tok/s` \| `8.077 GiB` | `16,817.5 tok/s` \| `7.718 GiB` | **`-517 MiB` (`92.2%` SE)** |
| **`3,072`** | `FP8`\* | **`15,542.7 tok/s`** \| **`10.944 GiB`** | `16,063.8 tok/s` \| `11.450 GiB` | `16,807.0 tok/s` \| `11.018 GiB` | **`-518 MiB` (`96.8%` SE)** |
| **`3,584`** | `FP8`\* *(13.6G WDDM)* | **`11,136.8 tok/s`** \| **`12.631 GiB`** | `5,864.5 tok/s` \| `13.137 GiB` | `16,782.0 tok/s` *(14.5G)* | **`+89.9%` (`1.90×`) vs SE!** |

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
