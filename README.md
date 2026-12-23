# Atom ODC — Build AI Layers Only When You Need Them

[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-AtomODC-FFD21E?style=for-the-badge)](https://huggingface.co/mhndayesh/AtomODC-on-demand-construct)
[![Read Paper PDF](https://img.shields.io/badge/Paper-ODC_Architecture_PDF-0891B2?style=for-the-badge)](docs/ODC_Architecture_Paper.pdf)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-00F0C8?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)

> **⚠️ Architecture Proof-of-Concept (Not a Production Model):**  
> `Atom ODC (360M)` is a research proof-of-concept trained on **`3B` tokens** to validate the **On-Demand Layer Construction (ODC)** architecture, fused GPU kernels, and VRAM savings (for reference, `SmolLM2-360M` was trained on `4,000B` tokens). Judge it as an architecture & systems study, not a production chatbot.

**Normal AI models keep every single layer loaded in GPU memory — even though 97% of them sit completely idle at any moment.**

**On-Demand Layer Construction (ODC)** flips that around. Instead of storing 32 heavy layers, it stores **3 small shared building blocks** plus tiny per-layer recipes. When you send a prompt, it builds **one layer at a time**, runs your prompt through it, dissolves it, and builds the next one.

### Why It Matters (In Plain English)
- **7.5× smaller model layers — with ZERO quantization:** Full `BF16` precision (no 4-bit quality loss), and you can still stack quantization on top later for even more savings.
- **No more GPU memory waste:** Holds **0 or 1 layer** in VRAM instead of all 32 — leaving way more room for concurrent users and avoiding slow system-RAM spillover.
- **Runs on both NVIDIA and AMD GPUs:** Works out of the box with fast custom GPU kernels (and falls back cleanly to standard PyTorch/CPU).

### Watch the 26-Second Animated Explainer

https://github.com/user-attachments/assets/84c5f9cf-8ba1-4fd6-a46a-b0a3347ef74f

### At a Glance (360M Proof-of-Concept on One 16 GB GPU)

| | Normal Dense AI (`360M`) | **Atom ODC (`360M`)** |
| :--- | :---: | :---: |
| **32-Layer Model Body (Full `BF16`)** | `600 MiB` | **`79 MiB` (`7.56×` smaller)** |
| **Total File Size (incl. Embeddings)** | `690 MiB` | **`170 MiB` (`4.07×` smaller)** |
| **Layers Sitting in GPU Memory** | All `32` layers (`600 MiB`) | **`0` to `1` layer (`0–19 MiB`)** |
| **2,048 Simultaneous Users (`BF16` KV)** | Crashes (**OOM**) | **Runs cleanly (`13,700+ tok/s`)** |
| **3,584 Users Near VRAM Limit (`FP8` KV)** | Slows to `5,865 tok/s` | **`11,137 tok/s` (`1.9×` faster)** |

> **What this unlocks at bigger scales *(theoretical architectural projection)*:**
> - A **35B** model (`~65 GiB` dense) shrinks to **`~9 GiB`** — fitting on a single consumer 16–24 GB GPU in full precision.
> - A **250B** model (`~466 GiB` dense) shrinks to **`~60 GiB`** — fitting on one 80–96 GB GPU instead of an 8-GPU server.

### Try It in 2 Commands

```bash
pip install -r requirements.txt
python run_chat.py          # Auto-downloads the 170 MiB model from Hugging Face & starts chat
```

### Paper (`Preprint v1.3`)

> **On-Demand Layer Construction (ODC): Decoupling Persistent Weight Storage from Transient Layer Computation in Transformers**  
> *Mohannad Ayesh (2026)*  
> 📄 **[Read / Download Full Paper PDF (`docs/ODC_Architecture_Paper.pdf`)](docs/ODC_Architecture_Paper.pdf)** &nbsp;|&nbsp; 🤗 **[Weights & Model Card on Hugging Face](https://huggingface.co/mhndayesh/AtomODC-on-demand-construct)**

```bibtex
@misc{ayesh2026odc,
  title={On-Demand Layer Construction (ODC): Decoupling Persistent Weight Storage from Transient Layer Computation in Transformers},
  author={Ayesh, Mohannad},
  year={2026},
  howpublished={\url{https://huggingface.co/mhndayesh/AtomODC-on-demand-construct}}
}
```

---
---

## Technical Deep Dive & Full Benchmarks

### How On-Demand Layer Construction Works

#### 1. 1-Layer-At-A-Time Functional Synthesis

![Atom ODC — On-Demand Layer Construction](assets/arch_on_demand_construction.png)

For each projection bank (`qkv`, `o`, `gu`, `dn`) of shape $M \times N$ across $L = 32$ layers ($b = 8$, $K = 3$ shared Master Bases, $r = 16$ MLP SVD):

$$W_\ell = A_\ell \Big(\sum_{k=1}^{3} \alpha_{\ell,k} B_k\Big) B_\ell^\top + C_\ell \,\mathrm{roll}\!\Big(\sum_{k=1}^{3} \beta_{\ell,k} B_k,\, (s_r, s_c)\Big) D_\ell^\top + U_\ell V_\ell, \qquad A_\ell = I_8 + \Delta_{A,\ell}, \; B_\ell = I_8 + \Delta_{B,\ell}$$

with odd/even-block-safe half-block shift $(s_r, s_c) = (\lfloor M_b/2 \rfloor b + b/2,\; \lfloor N_b/2 \rfloor b + b/2)$ and saddle-free initialization ($\Delta_A = \Delta_B = C = 0$, $D \sim \mathcal{N}(0, 0.02^2)$, unit-circle $\alpha, \beta$).

#### 2. Automatic Two-Regime Inference Engine (`AtomODCGenerator`)

![Atom ODC — Automatic Two-Regime Inference Engine](assets/arch_two_regime_engine.png)

- **Regime 1 (`B ≤ 8` fused / `B ≤ 32` non-fused, `BF16` KV):** Computes directly against the `56.25 MiB` shared Master Bases (`0.0 MiB` dense layers built, fitting inside a `64 MB` GPU L3 cache) inside one captured HIP / CUDA Graph.
- **Regime 2 (`B > 8` fused):** A single fused GPU kernel (`atom_odc_fused_hip.py` on AMD RDNA4 `hiprtc`, `atom_odc_fused_triton.py` on NVIDIA CUDA) unpacks 1 layer (`18.75 MiB`) in **`330 µs`** (`6.8×` faster than eager PyTorch `70.8 ms`), runs standard WMMA/Tensor-Core GEMMs across all `B` users, and overwrites the buffer for layer `l + 1`.

---

### De-Confounded 3-Way Inference Benchmarks (1× AMD RX 9070 XT 16 GB, `32+128` Tokens, Unified Binary `MiB`)

Compares **Atom ODC** (`169.62 MiB`) against **Same-Engine Pre-Materialized Dense** (`690.24 MiB` inside the exact same `AtomODCGenerator` engine with identical HIP Graph, fused `QKV/GateUp`, Sandwich/QK norms, and static KV cache) and standard **HF `SmolLM2-360M-Instruct`** (`690.12 MiB` / `723.6 MB` decimal):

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

*\*Note: For `B >= 2,048` under the `13.6 GiB` WDDM-safe cap, both models switched KV cache to **8-bit `FP8 E4M3`** (`3.125 MB/user`). Model weights stay 100% Pure `BF16`.*

---

### Training Pipelines (NVIDIA CUDA & AMD ROCm)

> **Running Note — Fused Kernel Works Best:** Keep `use_fused_hip=True` (default). It auto-selects **`atom_odc_fused_triton.py`** on **NVIDIA CUDA / Linux** or **`atom_odc_fused_hip.py`** on **AMD ROCm**, falling back cleanly to pure PyTorch if neither is available. Zero-atomic 3-kernel backward reaches **`28,856 tok/s`** on Dual RX 9070 XT and **`88,358 tok/s`** avg on NVIDIA RTX PRO 6000 Blackwell — completing **`3.00B` tokens** at **`5.623` 5-domain Val PPL** (`OpenCode = 1.928`, `OpenMath = 2.385`) and **`3.244` Chat-Val PPL** after clean ChatML SFT.

#### NVIDIA CUDA (RTX 30/40/50, L4, A100, H100, Blackwell, Colab)
```bash
python training/train_nvidia.py --smoke
python training/train_nvidia.py --data_bin /path/to/tokens.bin --steps 15260 --mb 16 --ga 2 --seq_len 1024 --compile

# Multi-GPU NCCL DDP:
torchrun --nproc_per_node=4 training/train_nvidia.py --data_bin /path/to/tokens.bin --steps 15260 --mb 8 --ga 2 --compile
```

#### AMD ROCm (`gfx1201` Dual RX 9070 XT)
```powershell
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:PYTORCH_HIP_ALLOC_CONF = "garbage_collection_threshold:0.8,max_split_size_mb:128"

python training/pack_dataset.py
python training/pretrain.py --name v14_full_standalone_500m --gpus 2 --steps 15260 --eval_every 500 --mb 4 --ga 4 --seq_len 1024 --lr 1e-3 --base_lr_mult 0.5
python training/sft_chat.py --steps 750 --eval_every 150 --mb 8 --ga 4 --lr 1.5e-4
```

---

### Repository Structure

| Folder / Root | Contents |
| :--- | :--- |
| **Root (Core Engine)** | [`atom_odc.py`](atom_odc.py) *(core model + auto-dispatch engine)*, [`atom_odc_fused_hip.py`](atom_odc_fused_hip.py) *(AMD RDNA4 `hiprtc` fused kernel)*, [`atom_odc_fused_triton.py`](atom_odc_fused_triton.py) *(NVIDIA CUDA / Linux Triton fused kernel)*, [`run_chat.py`](run_chat.py) *(1-command chat & bench)*, [`requirements.txt`](requirements.txt) |
| **[`training/`](training/)** | [`train_nvidia.py`](training/train_nvidia.py), [`pretrain.py`](training/pretrain.py), [`sft_chat.py`](training/sft_chat.py), [`pack_dataset.py`](training/pack_dataset.py), [`atom_odc_train_v3.py`](training/atom_odc_train_v3.py), [`pretrain_common.py`](training/pretrain_common.py) |
| **[`benchmarks/`](benchmarks/)** | [`bench_same_engine_dense_vs_odc.py`](benchmarks/bench_same_engine_dense_vs_odc.py), [`bench_v14_vs_hfsmol_inference.py`](benchmarks/bench_v14_vs_hfsmol_inference.py), [`bench_v14_vs_hfsmol_kv8.py`](benchmarks/bench_v14_vs_hfsmol_kv8.py), [`audit_v14_standalone.py`](benchmarks/audit_v14_standalone.py) |
| **[`audits/`](audits/)** | Verified same-engine, concurrency, chat duel, and training audit JSONs |
| **[`docs/`](docs/)** | [`ODC_Architecture_Paper.pdf`](docs/ODC_Architecture_Paper.pdf), [`TRAINING_RECIPE.md`](docs/TRAINING_RECIPE.md), [`CHAIN_OF_THOUGHTS.md`](docs/CHAIN_OF_THOUGHTS.md), [`ISSUES_AND_FIXES.md`](docs/ISSUES_AND_FIXES.md) |
