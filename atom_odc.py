"""
atom_odc.py
===========
Atom ODC (On-Demand Construct) — 100% Standalone Teacher-Free Pure-`BF16` Language Model
(Scalar 3-Base Soft-Mix + Monarch 8x8 Block Adapters + Folded r=16 Per-Layer MLP SVD)

Key Standalone Design & Optimizations:
  - ZERO Teacher / ZERO external HuggingFace weights required!
  - Pure-`BF16` parameter footprint (169.62 MiB / 177.86 MB total standalone: 79.38 MiB 32-layer FuncGen body
    + 90.00 MiB tied embed_tokens/lm_head + 0.24 MiB Sandwich/QK RMSNorms; 7.56x smaller body & 4.07x smaller total vs. 600.00 MiB / 690.12 MiB dense!).
  - From-Scratch Variance-Preserving Init:
      * Unit-L2-sphere `alpha[l]` and shifted unit-circle `beta[l]` across K=3 bases.
      * Exact identity Branch-1 start (`dA=0, dB=0`), saddle-free Branch-2 start (`C=0, D~N(0,0.02)`), and asymmetric SVD (`U=0, V~N(0,0.02)`).
      * GPT-2 depth-scaling `1/sqrt(2*L)` on residual output banks (`o_bank`, `dn_bank`).
  - C++ Fused `F.rms_norm` + Native `enable_gqa=True` Flash/SDPA + Precomputed RoPE cos/sin.
  - Auto-Switching On-Demand Inference (`AtomODCGenerator` / `V14HipGraphGenerator`):
      * B <= 8 (bf16 KV): Vector-First ROCm HIP / CUDA Graph (`0.0 MiB` dense layers materialized).
      * B > 8: 1-Layer-At-A-Time Native Fused RDNA4 HIP C++ / Triton Unpack (`330 us/layer`, `18.75 MiB` / `19.66 MB` live).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class V14Config:
    vocab_size: int = 49152
    hidden_size: int = 960
    intermediate_size: int = 2560
    num_hidden_layers: int = 32
    num_attention_heads: int = 15
    num_key_value_heads: int = 5
    head_dim: int = 64
    num_bases: int = 3
    block_size: int = 8
    svd_rank: int = 16
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000.0
    max_position_embeddings: int = 2048
    tie_word_embeddings: bool = True

    @property
    def qkv_out_dim(self) -> int:
        return (self.num_attention_heads + 2 * self.num_key_value_heads) * self.head_dim


def apply_block_diag_left(A: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    nbo, b, _ = A.shape
    od, idim = M.shape
    return torch.bmm(A, M.view(nbo, b, idim)).view(od, idim)


def apply_block_diag_right_t(M: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    nbi, b, _ = B.shape
    od, idim = M.shape
    # Contiguous layout keeps ROCm torch.bmm on fast hipBLASLt WMMA!
    m_t = M.view(od, nbi, b).permute(1, 0, 2).contiguous()
    out = torch.bmm(m_t, B.transpose(1, 2))
    return out.permute(1, 0, 2).contiguous().view(od, idim)


def apply_block_diag_vec(x: torch.Tensor, blocks: torch.Tensor, transpose_b: bool = False) -> torch.Tensor:
    """
    Apply block-diagonal matrix [nb, b, b] directly to batched vector x [N, nb*b]
    without materializing any dense matrix!
    If transpose_b=False: computes x @ blocks^T  (equivalent to y = blocks @ x_col).
    If transpose_b=True:  computes x @ blocks    (equivalent to y = blocks^T @ x_col).
    """
    N, D = x.shape
    nb, b, _ = blocks.shape
    # [N, nb, b] -> [nb, N, b]
    x_blk = x.view(N, nb, b).transpose(0, 1).contiguous()
    mat = blocks if transpose_b else blocks.transpose(1, 2)
    out = torch.bmm(x_blk, mat)  # [nb, N, b]
    return out.transpose(0, 1).contiguous().view(N, D)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [B, H, L, hd]; cos, sin: [1, 1, L, hd]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class V14FuncGenBank(nn.Module):
    """
    Pure-BF16 Shared Master Base Set (K=3) + Per-Layer Scalar Soft-Mix + 8x8 Monarch Adapters
    + Optional Folded Per-Layer SVD Sticky-Note (r=16).
    Supports BOTH:
      1. `build_layer_bf16(l)` -> on-the-spot dense BF16 matrix for training / long prefill
      2. `linear_vector_first(x, l)` -> ZERO dense matrix allocated during decode (L <= 8)!
    """

    def __init__(
        self,
        num_layers: int,
        out_dim: int,
        in_dim: int,
        num_bases: int = 3,
        block_size: int = 8,
        svd_rank: int = 0,
        residual_scale: float = 1.0,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.out_dim = out_dim
        self.in_dim = in_dim
        self.num_bases = num_bases
        self.b = block_size
        self.svd_rank = svd_rank
        assert out_dim % block_size == 0 and in_dim % block_size == 0, "Dims must be divisible by block_size"
        self.nbo = out_dim // block_size
        self.nbi = in_dim // block_size
        # General half-matrix + half-block shift: guarantees shift % b == b // 2 for BOTH even and odd block counts!
        self.shift_r = (self.nbo // 2) * block_size + (block_size // 2)
        self.shift_c = (self.nbi // 2) * block_size + (block_size // 2)

        # 1. Shared Master Bases (FP32 master weights, cast to BF16 in forward)
        base_std = (1.0 / math.sqrt(in_dim)) * residual_scale
        self.bases = nn.Parameter(torch.randn(num_bases, out_dim, in_dim, dtype=torch.float32) * base_std)

        # 2. Per-layer 8x8 Monarch block adapters (exact identity start: dA=0, dB=0; C=0, D~small)
        # Note: C=0, D=small gives C@M2@D^T = 0 at Step 0 while providing immediate non-zero grad to C at Step 1!
        self.dA = nn.Parameter(torch.zeros(num_layers, self.nbo, block_size, block_size, dtype=torch.float32))
        self.dB = nn.Parameter(torch.zeros(num_layers, self.nbi, block_size, block_size, dtype=torch.float32))
        self.C = nn.Parameter(torch.zeros(num_layers, self.nbo, block_size, block_size, dtype=torch.float32))
        self.D = nn.Parameter(torch.randn(num_layers, self.nbi, block_size, block_size, dtype=torch.float32) * 0.02)

        # 3. Unit-L2-sphere per-layer scalar mixing weights (identical variance across all 32 layers!)
        a_init = torch.zeros(num_layers, num_bases, dtype=torch.float32)
        b_init = torch.zeros(num_layers, num_bases, dtype=torch.float32)
        for l in range(num_layers):
            pos = l * (num_bases - 1) / max(1, num_layers - 1)
            k0 = min(num_bases - 2, int(math.floor(pos)))
            frac = pos - k0
            # Cosine/sine interpolation keeps a0^2 + a1^2 == 1.0 exactly!
            theta = frac * (math.pi / 2.0)
            a_init[l, k0] = math.cos(theta)
            a_init[l, k0 + 1] = math.sin(theta)
            b_init[l, (k0 + 1) % num_bases] = math.cos(0.45)
            b_init[l, (k0 + 2) % num_bases] = math.sin(0.45)
        self.alpha = nn.Parameter(a_init)
        self.beta = nn.Parameter(b_init)

        # 4. Folded Per-Layer SVD Sticky-Note (LoRA-style: U=0, V~N(0, 0.02) -> exact 0 at Step 0, live grad at Step 1!)
        if svd_rank > 0:
            self.U = nn.Parameter(torch.zeros(num_layers, out_dim, svd_rank, dtype=torch.float32))
            self.V = nn.Parameter(torch.randn(num_layers, svd_rank, in_dim, dtype=torch.float32) * (0.02 * residual_scale))
        else:
            self.U = None
            self.V = None

        self.register_buffer("eye_b", torch.eye(block_size, dtype=torch.bfloat16).view(1, block_size, block_size))
        # Cached BF16 views for inference-only zero-cast speed (populated by `prepare_for_inference()`)
        self._inf_ready = False

    def bf16_bytes(self) -> int:
        return sum(p.numel() for p in self.parameters()) * 2

    def build_layer_bf16(self, l: int) -> torch.Tensor:
        """On-the-spot dense BF16 weight matrix reconstruction (for training / prefill / high-B decode)."""
        B_bf = self.bases if self.bases.dtype == torch.bfloat16 else self.bases.to(torch.bfloat16)
        if self._inf_ready:
            a_w = self._alpha_bf[l].view(self.num_bases, 1, 1)
            b_w = self._beta_bf[l].view(self.num_bases, 1, 1)
            A, B, C, D = self._A_bf[l], self._B_bf[l], self._C_bf[l], self._D_bf[l]
            U_l = self._U_bf[l] if self.U is not None else None
            V_l = self._V_bf[l] if self.V is not None else None
        else:
            a_w = self.alpha[l].to(torch.bfloat16).view(self.num_bases, 1, 1)
            b_w = self.beta[l].to(torch.bfloat16).view(self.num_bases, 1, 1)
            A = self.eye_b + self.dA[l].to(torch.bfloat16)
            B = self.eye_b + self.dB[l].to(torch.bfloat16)
            C = self.C[l].to(torch.bfloat16)
            D = self.D[l].to(torch.bfloat16)
            U_l = self.U[l].to(torch.bfloat16) if self.U is not None else None
            V_l = self.V[l].to(torch.bfloat16) if self.V is not None else None
        M1 = (a_w * B_bf).sum(dim=0)
        M2 = torch.roll((b_w * B_bf).sum(dim=0), shifts=(self.shift_r, self.shift_c), dims=(0, 1))
        W = apply_block_diag_left(A, apply_block_diag_right_t(M1, B)) + apply_block_diag_left(C, apply_block_diag_right_t(M2, D))
        if U_l is not None:
            W = W + torch.matmul(U_l, V_l)
        return W

    @torch.no_grad()
    def prepare_for_inference(self, force: bool = False):
        """Zero-copy BF16 inference setup (idempotent so existing captured HIP/CUDA Graphs never lose buffer pointers)."""
        if self._inf_ready and not force:
            return
        b_src = self.bases.data if (self.bases.dtype == torch.bfloat16 and self.bases.is_contiguous()) else self.bases.detach().to(torch.bfloat16).contiguous()
        # Zero-copy view [K*od, id] so ONE single GEMM multiplies x against ALL 3 bases at once!
        self.register_buffer("_bases_flat_bf", b_src.view(self.num_bases * self.out_dim, self.in_dim), persistent=False)
        self.register_buffer("_A_bf", (self.eye_b.unsqueeze(0) + self.dA.detach().to(torch.bfloat16)).contiguous(), persistent=False)
        self.register_buffer("_B_bf", (self.eye_b.unsqueeze(0) + self.dB.detach().to(torch.bfloat16)).contiguous(), persistent=False)
        self.register_buffer("_C_bf", self.C.data if (self.C.dtype == torch.bfloat16 and self.C.is_contiguous()) else self.C.detach().to(torch.bfloat16).contiguous(), persistent=False)
        self.register_buffer("_D_bf", self.D.data if (self.D.dtype == torch.bfloat16 and self.D.is_contiguous()) else self.D.detach().to(torch.bfloat16).contiguous(), persistent=False)
        self.register_buffer("_alpha_bf", self.alpha.data if (self.alpha.dtype == torch.bfloat16 and self.alpha.is_contiguous()) else self.alpha.detach().to(torch.bfloat16).contiguous(), persistent=False)
        self.register_buffer("_beta_bf", self.beta.data if (self.beta.dtype == torch.bfloat16 and self.beta.is_contiguous()) else self.beta.detach().to(torch.bfloat16).contiguous(), persistent=False)
        if self.U is not None:
            self.register_buffer("_U_bf", self.U.data if (self.U.dtype == torch.bfloat16 and self.U.is_contiguous()) else self.U.detach().to(torch.bfloat16).contiguous(), persistent=False)
            self.register_buffer("_V_bf", self.V.data if (self.V.dtype == torch.bfloat16 and self.V.is_contiguous()) else self.V.detach().to(torch.bfloat16).contiguous(), persistent=False)
        self._alpha_cpu = self._alpha_bf.float().cpu().tolist()
        self._beta_cpu = self._beta_bf.float().cpu().tolist()
        self._inf_ready = True

    def build_layer_fused_hip(self, l: int, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Single-kernel fused GPU unpack (auto-dispatches to best backend for your GPU):
          1. AMD ROCm (Windows/Linux): Native `hiprtc` HIP C++ kernel (`atom_odc_fused_hip.py`, 330 us/layer)
          2. NVIDIA CUDA / Linux ROCm: Native Triton fused kernel (`atom_odc_fused_triton.py`)
          3. Fallback: Pure-PyTorch `build_layer_bf16(l)`
        """
        a0, a1, a2 = self._alpha_cpu[l]
        b0, b1, b2 = self._beta_cpu[l]
        U_l = self._U_bf[l] if self.U is not None else None
        V_l = self._V_bf[l] if self.V is not None else None
        r_svd = self.svd_rank if self.U is not None else 0
        bases_bf = self.bases if self.bases.dtype == torch.bfloat16 else self._bases_flat_bf

        # 1. AMD ROCm native hiprtc fused C++ kernel
        if getattr(torch.version, "hip", None) is not None:
            try:
                from atom_odc_fused_hip import get_fused_unpacker
                unpacker = get_fused_unpacker(self.bases.device)
                return unpacker.launch(
                    bases_bf, self._A_bf[l], self._B_bf[l], self._C_bf[l], self._D_bf[l],
                    U_l, V_l, a0, a1, a2, b0, b1, b2,
                    self.out_dim, self.in_dim, self.shift_r, self.shift_c, r_svd, out=out,
                )
            except Exception:
                pass

        # 2. Standard NVIDIA CUDA (or Linux ROCm) Triton fused kernel
        try:
            from atom_odc_fused_triton import HAS_TRITON, launch_triton_unpack
            if HAS_TRITON and bases_bf.is_cuda:
                return launch_triton_unpack(
                    bases_bf, self._A_bf[l], self._B_bf[l], self._C_bf[l], self._D_bf[l],
                    U_l, V_l, a0, a1, a2, b0, b1, b2,
                    self.out_dim, self.in_dim, self.shift_r, self.shift_c, r_svd, out=out,
                )
        except Exception:
            pass

        # 3. Universal pure-PyTorch fallback
        w = self.build_layer_bf16(l)
        if out is not None:
            out.copy_(w)
            return out
        return w

    def linear_vector_first(self, x: torch.Tensor, l: int) -> torch.Tensor:
        """
        ZERO-MATRIX-ALLOCATION Factorized Decode (`y = W_l @ x` without building `W_l`!):
        x: [..., in_dim] BF16 -> returns [..., out_dim] BF16.
        Uses ONE stacked GEMM against all 3 bases simultaneously (`_bases_flat_bf`)!
        Note on roll equivalence:
          (roll(M, (sr, sc)) @ z)_i = sum_j M[(i - sr) % od, (j - sc) % id] * z[j]
                                    = roll_rows(M @ roll_vec(z, -sc), +sr)
        """
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_dim).to(torch.bfloat16)  # [N, id]
        N = x2d.size(0)

        if self._inf_ready:
            bases_flat = self._bases_flat_bf
            A, B, C, D = self._A_bf[l], self._B_bf[l], self._C_bf[l], self._D_bf[l]
            a_w, b_w = self._alpha_bf[l], self._beta_bf[l]
            U_l = self._U_bf[l] if self.U is not None else None
            V_l = self._V_bf[l] if self.V is not None else None
        else:
            bases_flat = self.bases.to(torch.bfloat16).view(self.num_bases * self.out_dim, self.in_dim)
            A = self.eye_b + self.dA[l].to(torch.bfloat16)
            B = self.eye_b + self.dB[l].to(torch.bfloat16)
            C = self.C[l].to(torch.bfloat16)
            D = self.D[l].to(torch.bfloat16)
            a_w = self.alpha[l].to(torch.bfloat16)
            b_w = self.beta[l].to(torch.bfloat16)
            U_l = self.U[l].to(torch.bfloat16) if self.U is not None else None
            V_l = self.V[l].to(torch.bfloat16) if self.V is not None else None

        # Branch 1: x1 = B^T @ x  (row-vector: x @ B)
        x1 = apply_block_diag_vec(x2d, B, transpose_b=True)
        # Branch 2: x2 = roll(D^T @ x, -shift_c)
        x2 = torch.roll(apply_block_diag_vec(x2d, D, transpose_b=True), shifts=-self.shift_c, dims=-1)

        # ONE fused GEMM for BOTH branches against ALL K=3 bases at once!
        # [2*N, id] @ [id, K*od] -> [2*N, K, od]
        x_cat = torch.cat([x1, x2], dim=0)
        h_all = F.linear(x_cat, bases_flat).view(2, N, self.num_bases, self.out_dim)

        # Mix across K bases with scalar weights
        h1 = (h_all[0] * a_w.view(1, self.num_bases, 1)).sum(dim=1)  # [N, od]
        h2 = torch.roll((h_all[1] * b_w.view(1, self.num_bases, 1)).sum(dim=1), shifts=self.shift_r, dims=-1)

        # Apply left block-diagonals A and C
        y = apply_block_diag_vec(h1, A, transpose_b=False) + apply_block_diag_vec(h2, C, transpose_b=False)

        # Folded SVD residual: U_l @ (V_l @ x)
        if U_l is not None:
            y = y + F.linear(F.linear(x2d, V_l), U_l)

        return y.view(*orig_shape, self.out_dim)


class V14StandaloneLM(nn.Module):
    """
    100% Standalone Teacher-Free Pure-BF16 V14 FuncGen Transformer LM.
    Zero HuggingFace model dependency at train or inference time!
    """

    def __init__(self, cfg: V14Config, ckpt_build: bool = False):
        super().__init__()
        self.cfg = cfg
        self.ckpt_build = ckpt_build
        L = cfg.num_hidden_layers
        d = cfg.hidden_size
        dff = cfg.intermediate_size
        res_scale = 1.0 / math.sqrt(2.0 * L)

        # Tied embeddings + lm_head (FP32 master weight, cast to BF16 in forward)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, d)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)

        # 4 Shared V14 FuncGen Banks across all L layers
        self.qkv_bank = V14FuncGenBank(L, cfg.qkv_out_dim, d, cfg.num_bases, cfg.block_size, 0, residual_scale=1.0)
        self.o_bank = V14FuncGenBank(L, d, d, cfg.num_bases, cfg.block_size, 0, residual_scale=res_scale)
        self.gu_bank = V14FuncGenBank(L, 2 * dff, d, cfg.num_bases, cfg.block_size, cfg.svd_rank, residual_scale=1.0)
        self.dn_bank = V14FuncGenBank(L, d, dff, cfg.num_bases, cfg.block_size, cfg.svd_rank, residual_scale=res_scale)

        # Fused C++ F.rms_norm weights (FP32 master weights)
        # Audited from Test 1: Gemma-style Sandwich Post-Sublayer Norms (init 1/sqrt(L)) + Per-Head QK-Norm
        # keep residual-stream RMS strictly bounded (~1..4 instead of 138!) for long pure-BF16 pretraining!
        self.in_norms = nn.Parameter(torch.ones(L, d, dtype=torch.float32))
        self.post_attn_norms = nn.Parameter(torch.full((L, d), 1.0 / math.sqrt(L), dtype=torch.float32))
        self.post_norms = nn.Parameter(torch.ones(L, d, dtype=torch.float32))
        self.post_mlp_norms = nn.Parameter(torch.full((L, d), 1.0 / math.sqrt(L), dtype=torch.float32))
        self.q_norms = nn.Parameter(torch.ones(L, cfg.head_dim, dtype=torch.float32))
        self.k_norms = nn.Parameter(torch.ones(L, cfg.head_dim, dtype=torch.float32))
        self.final_norm = nn.Parameter(torch.ones(d, dtype=torch.float32))

        # Precomputed RoPE cos/sin table [1, 1, max_pos, head_dim] in BF16
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        t = torch.arange(cfg.max_position_embeddings, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos().to(torch.bfloat16).view(1, 1, cfg.max_position_embeddings, cfg.head_dim), persistent=False)
        self.register_buffer("rope_sin", emb.sin().to(torch.bfloat16).view(1, 1, cfg.max_position_embeddings, cfg.head_dim), persistent=False)

    def _build_4(self, l: int):
        if self.ckpt_build and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(
                lambda _a: (
                    self.qkv_bank.build_layer_bf16(l),
                    self.o_bank.build_layer_bf16(l),
                    self.gu_bank.build_layer_bf16(l),
                    self.dn_bank.build_layer_bf16(l),
                ),
                self.qkv_bank.bases,
                use_reentrant=False,
            )
        return (
            self.qkv_bank.build_layer_bf16(l),
            self.o_bank.build_layer_bf16(l),
            self.gu_bank.build_layer_bf16(l),
            self.dn_bank.build_layer_bf16(l),
        )

    def _build_4_fused(self, l: int, bufs: Optional[tuple[torch.Tensor, ...]] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b0, b1, b2, b3 = bufs if bufs is not None else (None, None, None, None)
        return (
            self.qkv_bank.build_layer_fused_hip(l, out=b0),
            self.o_bank.build_layer_fused_hip(l, out=b1),
            self.gu_bank.build_layer_fused_hip(l, out=b2),
            self.dn_bank.build_layer_fused_hip(l, out=b3),
        )

    def forward_hidden(self, input_ids: torch.Tensor, capture_layer_rms: Optional[list] = None) -> torch.Tensor:
        """
        Full sequence forward returning final normalized hidden states [B, L, d] in BF16.
        Rebuilds each layer on-the-spot and drops it immediately after backward/forward!
        """
        B, S = input_ids.shape
        cfg = self.cfg
        d = cfg.hidden_size
        hq, hkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q_dim = hq * hd
        kv_dim = hkv * hd

        x = F.embedding(input_ids, self.embed_tokens.weight.to(torch.bfloat16))
        cos = self.rope_cos[:, :, :S, :]
        sin = self.rope_sin[:, :, :S, :]

        for l in range(cfg.num_hidden_layers):
            W_qkv, W_o, W_gu, W_dn = self._build_4(l)

            # Pre-Attention RMSNorm (C++ fused, explicitly in BF16!)
            with torch.amp.autocast("cuda", enabled=False):
                h = F.rms_norm(x, (d,), self.in_norms[l].to(torch.bfloat16), cfg.rms_norm_eps)
            qkv = F.linear(h, W_qkv)
            q = qkv[..., :q_dim].view(B, S, hq, hd)
            k = qkv[..., q_dim : q_dim + kv_dim].view(B, S, hkv, hd)
            v = qkv[..., q_dim + kv_dim :].view(B, S, hkv, hd).transpose(1, 2)
            with torch.amp.autocast("cuda", enabled=False):
                q = F.rms_norm(q.contiguous(), (hd,), self.q_norms[l].to(torch.bfloat16), cfg.rms_norm_eps).transpose(1, 2)
                k = F.rms_norm(k.contiguous(), (hd,), self.k_norms[l].to(torch.bfloat16), cfg.rms_norm_eps).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(S > 1), enable_gqa=True)
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, d)
            a_proj = F.linear(attn_out, W_o)
            with torch.amp.autocast("cuda", enabled=False):
                a_proj = F.rms_norm(a_proj, (d,), self.post_attn_norms[l].to(torch.bfloat16), cfg.rms_norm_eps)
            x = x + a_proj

            # Pre-MLP RMSNorm + SwiGLU + Post-MLP Sandwich Norm
            with torch.amp.autocast("cuda", enabled=False):
                h = F.rms_norm(x, (d,), self.post_norms[l].to(torch.bfloat16), cfg.rms_norm_eps)
            gu = F.linear(h, W_gu)
            act = F.silu(gu[..., : cfg.intermediate_size]) * gu[..., cfg.intermediate_size :]
            m_proj = F.linear(act, W_dn)
            with torch.amp.autocast("cuda", enabled=False):
                m_proj = F.rms_norm(m_proj, (d,), self.post_mlp_norms[l].to(torch.bfloat16), cfg.rms_norm_eps)
            x = x + m_proj

            if capture_layer_rms is not None:
                with torch.no_grad():
                    capture_layer_rms.append(float(x.float().pow(2).mean().sqrt().item()))

        with torch.amp.autocast("cuda", enabled=False):
            x = F.rms_norm(x, (d,), self.final_norm.to(torch.bfloat16), cfg.rms_norm_eps)
        return x

    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.forward_hidden(input_ids)
        return F.linear(h, self.embed_tokens.weight.to(torch.bfloat16))

    def chunked_ce_loss_and_grad(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        chunk_tokens: int = 1024,
        z_loss_weight: float = 1e-4,
    ):
        """
        Memory-bounded exact 49k-vocab Cross-Entropy + z-loss.
        Computes exact dL/d(hidden) AND accumulates exact dL/d(embed_tokens.weight)
        chunk-by-chunk so peak logit VRAM stays < 0.35 GiB!
        Returns (ce_loss_float, z_loss_float, hidden_grad_tensor).
        """
        d = self.cfg.hidden_size
        h_2d = hidden.reshape(-1, d)
        t_1d = targets.reshape(-1)
        N_tok = h_2d.size(0)
        lm_w_fp32 = self.embed_tokens.weight

        h_grad = torch.zeros_like(h_2d)
        w_grad = torch.zeros_like(lm_w_fp32)
        ce_total = 0.0
        z_total = 0.0

        for c0 in range(0, N_tok, chunk_tokens):
            c1 = min(N_tok, c0 + chunk_tokens)
            hc = h_2d[c0:c1].detach().requires_grad_(True)
            wc = lm_w_fp32.detach().requires_grad_(True)
            logits = F.linear(hc.to(torch.bfloat16), wc.to(torch.bfloat16)).float()
            ce_c = F.cross_entropy(logits, t_1d[c0:c1], reduction="sum") / float(N_tok)
            if z_loss_weight > 0.0:
                lse = torch.logsumexp(logits, dim=-1)
                z_c = (z_loss_weight * (lse * lse).sum()) / float(N_tok)
                loss_c = ce_c + z_c
                z_total += float(z_c.item())
            else:
                loss_c = ce_c
            gh, gw = torch.autograd.grad(loss_c, (hc, wc))
            h_grad[c0:c1].copy_(gh)
            w_grad.add_(gw)
            ce_total += float(ce_c.item())

        return ce_total, z_total, h_grad.view_as(hidden), w_grad

    def footprint_breakdown_mb(self) -> dict[str, float]:
        qkv = self.qkv_bank.bf16_bytes() / (1024 ** 2)
        o = self.o_bank.bf16_bytes() / (1024 ** 2)
        gu = self.gu_bank.bf16_bytes() / (1024 ** 2)
        dn = self.dn_bank.bf16_bytes() / (1024 ** 2)
        body = qkv + o + gu + dn
        emb = self.embed_tokens.weight.numel() * 2 / (1024 ** 2)
        norms = (
            self.in_norms.numel() + self.post_attn_norms.numel()
            + self.post_norms.numel() + self.post_mlp_norms.numel()
            + self.q_norms.numel() + self.k_norms.numel()
            + self.final_norm.numel()
        ) * 2 / (1024 ** 2)
        return {
            "qkv_mb": round(qkv, 2),
            "o_mb": round(o, 2),
            "gu_mb": round(gu, 2),
            "dn_mb": round(dn, 2),
            "body_32layers_mb": round(body, 2),
            "tied_embed_mb": round(emb, 2),
            "norms_mb": round(norms, 2),
            "total_standalone_mb": round(body + emb + norms, 2),
        }

    def save_standalone_bf16(self, path: Path) -> float:
        payload = {
            "cfg": asdict(self.cfg),
            "embed_tokens": self.embed_tokens.weight.detach().to(torch.bfloat16).cpu(),
            "in_norms": self.in_norms.detach().to(torch.bfloat16).cpu(),
            "post_attn_norms": self.post_attn_norms.detach().to(torch.bfloat16).cpu(),
            "post_norms": self.post_norms.detach().to(torch.bfloat16).cpu(),
            "post_mlp_norms": self.post_mlp_norms.detach().to(torch.bfloat16).cpu(),
            "q_norms": self.q_norms.detach().to(torch.bfloat16).cpu(),
            "k_norms": self.k_norms.detach().to(torch.bfloat16).cpu(),
            "final_norm": self.final_norm.detach().to(torch.bfloat16).cpu(),
            "qkv_bank": {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.qkv_bank.state_dict().items()},
            "o_bank": {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.o_bank.state_dict().items()},
            "gu_bank": {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.gu_bank.state_dict().items()},
            "dn_bank": {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.dn_bank.state_dict().items()},
        }
        torch.save(payload, path)
        return round(path.stat().st_size / (1024 ** 2), 2)

    @classmethod
    def load_standalone_bf16(
        cls,
        path: Path,
        device: torch.device,
        ckpt_build: bool = False,
        inference_bf16: bool = False,
    ) -> "V14StandaloneLM":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = V14Config(**payload["cfg"])
        m = cls(cfg, ckpt_build=ckpt_build)
        if inference_bf16:
            m = m.to(dtype=torch.bfloat16)
        m = m.to(device)
        with torch.no_grad():
            m.embed_tokens.weight.copy_(payload["embed_tokens"].to(device=device, dtype=m.embed_tokens.weight.dtype))
            m.in_norms.copy_(payload["in_norms"].to(device=device, dtype=m.in_norms.dtype))
            m.post_attn_norms.copy_(payload["post_attn_norms"].to(device=device, dtype=m.post_attn_norms.dtype))
            m.post_norms.copy_(payload["post_norms"].to(device=device, dtype=m.post_norms.dtype))
            m.post_mlp_norms.copy_(payload["post_mlp_norms"].to(device=device, dtype=m.post_mlp_norms.dtype))
            m.q_norms.copy_(payload["q_norms"].to(device=device, dtype=m.q_norms.dtype))
            m.k_norms.copy_(payload["k_norms"].to(device=device, dtype=m.k_norms.dtype))
            m.final_norm.copy_(payload["final_norm"].to(device=device, dtype=m.final_norm.dtype))
            for nm in ("qkv_bank", "o_bank", "gu_bank", "dn_bank"):
                bk = getattr(m, nm)
                for k, v in payload[nm].items():
                    getattr(bk, k).data.copy_(v.to(device=device, dtype=getattr(bk, k).dtype))
        if inference_bf16:
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        return m


class V14HipGraphGenerator:
    """
    Ultra-Fast Zero-Dense-Layer ROCm HIP-Graph Generator for V14StandaloneLM!
      - Prefill: On-the-spot layer build (1 layer at a time, dropped immediately) -> fast WMMA GEMM.
      - Decode (`L=1`): Vector-First Factorized Decode (`0.0 MB` temporary layer allocation!)
        captured into ONE single ROCm HIP Graph (`torch.cuda.CUDAGraph`) with static KV cache!
    """

    def __init__(
        self,
        model: V14StandaloneLM,
        batch_size: int = 1,
        max_seq_len: int = 512,
        decode_mode: str = "auto",
        kv_dtype: str = "bf16",
        prefetch_next_layer: bool = False,
        use_fused_hip: bool = True,
    ):
        self.model = model.eval()
        self.cfg = model.cfg
        self.B = batch_size
        self.max_seq_len = max_seq_len
        self.device = next(model.parameters()).device
        self.kv_dtype = kv_dtype
        self.prefetch_next_layer = prefetch_next_layer
        self.use_fused_hip = use_fused_hip and (self.device.type == "cuda") and (model.cfg.block_size == 8 and model.cfg.num_bases == 3)
        self._unpack_stream = torch.cuda.Stream(device=self.device) if (prefetch_next_layer and self.device.type == "cuda") else None
        self._kv_torch_dtype = torch.float8_e4m3fn if kv_dtype == "fp8" else torch.bfloat16
        if decode_mode == "auto":
            # Exact FLOP/latency crossover with 10.4 ms Fused Unpack is B* = 8 (12 B* MN ~= 2 B* MN + 98 MN => B*_FLOP ~= 10;
            # B* = 32 only applies when fused unpack is unavailable and eager unpack takes 70.8 ms).
            b_star = 8 if self.use_fused_hip else 32
            self.decode_mode = "vector_first" if (self.device.type == "cuda" and batch_size <= b_star and kv_dtype == "bf16") else "layer_by_layer"
        else:
            self.decode_mode = decode_mode

        # Zero-copy BF16 views when model is already pure BF16 (otherwise pre-cast once)
        def _as_bf(t: torch.Tensor) -> torch.Tensor:
            return t.data if (t.dtype == torch.bfloat16 and t.is_contiguous()) else t.detach().to(torch.bfloat16).contiguous()

        for bk in (model.qkv_bank, model.o_bank, model.gu_bank, model.dn_bank):
            bk.prepare_for_inference()
        self.emb_bf = _as_bf(model.embed_tokens.weight)
        self.in_norms_bf = _as_bf(model.in_norms)
        self.post_attn_norms_bf = _as_bf(model.post_attn_norms)
        self.post_norms_bf = _as_bf(model.post_norms)
        self.post_mlp_norms_bf = _as_bf(model.post_mlp_norms)
        self.q_norms_bf = _as_bf(model.q_norms)
        self.k_norms_bf = _as_bf(model.k_norms)
        self.final_norm_bf = _as_bf(model.final_norm)

        # Static KV cache [L, B, hkv, max_seq_len, hd] (bf16 = 2 B/el, fp8 = 1 B/el)
        cfg = self.cfg
        self.k_cache = torch.zeros(cfg.num_hidden_layers, batch_size, cfg.num_key_value_heads, max_seq_len, cfg.head_dim, dtype=self._kv_torch_dtype, device=self.device)
        self.v_cache = torch.zeros_like(self.k_cache)

        # Static I/O buffers
        self.g_tok = torch.zeros(batch_size, 1, dtype=torch.long, device=self.device)
        self.g_pos = torch.zeros(1, dtype=torch.long, device=self.device)
        self.g_attn_mask = torch.zeros(1, 1, 1, max_seq_len, dtype=torch.bfloat16, device=self.device)
        self.g_logits = torch.zeros(batch_size, cfg.vocab_size, dtype=torch.bfloat16, device=self.device)
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        # Optional pre-materialized dense mode (600.00 MiB all-32-layer resident weights) for apples-to-apples same-engine benchmarking
        self._dense_layers: Optional[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = None
        self._layer_bufs: Optional[list[tuple[torch.Tensor, ...]]] = None
        if self.decode_mode == "prematerialized_dense":
            build_once = self.model._build_4_fused if self.use_fused_hip else (lambda l, bufs=None: self.model._build_4(l))
            self._dense_layers = [
                tuple(w.contiguous() for w in build_once(l, None))
                for l in range(cfg.num_hidden_layers)
            ]
            b_star_dense = 8 if self.use_fused_hip else 32
            if self.device.type == "cuda" and batch_size <= b_star_dense and kv_dtype == "bf16":
                self._capture_decode_graph(dense_graph=True)
        else:
            # Pre-allocate reusable 1-layer (or 2-layer for prefetch) scratch buffers for zero-malloc fused HIP unpack!
            if self.use_fused_hip and self.decode_mode != "vector_first":
                n_slots = 2 if prefetch_next_layer else 1
                self._layer_bufs = [
                    (
                        torch.empty((model.qkv_bank.out_dim, model.qkv_bank.in_dim), dtype=torch.bfloat16, device=self.device),
                        torch.empty((model.o_bank.out_dim, model.o_bank.in_dim), dtype=torch.bfloat16, device=self.device),
                        torch.empty((model.gu_bank.out_dim, model.gu_bank.in_dim), dtype=torch.bfloat16, device=self.device),
                        torch.empty((model.dn_bank.out_dim, model.dn_bank.in_dim), dtype=torch.bfloat16, device=self.device),
                    )
                    for _ in range(n_slots)
                ]
            if self.decode_mode == "vector_first":
                self._capture_decode_graph(dense_graph=False)

    @torch.no_grad()
    def _decode_step_body(self):
        cfg = self.cfg
        d, hq, hkv, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q_dim, kv_dim = hq * hd, hkv * hd
        B = self.B

        x = F.embedding(self.g_tok, self.emb_bf)  # [B, 1, d]
        cos = self.model.rope_cos[:, :, self.g_pos, :]  # [1, 1, 1, hd]
        sin = self.model.rope_sin[:, :, self.g_pos, :]

        for l in range(cfg.num_hidden_layers):
            h = F.rms_norm(x, (d,), self.in_norms_bf[l], cfg.rms_norm_eps)
            qkv = self.model.qkv_bank.linear_vector_first(h, l)
            q = F.rms_norm(qkv[..., :q_dim].view(B, 1, hq, hd).contiguous(), (hd,), self.q_norms_bf[l], cfg.rms_norm_eps).transpose(1, 2)
            k = F.rms_norm(qkv[..., q_dim : q_dim + kv_dim].view(B, 1, hkv, hd).contiguous(), (hd,), self.k_norms_bf[l], cfg.rms_norm_eps).transpose(1, 2)
            v = qkv[..., q_dim + kv_dim :].view(B, 1, hkv, hd).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)

            # Static index_copy_ into KV cache (graph-safe, zero dynamic cat!)
            self.k_cache[l].index_copy_(2, self.g_pos, k)
            self.v_cache[l].index_copy_(2, self.g_pos, v)

            attn_out = F.scaled_dot_product_attention(
                q, self.k_cache[l], self.v_cache[l], attn_mask=self.g_attn_mask, enable_gqa=True
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, d)
            a_proj = self.model.o_bank.linear_vector_first(attn_out, l)
            x = x + F.rms_norm(a_proj, (d,), self.post_attn_norms_bf[l], cfg.rms_norm_eps)

            h = F.rms_norm(x, (d,), self.post_norms_bf[l], cfg.rms_norm_eps)
            gu = self.model.gu_bank.linear_vector_first(h, l)
            act = F.silu(gu[..., : cfg.intermediate_size]) * gu[..., cfg.intermediate_size :]
            m_proj = self.model.dn_bank.linear_vector_first(act, l)
            x = x + F.rms_norm(m_proj, (d,), self.post_mlp_norms_bf[l], cfg.rms_norm_eps)

        x = F.rms_norm(x, (d,), self.final_norm_bf, cfg.rms_norm_eps)
        self.g_logits.copy_(F.linear(x[:, 0, :], self.emb_bf))

    @torch.no_grad()
    def _decode_step_dense_graph_body(self):
        """Same-engine pre-materialized dense decode body (captured into HIP/CUDA Graph for B <= 32)."""
        assert self._dense_layers is not None
        cfg = self.cfg
        d, hq, hkv, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q_dim, kv_dim = hq * hd, hkv * hd
        B = self.B

        x = F.embedding(self.g_tok, self.emb_bf)
        cos = self.model.rope_cos[:, :, self.g_pos, :]
        sin = self.model.rope_sin[:, :, self.g_pos, :]

        for l in range(cfg.num_hidden_layers):
            W_qkv, W_o, W_gu, W_dn = self._dense_layers[l]
            h = F.rms_norm(x, (d,), self.in_norms_bf[l], cfg.rms_norm_eps)
            qkv = F.linear(h, W_qkv)
            q = F.rms_norm(qkv[..., :q_dim].view(B, 1, hq, hd).contiguous(), (hd,), self.q_norms_bf[l], cfg.rms_norm_eps).transpose(1, 2)
            k = F.rms_norm(qkv[..., q_dim : q_dim + kv_dim].view(B, 1, hkv, hd).contiguous(), (hd,), self.k_norms_bf[l], cfg.rms_norm_eps).transpose(1, 2)
            v = qkv[..., q_dim + kv_dim :].view(B, 1, hkv, hd).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)

            self.k_cache[l].index_copy_(2, self.g_pos, k)
            self.v_cache[l].index_copy_(2, self.g_pos, v)

            attn_out = F.scaled_dot_product_attention(
                q, self.k_cache[l], self.v_cache[l], attn_mask=self.g_attn_mask, enable_gqa=True
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, d)
            a_proj = F.linear(attn_out, W_o)
            x = x + F.rms_norm(a_proj, (d,), self.post_attn_norms_bf[l], cfg.rms_norm_eps)

            h = F.rms_norm(x, (d,), self.post_norms_bf[l], cfg.rms_norm_eps)
            gu = F.linear(h, W_gu)
            act = F.silu(gu[..., : cfg.intermediate_size]) * gu[..., cfg.intermediate_size :]
            m_proj = F.linear(act, W_dn)
            x = x + F.rms_norm(m_proj, (d,), self.post_mlp_norms_bf[l], cfg.rms_norm_eps)

        x = F.rms_norm(x, (d,), self.final_norm_bf, cfg.rms_norm_eps)
        self.g_logits.copy_(F.linear(x[:, 0, :], self.emb_bf))

    @torch.no_grad()
    def _decode_step_layer_by_layer(self, pos_int: int):
        """
        High-Concurrency True On-Demand Decode (B >= 64):
        Builds ONLY 1 layer at a time (19.7 MB), runs all B distinct conversations
        through that layer via fast WMMA GEMM, then immediately drops the layer!
        Uses 6x fewer FLOPs than vector-first and ZERO HIP-Graph private memory pool!
        """
        cfg = self.cfg
        d, hq, hkv, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q_dim, kv_dim = hq * hd, hkv * hd
        B = self.B

        x = F.embedding(self.g_tok, self.emb_bf)  # [B, 1, d]
        cos = self.model.rope_cos[:, :, pos_int : pos_int + 1, :]
        sin = self.model.rope_sin[:, :, pos_int : pos_int + 1, :]
        kv_end = pos_int + 1

        compute_stream = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        unpack_stream = self._unpack_stream if (self._dense_layers is None and self.prefetch_next_layer and compute_stream is not None) else None
        build_fn = self.model._build_4_fused if self.use_fused_hip else (lambda l, bufs=None: self.model._build_4(l))
        prefetched = None
        prefetch_ev = None
        compute_done_ev = [None, None]
        if unpack_stream is not None:
            unpack_stream.wait_stream(compute_stream)
            with torch.cuda.stream(unpack_stream):
                prefetched = build_fn(0, self._layer_bufs[0] if self._layer_bufs else None)
            prefetch_ev = unpack_stream.record_event()

        for l in range(cfg.num_hidden_layers):
            slot = l & 1
            if self._dense_layers is not None:
                W_qkv, W_o, W_gu, W_dn = self._dense_layers[l]
            elif unpack_stream is not None:
                compute_stream.wait_event(prefetch_ev)
                W_qkv, W_o, W_gu, W_dn = prefetched
                if self._layer_bufs is None:
                    for _w in (W_qkv, W_o, W_gu, W_dn):
                        _w.record_stream(compute_stream)
                if l + 1 < cfg.num_hidden_layers:
                    next_slot = (l + 1) & 1
                    if compute_done_ev[next_slot] is not None:
                        unpack_stream.wait_event(compute_done_ev[next_slot])
                    with torch.cuda.stream(unpack_stream):
                        prefetched = build_fn(l + 1, self._layer_bufs[next_slot] if self._layer_bufs else None)
                    prefetch_ev = unpack_stream.record_event()
                else:
                    prefetched = None
            else:
                W_qkv, W_o, W_gu, W_dn = build_fn(l, self._layer_bufs[0] if self._layer_bufs else None)
            h = F.rms_norm(x, (d,), self.in_norms_bf[l], cfg.rms_norm_eps)
            qkv = F.linear(h, W_qkv)
            q = F.rms_norm(qkv[..., :q_dim].view(B, 1, hq, hd).contiguous(), (hd,), self.q_norms_bf[l], cfg.rms_norm_eps).transpose(1, 2)
            k = F.rms_norm(qkv[..., q_dim : q_dim + kv_dim].view(B, 1, hkv, hd).contiguous(), (hd,), self.k_norms_bf[l], cfg.rms_norm_eps).transpose(1, 2)
            v = qkv[..., q_dim + kv_dim :].view(B, 1, hkv, hd).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)

            self.k_cache[l, :, :, pos_int : pos_int + 1, :].copy_(k.to(self._kv_torch_dtype) if self._kv_torch_dtype != torch.bfloat16 else k)
            self.v_cache[l, :, :, pos_int : pos_int + 1, :].copy_(v.to(self._kv_torch_dtype) if self._kv_torch_dtype != torch.bfloat16 else v)

            if self._kv_torch_dtype != torch.bfloat16 and B > 1024:
                attn_out = torch.empty(B, 1, d, dtype=torch.bfloat16, device=self.device)
                for s0 in range(0, B, 1024):
                    s1 = min(s0 + 1024, B)
                    kc = self.k_cache[l, s0:s1, :, :kv_end, :].to(torch.bfloat16)
                    vc = self.v_cache[l, s0:s1, :, :kv_end, :].to(torch.bfloat16)
                    ao = F.scaled_dot_product_attention(q[s0:s1], kc, vc, enable_gqa=True)
                    attn_out[s0:s1] = ao.transpose(1, 2).contiguous().view(s1 - s0, 1, d)
            else:
                kc = self.k_cache[l, :, :, :kv_end, :]
                vc = self.v_cache[l, :, :, :kv_end, :]
                if self._kv_torch_dtype != torch.bfloat16:
                    kc = kc.to(torch.bfloat16)
                    vc = vc.to(torch.bfloat16)
                attn_out = F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True)
                attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, d)
            x = x + F.rms_norm(F.linear(attn_out, W_o), (d,), self.post_attn_norms_bf[l], cfg.rms_norm_eps)

            h = F.rms_norm(x, (d,), self.post_norms_bf[l], cfg.rms_norm_eps)
            gu = F.linear(h, W_gu)
            act = F.silu(gu[..., : cfg.intermediate_size]) * gu[..., cfg.intermediate_size :]
            x = x + F.rms_norm(F.linear(act, W_dn), (d,), self.post_mlp_norms_bf[l], cfg.rms_norm_eps)
            if unpack_stream is not None and self._layer_bufs is not None:
                compute_done_ev[slot] = compute_stream.record_event()
            del W_qkv, W_o, W_gu, W_dn

        x = F.rms_norm(x, (d,), self.final_norm_bf, cfg.rms_norm_eps)
        self.g_logits.copy_(F.linear(x[:, 0, :], self.emb_bf))

    @torch.no_grad()
    def _step_decode(self, pos: int):
        if self.graph is not None:
            self.g_pos.fill_(pos)
            self.g_attn_mask[:, :, :, pos] = 0.0
            self.graph.replay()
        else:
            self._decode_step_layer_by_layer(pos)

    @torch.no_grad()
    def _capture_decode_graph(self, dense_graph: bool = False):
        body_fn = self._decode_step_dense_graph_body if dense_graph else self._decode_step_body
        # Warmup on side stream before capture
        self.g_tok.zero_()
        self.g_pos.fill_(0)
        self.g_attn_mask.fill_(-1e4)
        self.g_attn_mask[:, :, :, 0] = 0.0
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                body_fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            body_fn()
        torch.cuda.synchronize()

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """On-the-spot prefill (builds 1 layer at a time, drops immediately; or uses resident layers in dense mode)."""
        B, S = input_ids.shape
        assert B == self.B and S < self.max_seq_len
        cfg = self.cfg
        d, hq, hkv, hd = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q_dim, kv_dim = hq * hd, hkv * hd

        self.k_cache.zero_()
        self.v_cache.zero_()
        x = F.embedding(input_ids, self.emb_bf)
        cos = self.model.rope_cos[:, :, :S, :]
        sin = self.model.rope_sin[:, :, :S, :]

        if self._dense_layers is None and self._layer_bufs is None and self.use_fused_hip:
            scratch = (
                torch.empty((self.model.qkv_bank.out_dim, self.model.qkv_bank.in_dim), dtype=torch.bfloat16, device=self.device),
                torch.empty((self.model.o_bank.out_dim, self.model.o_bank.in_dim), dtype=torch.bfloat16, device=self.device),
                torch.empty((self.model.gu_bank.out_dim, self.model.gu_bank.in_dim), dtype=torch.bfloat16, device=self.device),
                torch.empty((self.model.dn_bank.out_dim, self.model.dn_bank.in_dim), dtype=torch.bfloat16, device=self.device),
            )
        else:
            scratch = self._layer_bufs[0] if self._layer_bufs else None
        build_fn = self.model._build_4_fused if self.use_fused_hip else (lambda l, bufs=None: self.model._build_4(l))
        for l in range(cfg.num_hidden_layers):
            if self._dense_layers is not None:
                W_qkv, W_o, W_gu, W_dn = self._dense_layers[l]
            else:
                W_qkv, W_o, W_gu, W_dn = build_fn(l, scratch)
            chunk = 512 if B > 512 else B
            for s0 in range(0, B, chunk):
                s1 = min(s0 + chunk, B)
                bc = s1 - s0
                xb = x[s0:s1]
                h = F.rms_norm(xb, (d,), self.in_norms_bf[l], cfg.rms_norm_eps)
                qkv = F.linear(h, W_qkv)
                q = F.rms_norm(qkv[..., :q_dim].view(bc, S, hq, hd).contiguous(), (hd,), self.q_norms_bf[l], cfg.rms_norm_eps).transpose(1, 2)
                k = F.rms_norm(qkv[..., q_dim : q_dim + kv_dim].view(bc, S, hkv, hd).contiguous(), (hd,), self.k_norms_bf[l], cfg.rms_norm_eps).transpose(1, 2)
                v = qkv[..., q_dim + kv_dim :].view(bc, S, hkv, hd).transpose(1, 2)
                q, k = apply_rope(q, k, cos, sin)
                self.k_cache[l, s0:s1, :, :S, :].copy_(k.to(self._kv_torch_dtype) if self._kv_torch_dtype != torch.bfloat16 else k)
                self.v_cache[l, s0:s1, :, :S, :].copy_(v.to(self._kv_torch_dtype) if self._kv_torch_dtype != torch.bfloat16 else v)
                attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(S > 1), enable_gqa=True)
                attn_out = attn_out.transpose(1, 2).contiguous().view(bc, S, d)
                xb = xb + F.rms_norm(F.linear(attn_out, W_o), (d,), self.post_attn_norms_bf[l], cfg.rms_norm_eps)

                h = F.rms_norm(xb, (d,), self.post_norms_bf[l], cfg.rms_norm_eps)
                gu = F.linear(h, W_gu)
                act = F.silu(gu[..., : cfg.intermediate_size]) * gu[..., cfg.intermediate_size :]
                x[s0:s1] = xb + F.rms_norm(F.linear(act, W_dn), (d,), self.post_mlp_norms_bf[l], cfg.rms_norm_eps)
            del W_qkv, W_o, W_gu, W_dn

        x = F.rms_norm(x, (d,), self.final_norm_bf, cfg.rms_norm_eps)
        return F.linear(x[:, -1, :], self.emb_bf)

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        stop_token_ids: Optional[set[int]] = None,
    ) -> torch.Tensor:
        B, S = input_ids.shape
        logits = self.prefill(input_ids)
        next_tok = logits.argmax(dim=-1, keepdim=True)
        out = [input_ids, next_tok]

        self.g_attn_mask.fill_(-1e4)
        self.g_attn_mask[:, :, :, :S] = 0.0

        if stop_token_ids is not None and B == 1 and int(next_tok.item()) in stop_token_ids:
            return torch.cat(out, dim=1)

        for step in range(max_new_tokens - 1):
            pos = S + step
            if pos >= self.max_seq_len:
                break
            self.g_tok.copy_(next_tok)
            self._step_decode(pos)
            next_tok = self.g_logits.argmax(dim=-1, keepdim=True)
            out.append(next_tok.clone())
            if stop_token_ids is not None and B == 1 and int(next_tok.item()) in stop_token_ids:
                break

        return torch.cat(out, dim=1)

    @torch.no_grad()
    def chat(
        self,
        tokenizer,
        user_message: str,
        system_prompt: str = "You are Atom, a chill, friendly, and concise AI assistant built with On-Demand Layer Construction (ODC).",
        max_new_tokens: int = 160,
        temperature: float = 0.6,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        history: Optional[list[tuple[str, str]]] = None,
    ) -> tuple[str, int]:
        """Standard ChatML multi-turn chat helper with immediate `<|im_end|>` / EOS stopping."""
        assert self.B == 1, "chat() expects batch_size=1"
        stop_ids = {int(tokenizer.eos_token_id)}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)

        turns = list(history) if history else []
        # Build ChatML prompt and auto-trim oldest turns if it exceeds max_seq_len - max_new_tokens
        while True:
            parts = [f"<|im_start|>system\n{system_prompt}<|im_end|>\n"]
            for u_prev, a_prev in turns:
                parts.append(f"<|im_start|>user\n{u_prev}<|im_end|>\n<|im_start|>assistant\n{a_prev}<|im_end|>\n")
            parts.append(f"<|im_start|>user\n{user_message}<|im_end|>\n<|im_start|>assistant\n")
            prompt = "".join(parts)
            ids = tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
            if ids.shape[1] + min(max_new_tokens, 64) < self.max_seq_len or not turns:
                break
            turns.pop(0)
        S = ids.shape[1]
        if S >= self.max_seq_len - 1:
            ids = ids[:, -(self.max_seq_len - 2) :]
            S = ids.shape[1]
        logits = self.prefill(ids)[0]
        generated: list[int] = []
        # Include recent previous assistant tokens in repetition penalty to break multi-turn copy loops!
        prev_asst_ids: list[int] = []
        if turns:
            for _, a_prev in turns[-2:]:
                prev_asst_ids.extend(tokenizer.encode(a_prev, add_special_tokens=False)[-64:])

        def _sample(lg: torch.Tensor) -> int:
            l = lg.float().clone()
            if repetition_penalty != 1.0 and (generated or prev_asst_ids):
                uniq = list(set(generated) | set(prev_asst_ids))
                vals = l[uniq]
                l[uniq] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
            if temperature <= 1e-5:
                return int(l.argmax().item())
            probs = F.softmax(l / temperature, dim=-1)
            sp, sidx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            mask = cdf > top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            sp[mask] = 0.0
            sp /= sp.sum()
            return int(sidx[torch.multinomial(sp, 1)].item())

        nxt = _sample(logits)
        self.g_attn_mask.fill_(-1e4)
        self.g_attn_mask[:, :, :, :S] = 0.0

        for step in range(max_new_tokens):
            if nxt in stop_ids:
                break
            generated.append(nxt)
            pos = S + step
            if pos >= self.max_seq_len:
                break
            self.g_tok.fill_(nxt)
            self._step_decode(pos)
            nxt = _sample(self.g_logits[0])

        text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, len(generated)


# Clean public Atom ODC aliases (backward-compatible with V14* class names)
AtomODCConfig = V14Config
AtomODC = V14StandaloneLM
AtomODCGenerator = V14HipGraphGenerator
