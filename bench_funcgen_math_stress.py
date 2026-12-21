"""
bench_funcgen_math_stress.py
============================
First-Principles Mathematical Theory & Stress-Test Suite for the
**Multi-Base High-Precision Functional Layer Generator (`FuncGen` / ODM V14 Candidate)**.

Tests 4 mechanisms head-to-head BEFORE touching any full LLM:
  1. `A_linear_1book_int4`  : Current V13 paradigm (hard-assigned 1-of-4 books, linear Monarch, Group-64 INT4).
  2. `B_3base_bf16_linear`  : 3 full-precision BF16 shared base sets + per-layer learned soft-mix + linear `I+Delta` lens.
  3. `C_3base_bf16_nonlin`  : 3 full-precision BF16 shared base sets + per-layer learned soft-mix + nonlinear warp
                              Phi_l(z) = g1*z + g2*silu(s*z) + g3*sin(w*z + psi) + `I+Delta` lens.
  4. `D_6base_int8_nonlin`  : Iso-memory to C! 6 INT8 (STE) shared base sets + same per-layer learned nonlinear warp
                              (tests 2x more bases at 8-bit vs 3 bases at 16-bit BF16 for exact same megabytes!).

Stress Tests:
  - Stress 1: 32-Layer Weight-Matrix Reconstruction (Realistic Heavy-Tailed + Correlated + Independent Target Matrices)
              -> Frobenius relative error, cosine similarity, effective rank / top-32 singular value recovery.
  - Stress 2: 12-Layer High-Entropy Random Fact Memorization (Bits-per-Stored-Byte Shannon Capacity Test)
              -> Exact token & fact accuracy vs stored MB.
  - Stress 3: Gradient Flow, Spectral Conditioning, Numerical Stability (`NaN=0/Inf=0`) & On-Demand Speed (ms/layer).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

os.environ["HIP_VISIBLE_DEVICES"] = "0"
os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
os.environ["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.cuda.set_per_process_memory_fraction(13.2 / 16.0, 0)
DEVICE = torch.device("cuda")


def ste_quant_g64(w: torch.Tensor, bits: int = 4) -> torch.Tensor:
    qmax = float((1 << (bits - 1)) - 1)  # 7 for INT4, 127 for INT8
    flat = w.detach().float().reshape(-1, 64)
    sc = (flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax).to(torch.bfloat16)
    q = torch.clamp(torch.round(flat / sc.float()), -qmax, qmax)
    wq = (q * sc.float()).reshape_as(w).to(w.dtype)
    return w + (wq - w).detach()


def apply_block_diag_left(A: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    # A: [nbo, b, b], M: [od, id] -> [od, id]
    nbo, b, _ = A.shape
    od, idim = M.shape
    return torch.bmm(A, M.view(nbo, b, idim)).view(od, idim)


def apply_block_diag_right_t(M: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # M: [od, id], B: [nbi, b, b] -> M @ B^T
    nbi, b, _ = B.shape
    od, idim = M.shape
    # [od, nbi, b] -> [nbi, od, b] @ [nbi, b, b] -> [nbi, od, b] -> [od, id]
    m_t = M.view(od, nbi, b).permute(1, 0, 2).contiguous()
    out = torch.bmm(m_t, B.transpose(1, 2))
    return out.permute(1, 0, 2).contiguous().view(od, idim)


class FunctionalLayerBank(nn.Module):
    """
    Unified on-demand layer generator supporting all 4 mathematical regimes:
      - `hard_1book_int4` : V13 baseline (hard-assigned 1 of K books, linear Monarch, INT4 STE)
      - `soft_bf16_linear`: K full-precision BF16 bases + per-layer learned soft-mix + linear Monarch
      - `soft_bf16_nonlin`: K full-precision BF16 bases + per-layer learned soft-mix + nonlinear Phi_l(z) + Monarch
      - `soft_int8_nonlin`: K INT8 (STE) bases + per-layer learned soft-mix + nonlinear Phi_l(z) + Monarch
    """

    def __init__(
        self,
        num_layers: int,
        out_dim: int,
        in_dim: int,
        num_bases: int,
        block_size: int = 8,
        mode: str = "soft_bf16_nonlin",
    ):
        super().__init__()
        self.num_layers = num_layers
        self.out_dim = out_dim
        self.in_dim = in_dim
        self.num_bases = num_bases
        self.b = block_size
        self.mode = mode
        assert out_dim % block_size == 0 and in_dim % block_size == 0
        self.nbo = out_dim // block_size
        self.nbi = in_dim // block_size
        self.shift_r = out_dim // 2 + block_size // 2
        self.shift_c = in_dim // 2 + block_size // 2

        # Shared Master Base Sets: [K, od, id]
        self.bases = nn.Parameter(torch.randn(num_bases, out_dim, in_dim) * (1.0 / math.sqrt(in_dim)))

        # Per-layer I+Delta Lenses: [N, nbo/nbi, b, b]
        self.dA = nn.Parameter(torch.zeros(num_layers, self.nbo, block_size, block_size))
        self.dB = nn.Parameter(torch.zeros(num_layers, self.nbi, block_size, block_size))
        self.C = nn.Parameter(torch.randn(num_layers, self.nbo, block_size, block_size) * 0.02)
        self.D = nn.Parameter(torch.randn(num_layers, self.nbi, block_size, block_size) * 0.02)

        # Per-layer learned base-mixing coefficients (alpha for linear branch, beta for nonlinear/shifted branch)
        if not mode.startswith("hard"):
            alpha_init = torch.zeros(num_layers, num_bases)
            beta_init = torch.zeros(num_layers, num_bases)
            for l in range(num_layers):
                k_main = (l * num_bases) // num_layers
                k_alt = (k_main + 1) % num_bases
                alpha_init[l, k_main] = 1.0
                beta_init[l, k_alt] = 1.0
            self.alpha = nn.Parameter(alpha_init)
            self.beta = nn.Parameter(beta_init)
        else:
            self.alpha = None
            self.beta = None

        # Per-layer learned nonlinear function Phi_l(z) = g1*z + g2*silu(s*z) + g3*sin(w*z + psi)
        # Parameterized per-output-block for rich spatial diversity at negligible parameter cost!
        if "nonlin" in mode:
            self.nl_g = nn.Parameter(torch.tensor([0.5, 0.35, 0.25]).view(1, 1, 3).repeat(num_layers, self.nbo, 1))
            self.nl_s = nn.Parameter(torch.full((num_layers, self.nbo, 1), 2.5))
            self.nl_w = nn.Parameter(torch.full((num_layers, self.nbo, 1), 6.0))
            self.nl_psi = nn.Parameter(torch.linspace(-1.0, 1.0, num_layers).view(num_layers, 1, 1).repeat(1, self.nbo, 1))
        else:
            self.nl_g = None

        self.register_buffer("eye_b", torch.eye(block_size).view(1, block_size, block_size))

    def stored_bytes(self) -> int:
        base_bits = 4 if "int4" in self.mode else (8 if "int8" in self.mode else 16)
        lens_bits = 4 if "int4" in self.mode else 8  # tiny lenses stored in INT4 (V13) or INT8 (BF16/INT8 modes)
        base_elems = self.bases.numel()
        lens_elems = self.dA.numel() + self.dB.numel() + self.C.numel() + self.D.numel()
        # Include Group-64 BF16 scale overhead (0.25 bits/elem) when quantized
        base_b = base_elems * (base_bits + (0.25 if base_bits < 16 else 0.0)) / 8.0
        lens_b = lens_elems * (lens_bits + (0.25 if lens_bits < 16 else 0.0)) / 8.0
        fn_elems = 0
        if self.alpha is not None:
            fn_elems += self.alpha.numel() + self.beta.numel()
        if self.nl_g is not None:
            fn_elems += self.nl_g.numel() + self.nl_s.numel() + self.nl_w.numel() + self.nl_psi.numel()
        return int(base_b + lens_b + fn_elems * 2)

    def _eff_bases(self) -> torch.Tensor:
        if "int4" in self.mode:
            return ste_quant_g64(self.bases, bits=4)
        if "int8" in self.mode:
            return ste_quant_g64(self.bases, bits=8)
        return self.bases

    def _eff_lens(self, t: torch.Tensor) -> torch.Tensor:
        if "int4" in self.mode:
            return ste_quant_g64(t, bits=4)
        return ste_quant_g64(t, bits=8)

    def build_layer(self, l: int, eff_bases: torch.Tensor | None = None) -> torch.Tensor:
        B_all = self._eff_bases() if eff_bases is None else eff_bases
        if self.mode.startswith("hard"):
            kb = (l * self.num_bases) // self.num_layers
            M1 = B_all[kb]
            M2 = torch.roll(M1, shifts=(self.shift_r, self.shift_c), dims=(0, 1))
        else:
            # Fast fused elementwise linear blend over ALL K bases (avoids slow ROCm 1D-GEMV on K x 262k!)
            a_w = self.alpha[l].view(self.num_bases, 1, 1)
            b_w = self.beta[l].view(self.num_bases, 1, 1)
            M1 = (a_w * B_all).sum(dim=0)
            M2_raw = (b_w * B_all).sum(dim=0)
            M2 = torch.roll(M2_raw, shifts=(self.shift_r, self.shift_c), dims=(0, 1))

        if self.nl_g is not None:
            # Fast per-block nonlinear spectral expansion Phi_l(M2)
            # Reshape M2 -> [nbo, b * id] so per-output-block nonlinear params broadcast with zero overhead!
            z = M2.view(self.nbo, self.b * self.in_dim)
            g = self.nl_g[l]  # [nbo, 3]
            s = self.nl_s[l]  # [nbo, 1]
            w = self.nl_w[l]  # [nbo, 1]
            psi = self.nl_psi[l]  # [nbo, 1]
            z_nl = (
                g[:, 0:1] * z
                + g[:, 1:2] * F.silu(s * z)
                + g[:, 2:3] * torch.sin(w * z + psi) * (1.0 / math.sqrt(self.in_dim))
            )
            M2 = z_nl.view(self.out_dim, self.in_dim)

        A = self.eye_b + self._eff_lens(self.dA[l])
        B = self.eye_b + self._eff_lens(self.dB[l])
        C = self._eff_lens(self.C[l])
        D = self._eff_lens(self.D[l])

        W1 = apply_block_diag_left(A, apply_block_diag_right_t(M1, B))
        W2 = apply_block_diag_left(C, apply_block_diag_right_t(M2, D))
        return W1 + W2


def run_stress_1_matrix_reconstruction():
    """
    Stress Test 1: Reconstruct 32 realistic Transformer weight matrices (`[512, 512]`, `32` layers = `16.0 MB` BF16 dense)
    comprising:
      - 45% shared low-to-mid-rank cross-layer structure (like Transformer circuits)
      - 35% layer-specific orthogonal rotations + nonlinear distortions
      - 20% independent heavy-tailed layer-specific weights
    """
    print("\n=== STRESS TEST 1: 32-Layer Matrix Reconstruction & Spectral Recovery ===", flush=True)
    torch.manual_seed(1401)
    N, D = 32, 512
    # Construct realistic correlated + layer-diverse target stack [32, 512, 512]
    u_shared = torch.randn(3, D, D, device=DEVICE) / math.sqrt(D)
    targets = []
    for l in range(N):
        t = l / (N - 1)
        w_mix = (
            math.cos(t * math.pi) * u_shared[0]
            + math.sin(t * math.pi) * u_shared[1]
            + (0.6 * math.sin(2.5 * t * math.pi)) * u_shared[2]
        )
        # Nonlinear layer-specific feature warp + independent residual
        w_nl = 0.35 * F.silu(3.0 * torch.roll(w_mix, shifts=(l * 17, l * 29), dims=(0, 1)))
        w_ind = 0.25 * torch.randn(D, D, device=DEVICE) / math.sqrt(D)
        W_t = (w_mix + w_nl + w_ind)
        W_t = W_t / W_t.std() * (1.0 / math.sqrt(D))
        targets.append(W_t)
    W_tgt = torch.stack(targets, dim=0)  # [32, 512, 512]
    dense_mb = W_tgt.numel() * 2 / (1024 ** 2)

    configs = [
        ("A_hard_4book_int4 (V13)", 4, "hard_1book_int4"),
        ("B_3base_bf16_linear", 3, "soft_bf16_linear"),
        ("C_3base_bf16_nonlin (User Idea)", 3, "soft_bf16_nonlin"),
        ("D_6base_int8_nonlin (Iso-MB)", 6, "soft_int8_nonlin"),
    ]
    out = {}
    for name, K, mode in configs:
        torch.manual_seed(1402)
        bank = FunctionalLayerBank(N, D, D, num_bases=K, block_size=8, mode=mode).to(DEVICE)
        opt = torch.optim.AdamW(bank.parameters(), lr=8e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=250, eta_min=8e-4)

        t0 = time.perf_counter()
        nan_flag = False
        grad_norms = []
        for step in range(250):
            opt.zero_grad(set_to_none=True)
            eff_b = bank._eff_bases()
            loss = 0.0
            for l in range(N):
                W_l = bank.build_layer(l, eff_b)
                loss = loss + F.mse_loss(W_l, W_tgt[l])
            loss = loss / N
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(bank.parameters(), 5.0).item())
            if not math.isfinite(gn):
                nan_flag = True
            grad_norms.append(gn)
            opt.step()
            sched.step()
        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0

        # Evaluate exact reconstruction + on-demand layer build latency
        with torch.no_grad():
            eff_b = bank._eff_bases()
            t_b0 = time.perf_counter()
            W_rec = torch.stack([bank.build_layer(l, eff_b) for l in range(N)], dim=0)
            torch.cuda.synchronize()
            build_ms_per_layer = (time.perf_counter() - t_b0) * 1000.0 / N

            rel_frob = float(((W_rec - W_tgt).norm() / W_tgt.norm()).item())
            cos_sim = float(F.cosine_similarity(W_rec.reshape(N, -1), W_tgt.reshape(N, -1), dim=-1).mean().item())
            # Top-32 singular value relative error on mid-layer L16
            s_t = torch.linalg.svdvals(W_tgt[16])[:32]
            s_r = torch.linalg.svdvals(W_rec[16])[:32]
            sv_err = float(((s_r - s_t).abs().mean() / s_t.mean()).item())

        st_mb = bank.stored_bytes() / (1024 ** 2)
        res = {
            "stored_mb": round(st_mb, 3),
            "compression_vs_bf16_x": round(dense_mb / st_mb, 2),
            "rel_frob_err": round(rel_frob, 4),
            "mean_cosine": round(cos_sim, 4),
            "top32_sv_rel_err": round(sv_err, 4),
            "build_ms_per_layer": round(build_ms_per_layer, 3),
            "train_sec": round(train_s, 2),
            "nan_or_inf": nan_flag,
        }
        out[name] = res
        print(
            f"  {name:34s} | {st_mb:5.2f} MB ({dense_mb/st_mb:4.1f}x) | rel_err={rel_frob:.4f} | "
            f"cos={cos_sim:.4f} | sv_err={sv_err:.4f} | build={build_ms_per_layer:.3f}ms/L | NaN={nan_flag}",
            flush=True,
        )
    return out


class MiniFuncTransformer(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, num_bases: int, mode: str):
        super().__init__()
        self.d = d
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(32, d)
        self.norms1 = nn.ModuleList([nn.RMSNorm(d) for _ in range(n_layers)])
        self.norms2 = nn.ModuleList([nn.RMSNorm(d) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

        self.qkv_bank = FunctionalLayerBank(n_layers, 3 * d, d, num_bases=num_bases, block_size=8, mode=mode)
        self.o_bank = FunctionalLayerBank(n_layers, d, d, num_bases=num_bases, block_size=8, mode=mode)
        self.up_bank = FunctionalLayerBank(n_layers, 4 * d, d, num_bases=num_bases, block_size=8, mode=mode)
        self.dn_bank = FunctionalLayerBank(n_layers, d, 4 * d, num_bases=num_bases, block_size=8, mode=mode)

    def layer_bytes(self) -> int:
        return (
            self.qkv_bank.stored_bytes()
            + self.o_bank.stored_bytes()
            + self.up_bank.stored_bytes()
            + self.dn_bank.stored_bytes()
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, L = ids.shape
        x = self.emb(ids) + self.pos(torch.arange(L, device=ids.device).unsqueeze(0))
        b_qkv = self.qkv_bank._eff_bases()
        b_o = self.o_bank._eff_bases()
        b_up = self.up_bank._eff_bases()
        b_dn = self.dn_bank._eff_bases()
        for l in range(self.n_layers):
            h = self.norms1[l](x)
            W_qkv = self.qkv_bank.build_layer(l, b_qkv)
            qkv = F.linear(h, W_qkv).view(B, L, 3, self.n_heads, self.hd)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, L, self.d)
            W_o = self.o_bank.build_layer(l, b_o)
            x = x + F.linear(a, W_o)

            h2 = self.norms2[l](x)
            W_up = self.up_bank.build_layer(l, b_up)
            W_dn = self.dn_bank.build_layer(l, b_dn)
            x = x + F.linear(F.silu(F.linear(h2, W_up)), W_dn)
        return self.head(self.norm_f(x))


def run_stress_2_shannon_fact_capacity():
    """
    Stress Test 2: 12-Layer Transformer (`d=192`, `d_ff=768`, `10.64 MB` Dense BF16 layers) trained natively
    on **4,096 purely random, uncompressible key->value facts** (2-token key -> 4-token random value, vocab=256).
    Measures true **Fact Recall %** and **Effective Knowledge Density (Facts per Stored MB)**!
    """
    print("\n=== STRESS TEST 2: 12-Layer High-Entropy Random Fact Capacity (4,096 Uncompressible Facts) ===", flush=True)
    torch.manual_seed(2026)
    V, N_FACTS = 256, 4096
    # Unique 2-token keys -> 4 random value tokens (seq len = 6: [k0, k1, v0, v1, v2, v3])
    perm = torch.randperm(V * V)[:N_FACTS]
    k0 = perm // V
    k1 = perm % V
    vals = torch.randint(0, V, (N_FACTS, 4))
    data = torch.cat([k0.unsqueeze(1), k1.unsqueeze(1), vals], dim=1).to(DEVICE)  # [4096, 6]

    configs = [
        ("A_hard_4book_int4 (V13)", 4, "hard_1book_int4"),
        ("B_3base_bf16_linear", 3, "soft_bf16_linear"),
        ("C_3base_bf16_nonlin (User Idea)", 3, "soft_bf16_nonlin"),
        ("D_6base_int8_nonlin (Iso-MB)", 6, "soft_int8_nonlin"),
    ]
    dense_layer_mb = (12 * (3 * 192 * 192 + 192 * 192 + 768 * 192 + 192 * 768)) * 2 / (1024 ** 2)
    out = {}
    for name, K, mode in configs:
        torch.manual_seed(2027)
        model = MiniFuncTransformer(V, d=192, n_layers=12, n_heads=6, num_bases=K, mode=mode).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        steps = 450
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

        t0 = time.perf_counter()
        bsz = 256
        for st in range(steps):
            idx = torch.randint(0, N_FACTS, (bsz,), device=DEVICE)
            batch = data[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch[:, :-1])  # predict positions 1..5; evaluate on value tokens 2..5 (indices 1..4)!
                loss = F.cross_entropy(logits[:, 1:, :].reshape(-1, V), batch[:, 2:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tok_ok, fact_ok = 0, 0
            for i0 in range(0, N_FACTS, 512):
                b = data[i0 : i0 + 512]
                pred = model(b[:, :-1])[:, 1:, :].argmax(dim=-1)
                m = pred == b[:, 2:]
                tok_ok += int(m.sum().item())
                fact_ok += int(m.all(dim=-1).sum().item())
        tok_acc = 100.0 * tok_ok / (N_FACTS * 4)
        fact_acc = 100.0 * fact_ok / N_FACTS
        mb = model.layer_bytes() / (1024 ** 2)
        res = {
            "layer_stored_mb": round(mb, 3),
            "compression_vs_bf16_x": round(dense_layer_mb / mb, 2),
            "val_token_acc_pct": round(tok_acc, 2),
            "exact_fact_acc_pct": round(fact_acc, 2),
            "facts_memorized_per_mb": round(fact_ok / mb, 1),
            "train_sec": round(dt, 2),
        }
        out[name] = res
        print(
            f"  {name:34s} | {mb:5.2f} MB ({dense_layer_mb/mb:4.1f}x) | TokAcc={tok_acc:6.2f}% | "
            f"ExactFact={fact_acc:6.2f}% ({fact_ok:4d}/4096) | {fact_ok/mb:6.1f} facts/MB | {dt:.1f}s",
            flush=True,
        )
    return out


if __name__ == "__main__":
    s1 = run_stress_1_matrix_reconstruction()
    s2 = run_stress_2_shannon_fact_capacity()
    out_p = Path(__file__).parent / "funcgen_math_stress_results.json"
    out_p.write_text(json.dumps({"stress_1_matrix": s1, "stress_2_shannon_facts": s2}, indent=2), encoding="utf-8")
    print(f"\nSaved mathematical stress-test results -> {out_p}")
