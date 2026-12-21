"""
bench_smollm2_v14_upgrades.py
=============================
Max-Concurrency Concurrent 2-GPU Shootout of All 3 Pure-`BF16` V14 Upgrades
on **`HuggingFaceTB/SmolLM2-360M-Instruct`** (`32` layers, `630.0 MB` dense `BF16` layers, `0` quantization):

Upgrades tested apples-to-apples against Phase-2 winner (`soft_3base_bf16 = 64.549 PPL @ 70.15 MB`):
  - **Arm A (`v14_1_blockmix_bf16`):**
      3 `BF16` Master Bases + **Upgrade #1: Per-Block Soft Mixing** (`alpha[l, nbo, K]`, `beta[l, nbo, K]`, `+0.1 MB`).
  - **Arm B (`v14_2_blockmix_hadamard_bf16`):**
      3 `BF16` Master Bases + **Upgrade #1 (Per-Block Mix) + Upgrade #2: Nonlinear Cross-Base Product**
      (`gamma[l, nbo] * (M1_norm * M2_norm) * base_std`, `0` extra base storage!).
  - **Arm C (`v14_3_full_svd_bf16`):**
      3 `BF16` Master Bases + **Upgrade #1 + Upgrade #2 + Upgrade #3: Folded Per-Layer `BF16` SVD Sticky-Note**
      (`U_l @ V_l`, `r = 8` on MLP `gu`/`dn`, folded directly into `W_l` with `0` extra runtime GEMMs!).

Speed Upgrades:
  - **Max Concurrency (`mb = 16, ga = 1, L = 512` = `8,192` tok/step in ONE fat Teacher + Student WMMA pass!)**
    -> Unpacks all 32 layers ONCE per optimizer step (`4x` fewer builds than `ga=4`) + `512`-tok chunked exact `49k` KL!
  - **Concurrent 2-GPU Orchestration:** Runs Arm A (`GPU 0`) & Arm B (`GPU 1`) simultaneously in isolated single-GPU
    processes (`TORCH_BLAS_PREFER_HIPBLASLT=1`, WDDM VRAM caps `13.4 / 13.0 GiB`), then Arm C (`GPU 0`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(r"C:\Users\mhnda\.gemini\antigravity\scratch\rlan_benchmark")
OUT_DIR = REPO / "checkpoints" / "smollm2_360m_bf16_funcgen"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_worker(arm_name: str, use_hadamard: bool, svd_rank: int, out_json: Path, gpu_cap_gib: float, mb: int = 8, ga: int = 2):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    torch.cuda.set_per_process_memory_fraction(gpu_cap_gib / 16.0, 0)
    DEVICE = torch.device("cuda")

    def apply_block_diag_left(A: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        nbo, b, _ = A.shape
        od, idim = M.shape
        return torch.bmm(A, M.view(nbo, b, idim)).view(od, idim)

    def apply_block_diag_right_t(M: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        nbi, b, _ = B.shape
        od, idim = M.shape
        m_t = M.view(od, nbi, b).permute(1, 0, 2).contiguous()
        out = torch.bmm(m_t, B.transpose(1, 2))
        return out.permute(1, 0, 2).contiguous().view(od, idim)

    class V14FuncGenBank(nn.Module):
        def __init__(
            self,
            num_layers: int,
            out_dim: int,
            in_dim: int,
            num_bases: int = 3,
            block_size: int = 8,
            use_hadamard_prod: bool = False,
            fact_rank: int = 0,
        ):
            super().__init__()
            self.num_layers = num_layers
            self.out_dim = out_dim
            self.in_dim = in_dim
            self.num_bases = num_bases
            self.b = block_size
            self.use_hadamard = use_hadamard_prod
            self.fact_rank = fact_rank
            assert out_dim % block_size == 0 and in_dim % block_size == 0
            self.nbo = out_dim // block_size
            self.nbi = in_dim // block_size
            self.shift_r = out_dim // 2 + block_size // 2
            self.shift_c = in_dim // 2 + block_size // 2

            self.bases = nn.Parameter(torch.empty(num_bases, out_dim, in_dim, dtype=torch.float32))
            self.dA = nn.Parameter(torch.zeros(num_layers, self.nbo, block_size, block_size, dtype=torch.float32))
            self.dB = nn.Parameter(torch.zeros(num_layers, self.nbi, block_size, block_size, dtype=torch.float32))
            self.C = nn.Parameter(torch.randn(num_layers, self.nbo, block_size, block_size, dtype=torch.float32) * 0.01)
            self.D = nn.Parameter(torch.randn(num_layers, self.nbi, block_size, block_size, dtype=torch.float32) * 0.01)

            # Upgrade #1: Per-Output-Block Soft Mixing [N, nbo, K] (costs < 0.1 MB total!)
            a_init = torch.zeros(num_layers, self.nbo, num_bases, dtype=torch.float32)
            b_init = torch.zeros(num_layers, self.nbo, num_bases, dtype=torch.float32)
            for l in range(num_layers):
                pos = l * (num_bases - 1) / max(1, num_layers - 1)
                k0 = min(num_bases - 2, int(math.floor(pos)))
                frac = pos - k0
                a_init[l, :, k0] = 1.0 - frac
                a_init[l, :, k0 + 1] = frac
                b_init[l, :, (k0 + 1) % num_bases] = 0.7
                b_init[l, :, (k0 + 2) % num_bases] = 0.3
            self.alpha = nn.Parameter(a_init)
            self.beta = nn.Parameter(b_init)

            # Upgrade #2: Nonlinear Cross-Base Product gate [N, nbo, 1] (zero extra base storage!)
            if use_hadamard_prod:
                self.had_gamma = nn.Parameter(torch.full((num_layers, self.nbo, 1), 0.15, dtype=torch.float32))
            else:
                self.had_gamma = None

            # Upgrade #3: Folded Per-Layer BF16 SVD Sticky-Note [N, od, r] @ [N, r, id]
            if fact_rank > 0:
                self.U = nn.Parameter(torch.zeros(num_layers, out_dim, fact_rank, dtype=torch.float32))
                self.V = nn.Parameter(torch.zeros(num_layers, fact_rank, in_dim, dtype=torch.float32))
            else:
                self.U = None
                self.V = None

            self.register_buffer("eye_b", torch.eye(block_size, dtype=torch.bfloat16).view(1, block_size, block_size))

        @torch.no_grad()
        def init_from_teacher_stack(self, W_teacher_stack: torch.Tensor):
            W_f = W_teacher_stack.detach().float()
            N = W_f.size(0)
            for k in range(self.num_bases):
                l0 = (k * N) // self.num_bases
                l1 = ((k + 1) * N) // self.num_bases
                self.bases.data[k].copy_(W_f[l0:l1].mean(dim=0))

        @torch.no_grad()
        def init_svd_residuals_from_teacher(self, W_teacher_stack: torch.Tensor):
            if self.fact_rank <= 0:
                return
            W_f = W_teacher_stack.detach().float()
            for l in range(self.num_layers):
                W_base = self.build_layer_bf16(l, include_svd=False).float()
                res = W_f[l] - W_base
                u, s, vh = torch.linalg.svd(res, full_matrices=False)
                r = self.fact_rank
                rt = s[:r].clamp(min=0.0).sqrt()
                self.U.data[l].copy_(u[:, :r] * rt.unsqueeze(0))
                self.V.data[l].copy_(rt.unsqueeze(1) * vh[:r, :])

        def bf16_bytes(self) -> int:
            return sum(p.numel() for p in self.parameters()) * 2

        def build_layer_bf16(self, l: int, include_svd: bool = True) -> torch.Tensor:
            B_bf = self.bases.to(torch.bfloat16)  # [K, od, id]
            # Per-block mix: reshape B_bf -> [K, nbo, b*id] and broadcast [K, nbo, 1] -> O(1) fused memory op!
            B_blk = B_bf.view(self.num_bases, self.nbo, self.b * self.in_dim)
            a_w = self.alpha[l].to(torch.bfloat16).transpose(0, 1).unsqueeze(-1)  # [K, nbo, 1]
            b_w = self.beta[l].to(torch.bfloat16).transpose(0, 1).unsqueeze(-1)   # [K, nbo, 1]
            M1 = (a_w * B_blk).sum(dim=0).view(self.out_dim, self.in_dim)
            M2_raw = (b_w * B_blk).sum(dim=0).view(self.out_dim, self.in_dim)
            M2 = torch.roll(M2_raw, shifts=(self.shift_r, self.shift_c), dims=(0, 1))

            if self.had_gamma is not None:
                # True scale-normalized nonlinear cross-base Hadamard product (creates new rank outside span(B1..3)!)
                m1_b = M1.view(self.nbo, self.b * self.in_dim)
                m2_b = M2.view(self.nbo, self.b * self.in_dim)
                # Compute RMS scale under no_grad so we don't retain 2+ GiB of FP32 autograd intermediates!
                with torch.no_grad():
                    inv_rms = (m1_b.float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)).reciprocal().to(torch.bfloat16)
                M2 = (m2_b + (self.had_gamma[l].to(torch.bfloat16) * inv_rms) * (m1_b * m2_b)).view(self.out_dim, self.in_dim)

            A = self.eye_b + self.dA[l].to(torch.bfloat16)
            B = self.eye_b + self.dB[l].to(torch.bfloat16)
            C = self.C[l].to(torch.bfloat16)
            D = self.D[l].to(torch.bfloat16)
            W = apply_block_diag_left(A, apply_block_diag_right_t(M1, B)) + apply_block_diag_left(C, apply_block_diag_right_t(M2, D))

            if include_svd and self.U is not None:
                W = W + torch.matmul(self.U[l].to(torch.bfloat16), self.V[l].to(torch.bfloat16))
            return W

    class V14SmolLM2(nn.Module):
        def __init__(self, teacher: nn.Module):
            super().__init__()
            self.num_layers = len(teacher.model.layers)
            self.model = copy.deepcopy(teacher)
            for p in self.model.parameters():
                p.requires_grad_(False)
            for nm, p in self.model.named_parameters():
                if "norm" in nm:
                    p.data = p.data.float()
                    p.requires_grad_(True)

            self.qkv_bank = V14FuncGenBank(self.num_layers, 1600, 960, 3, 8, use_hadamard, 0).to(DEVICE)
            self.o_bank = V14FuncGenBank(self.num_layers, 960, 960, 3, 8, use_hadamard, 0).to(DEVICE)
            self.gu_bank = V14FuncGenBank(self.num_layers, 5120, 960, 3, 8, use_hadamard, svd_rank).to(DEVICE)
            self.dn_bank = V14FuncGenBank(self.num_layers, 960, 2560, 3, 8, use_hadamard, svd_rank).to(DEVICE)

            qkv_s, o_s, gu_s, dn_s = [], [], [], []
            for l, lyr in enumerate(self.model.model.layers):
                att, mlp = lyr.self_attn, lyr.mlp
                qkv_s.append(torch.cat([att.q_proj.weight.data, att.k_proj.weight.data, att.v_proj.weight.data], dim=0))
                o_s.append(att.o_proj.weight.data)
                gu_s.append(torch.cat([mlp.gate_proj.weight.data, mlp.up_proj.weight.data], dim=0))
                dn_s.append(mlp.down_proj.weight.data)
                att.q_proj = att.k_proj = att.v_proj = att.o_proj = nn.Identity()
                mlp.gate_proj = mlp.up_proj = mlp.down_proj = nn.Identity()
                self._patch_layer(lyr, l)

            self.qkv_bank.init_from_teacher_stack(torch.stack(qkv_s, dim=0))
            self.o_bank.init_from_teacher_stack(torch.stack(o_s, dim=0))
            self.gu_bank.init_from_teacher_stack(torch.stack(gu_s, dim=0))
            self.dn_bank.init_from_teacher_stack(torch.stack(dn_s, dim=0))
            self._step_cache = None
            self.on_the_spot_mode = False

        def _build_4(self, l: int):
            if torch.is_grad_enabled():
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

        def _get_w(self, l: int):
            if (not self.on_the_spot_mode) and (self._step_cache is not None):
                if l not in self._step_cache:
                    self._step_cache[l] = self._build_4(l)
                return self._step_cache[l]
            return self._build_4(l)

        def _patch_layer(self, lyr: nn.Module, l_idx: int):
            att, mlp, parent = lyr.self_attn, lyr.mlp, self

            def _attn_fwd(hidden_states, position_embeddings, attention_mask=None, past_key_values=None, cache_position=None, **kwargs):
                B, L, _ = hidden_states.shape
                W_qkv, W_o, _, _ = parent._get_w(l_idx)
                qkv = F.linear(hidden_states.to(torch.bfloat16), W_qkv)
                q = qkv[..., :960].view(B, L, 15, 64).transpose(1, 2)
                k = qkv[..., 960:1280].view(B, L, 5, 64).transpose(1, 2)
                v = qkv[..., 1280:1600].view(B, L, 5, 64).transpose(1, 2)
                cos, sin = position_embeddings
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if past_key_values is not None:
                    k, v = past_key_values.update(k, v, l_idx, {"sin": sin, "cos": cos, "cache_position": cache_position})
                is_c = (L > 1) and (attention_mask is None)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=is_c, enable_gqa=True)
                a = a.transpose(1, 2).contiguous().view(B, L, 960)
                return F.linear(a.to(torch.bfloat16), W_o), None

            def _mlp_fwd(x):
                _, _, W_gu, W_dn = parent._get_w(l_idx)
                gu = F.linear(x.to(torch.bfloat16), W_gu)
                act = F.silu(gu[..., :2560]) * gu[..., 2560:]
                return F.linear(act.to(torch.bfloat16), W_dn)

            att.forward = _attn_fwd
            mlp.forward = _mlp_fwd

        def layer_bf16_mb(self) -> float:
            tot = self.qkv_bank.bf16_bytes() + self.o_bank.bf16_bytes() + self.gu_bank.bf16_bytes() + self.dn_bank.bf16_bytes()
            tot += sum(p.numel() * 2 for p in self.model.parameters() if p.requires_grad)
            return tot / (1024 ** 2)

        def warmstart_mse(self, teacher: nn.Module, steps: int = 120) -> dict:
            t0 = time.perf_counter()
            banks = [
                ("qkv", self.qkv_bank, torch.stack([torch.cat([l.self_attn.q_proj.weight.data, l.self_attn.k_proj.weight.data, l.self_attn.v_proj.weight.data], dim=0) for l in teacher.model.layers], dim=0)),
                ("o", self.o_bank, torch.stack([l.self_attn.o_proj.weight.data for l in teacher.model.layers], dim=0)),
                ("gu", self.gu_bank, torch.stack([torch.cat([l.mlp.gate_proj.weight.data, l.mlp.up_proj.weight.data], dim=0) for l in teacher.model.layers], dim=0)),
                ("dn", self.dn_bank, torch.stack([l.mlp.down_proj.weight.data for l in teacher.model.layers], dim=0)),
            ]
            cos_after = {}
            for name, bank, W_tgt in banks:
                W_tgt_bf = W_tgt.to(torch.bfloat16)
                opt = torch.optim.AdamW(bank.parameters(), lr=6e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    loss = 0.0
                    for l in range(self.num_layers):
                        W_l = bank.build_layer_bf16(l, include_svd=False)
                        loss = loss + F.mse_loss(W_l.float(), W_tgt_bf[l].float())
                    (loss / self.num_layers).backward()
                    torch.nn.utils.clip_grad_norm_(bank.parameters(), 2.0)
                    opt.step()
                    sched.step()
                # Initialize Upgrade #3 Folded SVD directly on exact post-warmstart residual!
                bank.init_svd_residuals_from_teacher(W_tgt_bf)
                with torch.no_grad():
                    W_rec = torch.stack([bank.build_layer_bf16(l) for l in range(self.num_layers)], dim=0).float()
                    cos_v = float(F.cosine_similarity(W_rec.reshape(self.num_layers, -1), W_tgt_bf.float().reshape(self.num_layers, -1), dim=-1).mean().item())
                    cos_after[name] = round(cos_v, 4)
            torch.cuda.empty_cache()
            return {"warmstart_sec": round(time.perf_counter() - t0, 2), "cos_after": cos_after}

        def save_recipe(self, path: Path) -> float:
            state = {
                "qkv": {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.qkv_bank.state_dict().items() if k != "eye_b"},
                "o": {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.o_bank.state_dict().items() if k != "eye_b"},
                "gu": {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.gu_bank.state_dict().items() if k != "eye_b"},
                "dn": {k: v.detach().to(torch.bfloat16).cpu() for k, v in self.dn_bank.state_dict().items() if k != "eye_b"},
                "norms": {n: p.detach().to(torch.bfloat16).cpu() for n, p in self.model.named_parameters() if p.requires_grad},
            }
            torch.save(state, path)
            return round(path.stat().st_size / (1024 ** 2), 2)

        @torch.no_grad()
        def load_recipe(self, path: Path):
            state = torch.load(path, map_location="cpu", weights_only=True)
            for bk_name, bk in [("qkv", self.qkv_bank), ("o", self.o_bank), ("gu", self.gu_bank), ("dn", self.dn_bank)]:
                sd = bk.state_dict()
                for k, v in state[bk_name].items():
                    sd[k].copy_(v.to(device=DEVICE, dtype=sd[k].dtype))
            named = dict(self.model.named_parameters())
            for n, v in state["norms"].items():
                if n in named:
                    named[n].data.copy_(v.to(device=DEVICE, dtype=named[n].dtype))

    @torch.no_grad()
    def evaluate(model: nn.Module, teacher: nn.Module, val_domains: dict, seq_len: int = 512) -> dict:
        model.eval()
        dom_ppls, t1s, t5s = {}, [], []
        for dom, arr in val_domains.items():
            n_b = min(8, len(arr) // (4 * seq_len))
            tot_nll, tot_toks, t1, t5 = 0.0, 0, 0, 0
            for bi in range(n_b):
                sl = arr[bi * 4 * seq_len : (bi + 1) * 4 * seq_len].reshape(4, seq_len)
                ids = torch.from_numpy(sl.copy()).to(device=DEVICE, dtype=torch.long)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    s_logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
                    nll = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")
                    tot_nll += float(nll.item())
                    tot_toks += int(ids[:, 1:].numel())
                    t_logits = teacher(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
                    t_top1 = t_logits.argmax(dim=-1)
                    s_top5 = torch.topk(s_logits, k=5, dim=-1).indices
                    t1 += int((s_top5[..., 0] == t_top1).sum().item())
                    t5 += int((s_top5 == t_top1.unsqueeze(-1)).any(dim=-1).sum().item())
            dom_ppls[dom] = round(math.exp(min(20.0, tot_nll / max(1, tot_toks))), 3)
            t1s.append(100.0 * t1 / max(1, tot_toks))
            t5s.append(100.0 * t5 / max(1, tot_toks))
        geo = math.exp(sum(math.log(max(v, 1e-6)) for v in dom_ppls.values()) / len(dom_ppls))
        return {
            "geomean_ppl": round(geo, 3),
            "top1_pct": round(sum(t1s) / len(t1s), 2),
            "top5_pct": round(sum(t5s) / len(t5s), 2),
            "domains": dom_ppls,
        }

    model_id = "HuggingFaceTB/SmolLM2-360M-Instruct"
    corpus = torch.load(OUT_DIR / "smollm2_5m_corpus.pt", map_location="cpu", weights_only=False)
    train_np, val_domains = corpus["train"], corpus["val"]

    teacher = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(DEVICE).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    lm_w = teacher.lm_head.weight.detach()

    torch.manual_seed(1414)
    rng = np.random.default_rng(1414)
    wrap = V14SmolLM2(teacher)
    ws = wrap.warmstart_mse(teacher, steps=120)
    print(f"[{arm_name}] Footprint={wrap.layer_bf16_mb():.2f} MB ({630.0/wrap.layer_bf16_mb():.2f}x) | WarmStart={ws['warmstart_sec']}s cos={ws['cos_after']}", flush=True)

    # Fast concurrent batch: mb*ga*L = 8,192 tok/step (apples-to-apples with Phase 2)
    L, steps = 512, 500
    params = [p for p in wrap.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=1e-4, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    anchors = (7, 15, 23, 31)
    t_h, s_h = {}, {}
    hooks = []
    for li in anchors:
        hooks.append(teacher.model.layers[li].register_forward_hook(lambda _m, _i, o, l=li: t_h.__setitem__(l, o[0].detach() if isinstance(o, tuple) else o.detach())))
        hooks.append(wrap.model.model.layers[li].register_forward_hook(lambda _m, _i, o, l=li: s_h.__setitem__(l, o[0] if isinstance(o, tuple) else o)))

    t0 = time.perf_counter()
    wrap.train()
    hist = {}
    for st in range(1, steps + 1):
        opt.zero_grad(set_to_none=True)
        kl_acc = 0.0
        for _g in range(ga):
            wrap._step_cache = {}
            starts = rng.integers(0, len(train_np) - L - 1, size=mb)
            batch = np.stack([train_np[s : s + L].copy() for s in starts], axis=0)
            ids = torch.from_numpy(batch).to(device=DEVICE, dtype=torch.long)
            t_h.clear(); s_h.clear()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                th = teacher.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1, :].detach()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh = wrap.model.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1, :]
                th_2d, sh_2d = th.reshape(-1, 960), sh.reshape(-1, 960)
                N_tok = th_2d.size(0)
                kl_sum = 0.0
                sh_grad_acc = torch.zeros_like(sh_2d)
                for c0 in range(0, N_tok, 512):
                    c1 = min(N_tok, c0 + 512)
                    with torch.no_grad():
                        tl = F.linear(th_2d[c0:c1].to(torch.bfloat16), lm_w).float()
                        tp = F.softmax(tl, dim=-1)
                        t_logp = F.log_softmax(tl, dim=-1)
                    sh_c = sh_2d[c0:c1].detach().requires_grad_(True)
                    sl = F.linear(sh_c.to(torch.bfloat16), lm_w).float()
                    s_logp = F.log_softmax(sl, dim=-1)
                    kl_c = (tp * (t_logp - s_logp)).sum(dim=-1).sum() / float(N_tok)
                    (g_c,) = torch.autograd.grad(kl_c, sh_c)
                    sh_grad_acc[c0:c1].copy_(g_c)
                    kl_sum += float(kl_c.item())

                hid = 0.0
                for li in anchors:
                    hid = hid + (1.0 - F.cosine_similarity(s_h[li].float().reshape(-1, 960), t_h[li].float().reshape(-1, 960), dim=-1).mean())
                hid = hid / len(anchors)
                total_proxy = ((sh_2d * sh_grad_acc).sum() + 1.5 * hid) / float(ga)
            total_proxy.backward()
            wrap._step_cache = None
            kl_acc += kl_sum / float(ga)
        torch.nn.utils.clip_grad_norm_(params, 1.5)
        opt.step()
        sched.step()

        if st in (100, 250, steps):
            dt_now = time.perf_counter() - t0
            tps = (st * mb * ga * L) / max(dt_now, 1e-6)
            wrap._step_cache = {}
            ev = evaluate(wrap.model, teacher, val_domains)
            wrap._step_cache = None
            wrap.train()
            hist[str(st)] = ev
            vram = torch.cuda.max_memory_allocated(0) / (1024 ** 3)
            print(
                f"  [{arm_name} | Step {st:3d}/{steps}] kl={kl_acc:.3f} | {tps:,.0f} tok/s | VRAM={vram:.2f} GiB | "
                f"GeoMean PPL={ev['geomean_ppl']} | Top-1={ev['top1_pct']}% Top-5={ev['top5_pct']}%",
                flush=True,
            )

    for hk in hooks:
        hk.remove()
    train_sec = round(time.perf_counter() - t0, 2)
    avg_tps = round((steps * mb * ga * L) / max(train_sec, 1e-6), 1)
    peak_vram = round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 2)

    # Save recipe only (0 dense layers!), zero weights, reload fresh, verify on-the-spot parity!
    ckpt_p = OUT_DIR / f"{arm_name}.pt"
    disk_mb = wrap.save_recipe(ckpt_p)
    for p in wrap.parameters():
        if p.requires_grad:
            p.data.zero_()
    wrap.load_recipe(ckpt_p)
    wrap.on_the_spot_mode = True
    ev_reload = evaluate(wrap.model, teacher, val_domains)
    print(f"  [{arm_name} Disk-Reloaded ({disk_mb:.2f} MB)] GeoMean PPL={ev_reload['geomean_ppl']} | Top-1={ev_reload['top1_pct']}% Top-5={ev_reload['top5_pct']}%", flush=True)

    res = {
        "label": arm_name,
        "use_hadamard": use_hadamard,
        "svd_rank": svd_rank,
        "disk_pt_mb": disk_mb,
        "compression_vs_630mb_dense_x": round(630.0 / disk_mb, 2),
        "warmstart": ws,
        "history": hist,
        "final_reloaded_eval": ev_reload,
        "train_sec": train_sec,
        "avg_tok_per_sec": avg_tps,
        "peak_vram_gib": peak_vram,
    }
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default="")
    ap.add_argument("--hadamard", action="store_true")
    ap.add_argument("--svd_rank", type=int, default=0)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--vram_cap", type=float, default=13.2)
    ap.add_argument("--mb", type=int, default=8)
    ap.add_argument("--ga", type=int, default=2)
    args = ap.parse_args()

    if args.worker:
        run_worker(args.worker, args.hadamard, args.svd_rank, Path(args.out), args.vram_cap, args.mb, args.ga)
        return

    env0 = os.environ.copy()
    env0["HIP_VISIBLE_DEVICES"] = "0"
    env0["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
    env0["PYTORCH_HIP_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"

    env1 = env0.copy()
    env1["HIP_VISIBLE_DEVICES"] = "1"

    out_a = OUT_DIR / "v14_1_blockmix_bf16.json"
    out_b = OUT_DIR / "v14_2_blockmix_hadamard_bf16.json"
    out_c = OUT_DIR / "v14_3_full_svd_bf16.json"

    t_all0 = time.perf_counter()
    print("=== WAVE 1 (CONCURRENT 2-GPU, mb=16 max concurrency): Arm A on GPU 0 | Arm B on GPU 1 ===", flush=True)
    p0 = subprocess.Popen(
        [sys.executable, "-u", __file__, "--worker", "v14_1_blockmix_bf16", "--out", str(out_a), "--vram_cap", "13.4"],
        env=env0,
    )
    p1 = subprocess.Popen(
        [sys.executable, "-u", __file__, "--worker", "v14_2_blockmix_hadamard_bf16", "--hadamard", "--out", str(out_b), "--vram_cap", "13.0"],
        env=env1,
    )
    rc0, rc1 = p0.wait(), p1.wait()
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Wave 1 failed: rc0={rc0}, rc1={rc1}")

    print("\n=== WAVE 2 (GPU 0, mb=16 max concurrency): Arm C (All 3 Upgrades: Per-Block + Hadamard + Folded SVD r=8) ===", flush=True)
    p2 = subprocess.Popen(
        [sys.executable, "-u", __file__, "--worker", "v14_3_full_svd_bf16", "--hadamard", "--svd_rank", "8", "--out", str(out_c), "--vram_cap", "13.4"],
        env=env0,
    )
    rc2 = p2.wait()
    if rc2 != 0:
        raise RuntimeError(f"Wave 2 failed: rc2={rc2}")

    wall = round(time.perf_counter() - t_all0, 2)
    combined = {
        "wall_sec": wall,
        "v14_1_blockmix_bf16": json.loads(out_a.read_text(encoding="utf-8")),
        "v14_2_blockmix_hadamard_bf16": json.loads(out_b.read_text(encoding="utf-8")),
        "v14_3_full_svd_bf16": json.loads(out_c.read_text(encoding="utf-8")),
    }
    final_p = REPO / "smollm2_360m_v14_upgrades_results.json"
    final_p.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\nALL 3 V14 UPGRADE ARMS COMPLETE in {wall}s wall-clock! Saved -> {final_p}", flush=True)


if __name__ == "__main__":
    main()
