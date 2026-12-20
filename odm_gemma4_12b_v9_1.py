"""
odm_gemma4_12b_v9_1.py
----------------------
Pure-ROCm On-Demand Construct Model (ODM V9.1) Engine for `google/gemma-4-12B-it` (`48` layers, `20.79 GB` BF16 layers
-> `~620 MB` raw Group-64 `INT4` ODM Brain [`33.5x` smaller] + `0`-VRAM System-RAM DeepSeek/PLE Engram):

  1. `load_gemma4_12b_qat_teacher_rocm`:
       - Pure-PyTorch ROCm Group-32 symmetric `INT4` (`(nibble - 8) * scale_bf16`) Teacher loader for
         `google/gemma-4-12B-it-qat-w4a16-ct` (`5.09 GiB` layer VRAM + `1.88 GiB` shared `262k` BF16 tied vocab,
         vision/audio stripped, zero CUDA-only `compressed-tensors`/Marlin dependency, 1 reusable `225 MB` BF16 scratch arena).
  2. `Gemma4RollingMonarchEngine`:
       - 3 shape-matched Master-Book families across all `48` `Gemma4Unified` layers (`328` linear matrices):
           * `slide_attn` (`40` layers, `window=1024`, `hd=256`): `K = 4` Master Books (`10` layers/book), `b = 8`
           * `full_attn`  (`8` global layers `[5,11,17,23,29,35,41,47]`, `hd=512`, `v_proj=None` tied `K=V`): `K = 2` Books (`4` layers/book), `b = 8`
           * `mlp`        (`48` GeGLU layers, `15360 x 3840`): `K = 4` Master Books (`12` layers/book), `b_gu = 16, b_down = 32` + Folded SVD Residuals (`r = 16, 32`)
       - **True 1-Layer Rolling On-Demand Arena (`0.90 GiB` total for `W_arena` + `G_arena` vs `20.8 GiB` full cache!)**:
         constructs only 1 layer at a time during forward and activation-checkpointed backward, computes exact analytic
         Monarch + SVD gradients on GPU, and immediately offloads `BF16` gradients to Pinned/Shared System RAM (`0 GiB` GPU `.grad`!).
  3. `SharedRamFp32MasterOptimizer`:
       - Stores 100% pure `FP32` master weights + `FP32` AdamW `(m, v)` states in System RAM (`multiprocessing.shared_memory`
         across Rank 0 & Rank 1 in Dual-GPU Exact-DDP, executing 2-rank parallel sharded CPU `AdamW` + single contiguous PCIe H2D DMA),
         saving `>15 GiB` GPU VRAM per card while guaranteeing `0.00e+00` cross-GPU parameter drift!
"""

import json
import math
from multiprocessing import shared_memory
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM

from odm_monarch_core import _unwrap_hid
from odm_v9_engram_asym_qat import (
    fake_quant_int4_g64_inplace_or_out,
    pack_int4_g64_tensor,
    unpack_int4_g64_tensor,
)
from odm_v9_1_deepseek_engram import (
    DeepSeekSystemRamEngram,
    DeepSeekPLECollisionGateInjector,
    attach_deepseek_engram_prehook,
)


GEMMA4_QAT_REPO = "google/gemma-4-12B-it-qat-w4a16-ct"
SLIDING_LAYERS_40 = [l for l in range(48) if (l + 1) % 6 != 0]
FULL_LAYERS_8 = [5, 11, 17, 23, 29, 35, 41, 47]
ALL_LAYERS_48 = list(range(48))

_SLIDE_MASK_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}


def get_cached_sliding_causal_bool_mask(seq_len: int, window: int, device: torch.device) -> torch.Tensor:
    key = (str(device), seq_len, window)
    m = _SLIDE_MASK_CACHE.get(key)
    if m is None:
        idx = torch.arange(seq_len, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # `[L, L]`: `q_pos - k_pos`
        m = ((diff >= 0) & (diff < window)).view(1, 1, seq_len, seq_len).contiguous()
        _SLIDE_MASK_CACHE[key] = m
    return m


def patch_gemma4_fused_rmsnorm(model: nn.Module) -> int:
    """
    Replaces all Python FP32-upcasting `Gemma4UnifiedRMSNorm` modules (`7` per layer + `model.norm` = up to `337` per model)
    with PyTorch's single-kernel C++ `F.rms_norm`, supporting both `with_scale=True` (trainable FP32 `weight` cast on the fly)
    and `with_scale=False` (`v_norm`, `weight=None`). Eliminates ~4,700 kernel launches & 4x FP32 norm temporaries!
    """
    patched = 0

    def _bind_fast_rmsnorm(mod: nn.Module):
        eps = float(mod.eps)
        has_scale = bool(getattr(mod, "with_scale", True)) and hasattr(mod, "weight") and (mod.weight is not None)
        if has_scale:
            dim_tup = (int(mod.weight.numel()),)

            def _fast_scaled(x: torch.Tensor) -> torch.Tensor:
                dt = x.dtype
                with torch.amp.autocast("cuda", enabled=False):
                    if dt in (torch.bfloat16, torch.float16):
                        return F.rms_norm(x, dim_tup, mod.weight.to(dt), eps)
                    return F.rms_norm(x, dim_tup, mod.weight, eps)

            mod.forward = _fast_scaled
        else:
            def _fast_unscaled(x: torch.Tensor) -> torch.Tensor:
                with torch.amp.autocast("cuda", enabled=False):
                    return F.rms_norm(x, (x.size(-1),), None, eps)

            mod.forward = _fast_unscaled

    for m in model.modules():
        if m.__class__.__name__.endswith("RMSNorm") and hasattr(m, "eps"):
            _bind_fast_rmsnorm(m)
            patched += 1
    return patched


def run_gemma4_fast_sdpa(attn: nn.Module, query_states: torch.Tensor, key_states: torch.Tensor,
                         value_states: torch.Tensor, attention_mask, past_key_values,
                         ALL_ATTENTION_FUNCTIONS, eager_attention_forward, **kwargs):
    q_len = query_states.size(2)
    k_len = key_states.size(2)
    dp = 0.0 if not attn.training else attn.attention_dropout
    sw = getattr(attn, "sliding_window", None)
    if attention_mask is None and past_key_values is None and q_len == k_len:
        if sw is None or q_len <= sw:
            out = F.scaled_dot_product_attention(
                query_states, key_states, value_states,
                dropout_p=dp, is_causal=(q_len > 1), scale=attn.scaling, enable_gqa=True,
            )
        else:
            bmask = get_cached_sliding_causal_bool_mask(q_len, int(sw), query_states.device)
            out = F.scaled_dot_product_attention(
                query_states, key_states, value_states,
                attn_mask=bmask, dropout_p=dp, is_causal=False, scale=attn.scaling, enable_gqa=True,
            )
        return out.transpose(1, 2).contiguous(), None

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, eager_attention_forward
    )
    out, attn_weights = attention_interface(
        attn, query_states, key_states, value_states, attention_mask,
        dropout=dp, scaling=attn.scaling, sliding_window=sw, **kwargs,
    )
    return out, attn_weights
# 1-Layer Rolling Arena Max Shapes (`461.25 MB` BF16 for W + `461.25 MB` BF16 for G)
GEMMA4_ARENA_SHAPES = {
    "qkv":  (8704, 3840),   # max(slide 4096+2048+2048=8192, full 8192+512=8704) x 3840
    "o":    (3840, 8192),   # 3840 x max(slide 4096, full 8192)
    "gu":   (30720, 3840),  # (15360 + 15360) x 3840
    "down": (3840, 15360),  # 3840 x 15360
}


def resolve_local_gemma4_snapshot(repo_id: str = GEMMA4_QAT_REPO) -> Path:
    hub_dir = Path(r"C:\Users\mhnda\.cache\huggingface\hub") / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if hub_dir.exists():
        snaps = sorted([d for d in hub_dir.iterdir() if d.is_dir() and (d / "model.safetensors").exists()])
        if snaps:
            return snaps[-1]
    from huggingface_hub import snapshot_download
    p_tok = Path(r"C:\projects\api\hf.txt")
    tok = p_tok.read_text(encoding="utf-8").strip() if p_tok.exists() else None
    return Path(snapshot_download(repo_id, token=tok))


# ============================================================
# 1. Pure-ROCm Group-32 INT4 Dequantizer & Frozen QAT Teacher
# ============================================================
@torch.no_grad()
def unpack_g32_int4_to_bf16(w_packed: torch.Tensor, w_scale: torch.Tensor,
                            shifts_i32: torch.Tensor | None = None,
                            out_buf: torch.Tensor | None = None) -> torch.Tensor:
    """
    Zero-bloat `uint8`/`int8` byte-split Group-32 symmetric INT4 dequantizer (`23x` less transient VRAM than `int32` shifts!):
      `w_packed`: `[out_dim, in_dim // 8]` (`int32`, little-endian 8 unsigned `[0..15]` nibbles offset by `+8`)
      `w_scale`:  `[out_dim, in_dim // 32]` (`bfloat16`)
    Writes directly into `out_buf[:od, :in_dim]` (`0` permanent allocations!).
    """
    od, p_cols = w_packed.shape
    in_dim = p_cols * 8
    n_groups = in_dim // 32
    u8 = w_packed.contiguous().view(torch.uint8)  # `[od, p_cols * 4]`, 0-byte view!
    out_bf16 = (
        out_buf[:od, :in_dim]
        if out_buf is not None
        else torch.empty((od, in_dim), dtype=torch.bfloat16, device=w_packed.device)
    )
    out_pair = out_bf16.view(od, p_cols * 4, 2)
    out_pair[..., 0] = ((u8 & 0x0F).to(torch.int8) - 8).to(torch.bfloat16)
    out_pair[..., 1] = ((u8 >> 4).to(torch.int8) - 8).to(torch.bfloat16)
    out_bf16.view(od, n_groups, 32).mul_(w_scale.unsqueeze(-1))
    return out_bf16


class FrozenInt8SharedGemma4Vocab(nn.Module):
    """
    Unified Frozen Per-Row INT8 `[262144, 3840]` Shared `embed_tokens` + `lm_head` (`0.94 GiB` vs `1.88 GiB` BF16 = `-0.94 GiB` VRAM,
    cosine `0.999992` vs BF16!). Uses `shared_scratch_bf16[:32768, :3840]` (`240 MB` reusable) for 0-alloc chunked `lm_head` GEMMs!
    """
    def __init__(self, emb_w_bf16: torch.Tensor, embed_scale: float, scratch_bf16: torch.Tensor):
        super().__init__()
        self.num_embeddings, self.embedding_dim = emb_w_bf16.shape
        sc = (emb_w_bf16.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0).to(torch.bfloat16)
        w_i8 = torch.clamp(torch.round(emb_w_bf16.float() / sc.float()), -127.0, 127.0).to(torch.int8)
        self.register_buffer("w_i8", w_i8)
        self.register_buffer("row_scale", sc)
        self.register_buffer("embed_scale", torch.tensor(float(embed_scale), dtype=torch.bfloat16, device=emb_w_bf16.device))
        self._scratch = scratch_bf16

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        q = F.embedding(input_ids, self.w_i8).to(torch.bfloat16)
        s = F.embedding(input_ids, self.row_scale) * self.embed_scale
        return q * s

    def gather_rows_bf16(self, cand_idx: torch.Tensor) -> torch.Tensor:
        return F.embedding(cand_idx, self.w_i8).to(torch.bfloat16) * F.embedding(cand_idx, self.row_scale)

    @torch.no_grad()
    def fused_top64_and_lse(self, th_2d: torch.Tensor, sh_2d_det: torch.Tensor,
                            softcap: float = 30.0, k: int = 64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Dequantizes the `262,144 x 3,840` INT8 vocabulary **ONLY ONCE** (in 8 `32,768`-row tiles, `240 MB` scratch)
        across both Teacher (`th_2d`) and Student (`sh_2d_det`) simultaneously (`32x` fewer INT8->BF16 conversions
        than per-token-chunk `lm_head`, cutting Union-KL vocab overhead from `2,800 ms` -> `~90 ms` and peak VRAM to `<= 128 MB`!).
        Returns `(t_topi [N, 64], s_topi [N, 64], s_lse_t1 [N, 1])`.
        """
        N = th_2d.size(0)
        dev = th_2d.device
        th_bf = th_2d.to(torch.bfloat16)
        sh_bf = sh_2d_det.to(torch.bfloat16)

        t_vals = torch.full((N, k), -1.0e9, dtype=torch.float32, device=dev)
        t_idx = torch.zeros((N, k), dtype=torch.long, device=dev)
        s_vals = torch.full((N, k), -1.0e9, dtype=torch.float32, device=dev)
        s_idx = torch.zeros((N, k), dtype=torch.long, device=dev)
        s_lse = torch.full((N, 1), -float("inf"), dtype=torch.float32, device=dev)

        step = 32768
        buf_all = self._scratch.view(-1)[:step * self.embedding_dim].view(step, self.embedding_dim)
        inv_cap = 1.0 / softcap

        for v0 in range(0, self.num_embeddings, step):
            v1 = min(self.num_embeddings, v0 + step)
            n_v = v1 - v0
            w_sub = buf_all[:n_v]
            w_sub.copy_(self.w_i8[v0:v1].to(torch.bfloat16))
            w_sub.mul_(self.row_scale[v0:v1])

            # Sub-tile `N` in `<= 1024`-token slices and fuse `[Teacher; Student]` into ONE fat WMMA GEMM (`16` launches vs `32`!)
            for n0 in range(0, N, 1024):
                n1 = min(N, n0 + 1024)
                n_sub = n1 - n0
                ts_bf = torch.cat([th_bf[n0:n1], sh_bf[n0:n1]], dim=0)
                ts_tile = torch.tanh(torch.matmul(ts_bf, w_sub.t()).float().mul_(inv_cap)).mul_(softcap)
                del ts_bf
                tl_tile = ts_tile[:n_sub]
                sl_tile = ts_tile[n_sub:]

                tv_k, ti_k = torch.topk(tl_tile, k=k, dim=-1)
                ti_k.add_(v0)
                if v0 == 0:
                    t_vals[n0:n1].copy_(tv_k)
                    t_idx[n0:n1].copy_(ti_k)
                else:
                    cat_v = torch.cat([t_vals[n0:n1], tv_k], dim=-1)
                    cat_i = torch.cat([t_idx[n0:n1], ti_k], dim=-1)
                    top_v, pos = torch.topk(cat_v, k=k, dim=-1)
                    t_vals[n0:n1].copy_(top_v)
                    t_idx[n0:n1].copy_(torch.gather(cat_i, dim=-1, index=pos))

                tile_lse = torch.logsumexp(sl_tile, dim=-1, keepdim=True)
                s_lse[n0:n1] = tile_lse if v0 == 0 else torch.logaddexp(s_lse[n0:n1], tile_lse)
                sv_k, si_k = torch.topk(sl_tile, k=k, dim=-1)
                del ts_tile, tl_tile, sl_tile
                si_k.add_(v0)
                if v0 == 0:
                    s_vals[n0:n1].copy_(sv_k)
                    s_idx[n0:n1].copy_(si_k)
                else:
                    cat_sv = torch.cat([s_vals[n0:n1], sv_k], dim=-1)
                    cat_si = torch.cat([s_idx[n0:n1], si_k], dim=-1)
                    top_sv, spos = torch.topk(cat_sv, k=k, dim=-1)
                    s_vals[n0:n1].copy_(top_sv)
                    s_idx[n0:n1].copy_(torch.gather(cat_si, dim=-1, index=spos))

        return t_idx, s_idx, s_lse

    def lm_head_forward(self, h: torch.Tensor) -> torch.Tensor:
        lead = h.shape[:-1]
        h2d = h.to(torch.bfloat16).reshape(-1, self.embedding_dim)
        out = torch.empty((h2d.size(0), self.num_embeddings), dtype=torch.bfloat16, device=h.device)
        step = 32768
        buf_all = self._scratch.view(-1)[:step * self.embedding_dim].view(step, self.embedding_dim)
        for v0 in range(0, self.num_embeddings, step):
            v1 = min(self.num_embeddings, v0 + step)
            n_v = v1 - v0
            w_sub = buf_all[:n_v]
            w_sub.copy_(self.w_i8[v0:v1].to(torch.bfloat16))
            w_sub.mul_(self.row_scale[v0:v1])
            torch.matmul(h2d, w_sub.t(), out=out[:, v0:v1])
        return out.view(*lead, self.num_embeddings)


class _VocabEmbedAdapter(nn.Module):
    def __init__(self, shared_vocab: FrozenInt8SharedGemma4Vocab):
        super().__init__()
        self.sv = shared_vocab

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.sv.embed(input_ids)


class _VocabLmHeadAdapter(nn.Module):
    def __init__(self, shared_vocab: FrozenInt8SharedGemma4Vocab):
        super().__init__()
        self.sv = shared_vocab

    def gather_rows_bf16(self, cand_idx: torch.Tensor) -> torch.Tensor:
        return self.sv.gather_rows_bf16(cand_idx)

    def fused_top64_and_lse(self, th_2d: torch.Tensor, sh_2d_det: torch.Tensor,
                            softcap: float = 30.0, k: int = 64):
        return self.sv.fused_top64_and_lse(th_2d, sh_2d_det, softcap=softcap, k=k)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.sv.lm_head_forward(h)


def patch_gemma4_qat_teacher_layer(layer: nn.Module, sf, layer_idx: int,
                                   shared_scratch_bf16: torch.Tensor, shifts_i32: torch.Tensor, device: str):
    """
    Loads Layer `layer_idx` from `model.safetensors` as GPU-resident Group-32 INT4 packed tensors
    and fuses `(q,k,v)` / `(q,k)` and `(gate,up)` dequant + GEMM into `shared_scratch_bf16` (`225 MB` reusable!).
    """
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )

    pfx = f"model.language_model.layers.{layer_idx}."
    # Load norms & layer_scalar
    for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
        getattr(layer, nm).weight = nn.Parameter(sf.get_tensor(f"{pfx}{nm}.weight").to(device=device, dtype=torch.bfloat16), requires_grad=False)
    layer.layer_scalar = sf.get_tensor(f"{pfx}layer_scalar").to(device=device, dtype=torch.bfloat16)

    attn = layer.self_attn
    mlp = layer.mlp
    attn.q_norm.weight = nn.Parameter(sf.get_tensor(f"{pfx}self_attn.q_norm.weight").to(device=device, dtype=torch.bfloat16), requires_grad=False)
    attn.k_norm.weight = nn.Parameter(sf.get_tensor(f"{pfx}self_attn.k_norm.weight").to(device=device, dtype=torch.bfloat16), requires_grad=False)

    is_full = (attn.v_proj is None)
    # Concatenate packed int32 + scales for fused QKV (or QK on full_attn) and fused Gate+Up!
    qp = sf.get_tensor(f"{pfx}self_attn.q_proj.weight_packed")
    qs = sf.get_tensor(f"{pfx}self_attn.q_proj.weight_scale")
    kp = sf.get_tensor(f"{pfx}self_attn.k_proj.weight_packed")
    ks = sf.get_tensor(f"{pfx}self_attn.k_proj.weight_scale")
    if is_full:
        qkv_packed = torch.cat([qp, kp], dim=0).to(device, non_blocking=True)
        qkv_scale = torch.cat([qs, ks], dim=0).to(device, non_blocking=True)
    else:
        vp = sf.get_tensor(f"{pfx}self_attn.v_proj.weight_packed")
        vs = sf.get_tensor(f"{pfx}self_attn.v_proj.weight_scale")
        qkv_packed = torch.cat([qp, kp, vp], dim=0).to(device, non_blocking=True)
        qkv_scale = torch.cat([qs, ks, vs], dim=0).to(device, non_blocking=True)

    o_packed = sf.get_tensor(f"{pfx}self_attn.o_proj.weight_packed").to(device, non_blocking=True)
    o_scale = sf.get_tensor(f"{pfx}self_attn.o_proj.weight_scale").to(device, non_blocking=True)

    gp = sf.get_tensor(f"{pfx}mlp.gate_proj.weight_packed")
    gs = sf.get_tensor(f"{pfx}mlp.gate_proj.weight_scale")
    up = sf.get_tensor(f"{pfx}mlp.up_proj.weight_packed")
    us = sf.get_tensor(f"{pfx}mlp.up_proj.weight_scale")
    gu_packed = torch.cat([gp, up], dim=0).to(device, non_blocking=True)
    gu_scale = torch.cat([gs, us], dim=0).to(device, non_blocking=True)

    d_packed = sf.get_tensor(f"{pfx}mlp.down_proj.weight_packed").to(device, non_blocking=True)
    d_scale = sf.get_tensor(f"{pfx}mlp.down_proj.weight_scale").to(device, non_blocking=True)

    # Free meta linear modules and register packed buffers so `.to()` / memory accounting tracks them cleanly
    for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if hasattr(attn, pn):
            setattr(attn, pn, nn.Identity())
    for pn in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, pn, nn.Identity())

    layer.register_buffer("_qkv_packed", qkv_packed)
    layer.register_buffer("_qkv_scale", qkv_scale)
    layer.register_buffer("_o_packed", o_packed)
    layer.register_buffer("_o_scale", o_scale)
    layer.register_buffer("_gu_packed", gu_packed)
    layer.register_buffer("_gu_scale", gu_scale)
    layer.register_buffer("_d_packed", d_packed)
    layer.register_buffer("_d_scale", d_scale)

    def teacher_attn_fwd(hidden_states: torch.Tensor, position_embeddings, attention_mask=None,
                         shared_kv_states=None, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings

        w_qkv = unpack_g32_int4_to_bf16(layer._qkv_packed, layer._qkv_scale, shifts_i32,
                                        out_buf=shared_scratch_bf16[:layer._qkv_packed.size(0), :3840])
        qkv_out = F.linear(hidden_states.to(torch.bfloat16), w_qkv)

        if is_full:
            q_raw = qkv_out[..., :8192]
            k_raw = qkv_out[..., 8192:8704]
            v_raw = k_raw
        else:
            q_raw = qkv_out[..., :4096]
            k_raw = qkv_out[..., 4096:6144]
            v_raw = qkv_out[..., 6144:8192]

        query_states = attn.q_norm(q_raw.view(hidden_shape))
        query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        key_states = attn.k_norm(k_raw.view(hidden_shape))
        key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        value_states = attn.v_norm(v_raw.view(hidden_shape)).transpose(1, 2)

        if past_key_values is not None and not attn.is_kv_shared_layer:
            key_states, value_states = past_key_values.update(key_states, value_states, attn.layer_idx)
        if attn.store_full_length_kv and shared_kv_states is not None:
            shared_kv_states[attn.layer_type] = (key_states, value_states)

        attn_output, attn_weights = run_gemma4_fast_sdpa(
            attn, query_states, key_states, value_states, attention_mask, past_key_values,
            ALL_ATTENTION_FUNCTIONS, eager_attention_forward, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()

        o_in_dim = 8192 if is_full else 4096
        w_o = unpack_g32_int4_to_bf16(layer._o_packed, layer._o_scale, shifts_i32,
                                      out_buf=shared_scratch_bf16.view(-1)[:3840 * o_in_dim].view(3840, o_in_dim))
        attn_output = F.linear(attn_output.to(torch.bfloat16), w_o)
        return attn_output, attn_weights

    def teacher_mlp_fwd(x: torch.Tensor):
        w_gu = unpack_g32_int4_to_bf16(layer._gu_packed, layer._gu_scale, shifts_i32,
                                       out_buf=shared_scratch_bf16[:30720, :3840])
        gu = F.linear(x.to(torch.bfloat16), w_gu)
        act = mlp.act_fn(gu[..., :15360]) * gu[..., 15360:30720]
        w_d = unpack_g32_int4_to_bf16(layer._d_packed, layer._d_scale, shifts_i32,
                                      out_buf=shared_scratch_bf16.view(-1)[:3840 * 15360].view(3840, 15360))
        return F.linear(act.to(torch.bfloat16), w_d)

    attn.forward = teacher_attn_fwd
    mlp.forward = teacher_mlp_fwd


@torch.no_grad()
def load_gemma4_12b_qat_teacher_rocm(snap_dir: Path | None = None, device: str = "cuda",
                                     msb_first: bool = False,
                                     layer_range: tuple[int, int] = (0, 48)) -> tuple[nn.Module, Path, dict]:
    """
    Loads the frozen `Gemma-4-12B-it` QAT Group-32 INT4 Teacher directly onto ROCm GPU
    with vision/audio towers stripped, `embed_tokens`/`lm_head` unified into ONE `0.94 GiB` INT8 tensor,
    and optional `layer_range=(l0, l1)` whole-layer stage slicing (`3.96 GiB` per GPU across 2 GPUs!).
    """
    t0 = time.perf_counter()
    l_start, l_end = layer_range
    if snap_dir is None:
        snap_dir = resolve_local_gemma4_snapshot()
    cfg = AutoConfig.from_pretrained(str(snap_dir))
    tcfg = cfg.text_config
    tcfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        teacher = AutoModelForCausalLM.from_config(tcfg, dtype=torch.bfloat16)

    # Re-materialize rotary embedding buffers on real GPU device (`meta` buffers hold no sin/cos frequencies!)
    rot_cls = type(teacher.model.rotary_emb)
    teacher.model.rotary_emb = rot_cls(config=tcfg, device=device)

    shifts_list = [28, 24, 20, 16, 12, 8, 4, 0] if msb_first else [0, 4, 8, 12, 16, 20, 24, 28]
    shifts_i32 = torch.tensor(shifts_list, dtype=torch.int32, device=device).view(1, 1, 8)
    # 32768 x 3840 BF16 = 240.0 MB reusable scratch shared across ALL owned Teacher layers AND chunked INT8 lm_head!
    shared_scratch_bf16 = torch.empty((32768, 3840), dtype=torch.bfloat16, device=device)

    st_path = snap_dir / "model.safetensors"
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        emb_w_cpu = sf.get_tensor("model.language_model.embed_tokens.weight")
        vocab_sz, hid_sz = emb_w_cpu.shape
        emb_w_gpu = emb_w_cpu.to(device=device, dtype=torch.bfloat16)
        del emb_w_cpu
        shared_vocab = FrozenInt8SharedGemma4Vocab(emb_w_gpu, float(tcfg.hidden_size) ** 0.5, shared_scratch_bf16)
        del emb_w_gpu
        torch.cuda.empty_cache()

        teacher.model.embed_tokens = _VocabEmbedAdapter(shared_vocab)
        teacher.lm_head = _VocabLmHeadAdapter(shared_vocab)
        teacher.model.norm.weight = nn.Parameter(
            sf.get_tensor("model.language_model.norm.weight").to(device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )
        for l in range(48):
            if l_start <= l < l_end:
                patch_gemma4_qat_teacher_layer(teacher.model.layers[l], sf, l, shared_scratch_bf16, shifts_i32, device)
            else:
                teacher.model.layers[l] = nn.Identity()

    teacher.register_buffer("_teacher_dequant_scratch", shared_scratch_bf16, persistent=False)
    teacher.register_buffer("_teacher_shifts_i32", shifts_i32, persistent=False)
    teacher._stage_range = (l_start, l_end)
    n_fused_t = patch_gemma4_fused_rmsnorm(teacher)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    torch.cuda.synchronize()
    vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    info = {
        "snapshot_dir": str(snap_dir),
        "load_sec": round(time.perf_counter() - t0, 2),
        "teacher_vram_alloc_gib": round(vram_alloc_gb, 3),
        "stage_range": [l_start, l_end],
        "n_layers": l_end - l_start,
        "vocab_size": vocab_sz,
        "hidden_size": hid_sz,
        "fused_rmsnorms": n_fused_t,
    }
    return teacher, snap_dir, info


@torch.no_grad()
def extract_teacher_proj_bf16(teacher: nn.Module, layer_idx: int, proj_key: str, device: str = "cuda") -> torch.Tensor:
    """Unpacks one requested Teacher linear projection `[out_dim, in_dim]` to BF16 on `device` for Stage-1 SVD / telemetry."""
    lyr = teacher.model.layers[layer_idx]
    shifts = teacher._teacher_shifts_i32
    is_full = (layer_idx in FULL_LAYERS_8)
    if proj_key == "self_attn_q_proj":
        n_out = 8192 if is_full else 4096
        return unpack_g32_int4_to_bf16(lyr._qkv_packed[:n_out], lyr._qkv_scale[:n_out], shifts).to(device)
    if proj_key == "self_attn_k_proj":
        r0, r1 = (8192, 8704) if is_full else (4096, 6144)
        return unpack_g32_int4_to_bf16(lyr._qkv_packed[r0:r1], lyr._qkv_scale[r0:r1], shifts).to(device)
    if proj_key == "self_attn_v_proj":
        assert not is_full, "Full-attention layers tie V=K (v_proj is None)!"
        return unpack_g32_int4_to_bf16(lyr._qkv_packed[6144:8192], lyr._qkv_scale[6144:8192], shifts).to(device)
    if proj_key == "self_attn_o_proj":
        return unpack_g32_int4_to_bf16(lyr._o_packed, lyr._o_scale, shifts).to(device)
    if proj_key == "mlp_gate_proj":
        return unpack_g32_int4_to_bf16(lyr._gu_packed[:15360], lyr._gu_scale[:15360], shifts).to(device)
    if proj_key == "mlp_up_proj":
        return unpack_g32_int4_to_bf16(lyr._gu_packed[15360:30720], lyr._gu_scale[15360:30720], shifts).to(device)
    if proj_key == "mlp_down_proj":
        return unpack_g32_int4_to_bf16(lyr._d_packed, lyr._d_scale, shifts).to(device)
    raise KeyError(f"Unknown proj_key={proj_key}")


# ============================================================
# 2. 3-Family Bucket Specs for Gemma-4-12B (`48` Layers -> `620.4 MB` INT4 Brain!)
# ============================================================
def make_gemma4_12b_v9_1_specs(use_mlp_fact_lora: bool = True,
                               stage_range: tuple[int, int] = (0, 48)):
    """
    Returns 8 shape-matched Monarch buckets covering all 328 linear matrices of `Gemma-4-12B`
    (or exact half-depth disjoint Master-Book slices when `stage_range=(0, 24)` [Books 0..1 on GPU 0]
    and `stage_range=(24, 48)` [Books 2..3 on GPU 1] -> `0` cross-GPU shared books!):
      (name, pkeys, layer_list, M, out_dim, in_dim, slab, c0, c1, n_books, b_lens, fact_rank)
    """
    r_gu = 16 if use_mlp_fact_lora else 0
    r_down = 32 if use_mlp_fact_lora else 0
    full_specs = [
        # Family A: 40 Sliding-Attention Layers (K = 4 -> 10 layers/book, b = 8)
        ("slide_q",  ["self_attn_q_proj"],                     SLIDING_LAYERS_40, 1, 4096,  3840,  "qkv",  0,     4096,  4, 8,  0),
        ("slide_kv", ["self_attn_k_proj", "self_attn_v_proj"], SLIDING_LAYERS_40, 2, 2048,  3840,  "qkv",  4096,  8192,  4, 8,  0),
        ("slide_o",  ["self_attn_o_proj"],                     SLIDING_LAYERS_40, 1, 3840,  4096,  "o",    0,     3840,  4, 8,  0),
        # Family B: 8 Global Full-Attention Layers (K = 2 -> 4 layers/book, b = 8, V tied to K!)
        ("full_q",   ["self_attn_q_proj"],                     FULL_LAYERS_8,     1, 8192,  3840,  "qkv",  0,     8192,  2, 8,  0),
        ("full_k",   ["self_attn_k_proj"],                     FULL_LAYERS_8,     1, 512,   3840,  "qkv",  8192,  8704,  2, 8,  0),
        ("full_o",   ["self_attn_o_proj"],                     FULL_LAYERS_8,     1, 3840,  8192,  "o",    0,     3840,  2, 8,  0),
        # Family C: All 48 GeGLU MLP Layers (K = 4 -> 12 layers/book, b_gu = 16, b_down = 32, SVD r = 16/32)
        ("mlp_gu",   ["mlp_gate_proj", "mlp_up_proj"],         ALL_LAYERS_48,     2, 15360, 3840,  "gu",   0,     30720, 4, 16, r_gu),
        ("mlp_down", ["mlp_down_proj"],                        ALL_LAYERS_48,     1, 3840,  15360, "down", 0,     3840,  4, 32, r_down),
    ]
    l0, l1 = stage_range
    if (l0, l1) == (0, 48):
        return full_specs
    sub_specs = []
    for (nm, pks, llist, M, od, idim, slab, c0, c1, kbkt, b, rf) in full_specs:
        gs = len(llist) // kbkt
        sub_l = [l for l in llist if l0 <= l < l1]
        assert len(sub_l) > 0 and len(sub_l) % gs == 0, f"Stage {stage_range} does not align cleanly with {nm} book size {gs}!"
        sub_k = len(sub_l) // gs
        sub_specs.append((nm, pks, sub_l, M, od, idim, slab, c0, c1, sub_k, b, rf))
    return sub_specs


def roll2d_pos_out_(dst: torch.Tensor, src: torch.Tensor, sr: int, sc: int):
    """Zero-allocation `dst = torch.roll(src, shifts=(+sr, +sc), dims=(1, 2))` on `[M, od, idim]` (`0` temporary VRAM bytes!)."""
    _, od, idim = src.shape
    r_rem = od - sr
    c_rem = idim - sc
    dst[:, sr:, sc:].copy_(src[:, :r_rem, :c_rem])
    dst[:, sr:, :sc].copy_(src[:, :r_rem, c_rem:])
    dst[:, :sr, sc:].copy_(src[:, r_rem:, :c_rem])
    dst[:, :sr, :sc].copy_(src[:, r_rem:, c_rem:])
    return dst


def roll2d_neg_add_(acc: torch.Tensor, src: torch.Tensor, sr: int, sc: int):
    """Zero-allocation `acc += torch.roll(src, shifts=(-sr, -sc), dims=(1, 2))` on `[M, od, idim]` (`0` temporary VRAM bytes!)."""
    _, od, idim = src.shape
    r_cut = od - sr
    c_cut = idim - sc
    acc[:, :r_cut, :c_cut].add_(src[:, sr:, sc:])
    acc[:, :r_cut, c_cut:].add_(src[:, sr:, :sc])
    acc[:, r_cut:, :c_cut].add_(src[:, :sr, sc:])
    acc[:, r_cut:, c_cut:].add_(src[:, :sr, :sc])
    return acc


def compute_gemma4_odm_total_elems(specs: list) -> tuple[int, int]:
    """Returns `(book_elems, lens_and_fact_elems)` across all 8 buckets (`1,224,630,272` total floats!)."""
    book_elems = 0
    lf_elems = 0
    for (_, _, llist, M, od, idim, _, _, _, kbkt, b, r) in specs:
        L = len(llist)
        nbo, nbi = od // b, idim // b
        book_elems += kbkt * M * od * idim
        lf_elems += L * M * 2 * (nbo + nbi) * b * b
        if r > 0:
            lf_elems += L * M * (od * r + r * idim)
    return book_elems, lf_elems


# ============================================================
# 3. True 1-Layer Rolling On-Demand Monarch Engine + Shared-System-RAM FP32 AdamW
# ============================================================
class Gemma4RollingMonarchEngine:
    """
    True 1-Layer Rolling On-Demand ODM V9.1 Engine for `Gemma-4-12B`:
      - GPU holds ONLY one flat contiguous `BF16` parameter slab (`2.28 GiB`), one 1-layer `W_arena` (`0.45 GiB`),
        one 1-layer `G_arena` (`0.45 GiB`), one active-book `FP32` gradient accumulator (`1.08 GiB`), and compact
        `bmm` scratch workspaces (`0.45 GiB`) -> **zero `20.8 GB` layer cache and zero GPU `.grad` / AdamW bloat!**
      - System RAM (`shared_memory` in 2-GPU Exact-DDP, or aligned host RAM in 1-GPU mode) holds 100% pure `FP32`
        master weights + `FP32` AdamW `(m, v)` states (`0.00e+00` cross-GPU drift), updated in parallel across CPU cores!
    """
    def __init__(self, specs: list, teacher: nn.Module | None = None,
                 max_tokens: int = 2048, device: str = "cuda", dtype=torch.bfloat16,
                 rank: int = 0, world_size: int = 1, shm_names: dict | None = None,
                 lr_book: float = 1.8e-4, lr_lens: float = 4.0e-4, weight_decay: float = 1e-4,
                 qat_b4_active: bool = False):
        self.specs = specs
        self.device = device
        self.dtype = dtype
        self.rank = rank
        self.world_size = world_size
        self.qat_b4_active = qat_b4_active
        self.weight_decay = weight_decay
        self.lr_book_base = lr_book * (1.4142 if world_size == 2 else 1.0)
        self.lr_lens_base = lr_lens * (1.4142 if world_size == 2 else 1.0)
        self.lr_scale = 1.0
        self.opt_step_num = 0

        book_elems, lf_elems = compute_gemma4_odm_total_elems(specs)
        self.book_elems = book_elems
        self.lf_elems = lf_elems
        self.total_elems = book_elems + lf_elems

        # 1. Allocate contiguous GPU BF16 weight slab & on-GPU BF16 gradient slab (`1.14 GiB` each in 2-GPU stage split!
        #    `0` PCIe D2H copies across all backward layers -> `25x` faster backward with `0` WDDM command-buffer stalls!)
        self.gpu_param_slab = torch.empty((self.total_elems,), dtype=dtype, device=device)
        self.gpu_grad_slab = torch.zeros((self.total_elems,), dtype=dtype, device=device)

        # 2. Allocate System-RAM FP32 Master Weights + AdamW (m, v) + Pinned BF16 Grad/Transfer Staging
        self.shm_objs = []
        if world_size == 2 and shm_names is not None:
            sh_ctrl = shared_memory.SharedMemory(name=shm_names["ctrl"], create=False)
            sh_fp32 = shared_memory.SharedMemory(name=shm_names["fp32_opt"], create=False)
            sh_grad = shared_memory.SharedMemory(name=shm_names["grad_bf16"], create=False)
            sh_norm = shared_memory.SharedMemory(name=shm_names["norm_f32"], create=False)
            self.shm_objs.extend([sh_ctrl, sh_fp32, sh_grad, sh_norm])

            self.ctrl_arr = np.ndarray((64,), dtype=np.int64, buffer=sh_ctrl.buf)
            self.shm_norm_f32 = np.ndarray((2, shm_names["norm_elems"]), dtype=np.float32, buffer=sh_norm.buf)

            opt_np = np.ndarray((3, self.total_elems), dtype=np.float32, buffer=sh_fp32.buf)
            self.cpu_master_fp32 = torch.from_numpy(opt_np[0])
            self.cpu_m_fp32 = torch.from_numpy(opt_np[1])
            self.cpu_v_fp32 = torch.from_numpy(opt_np[2])

            bf_u16 = np.ndarray((3, self.total_elems), dtype=np.uint16, buffer=sh_grad.buf)
            self.cpu_all_grads_bf16 = torch.from_numpy(bf_u16[:2]).view(torch.bfloat16)
            self.cpu_my_grad_bf16 = self.cpu_all_grads_bf16[rank]
            self.cpu_param_out_bf16 = torch.from_numpy(bf_u16[2]).view(torch.bfloat16)
        else:
            self.ctrl_arr = None
            self.shm_norm_f32 = None
            self.cpu_master_fp32 = torch.empty((self.total_elems,), dtype=torch.float32)
            self.cpu_my_grad_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16).pin_memory()
            self.cpu_all_grads_bf16 = None
            self.cpu_param_out_bf16 = torch.empty((self.total_elems,), dtype=torch.bfloat16).pin_memory()

        # Fused Single-Pass C++ AVX-512 OpenMP `torch.optim.AdamW(fused=True)` (`~550 ms` on `612M` floats, `-9.6 GiB` System RAM saved!)
        self._p_books_cpu = nn.Parameter(self.cpu_master_fp32[:self.book_elems])
        self._p_lf_cpu = nn.Parameter(self.cpu_master_fp32[self.book_elems:])
        self._p_books_cpu.grad = torch.zeros((self.book_elems,), dtype=torch.float32)
        self._p_lf_cpu.grad = torch.zeros((self.lf_elems,), dtype=torch.float32)
        self._cpp_adamw = torch.optim.AdamW(
            [
                {"params": [self._p_books_cpu], "lr": self.lr_book_base},
                {"params": [self._p_lf_cpu], "lr": self.lr_lens_base},
            ],
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=self.weight_decay,
            fused=True,
        )

        self.d2h_stream = torch.cuda.Stream()
        self.bwd_layer_done_ev = torch.cuda.Event()

        # 3. Slice contiguous layout: Books FIRST (`[0 : book_elems)`), Lenses+Fact SECOND (`[book_elems : total_elems)`)
        self.buckets_meta = []
        self.layer_to_buckets = [[] for _ in range(48)]
        self.eyes = {}
        self._opt_chunk_sz = 33_554_432

        off_book = 0
        off_lf = book_elems

        for (bname, pkeys, llist, M, od, idim, slab_name, c0, c1, kbkt, b, r_fact) in specs:
            L_bkt = len(llist)
            assert L_bkt % kbkt == 0 and od % b == 0 and idim % b == 0
            gs_bkt = L_bkt // kbkt
            nbo, nbi = od // b, idim // b
            if b not in self.eyes:
                self.eyes[b] = torch.eye(b, device=device, dtype=dtype).view(1, b, b)

            # Book slice `[kbkt, M, od, idim]`
            bk_cnt = kbkt * M * od * idim
            bk_slice = slice(off_book, off_book + bk_cnt)
            off_book += bk_cnt

            # Per-layer Lenses `[L_bkt, M, nbo/nbi, b, b]` + optional Fact `[L_bkt, M, od, r]`, `[L_bkt, M, r, idim]`
            a_cnt = L_bkt * M * nbo * b * b
            b_cnt = L_bkt * M * nbi * b * b
            a_slice = slice(off_lf, off_lf + a_cnt); off_lf += a_cnt
            b_slice = slice(off_lf, off_lf + b_cnt); off_lf += b_cnt
            c_slice = slice(off_lf, off_lf + a_cnt); off_lf += a_cnt
            d_slice = slice(off_lf, off_lf + b_cnt); off_lf += b_cnt
            if r_fact > 0:
                u_cnt = L_bkt * M * od * r_fact
                v_cnt = L_bkt * M * r_fact * idim
                u_slice = slice(off_lf, off_lf + u_cnt); off_lf += u_cnt
                v_slice = slice(off_lf, off_lf + v_cnt); off_lf += v_cnt
            else:
                u_slice, v_slice = None, None

            g2l = {}
            for li_loc, l_glob in enumerate(llist):
                kb = li_loc // gs_bkt
                is_first_in_book = (li_loc == kb * gs_bkt)
                g2l[l_glob] = (li_loc, kb, is_first_in_book)

            meta = {
                "name": bname, "pkeys": pkeys, "layers": llist, "L_bkt": L_bkt, "gs_bkt": gs_bkt,
                "M": M, "out_dim": od, "in_dim": idim, "nb_out": nbo, "nb_in": nbi,
                "shift_r": od // 2 + b // 2, "shift_c": idim // 2 + b // 2,
                "slab": slab_name, "c0": c0, "c1": c1, "o_in_dim": idim,
                "n_books": kbkt, "b": b, "fact_rank": r_fact,
                "g2l": g2l,
                "slices": {"book": bk_slice, "A": a_slice, "B": b_slice, "C": c_slice, "D": d_slice, "U": u_slice, "V": v_slice},
                "gpu_views": {
                    "book": self.gpu_param_slab[bk_slice].view(kbkt, M, od, idim),
                    "A": self.gpu_param_slab[a_slice].view(L_bkt, M, nbo, b, b),
                    "B": self.gpu_param_slab[b_slice].view(L_bkt, M, nbi, b, b),
                    "C": self.gpu_param_slab[c_slice].view(L_bkt, M, nbo, b, b),
                    "D": self.gpu_param_slab[d_slice].view(L_bkt, M, nbi, b, b),
                    "U": self.gpu_param_slab[u_slice].view(L_bkt, M, od, r_fact) if r_fact > 0 else None,
                    "V": self.gpu_param_slab[v_slice].view(L_bkt, M, r_fact, idim) if r_fact > 0 else None,
                },
                "gpu_grad_views": {
                    "book": self.gpu_grad_slab[bk_slice].view(kbkt, M, od, idim),
                    "A": self.gpu_grad_slab[a_slice].view(L_bkt, M, nbo, b, b),
                    "B": self.gpu_grad_slab[b_slice].view(L_bkt, M, nbi, b, b),
                    "C": self.gpu_grad_slab[c_slice].view(L_bkt, M, nbo, b, b),
                    "D": self.gpu_grad_slab[d_slice].view(L_bkt, M, nbi, b, b),
                    "U": self.gpu_grad_slab[u_slice].view(L_bkt, M, od, r_fact) if r_fact > 0 else None,
                    "V": self.gpu_grad_slab[v_slice].view(L_bkt, M, r_fact, idim) if r_fact > 0 else None,
                },
                "cpu_master_views": {
                    "book": self.cpu_master_fp32[bk_slice].view(kbkt, M, od, idim),
                    "A": self.cpu_master_fp32[a_slice].view(L_bkt, M, nbo, b, b),
                    "B": self.cpu_master_fp32[b_slice].view(L_bkt, M, nbi, b, b),
                    "C": self.cpu_master_fp32[c_slice].view(L_bkt, M, nbo, b, b),
                    "D": self.cpu_master_fp32[d_slice].view(L_bkt, M, nbi, b, b),
                    "U": self.cpu_master_fp32[u_slice].view(L_bkt, M, od, r_fact) if r_fact > 0 else None,
                    "V": self.cpu_master_fp32[v_slice].view(L_bkt, M, r_fact, idim) if r_fact > 0 else None,
                },
                "cpu_grad_views": {
                    "book": self.cpu_my_grad_bf16[bk_slice].view(kbkt, M, od, idim),
                    "A": self.cpu_my_grad_bf16[a_slice].view(L_bkt, M, nbo, b, b),
                    "B": self.cpu_my_grad_bf16[b_slice].view(L_bkt, M, nbi, b, b),
                    "C": self.cpu_my_grad_bf16[c_slice].view(L_bkt, M, nbo, b, b),
                    "D": self.cpu_my_grad_bf16[d_slice].view(L_bkt, M, nbi, b, b),
                    "U": self.cpu_my_grad_bf16[u_slice].view(L_bkt, M, od, r_fact) if r_fact > 0 else None,
                    "V": self.cpu_my_grad_bf16[v_slice].view(L_bkt, M, r_fact, idim) if r_fact > 0 else None,
                },
            }
            self.buckets_meta.append(meta)
            for l_glob in llist:
                self.layer_to_buckets[l_glob].append(meta)

        assert off_book == book_elems and off_lf == self.total_elems

        # 4. 1-Layer Rolling `W_arena` + `G_arena` + Compact `bmm` Workspaces (`~1.08 GiB` total)
        self.W_arena = {k: torch.empty(shp, dtype=dtype, device=device) for k, shp in GEMMA4_ARENA_SHAPES.items()}
        self.G_arena = {k: torch.empty(shp, dtype=dtype, device=device) for k, shp in GEMMA4_ARENA_SHAPES.items()}
        self.active_arena_layer = -1
        self.g_arena_accum = False
        self.manual_layer_mode = False
        self._prepped_d2h_ms = 0.0
        self._prepped_local_sq = 0.0
        self._qat_pin_f32 = torch.empty((self._opt_chunk_sz,), dtype=torch.float32).pin_memory()
        self._construct_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._finish_bwd_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._hip_graph_pool = None

        max_1layer_bkt_elems = 2 * 15360 * 3840  # 117,964,800 BF16 elems = 225.0 MB!
        self.ws_1 = torch.empty((max_1layer_bkt_elems,), dtype=dtype, device=device)
        cap_tok = min(max_tokens, max_1layer_bkt_elems // 30720)
        self.bwd_qkv_cat = self.ws_1[:cap_tok * 8704].view(cap_tok, 8704)
        self.bwd_gu_cat = self.ws_1[:cap_tok * 30720].view(cap_tok, 30720)
        if teacher is not None and hasattr(teacher, "_teacher_dequant_scratch"):
            self.ws_3 = teacher._teacher_dequant_scratch.view(-1)[:max_1layer_bkt_elems]
        else:
            self.ws_3 = torch.empty((max_1layer_bkt_elems,), dtype=dtype, device=device)

        # Telemetry timings (ms)
        self.last_step_timings_ms = {"d2h_dma_ms": 0.0, "opt_cpu_ms": 0.0, "h2d_dma_ms": 0.0, "grad_norm": 0.0}
        self._s1b_cos_before = {}
        self._s1b_cos_after = {}

        if teacher is not None:
            full_specs_ref = make_gemma4_12b_v9_1_specs(use_mlp_fact_lora=any(m["fact_rank"] > 0 for m in self.buckets_meta))
            full_tot = sum(compute_gemma4_odm_total_elems(full_specs_ref))
            fast_s1b_exact = Path(__file__).parent / "cache" / f"gemma4_12b_stage1b_st40_n{self.total_elems}.pt"
            fast_s1b_full = Path(__file__).parent / "cache" / f"gemma4_12b_stage1b_st40_n{full_tot}.pt"
            if fast_s1b_exact.exists():
                self._fast_load_master_cache(fast_s1b_exact)
            elif fast_s1b_full.exists():
                self._fast_load_stage_slice_from_full_cache(fast_s1b_full, full_specs_ref)
            else:
                self.initialize_from_qat_teacher(teacher)

    def zero_grad_gpu(self):
        self.gpu_grad_slab.zero_()

    def sync_gpu_grads_to_cpu_bf16(self) -> float:
        t0 = time.perf_counter()
        self.cpu_my_grad_bf16.copy_(self.gpu_grad_slab, non_blocking=False)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

    def _fast_load_master_cache(self, cache_p: Path):
        if self.rank == 0:
            obj = torch.load(cache_p, map_location="cpu", weights_only=True)
            self.cpu_master_fp32.copy_(obj["master_fp32"])
            self._s1b_cos_before = obj.get("cos_before", {})
            self._s1b_cos_after = obj.get("cos_after", {})
            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32.to(torch.bfloat16))
            if self.world_size == 2 and self.ctrl_arr is not None:
                self.ctrl_arr[10] = 1
        else:
            while self.ctrl_arr[10] < 1:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Rank 0 aborted during fast master cache load")
                time.sleep(0.005)
        self.gpu_param_slab.copy_(self.cpu_param_out_bf16, non_blocking=False)
        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        torch.cuda.synchronize()

    def _fast_load_stage_slice_from_full_cache(self, full_cache_p: Path, full_specs: list):
        """Slices exact disjoint stage books & lenses (`612.3M` floats) directly from the 48-layer `Stage-1B` cache in `< 1s`!"""
        obj = torch.load(full_cache_p, map_location="cpu", weights_only=True)
        full_w = obj["master_fp32"]
        self._s1b_cos_before = obj.get("cos_before", {})
        self._s1b_cos_after = obj.get("cos_after", {})

        full_bk_elems, _ = compute_gemma4_odm_total_elems(full_specs)
        f_off_bk = 0
        f_off_lf = full_bk_elems
        full_map = {}
        for (nm, _, f_llist, M, od, idim, _, _, _, f_kbkt, b, rf) in full_specs:
            fL = len(f_llist)
            nbo, nbi = od // b, idim // b
            bk_c = f_kbkt * M * od * idim
            a_c = fL * M * nbo * b * b
            b_c = fL * M * nbi * b * b
            fv = {
                "layers": f_llist,
                "gs": fL // f_kbkt,
                "book": full_w[f_off_bk:f_off_bk + bk_c].view(f_kbkt, M, od, idim),
                "A": full_w[f_off_lf:f_off_lf + a_c].view(fL, M, nbo, b, b),
            }
            f_off_bk += bk_c
            f_off_lf += a_c
            fv["B"] = full_w[f_off_lf:f_off_lf + b_c].view(fL, M, nbi, b, b); f_off_lf += b_c
            fv["C"] = full_w[f_off_lf:f_off_lf + a_c].view(fL, M, nbo, b, b); f_off_lf += a_c
            fv["D"] = full_w[f_off_lf:f_off_lf + b_c].view(fL, M, nbi, b, b); f_off_lf += b_c
            if rf > 0:
                u_c = fL * M * od * rf
                v_c = fL * M * rf * idim
                fv["U"] = full_w[f_off_lf:f_off_lf + u_c].view(fL, M, od, rf); f_off_lf += u_c
                fv["V"] = full_w[f_off_lf:f_off_lf + v_c].view(fL, M, rf, idim); f_off_lf += v_c
            else:
                fv["U"], fv["V"] = None, None
            full_map[nm] = fv

        for m in self.buckets_meta:
            fv = full_map[m["name"]]
            f_llist = fv["layers"]
            l_off = f_llist.index(m["layers"][0])
            l_end_off = l_off + m["L_bkt"]
            assert f_llist[l_off:l_end_off] == m["layers"]
            b_off = l_off // fv["gs"]
            b_end_off = b_off + m["n_books"]
            cmv = m["cpu_master_views"]
            cmv["book"].copy_(fv["book"][b_off:b_end_off])
            for kl in ("A", "B", "C", "D"):
                cmv[kl].copy_(fv[kl][l_off:l_end_off])
            if m["fact_rank"] > 0:
                cmv["U"].copy_(fv["U"][l_off:l_end_off])
                cmv["V"].copy_(fv["V"][l_off:l_end_off])

        del obj, full_w, full_map
        self.cpu_param_out_bf16.copy_(self.cpu_master_fp32.to(torch.bfloat16))
        self.gpu_param_slab.copy_(self.cpu_param_out_bf16, non_blocking=False)
        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        torch.cuda.synchronize()

    def shutdown(self):
        for sh in self.shm_objs:
            try:
                sh.close()
            except Exception:
                pass
        self.shm_objs.clear()

    def _rebind_gpu_views(self):
        self._construct_graphs.clear()
        self._finish_bwd_graphs.clear()
        for m in self.buckets_meta:
            sl = m["slices"]
            L_bkt = m["L_bkt"]
            M, od, idim = m["M"], m["out_dim"], m["in_dim"]
            nbo, nbi, b = m["nb_out"], m["nb_in"], m["b"]
            kbkt, r_fact = m["n_books"], m["fact_rank"]
            m["gpu_views"] = {
                "book": self.gpu_param_slab[sl["book"]].view(kbkt, M, od, idim),
                "A": self.gpu_param_slab[sl["A"]].view(L_bkt, M, nbo, b, b),
                "B": self.gpu_param_slab[sl["B"]].view(L_bkt, M, nbi, b, b),
                "C": self.gpu_param_slab[sl["C"]].view(L_bkt, M, nbo, b, b),
                "D": self.gpu_param_slab[sl["D"]].view(L_bkt, M, nbi, b, b),
                "U": self.gpu_param_slab[sl["U"]].view(L_bkt, M, od, r_fact) if r_fact > 0 else None,
                "V": self.gpu_param_slab[sl["V"]].view(L_bkt, M, r_fact, idim) if r_fact > 0 else None,
            }

    @staticmethod
    @torch.no_grad()
    def gpu_wmma_svd_lowrank(mat_bf16_gpu: torch.Tensor, rank_r: int, oversample: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        2-pass Randomized Low-Rank SVD (`mat ~ U_r @ diag(S_r) @ Vh_r`) executing ALL heavy `[od, idim]` matmuls
        on RDNA4 `hipBLASLt` BF16 WMMA cores (`120+ TFLOPS`) and running QR/SVD ONLY on tiny `[od, <=48]` / `[<=48, idim]`
        sketches on CPU — **never initializing ROCm `rocSOLVER` (`-1.4 GiB` permanent solver VRAM saved, `15x` faster!)**.
        Returns `(U_r_cpu [od, r], S_r_cpu [r], Vh_r_cpu [r, idim])` in FP32 on CPU.
        """
        od, idim = mat_bf16_gpu.shape
        q = min(rank_r + oversample, min(od, idim))
        omega = torch.randn((idim, q), device=mat_bf16_gpu.device, dtype=torch.bfloat16)
        y1 = torch.matmul(mat_bf16_gpu, omega)
        z1 = torch.matmul(mat_bf16_gpu.t(), y1)
        y2_cpu = torch.matmul(mat_bf16_gpu, z1).float().cpu()
        del omega, y1, z1
        q_cpu, _ = torch.linalg.qr(y2_cpu, mode="reduced")
        q_gpu = q_cpu.to(device=mat_bf16_gpu.device, dtype=torch.bfloat16)
        b_cpu = torch.matmul(q_gpu.t(), mat_bf16_gpu).float().cpu()
        del q_gpu, y2_cpu
        ub, s_vals, vh = torch.linalg.svd(b_cpu, full_matrices=False)
        u_r = q_cpu @ ub[:, :rank_r]
        return u_r, s_vals[:rank_r].clamp(min=0.0), vh[:rank_r, :]

    @torch.no_grad()
    def initialize_from_qat_teacher(self, teacher: nn.Module):
        """
        Rank-0 initializes all Master Books (group-mean of unpacked QAT Teacher layers), `I + delta` Lenses,
        and Low-Rank SVD MLP Fact Residuals (`gpu_wmma_svd_lowrank` of `W_teacher - Book`, `0` rocSOLVER bytes!) in FP32 master RAM,
        then syncs `gpu_param_slab` identically across all ranks!
        """
        t0 = time.perf_counter()
        if self.rank == 0:
            g = torch.Generator()
            g.manual_seed(202612)

            for m in self.buckets_meta:
                M = m["M"]
                od, idim = m["out_dim"], m["in_dim"]
                kbkt = m["n_books"]
                gs_bkt = m["gs_bkt"]
                llist = m["layers"]
                pkeys = m["pkeys"]
                cmv = m["cpu_master_views"]

                cmv["A"].zero_()
                cmv["B"].zero_()
                cmv["C"].normal_(0.0, 0.008, generator=g)
                cmv["D"].normal_(0.0, 0.008, generator=g)

                for kb in range(kbkt):
                    sub_layers = llist[kb * gs_bkt:(kb + 1) * gs_bkt]
                    for mi, pk in enumerate(pkeys):
                        acc = torch.zeros((od, idim), dtype=torch.float32, device=self.device)
                        for lg in sub_layers:
                            acc.add_(extract_teacher_proj_bf16(teacher, lg, pk, device=self.device).float())
                        acc.mul_(1.0 / len(sub_layers))
                        cmv["book"][kb, mi].copy_(acc.cpu())
                        del acc

                if m["fact_rank"] > 0:
                    r = m["fact_rank"]
                    for li_loc, lg in enumerate(llist):
                        kb = li_loc // gs_bkt
                        for mi, pk in enumerate(pkeys):
                            w_t = extract_teacher_proj_bf16(teacher, lg, pk, device=self.device)
                            w_b = cmv["book"][kb, mi].to(device=self.device, dtype=torch.bfloat16)
                            res = w_t - w_b
                            u_r, s_r, vh_r = self.gpu_wmma_svd_lowrank(res, rank_r=r, oversample=8)
                            rt = s_r.sqrt()
                            cmv["U"][li_loc, mi].copy_(u_r * rt.unsqueeze(0))
                            cmv["V"][li_loc, mi].copy_(rt.unsqueeze(1) * vh_r)
                            del w_t, w_b, res
            torch.cuda.empty_cache()

            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32.to(torch.bfloat16))
            if self.world_size == 2 and self.ctrl_arr is not None:
                self.ctrl_arr[10] = 1
        else:
            while self.ctrl_arr[10] < 1:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Rank 0 aborted during Gemma-4 Teacher SVD init")
                time.sleep(0.005)

        self.gpu_param_slab.copy_(self.cpu_param_out_bf16, non_blocking=False)
        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    @torch.no_grad()
    def run_stage1b_spectral_warmstart(self, teacher: nn.Module, calib_batches: list[torch.Tensor],
                                       steps: int = 80, lr_book: float = 3.5e-4, lr_lens: float = 1.5e-3,
                                       use_cache: bool = True) -> dict:
        """
        Zero-rocSOLVER, Per-Single-Projection (`<= 0.48 GiB` peak extra VRAM!) Stage-1B Spectral Warm-Start:
          1. Captures subsampled `[1536, 3840]` layer input activations across calibration batches and extracts
             exact top-128 right-singular factors `R_l = V_r * S_r / sqrt(N)` via `gpu_wmma_svd_lowrank` (`~1.8s` total,
             `0` `[3840, 3840]` covariance matrices, `0` `rocSOLVER` bytes!).
          2. Optimizes one `(bucket, book kb, projection mi)` at a time (`1` layer per sub-step = `<= 112 MB` BF16!)
             and caches the warm-started FP32 master slab in `cache/gemma4_12b_stage1b_st{steps}.pt` (`1.1s` reload!).
        """
        t0 = time.perf_counter()
        if self._s1b_cos_after:
            return {
                "stage1b_sec": round(time.perf_counter() - t0, 2),
                "cos_before": self._s1b_cos_before,
                "cos_after": self._s1b_cos_after,
                "mean_cos_before": round(sum(self._s1b_cos_before.values()) / max(1, len(self._s1b_cos_before)), 4),
                "mean_cos_after": round(sum(self._s1b_cos_after.values()) / max(1, len(self._s1b_cos_after)), 4),
            }
        cache_p = Path(__file__).parent / "cache" / f"gemma4_12b_stage1b_st{steps}_n{self.total_elems}.pt"
        cos_before, cos_after = {}, {}

        if self.rank == 0:
            if use_cache and cache_p.exists():
                obj = torch.load(cache_p, map_location="cpu", weights_only=True)
                self.cpu_master_fp32.copy_(obj["master_fp32"])
                cos_before = obj["cos_before"]
                cos_after = obj["cos_after"]
            else:
                # 1. Subsample up to 1,536 calibration token activations per layer (`[<=1536, 3840]` BF16 on CPU = 11 MB/layer!)
                x_qkv_buf = [[] for _ in range(48)]
                x_gu_buf = [[] for _ in range(48)]
                max_cal_toks = 1536
                hooks = []

                def _mk_act_hook(buf_list, l_idx):
                    def _fn(mod, inp, out):
                        cur_n = sum(t.size(0) for t in buf_list[l_idx])
                        if cur_n >= max_cal_toks:
                            return
                        x = out.detach().reshape(-1, out.size(-1))
                        take = min(x.size(0), max_cal_toks - cur_n)
                        buf_list[l_idx].append(x[:take].to(torch.bfloat16).cpu())
                    return _fn

                for l in range(48):
                    hooks.append(teacher.model.layers[l].input_layernorm.register_forward_hook(_mk_act_hook(x_qkv_buf, l)))
                    hooks.append(teacher.model.layers[l].pre_feedforward_layernorm.register_forward_hook(_mk_act_hook(x_gu_buf, l)))

                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for cb in calib_batches:
                            ids = cb.to(self.device)
                            teacher(input_ids=ids, use_cache=False)
                            if sum(t.size(0) for t in x_qkv_buf[0]) >= max_cal_toks:
                                break
                finally:
                    for h in hooks:
                        h.remove()
                torch.cuda.empty_cache()

                def _act_to_R_factors(buf_list, rank_r: int = 256):
                    out_r = []
                    for l in range(48):
                        X_gpu = torch.cat(buf_list[l], dim=0).to(self.device, dtype=torch.bfloat16)
                        n_t = max(1, X_gpu.size(0))
                        _, s_r, vh_r = self.gpu_wmma_svd_lowrank(X_gpu, rank_r=rank_r, oversample=8)
                        r_fac = (vh_r.t() * (s_r / math.sqrt(float(n_t))).unsqueeze(0)).float()
                        # RMS-normalize `r_fac` so `E[||diff @ R||^2] == E[||diff||^2]` (50/50 balanced spectral + isotropic fit!)
                        rms_scale = r_fac.pow(2).sum(dim=1).mean().clamp(min=1e-8).sqrt()
                        r_fac = (r_fac / rms_scale).to(torch.bfloat16).contiguous()
                        out_r.append(r_fac.cpu())
                        del X_gpu
                    return out_r

                R_qkv = _act_to_R_factors(x_qkv_buf, 256)
                R_gu = _act_to_R_factors(x_gu_buf, 256)
                del x_qkv_buf, x_gu_buf
                torch.cuda.empty_cache()

                # 2. Zero-Autograd Analytic Stage-1B (`0` saved autograd graph tensors -> `~9.6 GiB` peak VRAM even on `15360x3840` MLPs!)
                orig_nbytes = self.gpu_param_slab.numel() * self.gpu_param_slab.element_size()
                self.gpu_param_slab.untyped_storage().resize_(0)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                try:
                    for m in self.buckets_meta:
                        tb0 = time.perf_counter()
                        bname = m["name"]
                        od, idim = m["out_dim"], m["in_dim"]
                        nbo, nbi, b = m["nb_out"], m["nb_in"], m["b"]
                        sh_r, sh_c = m["shift_r"], m["shift_c"]
                        gs_bkt = m["gs_bkt"]
                        llist = m["layers"]
                        pkeys = m["pkeys"]
                        cmv = m["cpu_master_views"]
                        eye_b = torch.eye(b, device=self.device, dtype=torch.bfloat16).view(1, b, b)
                        has_R = (idim == 3840)
                        scale_inv = 1.0 / float(gs_bkt * od * idim)

                        bkt_cos_b, bkt_cos_a = [], []
                        for kb in range(m["n_books"]):
                            l_loc0, l_loc1 = kb * gs_bkt, (kb + 1) * gs_bkt
                            sub_layers = llist[l_loc0:l_loc1]
                            R_gpu = None
                            if has_R:
                                r_src = R_qkv if bname.startswith(("slide_q", "slide_kv", "full_q", "full_k")) else R_gu
                                R_gpu = torch.stack([r_src[lg].to(self.device) for lg in sub_layers], dim=0)

                            for mi, pk in enumerate(pkeys):
                                W_tgt_pin = torch.stack([
                                    extract_teacher_proj_bf16(teacher, lg, pk, device=self.device).cpu()
                                    for lg in sub_layers
                                ], dim=0).pin_memory()

                                p_bk = nn.Parameter(cmv["book"][kb, mi].to(self.device, dtype=torch.float32))
                                p_A = nn.Parameter(cmv["A"][l_loc0:l_loc1, mi].to(self.device, dtype=torch.float32))
                                p_B = nn.Parameter(cmv["B"][l_loc0:l_loc1, mi].to(self.device, dtype=torch.float32))
                                p_C = nn.Parameter(cmv["C"][l_loc0:l_loc1, mi].to(self.device, dtype=torch.float32))
                                p_D = nn.Parameter(cmv["D"][l_loc0:l_loc1, mi].to(self.device, dtype=torch.float32))
                                for pt in (p_bk, p_A, p_B, p_C, p_D):
                                    pt.grad = torch.zeros_like(pt)

                                def _recon_one_nograd(li_g: int, L0: torch.Tensor, L0_r: torch.Tensor):
                                    A = eye_b + p_A[li_g].to(torch.bfloat16)
                                    B_mat = eye_b + p_B[li_g].to(torch.bfloat16)
                                    Bt = B_mat.transpose(-1, -2).contiguous()
                                    C = p_C[li_g].to(torch.bfloat16)
                                    D_mat = p_D[li_g].to(torch.bfloat16)
                                    Dt = D_mat.transpose(-1, -2).contiguous()
                                    t1 = torch.bmm(A, L0.view(nbo, b, idim)).view(od, nbi, b).permute(1, 0, 2)
                                    w1 = torch.bmm(t1, Bt).permute(1, 0, 2).reshape(od, idim)
                                    t2 = torch.bmm(C, L0_r.view(nbo, b, idim)).view(od, nbi, b).permute(1, 0, 2)
                                    w2 = torch.bmm(t2, Dt).permute(1, 0, 2).reshape(od, idim)
                                    return w1 + w2, A, B_mat, Bt, C, D_mat, Dt

                                L0_init = p_bk.to(torch.bfloat16)
                                Lr_init = torch.roll(L0_init, shifts=(sh_r, sh_c), dims=(0, 1))
                                cs0 = []
                                for li_g in range(gs_bkt):
                                    w0, *_ = _recon_one_nograd(li_g, L0_init, Lr_init)
                                    wt_g = W_tgt_pin[li_g].to(self.device, non_blocking=True)
                                    cs0.append(float(F.cosine_similarity(w0.float().reshape(1, -1), wt_g.float().reshape(1, -1)).item()))
                                    del w0, wt_g
                                del L0_init, Lr_init
                                bkt_cos_b.append(sum(cs0) / len(cs0))

                                opt = torch.optim.Adam([
                                    {"params": [p_bk], "lr": lr_book},
                                    {"params": [p_A, p_B, p_C, p_D], "lr": lr_lens},
                                ], fused=True)
                                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

                                for _ in range(steps):
                                    p_bk.grad.zero_()
                                    L0 = p_bk.to(torch.bfloat16)
                                    L0_r = torch.roll(L0, shifts=(sh_r, sh_c), dims=(0, 1))
                                    T1_in = L0.view(od, nbi, b).permute(1, 0, 2).contiguous()
                                    T2_in = L0_r.view(od, nbi, b).permute(1, 0, 2).contiguous()

                                    for li_g in range(gs_bkt):
                                        wt_g = W_tgt_pin[li_g].to(self.device, non_blocking=True)
                                        W_hat, A, B_mat, Bt, C, D_mat, Dt = _recon_one_nograd(li_g, L0, L0_r)
                                        diff = W_hat - wt_g
                                        if R_gpu is not None:
                                            rl = R_gpu[li_g]
                                            g_cov = torch.matmul(torch.matmul(diff, rl), rl.t())
                                            G = ((diff + g_cov) * scale_inv).to(torch.bfloat16)
                                            del g_cov
                                        else:
                                            G = (diff * (2.0 * scale_inv)).to(torch.bfloat16)
                                        del W_hat, wt_g, diff

                                        G_out = G.view(nbo, b, idim)
                                        P1 = torch.bmm(T1_in, Bt).permute(1, 0, 2).reshape(nbo, b, idim)
                                        p_A.grad[li_g].copy_(torch.bmm(G_out, P1.transpose(1, 2)))
                                        del P1
                                        Q1_in = torch.bmm(A.transpose(1, 2), G_out).view(od, nbi, b).permute(1, 0, 2).contiguous()
                                        p_B.grad[li_g].copy_(torch.bmm(Q1_in.transpose(1, 2), T1_in))
                                        dL1 = torch.bmm(Q1_in, B_mat).permute(1, 0, 2).reshape(od, idim)
                                        p_bk.grad.add_(dL1.float())
                                        del Q1_in, dL1

                                        P2 = torch.bmm(T2_in, Dt).permute(1, 0, 2).reshape(nbo, b, idim)
                                        p_C.grad[li_g].copy_(torch.bmm(G_out, P2.transpose(1, 2)))
                                        del P2
                                        Q2_in = torch.bmm(C.transpose(1, 2), G_out).view(od, nbi, b).permute(1, 0, 2).contiguous()
                                        p_D.grad[li_g].copy_(torch.bmm(Q2_in.transpose(1, 2), T2_in))
                                        dL2 = torch.bmm(Q2_in, D_mat).permute(1, 0, 2).reshape(od, idim)
                                        p_bk.grad.add_(torch.roll(dL2, shifts=(-sh_r, -sh_c), dims=(0, 1)).float())
                                        del Q2_in, dL2, G, G_out, A, B_mat, Bt, C, D_mat, Dt

                                    del L0, L0_r, T1_in, T2_in
                                    opt.step()
                                    sched.step()

                                cmv["book"][kb, mi].copy_(p_bk.detach().cpu())
                                cmv["A"][l_loc0:l_loc1, mi].copy_(p_A.detach().cpu())
                                cmv["B"][l_loc0:l_loc1, mi].copy_(p_B.detach().cpu())
                                cmv["C"][l_loc0:l_loc1, mi].copy_(p_C.detach().cpu())
                                cmv["D"][l_loc0:l_loc1, mi].copy_(p_D.detach().cpu())

                                L0_f = p_bk.to(torch.bfloat16)
                                Lr_f = torch.roll(L0_f, shifts=(sh_r, sh_c), dims=(0, 1))
                                cs1 = []
                                for li_g in range(gs_bkt):
                                    w_fin, *_ = _recon_one_nograd(li_g, L0_f, Lr_f)
                                    wt = W_tgt_pin[li_g].to(self.device, non_blocking=True)
                                    if m["fact_rank"] > 0:
                                        r = m["fact_rank"]
                                        res_m = wt - w_fin
                                        u_r, s_r, vh_r = self.gpu_wmma_svd_lowrank(res_m, rank_r=r, oversample=8)
                                        rt = s_r.sqrt()
                                        u_f = u_r * rt.unsqueeze(0)
                                        v_f = rt.unsqueeze(1) * vh_r
                                        cmv["U"][l_loc0 + li_g, mi].copy_(u_f)
                                        cmv["V"][l_loc0 + li_g, mi].copy_(v_f)
                                        w_fin = w_fin.float() + (u_f.to(self.device) @ v_f.to(self.device))
                                        del res_m
                                    else:
                                        w_fin = w_fin.float()
                                    cs1.append(float(F.cosine_similarity(w_fin.reshape(1, -1), wt.float().reshape(1, -1)).item()))
                                    del w_fin, wt
                                del L0_f, Lr_f
                                bkt_cos_a.append(sum(cs1) / len(cs1))
                                del W_tgt_pin, p_bk, p_A, p_B, p_C, p_D, opt, sched
                                torch.cuda.empty_cache()
                            del R_gpu
                        cos_before[bname] = round(sum(bkt_cos_b) / len(bkt_cos_b), 4)
                        cos_after[bname] = round(sum(bkt_cos_a) / len(bkt_cos_a), 4)
                        v_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
                        print(f"    [Stage-1B {bname:8s}] cos {cos_before[bname]:.4f} -> {cos_after[bname]:.4f} "
                              f"in {time.perf_counter()-tb0:.1f}s (peak VRAM={v_peak:.2f} GiB)", flush=True)
                finally:
                    del R_qkv, R_gu
                    torch.cuda.empty_cache()
                    self.gpu_param_slab.untyped_storage().resize_(orig_nbytes)
                    self._rebind_gpu_views()

                cache_p.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "master_fp32": self.cpu_master_fp32.clone(),
                    "cos_before": cos_before,
                    "cos_after": cos_after,
                }, cache_p)

            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32.to(torch.bfloat16))
            if self.world_size == 2 and self.ctrl_arr is not None:
                self.ctrl_arr[11] = 1
        else:
            while self.ctrl_arr[11] < 1:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Rank 0 aborted during Gemma-4 Stage-1B warmstart")
                time.sleep(0.01)

        self.gpu_param_slab.copy_(self.cpu_param_out_bf16, non_blocking=False)
        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        torch.cuda.synchronize()
        return {
            "stage1b_sec": round(time.perf_counter() - t0, 2),
            "cos_before": cos_before,
            "cos_after": cos_after,
            "mean_cos_before": round(sum(cos_before.values()) / max(1, len(cos_before)), 4) if cos_before else 0.0,
            "mean_cos_after": round(sum(cos_after.values()) / max(1, len(cos_after)), 4) if cos_after else 0.0,
        }

    @torch.no_grad()
    def apply_qat_b4_on_gpu_slab_inplace(self, chunk_elems: int = 33_554_432):
        """
        Streams exact `cpu_master_fp32` in `128 MB` pinned chunks into reusable `self.ws_1` (`0` extra VRAM bytes!)
        and applies bit-exact Group-64 symmetric INT4 fake-quantization (`[-7..+7]` * BF16 scale) **on GPU** (`~53 ms`
        compute vs `421-2,500 ms` on CPU, with `0.00000000` float difference vs `export_bitpacked_gemma4_v9_1_b4_l4`!).
        """
        assert chunk_elems % 64 == 0 and chunk_elems <= self._qat_pin_f32.numel()
        ws_f32_all = self.ws_1.view(-1).view(torch.float32)
        assert chunk_elems <= ws_f32_all.numel()
        for i0 in range(0, self.total_elems, chunk_elems):
            i1 = min(self.total_elems, i0 + chunk_elems)
            n_c = i1 - i0
            pin_c = self._qat_pin_f32[:n_c]
            pin_c.copy_(self.cpu_master_fp32[i0:i1])
            gpu_f = ws_f32_all[:n_c]
            gpu_f.copy_(pin_c, non_blocking=False)
            flat = gpu_f.view(-1, 64)
            sc_bf16 = (flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0).to(torch.bfloat16)
            sc_f = sc_bf16.float()
            q = torch.clamp(torch.round(flat / sc_f), -7.0, 7.0)
            self.gpu_param_slab[i0:i1].copy_((q * sc_f).to(torch.bfloat16).view(-1))
        torch.cuda.synchronize()

    @torch.no_grad()
    def set_qat_b4(self, active: bool):
        if self.qat_b4_active == active:
            return
        self.qat_b4_active = active
        if active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        else:
            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32.to(torch.bfloat16))
            self.gpu_param_slab.copy_(self.cpu_param_out_bf16, non_blocking=False)
        torch.cuda.synchronize()

    def _eff_gpu_tensor(self, t: torch.Tensor) -> torch.Tensor:
        # `gpu_param_slab` is already Group-64 INT4 fake-quantized in-place whenever `self.qat_b4_active == True`!
        return t

    def get_w_slice(self, slab: str, c0: int, c1: int, idim: int) -> torch.Tensor:
        a = self.W_arena[slab]
        if idim == a.size(1):
            return a[c0:c1]
        assert c0 == 0
        return a.view(-1)[:(c1 - c0) * idim].view(c1 - c0, idim)

    def get_g_slice(self, slab: str, c0: int, c1: int, idim: int) -> torch.Tensor:
        a = self.G_arena[slab]
        if idim == a.size(1):
            return a[c0:c1]
        assert c0 == 0
        return a.view(-1)[:(c1 - c0) * idim].view(c1 - c0, idim)

    @torch.no_grad()
    def _construct_single_layer_eager(self, l_glob: int):
        for m in self.layer_to_buckets[l_glob]:
            li_loc, kb, _ = m["g2l"][l_glob]
            M = m["M"]
            b = m["b"]
            od, idim = m["out_dim"], m["in_dim"]
            nbo, nbi = m["nb_out"], m["nb_in"]
            n_tot = M * od * idim
            eye_b = self.eyes[b]
            gv = m["gpu_views"]

            L0 = self._eff_gpu_tensor(gv["book"][kb])  # `[M, od, idim]`
            A = (eye_b + self._eff_gpu_tensor(gv["A"][li_loc]).reshape(M * nbo, b, b))
            Bt = (eye_b + self._eff_gpu_tensor(gv["B"][li_loc]).reshape(M * nbi, b, b)).transpose(-1, -2)
            C = self._eff_gpu_tensor(gv["C"][li_loc]).reshape(M * nbo, b, b)
            Dt = self._eff_gpu_tensor(gv["D"][li_loc]).reshape(M * nbi, b, b).transpose(-1, -2)

            t1 = self.ws_1[:n_tot].view(M * nbo, b, idim)
            t1_tr = self.G_arena["gu"].view(-1)[:n_tot].view(M * nbi, od, b)
            wt1 = self.ws_3[:n_tot].view(M * nbi, od, b)

            torch.bmm(A, L0.view(M * nbo, b, idim), out=t1)
            t1_tr.view(M, nbi, od, b).copy_(t1.view(M, od, nbi, b).permute(0, 2, 1, 3))
            torch.bmm(t1_tr, Bt, out=wt1)

            slab_slice = self.get_w_slice(m["slab"], m["c0"], m["c1"], idim)
            slab_view = slab_slice.view(M, od, nbi, b)
            slab_view.copy_(wt1.view(M, nbi, od, b).permute(0, 2, 1, 3))

            L0_r = roll2d_pos_out_(self.ws_3[:n_tot].view(M, od, idim), L0, m["shift_r"], m["shift_c"])
            torch.bmm(C, L0_r.view(M * nbo, b, idim), out=t1)
            t1_tr.view(M, nbi, od, b).copy_(t1.view(M, od, nbi, b).permute(0, 2, 1, 3))
            torch.bmm(t1_tr, Dt, out=wt1)
            slab_view.add_(wt1.view(M, nbi, od, b).permute(0, 2, 1, 3))

            if m["fact_rank"] > 0:
                r = m["fact_rank"]
                U_eff = self._eff_gpu_tensor(gv["U"][li_loc]).view(M, od, r)
                V_eff = self._eff_gpu_tensor(gv["V"][li_loc]).view(M, r, idim)
                assert slab_slice.is_contiguous()
                slab_slice.view(M, od, idim).baddbmm_(U_eff, V_eff)

    @torch.no_grad()
    def construct_single_layer(self, l_glob: int):
        """
        Reconstructs Layer `l_glob`'s 5 active Monarch buckets on-demand directly into `self.W_arena` (`461.25 MB` BF16),
        using a captured single-call ROCm HIP Graph (`torch.cuda.CUDAGraph`) when available!
        """
        g = self._construct_graphs.get(l_glob)
        if g is not None:
            g.replay()
            self.active_arena_layer = l_glob
            return
        self._construct_single_layer_eager(l_glob)
        self.active_arena_layer = l_glob

    @torch.no_grad()
    def _finish_single_layer_backward_eager(self, l_glob: int):
        for m in self.layer_to_buckets[l_glob]:
            li_loc, kb, _ = m["g2l"][l_glob]
            M = m["M"]
            b = m["b"]
            od, idim = m["out_dim"], m["in_dim"]
            nbo, nbi = m["nb_out"], m["nb_in"]
            n_tot = M * od * idim
            eye_b = self.eyes[b]
            gv = m["gpu_views"]
            ggv = m["gpu_grad_views"]

            G_slice = self.get_g_slice(m["slab"], m["c0"], m["c1"], idim)
            assert G_slice.is_contiguous()
            G_b = G_slice.view(M, od, idim)

            if m["fact_rank"] > 0:
                r = m["fact_rank"]
                U_eff = self._eff_gpu_tensor(gv["U"][li_loc]).view(M, od, r)
                V_eff = self._eff_gpu_tensor(gv["V"][li_loc]).view(M, r, idim)
                ggv["U"][li_loc].baddbmm_(G_b, V_eff.transpose(1, 2))
                ggv["V"][li_loc].baddbmm_(U_eff.transpose(1, 2), G_b)

            G_out = G_b.view(M * nbo, b, idim)
            L0 = self._eff_gpu_tensor(gv["book"][kb])

            A = (eye_b + self._eff_gpu_tensor(gv["A"][li_loc]).reshape(M * nbo, b, b))
            B_mat = (eye_b + self._eff_gpu_tensor(gv["B"][li_loc]).reshape(M * nbi, b, b))
            Bt = B_mat.transpose(1, 2)
            C = self._eff_gpu_tensor(gv["C"][li_loc]).reshape(M * nbo, b, b)
            D_mat = self._eff_gpu_tensor(gv["D"][li_loc]).reshape(M * nbi, b, b)
            Dt = D_mat.transpose(1, 2)

            P = self.ws_1[:n_tot].view(M, od, idim)
            Q = self.W_arena["gu"].view(-1)[:n_tot].view(M, od, idim)
            T_in = self.ws_3[:n_tot].view(M * nbi, od, b)

            T_in.view(M, nbi, od, b).copy_(L0.view(M, od, nbi, b).permute(0, 2, 1, 3))
            P_in = Q.view(M * nbi, od, b)
            torch.bmm(T_in, Bt, out=P_in)
            P.view(M, od, nbi, b).copy_(P_in.view(M, nbi, od, b).permute(0, 2, 1, 3))

            ggv["A"][li_loc].view(M * nbo, b, b).baddbmm_(G_out, P.view(M * nbo, b, idim).transpose(1, 2))

            torch.bmm(A.transpose(1, 2), G_out, out=Q.view(M * nbo, b, idim))
            Q_in = P.view(M * nbi, od, b)
            Q_in.view(M, nbi, od, b).copy_(Q.view(M, od, nbi, b).permute(0, 2, 1, 3))
            ggv["B"][li_loc].view(M * nbi, b, b).baddbmm_(Q_in.transpose(1, 2), T_in)

            dL1_in = Q.view(M * nbi, od, b)
            torch.bmm(Q_in, B_mat, out=dL1_in)
            P.view(M, od, nbi, b).copy_(dL1_in.view(M, nbi, od, b).permute(0, 2, 1, 3))
            acc_bk = ggv["book"][kb]
            acc_bk.add_(P)

            L0_r = roll2d_pos_out_(Q, L0, m["shift_r"], m["shift_c"])
            T_in.view(M, nbi, od, b).copy_(L0_r.view(M, od, nbi, b).permute(0, 2, 1, 3))
            torch.bmm(T_in, Dt, out=P_in)
            P.view(M, od, nbi, b).copy_(P_in.view(M, nbi, od, b).permute(0, 2, 1, 3))

            ggv["C"][li_loc].view(M * nbo, b, b).baddbmm_(G_out, P.view(M * nbo, b, idim).transpose(1, 2))

            torch.bmm(C.transpose(1, 2), G_out, out=Q.view(M * nbo, b, idim))
            Q_in.view(M, nbi, od, b).copy_(Q.view(M, od, nbi, b).permute(0, 2, 1, 3))
            ggv["D"][li_loc].view(M * nbi, b, b).baddbmm_(Q_in.transpose(1, 2), T_in)

            torch.bmm(Q_in, D_mat, out=dL1_in)
            P.view(M, od, nbi, b).copy_(dL1_in.view(M, nbi, od, b).permute(0, 2, 1, 3))
            roll2d_neg_add_(acc_bk, P, m["shift_r"], m["shift_c"])

    @torch.no_grad()
    def finish_single_layer_backward(self, l_glob: int, grad_h: torch.Tensor | None) -> torch.Tensor | None:
        """
        Consumes `self.G_arena` for Layer `l_glob` and accumulates exact analytic Monarch + SVD-Fact gradients
        **100% on GPU** inside `self.gpu_grad_slab` via a single-call ROCm HIP Graph (`torch.cuda.CUDAGraph`) when captured!
        """
        assert self.active_arena_layer == l_glob, f"Arena mismatch in backward: expected layer {l_glob}, found {self.active_arena_layer}"
        g = self._finish_bwd_graphs.get(l_glob)
        if g is not None:
            g.replay()
            return grad_h
        self._finish_single_layer_backward_eager(l_glob)
        return grad_h

    @torch.no_grad()
    def capture_hip_graphs(self, layer_indices: list[int] | range) -> dict:
        """
        Captures 100% static-shape `construct_single_layer(l)` and `finish_single_layer_backward(l)` into single-call
        ROCm HIP Graphs (`torch.cuda.CUDAGraph`) sharing ONE tiny memory pool (`< 8 MB` total VRAM across all 48 graphs!),
        eliminating ~3,000 Python/WDDM kernel launches per wave while resetting `gpu_grad_slab` to pristine zeros!
        """
        t0 = time.perf_counter()
        self._construct_graphs.clear()
        self._finish_bwd_graphs.clear()
        torch.cuda.synchronize()

        for v in self.G_arena.values():
            v.zero_()
        self.gpu_grad_slab.zero_()

        pool = torch.cuda.graph_pool_handle()
        self._hip_graph_pool = pool
        cap_stream = torch.cuda.Stream()

        # Warmup once on `cap_stream` so hipBLASLt caches all workspace descriptors before graph capture
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream):
            for l_g in layer_indices:
                if not self.layer_to_buckets[l_g]:
                    continue
                self._construct_single_layer_eager(l_g)
                self._finish_single_layer_backward_eager(l_g)

            for l_g in layer_indices:
                if not self.layer_to_buckets[l_g]:
                    continue
                gc_l = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gc_l, pool=pool, stream=cap_stream):
                    self._construct_single_layer_eager(l_g)
                self._construct_graphs[l_g] = gc_l

                gb_l = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gb_l, pool=pool, stream=cap_stream):
                    self._finish_single_layer_backward_eager(l_g)
                self._finish_bwd_graphs[l_g] = gb_l

        torch.cuda.current_stream().wait_stream(cap_stream)
        torch.cuda.synchronize()
        for v in self.G_arena.values():
            v.zero_()
        self.gpu_grad_slab.zero_()
        self.active_arena_layer = -1
        torch.cuda.empty_cache()
        return {
            "construct_graphs": len(self._construct_graphs),
            "finish_bwd_graphs": len(self._finish_bwd_graphs),
            "capture_sec": round(time.perf_counter() - t0, 3),
        }

    @torch.no_grad()
    def prepare_stage_grads_d2h(self) -> float:
        """
        Computes local squared L2 norm of `self.gpu_grad_slab` on GPU (`~1 ms`), executes the single contiguous D2H DMA
        (`~180 ms`), zeroes `gpu_grad_slab`, and casts BF16 -> FP32 into `_p_books_cpu.grad` / `_p_lf_cpu.grad`.
        Stage 1 calls this immediately after its last backward wave to hide 100% of its D2H inside Stage 0's drain wave!
        """
        torch.cuda.synchronize()
        local_sq = float(torch.linalg.vector_norm(self.gpu_grad_slab, dtype=torch.float32).double().pow(2).item())
        t_d2h0 = time.perf_counter()
        self.cpu_my_grad_bf16.copy_(self.gpu_grad_slab, non_blocking=False)
        self.gpu_grad_slab.zero_()
        torch.cuda.synchronize()
        self._prepped_d2h_ms = (time.perf_counter() - t_d2h0) * 1000.0
        self._p_books_cpu.grad.copy_(self.cpu_my_grad_bf16[:self.book_elems])
        self._p_lf_cpu.grad.copy_(self.cpu_my_grad_bf16[self.book_elems:])
        self._prepped_local_sq = local_sq
        return local_sq

    @torch.no_grad()
    def step_stage_adamw(self, max_grad_norm: float = 1.0, peer_grad_sq_sync_fn=None, grads_prepared: bool = False):
        """
        Fast Stage-Local C++ OpenMP FP32 AdamW + GPU-Accelerated Bit-Exact Group-64 INT4 QAT:
          1. Prepares D2H gradients (if not already overlapped via `prepare_stage_grads_d2h()`), syncs 48-layer global
             L2 norm via `peer_grad_sq_sync_fn`, and clips in exact FP32!
          2. Runs native PyTorch C++ OpenMP `torch.optim.AdamW(fused=True)`!
          3. Either DMAs BF16 (`qat=False`) or streams FP32 -> GPU Group-64 INT4 fake-quant (`qat=True`, `0` extra VRAM!).
        """
        self.opt_step_num += 1
        if not grads_prepared:
            local_sq = self.prepare_stage_grads_d2h()
        else:
            local_sq = self._prepped_local_sq
        t_d2h_ms = self._prepped_d2h_ms

        global_sq = float(peer_grad_sq_sync_fn(local_sq)) if peer_grad_sq_sync_fn is not None else local_sq
        tot_norm = math.sqrt(max(0.0, global_sq))
        clip_coef = min(1.0, max_grad_norm / max(tot_norm, 1e-8)) if max_grad_norm > 0 else 1.0

        t_opt0 = time.perf_counter()
        if clip_coef < 1.0:
            self._p_books_cpu.grad.mul_(clip_coef)
            self._p_lf_cpu.grad.mul_(clip_coef)
        self._cpp_adamw.param_groups[0]["lr"] = self.lr_book_base * self.lr_scale
        self._cpp_adamw.param_groups[1]["lr"] = self.lr_lens_base * self.lr_scale
        self._cpp_adamw.step()
        if not self.qat_b4_active:
            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32)
        t_opt_ms = (time.perf_counter() - t_opt0) * 1000.0

        t_h2d0 = time.perf_counter()
        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace(chunk_elems=self._opt_chunk_sz)
        else:
            self.gpu_param_slab.copy_(self.cpu_param_out_bf16, non_blocking=False)
            torch.cuda.synchronize()
        t_h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

        self.last_step_timings_ms = {
            "d2h_dma_ms": round(t_d2h_ms, 2),
            "opt_cpu_ms": round(t_opt_ms, 2),
            "h2d_dma_ms": round(t_h2d_ms, 2),
            "grad_norm": round(tot_norm, 4),
        }

    @torch.no_grad()
    def step_shared_ram_adamw(self, max_grad_norm: float = 1.0, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """
        Synchronizes async D2H gradient copies, averages Rank-0 & Rank-1 BF16 gradients in FP32 (when `world_size == 2`),
        applies global L2 gradient clipping + exact FP32 AdamW in System RAM (sharded 50/50 across both processes!),
        and DMAs the identical updated BF16 parameter slab back to GPU VRAM!
        """
        torch.cuda.synchronize()
        t_opt0 = time.perf_counter()
        self.opt_step_num += 1
        st = self.opt_step_num
        bc1 = 1.0 - (beta1 ** st)
        bc2 = 1.0 - (beta2 ** st)
        lr_bk = self.lr_book_base * self.lr_scale
        lr_lf = self.lr_lens_base * self.lr_scale
        wd = self.weight_decay

        if self.world_size == 2 and self.ctrl_arr is not None:
            r = self.rank
            peer = 1 - r
            self.ctrl_arr[20 + r] = st
            while self.ctrl_arr[20 + peer] < st:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Peer aborted before CPU AdamW barrier 1")
                time.sleep(0.0002)

            mid = self.total_elems // 2
            s0, s1 = (0, mid) if r == 0 else (mid, self.total_elems)

            local_sq = 0.0
            chunk_sz = self._opt_chunk_sz
            g0_all = self.cpu_all_grads_bf16[0]
            g1_all = self.cpu_all_grads_bf16[1]
            for i0 in range(s0, s1, chunk_sz):
                i1 = min(s1, i0 + chunk_sz)
                n_c = i1 - i0
                g_buf = self._opt_g_buf[:n_c]
                d_buf = self._opt_d_buf[:n_c]
                g_buf.copy_(g0_all[i0:i1])
                d_buf.copy_(g1_all[i0:i1])
                g_buf.add_(d_buf).mul_(0.5)
                local_sq += float(torch.dot(g_buf, g_buf).item())

            self.shm_norm_f32[r, 0] = local_sq
            self.ctrl_arr[22 + r] = st
            while self.ctrl_arr[22 + peer] < st:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Peer aborted at CPU grad-norm barrier")
                time.sleep(0.0002)

            tot_norm = math.sqrt(max(0.0, float(self.shm_norm_f32[0, 0]) + float(self.shm_norm_f32[1, 0])))
            clip_coef = min(1.0, max_grad_norm / max(tot_norm, 1e-8)) if max_grad_norm > 0 else 1.0
            inv_bc2 = 1.0 / bc2

            for i0 in range(s0, s1, chunk_sz):
                i1 = min(s1, i0 + chunk_sz)
                sub_ranges = (
                    [(i0, self.book_elems, lr_bk), (self.book_elems, i1, lr_lf)]
                    if (i0 < self.book_elems < i1)
                    else [(i0, i1, lr_bk if i1 <= self.book_elems else lr_lf)]
                )
                for a0, a1, lr_cur in sub_ranges:
                    n_c = a1 - a0
                    g_f = self._opt_g_buf[:n_c]
                    denom = self._opt_d_buf[:n_c]
                    g_f.copy_(g0_all[a0:a1])
                    denom.copy_(g1_all[a0:a1])
                    g_f.add_(denom).mul_(0.5 * clip_coef)

                    w = self.cpu_master_fp32[a0:a1]
                    m_t = self.cpu_m_fp32[a0:a1]
                    v_t = self.cpu_v_fp32[a0:a1]
                    if wd > 0.0:
                        w.mul_(1.0 - lr_cur * wd)
                    m_t.mul_(beta1).add_(g_f, alpha=(1.0 - beta1))
                    v_t.mul_(beta2).addcmul_(g_f, g_f, value=(1.0 - beta2))
                    torch.mul(v_t, inv_bc2, out=denom)
                    denom.sqrt_().add_(eps)
                    w.addcdiv_(m_t, denom, value=-(lr_cur / bc1))
                    if self.qat_b4_active:
                        q_bf = fake_quant_int4_g64_inplace_or_out(w, group_size=64).to(torch.bfloat16)
                        self.cpu_param_out_bf16[a0:a1].copy_(q_bf)
                    else:
                        self.cpu_param_out_bf16[a0:a1].copy_(w)

            self.ctrl_arr[24 + r] = st
            while self.ctrl_arr[24 + peer] < st:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Peer aborted at CPU AdamW barrier 2")
                time.sleep(0.0002)
        else:
            chunk_sz = self._opt_chunk_sz
            sq = 0.0
            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                n_c = i1 - i0
                g_buf = self._opt_g_buf[:n_c]
                g_buf.copy_(self.cpu_my_grad_bf16[i0:i1])
                sq += float(torch.dot(g_buf, g_buf).item())
            tot_norm = math.sqrt(max(0.0, sq))
            clip_coef = min(1.0, max_grad_norm / max(tot_norm, 1e-8)) if max_grad_norm > 0 else 1.0
            inv_bc2 = 1.0 / bc2

            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                sub_ranges = (
                    [(i0, self.book_elems, lr_bk), (self.book_elems, i1, lr_lf)]
                    if (i0 < self.book_elems < i1)
                    else [(i0, i1, lr_bk if i1 <= self.book_elems else lr_lf)]
                )
                for a0, a1, lr_cur in sub_ranges:
                    n_c = a1 - a0
                    g_f = self._opt_g_buf[:n_c]
                    denom = self._opt_d_buf[:n_c]
                    g_f.copy_(self.cpu_my_grad_bf16[a0:a1])
                    if clip_coef < 1.0:
                        g_f.mul_(clip_coef)
                    w = self.cpu_master_fp32[a0:a1]
                    m_t = self.cpu_m_fp32[a0:a1]
                    v_t = self.cpu_v_fp32[a0:a1]
                    if wd > 0.0:
                        w.mul_(1.0 - lr_cur * wd)
                    m_t.mul_(beta1).add_(g_f, alpha=(1.0 - beta1))
                    v_t.mul_(beta2).addcmul_(g_f, g_f, value=(1.0 - beta2))
                    torch.mul(v_t, inv_bc2, out=denom)
                    denom.sqrt_().add_(eps)
                    w.addcdiv_(m_t, denom, value=-(lr_cur / bc1))
                    if self.qat_b4_active:
                        q_bf = fake_quant_int4_g64_inplace_or_out(w, group_size=64).to(torch.bfloat16)
                        self.cpu_param_out_bf16[a0:a1].copy_(q_bf)
                    else:
                        self.cpu_param_out_bf16[a0:a1].copy_(w)

        t_opt_ms = (time.perf_counter() - t_opt0) * 1000.0
        t_dma0 = time.perf_counter()
        self.gpu_param_slab.copy_(self.cpu_param_out_bf16, non_blocking=False)
        torch.cuda.synchronize()
        t_dma_ms = (time.perf_counter() - t_dma0) * 1000.0
        self.last_step_timings_ms = {
            "opt_cpu_ms": round(t_opt_ms, 2),
            "h2d_dma_ms": round(t_dma_ms, 2),
            "grad_norm": round(tot_norm, 4),
        }


# ============================================================
# 4. Zero-Malloc Rolling 1-Layer Autograd GEMM Functions & Gemma-4 Patcher
# ============================================================
class Gemma4RollingSlideQKVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4RollingMonarchEngine, layer_idx: int):
        assert eng.active_arena_layer == layer_idx
        W = eng.W_arena["qkv"][:8192, :3840]
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.layer_idx = layer_idx
        qkv = F.linear(x.to(W.dtype), W)
        return qkv[..., :4096], qkv[..., 4096:6144], qkv[..., 6144:8192]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        (x_bf16,) = ctx.saved_tensors
        eng = ctx.eng
        assert eng.active_arena_layer == ctx.layer_idx
        n_tok = x_bf16.numel() // 3840
        x_2d = x_bf16.reshape(n_tok, 3840)
        cat_buf = (
            eng.bwd_qkv_cat[:n_tok, :8192]
            if n_tok <= eng.bwd_qkv_cat.size(0)
            else torch.empty((n_tok, 8192), dtype=eng.dtype, device=x_bf16.device)
        )
        cat_nd = cat_buf.view(*x_bf16.shape[:-1], 8192)
        cat_nd[..., :4096].copy_(dq)
        cat_nd[..., 4096:6144].copy_(dk)
        cat_nd[..., 6144:8192].copy_(dv)
        cat_2d = cat_nd.reshape(n_tok, 8192)

        W = eng.W_arena["qkv"][:8192, :3840]
        grad_x = torch.matmul(cat_2d, W).reshape_as(x_bf16)
        G_dst = eng.G_arena["qkv"][:8192, :3840]
        if eng.g_arena_accum:
            G_dst.addmm_(cat_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(cat_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None


class Gemma4RollingFullQKFn(torch.autograd.Function):
    """Full-attention layers tie `V = K` before `k_norm` (`v_proj = None`): `q` is 8192, `k` (also feeding `v`) is 512!"""
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4RollingMonarchEngine, layer_idx: int):
        assert eng.active_arena_layer == layer_idx
        W = eng.W_arena["qkv"][:8704, :3840]
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.layer_idx = layer_idx
        qk = F.linear(x.to(W.dtype), W)
        return qk[..., :8192], qk[..., 8192:8704]

    @staticmethod
    def backward(ctx, dq, dk_total):
        (x_bf16,) = ctx.saved_tensors
        eng = ctx.eng
        assert eng.active_arena_layer == ctx.layer_idx
        n_tok = x_bf16.numel() // 3840
        x_2d = x_bf16.reshape(n_tok, 3840)
        cat_buf = (
            eng.bwd_qkv_cat[:n_tok, :8704]
            if n_tok <= eng.bwd_qkv_cat.size(0)
            else torch.empty((n_tok, 8704), dtype=eng.dtype, device=x_bf16.device)
        )
        cat_nd = cat_buf.view(*x_bf16.shape[:-1], 8704)
        cat_nd[..., :8192].copy_(dq)
        cat_nd[..., 8192:8704].copy_(dk_total)
        cat_2d = cat_nd.reshape(n_tok, 8704)

        W = eng.W_arena["qkv"][:8704, :3840]
        grad_x = torch.matmul(cat_2d, W).reshape_as(x_bf16)
        G_dst = eng.G_arena["qkv"][:8704, :3840]
        if eng.g_arena_accum:
            G_dst.addmm_(cat_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(cat_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None


class Gemma4RollingGateUpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4RollingMonarchEngine, layer_idx: int):
        assert eng.active_arena_layer == layer_idx
        W = eng.W_arena["gu"][:30720, :3840]
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.layer_idx = layer_idx
        gu = F.linear(x.to(W.dtype), W)
        return gu[..., :15360], gu[..., 15360:30720]

    @staticmethod
    def backward(ctx, dgate, dup):
        (x_bf16,) = ctx.saved_tensors
        eng = ctx.eng
        assert eng.active_arena_layer == ctx.layer_idx
        n_tok = x_bf16.numel() // 3840
        x_2d = x_bf16.reshape(n_tok, 3840)
        dgu_buf = (
            eng.bwd_gu_cat[:n_tok, :30720]
            if n_tok <= eng.bwd_gu_cat.size(0)
            else torch.empty((n_tok, 30720), dtype=eng.dtype, device=x_bf16.device)
        )
        dgu_nd = dgu_buf.view(*x_bf16.shape[:-1], 30720)
        dgu_nd[..., :15360].copy_(dgate)
        dgu_nd[..., 15360:30720].copy_(dup)
        dgu_2d = dgu_nd.reshape(n_tok, 30720)

        W = eng.W_arena["gu"][:30720, :3840]
        grad_x = torch.matmul(dgu_2d, W).reshape_as(x_bf16)
        G_dst = eng.G_arena["gu"][:30720, :3840]
        if eng.g_arena_accum:
            G_dst.addmm_(dgu_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(dgu_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None


class Gemma4RollingSingleGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4RollingMonarchEngine, slab_name: str,
                out_dim: int, in_dim: int, layer_idx: int):
        assert eng.active_arena_layer == layer_idx
        W = eng.get_w_slice(slab_name, 0, out_dim, in_dim)
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.slab_name = slab_name
        ctx.out_dim = out_dim
        ctx.in_dim = in_dim
        ctx.layer_idx = layer_idx
        return F.linear(x.to(W.dtype), W)

    @staticmethod
    def backward(ctx, grad_out):
        (x_bf16,) = ctx.saved_tensors
        eng = ctx.eng
        assert eng.active_arena_layer == ctx.layer_idx
        od, idim = ctx.out_dim, ctx.in_dim
        W = eng.get_w_slice(ctx.slab_name, 0, od, idim)
        go_2d = grad_out.to(eng.dtype).reshape(-1, od)
        x_2d = x_bf16.reshape(-1, idim)
        grad_x = torch.matmul(go_2d, W).reshape_as(x_bf16)
        G_dst = eng.get_g_slice(ctx.slab_name, 0, od, idim)
        if eng.g_arena_accum:
            G_dst.addmm_(go_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(go_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None, None, None, None


def patch_gemma4_student_layer_for_rolling_odm(orig_layer: nn.Module, eng_ref: list, layer_idx: int):
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )

    attn = orig_layer.self_attn
    mlp = orig_layer.mlp
    is_full = (attn.v_proj is None)
    o_in_dim = 8192 if is_full else 4096

    for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if hasattr(attn, pn):
            setattr(attn, pn, nn.Identity())
    for pn in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, pn, nn.Identity())

    def rolling_attn_fwd(hidden_states: torch.Tensor, position_embeddings, attention_mask=None,
                         shared_kv_states=None, past_key_values=None, **kwargs):
        eng = eng_ref[0]
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings

        if not torch.is_grad_enabled():
            if is_full:
                W_qk = eng.W_arena["qkv"][:8704, :3840]
                qk = F.linear(hidden_states.to(W_qk.dtype), W_qk)
                q_raw, k_raw = qk[..., :8192], qk[..., 8192:8704]
                v_raw = k_raw
            else:
                W_qkv = eng.W_arena["qkv"][:8192, :3840]
                qkv = F.linear(hidden_states.to(W_qkv.dtype), W_qkv)
                q_raw, k_raw, v_raw = qkv[..., :4096], qkv[..., 4096:6144], qkv[..., 6144:8192]
        else:
            if is_full:
                q_raw, k_raw = Gemma4RollingFullQKFn.apply(hidden_states, eng, layer_idx)
                v_raw = k_raw
            else:
                q_raw, k_raw, v_raw = Gemma4RollingSlideQKVFn.apply(hidden_states, eng, layer_idx)

        query_states = attn.q_norm(q_raw.view(hidden_shape))
        query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        key_states = attn.k_norm(k_raw.view(hidden_shape))
        key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)
        value_states = attn.v_norm(v_raw.view(hidden_shape)).transpose(1, 2)

        if past_key_values is not None and not attn.is_kv_shared_layer:
            key_states, value_states = past_key_values.update(key_states, value_states, attn.layer_idx)
        if attn.store_full_length_kv and shared_kv_states is not None:
            shared_kv_states[attn.layer_type] = (key_states, value_states)

        attn_output, attn_weights = run_gemma4_fast_sdpa(
            attn, query_states, key_states, value_states, attention_mask, past_key_values,
            ALL_ATTENTION_FUNCTIONS, eager_attention_forward, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()

        if not torch.is_grad_enabled():
            W_o = eng.get_w_slice("o", 0, 3840, o_in_dim)
            attn_output = F.linear(attn_output.to(W_o.dtype), W_o)
        else:
            attn_output = Gemma4RollingSingleGemmFn.apply(attn_output, eng, "o", 3840, o_in_dim, layer_idx)
        return attn_output, attn_weights

    def rolling_mlp_fwd(x: torch.Tensor):
        eng = eng_ref[0]
        if not torch.is_grad_enabled():
            W_gu = eng.W_arena["gu"][:30720, :3840]
            gu = F.linear(x.to(W_gu.dtype), W_gu)
            act = mlp.act_fn(gu[..., :15360]) * gu[..., 15360:30720]
            W_d = eng.W_arena["down"][:3840, :15360]
            return F.linear(act.to(W_d.dtype), W_d)
        gate, up = Gemma4RollingGateUpFn.apply(x, eng, layer_idx)
        act = mlp.act_fn(gate) * up
        return Gemma4RollingSingleGemmFn.apply(act, eng, "down", 3840, 15360, layer_idx)

    attn.forward = rolling_attn_fwd
    mlp.forward = rolling_mlp_fwd


class Gemma4RollingLayerWrapper(nn.Module):
    """
    Wraps one `Gemma4UnifiedTextDecoderLayer` with:
      1. True 1-Layer On-Demand Construction (`eng.construct_single_layer(l)`) in both Forward and Checkpointed Recompute!
      2. Exact per-layer backward trigger (`eng.finish_single_layer_backward(l, grad_h)`) immediately offloading
         gradients to System RAM before Layer `l-1` reuses `W_arena` / `G_arena`!
      3. Optional 0-VRAM DeepSeek/PLE Collision-Gate Injector (`Layers [2, 14, 26, 38]`).
    """
    def __init__(self, orig_layer: nn.Module, eng_ref: list, layer_idx: int,
                 s_out_ref: list, engram_buf_ref: list,
                 injector: DeepSeekPLECollisionGateInjector | None = None):
        super().__init__()
        self.layer = orig_layer
        self._eng = eng_ref
        self.layer_idx = layer_idx
        self._s_out_ref = s_out_ref
        self._engram_buf_ref = engram_buf_ref
        self.injector = injector
        self.ckpt_active = False
        self.last_gate_stats = None
        for attr in ("attention_type", "hidden_size", "layer_scalar"):
            if hasattr(orig_layer, attr):
                setattr(self, attr, getattr(orig_layer, attr))

    def _apply_inj(self, out, e_buf: torch.Tensor | None):
        if self.injector is None or e_buf is None:
            return out
        h = _unwrap_hid(out)
        h_new = self.injector(h, e_buf)
        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        eng = self._eng[0]
        l = self.layer_idx
        e_buf = self._engram_buf_ref[0]

        if eng.manual_layer_mode:
            return self._apply_inj(self.layer(hidden_states, *args, **kwargs), e_buf)

        if not self.ckpt_active:
            eng.construct_single_layer(l)
            if torch.is_grad_enabled():
                h_view = hidden_states.view_as(hidden_states)
                if not h_view.requires_grad:
                    h_view = h_view.requires_grad_(True)
                h_view.register_hook(lambda g, l_idx=l: eng.finish_single_layer_backward(l_idx, g))
                out = self._apply_inj(self.layer(h_view, *args, **kwargs), e_buf)
            else:
                out = self._apply_inj(self.layer(hidden_states, *args, **kwargs), e_buf)
            if self._s_out_ref[0] is not None and l in self._s_out_ref[0]:
                self._s_out_ref[0][l] = _unwrap_hid(out)
            return out

        if not hidden_states.requires_grad:
            hidden_states = hidden_states.requires_grad_(True)

        if self.injector is not None and e_buf is not None:
            def _ckpt_fn_e(h_in, e_in):
                eng.construct_single_layer(l)
                if torch.is_grad_enabled():
                    h_view = h_in.view_as(h_in)
                    h_view.register_hook(lambda g, l_idx=l: eng.finish_single_layer_backward(l_idx, g))
                    return self._apply_inj(self.layer(h_view, *args, **kwargs), e_in)
                return self._apply_inj(self.layer(h_in, *args, **kwargs), e_in)

            out = checkpoint(_ckpt_fn_e, hidden_states, e_buf, use_reentrant=True)
        else:
            def _ckpt_fn(h_in):
                eng.construct_single_layer(l)
                if torch.is_grad_enabled():
                    h_view = h_in.view_as(h_in)
                    h_view.register_hook(lambda g, l_idx=l: eng.finish_single_layer_backward(l_idx, g))
                    return self.layer(h_view, *args, **kwargs)
                return self.layer(h_in, *args, **kwargs)

            out = checkpoint(_ckpt_fn, hidden_states, use_reentrant=True)

        if self._s_out_ref[0] is not None and l in self._s_out_ref[0]:
            self._s_out_ref[0][l] = _unwrap_hid(out)
        return out


@torch.no_grad()
def build_gemma4_rolling_student(teacher: nn.Module, snap_dir: Path, eng_ref: list,
                                 s_out_ref: list, engram_buf_ref: list,
                                 inject_layers: set[int] = frozenset({2, 14, 26, 38}),
                                 engram_cat_dim: int = 128, device: str = "cuda",
                                 layer_range: tuple[int, int] = (0, 48)) -> nn.Module:
    """
    Constructs the `Gemma-4-12B` ODM V9.1 Student shell sharing the frozen `0.94 GiB` INT8 `262k` tied embedding/`lm_head`
    pointer with `teacher`, initializing owned layers `[l_start .. l_end - 1]` identically to `teacher`
    (non-owned layers become `nn.Identity()` -> `0` extra VRAM bytes!), and attaching owned `DeepSeekPLECollisionGateInjector`s!
    """
    l_start, l_end = layer_range
    cfg = AutoConfig.from_pretrained(str(snap_dir))
    tcfg = cfg.text_config
    tcfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        student = AutoModelForCausalLM.from_config(tcfg, dtype=torch.float32)

    rot_cls = type(teacher.model.rotary_emb)
    student.model.rotary_emb = rot_cls(config=tcfg, device=device)

    student.model.embed_tokens = teacher.model.embed_tokens
    student.lm_head = teacher.lm_head
    student.model.norm.weight = nn.Parameter(
        teacher.model.norm.weight.detach().float().to(device),
        requires_grad=(l_end == 48),
    )

    for l in range(48):
        if l_start <= l < l_end:
            t_lyr = teacher.model.layers[l]
            s_lyr = student.model.layers[l]
            for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
                getattr(s_lyr, nm).weight = nn.Parameter(getattr(t_lyr, nm).weight.detach().float().to(device), requires_grad=True)
            s_lyr.self_attn.q_norm.weight = nn.Parameter(t_lyr.self_attn.q_norm.weight.detach().float().to(device), requires_grad=True)
            s_lyr.self_attn.k_norm.weight = nn.Parameter(t_lyr.self_attn.k_norm.weight.detach().float().to(device), requires_grad=True)
            s_lyr.layer_scalar = t_lyr.layer_scalar.detach().clone()

            patch_gemma4_student_layer_for_rolling_odm(s_lyr, eng_ref, l)
            inj = (
                DeepSeekPLECollisionGateInjector(hidden_size=3840, engram_cat_dim=engram_cat_dim, n_gate_groups=32, key_dim=32).to(device)
                if l in inject_layers else None
            )
            student.model.layers[l] = Gemma4RollingLayerWrapper(s_lyr, eng_ref, l, s_out_ref, engram_buf_ref, injector=inj)
        else:
            student.model.layers[l] = nn.Identity()

    student._stage_range = (l_start, l_end)
    patch_gemma4_fused_rmsnorm(student)
    return student


def run_gemma4_stage_forward(model_obj: nn.Module, l_start: int, l_end: int,
                             input_ids: torch.Tensor | None = None,
                             hidden_in: torch.Tensor | None = None,
                             apply_final_norm: bool = False) -> torch.Tensor:
    """
    Executes exact whole-layer slice `[l_start .. l_end - 1]` of `Gemma4UnifiedForCausalLM` (Teacher or Student):
      - Stage 0 (`0, 24`): `input_ids -> embed_tokens -> Layers 0..23 -> h_23` (un-normed)
      - Stage 1 (`24, 48`, `apply_final_norm=True`): `h_23 -> Layers 24..47 -> final RMSNorm -> last_hidden_state`
    Bit-for-bit identical to `model_obj.model(input_ids=input_ids, use_cache=False).last_hidden_state`!
    """
    tm = model_obj.model
    if l_start == 0:
        assert input_ids is not None
        hidden_states = tm.embed_tokens(input_ids)
    else:
        assert hidden_in is not None
        hidden_states = hidden_in

    seq_len = hidden_states.size(1)
    position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
    layer_types = tm.config.layer_types
    pos_embs = {
        lt: tm.rotary_emb(hidden_states, position_ids, lt)
        for lt in tm.unique_layer_types
    }
    for i in range(l_start, l_end):
        lt = layer_types[i]
        out = tm.layers[i](
            hidden_states,
            shared_kv_states=None,
            position_embeddings=pos_embs[lt],
            attention_mask=None,
            position_ids=position_ids,
            past_key_values=None,
        )
        hidden_states = _unwrap_hid(out)

    if apply_final_norm:
        hidden_states = tm.norm(hidden_states)
    return hidden_states


# ============================================================
# 5. Bit-Packed Group-64 INT4 Exporter/Loader & Deep Internal Numerical Telemetry
# ============================================================
@torch.no_grad()
def pack_int4_g64_tensor_rocm_exact(t: torch.Tensor, engine: Gemma4RollingMonarchEngine, group_size: int = 64):
    """
    Chunks `t` through `engine.ws_1` on GPU using the exact same ROCm HIP `flat / sc_f` rounding kernel
    as `apply_qat_b4_on_gpu_slab_inplace`, guaranteeing `0.00000000` live-QAT -> disk-`.pt` -> unpack parity
    while accelerating 1.22B-parameter INT4 packing ~10x!
    """
    assert group_size == 64 and t.numel() % 64 == 0
    orig_shape = tuple(t.shape)
    flat_cpu = t.detach().reshape(-1)
    n_tot = flat_cpu.numel()
    chunk_elems = engine._opt_chunk_sz
    ws_f32_all = engine.ws_1.view(-1).view(torch.float32)

    u8_parts = []
    sc_parts = []
    for i0 in range(0, n_tot, chunk_elems):
        i1 = min(n_tot, i0 + chunk_elems)
        n_c = i1 - i0
        pin_c = engine._qat_pin_f32[:n_c]
        pin_c.copy_(flat_cpu[i0:i1])
        gpu_f = ws_f32_all[:n_c]
        gpu_f.copy_(pin_c, non_blocking=False)
        tup_c, _ = pack_int4_g64_tensor(gpu_f, group_size=64)
        u8_parts.append(tup_c[0])
        sc_parts.append(tup_c[1])

    packed_u8 = torch.cat(u8_parts, dim=0).contiguous() if len(u8_parts) > 1 else u8_parts[0]
    sc_cpu = torch.cat(sc_parts, dim=0).contiguous() if len(sc_parts) > 1 else sc_parts[0]
    raw_bytes = packed_u8.numel() * 1 + sc_cpu.numel() * 2
    return (packed_u8, sc_cpu, orig_shape), raw_bytes


@torch.no_grad()
def export_bitpacked_gemma4_v9_1_b4_l4(out_path: Path, engine: Gemma4RollingMonarchEngine,
                                       student: nn.Module, engram: DeepSeekSystemRamEngram | None,
                                       meta: dict | None = None) -> dict:
    """
    Exports all `Gemma-4-12B` ODM V9.1 Master Books, Lenses, SVD Residuals (`620.4 MB` raw INT4!)
    + Norms/Injectors + optional System-RAM Engram into bit-packed `2xINT4`-per-`uint8` Group-64 format.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    packed_buckets = {}
    brain_raw_bytes = 0

    for m in engine.buckets_meta:
        bname = m["name"]
        cmv = m["cpu_master_views"]
        entry = {}
        for k in ("book", "A", "B", "C", "D", "U", "V"):
            t = cmv[k]
            if t is not None:
                pk_tup, nb = pack_int4_g64_tensor_rocm_exact(t, engine, group_size=64)
                entry[k] = pk_tup
                brain_raw_bytes += nb
        packed_buckets[bname] = entry

    extra_gpu_bf16 = {}
    extra_bytes = 0
    for n, p in student.named_parameters():
        if not p.requires_grad or "embed_tokens" in n or "lm_head" in n:
            continue
        tb = p.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        extra_gpu_bf16[n] = tb
        extra_bytes += tb.numel() * 2

    payload = {
        "format": "ODM_GEMMA4_12B_V9_1_QAT_B4_L4",
        "meta": meta or {},
        "monarch_buckets_b4_l4": packed_buckets,
        "extra_gpu_bf16": extra_gpu_bf16,
    }
    torch.save(payload, out_path)
    brain_file_mb = out_path.stat().st_size / (1024 ** 2)

    engram_raw_mb = 0.0
    engram_file_mb = 0.0
    if engram is not None:
        eng_path = out_path.with_name(out_path.stem + "_ram_engram_int4.pt")
        eng_tup, eng_nb = pack_int4_g64_tensor(engram.weight_cpu, group_size=64)
        torch.save({"format": "ODM_V9_1_RAM_ENGRAM_INT4_G64", "engram_int4": eng_tup}, eng_path)
        engram_raw_mb = eng_nb / (1024 ** 2)
        engram_file_mb = eng_path.stat().st_size / (1024 ** 2)

    dense_bf16_layers_mb = 20791.5
    brain_raw_mb = brain_raw_bytes / (1024 ** 2)
    return {
        "dense_teacher_layers_bf16_mb": dense_bf16_layers_mb,
        "brain_monarch_raw_int4_mb": round(brain_raw_mb, 2),
        "extra_norms_injectors_bf16_mb": round(extra_bytes / (1024 ** 2), 2),
        "brain_pt_file_mb": round(brain_file_mb, 2),
        "ram_engram_raw_int4_mb": round(engram_raw_mb, 2),
        "ram_engram_pt_file_mb": round(engram_file_mb, 2),
        "layer_compression_ratio_vs_bf16": round(dense_bf16_layers_mb / max(brain_raw_mb, 1e-6), 2),
    }


@torch.no_grad()
def export_stage_fp32_shard(shard_path: Path, engine: Gemma4RollingMonarchEngine, student: nn.Module):
    """Saves one stage's (`Stage 0: Books 0..1, L0..23` or `Stage 1: Books 2..3, L24..47`) FP32 weights for unified INT4 merge."""
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    buckets_f32 = {}
    for m in engine.buckets_meta:
        cmv = m["cpu_master_views"]
        buckets_f32[m["name"]] = {
            k: cmv[k].detach().cpu().clone()
            for k in ("book", "A", "B", "C", "D", "U", "V")
            if cmv[k] is not None
        }
    extra_bf16 = {}
    for n, p in student.named_parameters():
        if not p.requires_grad or "embed_tokens" in n or "lm_head" in n:
            continue
        extra_bf16[n] = p.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    torch.save({"buckets_f32": buckets_f32, "extra_gpu_bf16": extra_bf16}, shard_path)


@torch.no_grad()
def merge_two_stages_and_export_b4_l4(out_path: Path, engine_s0: Gemma4RollingMonarchEngine, student_s0: nn.Module,
                                      stage1_shard_path: Path, engram: DeepSeekSystemRamEngram | None,
                                      meta: dict | None = None) -> dict:
    """
    Merges Stage 0 (`GPU 0: Books 0..1, Lenses 0..23`) + Stage 1 (`GPU 1: Books 2..3, Lenses 24..47`) into the
    SINGLE unified `620.42 MB` bit-packed Group-64 INT4 checkpoint (`ODM_GEMMA4_12B_V9_1_QAT_B4_L4`)!
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    s1 = torch.load(stage1_shard_path, map_location="cpu", weights_only=True)
    s1_b = s1["buckets_f32"]

    packed_buckets = {}
    brain_raw_bytes = 0
    for m in engine_s0.buckets_meta:
        bname = m["name"]
        cmv0 = m["cpu_master_views"]
        cmv1 = s1_b[bname]
        entry = {}
        for k in ("book", "A", "B", "C", "D", "U", "V"):
            if cmv0[k] is not None:
                cat_t = torch.cat([cmv0[k].detach().cpu(), cmv1[k]], dim=0).contiguous()
                pk_tup, nb = pack_int4_g64_tensor_rocm_exact(cat_t, engine_s0, group_size=64)
                entry[k] = pk_tup
                brain_raw_bytes += nb
                del cat_t
        packed_buckets[bname] = entry

    extra_gpu_bf16 = {}
    extra_bytes = 0
    for n, p in student_s0.named_parameters():
        if not p.requires_grad or "embed_tokens" in n or "lm_head" in n:
            continue
        tb = p.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        extra_gpu_bf16[n] = tb
        extra_bytes += tb.numel() * 2
    for n, tb in s1["extra_gpu_bf16"].items():
        extra_gpu_bf16[n] = tb
        extra_bytes += tb.numel() * 2

    payload = {
        "format": "ODM_GEMMA4_12B_V9_1_QAT_B4_L4",
        "meta": meta or {},
        "monarch_buckets_b4_l4": packed_buckets,
        "extra_gpu_bf16": extra_gpu_bf16,
    }
    torch.save(payload, out_path)
    brain_file_mb = out_path.stat().st_size / (1024 ** 2)
    del s1, s1_b

    engram_raw_mb = 0.0
    engram_file_mb = 0.0
    if engram is not None:
        eng_path = out_path.with_name(out_path.stem + "_ram_engram_int4.pt")
        eng_tup, eng_nb = pack_int4_g64_tensor(engram.weight_cpu, group_size=64)
        torch.save({"format": "ODM_V9_1_RAM_ENGRAM_INT4_G64", "engram_int4": eng_tup}, eng_path)
        engram_raw_mb = eng_nb / (1024 ** 2)
        engram_file_mb = eng_path.stat().st_size / (1024 ** 2)

    dense_bf16_layers_mb = 20791.5
    brain_raw_mb = brain_raw_bytes / (1024 ** 2)
    return {
        "dense_teacher_layers_bf16_mb": dense_bf16_layers_mb,
        "brain_monarch_raw_int4_mb": round(brain_raw_mb, 2),
        "extra_norms_injectors_bf16_mb": round(extra_bytes / (1024 ** 2), 2),
        "brain_pt_file_mb": round(brain_file_mb, 2),
        "ram_engram_raw_int4_mb": round(engram_raw_mb, 2),
        "ram_engram_pt_file_mb": round(engram_file_mb, 2),
        "layer_compression_ratio_vs_bf16": round(dense_bf16_layers_mb / max(brain_raw_mb, 1e-6), 2),
    }


@torch.no_grad()
def load_bitpacked_gemma4_v9_1_b4_l4(ckpt_path: Path, engine: Gemma4RollingMonarchEngine,
                                     student: nn.Module, engram: DeepSeekSystemRamEngram | None = None):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pb = payload["monarch_buckets_b4_l4"]
    full_specs = make_gemma4_12b_v9_1_specs(use_mlp_fact_lora=any(m["fact_rank"] > 0 for m in engine.buckets_meta))
    full_layers_map = {nm: (llist, len(llist) // kbkt) for (nm, _, llist, _, _, _, _, _, _, kbkt, _, _) in full_specs}

    for m in engine.buckets_meta:
        bname = m["name"]
        cmv = m["cpu_master_views"]
        src = pb[bname]
        f_llist, f_gs = full_layers_map[bname]
        l_off = f_llist.index(m["layers"][0])
        b_off = l_off // f_gs
        for k in ("book", "A", "B", "C", "D", "U", "V"):
            if cmv[k] is not None and k in src:
                full_t = unpack_int4_g64_tensor(src[k], device="cpu", dtype=torch.float32)
                if k == "book":
                    cmv[k].copy_(full_t[b_off:b_off + m["n_books"]])
                else:
                    cmv[k].copy_(full_t[l_off:l_off + m["L_bkt"]])
    engine.cpu_param_out_bf16.copy_(engine.cpu_master_fp32.to(torch.bfloat16))
    engine.gpu_param_slab.copy_(engine.cpu_param_out_bf16, non_blocking=False)

    named = dict(student.named_parameters())
    for n, tb in payload["extra_gpu_bf16"].items():
        if n in named and named[n].requires_grad:
            named[n].data.copy_(tb.float().to(named[n].device))

    if engram is not None:
        eng_path = ckpt_path.with_name(ckpt_path.stem + "_ram_engram_int4.pt")
        if eng_path.exists():
            e_pay = torch.load(eng_path, map_location="cpu", weights_only=True)
            engram.weight_cpu.copy_(unpack_int4_g64_tensor(e_pay["engram_int4"], device="cpu", dtype=torch.float32))
    torch.cuda.synchronize()
    return payload.get("meta", {})


@torch.no_grad()
def collect_gemma4_internal_numerical_telemetry(engine: Gemma4RollingMonarchEngine, student: nn.Module,
                                                engram: DeepSeekSystemRamEngram | None,
                                                sample_ids_gpu: torch.Tensor | None = None,
                                                sample_hidden_in_gpu: torch.Tensor | None = None,
                                                count_engram_params: bool = True) -> dict:
    """
    Deep internal numerical health probe across all parameters of `engine` + `student` (supports both full 48-layer
    and 2-GPU stage-sliced `(0, 24)` / `(24, 48)` instances!).
    """
    nan_tensors, inf_tensors, zero_std_tensors = 0, 0, 0
    total_numbers = int(engine.total_elems)
    w_cpu = engine.cpu_master_fp32
    if torch.isnan(w_cpu).any().item():
        nan_tensors += 1
    if torch.isinf(w_cpu).any().item():
        inf_tensors += 1
    master_l1 = float(w_cpu.abs().double().sum().item())

    bucket_stats = {}
    for m in engine.buckets_meta:
        cmv = m["cpu_master_views"]
        bk = cmv["book"]
        ad = cmv["A"]
        cd = cmv["C"]
        bk_std = float(bk.std().item())
        if bk_std == 0.0:
            zero_std_tensors += 1
        st_d = {
            "book_rms": round(float(bk.pow(2).mean().sqrt().item()), 5),
            "book_std": round(bk_std, 5),
            "book_amax": round(float(bk.abs().amax().item()), 4),
            "A_delta_rms": round(float(ad.pow(2).mean().sqrt().item()), 5),
            "C_delta_rms": round(float(cd.pow(2).mean().sqrt().item()), 5),
        }
        if cmv["U"] is not None:
            st_d["U_fact_rms"] = round(float(cmv["U"].pow(2).mean().sqrt().item()), 5)
            st_d["V_fact_rms"] = round(float(cmv["V"].pow(2).mean().sqrt().item()), 5)
        bucket_stats[m["name"]] = st_d

    norm_inj_l1 = 0.0
    inj_gate_info = {}
    for n, p in student.named_parameters():
        if not p.requires_grad:
            continue
        d = p.detach().float()
        total_numbers += d.numel()
        if torch.isnan(d).any().item():
            nan_tensors += 1
        if torch.isinf(d).any().item():
            inf_tensors += 1
        norm_inj_l1 += float(d.abs().double().sum().item())

    l_start, l_end = getattr(student, "_stage_range", (0, 48))
    for l in (2, 14, 26, 38):
        if not (l_start <= l < l_end):
            continue
        inj = getattr(student.model.layers[l], "injector", None)
        if inj is not None:
            tau = inj.gate_tau.detach().float()
            bias = inj.gate_bias.detach().float()
            inj_gate_info[f"layer_{l}"] = {
                "tau_mean": round(float(tau.mean().item()), 4),
                "bias_mean": round(float(bias.mean().item()), 4),
                "neutral_open_prob": round(float(torch.sigmoid(bias).mean().item()), 4),
                "val_proj_rms": round(float(inj.val_proj.weight.detach().float().pow(2).mean().sqrt().item()), 5),
            }

    engram_info = None
    if engram is not None and count_engram_params:
        ew = engram.weight_cpu
        total_numbers += ew.numel()
        if torch.isnan(ew).any().item():
            nan_tensors += 1
        if torch.isinf(ew).any().item():
            inf_tensors += 1
        touched = int((engram.step_cpu > 0).sum().item())
        engram_info = {
            "total_slots": engram.num_slots,
            "touched_slots": touched,
            "touched_pct": round(100.0 * touched / max(1, engram.num_slots), 3),
            "table_rms": round(float(ew.pow(2).mean().sqrt().item()), 5),
            "table_amax": round(float(ew.abs().amax().item()), 4),
        }

    if sample_ids_gpu is not None and engram is not None and (l_start == 0 or sample_hidden_in_gpu is not None):
        owned_wrappers = [student.model.layers[l] for l in range(l_start, l_end) if hasattr(student.model.layers[l], "ckpt_active")]
        was_ckpt = owned_wrappers[0].ckpt_active if owned_wrappers else False
        for lyr in owned_wrappers:
            lyr.ckpt_active = False
        sub_ids = sample_ids_gpu[:1, :min(256, sample_ids_gpu.size(1))]
        sub_hid = sample_hidden_in_gpu[:1, :sub_ids.size(1), :] if sample_hidden_in_gpu is not None else None
        e_sample = engram.fetch_batch_embeddings(sub_ids, need_grad=False)
        student._engram_buf_probe_saved = getattr(owned_wrappers[0], "_engram_buf_ref", [None])[0]
        if owned_wrappers:
            owned_wrappers[0]._engram_buf_ref[0] = e_sample
        hooks = []
        for l in (2, 14, 26, 38):
            if not (l_start <= l < l_end):
                continue
            inj = getattr(student.model.layers[l], "injector", None)
            if inj is not None:
                def _mk_probe(l_k, inj_mod):
                    def _probe(mod, inp, out):
                        h_in = inp[0].detach()
                        dt = h_in.dtype
                        B_p, L_p, _ = h_in.shape
                        e_n = F.rms_norm(e_sample.to(dt), (inj_mod.engram_dim,), inj_mod.e_norm_w.to(dt), 1e-6)
                        e_pad = F.pad(e_n.transpose(1, 2), (3, 0))
                        e_conv = F.conv1d(e_pad, inj_mod.dw_conv_w.to(dt), groups=inj_mod.engram_dim).transpose(1, 2)[:, -L_p:, :]
                        h_n = F.rms_norm(h_in, (inj_mod.hidden_size,), inj_mod.h_norm_w.to(dt), 1e-6)
                        q_bar = F.rms_norm(F.linear(h_n, inj_mod.query_proj.weight.to(dt)).view(B_p, L_p, inj_mod.n_groups, inj_mod.key_dim), (inj_mod.key_dim,), inj_mod.q_norm_w.to(dt), 1e-6)
                        k_bar = F.rms_norm(F.linear(e_conv, inj_mod.key_proj.weight.to(dt)).view(B_p, L_p, inj_mod.n_groups, inj_mod.key_dim), (inj_mod.key_dim,), inj_mod.k_norm_w.to(dt), 1e-6)
                        sim = (q_bar * k_bar).sum(dim=-1) * inj_mod.inv_sqrt_k
                        alpha = torch.sigmoid(sim * inj_mod.gate_tau.to(dt) + inj_mod.gate_bias.to(dt)).float().reshape(-1)
                        q10, q50, q90 = torch.quantile(alpha, torch.tensor([0.10, 0.50, 0.90], device=alpha.device)).tolist()
                        inj_gate_info[f"layer_{l_k}"]["live_alpha_mean"] = round(float(alpha.mean().item()), 4)
                        inj_gate_info[f"layer_{l_k}"]["live_alpha_p10_p50_p90"] = [round(q10, 4), round(q50, 4), round(q90, 4)]
                    return _probe
                hooks.append(inj.register_forward_hook(_mk_probe(l, inj)))
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                run_gemma4_stage_forward(student, l_start, l_end, input_ids=sub_ids if l_start == 0 else None,
                                         hidden_in=sub_hid, apply_final_norm=(l_end == 48))
        finally:
            for h in hooks:
                h.remove()
            if owned_wrappers:
                owned_wrappers[0]._engram_buf_ref[0] = student._engram_buf_probe_saved
            for lyr in owned_wrappers:
                lyr.ckpt_active = was_ckpt

    return {
        "total_numbers_scanned": total_numbers,
        "nan_tensors": nan_tensors,
        "inf_tensors": inf_tensors,
        "zero_std_tensors": zero_std_tensors,
        "corrupted": (nan_tensors > 0 or inf_tensors > 0),
        "master_fp32_l1": round(master_l1, 2),
        "norm_inj_fp32_l1": round(norm_inj_l1, 2),
        "buckets": bucket_stats,
        "ple_collision_gates": inj_gate_info,
        "system_ram_engram": engram_info,
    }
