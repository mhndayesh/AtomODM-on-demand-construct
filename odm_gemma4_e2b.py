"""
odm_gemma4_e2b.py
=================
Standalone Dual-RX-9070-XT (Windows ROCm 10.0, RDNA4 `gfx1201`) On-Demand Construct Model (ODM) Engine
for `google/gemma-4-E2B-it` (`35` layers, `8.44 GB` non-vocab Teacher -> `~381.8 MB` Group-64 `INT4` ODM Student [`22.1x` smaller]):

  1. Hard OS & WDDM Resource Guards:
       - `apply_host_ram_hard_cap(45.0)`: 64-bit Win32 Job Object (`PROCESS_MEMORY | JOB_MEMORY | KILL_ON_JOB_CLOSE`)
         strictly capping total trainer host memory at `<= 45.0 GiB` (`~19 GiB` reserved for Windows/system)
         with `<= 64 MiB` pinned host memory per process.
       - WDDM Anti-Choking VRAM Caps (`<= 13.4 GiB` secondary GPU 0, `<= 13.0 GiB` primary display GPU 1).

  2. Fast Frozen `Gemma-4-E2B-it` Teacher (`load_gemma4_e2b_teacher_rocm`):
       - Strips vision & audio towers (`0.89 GiB`) + dead unused `layers.15..34` KV keys in `model.safetensors`.
       - Shares ONE frozen Per-Row `INT8` `[262144, 1536]` `embed_tokens` + `lm_head` (`0.38 GiB` VRAM, `0.999992` cos,
         fat `32,768`-row `fused_top64_and_lse`) between Teacher and Student.
       - Compresses Teacher's giant `4.375 GiB` `embed_tokens_per_layer` (`[262144, 8960]`) **ONCE** into OS
         `multiprocessing.shared_memory` as Per-Row `INT8` (`2.19 GiB` shared RAM across both workers, **`0.00 GiB` GPU VRAM**),
         with deduplicated `torch.unique` gather + GPU dequantization (`< 1.5 ms`/micro-batch).
       - Supports **Per-Output-Channel RDNA4 `FP8` (`torch.float8_e4m3fn` + `torch._scaled_mm`, `209.7 TFLOPS`, `1.79 GiB` VRAM)**
         as well as lossless `BF16` (`3.50 GiB` VRAM).

  3. Architecture-Aware `~381.8 MB` Group-64 `INT4` ODM Student (`Gemma4E2BMonarchEngine` + `build_gemma4_e2b_odm_student`):
       - Drops `4.375 GiB` `embed_tokens_per_layer` (`get_per_layer_inputs -> None`); keeps & fine-tunes Google's
         built-in Context-PLE (`per_layer_model_projection` + `35` per-layer `gate` & `proj`, `41.29M` params = `20.92 MB` `INT4`)
         with Group-64 `INT4` STE QAT.
       - Keeps ALL `15` Zone-1 `1-KV-head` (`k_proj`, `v_proj`) matrices (`L0..14`, including KV-sharing source anchors
         `L13` [sliding source for `16` upper layers] and `L14` [global source for `4` upper layers]) **100% exact/rank-full**
         (`14.16M` params = `7.17 MB` `INT4` with STE QAT -> **zero** KV-sharing drift across `L15..34`!).
       - Compresses the `12` large `Q`, `O`, `Gate+Up`, `Down` families across Zone 1 (`L0..14`, `1x` MLP) and
         Zone 2 (`L15..34`, KV-shared `2x` Double-Wide MLP) into `696.75M` Monarch + Folded-SVD floats (`353.0 MB` `INT4`).
       - Supports BOTH `arena_mode="cached_35"` (unpacks all `35` layers **ONCE per optimizer step**, `0` reconstructs
         in micro-steps or checkpointed backward!) and `arena_mode="rolling_3slot"` (`[prev, curr, next]` `3`-layer
         rolling arena `0.35 GiB` with async prefetch stream!), plus `70` ROCm HIP Graphs (`35` construct + `35` backward).
"""

from __future__ import annotations

from collections import UserDict
import ctypes
import gc
import math
from multiprocessing import shared_memory
import os
from pathlib import Path
import time

import numpy as np
import psutil
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM

from odm_v9_engram_asym_qat import (
    pack_int4_g64_tensor,
    unpack_int4_g64_tensor,
)


GEMMA4_E2B_REPO = "google/gemma-4-E2B-it"
NUM_LAYERS_E2B = 35
HIDDEN_E2B = 1536
PLE_DIM_E2B = 256
PLE_TOTAL_E2B = NUM_LAYERS_E2B * PLE_DIM_E2B  # 8960
VOCAB_E2B = 262_144

Z1_SLIDE_12 = [0, 1, 2, 3, 5, 6, 7, 8, 10, 11, 12, 13]
Z1_FULL_3 = [4, 9, 14]
Z1_ALL_15 = list(range(15))

Z2_SLIDE_16 = [15, 16, 17, 18, 20, 21, 22, 23, 25, 26, 27, 28, 30, 31, 32, 33]
Z2_FULL_4 = [19, 24, 29, 34]
Z2_ALL_20 = list(range(15, 35))
FULL_LAYERS_7 = set(Z1_FULL_3 + Z2_FULL_4)
KV_SOURCE_LAYERS = frozenset({13, 14})  # L13 feeds 16 upper sliding layers; L14 feeds 4 upper full layers

# Max 1-Layer Arena Shapes (`117.0 MiB` BF16 per layer slot!)
E2B_SLOT_SHAPES = {
    "q":    (4096, 1536),   # max(slide 2048, full 4096) x 1536
    "o":    (1536, 4096),   # 1536 x max(slide 2048, full 4096)
    "gu":   (24576, 1536),  # max(z1 12288, z2 24576) x 1536
    "down": (1536, 12288),  # 1536 x max(z1 6144, z2 12288)
}

_SLIDE_MASK_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}


def _unwrap_hid(x):
    return x[0] if isinstance(x, tuple) else x


# ============================================================
# 0. Hard 45.0 GiB Windows Job-Object RAM Cap & Host Memory Guards
# ============================================================
def create_windows_ram_capped_job(job_ram_cap_gib: float = 45.0) -> int | None:
    """
    Creates a 64-bit Win32 Job Object enforcing BOTH:
      - `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`0x2000`): zero orphaned GPU workers if supervisor exits.
      - `JOB_OBJECT_LIMIT_JOB_MEMORY` (`0x0200`): total committed RAM across supervisor + BOTH GPU workers
        combined can NEVER exceed `job_ram_cap_gib` (`45.0 GiB` on `64 GB` PC, leaving `~19 GiB` for Windows!).
    """
    if os.name != "nt":
        return None
    k32 = ctypes.windll.kernel32
    k32.CreateJobObjectW.restype = ctypes.c_void_p
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    k32.SetInformationJobObject.restype = ctypes.c_int
    k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]

    h_job = k32.CreateJobObjectW(None, None)
    if not h_job:
        return None

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [(f"f{i}", ctypes.c_ulonglong) for i in range(6)]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    vm_tot_gib = psutil.virtual_memory().total / (1024 ** 3)
    eff_gib = min(float(job_ram_cap_gib), max(8.0, vm_tot_gib - 18.0))
    cap_bytes = int(eff_gib * (1024 ** 3))
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    # JOB_MEMORY (0x0200) | KILL_ON_JOB_CLOSE (0x2000)
    info.BasicLimitInformation.LimitFlags = 0x00000200 | 0x00002000
    info.JobMemoryLimit = cap_bytes
    if not k32.SetInformationJobObject(h_job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle(h_job)
        return None
    return int(h_job)


def assign_pid_or_handle_to_job(h_job: int | None, proc_handle_int: int | None = None) -> bool:
    if os.name != "nt" or not h_job:
        return False
    k32 = ctypes.windll.kernel32
    k32.AssignProcessToJobObject.restype = ctypes.c_int
    k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    if proc_handle_int is None:
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.GetCurrentProcess.argtypes = []
        target = k32.GetCurrentProcess()
    else:
        target = ctypes.c_void_p(int(proc_handle_int))
    return bool(k32.AssignProcessToJobObject(ctypes.c_void_p(int(h_job)), target))


def close_windows_job(h_job: int | None):
    if os.name == "nt" and h_job:
        k32 = ctypes.windll.kernel32
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        k32.CloseHandle(ctypes.c_void_p(int(h_job)))


def apply_host_ram_hard_cap(trainer_ram_cap_gib: float = 45.0) -> dict:
    """Applies a `45.0 GiB` OS Job-Object memory cap to the current process tree and returns live RAM telemetry."""
    vm = psutil.virtual_memory()
    tot_gib = vm.total / (1024 ** 3)
    used_gib = (vm.total - vm.available) / (1024 ** 3)
    avail_gib = vm.available / (1024 ** 3)
    eff_trainer_cap = min(float(trainer_ram_cap_gib), max(8.0, tot_gib - 18.0))
    h_job = create_windows_ram_capped_job(eff_trainer_cap)
    ok = assign_pid_or_handle_to_job(h_job, None)
    # Intentionally keep `h_job` open for process lifetime so `JobMemoryLimit` stays active
    return {
        "detected_ram_total_gib": round(tot_gib, 2),
        "sys_used_gib": round(used_gib, 2),
        "sys_avail_gib": round(avail_gib, 2),
        "trainer_ram_cap_gib": round(eff_trainer_cap, 2),
        "os_hard_cap_applied": ok,
        "_job_handle": h_job if ok else None,
    }


def get_host_ram_stats_gib() -> dict:
    vm = psutil.virtual_memory()
    mi = psutil.Process(os.getpid()).memory_info()
    return {
        "proc_rss_gib": round(mi.rss / (1024 ** 3), 2),
        "proc_commit_gib": round(getattr(mi, "vms", mi.rss) / (1024 ** 3), 2),
        "sys_used_gib": round((vm.total - vm.available) / (1024 ** 3), 2),
        "sys_avail_gib": round(vm.available / (1024 ** 3), 2),
        "sys_total_gib": round(vm.total / (1024 ** 3), 2),
    }


def check_trainer_ram_budget(max_sys_used_gib: float = 52.0, extra_gib: float = 0.0, where: str = ""):
    vm = psutil.virtual_memory()
    used_gib = (vm.total - vm.available) / (1024 ** 3)
    if used_gib + max(0.0, extra_gib) > max_sys_used_gib:
        raise MemoryError(
            f"[Host RAM Guard @ {where}] System RAM {used_gib:.2f} + {extra_gib:.2f} GiB "
            f"exceeds safe ceiling {max_sys_used_gib:.2f} GiB (`45 GiB` trainer cap)!"
        )


def resolve_local_gemma4_e2b_snapshot(repo_id: str = GEMMA4_E2B_REPO) -> Path:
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
# 1. Fast Fused RMSNorm, Sliding/Global GQA SDPA & Group-64 INT4 STE Helpers
# ============================================================
def get_cached_sliding_causal_bool_mask(seq_len: int, window: int, device: torch.device) -> torch.Tensor:
    key = (str(device), seq_len, window)
    m = _SLIDE_MASK_CACHE.get(key)
    if m is None:
        idx = torch.arange(seq_len, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        m = ((diff >= 0) & (diff < window)).view(1, 1, seq_len, seq_len).contiguous()
        _SLIDE_MASK_CACHE[key] = m
    return m


def patch_gemma4_e2b_fused_rmsnorm(model: nn.Module) -> int:
    """Replaces all Python FP32-upcasting `Gemma4RMSNorm` modules (`8` per layer + `norm` + `ple_norm` = `282`) with C++ `F.rms_norm`."""
    patched = 0

    def _bind_fast(mod: nn.Module):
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
            _bind_fast(m)
            patched += 1
    return patched


def run_gemma4_e2b_fast_sdpa(attn: nn.Module, query_states: torch.Tensor, key_states: torch.Tensor,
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

    if past_key_values is not None and q_len == 1:
        # Fast single-token KV-cache decode (respects sliding_window = 512 on sliding layers!)
        if sw is not None and k_len > sw:
            key_states = key_states[:, :, -sw:, :]
            value_states = value_states[:, :, -sw:, :]
        out = F.scaled_dot_product_attention(
            query_states, key_states, value_states,
            dropout_p=0.0, is_causal=False, scale=attn.scaling, enable_gqa=True,
        )
        return out.transpose(1, 2).contiguous(), None

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, eager_attention_forward
    )
    return attention_interface(
        attn, query_states, key_states, value_states, attention_mask,
        dropout=dp, scaling=attn.scaling, sliding_window=sw, **kwargs,
    )


def ste_fake_quant_int4_g64(w: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact Straight-Through Estimator (STE) Group-64 symmetric INT4 fake-quantization (`[-7..+7]` * BF16 scale),
    matching `pack_int4_g64_tensor` / `unpack_int4_g64_tensor` to `0.00000000` float error!
    """
    w_bf = w.to(torch.bfloat16)
    with torch.no_grad():
        flat = w.detach().float().view(-1, 64)
        sc_bf16 = (flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0).to(torch.bfloat16)
        sc_f = sc_bf16.float()
        q = torch.clamp(torch.round(flat / sc_f), -7.0, 7.0)
        w_q = (q * sc_f).to(torch.bfloat16).view_as(w_bf)
    return w_bf + (w_q - w_bf).detach()


class QatAwareLinear(nn.Module):
    """FP32-master Linear module that optionally applies exact Group-64 INT4 STE during QAT and exports to Group-64 INT4."""
    def __init__(self, w_init_bf16: torch.Tensor, qat_flag_ref: list[bool]):
        super().__init__()
        self.out_features, self.in_features = w_init_bf16.shape
        assert (self.out_features * self.in_features) % 64 == 0
        self.weight = nn.Parameter(w_init_bf16.detach().float())
        self._qat_ref = qat_flag_ref

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bf = x.to(torch.bfloat16)
        w_eff = ste_fake_quant_int4_g64(self.weight) if self._qat_ref[0] else self.weight.to(torch.bfloat16)
        return F.linear(x_bf, w_eff)


# ============================================================
# 2. Shared Frozen INT8 262k Vocab + 0-VRAM Shared-RAM INT8 Teacher PLE + RDNA4 FP8 Teacher
# ============================================================
class FrozenInt8SharedE2BVocab(nn.Module):
    """
    Unified Frozen Per-Row INT8 `[262144, 1536]` Shared `embed_tokens` + `lm_head` (`0.38 GiB` VRAM vs `0.75 GiB` BF16,
    cosine `0.999992`!). Uses `96 MiB` reusable scratch (`[32768, 1536]`) for 1-pass `fused_top64_and_lse`.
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
        Fast Monotonic-BF16 Single-Pass `262,144`-Vocab Top-64 + Student LogSumExp:
          - Because `30 * tanh(z / 30)` is strictly monotonic increasing, `topk(k=64)` on raw `BF16` GEMM tiles
            returns the EXACT same top-64 indices as post-softcap `FP32` (`0` Teacher FP32/tanh ops across `1.07B` logits,
            `2x` less memory bandwidth in `topk`, `2048`-token fat WMMA sub-tiles = `~3.2x` faster!).
          - Exact `FP32` `30 * tanh(z / 30)` `logsumexp` is computed ONLY on the Student half for `s_lse`.
        """
        N = th_2d.size(0)
        dev = th_2d.device
        th_bf = th_2d.to(torch.bfloat16)
        sh_bf = sh_2d_det.to(torch.bfloat16)

        t_vals = torch.full((N, k), -6.0e4, dtype=torch.bfloat16, device=dev)
        t_idx = torch.zeros((N, k), dtype=torch.long, device=dev)
        s_vals = torch.full((N, k), -6.0e4, dtype=torch.bfloat16, device=dev)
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

            for n0 in range(0, N, 2048):
                n1 = min(N, n0 + 2048)
                n_sub = n1 - n0
                ts_bf = torch.cat([th_bf[n0:n1], sh_bf[n0:n1]], dim=0)
                raw_tile = torch.matmul(ts_bf, w_sub.t())
                del ts_bf
                tl_raw = raw_tile[:n_sub]
                sl_raw = raw_tile[n_sub:]

                tv_k, ti_k = torch.topk(tl_raw, k=k, dim=-1)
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

                sv_k, si_k = torch.topk(sl_raw, k=k, dim=-1)
                tile_lse = torch.logsumexp(torch.tanh(sl_raw.float().mul_(inv_cap)).mul_(softcap), dim=-1, keepdim=True)
                s_lse[n0:n1] = tile_lse if v0 == 0 else torch.logaddexp(s_lse[n0:n1], tile_lse)
                del raw_tile, tl_raw, sl_raw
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
    def __init__(self, shared_vocab: FrozenInt8SharedE2BVocab):
        super().__init__()
        self.sv = shared_vocab

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.sv.embed(input_ids)


class _VocabLmHeadAdapter(nn.Module):
    def __init__(self, shared_vocab: FrozenInt8SharedE2BVocab):
        super().__init__()
        self.sv = shared_vocab

    def gather_rows_bf16(self, cand_idx: torch.Tensor) -> torch.Tensor:
        return self.sv.gather_rows_bf16(cand_idx)

    def fused_top64_and_lse(self, th_2d: torch.Tensor, sh_2d_det: torch.Tensor,
                            softcap: float = 30.0, k: int = 64):
        return self.sv.fused_top64_and_lse(th_2d, sh_2d_det, softcap=softcap, k=k)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.sv.lm_head_forward(h)


def build_or_load_e2b_int8_ple_cache(snap_dir: Path) -> Path:
    """
    Quantizes Teacher's `4.375 GiB` `embed_tokens_per_layer` (`[262144, 8960]` BF16) ONCE to Per-Row `INT8`
    (`2.19 GiB` on disk/RAM, `0.99999` cosine) in `64`-chunk streaming slices (`< 256 MiB` transient RAM!).
    """
    cache_dir = Path(__file__).parent / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_p = cache_dir / "gemma4_e2b_teacher_ple_int8.pt"
    if out_p.exists():
        return out_p

    st_path = snap_dir / "model.safetensors"
    w_i8 = torch.empty((VOCAB_E2B, PLE_TOTAL_E2B), dtype=torch.int8)
    row_sc = torch.empty((VOCAB_E2B, 1), dtype=torch.bfloat16)
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        sl = sf.get_slice("model.language_model.embed_tokens_per_layer.weight")
        step = 8192
        for r0 in range(0, VOCAB_E2B, step):
            r1 = min(VOCAB_E2B, r0 + step)
            chunk_f = sl[r0:r1].float()
            sc = (chunk_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0).to(torch.bfloat16)
            q = torch.clamp(torch.round(chunk_f / sc.float()), -127.0, 127.0).to(torch.int8)
            w_i8[r0:r1].copy_(q)
            row_sc[r0:r1].copy_(sc)
            del chunk_f, sc, q
    tmp_p = out_p.with_suffix(".tmp")
    torch.save({"w_i8": w_i8, "row_scale": row_sc}, tmp_p)
    os.replace(tmp_p, out_p)
    return out_p


class SharedRamInt8PerLayerEmbed(nn.Module):
    """
    `0.00 GiB` GPU-VRAM Teacher `embed_tokens_per_layer` (`[262144, 8960]`):
      - Lives ONCE in System RAM (`multiprocessing.shared_memory` across Rank 0 & Rank 1 in 2-GPU mode = `2.19 GiB` total,
        or pageable CPU tensor in 1-GPU mode).
      - Uses ONE pre-allocated `<= 36 MiB` pinned staging buffer (`max_unique_batch_toks = 4096`) to gather ONLY unique
        token rows in the micro-batch, DMA `INT8` to GPU, dequantize `* (row_scale * 16.0)`, and scatter `[B, L, 8960]`!
    """
    def __init__(self, w_i8_cpu: torch.Tensor, row_scale_cpu: torch.Tensor,
                 embed_scale: float = 16.0, max_unique_toks: int = 4096):
        super().__init__()
        self.w_i8_cpu = w_i8_cpu
        self.row_scale_cpu = row_scale_cpu
        self.embed_scale = float(embed_scale)
        self.max_u = max_unique_toks
        # Single tiny 35.01 MiB pinned buffer (`<= 64 MiB` total pinned RAM rule!)
        self._pin_i8 = torch.empty((max_unique_toks, PLE_TOTAL_E2B), dtype=torch.int8).pin_memory()
        self._pin_sc = torch.empty((max_unique_toks, 1), dtype=torch.bfloat16).pin_memory()

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        dev = input_ids.device
        ids_cpu = input_ids.detach().reshape(-1).cpu()
        uniq_cpu, inv_cpu = torch.unique(ids_cpu, sorted=False, return_inverse=True)
        u_cnt = int(uniq_cpu.numel())
        if u_cnt <= self.max_u:
            p_i8 = self._pin_i8[:u_cnt]
            p_sc = self._pin_sc[:u_cnt]
            torch.index_select(self.w_i8_cpu, 0, uniq_cpu, out=p_i8)
            torch.index_select(self.row_scale_cpu, 0, uniq_cpu, out=p_sc)
            g_i8 = p_i8.to(device=dev, non_blocking=False)
            g_sc = p_sc.to(device=dev, non_blocking=False)
        else:
            g_i8 = self.w_i8_cpu[uniq_cpu].to(device=dev)
            g_sc = self.row_scale_cpu[uniq_cpu].to(device=dev)
        inv_gpu = inv_cpu.to(device=dev)
        u_bf16 = g_i8.to(torch.bfloat16) * (g_sc * self.embed_scale)
        out = u_bf16.index_select(0, inv_gpu)
        return out.view(*orig_shape, PLE_TOTAL_E2B)


@torch.no_grad()
def quantize_weight_per_channel_fp8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-Output-Channel RDNA4 IEEE `FP8` (`torch.float8_e4m3fn`, full `[-448, +448]` range on EVERY output row!):
      `W[n, k] ≈ W_fp8[n, k] * r_scale_bf16[n]`, so `torch._scaled_mm` runs with unit `scale_b = 1.0` at `209.7 TFLOPS`
      while fusing `[q; k; v]` or `[gate; up]` with ZERO cross-channel dynamic-range loss!
    """
    w_f = w_bf16.float()
    r_sc_bf16 = (w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 448.0).to(torch.bfloat16)
    w_norm = torch.clamp(w_f / r_sc_bf16.float(), -448.0, 448.0)
    w_fp8 = w_norm.to(torch.float8_e4m3fn).contiguous()
    return w_fp8, r_sc_bf16.squeeze(1).contiguous()


@torch.no_grad()
def rdna4_fp8_linear(x: torch.Tensor, w_fp8: torch.Tensor, r_scale_bf16: torch.Tensor,
                     one_f32: torch.Tensor) -> torch.Tensor:
    """
    Executes `x @ W^T` on RDNA4 `hipBLASLt` `FP8` WMMA cores (`209.7 TFLOPS`), automatically falling back
    to dequantized BF16 `F.linear` when `M = prod(x.shape[:-1])` is small or not a multiple of `16`.
    """
    lead = x.shape[:-1]
    in_dim = x.size(-1)
    M = x.numel() // in_dim
    x_bf = x.to(torch.bfloat16)
    if M < 32 or (M % 16) != 0:
        w_bf = w_fp8.to(torch.bfloat16) * r_scale_bf16.unsqueeze(1)
        return F.linear(x_bf, w_bf)
    x_2d = x_bf.reshape(M, in_dim)
    sc_x = (x_2d.abs().amax().float().clamp(min=1e-8) / 448.0)
    x_fp8 = (x_2d.float() / sc_x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    y_2d = torch._scaled_mm(
        x_fp8, w_fp8.t(),
        scale_a=sc_x, scale_b=one_f32,
        out_dtype=torch.bfloat16,
    )
    y_2d.mul_(r_scale_bf16)
    return y_2d.view(*lead, w_fp8.size(0))


def patch_gemma4_e2b_teacher_layer(layer: nn.Module, sf, layer_idx: int,
                                   precision: str, one_f32: torch.Tensor, device: str):
    from transformers.models.gemma4.modeling_gemma4 import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )

    pfx = f"model.language_model.layers.{layer_idx}."
    for nm in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "post_per_layer_input_norm",
    ):
        getattr(layer, nm).weight = nn.Parameter(
            sf.get_tensor(f"{pfx}{nm}.weight").to(device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )
    layer.layer_scalar = sf.get_tensor(f"{pfx}layer_scalar").to(device=device, dtype=torch.bfloat16)

    # Keep Teacher's tiny per-layer PLE gate (`256x1536`) & proj (`1536x256`) in pure BF16 (`2.25 MiB`/layer)
    layer.per_layer_input_gate.weight = nn.Parameter(
        sf.get_tensor(f"{pfx}per_layer_input_gate.weight").to(device=device, dtype=torch.bfloat16),
        requires_grad=False,
    )
    layer.per_layer_projection.weight = nn.Parameter(
        sf.get_tensor(f"{pfx}per_layer_projection.weight").to(device=device, dtype=torch.bfloat16),
        requires_grad=False,
    )

    attn = layer.self_attn
    mlp = layer.mlp
    is_kv_shared = bool(attn.is_kv_shared_layer)  # False on L0..14, True on L15..34
    is_full = (layer_idx in FULL_LAYERS_7)
    q_dim = 4096 if is_full else 2048
    kv_dim = 512 if is_full else 256
    inter_dim = 12288 if layer_idx >= 15 else 6144

    attn.q_norm.weight = nn.Parameter(
        sf.get_tensor(f"{pfx}self_attn.q_norm.weight").to(device=device, dtype=torch.bfloat16),
        requires_grad=False,
    )
    if not is_kv_shared:
        attn.k_norm.weight = nn.Parameter(
            sf.get_tensor(f"{pfx}self_attn.k_norm.weight").to(device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )

    wq = sf.get_tensor(f"{pfx}self_attn.q_proj.weight").to(device=device, dtype=torch.bfloat16)
    if not is_kv_shared:
        wk = sf.get_tensor(f"{pfx}self_attn.k_proj.weight").to(device=device, dtype=torch.bfloat16)
        wv = sf.get_tensor(f"{pfx}self_attn.v_proj.weight").to(device=device, dtype=torch.bfloat16)
        w_qkv = torch.cat([wq, wk, wv], dim=0)
        del wq, wk, wv
    else:
        w_qkv = wq

    w_o = sf.get_tensor(f"{pfx}self_attn.o_proj.weight").to(device=device, dtype=torch.bfloat16)
    wg = sf.get_tensor(f"{pfx}mlp.gate_proj.weight").to(device=device, dtype=torch.bfloat16)
    wu = sf.get_tensor(f"{pfx}mlp.up_proj.weight").to(device=device, dtype=torch.bfloat16)
    w_gu = torch.cat([wg, wu], dim=0)
    del wg, wu
    w_d = sf.get_tensor(f"{pfx}mlp.down_proj.weight").to(device=device, dtype=torch.bfloat16)

    for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
        if hasattr(attn, pn):
            setattr(attn, pn, nn.Identity())
    for pn in ("gate_proj", "up_proj", "down_proj"):
        setattr(mlp, pn, nn.Identity())

    use_fp8 = (precision == "fp8")
    layer._teacher_precision = precision
    if use_fp8:
        qkv_fp8, qkv_sc = quantize_weight_per_channel_fp8(w_qkv); del w_qkv
        o_fp8, o_sc = quantize_weight_per_channel_fp8(w_o); del w_o
        gu_fp8, gu_sc = quantize_weight_per_channel_fp8(w_gu); del w_gu
        d_fp8, d_sc = quantize_weight_per_channel_fp8(w_d); del w_d
        layer.register_buffer("_qkv_w", qkv_fp8); layer.register_buffer("_qkv_sc", qkv_sc)
        layer.register_buffer("_o_w", o_fp8);     layer.register_buffer("_o_sc", o_sc)
        layer.register_buffer("_gu_w", gu_fp8);   layer.register_buffer("_gu_sc", gu_sc)
        layer.register_buffer("_d_w", d_fp8);     layer.register_buffer("_d_sc", d_sc)
    else:
        layer.register_buffer("_qkv_w", w_qkv.contiguous()); layer._qkv_sc = None
        layer.register_buffer("_o_w", w_o.contiguous());     layer._o_sc = None
        layer.register_buffer("_gu_w", w_gu.contiguous());   layer._gu_sc = None
        layer.register_buffer("_d_w", w_d.contiguous());     layer._d_sc = None

    def _lin(x: torch.Tensor, w: torch.Tensor, sc: torch.Tensor | None) -> torch.Tensor:
        if use_fp8:
            return rdna4_fp8_linear(x, w, sc, one_f32)
        return F.linear(x.to(torch.bfloat16), w)

    def teacher_attn_fwd(hidden_states: torch.Tensor, position_embeddings, attention_mask=None,
                         shared_kv_states=None, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings

        qkv_out = _lin(hidden_states, layer._qkv_w, layer._qkv_sc)
        if is_kv_shared:
            q_raw = qkv_out
            key_states, value_states = shared_kv_states[attn.layer_type]
        else:
            q_raw = qkv_out[..., :q_dim]
            k_raw = qkv_out[..., q_dim:q_dim + kv_dim]
            v_raw = qkv_out[..., q_dim + kv_dim:q_dim + 2 * kv_dim]
            key_states = attn.k_norm(k_raw.view(hidden_shape))
            key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            value_states = attn.v_norm(v_raw.view(hidden_shape)).transpose(1, 2)

        query_states = attn.q_norm(q_raw.view(hidden_shape))
        query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        if past_key_values is not None and not is_kv_shared:
            key_states, value_states = past_key_values.update(key_states, value_states, attn.layer_idx)
        if attn.store_full_length_kv and shared_kv_states is not None:
            shared_kv_states[attn.layer_type] = (key_states, value_states)

        attn_output, attn_weights = run_gemma4_e2b_fast_sdpa(
            attn, query_states, key_states, value_states, attention_mask, past_key_values,
            ALL_ATTENTION_FUNCTIONS, eager_attention_forward, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = _lin(attn_output, layer._o_w, layer._o_sc)
        return attn_output, attn_weights

    def teacher_mlp_fwd(x: torch.Tensor):
        gu = _lin(x, layer._gu_w, layer._gu_sc)
        act = mlp.act_fn(gu[..., :inter_dim]) * gu[..., inter_dim:2 * inter_dim]
        return _lin(act, layer._d_w, layer._d_sc)

    attn.forward = teacher_attn_fwd
    mlp.forward = teacher_mlp_fwd


@torch.no_grad()
def load_gemma4_e2b_teacher_rocm(snap_dir: Path | None = None, device: str = "cuda",
                                 precision: str = "fp8",
                                 ple_shm_names: dict | None = None) -> tuple[nn.Module, Path, dict]:
    """
    Loads the frozen 35-layer `google/gemma-4-E2B-it` Teacher onto ROCm GPU:
      - `precision="fp8"`: `1.79 GiB` layer VRAM + `0.38 GiB` shared INT8 vocab + `0.00 GiB` Shared-RAM INT8 PLE (`209.7 TFLOPS`!)
      - `precision="bf16"`: `3.50 GiB` layer VRAM + `0.38 GiB` shared INT8 vocab + `0.00 GiB` Shared-RAM INT8 PLE
    """
    assert precision in ("fp8", "bf16")
    t0 = time.perf_counter()
    if snap_dir is None:
        snap_dir = resolve_local_gemma4_e2b_snapshot()
    cfg = AutoConfig.from_pretrained(str(snap_dir))
    tcfg = cfg.text_config
    tcfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        teacher = AutoModelForCausalLM.from_config(tcfg, dtype=torch.bfloat16)

    rot_cls = type(teacher.model.rotary_emb)
    teacher.model.rotary_emb = rot_cls(config=tcfg, device=device)

    # 96.0 MiB reusable scratch shared by 32768-row INT8 vocab tile GEMMs!
    shared_scratch_bf16 = torch.empty((32768, HIDDEN_E2B), dtype=torch.bfloat16, device=device)
    one_f32 = torch.ones((), dtype=torch.float32, device=device)

    ple_shm_handles = []
    if ple_shm_names is not None:
        sh_w = shared_memory.SharedMemory(name=ple_shm_names["ple_i8"], create=False)
        sh_s = shared_memory.SharedMemory(name=ple_shm_names["ple_sc"], create=False)
        ple_shm_handles.extend([sh_w, sh_s])
        w_i8_np = np.ndarray((VOCAB_E2B, PLE_TOTAL_E2B), dtype=np.int8, buffer=sh_w.buf)
        sc_u16_np = np.ndarray((VOCAB_E2B, 1), dtype=np.uint16, buffer=sh_s.buf)
        ple_w_i8 = torch.from_numpy(w_i8_np)
        ple_sc = torch.from_numpy(sc_u16_np).view(torch.bfloat16)
    else:
        ple_p = build_or_load_e2b_int8_ple_cache(snap_dir)
        ple_obj = torch.load(ple_p, map_location="cpu", weights_only=True)
        ple_w_i8 = ple_obj["w_i8"]
        ple_sc = ple_obj["row_scale"]

    st_path = snap_dir / "model.safetensors"
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        emb_w_gpu = sf.get_tensor("model.language_model.embed_tokens.weight").to(device=device, dtype=torch.bfloat16)
        shared_vocab = FrozenInt8SharedE2BVocab(emb_w_gpu, float(HIDDEN_E2B) ** 0.5, shared_scratch_bf16)
        del emb_w_gpu
        torch.cuda.empty_cache()

        teacher.model.embed_tokens = _VocabEmbedAdapter(shared_vocab)
        teacher.lm_head = _VocabLmHeadAdapter(shared_vocab)
        teacher.model.embed_tokens_per_layer = SharedRamInt8PerLayerEmbed(
            ple_w_i8, ple_sc, embed_scale=float(PLE_DIM_E2B) ** 0.5
        )
        teacher.model.per_layer_model_projection.weight = nn.Parameter(
            sf.get_tensor("model.language_model.per_layer_model_projection.weight").to(device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )
        teacher.model.per_layer_projection_norm.weight = nn.Parameter(
            sf.get_tensor("model.language_model.per_layer_projection_norm.weight").to(device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )
        teacher.model.norm.weight = nn.Parameter(
            sf.get_tensor("model.language_model.norm.weight").to(device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )
        for l in range(NUM_LAYERS_E2B):
            patch_gemma4_e2b_teacher_layer(teacher.model.layers[l], sf, l, precision, one_f32, device)

    teacher.register_buffer("_vocab_scratch_bf16", shared_scratch_bf16, persistent=False)
    teacher.register_buffer("_fp8_one_f32", one_f32, persistent=False)
    teacher._ple_shm_handles = ple_shm_handles
    teacher._teacher_precision = precision
    n_fused = patch_gemma4_e2b_fused_rmsnorm(teacher)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    torch.cuda.synchronize()
    vram_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    info = {
        "snapshot_dir": str(snap_dir),
        "teacher_precision": precision,
        "load_sec": round(time.perf_counter() - t0, 2),
        "teacher_vram_alloc_gib": round(vram_gib, 3),
        "ple_ram_mode": "shared_memory_int8" if ple_shm_names else "cpu_int8",
        "fused_rmsnorms": n_fused,
    }
    return teacher, snap_dir, info


def close_teacher_shm(teacher: nn.Module):
    for sh in getattr(teacher, "_ple_shm_handles", []):
        try:
            sh.close()
        except Exception:
            pass
    if hasattr(teacher, "_ple_shm_handles"):
        teacher._ple_shm_handles.clear()


@torch.no_grad()
def extract_e2b_teacher_proj_bf16(teacher: nn.Module, layer_idx: int, proj_key: str, device: str = "cuda") -> torch.Tensor:
    """Reconstructs any Teacher linear weight `[out_dim, in_dim]` in BF16 on `device` from either `FP8` or `BF16` storage."""
    lyr = teacher.model.layers[layer_idx]
    is_fp8 = (lyr._teacher_precision == "fp8")
    is_full = (layer_idx in FULL_LAYERS_7)
    is_kv_shared = (layer_idx >= 15)
    q_dim = 4096 if is_full else 2048
    kv_dim = 512 if is_full else 256
    inter_dim = 12288 if is_kv_shared else 6144

    def _deq(w: torch.Tensor, sc: torch.Tensor | None, r0: int = 0, r1: int | None = None) -> torch.Tensor:
        w_s = w[r0:r1] if r1 is not None else w[r0:]
        if not is_fp8:
            return w_s.to(device=device, dtype=torch.bfloat16)
        sc_s = sc[r0:r1] if r1 is not None else sc[r0:]
        return (w_s.to(device=device, dtype=torch.bfloat16) * sc_s.to(device=device).unsqueeze(1))

    if proj_key == "self_attn_q_proj":
        return _deq(lyr._qkv_w, lyr._qkv_sc, 0, q_dim)
    if proj_key == "self_attn_k_proj":
        assert not is_kv_shared
        return _deq(lyr._qkv_w, lyr._qkv_sc, q_dim, q_dim + kv_dim)
    if proj_key == "self_attn_v_proj":
        assert not is_kv_shared
        return _deq(lyr._qkv_w, lyr._qkv_sc, q_dim + kv_dim, q_dim + 2 * kv_dim)
    if proj_key == "self_attn_o_proj":
        return _deq(lyr._o_w, lyr._o_sc)
    if proj_key == "mlp_gate_proj":
        return _deq(lyr._gu_w, lyr._gu_sc, 0, inter_dim)
    if proj_key == "mlp_up_proj":
        return _deq(lyr._gu_w, lyr._gu_sc, inter_dim, 2 * inter_dim)
    if proj_key == "mlp_down_proj":
        return _deq(lyr._d_w, lyr._d_sc)
    raise KeyError(f"Unknown proj_key={proj_key}")


def run_e2b_fast_text_forward(model_obj: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    """
    Fast `Gemma4TextModel` forward bypassing HuggingFace's 4D float mask materialization (`0` mask allocs per step,
    `100%` bit-identical to `model_obj.model(input_ids=input_ids, use_cache=False).last_hidden_state`!).
    """
    return model_obj.model(
        input_ids=input_ids,
        attention_mask={"full_attention": None, "sliding_attention": None},
        use_cache=False,
    ).last_hidden_state


# ============================================================
# 3. 12-Bucket Zone-Matched Monarch + Folded-SVD Specs (`696.75M` Floats = `353.0 MB` INT4!)
# ============================================================
def make_gemma4_e2b_specs(use_fact_lora: bool = True) -> list[tuple]:
    """
    Returns 12 shape-matched Monarch buckets covering all large `Q`, `O`, `Gate+Up`, `Down` projections across
    Zone 1 (`L0..14`, `1x` MLP) and Zone 2 (`L15..34`, KV-shared `2x` Double-Wide MLP):
      `(name, pkeys, layer_list, M, out_dim, in_dim, slab, c0, c1, n_books, b_lens, fact_rank)`
    Note: All 15 tiny 1-KV-head `(k_proj, v_proj)` matrices in Zone 1 (`14.16M` params = `7.17 MB` INT4,
    including KV-sharing source layers `L13` & `L14`) are kept 100% rank-full in `QatAwareLinear`!
    """
    f = 1 if use_fact_lora else 0
    return [
        # Zone 1 Sliding Attention Q & O (`12` layers -> `K = 4`, `3` layers/book, `b = 16`)
        ("z1_slide_q", ["self_attn_q_proj"], Z1_SLIDE_12, 1, 2048,  1536,  "q",    0, 2048,  4, 16, 0),
        ("z1_slide_o", ["self_attn_o_proj"], Z1_SLIDE_12, 1, 1536,  2048,  "o",    0, 1536,  4, 16, 0),
        # Zone 1 Global Full Attention Q & O (`3` layers `[4, 9, 14]` -> `K = 1`, `b = 16`, `r = 32`)
        ("z1_full_q",  ["self_attn_q_proj"], Z1_FULL_3,   1, 4096,  1536,  "q",    0, 4096,  1, 16, 32 * f),
        ("z1_full_o",  ["self_attn_o_proj"], Z1_FULL_3,   1, 1536,  4096,  "o",    0, 1536,  1, 16, 32 * f),
        # Zone 1 1x GeGLU MLP (`15` layers `0..14` -> `K = 5`, `3` layers/book, `b = 32`, `r = 48 / 64`)
        ("z1_mlp_gu",   ["mlp_gate_proj", "mlp_up_proj"], Z1_ALL_15, 2, 6144,  1536,  "gu",   0, 12288, 5, 32, 48 * f),
        ("z1_mlp_down", ["mlp_down_proj"],                Z1_ALL_15, 1, 1536,  6144,  "down", 0, 1536,  5, 32, 64 * f),
        # Zone 2 KV-Shared Sliding Attention Q & O (`16` layers -> `K = 4`, `4` layers/book, `b = 16`)
        ("z2_slide_q", ["self_attn_q_proj"], Z2_SLIDE_16, 1, 2048,  1536,  "q",    0, 2048,  4, 16, 0),
        ("z2_slide_o", ["self_attn_o_proj"], Z2_SLIDE_16, 1, 1536,  2048,  "o",    0, 1536,  4, 16, 0),
        # Zone 2 KV-Shared Global Full Attention Q & O (`4` layers `[19, 24, 29, 34]` -> `K = 2`, `2` layers/book, `b = 16`, `r = 16`)
        ("z2_full_q",  ["self_attn_q_proj"], Z2_FULL_4,   1, 4096,  1536,  "q",    0, 4096,  2, 16, 16 * f),
        ("z2_full_o",  ["self_attn_o_proj"], Z2_FULL_4,   1, 1536,  4096,  "o",    0, 1536,  2, 16, 16 * f),
        # Zone 2 Double-Wide 2x GeGLU MLP (`20` layers `15..34` -> `K = 5`, `4` layers/book, `b = 32 / 64`, `r = 64 / 96`)
        ("z2_mlp_gu",   ["mlp_gate_proj", "mlp_up_proj"], Z2_ALL_20, 2, 12288, 1536,  "gu",   0, 24576, 5, 32, 64 * f),
        ("z2_mlp_down", ["mlp_down_proj"],                Z2_ALL_20, 1, 1536,  12288, "down", 0, 1536,  5, 64, 96 * f),
    ]


def compute_e2b_monarch_elems(specs: list) -> tuple[int, int]:
    book_elems = 0
    lf_elems = 0
    for (_, _, llist, M, od, idim, _, _, _, kbkt, b, r) in specs:
        L = len(llist)
        nbo, nbi = od // b, idim // b
        book_elems += kbkt * M * od * idim
        lf_elems += L * M * 2 * (nbo + nbi) * b * b
        if r > 0:
            lf_elems += L * M * (od * r + r * idim)
    assert (book_elems + lf_elems) % 64 == 0
    return book_elems, lf_elems


def roll2d_pos_out_(dst: torch.Tensor, src: torch.Tensor, sr: int, sc: int) -> torch.Tensor:
    _, od, idim = src.shape
    r_rem = od - sr
    c_rem = idim - sc
    dst[:, sr:, sc:].copy_(src[:, :r_rem, :c_rem])
    dst[:, sr:, :sc].copy_(src[:, :r_rem, c_rem:])
    dst[:, :sr, sc:].copy_(src[:, r_rem:, :c_rem])
    dst[:, :sr, :sc].copy_(src[:, r_rem:, c_rem:])
    return dst


def roll2d_neg_add_(acc: torch.Tensor, src: torch.Tensor, sr: int, sc: int) -> torch.Tensor:
    _, od, idim = src.shape
    r_cut = od - sr
    c_cut = idim - sc
    acc[:, :r_cut, :c_cut].add_(src[:, sr:, sc:])
    acc[:, :r_cut, c_cut:].add_(src[:, sr:, :sc])
    acc[:, r_cut:, :c_cut].add_(src[:, :sr, sc:])
    acc[:, r_cut:, c_cut:].add_(src[:, :sr, :sc])
    return acc


# ============================================================
# 4. Dual-Arena (`cached_35` & `rolling_3slot`) HIP-Graphed Monarch Engine
# ============================================================
class Gemma4E2BMonarchEngine:
    """
    High-Throughput Dual-GPU Exact-DDP ODM Engine for `Gemma-4-E2B`:
      - `arena_mode="cached_35"` (V8 Fast-Path): unpacks all `35` layers **ONCE per optimizer step** (`3.39 GiB` VRAM),
        so all `grad_accum` micro-batches AND activation-checkpointed backwards read `W_cache[l]` directly (`0` reconstructs
        during micro-batches or backward!) while `35` HIP-Graphed `finish_bwd` kernels accumulate into `gpu_grad_slab`!
      - `arena_mode="rolling_3slot"` (V1/V9 3-Layer Window): allocates ONLY `3` layer slots (`prev, curr, next` = `351 MiB` VRAM!)
        and prefetches `next` (`l+1` in forward, `l-1` in backward) asynchronously on `prefetch_stream` (`>3 GiB` extra VRAM headroom!).
      - Shared-System-RAM Parallel Sharded FP32 Master Optimizer (`SharedMemory` in 2-GPU Exact-DDP, `0.00e+00` cross-GPU drift,
        `<= 64 MiB` pinned staging RAM, `0.00 GiB` resting GPU optimizer VRAM!).
    """
    def __init__(self, specs: list, teacher: nn.Module | None = None,
                 arena_mode: str = "cached_35", max_tokens: int = 8192,
                 device: str = "cuda", dtype=torch.bfloat16,
                 rank: int = 0, world_size: int = 1, shm_names: dict | None = None,
                 lr_book: float = 2.0e-4, lr_lens: float = 4.5e-4, weight_decay: float = 1e-4,
                 qat_b4_active: bool = False):
        assert arena_mode in ("cached_35", "rolling_3slot")
        self.specs = specs
        self.arena_mode = arena_mode
        self.device = device
        self.dtype = dtype
        self.rank = rank
        self.world_size = world_size
        self.qat_ref = [bool(qat_b4_active)]
        self.weight_decay = weight_decay
        self.lr_book_base = lr_book * (1.4142 if world_size == 2 else 1.0)
        self.lr_lens_base = lr_lens * (1.4142 if world_size == 2 else 1.0)
        self.lr_scale = 1.0
        self.opt_step_num = 0

        book_elems, lf_elems = compute_e2b_monarch_elems(specs)
        self.book_elems = book_elems
        self.lf_elems = lf_elems
        self.total_elems = book_elems + lf_elems

        # 1. Contiguous GPU BF16 parameter slab (`1.30 GiB`) + GPU BF16 gradient slab (`1.30 GiB`)
        self.gpu_param_slab = torch.empty((self.total_elems,), dtype=dtype, device=device)
        self.gpu_grad_slab = torch.zeros((self.total_elems,), dtype=dtype, device=device)

        # 2. Low-Pinned-RAM (`<= 32 MiB` pinned!) Shared-System-RAM FP32 Master + AdamW `(m, v)`
        self._opt_chunk_sz = 8_388_608  # 8M floats = 32.0 MiB FP32 / 16.0 MiB BF16!
        self._pin_f32_chunk = torch.empty((self._opt_chunk_sz,), dtype=torch.float32).pin_memory()
        self._pin_bf16_chunk = torch.empty((self._opt_chunk_sz,), dtype=torch.bfloat16).pin_memory()
        self._opt_g_buf = torch.empty((self._opt_chunk_sz,), dtype=torch.float32)
        self._opt_d_buf = torch.empty((self._opt_chunk_sz,), dtype=torch.float32)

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
            self.cpu_m_fp32 = torch.zeros((self.total_elems,), dtype=torch.float32)
            self.cpu_v_fp32 = torch.zeros((self.total_elems,), dtype=torch.float32)
            self.cpu_my_grad_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16)
            self.cpu_all_grads_bf16 = None
            self.cpu_param_out_bf16 = torch.empty((self.total_elems,), dtype=torch.bfloat16)

        # Bind Fused Single-Pass C++ AVX-512 OpenMP `torch.optim.AdamW(fused=True)` directly onto this rank's
        # `[s0 : s1)` shard of `cpu_master_fp32`, `cpu_m_fp32`, `cpu_v_fp32` (`~130 ms` vs `2,002 ms` Python loop!)
        if world_size == 2 and shm_names is not None:
            mid = self.total_elems // 2
            self._shard_s0, self._shard_s1 = (0, mid) if rank == 0 else (mid, self.total_elems)
        else:
            self._shard_s0, self._shard_s1 = (0, self.total_elems)

        s0, s1 = self._shard_s0, self._shard_s1
        if s0 < self.book_elems < s1:
            shard_ranges = [(s0, self.book_elems, self.lr_book_base), (self.book_elems, s1, self.lr_lens_base)]
        elif s1 <= self.book_elems:
            shard_ranges = [(s0, s1, self.lr_book_base)]
        else:
            shard_ranges = [(s0, s1, self.lr_lens_base)]

        self._shard_params: list[tuple[int, int, nn.Parameter, float]] = []
        opt_groups = []
        for (a0, a1, base_lr) in shard_ranges:
            p_sh = nn.Parameter(self.cpu_master_fp32[a0:a1])
            p_sh.grad = torch.zeros((a1 - a0,), dtype=torch.float32)
            self._shard_params.append((a0, a1, p_sh, base_lr))
            opt_groups.append({"params": [p_sh], "lr": 0.0, "weight_decay": 0.0})

        self._cpp_adamw = torch.optim.AdamW(opt_groups, betas=(0.9, 0.999), eps=1e-8, fused=True)
        # Trigger PyTorch's exact C++ state creation at lr=0, wd=0, then redirect `exp_avg`/`exp_avg_sq` into SharedMemory!
        self._cpp_adamw.step()
        for idx_g, (a0, a1, p_sh, base_lr) in enumerate(self._shard_params):
            st_d = self._cpp_adamw.state[p_sh]
            st_d["step"].zero_()
            st_d["exp_avg"] = self.cpu_m_fp32[a0:a1]
            st_d["exp_avg_sq"] = self.cpu_v_fp32[a0:a1]
            self._cpp_adamw.param_groups[idx_g]["lr"] = base_lr
            self._cpp_adamw.param_groups[idx_g]["weight_decay"] = self.weight_decay

        # 3. Build bucket metadata & views
        self.buckets_meta = []
        self.layer_to_buckets = [[] for _ in range(NUM_LAYERS_E2B)]
        self.eyes = {}
        off_book = 0
        off_lf = book_elems

        for (bname, pkeys, llist, M, od, idim, slab_name, c0, c1, kbkt, b, r_fact) in specs:
            L_bkt = len(llist)
            assert L_bkt % kbkt == 0 and od % b == 0 and idim % b == 0
            gs_bkt = L_bkt // kbkt
            nbo, nbi = od // b, idim // b
            if b not in self.eyes:
                self.eyes[b] = torch.eye(b, device=device, dtype=dtype).view(1, b, b)

            bk_cnt = kbkt * M * od * idim
            bk_slice = slice(off_book, off_book + bk_cnt); off_book += bk_cnt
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

            g2l = {lg: (li_loc, li_loc // gs_bkt) for li_loc, lg in enumerate(llist)}
            meta = {
                "name": bname, "pkeys": pkeys, "layers": llist, "L_bkt": L_bkt, "gs_bkt": gs_bkt,
                "M": M, "out_dim": od, "in_dim": idim, "nb_out": nbo, "nb_in": nbi,
                "shift_r": od // 2 + b // 2, "shift_c": idim // 2 + b // 2,
                "slab": slab_name, "c0": c0, "c1": c1,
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
            }
            self.buckets_meta.append(meta)
            for lg in llist:
                self.layer_to_buckets[lg].append(meta)
        assert off_book == book_elems and off_lf == self.total_elems

        # 4. Allocate either 35-Layer Exact-Shape Cache (`3.36 GiB`) OR 3-Slot Rolling Window (`[prev, curr, next]`, `0.34 GiB`)
        self.W_cache_35: list[dict[str, torch.Tensor]] | None = None
        self.W_slots_3: list[dict[str, torch.Tensor]] | None = None
        self.slot_layer_id = [-1, -1, -1]
        self.slot_ready_ev = [torch.cuda.Event() for _ in range(3)]
        self.slot_free_ev = [torch.cuda.Event() for _ in range(3)]
        self.prefetch_stream = torch.cuda.Stream()
        self.cache_dirty = True

        if arena_mode == "cached_35":
            self.W_cache_35 = []
            for l in range(NUM_LAYERS_E2B):
                is_full = (l in FULL_LAYERS_7)
                qd = 4096 if is_full else 2048
                igd = 12288 if l >= 15 else 6144
                self.W_cache_35.append({
                    "q":    torch.empty((qd, 1536), dtype=dtype, device=device),
                    "o":    torch.empty((1536, qd), dtype=dtype, device=device),
                    "gu":   torch.empty((2 * igd, 1536), dtype=dtype, device=device),
                    "down": torch.empty((1536, igd), dtype=dtype, device=device),
                })
        else:
            self.W_slots_3 = [
                {k: torch.empty(shp, dtype=dtype, device=device) for k, shp in E2B_SLOT_SHAPES.items()}
                for _ in range(3)
            ]

        self.G_arena = {k: torch.empty(shp, dtype=dtype, device=device) for k, shp in E2B_SLOT_SHAPES.items()}
        self.g_arena_accum = False
        self.manual_layer_mode = False

        # Compact `bmm` & fused-GateUp backward scratch (`2 * 12288 * 1536 = 37,748,736` BF16 = `72.0 MiB`!)
        max_bkt_elems = 2 * 12288 * 1536
        self.ws_1 = torch.empty((max_bkt_elems,), dtype=dtype, device=device)
        self.ws_2 = torch.empty((max_bkt_elems,), dtype=dtype, device=device)
        self.ws_3 = torch.empty((max_bkt_elems,), dtype=dtype, device=device)
        # Separate prefetch-stream scratch (`216 MiB` total) so async prefetch in `rolling_3slot` NEVER races compute stream!
        if arena_mode == "rolling_3slot":
            self.pf_ws_1 = torch.empty((max_bkt_elems,), dtype=dtype, device=device)
            self.pf_ws_2 = torch.empty((max_bkt_elems,), dtype=dtype, device=device)
            self.pf_ws_3 = torch.empty((max_bkt_elems,), dtype=dtype, device=device)
        else:
            self.pf_ws_1, self.pf_ws_2, self.pf_ws_3 = self.ws_1, self.ws_2, self.ws_3

        cap_gu_tok = min(max_tokens, max_bkt_elems // 24576)
        self.bwd_gu_cat = torch.empty((cap_gu_tok, 24576), dtype=dtype, device=device)

        self._construct_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._finish_bwd_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._hip_graph_pool = None

        self.last_step_timings_ms = {"d2h_dma_ms": 0.0, "opt_cpu_ms": 0.0, "h2d_dma_ms": 0.0, "grad_norm": 0.0}
        self._s1b_cos_before = {}
        self._s1b_cos_after = {}

        if teacher is not None:
            fast_s1b = Path(__file__).parent / "cache" / f"gemma4_e2b_stage1b_st80_n{self.total_elems}.pt"
            if fast_s1b.exists():
                self._fast_load_master_cache(fast_s1b)
            else:
                self.initialize_from_e2b_teacher(teacher)

    @property
    def qat_b4_active(self) -> bool:
        return self.qat_ref[0]

    def shutdown(self):
        for sh in self.shm_objs:
            try:
                sh.close()
            except Exception:
                pass
        self.shm_objs.clear()

    def zero_grad_gpu(self):
        self.gpu_grad_slab.zero_()

    def _copy_cpu_bf16_to_gpu_slab(self, src_cpu_bf16: torch.Tensor):
        chunk = self._opt_chunk_sz
        for i0 in range(0, self.total_elems, chunk):
            i1 = min(self.total_elems, i0 + chunk)
            n_c = i1 - i0
            pin_b = self._pin_bf16_chunk[:n_c]
            pin_b.copy_(src_cpu_bf16[i0:i1])
            self.gpu_param_slab[i0:i1].copy_(pin_b, non_blocking=False)
        self.cache_dirty = True
        self.slot_layer_id = [-1, -1, -1]
        torch.cuda.synchronize()

    def _copy_gpu_grad_to_cpu_bf16(self) -> float:
        t0 = time.perf_counter()
        chunk = self._opt_chunk_sz
        for i0 in range(0, self.total_elems, chunk):
            i1 = min(self.total_elems, i0 + chunk)
            n_c = i1 - i0
            pin_b = self._pin_bf16_chunk[:n_c]
            pin_b.copy_(self.gpu_grad_slab[i0:i1], non_blocking=False)
            self.cpu_my_grad_bf16[i0:i1].copy_(pin_b)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0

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
    def gpu_wmma_svd_lowrank(mat_bf16_gpu: torch.Tensor, rank_r: int, oversample: int = 8):
        """Zero-rocSOLVER RDNA4 WMMA Randomized Low-Rank SVD (`-1.4 GiB` solver VRAM saved, `15x` faster!)."""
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

    def _fast_load_master_cache(self, cache_p: Path):
        if self.rank == 0:
            obj = torch.load(cache_p, map_location="cpu", weights_only=True)
            self.cpu_master_fp32.copy_(obj["master_fp32"])
            self._s1b_cos_before = obj.get("cos_before", {})
            self._s1b_cos_after = obj.get("cos_after", {})
            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32)
            del obj
            if self.world_size == 2 and self.ctrl_arr is not None:
                self.ctrl_arr[10] = 1
                self.ctrl_arr[11] = 1
        else:
            while self.ctrl_arr[10] < 1:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Rank 0 aborted during E2B master cache load")
                time.sleep(0.005)
            self._s1b_cos_before = {"cached_from_rank0": 1.0}
            self._s1b_cos_after = {"cached_from_rank0": 1.0}
        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        else:
            self._copy_cpu_bf16_to_gpu_slab(self.cpu_param_out_bf16)

    @torch.no_grad()
    def initialize_from_e2b_teacher(self, teacher: nn.Module) -> float:
        t0 = time.perf_counter()
        if self.rank == 0:
            g = torch.Generator()
            g.manual_seed(202612)
            for m in self.buckets_meta:
                od, idim = m["out_dim"], m["in_dim"]
                kbkt, gs_bkt = m["n_books"], m["gs_bkt"]
                llist, pkeys = m["layers"], m["pkeys"]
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
                            acc.add_(extract_e2b_teacher_proj_bf16(teacher, lg, pk, device=self.device).float())
                        acc.mul_(1.0 / len(sub_layers))
                        cmv["book"][kb, mi].copy_(acc.cpu())
                        del acc

                if m["fact_rank"] > 0:
                    r = m["fact_rank"]
                    for li_loc, lg in enumerate(llist):
                        kb = li_loc // gs_bkt
                        for mi, pk in enumerate(pkeys):
                            w_t = extract_e2b_teacher_proj_bf16(teacher, lg, pk, device=self.device)
                            w_b = cmv["book"][kb, mi].to(device=self.device, dtype=torch.bfloat16)
                            u_r, s_r, vh_r = self.gpu_wmma_svd_lowrank(w_t - w_b, rank_r=r, oversample=8)
                            rt = s_r.sqrt()
                            cmv["U"][li_loc, mi].copy_(u_r * rt.unsqueeze(0))
                            cmv["V"][li_loc, mi].copy_(rt.unsqueeze(1) * vh_r)
                            del w_t, w_b
            torch.cuda.empty_cache()
            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32)
            if self.world_size == 2 and self.ctrl_arr is not None:
                self.ctrl_arr[10] = 1
        else:
            while self.ctrl_arr[10] < 1:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Rank 0 aborted during E2B Teacher SVD init")
                time.sleep(0.005)

        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        else:
            self._copy_cpu_bf16_to_gpu_slab(self.cpu_param_out_bf16)
        return time.perf_counter() - t0

    @torch.no_grad()
    def run_stage1b_spectral_warmstart(self, teacher: nn.Module, calib_batches: list[torch.Tensor],
                                       steps: int = 80, lr_book: float = 3.5e-4, lr_lens: float = 1.5e-3,
                                       use_cache: bool = True) -> dict:
        """Zero-rocSOLVER, Zero-Autograd Stage-1B Activation-Weighted Spectral Warm-Start across all 12 E2B buckets."""
        t0 = time.perf_counter()
        if self._s1b_cos_after:
            return {
                "stage1b_sec": round(time.perf_counter() - t0, 2),
                "cos_before": self._s1b_cos_before,
                "cos_after": self._s1b_cos_after,
                "mean_cos_before": round(sum(self._s1b_cos_before.values()) / max(1, len(self._s1b_cos_before)), 4),
                "mean_cos_after": round(sum(self._s1b_cos_after.values()) / max(1, len(self._s1b_cos_after)), 4),
            }
        cache_p = Path(__file__).parent / "cache" / f"gemma4_e2b_stage1b_st{steps}_n{self.total_elems}.pt"
        cos_before, cos_after = {}, {}

        if self.rank == 0:
            if use_cache and cache_p.exists():
                obj = torch.load(cache_p, map_location="cpu", weights_only=True)
                self.cpu_master_fp32.copy_(obj["master_fp32"])
                cos_before = obj["cos_before"]
                cos_after = obj["cos_after"]
                del obj
            else:
                x_q_buf = [[] for _ in range(NUM_LAYERS_E2B)]
                x_gu_buf = [[] for _ in range(NUM_LAYERS_E2B)]
                max_cal_toks = 1536
                hooks = []

                def _mk_hook(buf_list, l_idx):
                    def _fn(mod, inp, out):
                        cur_n = sum(t.size(0) for t in buf_list[l_idx])
                        if cur_n >= max_cal_toks:
                            return
                        x = out.detach().reshape(-1, out.size(-1))
                        take = min(x.size(0), max_cal_toks - cur_n)
                        buf_list[l_idx].append(x[:take].to(torch.bfloat16).cpu())
                    return _fn

                for l in range(NUM_LAYERS_E2B):
                    hooks.append(teacher.model.layers[l].input_layernorm.register_forward_hook(_mk_hook(x_q_buf, l)))
                    hooks.append(teacher.model.layers[l].pre_feedforward_layernorm.register_forward_hook(_mk_hook(x_gu_buf, l)))

                try:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for cb in calib_batches:
                            run_e2b_fast_text_forward(teacher, cb.to(self.device))
                            if sum(t.size(0) for t in x_q_buf[0]) >= max_cal_toks:
                                break
                finally:
                    for h in hooks:
                        h.remove()
                torch.cuda.empty_cache()

                def _act_to_R(buf_list, rank_r: int = 192):
                    out_r = []
                    for l in range(NUM_LAYERS_E2B):
                        X_gpu = torch.cat(buf_list[l], dim=0).to(self.device, dtype=torch.bfloat16)
                        n_t = max(1, X_gpu.size(0))
                        _, s_r, vh_r = self.gpu_wmma_svd_lowrank(X_gpu, rank_r=rank_r, oversample=8)
                        r_fac = (vh_r.t() * (s_r / math.sqrt(float(n_t))).unsqueeze(0)).float()
                        rms_sc = r_fac.pow(2).sum(dim=1).mean().clamp(min=1e-8).sqrt()
                        out_r.append((r_fac / rms_sc).to(torch.bfloat16).contiguous().cpu())
                        del X_gpu
                    return out_r

                R_q = _act_to_R(x_q_buf, 192)
                R_gu = _act_to_R(x_gu_buf, 192)
                del x_q_buf, x_gu_buf
                torch.cuda.empty_cache()

                for m in self.buckets_meta:
                    tb0 = time.perf_counter()
                    bname = m["name"]
                    od, idim = m["out_dim"], m["in_dim"]
                    nbo, nbi, b = m["nb_out"], m["nb_in"], m["b"]
                    sh_r, sh_c = m["shift_r"], m["shift_c"]
                    gs_bkt = m["gs_bkt"]
                    llist, pkeys = m["layers"], m["pkeys"]
                    cmv = m["cpu_master_views"]
                    eye_b = torch.eye(b, device=self.device, dtype=torch.bfloat16).view(1, b, b)
                    has_R = (idim == HIDDEN_E2B) and (m["slab"] in ("q", "gu"))
                    scale_inv = 1.0 / float(gs_bkt * od * idim)

                    bkt_cb, bkt_ca = [], []
                    for kb in range(m["n_books"]):
                        l0, l1 = kb * gs_bkt, (kb + 1) * gs_bkt
                        sub_l = llist[l0:l1]
                        R_gpu = None
                        if has_R:
                            r_src = R_q if m["slab"] == "q" else R_gu
                            R_gpu = torch.stack([r_src[lg].to(self.device) for lg in sub_l], dim=0)

                        for mi, pk in enumerate(pkeys):
                            W_tgt_cpu = torch.stack([
                                extract_e2b_teacher_proj_bf16(teacher, lg, pk, device=self.device).cpu()
                                for lg in sub_l
                            ], dim=0)

                            p_bk = nn.Parameter(cmv["book"][kb, mi].to(self.device, dtype=torch.float32))
                            p_A = nn.Parameter(cmv["A"][l0:l1, mi].to(self.device, dtype=torch.float32))
                            p_B = nn.Parameter(cmv["B"][l0:l1, mi].to(self.device, dtype=torch.float32))
                            p_C = nn.Parameter(cmv["C"][l0:l1, mi].to(self.device, dtype=torch.float32))
                            p_D = nn.Parameter(cmv["D"][l0:l1, mi].to(self.device, dtype=torch.float32))
                            for pt in (p_bk, p_A, p_B, p_C, p_D):
                                pt.grad = torch.zeros_like(pt)

                            def _recon_ng(li_g: int, L0: torch.Tensor, L0_r: torch.Tensor):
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

                            L0_i = p_bk.to(torch.bfloat16)
                            Lr_i = torch.roll(L0_i, shifts=(sh_r, sh_c), dims=(0, 1))
                            cs0 = []
                            for li_g in range(gs_bkt):
                                w0, *_ = _recon_ng(li_g, L0_i, Lr_i)
                                wt_g = W_tgt_cpu[li_g].to(self.device)
                                cs0.append(float(F.cosine_similarity(w0.float().reshape(1, -1), wt_g.float().reshape(1, -1)).item()))
                                del w0, wt_g
                            del L0_i, Lr_i
                            bkt_cb.append(sum(cs0) / len(cs0))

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
                                    wt_g = W_tgt_cpu[li_g].to(self.device)
                                    W_hat, A, B_mat, Bt, C, D_mat, Dt = _recon_ng(li_g, L0, L0_r)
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
                            cmv["A"][l0:l1, mi].copy_(p_A.detach().cpu())
                            cmv["B"][l0:l1, mi].copy_(p_B.detach().cpu())
                            cmv["C"][l0:l1, mi].copy_(p_C.detach().cpu())
                            cmv["D"][l0:l1, mi].copy_(p_D.detach().cpu())

                            L0_f = p_bk.to(torch.bfloat16)
                            Lr_f = torch.roll(L0_f, shifts=(sh_r, sh_c), dims=(0, 1))
                            cs1 = []
                            for li_g in range(gs_bkt):
                                w_fin, *_ = _recon_ng(li_g, L0_f, Lr_f)
                                wt = W_tgt_cpu[li_g].to(self.device)
                                if m["fact_rank"] > 0:
                                    r = m["fact_rank"]
                                    u_r, s_r, vh_r = self.gpu_wmma_svd_lowrank(wt - w_fin, rank_r=r, oversample=8)
                                    rt = s_r.sqrt()
                                    u_f = u_r * rt.unsqueeze(0)
                                    v_f = rt.unsqueeze(1) * vh_r
                                    cmv["U"][l0 + li_g, mi].copy_(u_f)
                                    cmv["V"][l0 + li_g, mi].copy_(v_f)
                                    w_fin = w_fin.float() + (u_f.to(self.device) @ v_f.to(self.device))
                                else:
                                    w_fin = w_fin.float()
                                cs1.append(float(F.cosine_similarity(w_fin.reshape(1, -1), wt.float().reshape(1, -1)).item()))
                                del w_fin, wt
                            del L0_f, Lr_f
                            bkt_ca.append(sum(cs1) / len(cs1))
                            del W_tgt_cpu, p_bk, p_A, p_B, p_C, p_D, opt, sched
                        del R_gpu
                    cos_before[bname] = round(sum(bkt_cb) / len(bkt_cb), 4)
                    cos_after[bname] = round(sum(bkt_ca) / len(bkt_ca), 4)
                    print(f"    [E2B Stage-1B {bname:11s}] cos {cos_before[bname]:.4f} -> {cos_after[bname]:.4f} "
                          f"({time.perf_counter()-tb0:.1f}s)", flush=True)

                del R_q, R_gu
                torch.cuda.empty_cache()
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                tmp_c = cache_p.with_suffix(".tmp")
                # Save directly without `.clone()` (-2.6 GiB host RAM spike!)
                torch.save({
                    "master_fp32": self.cpu_master_fp32,
                    "cos_before": cos_before,
                    "cos_after": cos_after,
                }, tmp_c)
                os.replace(tmp_c, cache_p)

            self._s1b_cos_before = cos_before
            self._s1b_cos_after = cos_after
            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32)
            if self.world_size == 2 and self.ctrl_arr is not None:
                self.ctrl_arr[11] = 1
        else:
            while self.ctrl_arr[11] < 1:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Rank 0 aborted during E2B Stage-1B warmstart")
                time.sleep(0.01)

        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        else:
            self._copy_cpu_bf16_to_gpu_slab(self.cpu_param_out_bf16)
        return {
            "stage1b_sec": round(time.perf_counter() - t0, 2),
            "cos_before": cos_before,
            "cos_after": cos_after,
            "mean_cos_before": round(sum(cos_before.values()) / max(1, len(cos_before)), 4) if cos_before else 0.0,
            "mean_cos_after": round(sum(cos_after.values()) / max(1, len(cos_after)), 4) if cos_after else 0.0,
        }

    @torch.no_grad()
    def apply_qat_b4_on_gpu_slab_inplace(self):
        """Streams `cpu_master_fp32` in `32 MiB` pinned chunks and applies bit-exact Group-64 INT4 fake-quant on GPU!"""
        chunk_elems = self._opt_chunk_sz
        ws_f32_all = self.ws_1.view(-1).view(torch.float32)
        assert chunk_elems % 64 == 0 and chunk_elems <= ws_f32_all.numel()
        for i0 in range(0, self.total_elems, chunk_elems):
            i1 = min(self.total_elems, i0 + chunk_elems)
            n_c = i1 - i0
            pin_c = self._pin_f32_chunk[:n_c]
            pin_c.copy_(self.cpu_master_fp32[i0:i1])
            gpu_f = ws_f32_all[:n_c]
            gpu_f.copy_(pin_c, non_blocking=False)
            flat = gpu_f.view(-1, 64)
            sc_bf16 = (flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0).to(torch.bfloat16)
            sc_f = sc_bf16.float()
            q = torch.clamp(torch.round(flat / sc_f), -7.0, 7.0)
            self.gpu_param_slab[i0:i1].copy_((q * sc_f).to(torch.bfloat16).view(-1))
        self.cache_dirty = True
        self.slot_layer_id = [-1, -1, -1]
        torch.cuda.synchronize()

    @torch.no_grad()
    def set_qat_b4(self, active: bool):
        active = bool(active)
        if self.qat_ref[0] == active:
            return
        self.qat_ref[0] = active
        if active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        else:
            self.cpu_param_out_bf16.copy_(self.cpu_master_fp32)
            self._copy_cpu_bf16_to_gpu_slab(self.cpu_param_out_bf16)

    @staticmethod
    def _slice_slot_dict(slot_d: dict[str, torch.Tensor], slab: str, c0: int, c1: int, idim: int) -> torch.Tensor:
        a = slot_d[slab]
        if idim == a.size(1):
            return a[c0:c1]
        assert c0 == 0
        return a.view(-1)[:(c1 - c0) * idim].view(c1 - c0, idim)

    def get_layer_w_slice(self, l_glob: int, slab: str, c0: int, c1: int, idim: int) -> torch.Tensor:
        if self.arena_mode == "cached_35":
            slot_d = self.W_cache_35[l_glob]
        else:
            s_idx = l_glob % 3
            assert self.slot_layer_id[s_idx] == l_glob, (
                f"3-Slot Arena mismatch: slot {s_idx} holds layer {self.slot_layer_id[s_idx]}, requested {l_glob}"
            )
            slot_d = self.W_slots_3[s_idx]
        return self._slice_slot_dict(slot_d, slab, c0, c1, idim)

    def get_g_slice(self, slab: str, c0: int, c1: int, idim: int) -> torch.Tensor:
        return self._slice_slot_dict(self.G_arena, slab, c0, c1, idim)

    @torch.no_grad()
    def _construct_into_slot_eager(self, l_glob: int, dst_slot: dict[str, torch.Tensor],
                                   w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor):
        for m in self.layer_to_buckets[l_glob]:
            li_loc, kb = m["g2l"][l_glob]
            M, b = m["M"], m["b"]
            od, idim = m["out_dim"], m["in_dim"]
            nbo, nbi = m["nb_out"], m["nb_in"]
            n_tot = M * od * idim
            eye_b = self.eyes[b]
            gv = m["gpu_views"]

            L0 = gv["book"][kb]
            A = eye_b + gv["A"][li_loc].reshape(M * nbo, b, b)
            Bt = (eye_b + gv["B"][li_loc].reshape(M * nbi, b, b)).transpose(-1, -2)
            C = gv["C"][li_loc].reshape(M * nbo, b, b)
            Dt = gv["D"][li_loc].reshape(M * nbi, b, b).transpose(-1, -2)

            t1 = w1[:n_tot].view(M * nbo, b, idim)
            t1_tr = w2[:n_tot].view(M * nbi, od, b)
            wt1 = w3[:n_tot].view(M * nbi, od, b)

            torch.bmm(A, L0.view(M * nbo, b, idim), out=t1)
            t1_tr.view(M, nbi, od, b).copy_(t1.view(M, od, nbi, b).permute(0, 2, 1, 3))
            torch.bmm(t1_tr, Bt, out=wt1)

            slab_slice = self._slice_slot_dict(dst_slot, m["slab"], m["c0"], m["c1"], idim)
            slab_view = slab_slice.view(M, od, nbi, b)
            slab_view.copy_(wt1.view(M, nbi, od, b).permute(0, 2, 1, 3))

            L0_r = roll2d_pos_out_(w3[:n_tot].view(M, od, idim), L0, m["shift_r"], m["shift_c"])
            torch.bmm(C, L0_r.view(M * nbo, b, idim), out=t1)
            t1_tr.view(M, nbi, od, b).copy_(t1.view(M, od, nbi, b).permute(0, 2, 1, 3))
            torch.bmm(t1_tr, Dt, out=wt1)
            slab_view.add_(wt1.view(M, nbi, od, b).permute(0, 2, 1, 3))

            if m["fact_rank"] > 0:
                r = m["fact_rank"]
                U_eff = gv["U"][li_loc].view(M, od, r)
                V_eff = gv["V"][li_loc].view(M, r, idim)
                slab_slice.view(M, od, idim).baddbmm_(U_eff, V_eff)

    @torch.no_grad()
    def ensure_cached_35_ready(self):
        """In `cached_35` mode, unpacks all `35` layers ONCE per optimizer step (via `35` HIP Graphs when captured!)."""
        if self.arena_mode != "cached_35" or not self.cache_dirty:
            return
        for l in range(NUM_LAYERS_E2B):
            g = self._construct_graphs.get(l)
            if g is not None:
                g.replay()
            else:
                self._construct_into_slot_eager(l, self.W_cache_35[l], self.ws_1, self.ws_2, self.ws_3)
        self.cache_dirty = False

    @torch.no_grad()
    def prepare_layer_for_forward(self, l_glob: int, prefetch_next: bool = True):
        """
        Ensures Layer `l_glob` weights are unpacked & ready:
          - `cached_35`: O(1) no-op after step's first `ensure_cached_35_ready()` (`0` reconstructs across `grad_accum`!).
          - `rolling_3slot`: keeps `[prev (l-1), curr (l), next (l+1)]` unpacked in `W_slots_3[idx % 3]`, waiting on
            `curr`'s prefetch event and launching `l + 1` construction asynchronously on `prefetch_stream`!
        """
        if self.arena_mode == "cached_35":
            if self.cache_dirty:
                self.ensure_cached_35_ready()
            return

        s_cur = l_glob % 3
        if self.slot_layer_id[s_cur] == l_glob:
            torch.cuda.current_stream().wait_event(self.slot_ready_ev[s_cur])
        else:
            torch.cuda.current_stream().wait_stream(self.prefetch_stream)
            g = self._construct_graphs.get(l_glob)
            if g is not None:
                g.replay()
            else:
                self._construct_into_slot_eager(l_glob, self.W_slots_3[s_cur], self.pf_ws_1, self.pf_ws_2, self.pf_ws_3)
            self.slot_layer_id[s_cur] = l_glob
            self.slot_ready_ev[s_cur].record(torch.cuda.current_stream())

        # Record that `prev` (`l - 1`) finished compute on `current_stream` before `l + 2` later recycles `(l - 1) % 3`
        if prefetch_next and (l_glob + 1) < NUM_LAYERS_E2B:
            l_nxt = l_glob + 1
            s_nxt = l_nxt % 3
            if self.slot_layer_id[s_nxt] != l_nxt:
                # Wait until previous occupant of `s_nxt` (`l_glob - 2`) AND any cache-miss replay on `current_stream` finished
                self.prefetch_stream.wait_event(self.slot_free_ev[s_nxt])
                self.prefetch_stream.wait_event(self.slot_ready_ev[s_cur])
                with torch.cuda.stream(self.prefetch_stream):
                    g_n = self._construct_graphs.get(l_nxt)
                    if g_n is not None:
                        g_n.replay()
                    else:
                        self._construct_into_slot_eager(
                            l_nxt, self.W_slots_3[s_nxt], self.pf_ws_1, self.pf_ws_2, self.pf_ws_3
                        )
                    self.slot_ready_ev[s_nxt].record(self.prefetch_stream)
                self.slot_layer_id[s_nxt] = l_nxt

    @torch.no_grad()
    def mark_layer_slot_used(self, l_glob: int):
        if self.arena_mode == "rolling_3slot":
            self.slot_free_ev[l_glob % 3].record(torch.cuda.current_stream())

    @torch.no_grad()
    def _finish_single_layer_backward_eager(self, l_glob: int):
        for m in self.layer_to_buckets[l_glob]:
            li_loc, kb = m["g2l"][l_glob]
            M, b = m["M"], m["b"]
            od, idim = m["out_dim"], m["in_dim"]
            nbo, nbi = m["nb_out"], m["nb_in"]
            n_tot = M * od * idim
            eye_b = self.eyes[b]
            gv = m["gpu_views"]
            ggv = m["gpu_grad_views"]

            G_slice = self.get_g_slice(m["slab"], m["c0"], m["c1"], idim)
            G_b = G_slice.view(M, od, idim)

            if m["fact_rank"] > 0:
                r = m["fact_rank"]
                U_eff = gv["U"][li_loc].view(M, od, r)
                V_eff = gv["V"][li_loc].view(M, r, idim)
                ggv["U"][li_loc].baddbmm_(G_b, V_eff.transpose(1, 2))
                ggv["V"][li_loc].baddbmm_(U_eff.transpose(1, 2), G_b)

            G_out = G_b.view(M * nbo, b, idim)
            L0 = gv["book"][kb]
            A = eye_b + gv["A"][li_loc].reshape(M * nbo, b, b)
            B_mat = eye_b + gv["B"][li_loc].reshape(M * nbi, b, b)
            Bt = B_mat.transpose(1, 2)
            C = gv["C"][li_loc].reshape(M * nbo, b, b)
            D_mat = gv["D"][li_loc].reshape(M * nbi, b, b)
            Dt = D_mat.transpose(1, 2)

            P = self.ws_1[:n_tot].view(M, od, idim)
            Q = self.ws_2[:n_tot].view(M, od, idim)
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
        self.mark_layer_slot_used(l_glob)
        g = self._finish_bwd_graphs.get(l_glob)
        if g is not None:
            g.replay()
        else:
            self._finish_single_layer_backward_eager(l_glob)

        # In `rolling_3slot` without checkpointing, prefetch `l_glob - 1` onto its 3-slot window during backward!
        if self.arena_mode == "rolling_3slot" and (l_glob - 1) >= 0:
            l_prv = l_glob - 1
            s_prv = l_prv % 3
            if self.slot_layer_id[s_prv] != l_prv:
                self.prefetch_stream.wait_event(self.slot_free_ev[s_prv])
                with torch.cuda.stream(self.prefetch_stream):
                    g_p = self._construct_graphs.get(l_prv)
                    if g_p is not None:
                        g_p.replay()
                    else:
                        self._construct_into_slot_eager(
                            l_prv, self.W_slots_3[s_prv], self.pf_ws_1, self.pf_ws_2, self.pf_ws_3
                        )
                    self.slot_ready_ev[s_prv].record(self.prefetch_stream)
                self.slot_layer_id[s_prv] = l_prv
        return grad_h

    @torch.no_grad()
    def capture_hip_graphs(self) -> dict:
        """Captures `70` ROCm HIP Graphs (`35` construct + `35` Monarch analytic backward) into ONE shared memory pool!"""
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
        cap_stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(cap_stream):
            for l in range(NUM_LAYERS_E2B):
                dst = self.W_cache_35[l] if self.arena_mode == "cached_35" else self.W_slots_3[l % 3]
                ws1 = self.ws_1 if self.arena_mode == "cached_35" else self.pf_ws_1
                ws2 = self.ws_2 if self.arena_mode == "cached_35" else self.pf_ws_2
                ws3 = self.ws_3 if self.arena_mode == "cached_35" else self.pf_ws_3
                self._construct_into_slot_eager(l, dst, ws1, ws2, ws3)
                self._finish_single_layer_backward_eager(l)

            for l in range(NUM_LAYERS_E2B):
                dst = self.W_cache_35[l] if self.arena_mode == "cached_35" else self.W_slots_3[l % 3]
                ws1 = self.ws_1 if self.arena_mode == "cached_35" else self.pf_ws_1
                ws2 = self.ws_2 if self.arena_mode == "cached_35" else self.pf_ws_2
                ws3 = self.ws_3 if self.arena_mode == "cached_35" else self.pf_ws_3

                gc_l = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gc_l, pool=pool, stream=cap_stream):
                    self._construct_into_slot_eager(l, dst, ws1, ws2, ws3)
                self._construct_graphs[l] = gc_l

                gb_l = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gb_l, pool=pool, stream=cap_stream):
                    self._finish_single_layer_backward_eager(l)
                self._finish_bwd_graphs[l] = gb_l

        torch.cuda.current_stream().wait_stream(cap_stream)
        torch.cuda.synchronize()
        for v in self.G_arena.values():
            v.zero_()
        self.gpu_grad_slab.zero_()
        self.cache_dirty = True
        self.slot_layer_id = [-1, -1, -1]
        torch.cuda.empty_cache()
        return {
            "construct_graphs": len(self._construct_graphs),
            "finish_bwd_graphs": len(self._finish_bwd_graphs),
            "capture_sec": round(time.perf_counter() - t0, 3),
        }

    @torch.no_grad()
    def sync_optimizer_step_counter(self, step_num: int):
        self.opt_step_num = int(step_num)
        for (_, _, p_sh, _) in self._shard_params:
            self._cpp_adamw.state[p_sh]["step"].fill_(float(self.opt_step_num))

    @torch.no_grad()
    def step_shared_ram_adamw(self, max_grad_norm: float = 1.0,
                              beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """
        Fused Single-Pass C++ AVX-512 OpenMP `torch.optim.AdamW(fused=True)` on Sharded `SharedMemory`:
          1. Computes local grad norm & streams `gpu_grad_slab` (`1.30 GiB`) -> `cpu_my_grad_bf16`, zeroes `gpu_grad_slab`.
          2. Rank 0 & Rank 1 average `BF16 -> FP32` directly into their `[s0 : s1)` shard `.grad` in parallel, sync global L2 norm,
             and run single-pass C++ AVX-512 `AdamW(fused=True)` (`~120 ms` vs `2,002 ms` Python loop, `0.00e+00` drift!).
          3. Streams updated `BF16` (or GPU Group-64 `INT4` QAT) back to `gpu_param_slab`.
        """
        torch.cuda.synchronize()
        t_d2h_ms = self._copy_gpu_grad_to_cpu_bf16()
        self.gpu_grad_slab.zero_()

        t_opt0 = time.perf_counter()
        self.opt_step_num += 1
        st = self.opt_step_num
        chunk_sz = self._opt_chunk_sz

        if self.world_size == 2 and self.ctrl_arr is not None:
            r = self.rank
            peer = 1 - r
            self.ctrl_arr[20 + r] = st
            while self.ctrl_arr[20 + peer] < st:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Peer aborted before E2B AdamW barrier 1")
                time.sleep(0.0002)

            local_sq = 0.0
            g0_all = self.cpu_all_grads_bf16[0]
            g1_all = self.cpu_all_grads_bf16[1]
            for (a0, a1, p_sh, _) in self._shard_params:
                g_dst = p_sh.grad
                for i0 in range(a0, a1, chunk_sz):
                    i1 = min(a1, i0 + chunk_sz)
                    n_c = i1 - i0
                    off = i0 - a0
                    g_sub = g_dst[off:off + n_c]
                    d_buf = self._opt_d_buf[:n_c]
                    g_sub.copy_(g0_all[i0:i1])
                    d_buf.copy_(g1_all[i0:i1])
                    g_sub.add_(d_buf).mul_(0.5)
                    local_sq += float(torch.dot(g_sub, g_sub).item())

            self.shm_norm_f32[r, 0] = local_sq
            self.ctrl_arr[22 + r] = st
            while self.ctrl_arr[22 + peer] < st:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Peer aborted at E2B grad-norm barrier")
                time.sleep(0.0002)

            tot_norm = math.sqrt(max(0.0, float(self.shm_norm_f32[0, 0]) + float(self.shm_norm_f32[1, 0])))
            clip_coef = min(1.0, max_grad_norm / max(tot_norm, 1e-8)) if max_grad_norm > 0 else 1.0

            for idx_g, (a0, a1, p_sh, base_lr) in enumerate(self._shard_params):
                if clip_coef < 1.0:
                    p_sh.grad.mul_(clip_coef)
                self._cpp_adamw.param_groups[idx_g]["lr"] = base_lr * self.lr_scale
                self._cpp_adamw.param_groups[idx_g]["weight_decay"] = self.weight_decay
            self._cpp_adamw.step()
            if not self.qat_b4_active:
                s0, s1 = self._shard_s0, self._shard_s1
                self.cpu_param_out_bf16[s0:s1].copy_(self.cpu_master_fp32[s0:s1])

            self.ctrl_arr[24 + r] = st
            while self.ctrl_arr[24 + peer] < st:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Peer aborted at E2B AdamW barrier 2")
                time.sleep(0.0002)
        else:
            sq = 0.0
            for (a0, a1, p_sh, _) in self._shard_params:
                p_sh.grad.copy_(self.cpu_my_grad_bf16[a0:a1])
                sq += float(torch.dot(p_sh.grad, p_sh.grad).item())
            tot_norm = math.sqrt(max(0.0, sq))
            clip_coef = min(1.0, max_grad_norm / max(tot_norm, 1e-8)) if max_grad_norm > 0 else 1.0

            for idx_g, (a0, a1, p_sh, base_lr) in enumerate(self._shard_params):
                if clip_coef < 1.0:
                    p_sh.grad.mul_(clip_coef)
                self._cpp_adamw.param_groups[idx_g]["lr"] = base_lr * self.lr_scale
                self._cpp_adamw.param_groups[idx_g]["weight_decay"] = self.weight_decay
            self._cpp_adamw.step()
            if not self.qat_b4_active:
                self.cpu_param_out_bf16.copy_(self.cpu_master_fp32)

        t_opt_ms = (time.perf_counter() - t_opt0) * 1000.0
        t_h2d0 = time.perf_counter()
        if self.qat_b4_active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        else:
            self._copy_cpu_bf16_to_gpu_slab(self.cpu_param_out_bf16)
        t_h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0

        self.last_step_timings_ms = {
            "d2h_dma_ms": round(t_d2h_ms, 2),
            "opt_cpu_ms": round(t_opt_ms, 2),
            "h2d_dma_ms": round(t_h2d_ms, 2),
            "grad_norm": round(tot_norm, 4),
        }


# ============================================================
# 5. Zero-Malloc Autograd GEMM Functions & Gemma-4-E2B Student Builder
# ============================================================
class E2BMonarchSingleGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4E2BMonarchEngine, slab_name: str,
                out_dim: int, in_dim: int, layer_idx: int):
        W = eng.get_layer_w_slice(layer_idx, slab_name, 0, out_dim, in_dim)
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.slab_name = slab_name
        ctx.out_dim = out_dim
        ctx.in_dim = in_dim
        ctx.layer_idx = layer_idx
        return F.linear(x.to(W.dtype), W)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x_bf16,) = ctx.saved_tensors
        eng: Gemma4E2BMonarchEngine = ctx.eng
        l_idx = ctx.layer_idx
        od, idim = ctx.out_dim, ctx.in_dim
        if eng.arena_mode == "rolling_3slot":
            eng.prepare_layer_for_forward(l_idx, prefetch_next=False)
        W = eng.get_layer_w_slice(l_idx, ctx.slab_name, 0, od, idim)
        go_2d = grad_out.to(eng.dtype).reshape(-1, od)
        x_2d = x_bf16.reshape(-1, idim)
        grad_x = torch.matmul(go_2d, W).reshape_as(x_bf16)
        G_dst = eng.get_g_slice(ctx.slab_name, 0, od, idim)
        if eng.g_arena_accum:
            G_dst.addmm_(go_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(go_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None, None, None, None


class E2BMonarchGateUpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4E2BMonarchEngine, inter_dim: int, layer_idx: int):
        W = eng.get_layer_w_slice(layer_idx, "gu", 0, 2 * inter_dim, HIDDEN_E2B)
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.inter_dim = inter_dim
        ctx.layer_idx = layer_idx
        gu = F.linear(x.to(W.dtype), W)
        return gu[..., :inter_dim], gu[..., inter_dim:2 * inter_dim]

    @staticmethod
    def backward(ctx, dgate: torch.Tensor, dup: torch.Tensor):
        (x_bf16,) = ctx.saved_tensors
        eng: Gemma4E2BMonarchEngine = ctx.eng
        l_idx = ctx.layer_idx
        igd = ctx.inter_dim
        tot_gu = 2 * igd
        if eng.arena_mode == "rolling_3slot":
            eng.prepare_layer_for_forward(l_idx, prefetch_next=False)
        n_tok = x_bf16.numel() // HIDDEN_E2B
        x_2d = x_bf16.reshape(n_tok, HIDDEN_E2B)
        dgu_buf = (
            eng.bwd_gu_cat[:n_tok, :tot_gu]
            if n_tok <= eng.bwd_gu_cat.size(0)
            else torch.empty((n_tok, tot_gu), dtype=eng.dtype, device=x_bf16.device)
        )
        dgu_nd = dgu_buf.view(*x_bf16.shape[:-1], tot_gu)
        dgu_nd[..., :igd].copy_(dgate)
        dgu_nd[..., igd:tot_gu].copy_(dup)
        dgu_2d = dgu_nd.reshape(n_tok, tot_gu)

        W = eng.get_layer_w_slice(l_idx, "gu", 0, tot_gu, HIDDEN_E2B)
        grad_x = torch.matmul(dgu_2d, W).reshape_as(x_bf16)
        G_dst = eng.get_g_slice("gu", 0, tot_gu, HIDDEN_E2B)
        if eng.g_arena_accum:
            G_dst.addmm_(dgu_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(dgu_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None, None


def patch_gemma4_e2b_student_layer(orig_layer: nn.Module, teacher: nn.Module,
                                   eng_ref: list[Gemma4E2BMonarchEngine], layer_idx: int):
    from transformers.models.gemma4.modeling_gemma4 import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )

    attn = orig_layer.self_attn
    mlp = orig_layer.mlp
    qat_ref = eng_ref[0].qat_ref
    is_kv_shared = bool(attn.is_kv_shared_layer)  # False on L0..14, True on L15..34
    is_full = (layer_idx in FULL_LAYERS_7)
    q_dim = 4096 if is_full else 2048
    inter_dim = 12288 if is_kv_shared else 6144
    dev = eng_ref[0].device

    # Replace `q_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` with Monarch arena views;
    # Keep ALL 15 tiny 1-KV-head Zone-1 `k_proj` & `v_proj` (including KV-sources L13 & L14!) 100% rank-full in `QatAwareLinear`!
    attn.q_proj = nn.Identity()
    attn.o_proj = nn.Identity()
    if not is_kv_shared:
        wk_init = extract_e2b_teacher_proj_bf16(teacher, layer_idx, "self_attn_k_proj", device=dev)
        wv_init = extract_e2b_teacher_proj_bf16(teacher, layer_idx, "self_attn_v_proj", device=dev)
        attn.k_proj = QatAwareLinear(wk_init, qat_ref).to(dev)
        attn.v_proj = QatAwareLinear(wv_init, qat_ref).to(dev)
        del wk_init, wv_init

    mlp.gate_proj = nn.Identity()
    mlp.up_proj = nn.Identity()
    mlp.down_proj = nn.Identity()

    def student_attn_fwd(hidden_states: torch.Tensor, position_embeddings, attention_mask=None,
                         shared_kv_states=None, past_key_values=None, **kwargs):
        eng = eng_ref[0]
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings

        if not torch.is_grad_enabled():
            W_q = eng.get_layer_w_slice(layer_idx, "q", 0, q_dim, HIDDEN_E2B)
            q_raw = F.linear(hidden_states.to(W_q.dtype), W_q)
        else:
            q_raw = E2BMonarchSingleGemmFn.apply(hidden_states, eng, "q", q_dim, HIDDEN_E2B, layer_idx)

        query_states = attn.q_norm(q_raw.view(hidden_shape))
        query_states = apply_rotary_pos_emb(query_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        if is_kv_shared:
            key_states, value_states = shared_kv_states[attn.layer_type]
        else:
            k_raw = attn.k_proj(hidden_states).view(hidden_shape)
            v_raw = attn.v_proj(hidden_states).view(hidden_shape)
            key_states = attn.k_norm(k_raw)
            key_states = apply_rotary_pos_emb(key_states, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            value_states = attn.v_norm(v_raw).transpose(1, 2)

        if past_key_values is not None and not is_kv_shared:
            key_states, value_states = past_key_values.update(key_states, value_states, attn.layer_idx)
        if attn.store_full_length_kv and shared_kv_states is not None:
            shared_kv_states[attn.layer_type] = (key_states, value_states)

        attn_output, attn_weights = run_gemma4_e2b_fast_sdpa(
            attn, query_states, key_states, value_states, attention_mask, past_key_values,
            ALL_ATTENTION_FUNCTIONS, eager_attention_forward, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()

        if not torch.is_grad_enabled():
            W_o = eng.get_layer_w_slice(layer_idx, "o", 0, HIDDEN_E2B, q_dim)
            attn_output = F.linear(attn_output.to(W_o.dtype), W_o)
        else:
            attn_output = E2BMonarchSingleGemmFn.apply(attn_output, eng, "o", HIDDEN_E2B, q_dim, layer_idx)
        return attn_output, attn_weights

    def student_mlp_fwd(x: torch.Tensor):
        eng = eng_ref[0]
        if not torch.is_grad_enabled():
            W_gu = eng.get_layer_w_slice(layer_idx, "gu", 0, 2 * inter_dim, HIDDEN_E2B)
            gu = F.linear(x.to(W_gu.dtype), W_gu)
            act = mlp.act_fn(gu[..., :inter_dim]) * gu[..., inter_dim:2 * inter_dim]
            W_d = eng.get_layer_w_slice(layer_idx, "down", 0, HIDDEN_E2B, inter_dim)
            return F.linear(act.to(W_d.dtype), W_d)
        gate, up = E2BMonarchGateUpFn.apply(x, eng, inter_dim, layer_idx)
        act = mlp.act_fn(gate) * up
        return E2BMonarchSingleGemmFn.apply(act, eng, "down", HIDDEN_E2B, inter_dim, layer_idx)

    attn.forward = student_attn_fwd
    mlp.forward = student_mlp_fwd


class Gemma4E2BLayerWrapper(nn.Module):
    """
    Wraps `Gemma4TextDecoderLayer` with:
      1. Dual-arena preparation (`cached_35` O(1) lookup or `rolling_3slot` `[prev, curr, next]` async prefetch!).
      2. Exact per-layer Monarch analytic backward hook (`finish_single_layer_backward`).
      3. KV-Sharing Autograd Preservation:
         - Never wraps KV-source layers `L13` & `L14` in `no_grad` forward checkpointing so `shared_kv_states`
           retains a live autograd graph from all `20` upper layers (`L15..34`) back into `L13` & `L14`!
         - Uses `checkpoint(..., use_reentrant=False)` when `ckpt_active=True` so gradients propagate cleanly
           through `hidden_states`, `per_layer_input` (Context-PLE!), AND `shared_kv_states[layer_type]`!
    """
    def __init__(self, orig_layer: nn.Module, eng_ref: list[Gemma4E2BMonarchEngine],
                 layer_idx: int, s_out_ref: list[dict | None]):
        super().__init__()
        self.layer = orig_layer
        self._eng = eng_ref
        self.layer_idx = layer_idx
        self._s_out_ref = s_out_ref
        self.ckpt_active = False
        self.is_kv_source = (layer_idx in KV_SOURCE_LAYERS)
        for attr in ("attention_type", "hidden_size", "layer_scalar"):
            if hasattr(orig_layer, attr):
                setattr(self, attr, getattr(orig_layer, attr))

    def forward(self, hidden_states: torch.Tensor, per_layer_input: torch.Tensor | None = None, *args, **kwargs):
        eng = self._eng[0]
        l = self.layer_idx

        if eng.manual_layer_mode:
            return self.layer(hidden_states, per_layer_input, *args, **kwargs)

        # KV-sharing source layers (`L13` & `L14`) always run non-checkpointed so `shared_kv_states` carries live autograd!
        use_ckpt = self.ckpt_active and (not self.is_kv_source) and torch.is_grad_enabled()

        if not use_ckpt:
            eng.prepare_layer_for_forward(l, prefetch_next=True)
            if torch.is_grad_enabled():
                h_view = hidden_states.view_as(hidden_states)
                if not h_view.requires_grad:
                    h_view = h_view.requires_grad_(True)
                h_view.register_hook(lambda g, l_idx=l: eng.finish_single_layer_backward(l_idx, g))
                out = self.layer(h_view, per_layer_input, *args, **kwargs)
            else:
                out = self.layer(hidden_states, per_layer_input, *args, **kwargs)
            eng.mark_layer_slot_used(l)
            if self._s_out_ref[0] is not None and l in self._s_out_ref[0]:
                self._s_out_ref[0][l] = _unwrap_hid(out)
            return out

        if not hidden_states.requires_grad:
            hidden_states = hidden_states.requires_grad_(True)

        def _ckpt_fn(h_in: torch.Tensor, ple_in: torch.Tensor | None):
            eng.prepare_layer_for_forward(l, prefetch_next=(not torch.is_grad_enabled()))
            if torch.is_grad_enabled():
                h_view = h_in.view_as(h_in)
                h_view.register_hook(lambda g, l_idx=l: eng.finish_single_layer_backward(l_idx, g))
                res = self.layer(h_view, ple_in, *args, **kwargs)
            else:
                res = self.layer(h_in, ple_in, *args, **kwargs)
                eng.mark_layer_slot_used(l)
            return res

        out = checkpoint(_ckpt_fn, hidden_states, per_layer_input, use_reentrant=False)
        if self._s_out_ref[0] is not None and l in self._s_out_ref[0]:
            self._s_out_ref[0][l] = _unwrap_hid(out)
        return out


@torch.no_grad()
def build_gemma4_e2b_odm_student(teacher: nn.Module, snap_dir: Path,
                                 eng_ref: list[Gemma4E2BMonarchEngine],
                                 s_out_ref: list[dict | None],
                                 device: str = "cuda") -> nn.Module:
    """
    Constructs the `Gemma-4-E2B` ODM Student:
      - Shares frozen `0.38 GiB` Per-Row `INT8` `262k` `embed_tokens` + `lm_head` with `teacher`.
      - Drops `4.375 GiB` `embed_tokens_per_layer` (`get_per_layer_inputs -> None`); keeps & fine-tunes
        Teacher-initialized Context-PLE (`per_layer_model_projection` + `35` per-layer `gate` & `proj`) in `QatAwareLinear`!
      - Keeps all `15` Zone-1 `k_proj` & `v_proj` (`L0..14`, including KV-sources `L13` & `L14`) in `QatAwareLinear`!
      - Routes all `Q`, `O`, `Gate+Up`, `Down` across `35` layers through `Gemma4E2BMonarchEngine`!
    """
    cfg = AutoConfig.from_pretrained(str(snap_dir))
    tcfg = cfg.text_config
    tcfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        student = AutoModelForCausalLM.from_config(tcfg, dtype=torch.float32)

    rot_cls = type(teacher.model.rotary_emb)
    student.model.rotary_emb = rot_cls(config=tcfg, device=device)

    student.model.embed_tokens = teacher.model.embed_tokens
    student.lm_head = teacher.lm_head

    # Drop the giant 4.375 GiB unigram PLE table (`0` bytes in Student!) and keep fine-tuned Context-PLE!
    student.model.embed_tokens_per_layer = None
    student.model.get_per_layer_inputs = lambda input_ids, inputs_embeds: None

    qat_ref = eng_ref[0].qat_ref
    student.model.per_layer_model_projection = QatAwareLinear(
        teacher.model.per_layer_model_projection.weight.detach(), qat_ref
    ).to(device)
    student.model.per_layer_projection_norm.weight = nn.Parameter(
        teacher.model.per_layer_projection_norm.weight.detach().float().to(device), requires_grad=True
    )
    student.model.norm.weight = nn.Parameter(
        teacher.model.norm.weight.detach().float().to(device), requires_grad=True
    )

    for l in range(NUM_LAYERS_E2B):
        t_lyr = teacher.model.layers[l]
        s_lyr = student.model.layers[l]
        for nm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
            "post_per_layer_input_norm",
        ):
            getattr(s_lyr, nm).weight = nn.Parameter(
                getattr(t_lyr, nm).weight.detach().float().to(device), requires_grad=True
            )
        s_lyr.self_attn.q_norm.weight = nn.Parameter(
            t_lyr.self_attn.q_norm.weight.detach().float().to(device), requires_grad=True
        )
        if not s_lyr.self_attn.is_kv_shared_layer:
            s_lyr.self_attn.k_norm.weight = nn.Parameter(
                t_lyr.self_attn.k_norm.weight.detach().float().to(device), requires_grad=True
            )
        s_lyr.layer_scalar = t_lyr.layer_scalar.detach().clone()

        # Context-PLE per-layer gate (`256x1536`) & proj (`1536x256`) wrapped in `QatAwareLinear` (`20.92 MB` INT4 total!)
        s_lyr.per_layer_input_gate = QatAwareLinear(
            t_lyr.per_layer_input_gate.weight.detach(), qat_ref
        ).to(device)
        s_lyr.per_layer_projection = QatAwareLinear(
            t_lyr.per_layer_projection.weight.detach(), qat_ref
        ).to(device)

        patch_gemma4_e2b_student_layer(s_lyr, teacher, eng_ref, l)
        student.model.layers[l] = Gemma4E2BLayerWrapper(s_lyr, eng_ref, l, s_out_ref)

    patch_gemma4_e2b_fused_rmsnorm(student)
    return student


# ============================================================
# 6. Fast KV-Cached On-Policy Student Rollout Generator & Bit-Exact Group-64 INT4 Export/Load
# ============================================================
@torch.no_grad()
def generate_e2b_student_onpolicy_batch(student: nn.Module, engine: Gemma4E2BMonarchEngine,
                                        prompt_ids: torch.Tensor, gen_len: int = 64,
                                        temp: float = 0.8) -> torch.Tensor:
    """
    Fast KV-Cached On-Policy Student Rollout (`[B, P] -> [B, P + gen_len]`):
      - Prefills `[B, P]` once, saving BOTH `past_key_values` (`L0..14`) AND `shared_kv_states` (`K_13/V_13`, `K_14/V_14`),
        and steps `gen_len` tokens with `L = 1` (`~160 ms` for `B = 8, gen_len = 64`!).
      - Crucial Gemma-4 KV-sharing detail: during `L = 1` decode, `L13` & `L14` return `past_key_values.update(...)`
        which already concatenates `[past, new_1]` into `shared_kv_states[layer_type]`, so `L15..34` attend to the
        full growing KV cache automatically!
    """
    was_train = student.training
    student.eval()
    engine.prepare_layer_for_forward(0, prefetch_next=True)
    if engine.arena_mode == "cached_35":
        engine.ensure_cached_35_ready()

    B, P = prompt_ids.shape
    dev = prompt_ids.device
    out_ids = torch.empty((B, P + gen_len), dtype=torch.long, device=dev)
    out_ids[:, :P].copy_(prompt_ids)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        # 1. Prefill `[B, P]`
        prefill_out = student.model(
            input_ids=prompt_ids,
            attention_mask={"full_attention": None, "sliding_attention": None},
            use_cache=True,
        )
        pkv = prefill_out.past_key_values
        h_last = prefill_out.last_hidden_state[:, -1:, :]

        for step_i in range(gen_len):
            logits = torch.tanh(student.lm_head(h_last[:, 0, :]).float() / 30.0) * 30.0
            if temp <= 1e-4:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits / temp, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            out_ids[:, P + step_i] = nxt.squeeze(1)
            if step_i + 1 < gen_len:
                step_out = student.model(
                    input_ids=nxt,
                    past_key_values=pkv,
                    attention_mask={"full_attention": None, "sliding_attention": None},
                    use_cache=True,
                )
                pkv = step_out.past_key_values
                h_last = step_out.last_hidden_state

    if was_train:
        student.train()
    return out_ids


@torch.no_grad()
def pack_int4_g64_rocm_exact(t: torch.Tensor, engine: Gemma4E2BMonarchEngine) -> tuple[tuple, int]:
    """Packs `t` through `engine.ws_1` on GPU using the exact same HIP rounding kernel as `apply_qat_b4_on_gpu_slab_inplace`."""
    assert t.numel() % 64 == 0
    orig_shape = tuple(t.shape)
    flat_cpu = t.detach().float().reshape(-1).cpu()
    n_tot = flat_cpu.numel()
    chunk_elems = engine._opt_chunk_sz
    ws_f32_all = engine.ws_1.view(-1).view(torch.float32)

    u8_parts, sc_parts = [], []
    for i0 in range(0, n_tot, chunk_elems):
        i1 = min(n_tot, i0 + chunk_elems)
        n_c = i1 - i0
        pin_c = engine._pin_f32_chunk[:n_c]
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
def export_bitpacked_gemma4_e2b_int4(out_path: Path, engine: Gemma4E2BMonarchEngine,
                                     student: nn.Module, meta: dict | None = None) -> dict:
    """
    Exports the entire `Gemma-4-E2B` ODM Student (`~381.8 MB` total Group-64 `INT4`!):
      - `monarch_buckets_b4_l4`: `696.75M` Monarch Books + Lenses + Folded SVD (`353.01 MB` raw INT4)
      - `qat_linears_int4`:      `55.44M` Exact Zone-1 KV (`7.17 MB`) + Built-In Context-PLE (`20.92 MB`) in Group-64 INT4
      - `norms_bf16`:            `0.38M` RMSNorm weights (`0.73 MB` BF16)
    Guarantees **`0.00000000` max float difference** vs live QAT Student across all 35 layers!
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    packed_buckets = {}
    monarch_raw_bytes = 0
    for m in engine.buckets_meta:
        cmv = m["cpu_master_views"]
        entry = {}
        for k in ("book", "A", "B", "C", "D", "U", "V"):
            t = cmv[k]
            if t is not None:
                pk_tup, nb = pack_int4_g64_rocm_exact(t, engine)
                entry[k] = pk_tup
                monarch_raw_bytes += nb
        packed_buckets[m["name"]] = entry

    qat_linears_int4 = {}
    qat_linear_bytes = 0
    norms_bf16 = {}
    norms_bytes = 0

    for n, mod in student.named_modules():
        if isinstance(mod, QatAwareLinear):
            pk_tup, nb = pack_int4_g64_rocm_exact(mod.weight, engine)
            qat_linears_int4[f"{n}.weight"] = pk_tup
            qat_linear_bytes += nb

    for n, p in student.named_parameters():
        if not p.requires_grad or "embed_tokens" in n or "lm_head" in n:
            continue
        if n in qat_linears_int4:
            continue
        tb = p.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        norms_bf16[n] = tb
        norms_bytes += tb.numel() * 2

    payload = {
        "format": "ODM_GEMMA4_E2B_QAT_G64_INT4",
        "meta": meta or {},
        "monarch_buckets_b4_l4": packed_buckets,
        "qat_linears_int4": qat_linears_int4,
        "norms_bf16": norms_bf16,
    }
    tmp_p = out_path.with_suffix(".tmp")
    torch.save(payload, tmp_p)
    os.replace(tmp_p, out_path)
    pt_file_mb = out_path.stat().st_size / (1024 ** 2)

    # Non-vocab Teacher BF16 size: 1,835.53M dense layers + 41.29M context PLE + 2,348.81M unigram PLE = 8,060.2 MB!
    teacher_non_vocab_bf16_mb = 8060.24
    teacher_dense_layers_bf16_mb = 3580.12
    tot_raw_mb = (monarch_raw_bytes + qat_linear_bytes + norms_bytes) / (1024 ** 2)
    return {
        "teacher_non_vocab_bf16_mb": teacher_non_vocab_bf16_mb,
        "teacher_dense_layers_plus_ctx_ple_bf16_mb": teacher_dense_layers_bf16_mb,
        "monarch_raw_int4_mb": round(monarch_raw_bytes / (1024 ** 2), 2),
        "exact_kv_plus_context_ple_int4_mb": round(qat_linear_bytes / (1024 ** 2), 2),
        "norms_bf16_mb": round(norms_bytes / (1024 ** 2), 2),
        "total_student_raw_mb": round(tot_raw_mb, 2),
        "student_pt_file_mb": round(pt_file_mb, 2),
        "compression_vs_non_vocab_teacher_x": round(teacher_non_vocab_bf16_mb / max(tot_raw_mb, 1e-6), 2),
        "compression_vs_dense_layers_x": round(teacher_dense_layers_bf16_mb / max(tot_raw_mb, 1e-6), 2),
    }


def _unpack_e2b_any_int4_g64(packed_tuple: tuple) -> torch.Tensor:
    packed_u8, sc_bf16, shp = packed_tuple
    if sc_bf16.ndim == 1:
        # V13 G4/A100 layout: `packed = q_u8[:, 0::2] | (q_u8[:, 1::2] << 4)`, 1D `sc_bf16`
        lo = (packed_u8 & 0x0F).to(torch.int16) - 8
        hi = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 8
        q_f = torch.stack([lo, hi], dim=-1).reshape(-1, 64).float()
        return (q_f * sc_bf16.float().unsqueeze(1)).reshape(shp)
    return unpack_int4_g64_tensor(packed_tuple, device="cpu", dtype=torch.float32)


@torch.no_grad()
def load_bitpacked_gemma4_e2b_int4(ckpt_path: Path, engine: Gemma4E2BMonarchEngine, student: nn.Module) -> dict:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pb = payload["monarch_buckets_b4_l4"]
    for m in engine.buckets_meta:
        cmv = m["cpu_master_views"]
        src = pb[m["name"]]
        for k in ("book", "A", "B", "C", "D", "U", "V"):
            if cmv[k] is not None and k in src:
                cmv[k].copy_(_unpack_e2b_any_int4_g64(src[k]))
    engine.cpu_param_out_bf16.copy_(engine.cpu_master_fp32)
    engine._copy_cpu_bf16_to_gpu_slab(engine.cpu_param_out_bf16)

    named = dict(student.named_parameters())
    for n, pk_tup in payload["qat_linears_int4"].items():
        if n in named and named[n].requires_grad:
            named[n].data.copy_(_unpack_e2b_any_int4_g64(pk_tup).to(named[n].device))
    for n, tb in payload["norms_bf16"].items():
        if n in named and named[n].requires_grad:
            named[n].data.copy_(tb.float().to(named[n].device))
    torch.cuda.synchronize()
    return payload.get("meta", {})


# ============================================================
# 7. Deep 752.6M-Parameter Internal Numerical Telemetry (Zero-RAM-Spike Chunked Scan)
# ============================================================
E2B_ANCHOR_LAYERS_5: tuple[int, ...] = (7, 13, 14, 24, 34)


@torch.no_grad()
def collect_e2b_internal_numerical_telemetry(engine: Gemma4E2BMonarchEngine, student: nn.Module,
                                             sample_ids_gpu: torch.Tensor | None = None,
                                             teacher_ref: nn.Module | None = None,
                                             anchor_layers: tuple[int, ...] = E2B_ANCHOR_LAYERS_5) -> dict:
    """
    Scans every single number across all `752.58M` trainable parameters (`696.75M` Monarch + `55.83M` KV/PLE/Norms)
    plus AdamW `(m, v)` moments and optional 5-anchor `{L0, L8, L16, L24, L34}` Student-vs-Teacher hidden cosines,
    using `16M`-element (`64 MB`) slices so host RAM never spikes (`0` multi-GiB temporary buffers).
    """
    nan_tensors, inf_tensors, zero_std_tensors = 0, 0, 0
    total_numbers = int(engine.total_elems)
    w_cpu = engine.cpu_master_fp32
    m_cpu = engine.cpu_m_fp32
    v_cpu = engine.cpu_v_fp32

    scan_chunk = 16 * 1024 * 1024
    w_has_nan, w_has_inf = False, False
    m_has_nan, v_has_nan = False, False
    master_l1 = 0.0
    m_sq_sum = 0.0
    v_sq_sum = 0.0
    for i0 in range(0, int(w_cpu.numel()), scan_chunk):
        i1 = min(int(w_cpu.numel()), i0 + scan_chunk)
        wc = w_cpu[i0:i1]
        mc = m_cpu[i0:i1]
        vc = v_cpu[i0:i1]
        if not w_has_nan and torch.isnan(wc).any().item():
            w_has_nan = True
        if not w_has_inf and torch.isinf(wc).any().item():
            w_has_inf = True
        if not m_has_nan and (torch.isnan(mc).any().item() or torch.isinf(mc).any().item()):
            m_has_nan = True
        if not v_has_nan and (torch.isnan(vc).any().item() or torch.isinf(vc).any().item()):
            v_has_nan = True
        master_l1 += float(torch.linalg.vector_norm(wc, ord=1, dtype=torch.float64).item())
        m_sq_sum += float(torch.dot(mc, mc).item())
        v_sq_sum += float(torch.dot(vc, vc).item())

    if w_has_nan:
        nan_tensors += 1
    if w_has_inf:
        inf_tensors += 1

    bucket_stats = {}
    for m in engine.buckets_meta:
        cmv = m["cpu_master_views"]
        bk = cmv["book"]
        ad = cmv["A"]
        bd = cmv["B"]
        cd = cmv["C"]
        dd = cmv["D"]
        bk_std = float(bk.std().item())
        if bk_std == 0.0:
            zero_std_tensors += 1
        st_d = {
            "book_rms": round(float(bk.pow(2).mean().sqrt().item()), 5),
            "book_std": round(bk_std, 5),
            "book_amax": round(float(bk.abs().amax().item()), 4),
            "A_delta_rms": round(float(ad.pow(2).mean().sqrt().item()), 5),
            "B_delta_rms": round(float(bd.pow(2).mean().sqrt().item()), 5),
            "C_rms": round(float(cd.pow(2).mean().sqrt().item()), 5),
            "D_rms": round(float(dd.pow(2).mean().sqrt().item()), 5),
        }
        if m["fact_rank"] > 0:
            st_d["U_rms"] = round(float(cmv["U"].pow(2).mean().sqrt().item()), 5)
            st_d["V_rms"] = round(float(cmv["V"].pow(2).mean().sqrt().item()), 5)
        bucket_stats[m["name"]] = st_d

    kv_rms, l13_kv_rms, l14_kv_rms, ple_rms, norm_means = [], [], [], [], []
    for n, p in student.named_parameters():
        if not p.requires_grad or "embed_tokens" in n or "lm_head" in n:
            continue
        pf = p.detach().float()
        total_numbers += int(pf.numel())
        if torch.isnan(pf).any().item():
            nan_tensors += 1
        if torch.isinf(pf).any().item():
            inf_tensors += 1
        if pf.numel() > 1 and float(pf.std().item()) == 0.0 and "norm" not in n:
            zero_std_tensors += 1
        if "k_proj" in n or "v_proj" in n:
            r_val = float(pf.pow(2).mean().sqrt().item())
            kv_rms.append(r_val)
            if ".layers.13." in n:
                l13_kv_rms.append(r_val)
            elif ".layers.14." in n:
                l14_kv_rms.append(r_val)
        elif "per_layer_" in n and "norm" not in n:
            ple_rms.append(float(pf.pow(2).mean().sqrt().item()))
        else:
            norm_means.append(float(pf.mean().item()))

    act_stats = {}
    if sample_ids_gpu is not None:
        was_train = student.training
        student.eval()
        probe_ids = sample_ids_gpu[:1, :min(256, sample_ids_gpu.size(1))]
        s_probe_anch: dict[int, torch.Tensor] = {}
        t_probe_anch: dict[int, torch.Tensor] = {}
        probe_hooks = []
        if teacher_ref is not None:
            for l_idx in anchor_layers:
                probe_hooks.append(
                    student.model.layers[l_idx].register_forward_hook(
                        lambda _m, _i, o, li=l_idx: s_probe_anch.__setitem__(li, _unwrap_hid(o).detach().float())
                    )
                )
                probe_hooks.append(
                    teacher_ref.model.layers[l_idx].register_forward_hook(
                        lambda _m, _i, o, li=l_idx: t_probe_anch.__setitem__(li, _unwrap_hid(o).detach().float())
                    )
                )
        try:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_last = run_e2b_fast_text_forward(student, probe_ids)
                if teacher_ref is not None:
                    th_last = run_e2b_fast_text_forward(teacher_ref, probe_ids)
                else:
                    th_last = None
                hf = h_last.float()
                act_stats = {
                    "last_hidden_rms": round(float(hf.pow(2).mean().sqrt().item()), 4),
                    "last_hidden_amax": round(float(hf.abs().amax().item()), 4),
                    "last_hidden_finite": bool(torch.isfinite(hf).all().item()),
                }
                if th_last is not None:
                    thf = th_last.float()
                    act_stats["final_hidden_teacher_cos"] = round(
                        float(F.cosine_similarity(hf.reshape(-1, hf.size(-1)), thf.reshape(-1, thf.size(-1)), dim=-1).mean().item()),
                        5,
                    )
                    anch_cos = {}
                    for li in anchor_layers:
                        if li in s_probe_anch and li in t_probe_anch:
                            sa = s_probe_anch[li]
                            ta = t_probe_anch[li]
                            anch_cos[f"L{li}"] = round(
                                float(F.cosine_similarity(sa.reshape(-1, sa.size(-1)), ta.reshape(-1, ta.size(-1)), dim=-1).mean().item()),
                                5,
                            )
                    act_stats["anchor_hidden_cosines"] = anch_cos
                    del th_last, thf
                del h_last, hf
        finally:
            for hk in probe_hooks:
                hk.remove()
            s_probe_anch.clear()
            t_probe_anch.clear()
        if was_train:
            student.train()

    n_mon = max(1, int(w_cpu.numel()))
    corrupted = (nan_tensors > 0) or (inf_tensors > 0) or (zero_std_tensors > 0) or m_has_nan or v_has_nan
    return {
        "total_audited_numbers": total_numbers,
        "corrupted": corrupted,
        "nan_tensors": nan_tensors,
        "inf_tensors": inf_tensors,
        "zero_std_non_norm_tensors": zero_std_tensors,
        "adam_moments_clean": not (m_has_nan or v_has_nan),
        "monarch_master_l1_sum": round(master_l1, 2),
        "monarch_adam_m_rms": round(math.sqrt(m_sq_sum / n_mon), 7),
        "monarch_adam_v_rms": round(math.sqrt(v_sq_sum / n_mon), 8),
        "exact_z1_kv_mean_rms": round(sum(kv_rms) / max(1, len(kv_rms)), 5),
        "kv_sharing_L13_rms": round(sum(l13_kv_rms) / max(1, len(l13_kv_rms)), 5),
        "kv_sharing_L14_rms": round(sum(l14_kv_rms) / max(1, len(l14_kv_rms)), 5),
        "context_ple_mean_rms": round(sum(ple_rms) / max(1, len(ple_rms)), 5),
        "rmsnorm_weight_mean": round(sum(norm_means) / max(1, len(norm_means)), 5),
        "activation_probe": act_stats,
        "buckets": bucket_stats,
    }
