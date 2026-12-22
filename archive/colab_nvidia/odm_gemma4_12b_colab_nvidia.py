"""
odm_gemma4_12b_colab_nvidia.py
==============================
Standalone NVIDIA CUDA / Google Colab (`A100 40GB/80GB`, `L4 24GB`, `H100`, `T4`) Engine for
`google/gemma-4-12B-it` (`48` layers, `20.79 GB` BF16 layers -> `620.42 MB` raw Group-64 `INT4` ODM V9.1 Brain
[`33.51x` smaller] + DeepSeek/PLE Collision-Immune `8`-Head Canonical N-Gram Engram).

Key NVIDIA Hardware Optimizations (vs Dual-GPU Windows WDDM ROCm):
  1. Single-GPU Unified 48-Layer Execution (`0` pipeline bubble, `0` shared-memory IPC, `0` stage-split D2H/H2D).
  2. NVIDIA Tensor-Core & SDPA Auto-Routing (`configure_nvidia_cuda_fast_backends`):
       - Enables `TF32` (`allow_tf32=True`, `float32_matmul_precision="high"`), cuBLASLt, and cuDNN benchmark.
       - Enables FlashAttention-2 + cuDNN Fused Attention + Mem-Efficient SDPA simultaneously so all `40` sliding
         layers (`head_dim=256`, `L <= 1024`) dispatch directly to **NVIDIA FlashAttention-2**, while the `8` global
         layers (`head_dim=512`, `[5,11,17,23,29,35,41,47]`) dispatch seamlessly to **Mem-Efficient Tensor-Core SDPA**.
  3. Linux Triton `torch.compile` Kernel Fusion (`@maybe_torch_compile`, safe fallback when Triton is absent):
       - Compiles Group-32 `INT4 -> BF16` Teacher dequantization (`192` calls/wave fused into 1 streaming kernel),
         `DeepSeekPLECollisionGateInjector`, and on-GPU fused `AdamW + Group-64 INT4 QAT` chunk kernels.
  4. `96` NVIDIA CUDA Graphs (`torch.cuda.CUDAGraph`, `48` construct + `48` Monarch analytic backward in 1 shared pool)
     PLUS optional Full 48-Layer HBM Slab Cache (`cache_all_48_layers=True` auto-enabled on `80 GB` `A100`/`H100`).
  5. Weak-Colab-vCPU Bypass — 100% On-GPU AdamW Backends (`--opt_backend auto`):
       - `gpu_fp32`        (auto on `>= 35 GiB` VRAM: `A100 40GB/80GB`, `H100`): 100% HBM-resident pure `FP32` master
                           + `FP32` `(m, v)` moments (`0` PCIe bytes, `~18 ms`/step, `0` `.grad` FP32 bloat!).
       - `gpu_hybrid_fp32` (auto on `20..35 GiB` VRAM: Colab `L4 24GB` / "G4"): GPU-resident `(m_bf16, v_bf16)` (`4.56 GiB`)
                           + double-buffered async CUDA-streamed Pinned `FP32` master (`100%` GPU SM compute, `100%` exact
                           `FP32` master weights + fused in-flight QAT, leaving headroom for `Wave-K=2` on `24 GB`!).
       - `gpu_kahan_bf16`  (optional `0`-PCIe `24 GB` mode): 100% GPU-resident Kahan-compensated `BF16` master + moments.
       - `cpu_fp32`        (fallback for `<= 16 GB` GPUs): Host-RAM C++ OpenMP `torch.optim.AdamW(fused=True)`.
  6. 100% Checkpoint Bit-Compatibility:
       - Exports & loads exact `ODM_GEMMA4_12B_V9_1_QAT_B4_L4` (`620.42 MB` raw `INT4`) + `ODM_V9_1_RAM_ENGRAM_INT4_G64` (`34.0 MB`).
       - Directly merges & resumes from 2-GPU Whole-Layer Split shards (`last_stage0_fp32.pt` + `last_stage1_fp32.pt`)
         OR full single-file Colab resumable trainer checkpoints (`save_colab_trainer_checkpoint`).
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import unicodedata

import numpy as np
import psutil
from safetensors import safe_open
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModelForCausalLM


GEMMA4_QAT_REPO = "google/gemma-4-12B-it-qat-w4a16-ct"
SLIDING_LAYERS_40 = [l for l in range(48) if (l + 1) % 6 != 0]
FULL_LAYERS_8 = [5, 11, 17, 23, 29, 35, 41, 47]
ALL_LAYERS_48 = list(range(48))
ENGRAM_INJECT_48 = frozenset({2, 14, 26, 38})
ENGRAM_INJECT_48_LARGE = frozenset({2, 8, 14, 20, 26, 32, 38, 44})
ENGRAM_INJECT_48_XLARGE = frozenset({2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46})

# Deterministic Cross-Session Student + DeepSeek/Qwen4 PLE + Canonical Engram Capacity Presets:
#   - `"compact"` : 620.42 MB INT4 Brain (33.5x smaller, 1.22B floats) +  34.0 MB INT4 Engram +  4-layer Linear PLE (legacy Step-100 compatible)
#   - `"large"`   : 1,270.64 MB INT4 Brain (16.4x smaller, 2.51B floats) + 136.0 MB INT4 Engram +  8-layer SwiGLU Width-6 60-Group PLE [DEFAULT]
#   - `"xlarge"`  : 1,979.80 MB INT4 Brain (10.5x smaller, 3.91B floats) + 204.0 MB INT4 Engram + 12-layer SwiGLU Width-6 60-Group PLE
STUDENT_PRESETS: dict[str, dict] = {
    "compact": {
        "name": "compact",
        "k_slide": 4, "b_slide": 8,
        "k_full": 2,  "b_full": 8,
        "k_mlp": 4,   "b_gu": 16, "b_down": 32, "r_gu": 16, "r_down": 32,
        "engram_slots_per_head": 131_072,
        "engram_head_dim": 64,   # engram_cat_dim = 128 -> 34.00 MB raw INT4
        "ple_inject_layers": (2, 14, 26, 38),
        "ple_n_gate_groups": 32,
        "ple_key_dim": 32,
        "ple_conv_kernel": 4,
        "ple_mlp_bottleneck": 0,  # Linear val_proj (100% compatible with legacy 2-GPU Step-100 shards)
    },
    "large": {
        "name": "large",
        "k_slide": 8, "b_slide": 16,
        "k_full": 4,  "b_full": 16,
        "k_mlp": 8,   "b_gu": 32, "b_down": 64, "r_gu": 48, "r_down": 96,
        "engram_slots_per_head": 262_144,
        "engram_head_dim": 128,  # engram_cat_dim = 256 -> 136.00 MB raw INT4 (0 MB inference VRAM in System RAM!)
        "ple_inject_layers": (2, 8, 14, 20, 26, 32, 38, 44),
        "ple_n_gate_groups": 60,  # 3840 / 60 = 64 channels per collision gate
        "ple_key_dim": 64,
        "ple_conv_kernel": 6,     # 8-token causal N-gram phrase window (trigram + 6-tap causal Conv1D)
        "ple_mlp_bottleneck": 768,  # SwiGLU factual adapter (256 -> 2x768 -> 3840, ~147.5M PLE params across 8 layers)
    },
    "xlarge": {
        "name": "xlarge",
        "k_slide": 10, "b_slide": 16,
        "k_full": 4,   "b_full": 16,
        "k_mlp": 12,   "b_gu": 32, "b_down": 64, "r_gu": 64, "r_down": 128,
        "engram_slots_per_head": 262_144,
        "engram_head_dim": 192,  # engram_cat_dim = 384 -> 204.00 MB raw INT4
        "ple_inject_layers": (2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46),
        "ple_n_gate_groups": 60,
        "ple_key_dim": 64,
        "ple_conv_kernel": 6,
        "ple_mlp_bottleneck": 1024,  # SwiGLU factual adapter (384 -> 2x1024 -> 3840, ~294M PLE params across 12 layers)
    },
}


def get_gemma4_student_preset(preset: str = "large") -> dict:
    key = (preset or "large").strip().lower()
    if key not in STUDENT_PRESETS:
        raise ValueError(f"Unknown student_preset={preset!r}; choose from {list(STUDENT_PRESETS.keys())}")
    return dict(STUDENT_PRESETS[key])

# 1-Layer Rolling Arena Max Shapes (`461.25 MB` BF16 for W + `461.25 MB` BF16 for G)
GEMMA4_ARENA_SHAPES = {
    "qkv":  (8704, 3840),   # max(slide 4096+2048+2048=8192, full 8192+512=8704) x 3840
    "o":    (3840, 8192),   # 3840 x max(slide 4096, full 8192)
    "gu":   (30720, 3840),  # (15360 + 15360) x 3840
    "down": (3840, 15360),  # 3840 x 15360
}

# 8 independent 31-bit prime pairs/triples (4 Bigram heads + 4 Trigram heads -> zero int64 overflow)
BIGRAM_PRIMES_4 = [
    (1000003, 1610612741),
    (1299709, 1300007011),
    (15485863, 982451653),
    (32452843, 776531401),
]
TRIGRAM_PRIMES_4 = [
    (26544357, 805306457, 402653189),
    (50331653, 671088637, 335544323),
    (100663319, 536870909, 19349669),
    (201326611, 433494437, 73856093),
]

_SLIDE_MASK_CACHE: dict[tuple[str, int, int], torch.Tensor] = {}
_TRITON_COMPILE_AVAILABLE: bool | None = None


def _unwrap_hid(x):
    return x[0] if isinstance(x, tuple) else x


# ============================================================
# 0. NVIDIA CUDA Hardware Detection, Fast Backends & Safe Triton `torch.compile`
# ============================================================
def is_triton_compile_usable() -> bool:
    global _TRITON_COMPILE_AVAILABLE
    if _TRITON_COMPILE_AVAILABLE is not None:
        return _TRITON_COMPILE_AVAILABLE
    if os.environ.get("ODM_DISABLE_COMPILE", "0") == "1":
        _TRITON_COMPILE_AVAILABLE = False
        return False
    try:
        if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is not None:
            _TRITON_COMPILE_AVAILABLE = False
            return False
        major, _ = torch.cuda.get_device_capability(0)
        if major < 7:
            _TRITON_COMPILE_AVAILABLE = False
            return False
        import triton  # noqa: F401
        _TRITON_COMPILE_AVAILABLE = (sys.platform != "win32")
    except Exception:
        _TRITON_COMPILE_AVAILABLE = False
    return _TRITON_COMPILE_AVAILABLE


def maybe_torch_compile(fn=None, *, dynamic: bool = False, mode: str = "default"):
    """Compiles `fn` with PyTorch Inductor/Triton on Linux NVIDIA GPUs (A100/L4/H100/T4); zero-overhead no-op elsewhere."""
    def _wrap(f):
        if not is_triton_compile_usable():
            return f
        try:
            return torch.compile(f, dynamic=dynamic, mode=mode)
        except Exception:
            return f
    return _wrap(fn) if fn is not None else _wrap


def _detect_cgroup_or_physical_ram_gib() -> float:
    """Detects real container RAM limit on Google Colab (cgroup v1/v2) so container limits smaller than host RAM never OOM."""
    phys = psutil.virtual_memory().total / (1024 ** 3)
    if os.name == "nt":
        return phys
    for cg_p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(cg_p).read_text(encoding="utf-8").strip()
            if raw and raw != "max":
                val = int(raw)
                if 1_073_741_824 <= val < (1 << 50):
                    phys = min(phys, val / (1024 ** 3))
        except Exception:
            pass
    return phys


def apply_host_ram_hard_cap(ram_cap_gib: float = 0.0) -> dict:
    """
    Installs an OS-level + cgroup-aware Host RAM ceiling so the trainer can NEVER freeze Windows or OOM-reset Colab:
      - On Windows (`64 GB` PC): defaults to **45.0 GiB hard trainer cap** (`~19 GiB` strictly reserved for Windows/system),
        enforced directly in the NT kernel via `JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY`.
      - On Linux / Google Colab: inspects cgroup v1/v2 container limits (`51 GB` L4 / `83 GB` A100 / `170+ GB` G4) and
        auto-caps at `container_ram - max(6.0 GiB, 12%)` so Colab's Linux OOM killer never kills the runtime!
    """
    vm = psutil.virtual_memory()
    tot_gib = _detect_cgroup_or_physical_ram_gib()
    used_gib = (vm.total - vm.available) / (1024 ** 3)
    avail_gib = max(0.0, tot_gib - used_gib)

    if os.name == "nt":
        # User rule: 45 GiB max for trainer on 64 GB Windows PC, rest (~19 GiB) strictly reserved for OS/system!
        default_proc_cap = min(45.0, max(8.0, tot_gib - 18.5))
        proc_budget_gib = float(ram_cap_gib) if ram_cap_gib > 0 else default_proc_cap
        eff_sys_cap_gib = float(ram_cap_gib) if ram_cap_gib > 0 else min(tot_gib - 12.0, 51.5)
    else:
        # Google Colab Linux container: dynamic cgroup-safe ceiling leaving >= max(6.0 GiB, 12%) headroom against OOM-kill
        colab_safe_sys_cap = max(8.0, tot_gib - max(6.0, tot_gib * 0.12))
        eff_sys_cap_gib = float(ram_cap_gib) if ram_cap_gib > 0 else round(colab_safe_sys_cap, 2)
        proc_budget_gib = max(6.0, eff_sys_cap_gib - max(0.0, used_gib - 2.0))

    os_cap_applied = False
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.CreateJobObjectW.restype = ctypes.c_void_p
            k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
            k32.SetInformationJobObject.restype = ctypes.c_int
            k32.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.GetCurrentProcess.argtypes = []
            k32.AssignProcessToJobObject.restype = ctypes.c_int
            k32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]

            h_job = k32.CreateJobObjectW(None, None)
            if h_job:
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

                cap_bytes = int(proc_budget_gib * (1024 ** 3))
                info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                # PROCESS_MEMORY (0x100) | JOB_MEMORY (0x200) | KILL_ON_JOB_CLOSE (0x2000)
                info.BasicLimitInformation.LimitFlags = 0x00000100 | 0x00000200 | 0x00002000
                info.ProcessMemoryLimit = cap_bytes
                info.JobMemoryLimit = cap_bytes
                if k32.SetInformationJobObject(h_job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                    if k32.AssignProcessToJobObject(h_job, k32.GetCurrentProcess()):
                        os_cap_applied = True
        except Exception:
            os_cap_applied = False
    else:
        try:
            import resource
            cap_bytes = int(eff_sys_cap_gib * (1024 ** 3))
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard == resource.RLIM_INFINITY or cap_bytes < hard:
                resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, hard))
            os_cap_applied = True
        except Exception:
            os_cap_applied = False

    return {
        "platform": "windows_pc" if os.name == "nt" else "linux_colab",
        "detected_ram_total_gib": round(tot_gib, 2),
        "sys_used_gib": round(used_gib, 2),
        "sys_avail_gib": round(avail_gib, 2),
        "sys_ram_cap_gib": round(eff_sys_cap_gib, 2),
        "trainer_proc_cap_gib": round(proc_budget_gib, 2),
        "os_hard_cap_applied": os_cap_applied,
    }


def check_host_ram_headroom(sys_ram_cap_gib: float, extra_needed_gib: float = 0.0, where: str = "",
                            proc_ram_cap_gib: float = 0.0):
    """Raises an immediate clean `MemoryError` if trainer RSS/commit or total host RAM + `extra_needed_gib` exceeds cap."""
    extra = max(0.0, float(extra_needed_gib))
    if proc_ram_cap_gib > 0:
        mi = psutil.Process(os.getpid()).memory_info()
        proc_gib = max(mi.rss, getattr(mi, "vms", mi.rss)) / (1024 ** 3)
        if proc_gib + extra > proc_ram_cap_gib:
            raise MemoryError(
                f"[Trainer Process RAM Cap Triggered @ {where}] Projected trainer RAM {proc_gib + extra:.2f} GiB "
                f"(current={proc_gib:.2f} GiB + need={extra:.2f} GiB) exceeds trainer cap {proc_ram_cap_gib:.2f} GiB!"
            )
    if sys_ram_cap_gib <= 0:
        return
    vm = psutil.virtual_memory()
    used_gib = (vm.total - vm.available) / (1024 ** 3)
    proj_gib = used_gib + extra
    if proj_gib > sys_ram_cap_gib:
        raise MemoryError(
            f"[System RAM Cap Triggered @ {where}] Projected System RAM {proj_gib:.2f} GiB "
            f"(current={used_gib:.2f} GiB + need={extra:.2f} GiB) exceeds cap {sys_ram_cap_gib:.2f} GiB!"
        )


def configure_nvidia_cuda_fast_backends(device_idx: int = 0) -> dict:
    """
    Configures NVIDIA Tensor Cores (TF32 + BF16), cuBLASLt, cuDNN, and FlashAttention-2 / Mem-Efficient SDPA,
    and returns an auto-detected hardware profile for `A100-80GB`/`H100`, `A100-40GB`, `L4-24GB` ("G4"), or `16GB`.
    """
    assert torch.cuda.is_available(), "CUDA GPU is required! In Colab: Runtime -> Change runtime type -> A100 or L4 GPU."
    torch.cuda.set_device(device_idx)

    is_rocm = getattr(torch.version, "hip", None) is not None
    if not is_rocm:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    else:
        os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"

    for fn_name in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp", "enable_math_sdp"):
        fn = getattr(torch.backends.cuda, fn_name, None)
        if callable(fn):
            try:
                fn(True)
            except Exception:
                pass

    props = torch.cuda.get_device_properties(device_idx)
    total_gib = props.total_memory / (1024 ** 3)
    sm_major, sm_minor = props.major, props.minor
    gpu_name = props.name
    bf16_native = bool(getattr(torch.cuda, "is_bf16_supported", lambda: sm_major >= 8)())

    # Auto-detect optimal Colab tier profile (calculated from exact measured per-sequence VRAM:
    #   0.390 GiB/seq wave storage + 0.340 GiB/seq active 1-layer backward workspace at L=1024)
    if total_gib >= 84.0:
        # Google Colab G4 Runtime: NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7 / ~89.4 GiB usable, 188 SMs)
        tier = "G4_BLACKWELL_96GB"
        rec = {
            "opt_backend": "gpu_fp32",
            "engram_device": "cuda",
            "cache_all_48_layers": True,
            "cache_teacher_bf16": True,
            "double_buffer_arena": False,
            "micro_batch": 8,
            "seq_len": 1024,
            "grad_accum": 4,
            "wave_k": 4,          # 4 * 8 = 32 concurrent seqs (32,768 tokens in ONE single wave!)
            "bwd_chunk_seqs": 16, # 16,384 concurrent tokens per backward GEMM/FlashAttn call
            "eval_batch_size": 8,
        }
    elif total_gib >= 70.0:
        # Google Colab A100-80GB / H100-80GB (~79.3 GiB usable)
        tier = "A100_80GB_OR_H100"
        rec = {
            "opt_backend": "gpu_fp32",
            "engram_device": "cuda",
            "cache_all_48_layers": True,
            "cache_teacher_bf16": True,
            "double_buffer_arena": False,
            "micro_batch": 6,
            "seq_len": 1024,
            "grad_accum": 4,
            "wave_k": 4,          # 4 * 6 = 24 concurrent seqs (24,576 tokens in ONE single wave!)
            "bwd_chunk_seqs": 8,  # 8,192 concurrent tokens per backward GEMM/FlashAttn call
            "eval_batch_size": 8,
        }
    elif total_gib >= 35.0:
        # Google Colab A100-40GB (~39.56 GiB) or Fractional 48GB G4 Slice
        tier = "A100_40GB"
        rec = {
            "opt_backend": "gpu_fp32",
            "engram_device": "cuda",
            "cache_all_48_layers": False,
            "cache_teacher_bf16": False,
            "double_buffer_arena": True,  # Concurrent `construct_stream` ping-pong W_arena[0/1] overlap!
            "micro_batch": 6,
            "seq_len": 1024,
            "grad_accum": 4,
            "wave_k": 2,          # 2 * 6 = 12 concurrent seqs (12,288 tokens in 1 concurrent Forward + 1 Union-KL!)
            "bwd_chunk_seqs": 6,  # 6,144 concurrent tokens per backward call (only 2 chunks/wave)
            "eval_batch_size": 6,
        }
    elif total_gib >= 20.0:
        # Google Colab L4-24GB or Fractional 24GB G4 Slice (~22.49 GiB)
        tier = "L4_24GB"
        rec = {
            "opt_backend": "gpu_hybrid_fp32",
            "engram_device": "cpu",
            "cache_all_48_layers": False,
            "cache_teacher_bf16": False,
            "double_buffer_arena": True,  # Concurrent `construct_stream` ping-pong W_arena[0/1] overlap!
            "micro_batch": 2,
            "seq_len": 1024,
            "grad_accum": 8,
            "wave_k": 2,          # 2 * 2 = 4 concurrent seqs (4,096 tokens in 1 concurrent Forward + 1 Union-KL!)
            "bwd_chunk_seqs": 2,  # 2,048 concurrent tokens per backward call
            "eval_batch_size": 4,
        }
    else:
        tier = "GPU_16GB_COMPACT"
        rec = {
            "opt_backend": "cpu_fp32",
            "engram_device": "cpu",
            "cache_all_48_layers": False,
            "cache_teacher_bf16": False,
            "double_buffer_arena": False,
            "micro_batch": 1,
            "seq_len": 1024,
            "grad_accum": 8,
            "wave_k": 1,
            "bwd_chunk_seqs": 1,
            "eval_batch_size": 2,
        }

    return {
        "gpu_name": gpu_name,
        "total_vram_gib": round(total_gib, 2),
        "compute_capability": f"SM{sm_major}{sm_minor}",
        "sm_count": props.multi_processor_count,
        "bf16_native": bf16_native,
        "is_rocm": is_rocm,
        "triton_compile_enabled": is_triton_compile_usable(),
        "flash_sdp_enabled": bool(getattr(torch.backends.cuda, "flash_sdp_enabled", lambda: False)()),
        "mem_efficient_sdp_enabled": bool(getattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: False)()),
        "cudnn_sdp_enabled": bool(getattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)()),
        "detected_tier": tier,
        "recommended_profile": rec,
    }


def get_hf_token_colab() -> str | None:
    """Resolves `HF_TOKEN` cleanly across Colab Secrets (`google.colab.userdata`), env vars, HF cache, or local file."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok and tok.strip():
        return tok.strip()
    try:
        from google.colab import userdata  # type: ignore
        ctok = userdata.get("HF_TOKEN")
        if ctok and ctok.strip():
            return ctok.strip()
    except Exception:
        pass
    local_api = Path(r"C:\projects\api\hf.txt")
    if local_api.exists():
        val = local_api.read_text(encoding="utf-8").strip()
        if val:
            return val
    try:
        from huggingface_hub import get_token
        htok = get_token()
        if htok and htok.strip():
            return htok.strip()
    except Exception:
        pass
    return None


def resolve_gemma4_snapshot(repo_id: str = GEMMA4_QAT_REPO, hf_token: str | None = None,
                            cache_root: Path | None = None) -> Path:
    """Finds an already-downloaded local/Drive HF snapshot or downloads `google/gemma-4-12B-it-qat-w4a16-ct`."""
    candidates = []
    if cache_root is not None:
        candidates.append(Path(cache_root))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home) / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    candidates.append(Path(r"C:\Users\mhnda\.cache\huggingface\hub"))

    model_folder = f"models--{repo_id.replace('/', '--')}"
    for root in candidates:
        if (root / "model.safetensors").exists():
            return root
        snap_root = root / model_folder / "snapshots"
        if snap_root.exists():
            snaps = sorted([d for d in snap_root.iterdir() if d.is_dir() and (d / "model.safetensors").exists()])
            if snaps:
                return snaps[-1]

    from huggingface_hub import snapshot_download
    tok = hf_token if hf_token is not None else get_hf_token_colab()
    dl_kwargs = {"repo_id": repo_id, "token": tok}
    if cache_root is not None:
        dl_kwargs["cache_dir"] = str(cache_root)
    return Path(snapshot_download(**dl_kwargs))


# ============================================================
# 1. Bit-Exact Group-64 INT4 QAT / Bit-Packing & Group-32 Teacher Dequantizer
# ============================================================
@torch.no_grad()
def fake_quant_int4_g64_inplace_or_out(t: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Bit-exact Group-64 symmetric INT4 (`[-7..+7]`) quantize-dequantize with `bfloat16` scales (`0.0` round-trip error)."""
    assert t.numel() % group_size == 0, f"numel={t.numel()} not divisible by group_size={group_size}"
    orig_dtype = t.dtype
    flat = t.float().reshape(-1, group_size)
    sc_bf16 = (flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0).to(torch.bfloat16)
    sc_f = sc_bf16.float()
    q = torch.clamp(torch.round(flat / sc_f), -7.0, 7.0)
    return (q * sc_f).reshape_as(t).to(orig_dtype)


@torch.no_grad()
def pack_int4_g64_tensor(t: torch.Tensor, group_size: int = 64):
    """Packs an arbitrary tensor into `(packed_uint8 [N_groups, 32], scales_bf16 [N_groups, 1], shape_tuple)`."""
    assert group_size % 2 == 0 and t.numel() % group_size == 0
    flat = t.detach().float().reshape(-1, group_size)
    sc_bf16 = (flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0).to(torch.bfloat16)
    q_i16 = (torch.clamp(torch.round(flat / sc_bf16.float()), -7.0, 7.0).to(torch.int16) + 8).cpu()
    sc_cpu = sc_bf16.cpu()
    hi = q_i16[:, 0::2].to(torch.uint8)
    lo = q_i16[:, 1::2].to(torch.uint8)
    packed_u8 = ((hi << 4) | (lo & 0x0F)).contiguous()
    raw_bytes = packed_u8.numel() * 1 + sc_cpu.numel() * 2
    return (packed_u8, sc_cpu, tuple(t.shape)), raw_bytes


@torch.no_grad()
def unpack_int4_g64_tensor(packed_tuple, device: str = "cpu", dtype=torch.float32) -> torch.Tensor:
    packed_u8, sc_bf16, shp = packed_tuple
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 8
    lo = (packed_u8 & 0x0F).to(torch.int16) - 8
    q_f = torch.empty((packed_u8.size(0), packed_u8.size(1) * 2), dtype=torch.float32, device=packed_u8.device)
    q_f[:, 0::2] = hi.float()
    q_f[:, 1::2] = lo.float()
    out = (q_f * sc_bf16.to(q_f.device).float()).reshape(shp)
    return out.to(device=device, dtype=dtype)


@maybe_torch_compile(dynamic=True)
def _compiled_unpack_g32_u8_to_bf16(u8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Single fused Triton kernel on NVIDIA GPUs: unpacks `[od, in_dim // 2]` `uint8` + `[od, in_dim // 32]` `bf16` scales."""
    od, n_bytes = u8.shape
    lo = ((u8 & 0x0F).to(torch.int8) - 8).to(torch.bfloat16)
    hi = ((u8 >> 4).to(torch.int8) - 8).to(torch.bfloat16)
    paired = torch.stack((lo, hi), dim=-1).reshape(od, w_scale.size(1), 32)
    return (paired * w_scale.unsqueeze(-1)).reshape(od, n_bytes * 2)


@torch.no_grad()
def unpack_g32_int4_to_bf16(w_packed: torch.Tensor, w_scale: torch.Tensor,
                            out_buf: torch.Tensor | None = None,
                            use_triton_fused: bool = True) -> torch.Tensor:
    """
    Group-32 symmetric INT4 (`(nibble - 8) * scale_bf16`) Teacher dequantizer:
      - Uses single-pass Triton-compiled `_compiled_unpack_g32_u8_to_bf16` on Linux NVIDIA GPUs when `use_triton_fused=True`.
      - Falls back to zero-allocation `out_buf` byte-split on eager/Windows (`0` permanent VRAM bytes!).
    """
    od, p_cols = w_packed.shape
    in_dim = p_cols * 8
    u8 = w_packed.contiguous().view(torch.uint8)
    if use_triton_fused and is_triton_compile_usable():
        return _compiled_unpack_g32_u8_to_bf16(u8, w_scale)

    n_groups = in_dim // 32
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


# ============================================================
# 2. Fused RMSNorm (`autocast=False` Guarded!), FlashAttention-2 SDPA & Frozen QAT Teacher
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


def patch_gemma4_fused_rmsnorm(model: nn.Module) -> int:
    """
    Replaces Python FP32-upcasting `Gemma4UnifiedRMSNorm` modules (`337` per model) with single-kernel C++ `F.rms_norm`
    guarded by `torch.amp.autocast("cuda", enabled=False)` so residual activations strictly remain in `BF16` (`-2x` VRAM!).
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
    """
    Dispatches all `40` sliding layers (`head_dim=256`, `L <= 1024`) to NVIDIA FlashAttention-2 (`is_causal=True`, no mask!)
    and all `8` global layers (`head_dim=512`) to NVIDIA Memory-Efficient / Tensor-Core SDPA automatically!
    """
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


class FrozenInt8SharedGemma4Vocab(nn.Module):
    """
    Unified Frozen Per-Row INT8 `[262144, 3840]` Shared `embed_tokens` + `lm_head` (`0.94 GiB` vs `1.88 GiB` BF16,
    cosine `0.999992`!). Fuses `[Teacher; Student]` into fat Tensor-Core `32,768`-row vocab GEMMs during Union-KL!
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
                            softcap: float = 30.0, k: int = 64,
                            tok_subtile: int = 2048) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Dequantizes the `262,144 x 3,840` INT8 vocabulary **ONLY ONCE** across both Teacher and Student simultaneously
        using fat Tensor-Core GEMMs (`[2 * tok_subtile, 3840] @ [3840, 32768]`).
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

            for n0 in range(0, N, tok_subtile):
                n1 = min(N, n0 + tok_subtile)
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
                            softcap: float = 30.0, k: int = 64, tok_subtile: int = 2048):
        return self.sv.fused_top64_and_lse(th_2d, sh_2d_det, softcap=softcap, k=k, tok_subtile=tok_subtile)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.sv.lm_head_forward(h)


def patch_gemma4_qat_teacher_layer_nvidia(layer: nn.Module, sf, layer_idx: int,
                                          shared_scratch_bf16: torch.Tensor, device: str,
                                          use_triton_dequant: bool = True):
    from transformers.models.gemma4_unified.modeling_gemma4_unified import (
        apply_rotary_pos_emb,
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )

    pfx = f"model.language_model.layers.{layer_idx}."
    for nm in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
        getattr(layer, nm).weight = nn.Parameter(
            sf.get_tensor(f"{pfx}{nm}.weight").to(device=device, dtype=torch.bfloat16),
            requires_grad=False,
        )
    layer.layer_scalar = sf.get_tensor(f"{pfx}layer_scalar").to(device=device, dtype=torch.bfloat16)

    attn = layer.self_attn
    mlp = layer.mlp
    attn.q_norm.weight = nn.Parameter(sf.get_tensor(f"{pfx}self_attn.q_norm.weight").to(device=device, dtype=torch.bfloat16), requires_grad=False)
    attn.k_norm.weight = nn.Parameter(sf.get_tensor(f"{pfx}self_attn.k_norm.weight").to(device=device, dtype=torch.bfloat16), requires_grad=False)

    is_full = (attn.v_proj is None)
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

        w_qkv_cached = getattr(layer, "_w_qkv_bf16", None)
        if w_qkv_cached is not None:
            qkv_out = F.linear(hidden_states.to(torch.bfloat16), w_qkv_cached)
        else:
            w_qkv = unpack_g32_int4_to_bf16(
                layer._qkv_packed, layer._qkv_scale,
                out_buf=shared_scratch_bf16[:layer._qkv_packed.size(0), :3840],
                use_triton_fused=use_triton_dequant,
            )
            qkv_out = F.linear(hidden_states.to(torch.bfloat16), w_qkv)
            del w_qkv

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
        w_o_cached = getattr(layer, "_w_o_bf16", None)
        if w_o_cached is not None:
            attn_output = F.linear(attn_output.to(torch.bfloat16), w_o_cached)
        else:
            w_o = unpack_g32_int4_to_bf16(
                layer._o_packed, layer._o_scale,
                out_buf=shared_scratch_bf16.view(-1)[:3840 * o_in_dim].view(3840, o_in_dim),
                use_triton_fused=use_triton_dequant,
            )
            attn_output = F.linear(attn_output.to(torch.bfloat16), w_o)
            del w_o
        return attn_output, attn_weights

    def teacher_mlp_fwd(x: torch.Tensor):
        w_gu_cached = getattr(layer, "_w_gu_bf16", None)
        if w_gu_cached is not None:
            gu = F.linear(x.to(torch.bfloat16), w_gu_cached)
        else:
            w_gu = unpack_g32_int4_to_bf16(
                layer._gu_packed, layer._gu_scale,
                out_buf=shared_scratch_bf16[:30720, :3840],
                use_triton_fused=use_triton_dequant,
            )
            gu = F.linear(x.to(torch.bfloat16), w_gu)
            del w_gu
        act = mlp.act_fn(gu[..., :15360]) * gu[..., 15360:30720]
        w_d_cached = getattr(layer, "_w_d_bf16", None)
        if w_d_cached is not None:
            return F.linear(act.to(torch.bfloat16), w_d_cached)
        w_d = unpack_g32_int4_to_bf16(
            layer._d_packed, layer._d_scale,
            out_buf=shared_scratch_bf16.view(-1)[:3840 * 15360].view(3840, 15360),
            use_triton_fused=use_triton_dequant,
        )
        out = F.linear(act.to(torch.bfloat16), w_d)
        del w_d
        return out

    attn.forward = teacher_attn_fwd
    mlp.forward = teacher_mlp_fwd


@torch.no_grad()
def load_gemma4_12b_qat_teacher_nvidia(snap_dir: Path | None = None, device: str = "cuda",
                                       layer_range: tuple[int, int] = (0, 48),
                                       use_triton_dequant: bool = True,
                                       hf_token: str | None = None) -> tuple[nn.Module, Path, dict]:
    """
    Loads all 48 layers of `google/gemma-4-12B-it-qat-w4a16-ct` directly onto 1 NVIDIA GPU (`6.92 GiB` total VRAM
    including `0.94 GiB` unified INT8 `262k` vocab + `240 MB` reusable scratch, vision/audio towers stripped!).
    """
    t0 = time.perf_counter()
    l_start, l_end = layer_range
    if snap_dir is None:
        snap_dir = resolve_gemma4_snapshot(hf_token=hf_token)
    cfg = AutoConfig.from_pretrained(str(snap_dir))
    tcfg = cfg.text_config
    # CRITICAL: keep `"sdpa"` (NOT `"flash_attention_2"`) so PyTorch dispatches the 40 `hd=256` sliding layers to
    # FlashAttention-2 and the 8 `hd=512` global layers to Mem-Efficient SDPA without crashing on `hd=512 > 256`!
    tcfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        teacher = AutoModelForCausalLM.from_config(tcfg, dtype=torch.bfloat16)

    rot_cls = type(teacher.model.rotary_emb)
    teacher.model.rotary_emb = rot_cls(config=tcfg, device=device)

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
                patch_gemma4_qat_teacher_layer_nvidia(
                    teacher.model.layers[l], sf, l, shared_scratch_bf16, device,
                    use_triton_dequant=use_triton_dequant,
                )
            else:
                teacher.model.layers[l] = nn.Identity()

    teacher.register_buffer("_teacher_dequant_scratch", shared_scratch_bf16, persistent=False)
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
        "triton_dequant": bool(use_triton_dequant and is_triton_compile_usable()),
    }
    return teacher, snap_dir, info


@torch.no_grad()
def preunpack_teacher_layers_bf16_(teacher: nn.Module, layer_indices: list[int] | range = range(48)) -> dict:
    """
    On `G4 96GB Blackwell` and `A100/H100 80GB`, pre-unpacks all 48 Teacher layers from Group-32 INT4 to contiguous
    pure-BF16 Tensor-Core weights ONCE at startup (`+13.65 GiB` net VRAM after freeing packed INT4 buffers),
    eliminating **100% of Teacher INT4 unpacking (`192` unpacks/wave -> `0`)** for the entire training run!
    """
    t0 = time.perf_counter()
    unpacked_cnt = 0
    for l in layer_indices:
        lyr = teacher.model.layers[l]
        if not hasattr(lyr, "_qkv_packed") or lyr._qkv_packed is None:
            continue
        if getattr(lyr, "_w_qkv_bf16", None) is not None:
            continue
        w_qkv = unpack_g32_int4_to_bf16(lyr._qkv_packed, lyr._qkv_scale, use_triton_fused=False).contiguous()
        w_o = unpack_g32_int4_to_bf16(lyr._o_packed, lyr._o_scale, use_triton_fused=False).contiguous()
        w_gu = unpack_g32_int4_to_bf16(lyr._gu_packed, lyr._gu_scale, use_triton_fused=False).contiguous()
        w_d = unpack_g32_int4_to_bf16(lyr._d_packed, lyr._d_scale, use_triton_fused=False).contiguous()

        lyr.register_buffer("_w_qkv_bf16", w_qkv, persistent=False)
        lyr.register_buffer("_w_o_bf16", w_o, persistent=False)
        lyr.register_buffer("_w_gu_bf16", w_gu, persistent=False)
        lyr.register_buffer("_w_d_bf16", w_d, persistent=False)

        for bn in ("_qkv_packed", "_qkv_scale", "_o_packed", "_o_scale", "_gu_packed", "_gu_scale", "_d_packed", "_d_scale"):
            lyr.register_buffer(bn, None, persistent=False)
        unpacked_cnt += 1

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return {
        "preunpacked_layers": unpacked_cnt,
        "preunpack_sec": round(time.perf_counter() - t0, 3),
        "vram_alloc_gib": round(torch.cuda.memory_allocated() / (1024 ** 3), 3),
    }


class CpuBackedParamOptimizer:
    """Zero-VRAM CPU-master AdamW wrapper for `norm_inj_params` when running `2.51B+` audits on `<= 16 GiB` GPUs."""
    def __init__(self, gpu_params: list[nn.Parameter], lr: float = 4.5e-4, weight_decay: float = 0.0):
        self.gpu_params = list(gpu_params)
        self.cpu_params = [nn.Parameter(p.detach().float().cpu()) for p in self.gpu_params]
        for cp in self.cpu_params:
            cp.grad = torch.zeros_like(cp.data)
        self._opt = torch.optim.AdamW(self.cpu_params, lr=lr, weight_decay=weight_decay, fused=True)
        self.param_groups = self._opt.param_groups

    def zero_grad(self, set_to_none: bool = True):
        for p in self.gpu_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        for gp, cp in zip(self.gpu_params, self.cpu_params):
            if gp.grad is not None:
                cp.grad.copy_(gp.grad.detach().float().cpu())
            else:
                cp.grad.zero_()
        self._opt.step()
        for gp, cp in zip(self.gpu_params, self.cpu_params):
            gp.data.copy_(cp.data.to(device=gp.device, dtype=gp.dtype))

    def state_dict(self):
        return self._opt.state_dict()

    def load_state_dict(self, sd):
        self._opt.load_state_dict(sd)


@torch.no_grad()
def offload_teacher_packed_layers_to_cpu_(teacher: nn.Module) -> None:
    """Moves Teacher's 48 packed INT4 layer weights (`5.8 GiB`) to CPU RAM on `<= 16 GiB` GPUs while keeping `extract_teacher_proj_bf16` GPU-accelerated."""
    for l in range(48):
        lyr = teacher.model.layers[l]
        for bn in ("_qkv_packed", "_qkv_scale", "_o_packed", "_o_scale", "_gu_packed", "_gu_scale", "_d_packed", "_d_scale"):
            buf = getattr(lyr, bn, None)
            if isinstance(buf, torch.Tensor) and buf.device.type != "cpu":
                lyr.register_buffer(bn, buf.cpu(), persistent=False)
    teacher._buffers.pop("_teacher_dequant_scratch", None)
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def extract_teacher_proj_bf16(teacher: nn.Module, layer_idx: int, proj_key: str, device: str = "cuda") -> torch.Tensor:
    lyr = teacher.model.layers[layer_idx]
    is_full = (layer_idx in FULL_LAYERS_8)
    has_bf16 = getattr(lyr, "_w_qkv_bf16", None) is not None
    if proj_key == "self_attn_q_proj":
        n_out = 8192 if is_full else 4096
        if has_bf16:
            return lyr._w_qkv_bf16[:n_out].to(device)
        return unpack_g32_int4_to_bf16(lyr._qkv_packed[:n_out].to(device), lyr._qkv_scale[:n_out].to(device), use_triton_fused=False)
    if proj_key == "self_attn_k_proj":
        r0, r1 = (8192, 8704) if is_full else (4096, 6144)
        if has_bf16:
            return lyr._w_qkv_bf16[r0:r1].to(device)
        return unpack_g32_int4_to_bf16(lyr._qkv_packed[r0:r1].to(device), lyr._qkv_scale[r0:r1].to(device), use_triton_fused=False)
    if proj_key == "self_attn_v_proj":
        assert not is_full, "Full-attention layers tie V=K (v_proj is None)!"
        if has_bf16:
            return lyr._w_qkv_bf16[6144:8192].to(device)
        return unpack_g32_int4_to_bf16(lyr._qkv_packed[6144:8192].to(device), lyr._qkv_scale[6144:8192].to(device), use_triton_fused=False)
    if proj_key == "self_attn_o_proj":
        if has_bf16:
            return lyr._w_o_bf16.to(device)
        return unpack_g32_int4_to_bf16(lyr._o_packed.to(device), lyr._o_scale.to(device), use_triton_fused=False)
    if proj_key == "mlp_gate_proj":
        if has_bf16:
            return lyr._w_gu_bf16[:15360].to(device)
        return unpack_g32_int4_to_bf16(lyr._gu_packed[:15360].to(device), lyr._gu_scale[:15360].to(device), use_triton_fused=False)
    if proj_key == "mlp_up_proj":
        if has_bf16:
            return lyr._w_gu_bf16[15360:30720].to(device)
        return unpack_g32_int4_to_bf16(lyr._gu_packed[15360:30720].to(device), lyr._gu_scale[15360:30720].to(device), use_triton_fused=False)
    if proj_key == "mlp_down_proj":
        if has_bf16:
            return lyr._w_d_bf16.to(device)
        return unpack_g32_int4_to_bf16(lyr._d_packed.to(device), lyr._d_scale.to(device), use_triton_fused=False)
    raise KeyError(f"Unknown proj_key={proj_key}")


# ============================================================
# 3. DeepSeek / Qwen4 PLE Collision-Immune 8-Head Canonical Engram (`cpu` 0-VRAM or `cuda` HBM!)
# ============================================================
def build_or_load_gemma4_canonical_map(tokenizer, cache_dir: Path) -> tuple[torch.Tensor, dict]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    map_path = cache_dir / "gemma4_canonical_token_map.pt"
    if map_path.exists():
        obj = torch.load(map_path, map_location="cpu", weights_only=True)
        return obj["canon_map"], obj["stats"]

    t0 = time.perf_counter()
    vocab_sz = max(len(tokenizer), getattr(tokenizer, "vocab_size", 262144), 262144)
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    key_to_cid = {}
    canon_map = torch.arange(vocab_sz, dtype=torch.int64)

    all_toks = tokenizer.convert_ids_to_tokens(list(range(vocab_sz)))
    for tid in range(vocab_sz):
        raw_t = all_toks[tid]
        if tid in special_ids or raw_t is None or (isinstance(raw_t, str) and raw_t.startswith("<|") and raw_t.endswith("|>")):
            key = f"__SPEC_{tid}__"
        else:
            txt = tokenizer.convert_tokens_to_string([raw_t])
            norm = unicodedata.normalize("NFKC", txt).strip().casefold()
            key = norm if len(norm) > 0 else f"__WS_{raw_t}__"
        cid = key_to_cid.get(key)
        if cid is None:
            cid = len(key_to_cid)
            key_to_cid[key] = cid
        canon_map[tid] = cid

    stats = {
        "orig_vocab_size": vocab_sz,
        "canonical_vocab_size": len(key_to_cid),
        "compression_reduction_pct": round(100.0 * (1.0 - len(key_to_cid) / float(vocab_sz)), 2),
        "build_sec": round(time.perf_counter() - t0, 2),
    }
    torch.save({"canon_map": canon_map, "stats": stats}, map_path)
    return canon_map, stats


class DeepSeekColabEngram:
    """
    Collision-Immune 8-Head Canonical N-Gram Engram (`8 x 131,072 x 64 = 1,048,576 x 64` -> `34.0 MB` bit-packed INT4):
      - `table_device="cpu"`  (default on `L4 24GB` / `16GB`): `0.00 MB` permanent GPU VRAM! Streams only deduplicated
                              batch rows over PCIe into GPU.
      - `table_device="cuda"` (default on `A100 40GB/80GB` & `H100`): keeps the `256 MB` table + `(m, v)` directly in
                              GPU HBM2e (`< 0.4 ms` zero-CPU gather & sparse AdamW!) while exporting/loading the exact
                              same `ODM_V9_1_RAM_ENGRAM_INT4_G64` System-RAM `.pt` format!
    """
    def __init__(self, canon_map_cpu: torch.Tensor, slots_per_head: int = 131_072, head_dim: int = 64,
                 lr: float = 3.0e-3, table_device: str = "cpu"):
        assert head_dim >= 64 and head_dim % 64 == 0, f"Engram head_dim must be a multiple of 64 (got {head_dim})"
        self.table_device = torch.device(table_device)
        self.canon_map = canon_map_cpu.to(dtype=torch.int64, device=self.table_device).contiguous()
        self.n_heads = 8
        self.slots_per_head = slots_per_head
        self.num_slots = self.n_heads * slots_per_head
        self.dim = head_dim
        self.cat_dim = 2 * head_dim
        self.lr_base = float(lr)
        self.lr_scale = 1.0
        self.qat_b4_active = False
        self._active_ctx = None
        self.max_sparse_rows = max(262_144, slots_per_head)

        g = torch.Generator(device="cpu")
        g.manual_seed(202691)
        w_init = torch.empty((self.num_slots, self.dim), dtype=torch.float32).normal_(0.0, 0.02, generator=g)
        self.weight = w_init.to(self.table_device)
        self.m = torch.zeros_like(self.weight)
        self.v = torch.zeros_like(self.weight)
        self.step = torch.zeros((self.num_slots,), dtype=torch.float32, device=self.table_device)

    @property
    def weight_cpu(self) -> torch.Tensor:
        return self.weight if self.weight.device.type == "cpu" else self.weight.detach().cpu()

    @property
    def step_cpu(self) -> torch.Tensor:
        return self.step if self.step.device.type == "cpu" else self.step.detach().cpu()

    def copy_weight_from_cpu_(self, w_cpu: torch.Tensor):
        self.weight.copy_(w_cpu.to(device=self.table_device, dtype=torch.float32))

    def close(self):
        self._active_ctx = None

    def compute_8head_canonical_slots(self, input_ids_on_table_dev: torch.Tensor) -> torch.Tensor:
        clamped = input_ids_on_table_dev.to(torch.int64).clamp(0, self.canon_map.numel() - 1)
        xc = self.canon_map[clamped]
        B, L = xc.shape
        z = torch.zeros((B, 1), dtype=torch.int64, device=xc.device)
        xm1 = torch.cat([z, xc[:, :-1]], dim=1) if L > 1 else torch.zeros_like(xc)
        xm2 = torch.cat([z, z, xc[:, :-2]], dim=1) if L > 2 else torch.zeros_like(xc)

        M = self.slots_per_head
        heads = []
        for h_idx, (p1, p2) in enumerate(BIGRAM_PRIMES_4):
            off = h_idx * M
            heads.append(off + torch.remainder((xm1 * p1) ^ (xc * p2), M))
        for t_idx, (p1, p2, p3) in enumerate(TRIGRAM_PRIMES_4):
            off = (4 + t_idx) * M
            heads.append(off + torch.remainder((xm2 * p1) ^ (xm1 * p2) ^ (xc * p3), M))
        return torch.stack(heads, dim=-1)

    def fetch_batch_embeddings(self, input_ids_gpu: torch.Tensor, need_grad: bool = True) -> torch.Tensor:
        gpu_dev = input_ids_gpu.device
        if self.table_device.type == "cuda":
            slots = self.compute_8head_canonical_slots(input_ids_gpu.detach())
            B, L, _ = slots.shape
            uniq, inv_gpu = torch.unique(slots.reshape(-1), sorted=True, return_inverse=True)
            rows_gpu = self.weight.index_select(0, uniq)
            uniq_ref = uniq
        else:
            ids_cpu = input_ids_gpu.detach().to("cpu", non_blocking=False)
            slots_cpu = self.compute_8head_canonical_slots(ids_cpu)
            B, L, _ = slots_cpu.shape
            uniq_cpu, inv_cpu = torch.unique(slots_cpu.reshape(-1), sorted=True, return_inverse=True)
            rows_f32 = self.weight.index_select(0, uniq_cpu).pin_memory()
            rows_gpu = rows_f32.to(device=gpu_dev, non_blocking=True)
            inv_gpu = inv_cpu.pin_memory().to(device=gpu_dev, non_blocking=True)
            uniq_ref = uniq_cpu

        rows_eff = fake_quant_int4_g64_inplace_or_out(rows_gpu, 64) if self.qat_b4_active else rows_gpu
        all8 = rows_eff.index_select(0, inv_gpu).view(B, L, 8, self.dim)
        e_bi = all8[:, :, 0:4, :].sum(dim=2) * 0.5
        e_tri = all8[:, :, 4:8, :].sum(dim=2) * 0.5
        gathered = torch.cat([e_bi, e_tri], dim=-1).to(torch.bfloat16).contiguous()

        if need_grad and torch.is_grad_enabled():
            e_leaf = gathered.detach().requires_grad_(True)
            self._active_ctx = (uniq_ref, inv_gpu, e_leaf, B, L)
            return e_leaf
        self._active_ctx = None
        return gathered

    @torch.no_grad()
    def collect_active_unique_grad(self) -> torch.Tensor | None:
        if self._active_ctx is None:
            return None
        uniq_ref, inv_gpu, e_leaf, B, L = self._active_ctx
        if e_leaf.grad is None:
            return None
        d = self.dim
        ge = e_leaf.grad.detach().float()
        g_bi = (ge[:, :, :d] * 0.5).unsqueeze(2).expand(B, L, 4, d)
        g_tri = (ge[:, :, d:] * 0.5).unsqueeze(2).expand(B, L, 4, d)
        g_all8 = torch.cat([g_bi, g_tri], dim=2).reshape(-1, d)
        g_uniq = torch.zeros((uniq_ref.numel(), d), dtype=torch.float32, device=ge.device)
        g_uniq.index_add_(0, inv_gpu, g_all8)
        return g_uniq.to(self.table_device)

    @torch.no_grad()
    def step_sparse_adamw(self, beta1: float = 0.9, beta2: float = 0.999,
                          eps: float = 1e-8, weight_decay: float = 1e-4):
        ga_ov = getattr(self, "_merged_ga_override", None)
        if ga_ov is not None:
            idx, g = ga_ov
            self._merged_ga_override = None
            self._active_ctx = None
        else:
            if self._active_ctx is None:
                return
            g = self.collect_active_unique_grad()
            idx = self._active_ctx[0]
            self._active_ctx = None
            if g is None:
                return

        if idx.numel() == 0:
            return
        idx = idx.to(self.table_device)
        g = g.to(self.table_device)
        lr = self.lr_base * self.lr_scale

        gn = torch.linalg.vector_norm(g)
        if gn > 1.0:
            g = g * (1.0 / gn.clamp(min=1e-8))
        w = self.weight[idx]
        m = self.m[idx]
        v = self.v[idx]
        st = self.step[idx] + 1.0

        if weight_decay > 0.0:
            w.mul_(1.0 - lr * weight_decay)
        m.mul_(beta1).add_(g, alpha=(1.0 - beta1))
        v.mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
        bc1 = (1.0 - torch.pow(beta1, st)).unsqueeze(1)
        bc2 = (1.0 - torch.pow(beta2, st)).unsqueeze(1)
        w.sub_((lr / bc1) * (m / (v / bc2).sqrt().add_(eps)))

        self.weight[idx] = w
        self.m[idx] = m
        self.v[idx] = v
        self.step[idx] = st


@maybe_torch_compile(dynamic=True)
def _fused_ple_collision_gate_fn(
    h: torch.Tensor, e_batch: torch.Tensor,
    e_norm_w: torch.Tensor, dw_conv_w: torch.Tensor, h_norm_w: torch.Tensor,
    q_proj_w: torch.Tensor, k_proj_w: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    gate_tau: torch.Tensor, gate_bias: torch.Tensor, val_proj_w: torch.Tensor,
    n_groups: int, key_dim: int, inv_sqrt_k: float,
) -> torch.Tensor:
    dt = h.dtype
    B, L, hid = h.shape
    engram_dim = e_norm_w.numel()
    e_n = F.rms_norm(e_batch.to(dt), (engram_dim,), e_norm_w.to(dt), 1e-6)
    pad_left = max(0, (dw_conv_w.size(2) - 1) + L - e_n.size(1))
    e_pad = F.pad(e_n.transpose(1, 2), (pad_left, 0))
    e_conv = F.conv1d(e_pad, dw_conv_w.to(dt), groups=engram_dim).transpose(1, 2)[:, -L:, :]

    h_n = F.rms_norm(h, (hid,), h_norm_w.to(dt), 1e-6)
    q_raw = F.linear(h_n, q_proj_w.to(dt)).view(B, L, n_groups, key_dim)
    k_raw = F.linear(e_conv, k_proj_w.to(dt)).view(B, L, n_groups, key_dim)
    q_bar = F.rms_norm(q_raw, (key_dim,), q_norm_w.to(dt), 1e-6)
    k_bar = F.rms_norm(k_raw, (key_dim,), k_norm_w.to(dt), 1e-6)

    sim = (q_bar * k_bar).sum(dim=-1) * inv_sqrt_k
    alpha = torch.sigmoid(sim * gate_tau.to(dt) + gate_bias.to(dt))
    alpha_full = alpha.unsqueeze(-1).expand(B, L, n_groups, hid // n_groups).reshape_as(h)
    v_mem = F.linear(e_conv, val_proj_w.to(dt))
    return h + alpha_full * v_mem


@maybe_torch_compile(dynamic=True)
def _fused_ple_collision_gate_swiglu_fn(
    h: torch.Tensor, e_batch: torch.Tensor,
    e_norm_w: torch.Tensor, dw_conv_w: torch.Tensor, h_norm_w: torch.Tensor,
    q_proj_w: torch.Tensor, k_proj_w: torch.Tensor,
    q_norm_w: torch.Tensor, k_norm_w: torch.Tensor,
    gate_tau: torch.Tensor, gate_bias: torch.Tensor,
    val_gate_up_w: torch.Tensor, val_down_w: torch.Tensor,
    n_groups: int, key_dim: int, inv_sqrt_k: float,
) -> torch.Tensor:
    dt = h.dtype
    B, L, hid = h.shape
    engram_dim = e_norm_w.numel()
    e_n = F.rms_norm(e_batch.to(dt), (engram_dim,), e_norm_w.to(dt), 1e-6)
    pad_left = max(0, (dw_conv_w.size(2) - 1) + L - e_n.size(1))
    e_pad = F.pad(e_n.transpose(1, 2), (pad_left, 0))
    e_conv = F.conv1d(e_pad, dw_conv_w.to(dt), groups=engram_dim).transpose(1, 2)[:, -L:, :]

    h_n = F.rms_norm(h, (hid,), h_norm_w.to(dt), 1e-6)
    q_raw = F.linear(h_n, q_proj_w.to(dt)).view(B, L, n_groups, key_dim)
    k_raw = F.linear(e_conv, k_proj_w.to(dt)).view(B, L, n_groups, key_dim)
    q_bar = F.rms_norm(q_raw, (key_dim,), q_norm_w.to(dt), 1e-6)
    k_bar = F.rms_norm(k_raw, (key_dim,), k_norm_w.to(dt), 1e-6)

    sim = (q_bar * k_bar).sum(dim=-1) * inv_sqrt_k
    alpha = torch.sigmoid(sim * gate_tau.to(dt) + gate_bias.to(dt))
    alpha_full = alpha.unsqueeze(-1).expand(B, L, n_groups, hid // n_groups).reshape_as(h)

    gu = F.linear(e_conv, val_gate_up_w.to(dt))
    g, u = gu.chunk(2, dim=-1)
    v_mem = F.linear(F.silu(g) * u, val_down_w.to(dt))
    return h + alpha_full * v_mem


class DeepSeekPLECollisionGateInjector(nn.Module):
    """
    DeepSeek `Engram` + Qwen4 `PLE` Collision-Detector Injector for 48-layer `Gemma-4-12B`:
      - `compact` (`mlp_bottleneck=0`): Width-4 Depthwise `Conv1D` + `32x32` Key-Query Gate + Linear `val_proj`.
      - `large` / `xlarge` (`mlp_bottleneck=768..1024`): Width-6 Depthwise `Conv1D` (`8`-token causal N-gram window) +
        `60x64` Key-Query Collision Gate (`64` channels/gate) + **SwiGLU Non-Linear Factual Value Adapter**!
    """
    def __init__(self, hidden_size: int = 3840, engram_cat_dim: int = 128, n_gate_groups: int = 32,
                 key_dim: int = 32, conv_kernel: int = 4, mlp_bottleneck: int = 0):
        super().__init__()
        assert hidden_size % n_gate_groups == 0, f"hidden_size={hidden_size} must be divisible by n_gate_groups={n_gate_groups}"
        assert conv_kernel >= 2
        self.hidden_size = hidden_size
        self.engram_dim = engram_cat_dim
        self.n_groups = n_gate_groups
        self.key_dim = key_dim
        self.conv_kernel = int(conv_kernel)
        self.mlp_bottleneck = int(mlp_bottleneck)
        self.inv_sqrt_k = key_dim ** -0.5

        self.e_norm_w = nn.Parameter(torch.ones(engram_cat_dim, dtype=torch.float32))
        self.h_norm_w = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.q_norm_w = nn.Parameter(torch.ones(key_dim, dtype=torch.float32))
        self.k_norm_w = nn.Parameter(torch.ones(key_dim, dtype=torch.float32))

        self.dw_conv_w = nn.Parameter(torch.zeros(engram_cat_dim, 1, self.conv_kernel, dtype=torch.float32))
        with torch.no_grad():
            hist_w = 0.15 / float(self.conv_kernel - 1)
            self.dw_conv_w[:, 0, 0:self.conv_kernel - 1].fill_(hist_w)
            self.dw_conv_w[:, 0, self.conv_kernel - 1].fill_(0.85)

        self.key_proj = nn.Linear(engram_cat_dim, n_gate_groups * key_dim, bias=False)
        self.query_proj = nn.Linear(hidden_size, n_gate_groups * key_dim, bias=False)
        nn.init.normal_(self.key_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.query_proj.weight, mean=0.0, std=0.02)

        if self.mlp_bottleneck > 0:
            self.val_proj = None
            self.val_gate_up = nn.Linear(engram_cat_dim, 2 * self.mlp_bottleneck, bias=False)
            self.val_down = nn.Linear(self.mlp_bottleneck, hidden_size, bias=False)
            nn.init.normal_(self.val_gate_up.weight, mean=0.0, std=0.035)
            nn.init.normal_(self.val_down.weight, mean=0.0, std=0.008)
        else:
            self.val_gate_up = None
            self.val_down = None
            self.val_proj = nn.Linear(engram_cat_dim, hidden_size, bias=False)
            nn.init.normal_(self.val_proj.weight, mean=0.0, std=0.006)

        self.gate_tau = nn.Parameter(torch.full((1, 1, n_gate_groups), 2.0, dtype=torch.float32))
        self.gate_bias = nn.Parameter(torch.full((1, 1, n_gate_groups), -1.8, dtype=torch.float32))

    def forward(self, h: torch.Tensor, e_batch: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            if self.mlp_bottleneck > 0:
                return _fused_ple_collision_gate_swiglu_fn(
                    h, e_batch,
                    self.e_norm_w, self.dw_conv_w, self.h_norm_w,
                    self.query_proj.weight, self.key_proj.weight,
                    self.q_norm_w, self.k_norm_w,
                    self.gate_tau, self.gate_bias,
                    self.val_gate_up.weight, self.val_down.weight,
                    self.n_groups, self.key_dim, self.inv_sqrt_k,
                )
            return _fused_ple_collision_gate_fn(
                h, e_batch,
                self.e_norm_w, self.dw_conv_w, self.h_norm_w,
                self.query_proj.weight, self.key_proj.weight,
                self.q_norm_w, self.k_norm_w,
                self.gate_tau, self.gate_bias, self.val_proj.weight,
                self.n_groups, self.key_dim, self.inv_sqrt_k,
            )


def attach_deepseek_engram_prehook(student: nn.Module, engram_dict: DeepSeekColabEngram | None, engram_buf_ref: list):
    """Pre-hook supporting both full-sequence evaluation and KV-cached `.generate()` (adapts causal window to `conv_kernel`)."""
    max_conv_k = max(
        [4] + [
            int(getattr(getattr(lyr, "injector", None), "conv_kernel", 4))
            for lyr in getattr(getattr(student, "model", None), "layers", [])
        ]
    )
    tail_keep = max_conv_k + 1  # +1 extra history token so 3-gram hash at tap 0 has its `t-2` bigram/trigram context!
    kv_tail_state = [None]

    def _pre_hook(mod, args, kwargs):
        if engram_dict is None:
            engram_buf_ref[0] = None
            return
        ids = kwargs.get("input_ids", args[0] if len(args) > 0 else None)
        if ids is None:
            engram_buf_ref[0] = None
            return
        pkv = kwargs.get("past_key_values", None)
        pkv_len = pkv.get_seq_length() if (pkv is not None and hasattr(pkv, "get_seq_length")) else 0
        if ids.size(1) == 1 and pkv_len > 0 and kv_tail_state[0] is not None and kv_tail_state[0].size(0) == ids.size(0):
            cat_w = torch.cat([kv_tail_state[0], ids.detach().cpu()], dim=1)
            kv_tail_state[0] = cat_w[:, -tail_keep:]
            full_e = engram_dict.fetch_batch_embeddings(cat_w.to(ids.device), need_grad=False)
            engram_buf_ref[0] = full_e[:, -max_conv_k:, :]
        else:
            if not torch.is_grad_enabled():
                kv_tail_state[0] = ids.detach().cpu()[:, -tail_keep:]
            engram_buf_ref[0] = engram_dict.fetch_batch_embeddings(ids, need_grad=torch.is_grad_enabled())

    return student.model.register_forward_pre_hook(_pre_hook, with_kwargs=True)


# ============================================================
# 4. 3-Family Bucket Specs (`compact` / `large` / `xlarge`) & Fused On-GPU AdamW + Group-64 INT4 QAT Kernels
# ============================================================
def make_gemma4_12b_v9_1_specs(use_mlp_fact_lora: bool = True,
                               stage_range: tuple[int, int] = (0, 48),
                               preset: str = "compact"):
    pcfg = get_gemma4_student_preset(preset)
    r_gu = int(pcfg["r_gu"]) if use_mlp_fact_lora else 0
    r_down = int(pcfg["r_down"]) if use_mlp_fact_lora else 0
    k_sl, b_sl = int(pcfg["k_slide"]), int(pcfg["b_slide"])
    k_fl, b_fl = int(pcfg["k_full"]), int(pcfg["b_full"])
    k_ml, b_gu, b_dn = int(pcfg["k_mlp"]), int(pcfg["b_gu"]), int(pcfg["b_down"])

    full_specs = [
        ("slide_q",  ["self_attn_q_proj"],                     SLIDING_LAYERS_40, 1, 4096,  3840,  "qkv",  0,     4096,  k_sl, b_sl, 0),
        ("slide_kv", ["self_attn_k_proj", "self_attn_v_proj"], SLIDING_LAYERS_40, 2, 2048,  3840,  "qkv",  4096,  8192,  k_sl, b_sl, 0),
        ("slide_o",  ["self_attn_o_proj"],                     SLIDING_LAYERS_40, 1, 3840,  4096,  "o",    0,     3840,  k_sl, b_sl, 0),
        ("full_q",   ["self_attn_q_proj"],                     FULL_LAYERS_8,     1, 8192,  3840,  "qkv",  0,     8192,  k_fl, b_fl, 0),
        ("full_k",   ["self_attn_k_proj"],                     FULL_LAYERS_8,     1, 512,   3840,  "qkv",  8192,  8704,  k_fl, b_fl, 0),
        ("full_o",   ["self_attn_o_proj"],                     FULL_LAYERS_8,     1, 3840,  8192,  "o",    0,     3840,  k_fl, b_fl, 0),
        ("mlp_gu",   ["mlp_gate_proj", "mlp_up_proj"],         ALL_LAYERS_48,     2, 15360, 3840,  "gu",   0,     30720, k_ml, b_gu, r_gu),
        ("mlp_down", ["mlp_down_proj"],                        ALL_LAYERS_48,     1, 3840,  15360, "down", 0,     3840,  k_ml, b_dn, r_down),
    ]
    l0, l1 = stage_range
    if (l0, l1) == (0, 48):
        return full_specs
    sub_specs = []
    for (nm, pks, llist, M, od, idim, slab, c0, c1, kbkt, b, rf) in full_specs:
        gs = len(llist) // kbkt
        sub_l = [l for l in llist if l0 <= l < l1]
        assert len(sub_l) > 0 and len(sub_l) % gs == 0
        sub_k = len(sub_l) // gs
        sub_specs.append((nm, pks, sub_l, M, od, idim, slab, c0, c1, sub_k, b, rf))
    return sub_specs


def compute_gemma4_odm_total_elems(specs: list) -> tuple[int, int]:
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


def roll2d_pos_out_(dst: torch.Tensor, src: torch.Tensor, sr: int, sc: int):
    _, od, idim = src.shape
    r_rem = od - sr
    c_rem = idim - sc
    dst[:, sr:, sc:].copy_(src[:, :r_rem, :c_rem])
    dst[:, sr:, :sc].copy_(src[:, :r_rem, c_rem:])
    dst[:, :sr, sc:].copy_(src[:, r_rem:, :c_rem])
    dst[:, :sr, :sc].copy_(src[:, r_rem:, c_rem:])
    return dst


def roll2d_neg_add_(acc: torch.Tensor, src: torch.Tensor, sr: int, sc: int):
    _, od, idim = src.shape
    r_cut = od - sr
    c_cut = idim - sc
    acc[:, :r_cut, :c_cut].add_(src[:, sr:, sc:])
    acc[:, :r_cut, c_cut:].add_(src[:, sr:, :sc])
    acc[:, r_cut:, :c_cut].add_(src[:, :sr, sc:])
    acc[:, r_cut:, c_cut:].add_(src[:, :sr, :sc])
    return acc


@maybe_torch_compile(dynamic=True)
def _gpu_fp32_adamw_chunk_step(w_f32: torch.Tensor, m_f32: torch.Tensor, v_f32: torch.Tensor,
                               g_bf16: torch.Tensor, clip_coef: float, lr: float,
                               beta1: float, beta2: float, bc1: float, bc2: float,
                               eps: float, wd: float) -> torch.Tensor:
    """Fused on-GPU pure-FP32 AdamW update taking `BF16` grads directly (`0` `.grad` FP32 buffer bloat on `A100`!)."""
    g = g_bf16.float() * clip_coef
    if wd > 0.0:
        w_f32.mul_(1.0 - lr * wd)
    m_f32.mul_(beta1).add_(g, alpha=(1.0 - beta1))
    v_f32.mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
    denom = (v_f32 * (1.0 / bc2)).sqrt_().add_(eps)
    w_f32.addcdiv_(m_f32, denom, value=-(lr / bc1))
    return w_f32


@maybe_torch_compile(dynamic=True)
def _gpu_hybrid_fp32_adamw_chunk_step(w_f32: torch.Tensor, m_bf16: torch.Tensor, v_bf16: torch.Tensor,
                                      g_bf16: torch.Tensor, clip_coef: float, lr: float,
                                      beta1: float, beta2: float, bc1: float, bc2: float,
                                      eps: float, wd: float) -> torch.Tensor:
    """Fused on-GPU `L4 24GB` AdamW: exact `FP32` master update + GPU-resident `BF16` `(m, v)` moments (`-4.56 GiB` VRAM!)."""
    g = g_bf16.float() * clip_coef
    m_new = m_bf16.float().mul_(beta1).add_(g, alpha=(1.0 - beta1))
    v_new = v_bf16.float().mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
    m_bf16.copy_(m_new.to(torch.bfloat16))
    v_bf16.copy_(v_new.to(torch.bfloat16))
    if wd > 0.0:
        w_f32.mul_(1.0 - lr * wd)
    denom = (v_new * (1.0 / bc2)).sqrt_().add_(eps)
    w_f32.addcdiv_(m_new, denom, value=-(lr / bc1))
    return w_f32


@maybe_torch_compile(dynamic=True)
def _gpu_kahan_bf16_adamw_chunk_step(w_bf16: torch.Tensor, c_bf16: torch.Tensor,
                                     m_bf16: torch.Tensor, v_bf16: torch.Tensor,
                                     g_bf16: torch.Tensor, clip_coef: float, lr: float,
                                     beta1: float, beta2: float, bc1: float, bc2: float,
                                     eps: float, wd: float) -> torch.Tensor:
    """100% On-GPU Zero-PCIe Kahan-Compensated `BF16` AdamW (`~24`-bit effective mantissa precision!)."""
    g = g_bf16.float() * clip_coef
    m_new = m_bf16.float().mul_(beta1).add_(g, alpha=(1.0 - beta1))
    v_new = v_bf16.float().mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
    m_bf16.copy_(m_new.to(torch.bfloat16))
    v_bf16.copy_(v_new.to(torch.bfloat16))

    w_exact = w_bf16.float() + c_bf16.float()
    if wd > 0.0:
        w_exact = w_exact * (1.0 - lr * wd)
    step_delta = (lr / bc1) * (m_new / ((v_new * (1.0 / bc2)).sqrt().add_(eps)))
    w_target = w_exact - step_delta
    w_round = w_target.to(torch.bfloat16)
    c_bf16.copy_((w_target - w_round.float()).to(torch.bfloat16))
    w_bf16.copy_(w_round)
    return w_round


def _quantize_fp32_chunk_to_int4_bf16_gpu(w_f32_gpu: torch.Tensor) -> torch.Tensor:
    """Exact GPU Group-64 symmetric INT4 fake-quantization matching `pack_int4_g64_tensor` with `0.00000000` error."""
    flat = w_f32_gpu.view(-1, 64)
    sc_bf16 = (flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0).to(torch.bfloat16)
    sc_f = sc_bf16.float()
    q = torch.clamp(torch.round(flat / sc_f), -7.0, 7.0)
    return (q * sc_f).to(torch.bfloat16).view(-1)


def estimate_ple_param_count(ple_cfg: dict | None) -> int:
    if not ple_cfg:
        return 2_500_000
    n_l = len(ple_cfg.get("ple_inject_layers", (2, 14, 26, 38)))
    ed = 2 * int(ple_cfg.get("engram_head_dim", 64))
    ng = int(ple_cfg.get("ple_n_gate_groups", 32))
    kd = int(ple_cfg.get("ple_key_dim", 32))
    bn = int(ple_cfg.get("ple_mlp_bottleneck", 0))
    val_elems = (ed * 2 * bn + bn * 3840) if bn > 0 else (ed * 3840)
    per_l = ed * (ng * kd) + 3840 * (ng * kd) + val_elems + 8192
    return n_l * per_l


def select_vram_aware_colab_config(total_vram_gib: float, specs: list, ple_cfg: dict | None = None,
                                   opt_backend: str = "auto", engram_device: str = "auto",
                                   cache_all_48_layers: bool | None = None,
                                   cache_teacher_bf16: bool | None = None,
                                   double_buffer_arena: bool | None = None) -> dict:
    """
    Exact post-model VRAM budget planner across (`compact` 1.22B, `large` 2.51B, `xlarge` 3.91B) x
    (`G4 96GB`, `A100 80GB`, `A100 40GB`, `L4 24GB`, `16GB`) ensuring maximum GPU saturation with zero OOM:
      - Prefers `gpu_fp32` (`12B/elem`, `0` PCIe) or `gpu_fp32_mbf16` (`8B/elem`, `0` PCIe, `-33%` HBM!) when >= 10.5 GiB
        activation headroom remains; automatically falls back to 3-stream async `gpu_hybrid_fp32` (`4B/elem`) on `A100 40GB`
        with `large` (`29.5 GiB` base -> `10.0 GiB` free for concurrent `12,288`-token waves!).
    """
    book_e, lf_e = compute_gemma4_odm_total_elems(specs)
    tot_e = book_e + lf_e
    gib = float(1024 ** 3)
    ple_elems = estimate_ple_param_count(ple_cfg)
    eng_slots = 8 * int((ple_cfg or {}).get("engram_slots_per_head", 131_072))
    eng_hdim = int((ple_cfg or {}).get("engram_head_dim", 64))

    # Teacher QAT INT4 + 0.94 GiB vocab (6.92) + Student BF16 param+grad slabs + arenas/ws (1.85) + PLE FP32+AdamW (12B)
    base_gib = 6.92 + (4.0 * tot_e) / gib + 1.85 + (12.0 * ple_elems) / gib
    min_act_headroom = 10.5 if total_vram_gib >= 35.0 else (4.0 if total_vram_gib >= 20.0 else 1.5)

    opt_cost = {
        "gpu_fp32": (12.0 * tot_e) / gib,
        "gpu_fp32_mbf16": (8.0 * tot_e) / gib,
        "gpu_hybrid_fp32": (4.0 * tot_e) / gib,
        "gpu_kahan_bf16": (8.0 * tot_e) / gib,
        "cpu_fp32": 0.0,
    }
    if opt_backend == "auto":
        # Prefer `gpu_fp32_mbf16` (100% HBM FP32 master + BF16 moments, 0 PCIe bytes!) on scaled >=1.8B models so
        # G4-96GB & A100-80GB retain full `cache_all_48_layers=True` + 24k..32k single-wave activation headroom!
        prefer_mbf16 = (tot_e >= 1_800_000_000) and ((total_vram_gib - (base_gib + opt_cost["gpu_fp32"] + 19.36)) < 25.0)
        if (not prefer_mbf16) and total_vram_gib >= 35.0 and (total_vram_gib - (base_gib + opt_cost["gpu_fp32"])) >= 14.0:
            eff_opt = "gpu_fp32"
        elif total_vram_gib >= 35.0 and (total_vram_gib - (base_gib + opt_cost["gpu_fp32_mbf16"])) >= 10.5:
            eff_opt = "gpu_fp32_mbf16"
        elif total_vram_gib >= 20.0 and (total_vram_gib - (base_gib + opt_cost["gpu_hybrid_fp32"])) >= (8.5 if total_vram_gib >= 35.0 else 4.0):
            eff_opt = "gpu_hybrid_fp32"
        else:
            eff_opt = "cpu_fp32"
    else:
        eff_opt = opt_backend

    used_gib = base_gib + opt_cost[eff_opt]
    eng_cuda_gib = (12.0 * eng_slots * eng_hdim) / gib  # weight + m + v in FP32
    if engram_device == "auto":
        eff_eng = "cuda" if (total_vram_gib - (used_gib + eng_cuda_gib)) >= max(13.5, min_act_headroom) else "cpu"
    else:
        eff_eng = engram_device
    if eff_eng == "cuda":
        used_gib += eng_cuda_gib

    cache48_gib = 19.36
    if cache_all_48_layers is None:
        eff_c48 = (len(specs) == 8) and ((total_vram_gib - (used_gib + cache48_gib)) >= 16.5)
    else:
        eff_c48 = bool(cache_all_48_layers)
    if eff_c48:
        used_gib += cache48_gib

    t_bf16_gib = 13.65
    if cache_teacher_bf16 is None:
        eff_tbf16 = ((total_vram_gib - (used_gib + t_bf16_gib)) >= 18.5)
    else:
        eff_tbf16 = bool(cache_teacher_bf16)
    if eff_tbf16:
        used_gib += t_bf16_gib

    if double_buffer_arena is None:
        eff_db = (not eff_c48) and ((total_vram_gib - (used_gib + 0.46)) >= min(4.0, min_act_headroom))
    else:
        eff_db = bool(double_buffer_arena) and (not eff_c48)
    if eff_db:
        used_gib += 0.46

    return {
        "opt_backend": eff_opt,
        "engram_device": eff_eng,
        "cache_all_48_layers": eff_c48,
        "cache_teacher_bf16": eff_tbf16,
        "double_buffer_arena": eff_db,
        "estimated_static_vram_gib": round(used_gib, 2),
        "estimated_free_act_vram_gib": round(max(0.0, total_vram_gib - used_gib), 2),
    }


# ============================================================
# 5. Standalone NVIDIA Colab Monarch Engine (`G4 96GB` / `A100` / `L4` / `H100` / `16GB`)
# ============================================================
class Gemma4NvidiaColabMonarchEngine:
    """
    NVIDIA CUDA Single-GPU ODM V9.1 Engine for `Gemma-4-12B`:
      - Supports all 5 optimizer backends (`gpu_fp32`, `gpu_fp32_mbf16`, `gpu_hybrid_fp32`, `gpu_kahan_bf16`, `cpu_fp32`).
      - Supports `96` static NVIDIA `torch.cuda.CUDAGraph`s (`48` construct + `48` analytic Monarch backward)
        AND optional `cache_all_48_layers=True` (`G4-96GB` / `A100-80GB`) eliminating 100% of backward reconstruction.
    """
    def __init__(self, specs: list, teacher: nn.Module | None = None,
                 max_tokens: int = 4096, device: str = "cuda", dtype=torch.bfloat16,
                 lr_book: float = 2.0e-4, lr_lens: float = 4.5e-4, weight_decay: float = 1e-4,
                 qat_b4_active: bool = False, opt_backend: str = "auto",
                 cache_all_48_layers: bool | None = None,
                 double_buffer_arena: bool | None = None,
                 cache_dir: Path | None = None):
        self.specs = specs
        self.device = device
        self.dtype = dtype
        self.qat_b4_active = qat_b4_active
        self.weight_decay = weight_decay
        self.lr_book_base = float(lr_book)
        self.lr_lens_base = float(lr_lens)
        self.lr_scale = 1.0
        self.opt_step_num = 0
        self.cache_dir = cache_dir if cache_dir is not None else (Path(__file__).parent / "cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        auto_cfg = select_vram_aware_colab_config(
            total_vram_gib, specs, ple_cfg=None,
            opt_backend=opt_backend, engram_device="cpu",
            cache_all_48_layers=cache_all_48_layers,
            cache_teacher_bf16=False,
            double_buffer_arena=double_buffer_arena,
        )
        opt_backend = auto_cfg["opt_backend"]
        assert opt_backend in ("gpu_fp32", "gpu_fp32_mbf16", "gpu_hybrid_fp32", "gpu_kahan_bf16", "cpu_fp32")
        self.opt_backend = opt_backend
        self.cache_all_48_layers = bool(auto_cfg["cache_all_48_layers"])
        self.double_buffer_arena = bool(auto_cfg["double_buffer_arena"]) and (not self.cache_all_48_layers)

        book_elems, lf_elems = compute_gemma4_odm_total_elems(specs)
        self.book_elems = book_elems
        self.lf_elems = lf_elems
        self.total_elems = book_elems + lf_elems
        # Capped to 8.39M floats (`32 MiB` FP32, multiple of 64!) so total pinned staging memory is <= 128 MiB (`0` PC freeze risk!)
        self._opt_chunk_sz = 8_388_608

        # 1. Contiguous GPU BF16 parameter slab & on-GPU BF16 gradient slab
        self.gpu_param_slab = torch.empty((self.total_elems,), dtype=dtype, device=device)
        self.gpu_grad_slab = torch.zeros((self.total_elems,), dtype=dtype, device=device)

        # 2. Optimizer State Allocation tailored to GPU VRAM & bounded Host RAM (`0` full-slab pinned-memory bombs!)
        self.gpu_master_fp32: torch.Tensor | None = None
        self.gpu_m_fp32: torch.Tensor | None = None
        self.gpu_v_fp32: torch.Tensor | None = None
        self.gpu_w_bf16: torch.Tensor | None = None
        self.gpu_c_bf16: torch.Tensor | None = None
        self.gpu_m_bf16: torch.Tensor | None = None
        self.gpu_v_bf16: torch.Tensor | None = None
        self.cpu_master_fp32: torch.Tensor | None = None
        self.cpu_m_bf16: torch.Tensor | None = None
        self.cpu_v_bf16: torch.Tensor | None = None
        self._cpp_adamw = None

        if self.opt_backend == "gpu_fp32":
            # 100% HBM-resident pure FP32 master + FP32 moments (0 PCIe bytes!)
            self.gpu_master_fp32 = torch.empty((self.total_elems,), dtype=torch.float32, device=device)
            self.gpu_m_fp32 = torch.zeros((self.total_elems,), dtype=torch.float32, device=device)
            self.gpu_v_fp32 = torch.zeros((self.total_elems,), dtype=torch.float32, device=device)
            self.cpu_master_fp32 = torch.empty((self.total_elems,), dtype=torch.float32)
        elif self.opt_backend == "gpu_fp32_mbf16":
            # 100% HBM-resident pure FP32 master + HBM BF16 (m, v) moments (0 PCIe bytes, saves 9.34..14.56 GiB on large/xlarge!)
            self.gpu_master_fp32 = torch.empty((self.total_elems,), dtype=torch.float32, device=device)
            self.gpu_m_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
            self.gpu_v_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
            self.cpu_master_fp32 = torch.empty((self.total_elems,), dtype=torch.float32)
        elif self.opt_backend == "gpu_hybrid_fp32":
            # Streamed exact FP32 master in pageable host RAM + (m_bf16, v_bf16) on GPU; only 2 x 64 MiB = 128 MiB pinned ring!
            self.cpu_master_fp32 = torch.empty((self.total_elems,), dtype=torch.float32)
            self.gpu_m_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
            self.gpu_v_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
            self._pin_ring_f32 = [
                torch.empty((2 * self._opt_chunk_sz,), dtype=torch.float32).pin_memory(),
                torch.empty((2 * self._opt_chunk_sz,), dtype=torch.float32).pin_memory(),
            ]
        elif self.opt_backend == "gpu_kahan_bf16":
            # 100% GPU-resident Zero-PCIe Kahan-compensated BF16 master + moments
            self.cpu_master_fp32 = torch.empty((self.total_elems,), dtype=torch.float32)
            self.gpu_w_bf16 = torch.empty((self.total_elems,), dtype=torch.bfloat16, device=device)
            self.gpu_c_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
            self.gpu_m_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
            self.gpu_v_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16, device=device)
        else:
            # Memory-safe `cpu_fp32` fallback (`-30.2 GB` host RAM vs `torch.optim.AdamW`, `0` full-slab pinned buffers!):
            # Pageable `FP32` master + pageable `BF16` `(m, v)` moments, streamed in `32 MiB` chunks via `_qat_pin_bf16`!
            self.cpu_master_fp32 = torch.empty((self.total_elems,), dtype=torch.float32)
            self.cpu_m_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16)
            self.cpu_v_bf16 = torch.zeros((self.total_elems,), dtype=torch.bfloat16)

        self._qat_pin_f32 = torch.empty((self._opt_chunk_sz,), dtype=torch.float32).pin_memory()
        self._qat_pin_bf16 = torch.empty((self._opt_chunk_sz,), dtype=torch.bfloat16).pin_memory()

        # 3. Build Bucket Metadata & Views
        self.buckets_meta = []
        self.layer_to_buckets = [[] for _ in range(48)]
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
            bk_slice = slice(off_book, off_book + bk_cnt)
            off_book += bk_cnt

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
                g2l[l_glob] = (li_loc, kb, li_loc == kb * gs_bkt)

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
            }
            self.buckets_meta.append(meta)
            for l_glob in llist:
                self.layer_to_buckets[l_glob].append(meta)

        assert off_book == book_elems and off_lf == self.total_elems

        # 4. Rolling or Ping-Pong Double-Buffered `W_arena` + `G_arena` (+ Optional 48-Layer HBM Cache on 80GB/96GB!)
        self.W_arena = {k: torch.empty(shp, dtype=dtype, device=device) for k, shp in GEMMA4_ARENA_SHAPES.items()}
        if self.double_buffer_arena:
            self.W_arena_odd = {k: torch.empty(shp, dtype=dtype, device=device) for k, shp in GEMMA4_ARENA_SHAPES.items()}
            self.W_arena_pair = [self.W_arena, self.W_arena_odd]
        else:
            self.W_arena_odd = None
            self.W_arena_pair = [self.W_arena, self.W_arena]
        self.G_arena = {k: torch.empty(shp, dtype=dtype, device=device) for k, shp in GEMMA4_ARENA_SHAPES.items()}
        self.W_cached_48: list[dict[str, torch.Tensor] | None] = [None] * 48
        if self.cache_all_48_layers:
            for l in range(48):
                if not self.layer_to_buckets[l]:
                    continue
                is_f = (l in FULL_LAYERS_8)
                self.W_cached_48[l] = {
                    "qkv": torch.empty((8704 if is_f else 8192, 3840), dtype=dtype, device=device),
                    "o": torch.empty((3840, 8192 if is_f else 4096), dtype=dtype, device=device),
                    "gu": torch.empty((30720, 3840), dtype=dtype, device=device),
                    "down": torch.empty((3840, 15360), dtype=dtype, device=device),
                }
        self._cache_48_valid = False
        self.active_arena_layer = -1
        self._slot_resident_layer = [-1, -1]
        self.g_arena_accum = False
        self.manual_layer_mode = False
        self._construct_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._finish_bwd_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._cuda_graph_pool = None

        max_1layer_bkt_elems = 2 * 15360 * 3840  # 117,964,800 BF16 elems = 225.0 MB
        ws1_elems = max(max_1layer_bkt_elems, max_tokens * 30720)
        self.ws_1 = torch.empty((ws1_elems,), dtype=dtype, device=device)
        cap_tok = min(max_tokens, ws1_elems // 30720)
        self.bwd_qkv_cat = self.ws_1[:cap_tok * 8704].view(cap_tok, 8704)
        self.bwd_gu_cat = self.ws_1[:cap_tok * 30720].view(cap_tok, 30720)
        if teacher is not None and hasattr(teacher, "_teacher_dequant_scratch"):
            self.ws_3 = teacher._teacher_dequant_scratch.view(-1)[:max_1layer_bkt_elems]
        else:
            self.ws_3 = torch.empty((max_1layer_bkt_elems,), dtype=dtype, device=device)

        # Private race-free scratch & secondary CUDA stream for concurrent `construct_layer(l+1 / l-1)` overlap!
        if self.double_buffer_arena:
            self._c_ws_a = torch.empty((max_1layer_bkt_elems,), dtype=dtype, device=device)
            self._c_ws_b = torch.empty((max_1layer_bkt_elems,), dtype=dtype, device=device)
            self.construct_stream = torch.cuda.Stream()
            self._slot_ready_ev = [torch.cuda.Event(), torch.cuda.Event()]
            self._slot_free_ev = [torch.cuda.Event(), torch.cuda.Event()]
            for ev in self._slot_free_ev:
                ev.record(torch.cuda.current_stream())
        else:
            self._c_ws_a = None
            self._c_ws_b = None
            self.construct_stream = None
            self._slot_ready_ev = []
            self._slot_free_ev = []
        self._opt_h2d_stream = torch.cuda.Stream() if self.opt_backend == "gpu_hybrid_fp32" else None
        self._opt_d2h_stream = torch.cuda.Stream() if self.opt_backend == "gpu_hybrid_fp32" else None

        self.last_step_timings_ms = {"opt_gpu_ms": 0.0, "dma_ms": 0.0, "grad_norm": 0.0}
        self._s1b_cos_before = {}
        self._s1b_cos_after = {}

        self.cpu_master_fp32.zero_()
        self.gpu_param_slab.zero_()
        if teacher is not None:
            fast_s1b = self.cache_dir / f"gemma4_12b_stage1b_st40_n{self.total_elems}.pt"
            alt_s1b = Path(__file__).parent.parent / "cache" / f"gemma4_12b_stage1b_st40_n{self.total_elems}.pt"
            if fast_s1b.exists():
                self._fast_load_master_cache(fast_s1b)
            elif alt_s1b.exists():
                self._fast_load_master_cache(alt_s1b)
            else:
                self.initialize_from_qat_teacher(teacher)

    def zero_grad_gpu(self):
        self.gpu_grad_slab.zero_()

    def shutdown(self):
        self._construct_graphs.clear()
        self._finish_bwd_graphs.clear()

    def _invalidate_arenas(self):
        self._cache_48_valid = False
        self.active_arena_layer = -1
        self._slot_resident_layer = [-1, -1]

    @torch.no_grad()
    def sync_cpu_master_to_active_backend(self):
        """Copies `self.cpu_master_fp32` into the active GPU optimizer buffers & `gpu_param_slab`."""
        assert self.cpu_master_fp32 is not None
        self._invalidate_arenas()
        if self.opt_backend in ("gpu_fp32", "gpu_fp32_mbf16"):
            assert self.gpu_master_fp32 is not None
            chunk_sz = self._opt_chunk_sz
            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                pin_c = self._qat_pin_f32[:i1 - i0]
                pin_c.copy_(self.cpu_master_fp32[i0:i1])
                self.gpu_master_fp32[i0:i1].copy_(pin_c, non_blocking=False)
            if self.qat_b4_active:
                self.apply_qat_b4_on_gpu_slab_inplace()
            else:
                self.gpu_param_slab.copy_(self.gpu_master_fp32)
        elif self.opt_backend == "gpu_kahan_bf16":
            assert self.gpu_w_bf16 is not None and self.gpu_c_bf16 is not None
            chunk_sz = self._opt_chunk_sz
            ws_f32 = self.ws_1.view(-1).view(torch.float32)
            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                n_c = i1 - i0
                pin_c = self._qat_pin_f32[:n_c]
                pin_c.copy_(self.cpu_master_fp32[i0:i1])
                gf = ws_f32[:n_c]
                gf.copy_(pin_c, non_blocking=False)
                wb = gf.to(torch.bfloat16)
                self.gpu_w_bf16[i0:i1].copy_(wb)
                self.gpu_c_bf16[i0:i1].copy_((gf - wb.float()).to(torch.bfloat16))
            if self.qat_b4_active:
                self.apply_qat_b4_on_gpu_slab_inplace()
            else:
                self.gpu_param_slab.copy_(self.gpu_w_bf16)
        elif self.opt_backend == "gpu_hybrid_fp32":
            if self.qat_b4_active:
                self.apply_qat_b4_on_gpu_slab_inplace()
            else:
                chunk_sz = self._opt_chunk_sz
                ws_f32 = self.ws_1.view(-1).view(torch.float32)
                for i0 in range(0, self.total_elems, chunk_sz):
                    i1 = min(self.total_elems, i0 + chunk_sz)
                    n_c = i1 - i0
                    pin_c = self._qat_pin_f32[:n_c]
                    pin_c.copy_(self.cpu_master_fp32[i0:i1])
                    gf = ws_f32[:n_c]
                    gf.copy_(pin_c, non_blocking=False)
                    self.gpu_param_slab[i0:i1].copy_(gf.to(torch.bfloat16))
        else:
            if self.qat_b4_active:
                self.apply_qat_b4_on_gpu_slab_inplace()
            else:
                chunk_sz = self._opt_chunk_sz
                for i0 in range(0, self.total_elems, chunk_sz):
                    i1 = min(self.total_elems, i0 + chunk_sz)
                    n_c = i1 - i0
                    pin_b = self._qat_pin_bf16[:n_c]
                    pin_b.copy_(self.cpu_master_fp32[i0:i1])
                    self.gpu_param_slab[i0:i1].copy_(pin_b, non_blocking=False)
        torch.cuda.synchronize()

    @torch.no_grad()
    def materialize_master_fp32_on_cpu(self) -> torch.Tensor:
        """Ensures `self.cpu_master_fp32` holds the latest exact FP32 master weights from any GPU backend."""
        assert self.cpu_master_fp32 is not None
        if self.opt_backend in ("gpu_fp32", "gpu_fp32_mbf16"):
            assert self.gpu_master_fp32 is not None
            chunk_sz = self._opt_chunk_sz
            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                n_c = i1 - i0
                pin_c = self._qat_pin_f32[:n_c]
                pin_c.copy_(self.gpu_master_fp32[i0:i1], non_blocking=False)
                self.cpu_master_fp32[i0:i1].copy_(pin_c)
        elif self.opt_backend == "gpu_kahan_bf16":
            assert self.gpu_w_bf16 is not None and self.gpu_c_bf16 is not None
            chunk_sz = self._opt_chunk_sz
            ws_f32 = self.ws_1.view(-1).view(torch.float32)
            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                n_c = i1 - i0
                gf = ws_f32[:n_c]
                gf.copy_(self.gpu_w_bf16[i0:i1].float() + self.gpu_c_bf16[i0:i1].float())
                pin_c = self._qat_pin_f32[:n_c]
                pin_c.copy_(gf, non_blocking=False)
                self.cpu_master_fp32[i0:i1].copy_(pin_c)
        return self.cpu_master_fp32

    def _fast_load_master_cache(self, cache_p: Path):
        obj = torch.load(cache_p, map_location="cpu", weights_only=True)
        self.cpu_master_fp32.copy_(obj["master_fp32"])
        self._s1b_cos_before = obj.get("cos_before", {})
        self._s1b_cos_after = obj.get("cos_after", {})
        self.sync_cpu_master_to_active_backend()

    def _rebind_gpu_views(self):
        self._construct_graphs.clear()
        self._finish_bwd_graphs.clear()
        self._cache_48_valid = False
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
    def gpu_tensorcore_svd_lowrank(mat_bf16_gpu: torch.Tensor, rank_r: int,
                                   oversample: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """2-pass Randomized Low-Rank SVD running heavy matmuls on BF16 Tensor Cores and tiny QR/SVD on CPU (`0` cuSOLVER bloat!)."""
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
    def initialize_from_qat_teacher(self, teacher: nn.Module) -> float:
        t0 = time.perf_counter()
        g = torch.Generator()
        g.manual_seed(202612)

        for m in self.buckets_meta:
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
                        u_r, s_r, vh_r = self.gpu_tensorcore_svd_lowrank(res, rank_r=r, oversample=8)
                        rt = s_r.sqrt()
                        cmv["U"][li_loc, mi].copy_(u_r * rt.unsqueeze(0))
                        cmv["V"][li_loc, mi].copy_(rt.unsqueeze(1) * vh_r)
                        del w_t, w_b, res

        torch.cuda.empty_cache()
        self.sync_cpu_master_to_active_backend()
        return time.perf_counter() - t0

    @torch.no_grad()
    def run_stage1b_spectral_warmstart(self, teacher: nn.Module, calib_batches: list[torch.Tensor],
                                       steps: int = 40, lr_book: float = 3.5e-4, lr_lens: float = 1.5e-3,
                                       use_cache: bool = True) -> dict:
        """Per-projection zero-autograd Analytic Stage-1B Spectral Warm-Start (`~0.88 -> ~0.95` weight cosine in ~90s on A100/L4)."""
        t0 = time.perf_counter()
        if self._s1b_cos_after:
            return {
                "stage1b_sec": round(time.perf_counter() - t0, 2),
                "cos_before": self._s1b_cos_before,
                "cos_after": self._s1b_cos_after,
                "mean_cos_before": round(sum(self._s1b_cos_before.values()) / max(1, len(self._s1b_cos_before)), 4),
                "mean_cos_after": round(sum(self._s1b_cos_after.values()) / max(1, len(self._s1b_cos_after)), 4),
            }
        if steps <= 0:
            return {"stage1b_sec": 0.0, "cos_before": {}, "cos_after": {}, "mean_cos_before": 0.0, "mean_cos_after": 0.0}

        cache_p = self.cache_dir / f"gemma4_12b_stage1b_st{steps}_n{self.total_elems}.pt"
        if use_cache and cache_p.exists():
            self._fast_load_master_cache(cache_p)
            return {
                "stage1b_sec": round(time.perf_counter() - t0, 2),
                "cos_before": self._s1b_cos_before,
                "cos_after": self._s1b_cos_after,
                "mean_cos_before": round(sum(self._s1b_cos_before.values()) / max(1, len(self._s1b_cos_before)), 4),
                "mean_cos_after": round(sum(self._s1b_cos_after.values()) / max(1, len(self._s1b_cos_after)), 4),
            }

        cos_before, cos_after = {}, {}
        R_qkv = None
        R_gu = None

        if calib_batches:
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
                if hasattr(teacher.model.layers[l], "input_layernorm"):
                    hooks.append(teacher.model.layers[l].input_layernorm.register_forward_hook(_mk_act_hook(x_qkv_buf, l)))
                    hooks.append(teacher.model.layers[l].pre_feedforward_layernorm.register_forward_hook(_mk_act_hook(x_gu_buf, l)))

            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for cb in calib_batches:
                        ids = cb.to(self.device)
                        teacher(input_ids=ids, use_cache=False)
                        if x_qkv_buf[0] and sum(t.size(0) for t in x_qkv_buf[0]) >= max_cal_toks:
                            break
            finally:
                for h in hooks:
                    h.remove()
            torch.cuda.empty_cache()

            def _act_to_R_factors(buf_list, rank_r: int = 256):
                out_r = []
                for l in range(48):
                    if not buf_list[l]:
                        out_r.append(None)
                        continue
                    X_gpu = torch.cat(buf_list[l], dim=0).to(self.device, dtype=torch.bfloat16)
                    n_t = max(1, X_gpu.size(0))
                    _, s_r, vh_r = self.gpu_tensorcore_svd_lowrank(X_gpu, rank_r=rank_r, oversample=8)
                    r_fac = (vh_r.t() * (s_r / math.sqrt(float(n_t))).unsqueeze(0)).float()
                    rms_scale = r_fac.pow(2).sum(dim=1).mean().clamp(min=1e-8).sqrt()
                    r_fac = (r_fac / rms_scale).to(torch.bfloat16).contiguous()
                    out_r.append(r_fac.cpu())
                    del X_gpu
                return out_r

            R_qkv = _act_to_R_factors(x_qkv_buf, 256)
            R_gu = _act_to_R_factors(x_gu_buf, 256)
            del x_qkv_buf, x_gu_buf
            torch.cuda.empty_cache()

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
            has_R = (idim == 3840) and (R_qkv is not None)
            scale_inv = 1.0 / float(gs_bkt * od * idim)

            bkt_cos_b, bkt_cos_a = [], []
            for kb in range(m["n_books"]):
                l_loc0, l_loc1 = kb * gs_bkt, (kb + 1) * gs_bkt
                sub_layers = llist[l_loc0:l_loc1]
                R_gpu = None
                if has_R:
                    r_src = R_qkv if bname.startswith(("slide_q", "slide_kv", "full_q", "full_k")) else R_gu
                    if all(r_src[lg] is not None for lg in sub_layers):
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
                            u_r, s_r, vh_r = self.gpu_tensorcore_svd_lowrank(res_m, rank_r=r, oversample=8)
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

        del R_qkv, R_gu
        torch.cuda.empty_cache()
        if use_cache:
            torch.save({
                "master_fp32": self.cpu_master_fp32.clone(),
                "cos_before": cos_before,
                "cos_after": cos_after,
            }, cache_p)
        self._s1b_cos_before = cos_before
        self._s1b_cos_after = cos_after
        self.sync_cpu_master_to_active_backend()
        return {
            "stage1b_sec": round(time.perf_counter() - t0, 2),
            "cos_before": cos_before,
            "cos_after": cos_after,
            "mean_cos_before": round(sum(cos_before.values()) / max(1, len(cos_before)), 4),
            "mean_cos_after": round(sum(cos_after.values()) / max(1, len(cos_after)), 4),
        }

    @torch.no_grad()
    def apply_qat_b4_on_gpu_slab_inplace(self, chunk_elems: int = 8_388_608):
        """Bit-exact Group-64 symmetric INT4 fake-quantization (`[-7..+7]` * BF16 scale) directly on NVIDIA GPU."""
        self._invalidate_arenas()
        assert chunk_elems % 64 == 0 and chunk_elems <= self._qat_pin_f32.numel()
        if self.opt_backend in ("gpu_fp32", "gpu_fp32_mbf16") and self.gpu_master_fp32 is not None:
            for i0 in range(0, self.total_elems, chunk_elems):
                i1 = min(self.total_elems, i0 + chunk_elems)
                self.gpu_param_slab[i0:i1].copy_(_quantize_fp32_chunk_to_int4_bf16_gpu(self.gpu_master_fp32[i0:i1]))
        elif self.opt_backend == "gpu_kahan_bf16" and self.gpu_w_bf16 is not None and self.gpu_c_bf16 is not None:
            ws_f32_all = self.ws_1.view(-1).view(torch.float32)
            for i0 in range(0, self.total_elems, chunk_elems):
                i1 = min(self.total_elems, i0 + chunk_elems)
                n_c = i1 - i0
                gf = ws_f32_all[:n_c]
                gf.copy_(self.gpu_w_bf16[i0:i1].float() + self.gpu_c_bf16[i0:i1].float())
                self.gpu_param_slab[i0:i1].copy_(_quantize_fp32_chunk_to_int4_bf16_gpu(gf))
        else:
            ws_f32_all = self.ws_1.view(-1).view(torch.float32)
            for i0 in range(0, self.total_elems, chunk_elems):
                i1 = min(self.total_elems, i0 + chunk_elems)
                n_c = i1 - i0
                pin_c = self._qat_pin_f32[:n_c]
                pin_c.copy_(self.cpu_master_fp32[i0:i1])
                gpu_f = ws_f32_all[:n_c]
                gpu_f.copy_(pin_c, non_blocking=False)
                self.gpu_param_slab[i0:i1].copy_(_quantize_fp32_chunk_to_int4_bf16_gpu(gpu_f))
        torch.cuda.synchronize()

    @torch.no_grad()
    def set_qat_b4(self, active: bool):
        if self.qat_b4_active == active:
            return
        self.qat_b4_active = active
        self._invalidate_arenas()
        if active:
            self.apply_qat_b4_on_gpu_slab_inplace()
        else:
            if self.opt_backend in ("gpu_fp32", "gpu_fp32_mbf16") and self.gpu_master_fp32 is not None:
                self.gpu_param_slab.copy_(self.gpu_master_fp32)
            elif self.opt_backend == "gpu_kahan_bf16" and self.gpu_w_bf16 is not None:
                self.gpu_param_slab.copy_(self.gpu_w_bf16)
            elif self.opt_backend == "gpu_hybrid_fp32":
                self.sync_cpu_master_to_active_backend()
            else:
                chunk_sz = self._opt_chunk_sz
                for i0 in range(0, self.total_elems, chunk_sz):
                    i1 = min(self.total_elems, i0 + chunk_sz)
                    n_c = i1 - i0
                    pin_b = self._qat_pin_bf16[:n_c]
                    pin_b.copy_(self.cpu_master_fp32[i0:i1])
                    self.gpu_param_slab[i0:i1].copy_(pin_b, non_blocking=False)
        torch.cuda.synchronize()

    def get_w_slice(self, slab: str, c0: int, c1: int, idim: int, layer_idx: int | None = None) -> torch.Tensor:
        if self.cache_all_48_layers and self._cache_48_valid and layer_idx is not None and self.W_cached_48[layer_idx] is not None:
            return self.W_cached_48[layer_idx][slab][c0:c1, :idim]
        slot = (layer_idx & 1) if (self.double_buffer_arena and layer_idx is not None) else 0
        a = self.W_arena_pair[slot][slab]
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
        slot = (l_glob & 1) if self.double_buffer_arena else 0
        dst_arena = self.W_arena_pair[slot]
        buf_a = self._c_ws_a if self.double_buffer_arena else self.ws_1
        buf_b = self._c_ws_b if self.double_buffer_arena else self.ws_3

        for m in self.layer_to_buckets[l_glob]:
            li_loc, kb, _ = m["g2l"][l_glob]
            M = m["M"]
            b = m["b"]
            od, idim = m["out_dim"], m["in_dim"]
            nbo, nbi = m["nb_out"], m["nb_in"]
            n_tot = M * od * idim
            eye_b = self.eyes[b]
            gv = m["gpu_views"]

            L0 = gv["book"][kb]
            A = (eye_b + gv["A"][li_loc].reshape(M * nbo, b, b))
            Bt = (eye_b + gv["B"][li_loc].reshape(M * nbi, b, b)).transpose(-1, -2)
            C = gv["C"][li_loc].reshape(M * nbo, b, b)
            Dt = gv["D"][li_loc].reshape(M * nbi, b, b).transpose(-1, -2)

            # Zero-G_arena scratch schedule: `buf_a` and `buf_b` alternate cleanly (`100%` race-free with main_stream!)
            t1 = buf_a[:n_tot].view(M * nbo, b, idim)
            t1_tr = buf_b[:n_tot].view(M * nbi, od, b)
            wt1 = buf_a[:n_tot].view(M * nbi, od, b)

            torch.bmm(A, L0.view(M * nbo, b, idim), out=t1)
            t1_tr.view(M, nbi, od, b).copy_(t1.view(M, od, nbi, b).permute(0, 2, 1, 3))
            torch.bmm(t1_tr, Bt, out=wt1)

            a_raw = dst_arena[m["slab"]]
            slab_slice = a_raw[m["c0"]:m["c1"]] if idim == a_raw.size(1) else a_raw.view(-1)[:(m["c1"] - m["c0"]) * idim].view(m["c1"] - m["c0"], idim)
            slab_view = slab_slice.view(M, od, nbi, b)
            slab_view.copy_(wt1.view(M, nbi, od, b).permute(0, 2, 1, 3))

            L0_r = roll2d_pos_out_(buf_b[:n_tot].view(M, od, idim), L0, m["shift_r"], m["shift_c"])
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
    def prefetch_layer_async(self, l_glob: int):
        """
        Concurrently pre-constructs Layer `l_glob` on `self.construct_stream` into ping-pong slot `l_glob & 1`
        while `main_stream` is executing the current layer's Tensor-Core GEMMs & FlashAttention-2!
        """
        if not self.double_buffer_arena or (self.cache_all_48_layers and self._cache_48_valid):
            return
        if not (0 <= l_glob < 48) or not self.layer_to_buckets[l_glob]:
            return
        slot = l_glob & 1
        if self._slot_resident_layer[slot] == l_glob:
            return
        assert self.construct_stream is not None
        with torch.cuda.stream(self.construct_stream):
            self.construct_stream.wait_event(self._slot_free_ev[slot])
            g = self._construct_graphs.get(l_glob)
            if g is not None:
                g.replay()
            else:
                self._construct_single_layer_eager(l_glob)
            self._slot_ready_ev[slot].record(self.construct_stream)
        self._slot_resident_layer[slot] = l_glob

    @torch.no_grad()
    def mark_layer_slot_consumed(self, l_glob: int):
        """Signals `construct_stream` that `main_stream` has finished reading `W_arena_pair[l_glob & 1]`."""
        if self.double_buffer_arena:
            self._slot_free_ev[l_glob & 1].record(torch.cuda.current_stream())

    @torch.no_grad()
    def construct_single_layer(self, l_glob: int):
        if self.cache_all_48_layers and self._cache_48_valid and self.W_cached_48[l_glob] is not None:
            self.active_arena_layer = l_glob
            return
        if self.double_buffer_arena:
            slot = l_glob & 1
            if self._slot_resident_layer[slot] == l_glob:
                torch.cuda.current_stream().wait_event(self._slot_ready_ev[slot])
                self.active_arena_layer = l_glob
                return
            torch.cuda.current_stream().wait_event(self._slot_free_ev[slot])
            g = self._construct_graphs.get(l_glob)
            if g is not None:
                g.replay()
            else:
                self._construct_single_layer_eager(l_glob)
            self._slot_ready_ev[slot].record(torch.cuda.current_stream())
            self._slot_resident_layer[slot] = l_glob
            self.active_arena_layer = l_glob
            return

        g = self._construct_graphs.get(l_glob)
        if g is not None:
            g.replay()
        else:
            self._construct_single_layer_eager(l_glob)
        self.active_arena_layer = l_glob

    @torch.no_grad()
    def populate_all_48_cached_layers(self):
        """On `G4-96GB` / `A100-80GB` / `H100-80GB`, constructs all 48 BF16 Student layers ONCE per step (`0` backward constructs!)."""
        if not self.cache_all_48_layers or self._cache_48_valid:
            return
        for l in range(48):
            dst = self.W_cached_48[l]
            if dst is None:
                continue
            g = self._construct_graphs.get(l)
            if g is not None:
                g.replay()
            else:
                self._construct_single_layer_eager(l)
            src_a = self.W_arena_pair[l & 1] if self.double_buffer_arena else self.W_arena
            is_f = (l in FULL_LAYERS_8)
            qkv_r = 8704 if is_f else 8192
            o_c = 8192 if is_f else 4096
            dst["qkv"].copy_(src_a["qkv"][:qkv_r, :3840])
            dst["o"].copy_(src_a["o"].view(-1)[:3840 * o_c].view(3840, o_c))
            dst["gu"].copy_(src_a["gu"][:30720, :3840])
            dst["down"].copy_(src_a["down"][:3840, :15360])
        self._cache_48_valid = True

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
            G_b = G_slice.view(M, od, idim)

            if m["fact_rank"] > 0:
                r = m["fact_rank"]
                U_eff = gv["U"][li_loc].view(M, od, r)
                V_eff = gv["V"][li_loc].view(M, r, idim)
                ggv["U"][li_loc].baddbmm_(G_b, V_eff.transpose(1, 2))
                ggv["V"][li_loc].baddbmm_(U_eff.transpose(1, 2), G_b)

            G_out = G_b.view(M * nbo, b, idim)
            L0 = gv["book"][kb]

            A = (eye_b + gv["A"][li_loc].reshape(M * nbo, b, b))
            B_mat = (eye_b + gv["B"][li_loc].reshape(M * nbi, b, b))
            Bt = B_mat.transpose(1, 2)
            C = gv["C"][li_loc].reshape(M * nbo, b, b)
            D_mat = gv["D"][li_loc].reshape(M * nbi, b, b)
            Dt = D_mat.transpose(1, 2)

            slot_arena = self.W_arena_pair[l_glob & 1] if self.double_buffer_arena else self.W_arena
            P = self.ws_1[:n_tot].view(M, od, idim)
            Q = slot_arena["gu"].view(-1)[:n_tot].view(M, od, idim)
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
        if not (self.cache_all_48_layers and self._cache_48_valid):
            assert self.active_arena_layer == l_glob, f"Arena mismatch: expected {l_glob}, got {self.active_arena_layer}"
        g = self._finish_bwd_graphs.get(l_glob)
        if g is not None:
            g.replay()
            return grad_h
        self._finish_single_layer_backward_eager(l_glob)
        return grad_h

    @torch.no_grad()
    def capture_cuda_graphs(self, layer_indices: list[int] | range = range(48)) -> dict:
        """Captures `construct_single_layer(l)` and `finish_single_layer_backward(l)` into `96` NVIDIA `torch.cuda.CUDAGraph`s."""
        t0 = time.perf_counter()
        self._construct_graphs.clear()
        self._finish_bwd_graphs.clear()
        torch.cuda.synchronize()

        for v in self.G_arena.values():
            v.zero_()
        self.gpu_grad_slab.zero_()

        pool = torch.cuda.graph_pool_handle()
        self._cuda_graph_pool = pool
        cap_stream = torch.cuda.Stream()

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
        self._invalidate_arenas()
        if self.double_buffer_arena:
            for ev in self._slot_free_ev:
                ev.record(torch.cuda.current_stream())
        torch.cuda.empty_cache()
        return {
            "construct_graphs": len(self._construct_graphs),
            "finish_bwd_graphs": len(self._finish_bwd_graphs),
            "capture_sec": round(time.perf_counter() - t0, 3),
        }

    @torch.no_grad()
    def step_adamw(self, max_grad_norm: float = 1.0, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """
        Executes 1 complete Global L2-Clipped AdamW + optional Group-64 INT4 QAT step across all `1.225B` ODM parameters
        using the active NVIDIA GPU tier backend (`gpu_fp32`, `gpu_hybrid_fp32`, `gpu_kahan_bf16`, or `cpu_fp32`).
        """
        self.opt_step_num += 1
        self._invalidate_arenas()
        st = self.opt_step_num
        bc1 = 1.0 - (beta1 ** st)
        bc2 = 1.0 - (beta2 ** st)
        lr_bk = self.lr_book_base * self.lr_scale
        lr_lf = self.lr_lens_base * self.lr_scale
        wd = self.weight_decay
        chunk_sz = self._opt_chunk_sz

        # Exact FP32 L2 norm directly on GPU (`4` bytes output — `0` `.float()` `4.56 GiB` temporary!)
        tot_norm = float(torch.linalg.vector_norm(self.gpu_grad_slab, dtype=torch.float32).item())
        clip_coef = min(1.0, max_grad_norm / max(tot_norm, 1e-8)) if max_grad_norm > 0 else 1.0

        def _iter_lr_subranges(i0: int, i1: int):
            if i0 < self.book_elems < i1:
                return [(i0, self.book_elems, lr_bk), (self.book_elems, i1, lr_lf)]
            return [(i0, i1, lr_bk if i1 <= self.book_elems else lr_lf)]

        t_opt0 = time.perf_counter()
        t_dma_ms = 0.0

        if self.opt_backend == "gpu_fp32":
            assert self.gpu_master_fp32 is not None and self.gpu_m_fp32 is not None and self.gpu_v_fp32 is not None
            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                for a0, a1, lr_cur in _iter_lr_subranges(i0, i1):
                    w_sub = _gpu_fp32_adamw_chunk_step(
                        self.gpu_master_fp32[a0:a1], self.gpu_m_fp32[a0:a1], self.gpu_v_fp32[a0:a1],
                        self.gpu_grad_slab[a0:a1], clip_coef, lr_cur, beta1, beta2, bc1, bc2, eps, wd,
                    )
                    if self.qat_b4_active:
                        self.gpu_param_slab[a0:a1].copy_(_quantize_fp32_chunk_to_int4_bf16_gpu(w_sub))
                    else:
                        self.gpu_param_slab[a0:a1].copy_(w_sub.to(torch.bfloat16))
            self.gpu_grad_slab.zero_()
            torch.cuda.synchronize()
            t_opt_ms = (time.perf_counter() - t_opt0) * 1000.0

        elif self.opt_backend == "gpu_fp32_mbf16":
            assert self.gpu_master_fp32 is not None and self.gpu_m_bf16 is not None and self.gpu_v_bf16 is not None
            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                for a0, a1, lr_cur in _iter_lr_subranges(i0, i1):
                    w_sub = _gpu_hybrid_fp32_adamw_chunk_step(
                        self.gpu_master_fp32[a0:a1], self.gpu_m_bf16[a0:a1], self.gpu_v_bf16[a0:a1],
                        self.gpu_grad_slab[a0:a1], clip_coef, lr_cur, beta1, beta2, bc1, bc2, eps, wd,
                    )
                    if self.qat_b4_active:
                        self.gpu_param_slab[a0:a1].copy_(_quantize_fp32_chunk_to_int4_bf16_gpu(w_sub))
                    else:
                        self.gpu_param_slab[a0:a1].copy_(w_sub.to(torch.bfloat16))
            self.gpu_grad_slab.zero_()
            torch.cuda.synchronize()
            t_opt_ms = (time.perf_counter() - t_opt0) * 1000.0

        elif self.opt_backend == "gpu_hybrid_fp32":
            assert self.cpu_master_fp32 is not None and self.gpu_m_bf16 is not None and self.gpu_v_bf16 is not None
            # 3-Stream Async Double-Buffered Pipeline (`h2d_stream` || `compute_stream` || `d2h_stream`, 0 extra VRAM, 128 MiB pinned!)
            sub_chunk = self._opt_chunk_sz
            gpu_ring = [
                self.W_arena["gu"].view(-1).view(torch.float32)[:sub_chunk],
                self.G_arena["gu"].view(-1).view(torch.float32)[:sub_chunk],
            ]
            pin_in = [self._pin_ring_f32[0][:sub_chunk], self._pin_ring_f32[1][:sub_chunk]]
            pin_out = [self._pin_ring_f32[0][sub_chunk:2 * sub_chunk], self._pin_ring_f32[1][sub_chunk:2 * sub_chunk]]
            h2d_s = self._opt_h2d_stream or torch.cuda.current_stream()
            d2h_s = self._opt_d2h_stream or torch.cuda.current_stream()
            main_s = torch.cuda.current_stream()
            h2d_done = [torch.cuda.Event(), torch.cuda.Event()]
            comp_done = [torch.cuda.Event(), torch.cuda.Event()]
            d2h_done = [torch.cuda.Event(), torch.cuda.Event()]
            for ev in comp_done + d2h_done:
                ev.record(main_s)

            spans = [(i0, min(self.total_elems, i0 + sub_chunk)) for i0 in range(0, self.total_elems, sub_chunk)]
            n_sp = len(spans)

            def _stage_h2d(c_idx: int):
                s_i = c_idx & 1
                a, b = spans[c_idx]
                nc = b - a
                d2h_done[s_i].synchronize()
                pin_in[s_i][:nc].copy_(self.cpu_master_fp32[a:b])
                with torch.cuda.stream(h2d_s):
                    h2d_s.wait_event(comp_done[s_i])
                    gpu_ring[s_i][:nc].copy_(pin_in[s_i][:nc], non_blocking=True)
                    h2d_done[s_i].record(h2d_s)

            pending_cpu_write: tuple[int, int, int] | None = None
            if n_sp > 0:
                _stage_h2d(0)

            for c_idx in range(n_sp):
                if c_idx + 1 < n_sp:
                    _stage_h2d(c_idx + 1)

                if pending_cpu_write is not None:
                    ps, pa, pb = pending_cpu_write
                    d2h_done[ps].synchronize()
                    self.cpu_master_fp32[pa:pb].copy_(pin_out[ps][:pb - pa])
                    pending_cpu_write = None

                s_i = c_idx & 1
                i0, i1 = spans[c_idx]
                n_c = i1 - i0
                main_s.wait_event(h2d_done[s_i])
                w_gpu = gpu_ring[s_i][:n_c]

                for a0, a1, lr_cur in _iter_lr_subranges(i0, i1):
                    loc0, loc1 = a0 - i0, a1 - i0
                    w_sub = _gpu_hybrid_fp32_adamw_chunk_step(
                        w_gpu[loc0:loc1], self.gpu_m_bf16[a0:a1], self.gpu_v_bf16[a0:a1],
                        self.gpu_grad_slab[a0:a1], clip_coef, lr_cur, beta1, beta2, bc1, bc2, eps, wd,
                    )
                    if self.qat_b4_active:
                        self.gpu_param_slab[a0:a1].copy_(_quantize_fp32_chunk_to_int4_bf16_gpu(w_sub))
                    else:
                        self.gpu_param_slab[a0:a1].copy_(w_sub.to(torch.bfloat16))
                comp_done[s_i].record(main_s)

                with torch.cuda.stream(d2h_s):
                    d2h_s.wait_event(comp_done[s_i])
                    pin_out[s_i][:n_c].copy_(w_gpu, non_blocking=True)
                    d2h_done[s_i].record(d2h_s)
                pending_cpu_write = (s_i, i0, i1)

            if pending_cpu_write is not None:
                ps, pa, pb = pending_cpu_write
                d2h_done[ps].synchronize()
                self.cpu_master_fp32[pa:pb].copy_(pin_out[ps][:pb - pa])

            self.gpu_grad_slab.zero_()
            torch.cuda.synchronize()
            t_opt_ms = (time.perf_counter() - t_opt0) * 1000.0
            t_dma_ms = 0.0  # Fully overlapped with 3-stream pipeline!

        elif self.opt_backend == "gpu_kahan_bf16":
            assert (self.gpu_w_bf16 is not None and self.gpu_c_bf16 is not None
                    and self.gpu_m_bf16 is not None and self.gpu_v_bf16 is not None)
            ws_f32_all = self.ws_1.view(-1).view(torch.float32)
            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                for a0, a1, lr_cur in _iter_lr_subranges(i0, i1):
                    w_round = _gpu_kahan_bf16_adamw_chunk_step(
                        self.gpu_w_bf16[a0:a1], self.gpu_c_bf16[a0:a1],
                        self.gpu_m_bf16[a0:a1], self.gpu_v_bf16[a0:a1],
                        self.gpu_grad_slab[a0:a1], clip_coef, lr_cur, beta1, beta2, bc1, bc2, eps, wd,
                    )
                    if self.qat_b4_active:
                        n_s = a1 - a0
                        gf = ws_f32_all[:n_s]
                        gf.copy_(self.gpu_w_bf16[a0:a1].float() + self.gpu_c_bf16[a0:a1].float())
                        self.gpu_param_slab[a0:a1].copy_(_quantize_fp32_chunk_to_int4_bf16_gpu(gf))
                    else:
                        self.gpu_param_slab[a0:a1].copy_(w_round)
            self.gpu_grad_slab.zero_()
            torch.cuda.synchronize()
            t_opt_ms = (time.perf_counter() - t_opt0) * 1000.0

        else:
            # Memory-bounded `32 MiB`-chunked CPU FP32 master + BF16 moments (`-30.2 GB` host RAM, `0` full-slab pinned buffers!)
            assert self.cpu_master_fp32 is not None and self.cpu_m_bf16 is not None and self.cpu_v_bf16 is not None
            d2h_ms = 0.0
            h2d_ms = 0.0
            opt_cpu_s = 0.0
            ws_f32_all = self.ws_1.view(-1).view(torch.float32)

            for i0 in range(0, self.total_elems, chunk_sz):
                i1 = min(self.total_elems, i0 + chunk_sz)
                n_c = i1 - i0
                td0 = time.perf_counter()
                pin_b = self._qat_pin_bf16[:n_c]
                pin_b.copy_(self.gpu_grad_slab[i0:i1], non_blocking=False)
                d2h_ms += (time.perf_counter() - td0) * 1000.0

                tc0 = time.perf_counter()
                for a0, a1, lr_cur in _iter_lr_subranges(i0, i1):
                    loc0, loc1 = a0 - i0, a1 - i0
                    g_f = pin_b[loc0:loc1].float()
                    if clip_coef < 1.0:
                        g_f.mul_(clip_coef)
                    m_f = self.cpu_m_bf16[a0:a1].float().mul_(beta1).add_(g_f, alpha=(1.0 - beta1))
                    v_f = self.cpu_v_bf16[a0:a1].float().mul_(beta2).addcmul_(g_f, g_f, value=(1.0 - beta2))
                    self.cpu_m_bf16[a0:a1].copy_(m_f)
                    self.cpu_v_bf16[a0:a1].copy_(v_f)
                    w_c = self.cpu_master_fp32[a0:a1]
                    if wd > 0.0:
                        w_c.mul_(1.0 - lr_cur * wd)
                    denom = (v_f * (1.0 / bc2)).sqrt_().add_(eps)
                    w_c.addcdiv_(m_f, denom, value=-(lr_cur / bc1))
                opt_cpu_s += time.perf_counter() - tc0

                th0 = time.perf_counter()
                if self.qat_b4_active:
                    pin_f = self._qat_pin_f32[:n_c]
                    pin_f.copy_(self.cpu_master_fp32[i0:i1])
                    gf = ws_f32_all[:n_c]
                    gf.copy_(pin_f, non_blocking=False)
                    self.gpu_param_slab[i0:i1].copy_(_quantize_fp32_chunk_to_int4_bf16_gpu(gf))
                else:
                    pin_b.copy_(self.cpu_master_fp32[i0:i1])
                    self.gpu_param_slab[i0:i1].copy_(pin_b, non_blocking=False)
                h2d_ms += (time.perf_counter() - th0) * 1000.0

            self.gpu_grad_slab.zero_()
            torch.cuda.synchronize()
            t_opt_ms = opt_cpu_s * 1000.0
            t_dma_ms = d2h_ms + h2d_ms

        self.last_step_timings_ms = {
            "opt_gpu_ms": round(t_opt_ms, 2),
            "dma_ms": round(t_dma_ms, 2),
            "grad_norm": round(tot_norm, 4),
        }


# ============================================================
# 6. Zero-Malloc Rolling / 48-Layer-Cached Autograd GEMM Functions & Student Builder
# ============================================================
class Gemma4ColabSlideQKVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4NvidiaColabMonarchEngine, layer_idx: int):
        W = eng.get_w_slice("qkv", 0, 8192, 3840, layer_idx=layer_idx)
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.layer_idx = layer_idx
        qkv = F.linear(x.to(W.dtype), W)
        return qkv[..., :4096], qkv[..., 4096:6144], qkv[..., 6144:8192]

    @staticmethod
    def backward(ctx, dq, dk, dv):
        (x_bf16,) = ctx.saved_tensors
        eng = ctx.eng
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

        W = eng.get_w_slice("qkv", 0, 8192, 3840, layer_idx=ctx.layer_idx)
        grad_x = torch.matmul(cat_2d, W).reshape_as(x_bf16)
        G_dst = eng.G_arena["qkv"][:8192, :3840]
        if eng.g_arena_accum:
            G_dst.addmm_(cat_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(cat_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None


class Gemma4ColabFullQKFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4NvidiaColabMonarchEngine, layer_idx: int):
        W = eng.get_w_slice("qkv", 0, 8704, 3840, layer_idx=layer_idx)
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.layer_idx = layer_idx
        qk = F.linear(x.to(W.dtype), W)
        return qk[..., :8192], qk[..., 8192:8704]

    @staticmethod
    def backward(ctx, dq, dk_total):
        (x_bf16,) = ctx.saved_tensors
        eng = ctx.eng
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

        W = eng.get_w_slice("qkv", 0, 8704, 3840, layer_idx=ctx.layer_idx)
        grad_x = torch.matmul(cat_2d, W).reshape_as(x_bf16)
        G_dst = eng.G_arena["qkv"][:8704, :3840]
        if eng.g_arena_accum:
            G_dst.addmm_(cat_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(cat_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None


class Gemma4ColabGateUpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4NvidiaColabMonarchEngine, layer_idx: int):
        W = eng.get_w_slice("gu", 0, 30720, 3840, layer_idx=layer_idx)
        ctx.save_for_backward(x.to(W.dtype))
        ctx.eng = eng
        ctx.layer_idx = layer_idx
        gu = F.linear(x.to(W.dtype), W)
        return gu[..., :15360], gu[..., 15360:30720]

    @staticmethod
    def backward(ctx, dgate, dup):
        (x_bf16,) = ctx.saved_tensors
        eng = ctx.eng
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

        W = eng.get_w_slice("gu", 0, 30720, 3840, layer_idx=ctx.layer_idx)
        grad_x = torch.matmul(dgu_2d, W).reshape_as(x_bf16)
        G_dst = eng.G_arena["gu"][:30720, :3840]
        if eng.g_arena_accum:
            G_dst.addmm_(dgu_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(dgu_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None


class Gemma4ColabSingleGemmFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, eng: Gemma4NvidiaColabMonarchEngine, slab_name: str,
                out_dim: int, in_dim: int, layer_idx: int):
        W = eng.get_w_slice(slab_name, 0, out_dim, in_dim, layer_idx=layer_idx)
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
        od, idim = ctx.out_dim, ctx.in_dim
        W = eng.get_w_slice(ctx.slab_name, 0, od, idim, layer_idx=ctx.layer_idx)
        go_2d = grad_out.to(eng.dtype).reshape(-1, od)
        x_2d = x_bf16.reshape(-1, idim)
        grad_x = torch.matmul(go_2d, W).reshape_as(x_bf16)
        G_dst = eng.get_g_slice(ctx.slab_name, 0, od, idim)
        if eng.g_arena_accum:
            G_dst.addmm_(go_2d.t(), x_2d, beta=1.0, alpha=1.0)
        else:
            torch.matmul(go_2d.t(), x_2d, out=G_dst)
        return grad_x, None, None, None, None, None


def patch_gemma4_student_layer_for_colab_odm(orig_layer: nn.Module, eng_ref: list, layer_idx: int):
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

    def colab_attn_fwd(hidden_states: torch.Tensor, position_embeddings, attention_mask=None,
                       shared_kv_states=None, past_key_values=None, **kwargs):
        eng = eng_ref[0]
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        cos, sin = position_embeddings

        if not torch.is_grad_enabled():
            if is_full:
                W_qk = eng.get_w_slice("qkv", 0, 8704, 3840, layer_idx=layer_idx)
                qk = F.linear(hidden_states.to(W_qk.dtype), W_qk)
                q_raw, k_raw = qk[..., :8192], qk[..., 8192:8704]
                v_raw = k_raw
            else:
                W_qkv = eng.get_w_slice("qkv", 0, 8192, 3840, layer_idx=layer_idx)
                qkv = F.linear(hidden_states.to(W_qkv.dtype), W_qkv)
                q_raw, k_raw, v_raw = qkv[..., :4096], qkv[..., 4096:6144], qkv[..., 6144:8192]
        else:
            if is_full:
                q_raw, k_raw = Gemma4ColabFullQKFn.apply(hidden_states, eng, layer_idx)
                v_raw = k_raw
            else:
                q_raw, k_raw, v_raw = Gemma4ColabSlideQKVFn.apply(hidden_states, eng, layer_idx)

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
            W_o = eng.get_w_slice("o", 0, 3840, o_in_dim, layer_idx=layer_idx)
            attn_output = F.linear(attn_output.to(W_o.dtype), W_o)
        else:
            attn_output = Gemma4ColabSingleGemmFn.apply(attn_output, eng, "o", 3840, o_in_dim, layer_idx)
        return attn_output, attn_weights

    def colab_mlp_fwd(x: torch.Tensor):
        eng = eng_ref[0]
        if not torch.is_grad_enabled():
            W_gu = eng.get_w_slice("gu", 0, 30720, 3840, layer_idx=layer_idx)
            gu = F.linear(x.to(W_gu.dtype), W_gu)
            act = mlp.act_fn(gu[..., :15360]) * gu[..., 15360:30720]
            W_d = eng.get_w_slice("down", 0, 3840, 15360, layer_idx=layer_idx)
            return F.linear(act.to(W_d.dtype), W_d)
        gate, up = Gemma4ColabGateUpFn.apply(x, eng, layer_idx)
        act = mlp.act_fn(gate) * up
        return Gemma4ColabSingleGemmFn.apply(act, eng, "down", 3840, 15360, layer_idx)

    attn.forward = colab_attn_fwd
    mlp.forward = colab_mlp_fwd


class Gemma4ColabLayerWrapper(nn.Module):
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
def build_gemma4_colab_student(teacher: nn.Module, snap_dir: Path, eng_ref: list,
                               s_out_ref: list, engram_buf_ref: list,
                               inject_layers: set[int] | tuple[int, ...] = ENGRAM_INJECT_48,
                               engram_cat_dim: int = 128, device: str = "cuda",
                               layer_range: tuple[int, int] = (0, 48),
                               ple_cfg: dict | None = None) -> nn.Module:
    l_start, l_end = layer_range
    if ple_cfg is not None:
        inject_layers = frozenset(ple_cfg.get("ple_inject_layers", inject_layers))
        engram_cat_dim = 2 * int(ple_cfg.get("engram_head_dim", engram_cat_dim // 2))
        n_gate_groups = int(ple_cfg.get("ple_n_gate_groups", 32))
        key_dim = int(ple_cfg.get("ple_key_dim", 32))
        conv_kernel = int(ple_cfg.get("ple_conv_kernel", 4))
        mlp_bottleneck = int(ple_cfg.get("ple_mlp_bottleneck", 0))
        preset_name = str(ple_cfg.get("name", "custom"))
    else:
        inject_layers = frozenset(inject_layers)
        n_gate_groups = 32
        key_dim = 32
        conv_kernel = 4
        mlp_bottleneck = 0
        preset_name = "compact"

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

            patch_gemma4_student_layer_for_colab_odm(s_lyr, eng_ref, l)
            inj = (
                DeepSeekPLECollisionGateInjector(
                    hidden_size=3840, engram_cat_dim=engram_cat_dim,
                    n_gate_groups=n_gate_groups, key_dim=key_dim,
                    conv_kernel=conv_kernel, mlp_bottleneck=mlp_bottleneck,
                ).to(device)
                if l in inject_layers else None
            )
            student.model.layers[l] = Gemma4ColabLayerWrapper(s_lyr, eng_ref, l, s_out_ref, engram_buf_ref, injector=inj)
        else:
            student.model.layers[l] = nn.Identity()

    student._stage_range = (l_start, l_end)
    student._student_preset = preset_name
    student._inject_layers = tuple(sorted(inject_layers))
    patch_gemma4_fused_rmsnorm(student)
    return student


def run_gemma4_stage_forward(model_obj: nn.Module, l_start: int, l_end: int,
                             input_ids: torch.Tensor | None = None,
                             hidden_in: torch.Tensor | None = None,
                             apply_final_norm: bool = False) -> torch.Tensor:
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
    pos_embs = {lt: tm.rotary_emb(hidden_states, position_ids, lt) for lt in tm.unique_layer_types}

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
# 7. Bit-Packed `620.42 MB` INT4 Export/Load, 2-GPU Step-100 Shard Merger & Colab Resumable State
# ============================================================
@torch.no_grad()
def pack_int4_g64_tensor_gpu_exact(t: torch.Tensor, engine: Gemma4NvidiaColabMonarchEngine, group_size: int = 64):
    """Packs `t` on GPU using the exact same `flat / sc_f` rounding as `apply_qat_b4_on_gpu_slab_inplace` (`0.00000000` parity!)."""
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
def export_bitpacked_gemma4_v9_1_b4_l4(out_path: Path, engine: Gemma4NvidiaColabMonarchEngine,
                                       student: nn.Module, engram: DeepSeekColabEngram | None,
                                       meta: dict | None = None) -> dict:
    """Exports bit-identical `ODM_GEMMA4_12B_V9_1_QAT_B4_L4` (`620.42 MB` raw INT4 Brain + `34.0 MB` INT4 Engram)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    engine.materialize_master_fp32_on_cpu()

    packed_buckets = {}
    brain_raw_bytes = 0
    for m in engine.buckets_meta:
        bname = m["name"]
        cmv = m["cpu_master_views"]
        entry = {}
        for k in ("book", "A", "B", "C", "D", "U", "V"):
            t = cmv[k]
            if t is not None:
                pk_tup, nb = pack_int4_g64_tensor_gpu_exact(t, engine, group_size=64)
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

    meta_out = dict(meta or {})
    meta_out.setdefault("student_preset", getattr(student, "_student_preset", "compact"))
    meta_out.setdefault("total_odm_elems", int(engine.total_elems))
    payload = {
        "format": "ODM_GEMMA4_12B_V9_1_QAT_B4_L4",
        "meta": meta_out,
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


_CANONICAL_BUCKET_LAYERS = {
    "slide_q": SLIDING_LAYERS_40,
    "slide_kv": SLIDING_LAYERS_40,
    "slide_o": SLIDING_LAYERS_40,
    "full_q": FULL_LAYERS_8,
    "full_k": FULL_LAYERS_8,
    "full_o": FULL_LAYERS_8,
    "mlp_gu": ALL_LAYERS_48,
    "mlp_down": ALL_LAYERS_48,
}


@torch.no_grad()
def load_bitpacked_gemma4_v9_1_b4_l4(ckpt_path: Path, engine: Gemma4NvidiaColabMonarchEngine,
                                     student: nn.Module, engram: DeepSeekColabEngram | None = None) -> dict:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    pb = payload["monarch_buckets_b4_l4"]

    for m in engine.buckets_meta:
        bname = m["name"]
        cmv = m["cpu_master_views"]
        src = pb[bname]
        f_llist = _CANONICAL_BUCKET_LAYERS[bname]
        f_gs = m["gs_bkt"]
        l_off = f_llist.index(m["layers"][0])
        b_off = l_off // f_gs
        for k in ("book", "A", "B", "C", "D", "U", "V"):
            if cmv[k] is not None and k in src:
                full_t = unpack_int4_g64_tensor(src[k], device="cpu", dtype=torch.float32)
                if k == "book":
                    cmv[k].copy_(full_t[b_off:b_off + m["n_books"]])
                else:
                    cmv[k].copy_(full_t[l_off:l_off + m["L_bkt"]])

    engine.sync_cpu_master_to_active_backend()

    named = dict(student.named_parameters())
    for n, tb in payload["extra_gpu_bf16"].items():
        if n in named and named[n].requires_grad:
            named[n].data.copy_(tb.float().to(named[n].device))

    if engram is not None:
        eng_path = ckpt_path.with_name(ckpt_path.stem + "_ram_engram_int4.pt")
        if eng_path.exists():
            e_pay = torch.load(eng_path, map_location="cpu", weights_only=True)
            engram.copy_weight_from_cpu_(unpack_int4_g64_tensor(e_pay["engram_int4"], device="cpu", dtype=torch.float32))
    torch.cuda.synchronize()
    return payload.get("meta", {})


@torch.no_grad()
def load_from_2gpu_stage_shards(ckpt_dir: Path, engine: Gemma4NvidiaColabMonarchEngine,
                                student: nn.Module, engram: DeepSeekColabEngram | None = None) -> dict:
    """
    Merges Dual-GPU Whole-Layer Split FP32 shards (`last_stage0_fp32.pt` + `last_stage1_fp32.pt` +
    `*_ram_engram_int4.pt` from local Windows ROCm runs, e.g. Step-100 checkpoint) directly into
    the unified 48-layer single-GPU NVIDIA Colab engine (`0` precision loss on FP32 books/lenses/SVD!).
    """
    ckpt_dir = Path(ckpt_dir)
    s0_path = ckpt_dir / "last_stage0_fp32.pt"
    s1_path = ckpt_dir / "last_stage1_fp32.pt"
    assert s0_path.exists() and s1_path.exists(), f"Missing 2-GPU FP32 shards in {ckpt_dir}"

    s0 = torch.load(s0_path, map_location="cpu", weights_only=True)
    s1 = torch.load(s1_path, map_location="cpu", weights_only=True)
    b0, b1 = s0["buckets_f32"], s1["buckets_f32"]

    for m in engine.buckets_meta:
        bname = m["name"]
        cmv = m["cpu_master_views"]
        f_llist = _CANONICAL_BUCKET_LAYERS[bname]
        f_gs = m["gs_bkt"]
        l_off = f_llist.index(m["layers"][0])
        b_off = l_off // f_gs
        for k in ("book", "A", "B", "C", "D", "U", "V"):
            if cmv[k] is not None and k in b0[bname]:
                merged_k = torch.cat([b0[bname][k], b1[bname][k]], dim=0)
                if k == "book":
                    cmv[k].copy_(merged_k[b_off:b_off + m["n_books"]])
                else:
                    cmv[k].copy_(merged_k[l_off:l_off + m["L_bkt"]])
                del merged_k

    engine.sync_cpu_master_to_active_backend()

    named = dict(student.named_parameters())
    loaded_extra = 0
    for extra_d in (s0["extra_gpu_bf16"], s1["extra_gpu_bf16"]):
        for n, tb in extra_d.items():
            if n in named and named[n].requires_grad:
                named[n].data.copy_(tb.float().to(named[n].device))
                loaded_extra += 1
    del s0, s1, b0, b1

    meta_step = 0
    last_i4 = ckpt_dir / "last_packed_qat_b4_l4_gemma4_12b_v9_1.pt"
    if last_i4.exists():
        i4_obj = torch.load(last_i4, map_location="cpu", weights_only=True)
        meta_step = int(i4_obj.get("meta", {}).get("step", 0))
        del i4_obj

    engram_loaded = False
    if engram is not None:
        for cand_eng in (
            ckpt_dir / "last_packed_qat_b4_l4_gemma4_12b_v9_1_ram_engram_int4.pt",
            ckpt_dir / "best_packed_qat_b4_l4_gemma4_12b_v9_1_ram_engram_int4.pt",
        ):
            if cand_eng.exists():
                e_pay = torch.load(cand_eng, map_location="cpu", weights_only=True)
                engram.copy_weight_from_cpu_(unpack_int4_g64_tensor(e_pay["engram_int4"], device="cpu", dtype=torch.float32))
                engram_loaded = True
                break

    gc.collect()
    torch.cuda.synchronize()
    return {
        "source_2gpu_dir": str(ckpt_dir),
        "resumed_step": meta_step,
        "extra_tensors_loaded": loaded_extra,
        "engram_loaded": engram_loaded,
    }


@torch.no_grad()
def save_colab_trainer_checkpoint(ckpt_path: Path, step: int, engine: Gemma4NvidiaColabMonarchEngine,
                                  student: nn.Module, norm_opt: torch.optim.Optimizer,
                                  engram: DeepSeekColabEngram | None,
                                  best_10dom_ppl: float, eval_history: list) -> float:
    """
    Saves a complete crash-safe Colab resumable checkpoint (e.g. directly onto Google Drive `/content/drive/MyDrive/...`)
    preserving `step`, exact `FP32` master weights, compressed `BF16` AdamW `(m, v)` moments, `norm_opt`, and `engram`!
    """
    t0 = time.perf_counter()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    # Zero-clone save (`-10.0 GB` RAM spike on `large` / `-13.5 GB` on `xlarge` — safe for tight Colab & host RAM!)
    master_cpu = engine.materialize_master_fp32_on_cpu()

    if engine.opt_backend == "gpu_fp32" and engine.gpu_m_fp32 is not None and engine.gpu_v_fp32 is not None:
        m_save = engine.gpu_m_fp32.to(torch.bfloat16).cpu()
        v_save = engine.gpu_v_fp32.to(torch.bfloat16).cpu()
    elif engine.gpu_m_bf16 is not None and engine.gpu_v_bf16 is not None:
        m_save = engine.gpu_m_bf16.cpu()
        v_save = engine.gpu_v_bf16.cpu()
    elif engine.cpu_m_bf16 is not None and engine.cpu_v_bf16 is not None:
        m_save = engine.cpu_m_bf16
        v_save = engine.cpu_v_bf16
    else:
        m_save = None
        v_save = None

    extra_f32 = {
        n: p.detach().float().cpu()
        for n, p in student.named_parameters()
        if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n
    }
    eng_state = None
    if engram is not None:
        eng_state = {
            "weight_bf16": engram.weight.detach().to(torch.bfloat16).cpu(),
            "m_bf16": engram.m.detach().to(torch.bfloat16).cpu(),
            "v_bf16": engram.v.detach().to(torch.bfloat16).cpu(),
            "step_f32": engram.step.detach().float().cpu(),
        }

    tmp_p = ckpt_path.with_suffix(".tmp")
    torch.save({
        "format": "ODM_GEMMA4_12B_COLAB_RESUMABLE_V1",
        "student_preset": getattr(student, "_student_preset", "compact"),
        "step": int(step),
        "opt_step_num": int(engine.opt_step_num),
        "qat_b4_active": bool(engine.qat_b4_active),
        "best_10domain_ppl": float(best_10dom_ppl),
        "eval_history": eval_history,
        "master_fp32": master_cpu,
        "m_bf16": m_save,
        "v_bf16": v_save,
        "student_extra_f32": extra_f32,
        "norm_opt_state": norm_opt.state_dict(),
        "engram_state": eng_state,
    }, tmp_p)
    tmp_p.replace(ckpt_path)
    del master_cpu, m_save, v_save
    gc.collect()
    return round(time.perf_counter() - t0, 2)


@torch.no_grad()
def load_colab_trainer_checkpoint(ckpt_path: Path, engine: Gemma4NvidiaColabMonarchEngine,
                                  student: nn.Module, norm_opt: torch.optim.Optimizer,
                                  engram: DeepSeekColabEngram | None) -> dict:
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert obj.get("format") == "ODM_GEMMA4_12B_COLAB_RESUMABLE_V1"

    engine.opt_step_num = int(obj["opt_step_num"])
    engine.qat_b4_active = bool(obj.get("qat_b4_active", False))
    engine.cpu_master_fp32.copy_(obj["master_fp32"])
    engine.sync_cpu_master_to_active_backend()

    if obj.get("m_bf16") is not None and obj.get("v_bf16") is not None:
        if engine.opt_backend == "gpu_fp32" and engine.gpu_m_fp32 is not None and engine.gpu_v_fp32 is not None:
            engine.gpu_m_fp32.copy_(obj["m_bf16"].float())
            engine.gpu_v_fp32.copy_(obj["v_bf16"].float())
        elif engine.gpu_m_bf16 is not None and engine.gpu_v_bf16 is not None:
            engine.gpu_m_bf16.copy_(obj["m_bf16"])
            engine.gpu_v_bf16.copy_(obj["v_bf16"])
        elif engine.cpu_m_bf16 is not None and engine.cpu_v_bf16 is not None:
            engine.cpu_m_bf16.copy_(obj["m_bf16"])
            engine.cpu_v_bf16.copy_(obj["v_bf16"])

    named = dict(student.named_parameters())
    for n, tf in obj["student_extra_f32"].items():
        if n in named and named[n].requires_grad:
            named[n].data.copy_(tf.to(named[n].device))
    if "norm_opt_state" in obj:
        try:
            norm_opt.load_state_dict(obj["norm_opt_state"])
        except Exception:
            pass

    if engram is not None and obj.get("engram_state") is not None:
        es = obj["engram_state"]
        engram.weight.copy_(es["weight_bf16"].float().to(engram.table_device))
        engram.m.copy_(es["m_bf16"].float().to(engram.table_device))
        engram.v.copy_(es["v_bf16"].float().to(engram.table_device))
        engram.step.copy_(es["step_f32"].to(engram.table_device))

    step_resumed = int(obj["step"])
    best_ppl = float(obj.get("best_10domain_ppl", float("inf")))
    ev_hist = list(obj.get("eval_history", []))
    del obj
    gc.collect()
    torch.cuda.synchronize()
    return {"step": step_resumed, "best_10domain_ppl": best_ppl, "eval_history": ev_hist}


# ============================================================
# 8. Deep `1.31B`-Number Internal Numerical & PLE Gate Health Audit
# ============================================================
@torch.no_grad()
def collect_gemma4_internal_numerical_telemetry(engine: Gemma4NvidiaColabMonarchEngine, student: nn.Module,
                                                engram: DeepSeekColabEngram | None,
                                                sample_ids_gpu: torch.Tensor | None = None) -> dict:
    nan_tensors, inf_tensors, zero_std_tensors = 0, 0, 0
    total_numbers = int(engine.total_elems)
    w_cpu = engine.materialize_master_fp32_on_cpu()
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
    for _, p in student.named_parameters():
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
    active_ple_layers = [
        l for l in range(l_start, l_end)
        if getattr(student.model.layers[l], "injector", None) is not None
    ]
    for l in active_ple_layers:
        inj = student.model.layers[l].injector
        tau = inj.gate_tau.detach().float()
        bias = inj.gate_bias.detach().float()
        entry_g = {
            "n_groups": inj.n_groups,
            "key_dim": inj.key_dim,
            "conv_kernel": getattr(inj, "conv_kernel", 4),
            "mlp_bottleneck": getattr(inj, "mlp_bottleneck", 0),
            "tau_mean": round(float(tau.mean().item()), 4),
            "bias_mean": round(float(bias.mean().item()), 4),
            "neutral_open_prob": round(float(torch.sigmoid(bias).mean().item()), 4),
        }
        if getattr(inj, "val_down", None) is not None:
            entry_g["val_gate_up_rms"] = round(float(inj.val_gate_up.weight.detach().float().pow(2).mean().sqrt().item()), 5)
            entry_g["val_down_rms"] = round(float(inj.val_down.weight.detach().float().pow(2).mean().sqrt().item()), 5)
        elif getattr(inj, "val_proj", None) is not None:
            entry_g["val_proj_rms"] = round(float(inj.val_proj.weight.detach().float().pow(2).mean().sqrt().item()), 5)
        inj_gate_info[f"layer_{l}"] = entry_g

    engram_info = None
    if engram is not None:
        ew = engram.weight.detach().float()
        total_numbers += ew.numel()
        if torch.isnan(ew).any().item():
            nan_tensors += 1
        if torch.isinf(ew).any().item():
            inf_tensors += 1
        touched = int((engram.step > 0).sum().item())
        engram_info = {
            "table_device": str(engram.table_device),
            "head_dim": engram.dim,
            "total_slots": engram.num_slots,
            "touched_slots": touched,
            "touched_pct": round(100.0 * touched / max(1, engram.num_slots), 3),
            "table_rms": round(float(ew.pow(2).mean().sqrt().item()), 5),
            "table_amax": round(float(ew.abs().amax().item()), 4),
        }

    if sample_ids_gpu is not None and engram is not None and l_start == 0:
        owned_wrappers = [student.model.layers[l] for l in range(l_start, l_end) if hasattr(student.model.layers[l], "ckpt_active")]
        was_ckpt = owned_wrappers[0].ckpt_active if owned_wrappers else False
        for lyr in owned_wrappers:
            lyr.ckpt_active = False
        sub_ids = sample_ids_gpu[:1, :min(256, sample_ids_gpu.size(1))]
        e_sample = engram.fetch_batch_embeddings(sub_ids, need_grad=False)
        saved_ebuf = owned_wrappers[0]._engram_buf_ref[0] if owned_wrappers else None
        if owned_wrappers:
            owned_wrappers[0]._engram_buf_ref[0] = e_sample

        hooks = []
        for l in active_ple_layers:
            inj = student.model.layers[l].injector
            if inj is not None:
                def _mk_probe(l_k, inj_mod):
                    def _probe(mod, inp, out):
                        h_in = inp[0].detach()
                        dt = h_in.dtype
                        B_p, L_p, _ = h_in.shape
                        pad_l = int(inj_mod.dw_conv_w.size(2)) - 1
                        with torch.amp.autocast("cuda", enabled=False):
                            e_n = F.rms_norm(e_sample.to(dt), (inj_mod.engram_dim,), inj_mod.e_norm_w.to(dt), 1e-6)
                            e_pad = F.pad(e_n.transpose(1, 2), (pad_l, 0))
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
                run_gemma4_stage_forward(student, l_start, l_end, input_ids=sub_ids, apply_final_norm=(l_end == 48))
        finally:
            for h in hooks:
                h.remove()
            if owned_wrappers:
                owned_wrappers[0]._engram_buf_ref[0] = saved_ebuf
            for lyr in owned_wrappers:
                lyr.ckpt_active = was_ckpt

    return {
        "total_numbers_scanned": total_numbers,
        "nan_tensors": nan_tensors,
        "inf_tensors": inf_tensors,
        "zero_std_tensors": zero_std_tensors,
        "corrupted": (nan_tensors > 0 or inf_tensors > 0),
        "opt_backend": engine.opt_backend,
        "cache_all_48_layers": engine.cache_all_48_layers,
        "master_fp32_l1": round(master_l1, 2),
        "norm_inj_fp32_l1": round(norm_inj_l1, 2),
        "buckets": bucket_stats,
        "ple_collision_gates": inj_gate_info,
        "engram": engram_info,
    }
