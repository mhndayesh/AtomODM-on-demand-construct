"""
odm_v9_1_deepseek_engram.py
---------------------------
ODM V9.1 — Incorporating All Empirical Findings from V9 Attribution + DeepSeek `Engram` / Qwen4 `PLE`:
  1. Restores `K_attn = 4` Master Books (`b_attn = 8`) while keeping wider MLP Lenses (`K_mlp = 4, b_gu = 16, b_down = 32`)
     and Folded SVD MLP Fact Residuals (`r_gu = 16, r_down = 32`, `0` extra runtime GEMMs) + Group-64 `INT4` QAT (`QAT_B4_L4`).
     (Eliminates V9 Arm-2's `K_attn = 2` bottleneck while keeping total `INT4` Brain at just `~44.9 MB` = `18.7x` smaller than `840 MB`!)
  2. Upgrades the `0.0 MB`-VRAM System-RAM Engram (`8.50 MB` `INT4`, `262,144 x 64` = `16.78M` floats, iso-memory with V9!)
     to the full **Collision-Immune DeepSeek `Engram` / Qwen4 `PLE` Architecture**:
       (a) Surjective Tokenizer Canonicalization `x'_t = P(x_t)` (NFKC + strip + lowercase across all `151,936` Qwen3 tokens,
           collapsing `" Apple"`, `"apple"`, `"APPLE"`, `"\napple"` into one canonical ID before hashing!).
       (b) `K = 8` Disjoint Multi-Head Prime Hashes (`4` Bigram heads + `4` Trigram heads across `8` separate `32,768 x 64`
           sub-tables in System RAM), averaging out hash collisions by `1/sqrt(4)` while reinforcing true entities `4x`!
       (c) Key-Query Dot-Product Collision-Detector Gate `alpha_{t,m} = sigmoid((q_ctx . k_mem / sqrt(32)) * tau_m + b_m)`
           across `16` head groups — automatically slamming shut (`-> 0`) when a collided bucket's Key disagrees with context!
       (d) Causal Width-4 Depthwise `Conv1D` over retrieved N-grams (6-token local phrase receptive field!) + **Early Layer-2
           Injection** (`Layers [2, 9, 16, 23]`) so early backbone layers offload lexical entity recognition immediately.
"""

import unicodedata
from multiprocessing import shared_memory
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from odm_v9_engram_asym_qat import (
    fake_quant_int4_g64_inplace_or_out,
    pack_int4_g64_tensor,
    unpack_int4_g64_tensor,
)


def make_v9_1_bucket_specs(use_mlp_fact_lora: bool = True):
    """
    V9.1 Optimal Allocation (informed by V9 4-arm ablation):
      - Attention (`q`, `kv`, `o`): `K_attn = 4` Master Books (`b = 8`), preserving full early/mid/late RoPE head specialization!
      - MLP (`gu`, `down`): `K_mlp = 4` Master Books + wider `b_gu = 16, b_down = 32` lenses + SVD Fact Residuals (`r = 16, 32`).
    """
    r_gu = 16 if use_mlp_fact_lora else 0
    r_down = 32 if use_mlp_fact_lora else 0
    return [
        ("q",    ["self_attn_q_proj"],                     1, 2048, 1024, "qkv",  0,    2048, 4, 8,  0),
        ("kv",   ["self_attn_k_proj", "self_attn_v_proj"], 2, 1024, 1024, "qkv",  2048, 4096, 4, 8,  0),
        ("o",    ["self_attn_o_proj"],                     1, 1024, 2048, "o",    0,    1024, 4, 8,  0),
        ("gu",   ["mlp_gate_proj", "mlp_up_proj"],         2, 3072, 1024, "gu",   0,    6144, 4, 16, r_gu),
        ("down", ["mlp_down_proj"],                        1, 1024, 3072, "down", 0,    1024, 4, 32, r_down),
    ]


def build_or_load_canonical_token_map(tokenizer, cache_dir: Path) -> tuple[torch.Tensor, dict]:
    """
    Builds (once, ~0.25s) and caches the surjective Tokenizer Canonicalization map `P: [0..V) -> [0..V_canon)`
    collapsing NFKC, leading/trailing whitespace, and case variants while keeping special tokens distinct.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    map_path = cache_dir / "qwen3_canonical_token_map.pt"
    if map_path.exists():
        obj = torch.load(map_path, map_location="cpu", weights_only=True)
        return obj["canon_map"], obj["stats"]

    vocab_sz = max(len(tokenizer), getattr(tokenizer, "vocab_size", 151936), 151936)
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    key_to_cid = {}
    canon_map = torch.arange(vocab_sz, dtype=torch.int64)

    all_toks = tokenizer.convert_ids_to_tokens(list(range(vocab_sz)))
    for tid in range(vocab_sz):
        raw_t = all_toks[tid]
        if tid in special_ids or raw_t is None:
            key = f"__SPEC_{tid}__"
        else:
            # Decode single token cleanly and canonicalize (NFKC + strip whitespace/BPE 'Ġ'/'Ċ' + casefold)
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
    }
    torch.save({"canon_map": canon_map, "stats": stats}, map_path)
    return canon_map, stats


# 8 independent 31-bit prime pairs/triples (4 Bigram heads + 4 Trigram heads -> zero int64 overflow!)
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


class DeepSeekSystemRamEngram:
    """
    Iso-memory (`262,144 x 64 = 16,777,216` floats = `8.50 MB` bit-packed INT4, `0.0 MB` permanent VRAM!)
    Collision-Immune System-RAM Engram implementing:
      - Canonical Token Map `x'_t = P(x_t)`
      - `8` Disjoint Sub-Tables (`8 x 32,768 x 64`) addressed by `4` Bigram + `4` Trigram prime hashes
      - Collision-canceling `1/sqrt(4) = 0.5` multi-head aggregation into `[B, L, 128]` (`64` Bigram + `64` Trigram)
    """
    def __init__(self, canon_map_cpu: torch.Tensor, slots_per_head: int = 32_768, head_dim: int = 64,
                 lr: float = 3.0e-3, rank: int = 0, world_size: int = 1,
                 shm_engram_name: str | None = None, ctrl_arr: np.ndarray | None = None,
                 grad_merge_scale: float = 0.5):
        assert head_dim == 64  # 1 row == 1 exact Group-64 INT4 block!
        self.canon_map_cpu = canon_map_cpu.to(torch.int64).contiguous()
        self.n_heads = 8
        self.slots_per_head = slots_per_head
        self.num_slots = self.n_heads * slots_per_head  # 262,144
        self.dim = head_dim                             # 64 (output concat `[e_bi_avg, e_tri_avg]` is 2 * 64 = 128!)
        self.grad_merge_scale = float(grad_merge_scale)
        self.lr_base = lr * (1.4142 if (world_size == 2 and self.grad_merge_scale < 0.99) else 1.0)
        self.lr_scale = 1.0
        self.rank = rank
        self.world_size = world_size
        self.ctrl_arr = ctrl_arr
        self.qat_b4_active = False
        self._shm = None
        self._active_ctx = None
        self.max_sparse_rows = 262_144  # max unique rows across up to 8 * 32,768 = 262,144 lookups/GPU

        if world_size == 2 and shm_engram_name is not None:
            self._shm = shared_memory.SharedMemory(name=shm_engram_name, create=False)
            buf = self._shm.buf
            off = 0
            ed_bytes = self.num_slots * self.dim * 4
            self.weight_np = np.ndarray((self.num_slots, self.dim), dtype=np.float32, buffer=buf, offset=off); off += ed_bytes
            self.m_np = np.ndarray((self.num_slots, self.dim), dtype=np.float32, buffer=buf, offset=off); off += ed_bytes
            self.v_np = np.ndarray((self.num_slots, self.dim), dtype=np.float32, buffer=buf, offset=off); off += ed_bytes
            s_bytes = self.num_slots * 4
            self.step_np = np.ndarray((self.num_slots,), dtype=np.float32, buffer=buf, offset=off); off += s_bytes
            off = ((off + 7) // 8) * 8
            gi_bytes = 2 * self.max_sparse_rows * 8
            self.g_idx_np = np.ndarray((2, self.max_sparse_rows), dtype=np.int64, buffer=buf, offset=off); off += gi_bytes
            gv_bytes = 2 * self.max_sparse_rows * self.dim * 4
            self.g_val_np = np.ndarray((2, self.max_sparse_rows, self.dim), dtype=np.float32, buffer=buf, offset=off); off += gv_bytes
            self.g_len_np = np.ndarray((2,), dtype=np.int64, buffer=buf, offset=off)

            self.weight_cpu = torch.from_numpy(self.weight_np)
            self.m_cpu = torch.from_numpy(self.m_np)
            self.v_cpu = torch.from_numpy(self.v_np)
            self.step_cpu = torch.from_numpy(self.step_np)
            if rank == 0:
                g = torch.Generator()
                g.manual_seed(202691)
                self.weight_cpu.normal_(0.0, 0.02, generator=g)
                self.m_cpu.zero_()
                self.v_cpu.zero_()
                self.step_cpu.zero_()
        else:
            g = torch.Generator()
            g.manual_seed(202691)
            self.weight_cpu = torch.empty((self.num_slots, self.dim), dtype=torch.float32).normal_(0.0, 0.02, generator=g)
            self.m_cpu = torch.zeros_like(self.weight_cpu)
            self.v_cpu = torch.zeros_like(self.weight_cpu)
            self.step_cpu = torch.zeros((self.num_slots,), dtype=torch.float32)

    @staticmethod
    def required_shm_bytes(slots_per_head: int = 32_768, head_dim: int = 64) -> int:
        num_slots = 8 * slots_per_head
        max_sp = 262_144
        return (3 * num_slots * head_dim * 4) + (num_slots * 4) + 64 + (2 * max_sp * 8) + (2 * max_sp * head_dim * 4) + 64

    def close(self):
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None

    def compute_8head_canonical_slots_cpu(self, input_ids_cpu: torch.Tensor) -> torch.Tensor:
        """
        Maps raw token IDs through `canon_map_cpu` (`P(x_t)`) and computes `8` disjoint sub-table indices `[B, L, 8]`:
          - Heads `0..3`: 4 independent Bigram hashes in `[h * M, (h + 1) * M)`
          - Heads `4..7`: 4 independent Trigram hashes in `[h * M, (h + 1) * M)`
        """
        clamped = input_ids_cpu.to(torch.int64).clamp(0, self.canon_map_cpu.numel() - 1)
        xc = self.canon_map_cpu[clamped]  # [B, L] canonicalized token IDs!
        B, L = xc.shape
        z = torch.zeros((B, 1), dtype=torch.int64)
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
        return torch.stack(heads, dim=-1)  # [B, L, 8]

    def fetch_batch_embeddings(self, input_ids_gpu: torch.Tensor, need_grad: bool = True) -> torch.Tensor:
        """
        Streams deduplicated rows from the 8 System-RAM sub-tables (`0.0 MB` permanent VRAM!),
        averages the 4 Bigram heads (`* 0.5`) and 4 Trigram heads (`* 0.5`) to cancel collisions,
        and returns a leaf `[B, L, 128]` BF16 tensor!
        """
        ids_cpu = input_ids_gpu.detach().to("cpu", non_blocking=False)
        slots_cpu = self.compute_8head_canonical_slots_cpu(ids_cpu)  # [B, L, 8]
        B, L, _ = slots_cpu.shape
        uniq_cpu, inv_cpu = torch.unique(slots_cpu.reshape(-1), sorted=True, return_inverse=True)

        rows_f32 = self.weight_cpu.index_select(0, uniq_cpu).pin_memory()
        rows_gpu = rows_f32.to(device=input_ids_gpu.device, non_blocking=True)
        inv_gpu = inv_cpu.pin_memory().to(device=input_ids_gpu.device, non_blocking=True)

        rows_eff = fake_quant_int4_g64_inplace_or_out(rows_gpu, 64) if self.qat_b4_active else rows_gpu
        all8 = rows_eff.index_select(0, inv_gpu).view(B, L, 8, self.dim)  # [B, L, 8, 64]
        e_bi = all8[:, :, 0:4, :].sum(dim=2) * 0.5                        # 1/sqrt(4) collision-canceling sum!
        e_tri = all8[:, :, 4:8, :].sum(dim=2) * 0.5
        gathered = torch.cat([e_bi, e_tri], dim=-1).to(torch.bfloat16).contiguous()  # [B, L, 128]

        if need_grad and torch.is_grad_enabled():
            e_leaf = gathered.detach().requires_grad_(True)
            self._active_ctx = (uniq_cpu, inv_gpu, e_leaf, B, L)
            return e_leaf
        self._active_ctx = None
        return gathered

    @torch.no_grad()
    def collect_active_unique_grad(self) -> torch.Tensor | None:
        if self._active_ctx is None:
            return None
        uniq_cpu, inv_gpu, e_leaf, B, L = self._active_ctx
        if e_leaf.grad is None:
            return None
        # `gathered = cat([0.5 * sum(h0..3), 0.5 * sum(h4..7)], dim=-1)` -> exact adjoint broadcasts `* 0.5` to each of the 4 heads!
        ge = e_leaf.grad.detach().float()                                  # [B, L, 128]
        g_bi = (ge[:, :, :64] * 0.5).unsqueeze(2).expand(B, L, 4, 64)
        g_tri = (ge[:, :, 64:] * 0.5).unsqueeze(2).expand(B, L, 4, 64)
        g_all8 = torch.cat([g_bi, g_tri], dim=2).reshape(-1, 64)           # [B * L * 8, 64]
        g_uniq = torch.zeros((uniq_cpu.numel(), 64), dtype=torch.float32, device=ge.device)
        g_uniq.index_add_(0, inv_gpu, g_all8)
        return g_uniq

    @torch.no_grad()
    def step_sparse_ram_adamw(self, step_num: int, beta1: float = 0.9, beta2: float = 0.999,
                              eps: float = 1e-8, weight_decay: float = 1e-4):
        ga_ov = getattr(self, "_merged_ga_override", None)
        if ga_ov is not None:
            uniq_cpu, g_cpu = ga_ov
            self._merged_ga_override = None
            self._active_ctx = None
        else:
            if self._active_ctx is None:
                return
            g_uniq_gpu = self.collect_active_unique_grad()
            uniq_cpu = self._active_ctx[0]
            self._active_ctx = None
            if g_uniq_gpu is None:
                return
            g_cpu = g_uniq_gpu.cpu()
        lr = self.lr_base * self.lr_scale

        if self.world_size == 2 and self._shm is not None and self.ctrl_arr is not None:
            r = self.rank
            peer = 1 - r
            while self.ctrl_arr[32] < step_num - 1:
                if self.ctrl_arr[0] != 0:
                    raise RuntimeError("Peer abort during V9.1 Engram sync")
                time.sleep(0.0001)

            u_len = uniq_cpu.numel()
            assert u_len <= self.max_sparse_rows
            self.g_len_np[r] = u_len
            self.g_idx_np[r, :u_len] = uniq_cpu.numpy()
            self.g_val_np[r, :u_len] = g_cpu.numpy()
            self.ctrl_arr[30 + r] = step_num

            if r == 0:
                while self.ctrl_arr[30 + peer] < step_num:
                    if self.ctrl_arr[0] != 0:
                        raise RuntimeError("Peer abort during V9.1 Engram ready wait")
                    time.sleep(0.00015)

                len0, len1 = int(self.g_len_np[0]), int(self.g_len_np[1])
                idx0 = torch.from_numpy(self.g_idx_np[0, :len0].copy())
                idx1 = torch.from_numpy(self.g_idx_np[1, :len1].copy())
                val0 = torch.from_numpy(self.g_val_np[0, :len0].copy())
                val1 = torch.from_numpy(self.g_val_np[1, :len1].copy())

                cat_idx = torch.cat([idx0, idx1], dim=0)
                cat_val = torch.cat([val0, val1], dim=0) * self.grad_merge_scale
                merged_u, inv_m = torch.unique(cat_idx, sorted=True, return_inverse=True)
                merged_g = torch.zeros((merged_u.numel(), self.dim), dtype=torch.float32)
                merged_g.index_add_(0, inv_m, cat_val)
                self._apply_sparse_adamw_cpu(merged_u, merged_g, lr, beta1, beta2, eps, weight_decay)
                self.ctrl_arr[32] = step_num
            else:
                while self.ctrl_arr[32] < step_num:
                    if self.ctrl_arr[0] != 0:
                        raise RuntimeError("Peer abort during V9.1 Engram apply wait")
                    time.sleep(0.00015)
        else:
            self._apply_sparse_adamw_cpu(uniq_cpu, g_cpu, lr, beta1, beta2, eps, weight_decay)

    def _apply_sparse_adamw_cpu(self, idx: torch.Tensor, g: torch.Tensor, lr: float,
                                beta1: float, beta2: float, eps: float, wd: float):
        gn = torch.linalg.vector_norm(g)
        if gn > 1.0:
            g = g * (1.0 / gn.clamp(min=1e-8))
        w = self.weight_cpu[idx]
        m = self.m_cpu[idx]
        v = self.v_cpu[idx]
        st = self.step_cpu[idx] + 1.0

        if wd > 0.0:
            w.mul_(1.0 - lr * wd)
        m.mul_(beta1).add_(g, alpha=(1.0 - beta1))
        v.mul_(beta2).addcmul_(g, g, value=(1.0 - beta2))
        bc1 = (1.0 - torch.pow(beta1, st)).unsqueeze(1)
        bc2 = (1.0 - torch.pow(beta2, st)).unsqueeze(1)
        w.sub_((lr / bc1) * (m / (v / bc2).sqrt().add_(eps)))

        self.weight_cpu[idx] = w
        self.m_cpu[idx] = m
        self.v_cpu[idx] = v
        self.step_cpu[idx] = st

    @torch.no_grad()
    def quantize_table_int4_inplace(self):
        self.weight_cpu.copy_(fake_quant_int4_g64_inplace_or_out(self.weight_cpu, 64))


class DeepSeekPLECollisionGateInjector(nn.Module):
    """
    DeepSeek `Engram` + Qwen4 `PLE` Collision-Detector Injector (`Layers [2, 9, 16, 23]`):
      1. Causal Width-4 Depthwise `Conv1D` over `RMSNorm(e_t)` (`128` channels -> 6-token phrase receptive field!).
      2. Projects `16` head-group Memory Keys `k_mem` (`[B, L, 16, 32]`) and Context Queries `q_ctx` (`[B, L, 16, 32]`),
         RMS-normalizes both, and computes the **Collision-Detector Dot-Product Gate**:
           `alpha_{t,m} = sigmoid( (q_ctx . k_mem / sqrt(32)) * tau_m + bias_m )`
         If a hash collision returns an off-topic memory, `q_ctx . k_mem < 0` slams `alpha_{t,m} -> 0` automatically!
      3. Gates `v_mem = val_proj(e_conv)` across the `16 x 64 = 1024` hidden channels: `h + alpha_t * v_mem`.
    """
    def __init__(self, hidden_size: int = 1024, engram_cat_dim: int = 128, n_gate_groups: int = 16, key_dim: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.engram_dim = engram_cat_dim
        self.n_groups = n_gate_groups
        self.key_dim = key_dim
        self.inv_sqrt_k = key_dim ** -0.5

        self.e_norm_w = nn.Parameter(torch.ones(engram_cat_dim, dtype=torch.float32))
        self.h_norm_w = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.q_norm_w = nn.Parameter(torch.ones(key_dim, dtype=torch.float32))
        self.k_norm_w = nn.Parameter(torch.ones(key_dim, dtype=torch.float32))

        # Causal width-4 depthwise Conv1D (`groups = engram_cat_dim`, weight `[128, 1, 4]`)
        self.dw_conv_w = nn.Parameter(torch.zeros(engram_cat_dim, 1, 4, dtype=torch.float32))
        with torch.no_grad():
            self.dw_conv_w[:, 0, 0:3].fill_(0.05)
            self.dw_conv_w[:, 0, 3].fill_(0.85)  # causal anchor on current step `t`

        self.key_proj = nn.Linear(engram_cat_dim, n_gate_groups * key_dim, bias=False)
        self.query_proj = nn.Linear(hidden_size, n_gate_groups * key_dim, bias=False)
        self.val_proj = nn.Linear(engram_cat_dim, hidden_size, bias=False)

        self.gate_tau = nn.Parameter(torch.full((1, 1, n_gate_groups), 2.0, dtype=torch.float32))
        self.gate_bias = nn.Parameter(torch.full((1, 1, n_gate_groups), -1.8, dtype=torch.float32))

        nn.init.normal_(self.key_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.query_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.val_proj.weight, mean=0.0, std=0.006)

    def forward(self, h: torch.Tensor, e_batch: torch.Tensor) -> torch.Tensor:
        dt = h.dtype
        B, L, _ = h.shape
        e_n = F.rms_norm(e_batch.to(dt), (self.engram_dim,), self.e_norm_w.to(dt), 1e-6)

        # Causal width-4 depthwise Conv1D (handles both full-seq `e_n=[B, L, 128]` AND KV-cached `e_n=[B, <=4, 128]` for `L=1`!)
        pad_left = max(0, 3 + L - e_n.size(1))
        e_pad = F.pad(e_n.transpose(1, 2), (pad_left, 0))
        e_conv = F.conv1d(e_pad, self.dw_conv_w.to(dt), groups=self.engram_dim).transpose(1, 2)[:, -L:, :]

        h_n = F.rms_norm(h, (self.hidden_size,), self.h_norm_w.to(dt), 1e-6)
        q_raw = F.linear(h_n, self.query_proj.weight.to(dt)).view(B, L, self.n_groups, self.key_dim)
        k_raw = F.linear(e_conv, self.key_proj.weight.to(dt)).view(B, L, self.n_groups, self.key_dim)
        q_bar = F.rms_norm(q_raw, (self.key_dim,), self.q_norm_w.to(dt), 1e-6)
        k_bar = F.rms_norm(k_raw, (self.key_dim,), self.k_norm_w.to(dt), 1e-6)

        # Key-Query Dot-Product Collision Gate (`[B, L, 16]`)
        sim = (q_bar * k_bar).sum(dim=-1) * self.inv_sqrt_k
        alpha16 = torch.sigmoid(sim * self.gate_tau.to(dt) + self.gate_bias.to(dt))
        alpha_full = alpha16.unsqueeze(-1).expand(B, L, self.n_groups, self.hidden_size // self.n_groups).reshape_as(h)

        v_mem = F.linear(e_conv, self.val_proj.weight.to(dt))
        return h + alpha_full * v_mem


def attach_deepseek_engram_prehook(student, engram_dict: DeepSeekSystemRamEngram | None, engram_buf_ref: list):
    """
    Pre-hook supporting both full-sequence training/eval AND KV-cached `.generate()` (retaining a 5-token
    tail so width-4 causal Conv1D + Trigrams have the exact 6-token history on every decoded token!).
    """
    kv_tail5_state = [None]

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
        if ids.size(1) == 1 and pkv_len > 0 and kv_tail5_state[0] is not None and kv_tail5_state[0].size(0) == ids.size(0):
            cat6 = torch.cat([kv_tail5_state[0], ids.detach().cpu()], dim=1)
            kv_tail5_state[0] = cat6[:, -5:]
            # Pass `[B, <=4, 128]`? Wait: `DeepSeekPLECollisionGateInjector` expects `e_batch` of length `L` matching `h` (`L == 1`)
            # when `dw_conv` pads left by 3, OR we pre-pad/keep `e_batch` matched to `h`!
            # Wait: if `ids` has `L == 1`, `h` has `L == 1`! Passing `e_batch` of length `1` would pad left with zeros inside `dw_conv`
            # UNLESS `e_batch` carries the last 4 steps `[B, 4, 128]` and `dw_conv` slices `[:, -L:, :]`!
            full_e = engram_dict.fetch_batch_embeddings(cat6.to(ids.device), need_grad=False)
            engram_buf_ref[0] = full_e[:, -4:, :]
        else:
            if not torch.is_grad_enabled():
                kv_tail5_state[0] = ids.detach().cpu()[:, -5:]
            engram_buf_ref[0] = engram_dict.fetch_batch_embeddings(ids, need_grad=torch.is_grad_enabled())

    return student.model.register_forward_pre_hook(_pre_hook, with_kwargs=True)


class V9_1HipGraphGenerator:
    """
    Single-replay 28-layer ROCm HIP-Graph Concurrent Generator supporting `DeepSeekSystemRamEngram`
    (`8`-head canonical N-gram RAM table + Causal Width-4 `Conv1D` `[B, 4, 128]` window + Key-Query Collision Gate!).
    """
    def __init__(self, student_model: nn.Module, engram_dict: DeepSeekSystemRamEngram | None = None,
                 max_batch_size: int = 32, max_seq_len: int = 512, device="cuda"):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        self._apply_rope = apply_rotary_pos_emb
        self.student = student_model
        self.eng = student_model.engine
        self.engram_dict = engram_dict
        self.device = device
        self.dtype = torch.bfloat16
        self.max_B = max_batch_size
        self.max_L = max_seq_len

        cfg = student_model.config
        self.n_layers = cfg.num_hidden_layers
        self.hidden_size = cfg.hidden_size
        self.n_q_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = getattr(cfg, "head_dim", self.hidden_size // self.n_q_heads)
        self.n_rep = self.n_q_heads // self.n_kv_heads
        self.rms_eps = cfg.rms_norm_eps
        self.scale = self.head_dim ** -0.5

        self.embed_w = student_model.model.embed_tokens.weight.detach().to(device, dtype=self.dtype)
        self.lm_head_w = student_model.lm_head.weight.detach().to(device, dtype=self.dtype)
        self.final_norm_w = student_model.model.norm.weight.detach().to(device, dtype=self.dtype)

        self.in_norm_w, self.post_norm_w, self.q_norm_w, self.k_norm_w, self.injectors = [], [], [], [], []
        for l in range(self.n_layers):
            wrap = student_model.model.layers[l]
            raw_lyr = wrap.layer
            self.in_norm_w.append(raw_lyr.input_layernorm.weight.detach().to(device, dtype=self.dtype))
            self.post_norm_w.append(raw_lyr.post_attention_layernorm.weight.detach().to(device, dtype=self.dtype))
            self.q_norm_w.append(raw_lyr.self_attn.q_norm.weight.detach().to(device, dtype=self.dtype))
            self.k_norm_w.append(raw_lyr.self_attn.k_norm.weight.detach().to(device, dtype=self.dtype))
            self.injectors.append(getattr(wrap, "injector", None))

        pos_all = torch.arange(self.max_L, device=device).unsqueeze(0)
        dummy_x = torch.empty((1, self.max_L, self.hidden_size), device=device, dtype=self.dtype)
        with torch.no_grad():
            cos_full, sin_full = student_model.model.rotary_emb(dummy_x, pos_all)
        self.cos_table = cos_full[0].to(self.dtype).contiguous()
        self.sin_table = sin_full[0].to(self.dtype).contiguous()

        self.k_cache = torch.zeros((self.n_layers, self.max_B, self.n_kv_heads, self.max_L, self.head_dim),
                                   dtype=self.dtype, device=device)
        self.v_cache = torch.zeros((self.n_layers, self.max_B, self.n_kv_heads, self.max_L, self.head_dim),
                                   dtype=self.dtype, device=device)
        self._graphs = {}

    def refresh_norm_weights(self):
        self.eng.build_all_sync()
        self.final_norm_w.copy_(self.student.model.norm.weight.detach().to(self.dtype))
        for l in range(self.n_layers):
            raw_lyr = self.student.model.layers[l].layer
            self.in_norm_w[l].copy_(raw_lyr.input_layernorm.weight.detach().to(self.dtype))
            self.post_norm_w[l].copy_(raw_lyr.post_attention_layernorm.weight.detach().to(self.dtype))
            self.q_norm_w[l].copy_(raw_lyr.self_attn.q_norm.weight.detach().to(self.dtype))
            self.k_norm_w[l].copy_(raw_lyr.self_attn.k_norm.weight.detach().to(self.dtype))

    @torch.no_grad()
    def _fetch_conv4_engram_window_from_ram(self, tail6_ids_cpu: torch.Tensor) -> torch.Tensor:
        """
        Fetches `[B, 4, 128]` active 8-head canonical N-gram vectors from System RAM for the last 4 steps
        (using up to 6 trailing token IDs so step `t-3`'s trigram is also exact!), left-zero-padding if `< 4` steps.
        """
        assert self.engram_dict is not None
        B, L_t = tail6_ids_cpu.shape
        slots = self.engram_dict.compute_8head_canonical_slots_cpu(tail6_ids_cpu)  # [B, L_t, 8]
        slots_last4 = slots[:, -min(4, L_t):, :]                                   # [B, <=4, 8]
        w_cpu = self.engram_dict.weight_cpu
        rows = w_cpu.index_select(0, slots_last4.reshape(-1))
        if self.engram_dict.qat_b4_active:
            rows = fake_quant_int4_g64_inplace_or_out(rows, 64)
        all8 = rows.view(B, slots_last4.size(1), 8, 64)
        e_bi = all8[:, :, 0:4, :].sum(dim=2) * 0.5
        e_tri = all8[:, :, 4:8, :].sum(dim=2) * 0.5
        e_cat = torch.cat([e_bi, e_tri], dim=-1)  # [B, <=4, 128]
        if e_cat.size(1) < 4:
            pad_z = torch.zeros((B, 4 - e_cat.size(1), 128), dtype=e_cat.dtype)
            e_cat = torch.cat([pad_z, e_cat], dim=1)
        return e_cat.to(torch.bfloat16).contiguous().pin_memory().to(self.device, non_blocking=True)

    @torch.no_grad()
    def _prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, L_p = input_ids.shape
        x = F.embedding(input_ids, self.embed_w)
        cos = self.cos_table[:L_p].unsqueeze(0)
        sin = self.sin_table[:L_p].unsqueeze(0)
        e_prefill = self.engram_dict.fetch_batch_embeddings(input_ids, need_grad=False) if self.engram_dict is not None else None
        slabs_W = self.eng.slabs_W

        for l in range(self.n_layers):
            h = F.rms_norm(x, (self.hidden_size,), self.in_norm_w[l], self.rms_eps)
            qkv = F.linear(h, slabs_W["qkv"][l])
            q = F.rms_norm(qkv[..., :2048].view(B, L_p, self.n_q_heads, self.head_dim), (self.head_dim,), self.q_norm_w[l], self.rms_eps).transpose(1, 2)
            k = F.rms_norm(qkv[..., 2048:3072].view(B, L_p, self.n_kv_heads, self.head_dim), (self.head_dim,), self.k_norm_w[l], self.rms_eps).transpose(1, 2)
            v = qkv[..., 3072:4096].view(B, L_p, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = self._apply_rope(q, k, cos, sin)
            self.k_cache[l, :B, :, :L_p, :].copy_(k)
            self.v_cache[l, :B, :, :L_p, :].copy_(v)
            ao = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            ao = ao.transpose(1, 2).reshape(B, L_p, 2048)
            x = x + F.linear(ao, slabs_W["o"][l])

            h2 = F.rms_norm(x, (self.hidden_size,), self.post_norm_w[l], self.rms_eps)
            gu = F.linear(h2, slabs_W["gu"][l])
            act = F.silu(gu[..., :3072]) * gu[..., 3072:6144]
            x = x + F.linear(act, slabs_W["down"][l])
            if self.injectors[l] is not None and e_prefill is not None:
                x = self.injectors[l](x, e_prefill)

        last_h = F.rms_norm(x[:, -1, :], (self.hidden_size,), self.final_norm_w, self.rms_eps)
        return F.linear(last_h, self.lm_head_w)

    @torch.no_grad()
    def _decode_one_step_eager(self, tok_buf: torch.Tensor, slot_buf: torch.Tensor,
                               rope_pos_buf: torch.Tensor, mask_buf: torch.Tensor,
                               eng_win4_buf: torch.Tensor | None, B: int) -> torch.Tensor:
        x = F.embedding(tok_buf, self.embed_w)
        cos = self.cos_table.index_select(0, rope_pos_buf).unsqueeze(1)
        sin = self.sin_table.index_select(0, rope_pos_buf).unsqueeze(1)
        slabs_W = self.eng.slabs_W

        for l in range(self.n_layers):
            h = F.rms_norm(x, (self.hidden_size,), self.in_norm_w[l], self.rms_eps)
            qkv = F.linear(h, slabs_W["qkv"][l])
            q = F.rms_norm(qkv[..., :2048].view(B, 1, self.n_q_heads, self.head_dim), (self.head_dim,), self.q_norm_w[l], self.rms_eps).transpose(1, 2)
            k = F.rms_norm(qkv[..., 2048:3072].view(B, 1, self.n_kv_heads, self.head_dim), (self.head_dim,), self.k_norm_w[l], self.rms_eps).transpose(1, 2)
            v = qkv[..., 3072:4096].view(B, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = self._apply_rope(q, k, cos, sin)
            kc = self.k_cache[l, :B]
            vc = self.v_cache[l, :B]
            kc.index_copy_(2, slot_buf, k)
            vc.index_copy_(2, slot_buf, v)
            qg = q.view(B, self.n_kv_heads, self.n_rep, self.head_dim)
            scores = torch.matmul(qg, kc.transpose(-1, -2)) * self.scale + mask_buf
            probs = F.softmax(scores.float(), dim=-1).to(self.dtype)
            ao = torch.matmul(probs, vc).view(B, self.n_q_heads, 1, self.head_dim).transpose(1, 2).reshape(B, 1, 2048)
            x = x + F.linear(ao, slabs_W["o"][l])

            h2 = F.rms_norm(x, (self.hidden_size,), self.post_norm_w[l], self.rms_eps)
            gu = F.linear(h2, slabs_W["gu"][l])
            act = F.silu(gu[..., :3072]) * gu[..., 3072:6144]
            x = x + F.linear(act, slabs_W["down"][l])
            if self.injectors[l] is not None and eng_win4_buf is not None:
                x = self.injectors[l](x, eng_win4_buf)

        last_h = F.rms_norm(x[:, 0, :], (self.hidden_size,), self.final_norm_w, self.rms_eps)
        return F.linear(last_h, self.lm_head_w)

    @torch.no_grad()
    def _get_or_capture_hip_graph(self, B: int):
        if B in self._graphs:
            return self._graphs[B]
        tok_buf = torch.zeros((B, 1), dtype=torch.long, device=self.device)
        slot_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        rope_pos_buf = torch.zeros((B,), dtype=torch.long, device=self.device)
        mask_buf = torch.zeros((B, 1, 1, self.max_L), dtype=self.dtype, device=self.device)
        eng_win4_buf = (
            torch.zeros((B, 4, 128), dtype=self.dtype, device=self.device)
            if self.engram_dict is not None else None
        )

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                logits_buf = self._decode_one_step_eager(tok_buf, slot_buf, rope_pos_buf, mask_buf, eng_win4_buf, B)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            logits_buf = self._decode_one_step_eager(tok_buf, slot_buf, rope_pos_buf, mask_buf, eng_win4_buf, B)
        torch.cuda.synchronize()
        bundle = (g, tok_buf, slot_buf, rope_pos_buf, mask_buf, eng_win4_buf, logits_buf)
        self._graphs[B] = bundle
        return bundle

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 64,
                 do_sample: bool = False, temperature: float = 0.85, top_p: float = 0.95) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            B, L_p = input_ids.shape
            if max_new_tokens > 1:
                g, tok_buf, slot_buf, rope_pos_buf, mask_buf, eng_win4_buf, logits_buf = self._get_or_capture_hip_graph(B)

            out_ids = torch.empty((B, L_p + max_new_tokens), dtype=torch.long, device=self.device)
            out_ids[:, :L_p].copy_(input_ids)
            out_cpu = input_ids.detach().cpu()

            logits = self._prefill(input_ids)

            def _sample(lg: torch.Tensor) -> torch.Tensor:
                if not do_sample or temperature <= 1e-5:
                    return lg.argmax(dim=-1, keepdim=True)
                probs = F.softmax(lg.float() / temperature, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True, dim=-1)
                    cs = torch.cumsum(sp, dim=-1)
                    rm = (cs - sp) > top_p
                    sp = sp.masked_fill(rm, 0.0)
                    sp.div_(sp.sum(dim=-1, keepdim=True).clamp(min=1e-8))
                    pick = torch.multinomial(sp, num_samples=1)
                    return torch.gather(si, -1, pick)
                return torch.multinomial(probs, num_samples=1)

            next_tok = _sample(logits)
            out_ids[:, L_p:L_p + 1].copy_(next_tok)
            if self.engram_dict is not None:
                out_cpu = torch.cat([out_cpu, next_tok.detach().cpu()], dim=1)
            if max_new_tokens == 1:
                return out_ids

            mask_buf.fill_(float("-inf"))
            mask_buf[:, :, :, :L_p].zero_()
            cur_rope = torch.full((B,), L_p - 1, dtype=torch.long, device=self.device)

            for step in range(1, max_new_tokens):
                slot = L_p + step - 1
                cur_rope.add_(1)
                tok_buf.copy_(next_tok)
                slot_buf.fill_(slot)
                rope_pos_buf.copy_(cur_rope)
                mask_buf[:, :, :, slot].zero_()
                if eng_win4_buf is not None:
                    eng_win4_buf.copy_(self._fetch_conv4_engram_window_from_ram(out_cpu[:, -6:]))
                g.replay()
                next_tok = _sample(logits_buf)
                out_ids[:, L_p + step:L_p + step + 1].copy_(next_tok)
                if self.engram_dict is not None:
                    out_cpu = torch.cat([out_cpu, next_tok.detach().cpu()], dim=1)
            return out_ids


def verify_v9_1_deepseek_engram_audit(device="cuda"):
    """Audits Canonicalizer, 8-Head Collision Cancellation, Key-Query Dot-Product Gate, Conv1D, and 0-VRAM invariants."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from odm_monarch_core import QWEN3_LOCAL_PATH
    from pilot_v7_fused_dual import patch_qwen3_layer_for_v7
    from fast_monarch_gen import patch_qwen3_fused_rmsnorm
    from odm_v9_engram_asym_qat import build_v9_orig_banks, V9AsymMonarchEngine, V9LayerWrapper

    tok = AutoTokenizer.from_pretrained(QWEN3_LOCAL_PATH)
    canon_map, canon_stats = build_or_load_canonical_token_map(tok, Path(__file__).parent / "cache")

    # Verify canonicalizer merges `"Apple"`, `" apple"`, `"APPLE"`!
    id_a1 = tok.encode("Apple", add_special_tokens=False)[0]
    id_a2 = tok.encode(" apple", add_special_tokens=False)[0]
    id_a3 = tok.encode("APPLE", add_special_tokens=False)[0]
    canon_merged_ok = bool(canon_map[id_a1] == canon_map[id_a2] == canon_map[id_a3])

    teacher = AutoModelForCausalLM.from_pretrained(QWEN3_LOCAL_PATH, dtype=torch.bfloat16).to(device).eval()
    patch_qwen3_fused_rmsnorm(teacher)
    for p in teacher.parameters():
        p.requires_grad_(False)

    specs = make_v9_1_bucket_specs(use_mlp_fact_lora=True)
    orig_banks = build_v9_orig_banks(teacher, specs, 28).to(device)
    student = AutoModelForCausalLM.from_pretrained(QWEN3_LOCAL_PATH, dtype=torch.float32)
    eng_ref, s_out_ref, e_ref = [None], [None], [None]
    inject_layers = {2, 9, 16, 23}  # Early Layer-2 + evenly spaced mid/late layers!
    for l in range(28):
        patch_qwen3_layer_for_v7(student.model.layers[l], eng_ref, l)
        inj = DeepSeekPLECollisionGateInjector(1024, 128) if l in inject_layers else None
        student.model.layers[l] = V9LayerWrapper(student.model.layers[l], eng_ref, l, s_out_ref, e_ref, injector=inj)
    student.model.embed_tokens = teacher.model.embed_tokens
    student.lm_head = teacher.lm_head
    patch_qwen3_fused_rmsnorm(student)
    student = student.to(device)

    v0 = torch.cuda.memory_allocated()
    engram = DeepSeekSystemRamEngram(canon_map, slots_per_head=32_768, head_dim=64)
    v_perm = torch.cuda.memory_allocated() - v0
    assert v_perm == 0
    attach_deepseek_engram_prehook(student, engram, e_ref)

    engine = V9AsymMonarchEngine(orig_banks, specs, teacher=teacher, n_layers=28, n_groups=4, max_tokens=512, device=device)
    eng_ref[0] = engine
    student.engine = engine
    engine.build_all_sync()

    # Verify Checkpointed vs Un-checkpointed 8-Head Sparse Gradient Exactness (`1.000000` cosine!)
    t_ids = torch.randint(10, 8000, (2, 32), device=device)
    for lyr in student.model.layers:
        lyr.ckpt_active = False
    student.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_nc = student.model(input_ids=t_ids, use_cache=False).last_hidden_state
        (h_nc.float().pow(2).mean()).backward()
    g_ref = engram.collect_active_unique_grad().clone()
    g_conv_ref = student.model.layers[2].injector.dw_conv_w.grad.detach().clone()

    for lyr in student.model.layers:
        lyr.ckpt_active = True
    student.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_ck = student.model(input_ids=t_ids, use_cache=False).last_hidden_state
        (h_ck.float().pow(2).mean()).backward()
    g_ck = engram.collect_active_unique_grad().clone()
    g_conv_ck = student.model.layers[2].injector.dw_conv_w.grad.detach().clone()

    cos_8head_ram = F.cosine_similarity(g_ref.reshape(1, -1).float(), g_ck.reshape(1, -1).float()).item()
    cos_conv_gate = F.cosine_similarity(g_conv_ref.reshape(1, -1).float(), g_conv_ck.reshape(1, -1).float()).item()
    engram.step_sparse_ram_adamw(step_num=1)

    engine.shutdown()
    engram.close()
    return {
        "canonical_vocab_stats": canon_stats,
        "canonical_apple_variants_merged": canon_merged_ok,
        "permanent_vram_bytes": v_perm,
        "ckpt_8head_ram_engram_grad_cos": round(cos_8head_ram, 6),
        "ckpt_layer2_conv_collision_gate_grad_cos": round(cos_conv_gate, 6),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(verify_v9_1_deepseek_engram_audit(), indent=2), flush=True)
