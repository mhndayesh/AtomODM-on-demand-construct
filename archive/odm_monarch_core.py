"""
odm_monarch_core.py
-------------------
Core primitives for On-Demand Construct Models (ODM) / Multi-Book Monarch (`Qwen3-0.6B`):
  1. `SafeFastMonarchBank` (`I + delta` residual block-diagonal lenses + shared `K`-Book reconstruction)
  2. Activation-covariance collection (`collect_input_covariances`) & `Stage-1B` spectral warm-start (`stage1b_upgraded_warmstart`)
  3. High-throughput data pipelines (`ThreeTierCappedDataSystem` <= 40 GB RAM slab & `RandomSpanPinnedStreamer` with H2D stream-race events)
  4. Checkpoint exporters & loaders (`FP32` master + real `65.43 MB` bit-packed `PTQ_B8_L4`: `INT8` books + `2xINT4`-per-`uint8` lenses with `bfloat16` scales)
  5. Next-token Teacher-Student agreement (`eval_teacher_agreement`) and inner 4-Book numerical telemetry (`collect_inner_book_telemetry`)
"""

import math
import os
from pathlib import Path
import queue
import threading
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

_LOCAL_QWEN3_SNAPSHOT = Path(
    r"C:\Users\mhnda\.cache\huggingface\hub\models--Qwen--Qwen3-0.6B"
    r"\snapshots\c1899de289a04d12100db370d81485cdf75e47ca"
)
QWEN3_LOCAL_PATH = (
    str(_LOCAL_QWEN3_SNAPSHOT)
    if _LOCAL_QWEN3_SNAPSHOT.exists()
    else os.environ.get("QWEN3_MODEL_PATH", "Qwen/Qwen3-0.6B")
)

PROJ_SPECS = [
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
]

CURRICULUM_SEED_PROMPTS = [
    "Explain step by step how a computer CPU executes instructions in memory:",
    "In physics, the laws of thermodynamics govern energy, heat, and entropy. First,",
    "A clear Python tutorial on data structures (lists, dictionaries, trees, and graphs):\n```python\n",
    "World history overview: key scientific, cultural, and economic turning points from ancient civilizations to the modern era.\n1.",
    "Mathematics lesson: understanding linear algebra, matrices, eigenvalues, and probability distributions in plain language.\n",
    "Biology and medicine: how human cells, DNA transcription, enzymes, and the immune system work together:\n",
    "Economics and engineering: how modern power grids, semiconductor fabs, and global supply chains operate:\n",
    " Logical reasoning puzzle and step-by-step deduction:\nQuestion: If every",
    "Astronomy and Earth science: how stars form, fuse elements, and shape planetary climates over billions of years:\n",
    "Clear writing and grammar guide: how to structure an argument, summarize complex research, and avoid logical fallacies:\n",
]


def _unwrap_hid(o):
    return o if isinstance(o, torch.Tensor) else o[0]


def _set_model_ckpt_flag(student, flag: bool):
    for lyr in student.model.layers:
        if hasattr(lyr, "ckpt_active"):
            lyr.ckpt_active = flag


def quantize_per_row_symmetric(t: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    flat = t.float().reshape(t.size(0), -1)
    amax = flat.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = amax / qmax
    q = torch.clamp(torch.round(flat / scale), -qmax, qmax)
    return (q * scale).reshape_as(t).to(t.dtype)


# ============================================================
# 1. `I + delta` Multi-Book Monarch Bank (Batched Stage-1B + Light Step Cache)
# ============================================================
class SafeFastMonarchBank(nn.Module):
    def __init__(self, n_layers: int, out_dim: int, in_dim: int,
                 n_books: int = 4, b: int = 8):
        super().__init__()
        self.n_layers = n_layers
        self.n_books = n_books
        self.out_dim = out_dim
        self.in_dim = in_dim
        self.b = b
        self.nb_out = out_dim // b
        self.nb_in = in_dim // b
        self.shift_r = out_dim // 2 + b // 2
        self.shift_c = in_dim // 2 + b // 2

        self.books = nn.Parameter(torch.randn(n_books, out_dim, in_dim) * (1.0 / math.sqrt(in_dim)))
        self.A_delta = nn.Parameter(torch.zeros(n_layers, self.nb_out, b, b))
        self.B_delta = nn.Parameter(torch.zeros(n_layers, self.nb_in, b, b))
        self.C_delta = nn.Parameter(torch.randn(n_layers, self.nb_out, b, b) * 0.01)
        self.D_delta = nn.Parameter(torch.randn(n_layers, self.nb_in, b, b) * 0.01)

        self.register_buffer("eye_b", torch.eye(b).view(1, 1, b, b))
        self.register_buffer("layer_to_book", torch.tensor([(l * n_books) // n_layers for l in range(n_layers)], dtype=torch.long))
        self._step_cache = None

    def prepare_light_cache(self, dtype=torch.bfloat16):
        bk = self.books.to(dtype)
        bk_r = torch.roll(bk, shifts=(self.shift_r, self.shift_c), dims=(1, 2))
        eye = self.eye_b.to(dtype)
        A = (eye + self.A_delta.to(dtype)).contiguous()
        Bt = (eye + self.B_delta.to(dtype)).transpose(-1, -2).contiguous()
        C = self.C_delta.to(dtype).contiguous()
        Dt = self.D_delta.to(dtype).transpose(-1, -2).contiguous()
        self._step_cache = (bk, bk_r, A, Bt, C, Dt)

    def clear_cache(self):
        self._step_cache = None

    def reconstruct_layer(self, l: int, dtype=torch.bfloat16):
        if self._step_cache is None:
            self.prepare_light_cache(dtype)
        bk, bk_r, A, Bt, C, Dt = self._step_cache
        k = int(self.layer_to_book[l].item())
        L0 = bk[k]
        L0_r = bk_r[k]

        t1 = torch.bmm(A[l], L0.view(self.nb_out, self.b, self.in_dim)).reshape(self.out_dim, self.in_dim)
        W1 = torch.bmm(t1.view(self.out_dim, self.nb_in, self.b).transpose(0, 1), Bt[l]).transpose(0, 1).reshape(self.out_dim, self.in_dim)

        t2 = torch.bmm(C[l], L0_r.view(self.nb_out, self.b, self.in_dim)).reshape(self.out_dim, self.in_dim)
        W2 = torch.bmm(t2.view(self.out_dim, self.nb_in, self.b).transpose(0, 1), Dt[l]).transpose(0, 1).reshape(self.out_dim, self.in_dim)
        return W1 + W2

    def reconstruct_all_layers(self, dtype=torch.bfloat16):
        """Batched reconstruction of all 28 layers in 4 GPU `bmm` calls (used in Stage-1B warm-start)."""
        N = self.n_layers
        bk = self.books.to(dtype)
        bk_r = torch.roll(bk, shifts=(self.shift_r, self.shift_c), dims=(1, 2))
        L_all = bk[self.layer_to_book]
        Lr_all = bk_r[self.layer_to_book]
        eye = self.eye_b.to(dtype)

        A = (eye + self.A_delta.to(dtype)).reshape(N * self.nb_out, self.b, self.b)
        Bt = (eye + self.B_delta.to(dtype)).transpose(-1, -2).contiguous().reshape(N * self.nb_in, self.b, self.b)
        C = self.C_delta.to(dtype).reshape(N * self.nb_out, self.b, self.b)
        Dt = self.D_delta.to(dtype).transpose(-1, -2).contiguous().reshape(N * self.nb_in, self.b, self.b)

        t1 = torch.bmm(A, L_all.reshape(N * self.nb_out, self.b, self.in_dim)).reshape(N, self.out_dim, self.in_dim)
        t1_b = t1.view(N, self.out_dim, self.nb_in, self.b).permute(0, 2, 1, 3).reshape(N * self.nb_in, self.out_dim, self.b)
        W1 = torch.bmm(t1_b, Bt).reshape(N, self.nb_in, self.out_dim, self.b).permute(0, 2, 1, 3).reshape(N, self.out_dim, self.in_dim)

        t2 = torch.bmm(C, Lr_all.reshape(N * self.nb_out, self.b, self.in_dim)).reshape(N, self.out_dim, self.in_dim)
        t2_b = t2.view(N, self.out_dim, self.nb_in, self.b).permute(0, 2, 1, 3).reshape(N * self.nb_in, self.out_dim, self.b)
        W2 = torch.bmm(t2_b, Dt).reshape(N, self.nb_in, self.out_dim, self.b).permute(0, 2, 1, 3).reshape(N, self.out_dim, self.in_dim)
        return W1 + W2


# ============================================================
# 2. Activation Covariance Collection & Stage-1B Spectral Warm-Start
# ============================================================
@torch.no_grad()
def collect_input_covariances(teacher, calib_batches, device="cuda"):
    """
    Runs one pass over calibration text to collect principal activation factors R_l
    such that ||(W_hat - W) R_l||_F^2 == E[||(W_hat - W) x||^2] over the top-256 subspace.
    """
    n_layers = len(teacher.model.layers)
    cov_keys = ["attn_in", "o_in", "mlp_in", "down_in"]
    covs = {k: [None] * n_layers for k in cov_keys}
    counts = {k: [0] * n_layers for k in cov_keys}
    hooks = []

    def make_hook(key, l):
        def fn(mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].size(-1))
            c = x.t() @ x
            if covs[key][l] is None:
                covs[key][l] = c
            else:
                covs[key][l].add_(c)
            counts[key][l] += x.size(0)
        return fn

    for l, layer in enumerate(teacher.model.layers):
        hooks.append(layer.self_attn.q_proj.register_forward_hook(make_hook("attn_in", l)))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(make_hook("o_in", l)))
        hooks.append(layer.mlp.gate_proj.register_forward_hook(make_hook("mlp_in", l)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(make_hook("down_in", l)))

    t0 = time.perf_counter()
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for batch in calib_batches:
                teacher(input_ids=batch.to(device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    R_factors = {}
    rank_r = 256
    for key in cov_keys:
        r_list = []
        for l in range(n_layers):
            C = (covs[key][l] / max(counts[key][l], 1)).float()
            C = 0.5 * (C + C.t())
            eigvals, eigvecs = torch.linalg.eigh(C)
            k = min(rank_r, eigvals.numel())
            top_vals = eigvals[-k:].clamp(min=0.0).sqrt()
            top_vecs = eigvecs[:, -k:]
            R = (top_vecs * top_vals.unsqueeze(0)).to(torch.bfloat16)
            r_list.append(R)
        R_factors[key] = torch.stack(r_list, dim=0)
    return R_factors, time.perf_counter() - t0


def stage1_safe_distill(student, teacher, R_factors, steps=60, lr=1e-2, device="cuda"):
    proj_to_cov = {
        "self_attn_q_proj": "attn_in", "self_attn_k_proj": "attn_in", "self_attn_v_proj": "attn_in",
        "self_attn_o_proj": "o_in", "mlp_gate_proj": "mlp_in", "mlp_up_proj": "mlp_in", "mlp_down_proj": "down_in",
    }
    t0 = time.perf_counter()
    cos_sims = []
    for sm, pn in PROJ_SPECS:
        key = f"{sm}_{pn}"
        bk = student.monarch_banks[key]
        W_tgt = torch.stack([
            getattr(getattr(teacher.model.layers[l], sm), pn).weight.detach().to(device, dtype=torch.bfloat16)
            for l in range(bk.n_layers)
        ], dim=0)
        R = R_factors[proj_to_cov[key]]
        opt = torch.optim.Adam(bk.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            W_hat = bk.reconstruct_all_layers(dtype=torch.bfloat16)
            diff = W_hat - W_tgt
            loss = torch.bmm(diff, R).float().pow(2).mean() + 0.05 * diff.float().pow(2).mean()
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            W_hat = bk.reconstruct_all_layers(dtype=torch.bfloat16).float()
            cs = F.cosine_similarity(W_hat.reshape(bk.n_layers, -1), W_tgt.float().reshape(bk.n_layers, -1), dim=-1).mean().item()
            cos_sims.append(cs)
        del W_tgt, W_hat
        bk.clear_cache()
    torch.cuda.empty_cache()
    return time.perf_counter() - t0, sum(cos_sims) / len(cos_sims)


def stage1b_upgraded_warmstart(orig_banks: nn.ModuleDict, teacher, R_factors: dict,
                               steps: int = 180, lr_book: float = 1.5e-3, lr_lens: float = 8.0e-3, device="cuda"):
    proj_to_cov = {
        "self_attn_q_proj": "attn_in", "self_attn_k_proj": "attn_in", "self_attn_v_proj": "attn_in",
        "self_attn_o_proj": "o_in", "mlp_gate_proj": "mlp_in", "mlp_up_proj": "mlp_in", "mlp_down_proj": "down_in",
    }
    t0 = time.perf_counter()
    cos_sims = []
    for sm, pn in PROJ_SPECS:
        key = f"{sm}_{pn}"
        bk = orig_banks[key]
        W_tgt = torch.stack([
            getattr(getattr(teacher.model.layers[l], sm), pn).weight.detach().to(device, dtype=torch.bfloat16)
            for l in range(bk.n_layers)
        ], dim=0)

        R_raw = R_factors[proj_to_cov[key]].float()
        r_scale = (R_raw.norm() / math.sqrt(max(1, R_raw.numel()))).clamp(min=1e-6)
        R_norm = (R_raw / r_scale).to(torch.bfloat16)

        opt = torch.optim.AdamW([
            {"params": [bk.books], "lr": lr_book, "weight_decay": 0.0},
            {"params": [bk.A_delta, bk.B_delta, bk.C_delta, bk.D_delta], "lr": lr_lens, "weight_decay": 0.0},
        ], fused=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_book * 0.1)

        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            W_hat = bk.reconstruct_all_layers(dtype=torch.bfloat16)
            diff = W_hat - W_tgt
            loss = torch.bmm(diff, R_norm).float().pow(2).mean() + 0.15 * diff.float().pow(2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(bk.parameters(), 1.0, foreach=True)
            opt.step()
            sched.step()

        with torch.no_grad():
            W_hat = bk.reconstruct_all_layers(dtype=torch.bfloat16).float()
            cs = F.cosine_similarity(W_hat.reshape(bk.n_layers, -1), W_tgt.float().reshape(bk.n_layers, -1), dim=-1).mean().item()
            cos_sims.append(cs)
        del W_tgt, W_hat, R_norm
        bk.clear_cache()
    torch.cuda.empty_cache()
    return time.perf_counter() - t0, sum(cos_sims) / len(cos_sims)


# ============================================================
# 3. Tokenization & Bounded RAM -> Pinned -> GPU Data Pipelines
# ============================================================
def tokenize_split_flat(arrow_split, tokenizer, batch_lines: int = 512) -> torch.Tensor:
    rows = [r for r in arrow_split["text"] if r and r.strip()]
    all_ids = []
    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    for i in range(0, len(rows), batch_lines):
        enc = tokenizer(rows[i:i + batch_lines], add_special_tokens=False)["input_ids"]
        for seq in enc:
            all_ids.extend(seq)
            all_ids.extend(nl_ids)
    return torch.tensor(all_ids, dtype=torch.int32)


def pack_eval_batches(flat_ids: torch.Tensor, seq_len: int = 2048, batch_size: int = 2, max_seqs: int | None = None):
    n_seqs = flat_ids.numel() // seq_len
    if max_seqs is not None:
        n_seqs = min(n_seqs, max_seqs)
    seqs = flat_ids[:n_seqs * seq_len].to(torch.long).view(n_seqs, seq_len)
    return [seqs[i:i + batch_size] for i in range(0, n_seqs, batch_size)]


def build_fixed_eval_and_calib(ds_val, ds_train, tokenizer, seq_len=2048, n_eval_seqs=16, n_calib_seqs=16):
    def _pack(split, n_seqs):
        needed = n_seqs * seq_len
        acc = []
        idx = 0
        while len(acc) < needed and idx < len(split):
            rows = [r for r in split[idx:idx + 256]["text"] if r and r.strip()]
            idx += 256
            if rows:
                acc.extend(tokenizer.encode("\n".join(rows) + "\n", add_special_tokens=False))
        return torch.tensor(acc[:needed], dtype=torch.long).view(n_seqs, seq_len)

    return _pack(ds_val, n_eval_seqs), _pack(ds_train, n_calib_seqs)


class ThreeTierCappedDataSystem:
    """3-Tier `Disk -> <=40 GB int32 RAM Slab -> Pinned Host -> GPU` asynchronous data streamer."""
    def __init__(self, arrow_split, tokenizer_path: str, batch_size: int, seq_len: int = 2048,
                 ram_cap_gb: float = 40.0, max_corpus_seqs: int = 60000,
                 device="cuda", n_disk_workers: int = 6, seed: int = 42):
        self.ds = arrow_split
        self.n_rows = len(arrow_split)
        self.tokenizer_path = tokenizer_path
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device
        self.ram_cap_gb = ram_cap_gb

        bytes_per_seq = seq_len * 4
        max_seqs_by_cap = int((ram_cap_gb * (1024 ** 3)) // bytes_per_seq)
        self.slab_capacity_seqs = min(max_seqs_by_cap, max_corpus_seqs)
        self.ram_slab = torch.empty((self.slab_capacity_seqs, seq_len), dtype=torch.int32)
        self.slab_mb = (self.ram_slab.numel() * 4) / (1024 ** 2)

        self._lock = threading.Lock()
        self.valid_seqs = 0
        self.write_cursor = 0
        self.full_passes = 0
        self.disk_bytes_read = 0
        self.disk_tokens_built = 0
        self.disk_workers_sleeping = False

        self.pinned_slots = [torch.empty((batch_size, seq_len), dtype=torch.int32).pin_memory() for _ in range(2)]
        self.gpu_i32_tmp = [torch.empty((batch_size, seq_len), dtype=torch.int32, device=device) for _ in range(2)]
        self.gpu_slots = [torch.empty((batch_size, seq_len), dtype=torch.long, device=device) for _ in range(2)]
        self.h2d_stream = torch.cuda.Stream()
        self.h2d_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.gpu_idx = 0

        self.free_q = queue.Queue(maxsize=2)
        self.ready_q = queue.Queue(maxsize=2)
        self.free_q.put(0)
        self.free_q.put(1)

        self.stop_event = threading.Event()
        self.disk_workers = []
        rows_per_worker = max(1, self.n_rows // n_disk_workers)
        for wid in range(n_disk_workers):
            r_start = wid * rows_per_worker
            r_end = self.n_rows if wid == n_disk_workers - 1 else (wid + 1) * rows_per_worker
            t = threading.Thread(target=self._disk_to_ram_worker, args=(wid, r_start, r_end), daemon=True)
            t.start()
            self.disk_workers.append(t)

        self.ram_sampler = threading.Thread(target=self._ram_to_pinned_worker, args=(seed,), daemon=True)
        self.ram_sampler.start()

        while True:
            with self._lock:
                if self.valid_seqs >= max(batch_size * 4, 16):
                    break
            time.sleep(0.005)
        self._staged = None
        self._stage_next_to_gpu()

    def _disk_to_ram_worker(self, wid: int, r_start: int, r_end: int):
        tok = AutoTokenizer.from_pretrained(self.tokenizer_path)
        cursor = r_start
        buf = []
        chunk_pack = 16

        while not self.stop_event.is_set():
            with self._lock:
                if self.valid_seqs >= self.slab_capacity_seqs and self.n_rows <= 2_500_000:
                    self.disk_workers_sleeping = True
                    return

            end_c = min(cursor + 256, r_end)
            rows = self.ds[cursor:end_c]["text"]
            cursor = r_start if end_c >= r_end else end_c

            clean = [r for r in rows if r and r.strip()]
            if not clean:
                continue
            joined = "\n".join(clean) + "\n"
            b_len = len(joined.encode("utf-8"))
            ids = tok.encode(joined, add_special_tokens=False)
            buf.extend(ids)

            with self._lock:
                self.disk_bytes_read += b_len
                self.disk_tokens_built += len(ids)

            while len(buf) >= chunk_pack * self.seq_len and not self.stop_event.is_set():
                n_toks = chunk_pack * self.seq_len
                arr = torch.tensor(buf[:n_toks], dtype=torch.int32).view(chunk_pack, self.seq_len)
                del buf[:n_toks]
                with self._lock:
                    pos = self.write_cursor
                    take = min(chunk_pack, self.slab_capacity_seqs - pos)
                    self.ram_slab[pos:pos + take].copy_(arr[:take])
                    self.write_cursor = (pos + take) % self.slab_capacity_seqs
                    self.valid_seqs = min(self.slab_capacity_seqs, self.valid_seqs + take)
                    if self.write_cursor == 0:
                        self.full_passes += 1

    def _ram_to_pinned_worker(self, seed: int):
        g = torch.Generator()
        g.manual_seed(seed)
        while not self.stop_event.is_set():
            try:
                sid = self.free_q.get(timeout=0.05)
            except queue.Empty:
                continue
            with self._lock:
                n_avail = self.valid_seqs
            idx = torch.randint(0, max(n_avail, 1), (self.batch_size,), generator=g)
            torch.index_select(self.ram_slab, 0, idx, out=self.pinned_slots[sid])
            self.ready_q.put(sid)

    def _stage_next_to_gpu(self):
        t0 = time.perf_counter()
        sid = self.ready_q.get()
        wait_ms = (time.perf_counter() - t0) * 1000.0
        gs = self.gpu_idx % 2
        self.gpu_idx += 1
        with torch.cuda.stream(self.h2d_stream):
            self.gpu_i32_tmp[gs].copy_(self.pinned_slots[sid], non_blocking=True)
            self.gpu_slots[gs].copy_(self.gpu_i32_tmp[gs])
            self.h2d_events[gs].record(self.h2d_stream)
        self._staged = (gs, sid, wait_ms)

    def next_gpu_batch(self, compute_stream):
        gs, sid, wait_ms = self._staged
        compute_stream.wait_event(self.h2d_events[gs])
        batch_gpu = self.gpu_slots[gs]
        self.h2d_events[gs].synchronize()
        self.free_q.put(sid)
        self._stage_next_to_gpu()
        return batch_gpu, wait_ms

    def stats(self):
        with self._lock:
            return {
                "valid_seqs": self.valid_seqs,
                "slab_cap_seqs": self.slab_capacity_seqs,
                "used_ram_mb": (self.valid_seqs * self.seq_len * 4) / (1024 ** 2),
                "allocated_slab_mb": self.slab_mb,
                "ram_cap_gb": self.ram_cap_gb,
                "disk_mb_read": self.disk_bytes_read / (1024 ** 2),
                "disk_workers_sleeping": self.disk_workers_sleeping,
            }

    def close(self):
        self.stop_event.set()


class RandomSpanPinnedStreamer:
    """
    Samples random contiguous `seq_len` windows from `flat_tokens` (`int32` in RAM) onto
    2 pre-reserved pinned host slots -> 2 pre-reserved GPU `int64` slots on a dedicated `h2d_stream`
    with `slot_read_events` stream-race synchronization.
    """
    def __init__(self, flat_tokens: torch.Tensor, batch_size: int, seq_len: int, device="cuda", seed: int = 1001):
        self.flat = flat_tokens
        self.max_start = flat_tokens.numel() - seq_len + 1
        assert self.max_start > 0
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.device = device

        self.pinned_slots = [torch.empty((batch_size, seq_len), dtype=torch.int32).pin_memory() for _ in range(2)]
        self.gpu_i32 = [torch.empty((batch_size, seq_len), dtype=torch.int32, device=device) for _ in range(2)]
        self.gpu_slots = [torch.empty((batch_size, seq_len), dtype=torch.long, device=device) for _ in range(2)]
        self.h2d_stream = torch.cuda.Stream()
        self.h2d_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.slot_read_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.slot_used = [False, False]
        self.gpu_idx = 0

        self.free_q = queue.Queue(maxsize=2)
        self.ready_q = queue.Queue(maxsize=2)
        self.free_q.put(0)
        self.free_q.put(1)
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._worker, args=(seed,), daemon=True)
        self.thread.start()
        self._staged = None
        self._stage_next()

    def _worker(self, seed: int):
        g = torch.Generator()
        g.manual_seed(seed)
        while not self.stop_ev.is_set():
            try:
                sid = self.free_q.get(timeout=0.05)
            except queue.Empty:
                continue
            starts = torch.randint(0, self.max_start, (self.batch_size,), generator=g)
            dst = self.pinned_slots[sid]
            for b_i in range(self.batch_size):
                s = int(starts[b_i].item())
                dst[b_i].copy_(self.flat[s:s + self.seq_len])
            self.ready_q.put(sid)

    def _stage_next(self):
        t0 = time.perf_counter()
        sid = self.ready_q.get()
        wait_ms = (time.perf_counter() - t0) * 1000.0
        gid = self.gpu_idx
        self.gpu_idx = 1 - gid
        with torch.cuda.stream(self.h2d_stream):
            if self.slot_used[gid]:
                self.h2d_stream.wait_event(self.slot_read_events[gid])
            self.gpu_i32[gid].copy_(self.pinned_slots[sid], non_blocking=True)
            self.gpu_slots[gid].copy_(self.gpu_i32[gid])
            self.h2d_events[gid].record(self.h2d_stream)
        self.h2d_stream.synchronize()
        self.free_q.put(sid)
        self._staged = (gid, wait_ms)

    def next_gpu_batch(self, compute_stream):
        gid, wait_ms = self._staged
        compute_stream.wait_event(self.h2d_events[gid])
        with torch.cuda.stream(compute_stream):
            out = self.gpu_slots[gid].clone()
            self.slot_read_events[gid].record(compute_stream)
        self.slot_used[gid] = True
        self._stage_next()
        return out, wait_ms

    def close(self):
        self.stop_ev.set()
        self.thread.join(timeout=2.0)


# ============================================================
# 4. Checkpoint Saving & Loading (`FP32` Master + `65.43 MB` Bit-Packed `PTQ_B8_L4`)
# ============================================================
def export_fp32_checkpoint(path: Path, engine, student, meta: dict):
    engine.wait_all_async_idle()
    buckets_sd = {}
    for m in engine.buckets_meta:
        bname = m["name"]
        st = engine.bucket_store[bname]
        buckets_sd[bname] = {
            "book": [p.data.detach().cpu().clone() for p in st["book"]],
            "A": [p.data.detach().cpu().clone() for p in st["A"]],
            "B": [p.data.detach().cpu().clone() for p in st["B"]],
            "C": [p.data.detach().cpu().clone() for p in st["C"]],
            "D": [p.data.detach().cpu().clone() for p in st["D"]],
        }
    norms_sd = {n: p.data.detach().cpu().clone() for n, p in student.named_parameters() if p.requires_grad}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "monarch_buckets": buckets_sd, "rmsnorms": norms_sd}, path)


def load_fp32_checkpoint_into_v7(path: Path, engine, student, device="cuda"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for m in engine.buckets_meta:
            bname = m["name"]
            st = engine.bucket_store[bname]
            src = ckpt["monarch_buckets"][bname]
            for k in range(engine.n_books):
                st["book"][k].data.copy_(src["book"][k].to(device))
                for ln in ("A", "B", "C", "D"):
                    st[ln][k].data.copy_(src[ln][k].to(device))
        named = dict(student.named_parameters())
        for n, t in ckpt["rmsnorms"].items():
            named[n].data.copy_(t.to(device))
    engine.build_all_sync()
    return ckpt["meta"]


def export_bitpacked_ptq_b8_l4(path: Path, engine, student, meta: dict):
    """
    Exports bit-packed `PTQ_B8_L4` weights to disk (`65.43 MB` on `Qwen3-0.6B` `K=4, b=8`):
      - Master Books: `torch.int8` (`[-127, 127]`) + `bfloat16` per-row scale
      - Lenses (`A, B, C, D` deltas): 2 signed INT4 values (`[-7, 7]` + 8 -> `[1, 15]`) packed per `torch.uint8`
        + `bfloat16` per-`8x8`-block scale
    """
    engine.wait_all_async_idle()
    packed_buckets = {}
    raw_layer_bytes = 0

    with torch.no_grad():
        for m in engine.buckets_meta:
            bname = m["name"]
            st = engine.bucket_store[bname]
            b_list, l_dict = [], {"A": [], "B": [], "C": [], "D": []}

            for k in range(engine.n_books):
                bk_f = st["book"][k].data.float().cpu()
                flat_b = bk_f.reshape(-1, bk_f.size(-1))
                sc_b = flat_b.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
                q_b = torch.clamp(torch.round(flat_b / sc_b), -127, 127).to(torch.int8).reshape_as(bk_f)
                sc_b16 = sc_b.to(torch.bfloat16)
                b_list.append((q_b, sc_b16))
                raw_layer_bytes += q_b.numel() * 1 + sc_b16.numel() * 2

                for ln in ("A", "B", "C", "D"):
                    lf = st[ln][k].data.float().cpu()
                    flat_l = lf.reshape(-1, 64)
                    sc_l = flat_l.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 7.0
                    q_l = torch.clamp(torch.round(flat_l / sc_l), -7, 7).to(torch.int16) + 8
                    hi = q_l[:, 0::2].to(torch.uint8)
                    lo = q_l[:, 1::2].to(torch.uint8)
                    packed_u8 = ((hi << 4) | (lo & 0x0F)).contiguous()
                    sc_l16 = sc_l.to(torch.bfloat16)
                    l_dict[ln].append((packed_u8, sc_l16, tuple(lf.shape)))
                    raw_layer_bytes += packed_u8.numel() * 1 + sc_l16.numel() * 2

            packed_buckets[bname] = {"books_int8": b_list, "lenses_int4_packed": l_dict}

    norms_f16 = {n: p.data.detach().to(torch.bfloat16).cpu() for n, p in student.named_parameters() if p.requires_grad}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "raw_layer_mb": raw_layer_bytes / (1024 ** 2),
                "packed_buckets": packed_buckets, "rmsnorms_f16": norms_f16}, path)
    return path.stat().st_size / (1024 ** 2), raw_layer_bytes / (1024 ** 2)


def load_bitpacked_ptq_b8_l4_into_v7(path: Path, engine, student, device="cuda"):
    """Unpacks a bit-packed `PTQ_B8_L4` `.pt` file directly into `V7BundledAsyncEngine`."""
    engine.wait_all_async_idle()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for m in engine.buckets_meta:
            bname = m["name"]
            st = engine.bucket_store[bname]
            src = ckpt["packed_buckets"][bname]
            for k in range(engine.n_books):
                q_b, sc_b16 = src["books_int8"][k]
                bk_shape = st["book"][k].shape
                unp_b = (q_b.float().reshape(-1, bk_shape[-1]) * sc_b16.float()).reshape(bk_shape)
                st["book"][k].data.copy_(unp_b.to(device=device, dtype=st["book"][k].dtype))

                for ln in ("A", "B", "C", "D"):
                    packed_u8, sc_l16, shp = src["lenses_int4_packed"][ln][k]
                    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int16) - 8
                    lo = (packed_u8 & 0x0F).to(torch.int16) - 8
                    q_unp = torch.empty((packed_u8.size(0), 64), dtype=torch.float32)
                    q_unp[:, 0::2] = hi.float()
                    q_unp[:, 1::2] = lo.float()
                    unp_l = (q_unp * sc_l16.float()).reshape(shp)
                    st[ln][k].data.copy_(unp_l.to(device=device, dtype=st[ln][k].dtype))

        named = dict(student.named_parameters())
        for n, t in ckpt.get("rmsnorms_f16", {}).items():
            if n in named:
                named[n].data.copy_(t.float().to(device=device, dtype=named[n].dtype))
    engine.build_all_sync()
    return ckpt["meta"]


# ============================================================
# 5. Next-Token Teacher Agreement & Inner 4-Book Numerical Telemetry
# ============================================================
@torch.no_grad()
def eval_teacher_agreement(student, teacher, test_batches, device="cuda"):
    """Computes Next-Token Top-1 and Top-5 Agreement (%) between Student and Teacher across all 151,936 vocab tokens."""
    was_train = student.training
    was_ckpt = bool(student.model.layers[0].ckpt_active) if (len(student.model.layers) > 0 and hasattr(student.model.layers[0], "ckpt_active")) else False
    student.eval()
    teacher.eval()
    _set_model_ckpt_flag(student, False)
    student.engine.build_all_sync()

    top1_match, top5_match, total_pos = 0, 0, 0
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for xb in test_batches:
                xb = xb.to(device)
                th = teacher.model(input_ids=xb, use_cache=False).last_hidden_state
                sh = student.model(input_ids=xb, use_cache=False).last_hidden_state
                for s in range(xb.size(0)):
                    tl = teacher.lm_head(th[s:s + 1])[:, :-1, :]
                    sl = student.lm_head(sh[s:s + 1])[:, :-1, :]
                    t_arg1 = tl.argmax(dim=-1)
                    s_top5 = sl.topk(k=5, dim=-1).indices
                    s_arg1 = s_top5[..., 0]
                    top1_match += int((s_arg1 == t_arg1).sum().item())
                    top5_match += int((s_top5 == t_arg1.unsqueeze(-1)).any(dim=-1).sum().item())
                    total_pos += t_arg1.numel()
                    del tl, sl
                del th, sh
    finally:
        if was_ckpt:
            _set_model_ckpt_flag(student, True)
        if was_train:
            student.train()
    return {
        "top1_agreement_pct": 100.0 * top1_match / max(1, total_pos),
        "top5_agreement_pct": 100.0 * top5_match / max(1, total_pos),
        "evaluated_tokens": total_pos,
    }


@torch.no_grad()
def collect_inner_book_telemetry(engine, group_cos: list, group_rel_l2: list):
    """Collects L2 weight, delta, and gradient norms across all Master Books (`G0..G{K-1}`) and their 28 Lens sets."""
    engine.wait_all_async_idle()
    book_norms, delta_norms, book_grad_norms, delta_grad_norms = [], [], [], []
    for k in range(engine.n_books):
        b_sq, d_sq, bg_sq, dg_sq = 0.0, 0.0, 0.0, 0.0
        for m in engine.buckets_meta:
            st = engine.bucket_store[m["name"]]
            pb = st["book"][k]
            b_sq += float(pb.data.double().pow(2).sum().item())
            if pb.grad is not None:
                bg_sq += float(pb.grad.double().pow(2).sum().item())
            for ln in ("A", "B", "C", "D"):
                pl = st[ln][k]
                d_sq += float(pl.data.double().pow(2).sum().item())
                if pl.grad is not None:
                    dg_sq += float(pl.grad.double().pow(2).sum().item())
        book_norms.append(round(math.sqrt(b_sq), 4))
        delta_norms.append(round(math.sqrt(d_sq), 4))
        book_grad_norms.append(round(math.sqrt(bg_sq), 5))
        delta_grad_norms.append(round(math.sqrt(dg_sq), 5))

    return {
        "group_act_cos_G0_G3": [round(float(x), 4) for x in group_cos],
        "group_act_rel_l2_G0_G3": [round(float(x), 4) for x in group_rel_l2],
        "book_weight_l2_G0_G3": book_norms,
        "lens_delta_l2_G0_G3": delta_norms,
        "book_grad_l2_G0_G3": book_grad_norms,
        "lens_grad_l2_G0_G3": delta_grad_norms,
    }
