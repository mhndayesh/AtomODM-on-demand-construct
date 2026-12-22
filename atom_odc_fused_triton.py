"""
atom_odc_fused_triton.py
========================
Standard NVIDIA CUDA (and Linux ROCm) Fused Triton Unpack Kernel for Atom ODC.
Provides the exact same 1-kernel-per-matrix on-demand layer reconstruction as
`atom_odc_fused_hip.py` on any Triton-enabled NVIDIA GPU (RTX 30/40/50, L4, A100, H100):
  W_l = A_l (sum_k alpha_k B_k) B_l^T + C_l roll(sum_k beta_k B_k) D_l^T + U_l V_l
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _atom_odc_unpack_b8_k3_kernel(
        bases_ptr, A_ptr, B_ptr, C_ptr, D_ptr, U_ptr, V_ptr, out_ptr,
        a0, a1, a2, b0, b1, b2,
        od: tl.constexpr, id_: tl.constexpr,
        sr: tl.constexpr, sc: tl.constexpr,
        r_svd: tl.constexpr,
        HAS_SVD: tl.constexpr,
    ):
        bj = tl.program_id(0)
        bi = tl.program_id(1)

        offs_r = tl.arange(0, 8)
        offs_c = tl.arange(0, 8)
        rows = bi * 8 + offs_r  # [8]
        cols = bj * 8 + offs_c  # [8]
        stride_k = od * id_

        # Load 8x8 Monarch adapter blocks
        off_ab = offs_r[:, None] * 8 + offs_c[None, :]
        A_blk = tl.load(A_ptr + bi * 64 + off_ab).to(tl.float32)
        B_blk = tl.load(B_ptr + bj * 64 + off_ab).to(tl.float32)
        C_blk = tl.load(C_ptr + bi * 64 + off_ab).to(tl.float32)
        D_blk = tl.load(D_ptr + bj * 64 + off_ab).to(tl.float32)

        # Branch 1: 3-base soft mix
        idx1 = rows[:, None] * id_ + cols[None, :]
        m1 = (
            a0 * tl.load(bases_ptr + idx1).to(tl.float32)
            + a1 * tl.load(bases_ptr + stride_k + idx1).to(tl.float32)
            + a2 * tl.load(bases_ptr + 2 * stride_k + idx1).to(tl.float32)
        )

        # Branch 2: rolled 3-base soft mix
        r_src = (rows - sr + od) % od
        c_src = (cols - sc + id_) % id_
        idx2 = r_src[:, None] * id_ + c_src[None, :]
        m2 = (
            b0 * tl.load(bases_ptr + idx2).to(tl.float32)
            + b1 * tl.load(bases_ptr + stride_k + idx2).to(tl.float32)
            + b2 * tl.load(bases_ptr + 2 * stride_k + idx2).to(tl.float32)
        )

        # W = A @ (M1 @ B^T) + C @ (M2 @ D^T)
        t1 = tl.dot(m1, tl.trans(B_blk), allow_tf32=False)
        t2 = tl.dot(m2, tl.trans(D_blk), allow_tf32=False)
        w = tl.dot(A_blk, t1, allow_tf32=False) + tl.dot(C_blk, t2, allow_tf32=False)

        # Optional folded r=16 MLP SVD residual (U[row, :r] @ V[:r, col])
        if HAS_SVD:
            offs_t = tl.arange(0, r_svd)
            u_tile = tl.load(U_ptr + rows[:, None] * r_svd + offs_t[None, :]).to(tl.float32)
            v_tile = tl.load(V_ptr + offs_t[:, None] * id_ + cols[None, :]).to(tl.float32)
            w = w + tl.dot(u_tile, v_tile, allow_tf32=False)

        tl.store(out_ptr + idx1, w.to(tl.bfloat16))


def launch_triton_unpack(
    bases: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    U: torch.Tensor | None,
    V: torch.Tensor | None,
    a0: float, a1: float, a2: float,
    b0: float, b1: float, b2: float,
    od: int, id_: int, sr: int, sc: int, r_svd: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed. Install triton or pass use_fused_hip=False.")
    if out is None:
        out = torch.empty((od, id_), dtype=torch.bfloat16, device=bases.device)
    has_svd = (U is not None) and (r_svd > 0)
    u_arg = U if has_svd else out
    v_arg = V if has_svd else out
    grid = (id_ // 8, od // 8)
    _atom_odc_unpack_b8_k3_kernel[grid](
        bases, A, B, C, D, u_arg, v_arg, out,
        float(a0), float(a1), float(a2),
        float(b0), float(b1), float(b2),
        od=od, id_=id_, sr=sr, sc=sc,
        r_svd=max(r_svd, 16), HAS_SVD=has_svd,
        num_warps=2,
    )
    return out
