"""
atom_odc_fused_triton.py
========================
Standard NVIDIA CUDA (and Linux ROCm) Fused Triton Forward + Zero-Atomic Backward Kernels for Atom ODC.
Works on ALL NVIDIA GPUs (T4, L4, G4, A100, H100, RTX 30/40/50) and all Triton 2.x/3.x versions
(uses register contractions on 8x8 blocks instead of tl.dot which requires >=16x16!).

  Forward (1 kernel per matrix):
    W_l = A_l (sum_k alpha_k B_k) B_l^T + C_l roll(sum_k beta_k B_k) D_l^T + U_l V_l

  Backward (3 zero-atomic kernels per bank — carbon copy of `atom_odc_fused_hip.py`):
    1. `_bwd_row_kernel`   grid=(nbo, L)  -> dA, dC, dalpha_row, dbeta_row (0 atomics!)
    2. `_bwd_col_kernel`   grid=(nbi, L)  -> dB, dD (0 atomics!)
    3. `_bwd_bases_kernel` grid=(nbi, nbo) -> dbases1, dbases2 (0 atomics!)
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

        offs = tl.arange(0, 8)
        rows = bi * 8 + offs  # [8]
        cols = bj * 8 + offs  # [8]
        stride_k = od * id_

        # Load 8x8 Monarch adapter blocks
        off_ab = offs[:, None] * 8 + offs[None, :]
        A_blk = tl.load(A_ptr + bi * 64 + off_ab).to(tl.float32)  # [8, 8]
        B_blk = tl.load(B_ptr + bj * 64 + off_ab).to(tl.float32)  # [8, 8]
        C_blk = tl.load(C_ptr + bi * 64 + off_ab).to(tl.float32)  # [8, 8]
        D_blk = tl.load(D_ptr + bj * 64 + off_ab).to(tl.float32)  # [8, 8]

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

        # Exact 8x8 matmuls without tl.dot >=16 restriction:
        # T1[r, c] = sum_k M1[r, k] * B[c, k];  W1[r, c] = sum_k A[r, k] * T1[k, c]
        t1 = tl.sum(m1[:, None, :] * B_blk[None, :, :], axis=2)
        t2 = tl.sum(m2[:, None, :] * D_blk[None, :, :], axis=2)
        w = (
            tl.sum(A_blk[:, :, None] * t1[None, :, :], axis=1)
            + tl.sum(C_blk[:, :, None] * t2[None, :, :], axis=1)
        )

        # Optional folded r=16 MLP SVD residual (U[row, :r] @ V[:r, col])
        if HAS_SVD:
            offs_t = tl.arange(0, r_svd)
            u_tile = tl.load(U_ptr + rows[:, None] * r_svd + offs_t[None, :]).to(tl.float32)  # [8, r]
            v_tile = tl.load(V_ptr + offs_t[:, None] * id_ + cols[None, :]).to(tl.float32)    # [r, 8]
            w = w + tl.sum(u_tile[:, :, None] * v_tile[None, :, :], axis=1)

        tl.store(out_ptr + idx1, w.to(tl.bfloat16))

    @triton.jit
    def _atom_odc_bwd_row_b8_k3_kernel(
        bases_ptr, G_ptr, A_ptr, B_ptr, C_ptr, D_ptr, alpha_ptr, beta_ptr,
        dalpha_row_ptr, dbeta_row_ptr, dA_ptr, dC_ptr,
        L: tl.constexpr, od: tl.constexpr, id_: tl.constexpr,
        sr: tl.constexpr, sc: tl.constexpr,
    ):
        bi = tl.program_id(0)
        l = tl.program_id(1)
        nbo = od // 8
        nbi = id_ // 8
        stride_k = od * id_
        g_off = l * stride_k
        offs = tl.arange(0, 8)
        off_ab = offs[:, None] * 8 + offs[None, :]
        rows = bi * 8 + offs
        r_src = (rows - sr + od) % od

        a0 = tl.load(alpha_ptr + l * 3 + 0)
        a1 = tl.load(alpha_ptr + l * 3 + 1)
        a2 = tl.load(alpha_ptr + l * 3 + 2)
        bt0 = tl.load(beta_ptr + l * 3 + 0)
        bt1 = tl.load(beta_ptr + l * 3 + 1)
        bt2 = tl.load(beta_ptr + l * 3 + 2)

        off_o = (l * nbo + bi) * 64 + off_ab
        A_blk = tl.load(A_ptr + off_o).to(tl.float32)
        C_blk = tl.load(C_ptr + off_o).to(tl.float32)

        acc_dA = tl.zeros((8, 8), dtype=tl.float32)
        acc_dC = tl.zeros((8, 8), dtype=tl.float32)
        acc_da0 = tl.zeros((8, 8), dtype=tl.float32)
        acc_da1 = tl.zeros((8, 8), dtype=tl.float32)
        acc_da2 = tl.zeros((8, 8), dtype=tl.float32)
        acc_db0 = tl.zeros((8, 8), dtype=tl.float32)
        acc_db1 = tl.zeros((8, 8), dtype=tl.float32)
        acc_db2 = tl.zeros((8, 8), dtype=tl.float32)

        for bj in range(nbi):
            cols = bj * 8 + offs
            c_src = (cols - sc + id_) % id_
            idx1 = rows[:, None] * id_ + cols[None, :]
            idx2 = r_src[:, None] * id_ + c_src[None, :]
            off_i = (l * nbi + bj) * 64 + off_ab

            G_blk = tl.load(G_ptr + g_off + idx1).to(tl.float32)

            b1_0 = tl.load(bases_ptr + idx1).to(tl.float32)
            b1_1 = tl.load(bases_ptr + stride_k + idx1).to(tl.float32)
            b1_2 = tl.load(bases_ptr + 2 * stride_k + idx1).to(tl.float32)
            B_blk = tl.load(B_ptr + off_i).to(tl.float32)
            M1 = a0 * b1_0 + a1 * b1_1 + a2 * b1_2
            T1 = tl.sum(M1[:, None, :] * B_blk[None, :, :], axis=2)
            dT1 = tl.sum(A_blk[:, :, None] * G_blk[:, None, :], axis=0)
            acc_dA += tl.sum(G_blk[:, None, :] * T1[None, :, :], axis=2)
            dM1 = tl.sum(dT1[:, :, None] * B_blk[None, :, :], axis=1)
            acc_da0 += dM1 * b1_0
            acc_da1 += dM1 * b1_1
            acc_da2 += dM1 * b1_2

            b2_0 = tl.load(bases_ptr + idx2).to(tl.float32)
            b2_1 = tl.load(bases_ptr + stride_k + idx2).to(tl.float32)
            b2_2 = tl.load(bases_ptr + 2 * stride_k + idx2).to(tl.float32)
            D_blk = tl.load(D_ptr + off_i).to(tl.float32)
            M2 = bt0 * b2_0 + bt1 * b2_1 + bt2 * b2_2
            T2 = tl.sum(M2[:, None, :] * D_blk[None, :, :], axis=2)
            dT2 = tl.sum(C_blk[:, :, None] * G_blk[:, None, :], axis=0)
            acc_dC += tl.sum(G_blk[:, None, :] * T2[None, :, :], axis=2)
            dM2 = tl.sum(dT2[:, :, None] * D_blk[None, :, :], axis=1)
            acc_db0 += dM2 * b2_0
            acc_db1 += dM2 * b2_1
            acc_db2 += dM2 * b2_2

        tl.store(dA_ptr + off_o, acc_dA)
        tl.store(dC_ptr + off_o, acc_dC)
        ro = (l * nbo + bi) * 3
        tl.store(dalpha_row_ptr + ro + 0, tl.sum(acc_da0))
        tl.store(dalpha_row_ptr + ro + 1, tl.sum(acc_da1))
        tl.store(dalpha_row_ptr + ro + 2, tl.sum(acc_da2))
        tl.store(dbeta_row_ptr + ro + 0, tl.sum(acc_db0))
        tl.store(dbeta_row_ptr + ro + 1, tl.sum(acc_db1))
        tl.store(dbeta_row_ptr + ro + 2, tl.sum(acc_db2))

    @triton.jit
    def _atom_odc_bwd_col_b8_k3_kernel(
        bases_ptr, G_ptr, A_ptr, C_ptr, alpha_ptr, beta_ptr,
        dB_ptr, dD_ptr,
        L: tl.constexpr, od: tl.constexpr, id_: tl.constexpr,
        sr: tl.constexpr, sc: tl.constexpr,
    ):
        bj = tl.program_id(0)
        l = tl.program_id(1)
        nbo = od // 8
        nbi = id_ // 8
        stride_k = od * id_
        g_off = l * stride_k
        offs = tl.arange(0, 8)
        off_ab = offs[:, None] * 8 + offs[None, :]
        cols = bj * 8 + offs
        c_src = (cols - sc + id_) % id_

        a0 = tl.load(alpha_ptr + l * 3 + 0)
        a1 = tl.load(alpha_ptr + l * 3 + 1)
        a2 = tl.load(alpha_ptr + l * 3 + 2)
        bt0 = tl.load(beta_ptr + l * 3 + 0)
        bt1 = tl.load(beta_ptr + l * 3 + 1)
        bt2 = tl.load(beta_ptr + l * 3 + 2)

        acc_dB = tl.zeros((8, 8), dtype=tl.float32)
        acc_dD = tl.zeros((8, 8), dtype=tl.float32)

        for bi in range(nbo):
            rows = bi * 8 + offs
            r_src = (rows - sr + od) % od
            idx1 = rows[:, None] * id_ + cols[None, :]
            idx2 = r_src[:, None] * id_ + c_src[None, :]
            off_o = (l * nbo + bi) * 64 + off_ab

            G_blk = tl.load(G_ptr + g_off + idx1).to(tl.float32)

            A_blk = tl.load(A_ptr + off_o).to(tl.float32)
            M1 = (
                a0 * tl.load(bases_ptr + idx1).to(tl.float32)
                + a1 * tl.load(bases_ptr + stride_k + idx1).to(tl.float32)
                + a2 * tl.load(bases_ptr + 2 * stride_k + idx1).to(tl.float32)
            )
            dT1 = tl.sum(A_blk[:, :, None] * G_blk[:, None, :], axis=0)
            acc_dB += tl.sum(dT1[:, :, None] * M1[:, None, :], axis=0)

            C_blk = tl.load(C_ptr + off_o).to(tl.float32)
            M2 = (
                bt0 * tl.load(bases_ptr + idx2).to(tl.float32)
                + bt1 * tl.load(bases_ptr + stride_k + idx2).to(tl.float32)
                + bt2 * tl.load(bases_ptr + 2 * stride_k + idx2).to(tl.float32)
            )
            dT2 = tl.sum(C_blk[:, :, None] * G_blk[:, None, :], axis=0)
            acc_dD += tl.sum(dT2[:, :, None] * M2[:, None, :], axis=0)

        off_i = (l * nbi + bj) * 64 + off_ab
        tl.store(dB_ptr + off_i, acc_dB)
        tl.store(dD_ptr + off_i, acc_dD)

    @triton.jit
    def _atom_odc_bwd_bases_b8_k3_kernel(
        G_ptr, A_ptr, B_ptr, C_ptr, D_ptr, alpha_ptr, beta_ptr,
        dbases1_ptr, dbases2_ptr,
        L: tl.constexpr, od: tl.constexpr, id_: tl.constexpr,
        sr: tl.constexpr, sc: tl.constexpr,
    ):
        bj = tl.program_id(0)
        bi = tl.program_id(1)
        nbo = od // 8
        nbi = id_ // 8
        stride_k = od * id_
        offs = tl.arange(0, 8)
        off_ab = offs[:, None] * 8 + offs[None, :]
        rows = bi * 8 + offs
        cols = bj * 8 + offs
        idx1 = rows[:, None] * id_ + cols[None, :]
        r_src = (rows - sr + od) % od
        c_src = (cols - sc + id_) % id_
        idx2 = r_src[:, None] * id_ + c_src[None, :]

        acc1_0 = tl.zeros((8, 8), dtype=tl.float32)
        acc1_1 = tl.zeros((8, 8), dtype=tl.float32)
        acc1_2 = tl.zeros((8, 8), dtype=tl.float32)
        acc2_0 = tl.zeros((8, 8), dtype=tl.float32)
        acc2_1 = tl.zeros((8, 8), dtype=tl.float32)
        acc2_2 = tl.zeros((8, 8), dtype=tl.float32)

        for l in range(L):
            off_o = (l * nbo + bi) * 64 + off_ab
            off_i = (l * nbi + bj) * 64 + off_ab
            G_blk = tl.load(G_ptr + l * stride_k + idx1).to(tl.float32)

            A_blk = tl.load(A_ptr + off_o).to(tl.float32)
            B_blk = tl.load(B_ptr + off_i).to(tl.float32)
            dT1 = tl.sum(A_blk[:, :, None] * G_blk[:, None, :], axis=0)
            dM1 = tl.sum(dT1[:, :, None] * B_blk[None, :, :], axis=1)
            acc1_0 += tl.load(alpha_ptr + l * 3 + 0) * dM1
            acc1_1 += tl.load(alpha_ptr + l * 3 + 1) * dM1
            acc1_2 += tl.load(alpha_ptr + l * 3 + 2) * dM1

            C_blk = tl.load(C_ptr + off_o).to(tl.float32)
            D_blk = tl.load(D_ptr + off_i).to(tl.float32)
            dT2 = tl.sum(C_blk[:, :, None] * G_blk[:, None, :], axis=0)
            dM2 = tl.sum(dT2[:, :, None] * D_blk[None, :, :], axis=1)
            acc2_0 += tl.load(beta_ptr + l * 3 + 0) * dM2
            acc2_1 += tl.load(beta_ptr + l * 3 + 1) * dM2
            acc2_2 += tl.load(beta_ptr + l * 3 + 2) * dM2

        tl.store(dbases1_ptr + idx1, acc1_0)
        tl.store(dbases1_ptr + stride_k + idx1, acc1_1)
        tl.store(dbases1_ptr + 2 * stride_k + idx1, acc1_2)
        tl.store(dbases2_ptr + idx2, acc2_0)
        tl.store(dbases2_ptr + stride_k + idx2, acc2_1)
        tl.store(dbases2_ptr + 2 * stride_k + idx2, acc2_2)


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


def launch_triton_backward_bank(
    bases: torch.Tensor,
    G_all: torch.Tensor,
    A_all: torch.Tensor,
    B_all: torch.Tensor,
    C_all: torch.Tensor,
    D_all: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    sr: int, sc: int,
):
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed.")
    L, od, id_ = G_all.shape
    nbo, nbi = od // 8, id_ // 8
    dev = bases.device
    dbases1 = torch.empty((3, od, id_), dtype=torch.float32, device=dev)
    dbases2 = torch.empty((3, od, id_), dtype=torch.float32, device=dev)
    dalpha_row = torch.empty((L, nbo, 3), dtype=torch.float32, device=dev)
    dbeta_row = torch.empty((L, nbo, 3), dtype=torch.float32, device=dev)
    dA = torch.empty_like(A_all, dtype=torch.float32)
    dB = torch.empty_like(B_all, dtype=torch.float32)
    dC = torch.empty_like(C_all, dtype=torch.float32)
    dD = torch.empty_like(D_all, dtype=torch.float32)

    _atom_odc_bwd_row_b8_k3_kernel[(nbo, L)](
        bases, G_all, A_all, B_all, C_all, D_all, alpha, beta,
        dalpha_row, dbeta_row, dA, dC,
        L=L, od=od, id_=id_, sr=sr, sc=sc, num_warps=2,
    )
    _atom_odc_bwd_col_b8_k3_kernel[(nbi, L)](
        bases, G_all, A_all, C_all, alpha, beta, dB, dD,
        L=L, od=od, id_=id_, sr=sr, sc=sc, num_warps=2,
    )
    _atom_odc_bwd_bases_b8_k3_kernel[(nbi, nbo)](
        G_all, A_all, B_all, C_all, D_all, alpha, beta, dbases1, dbases2,
        L=L, od=od, id_=id_, sr=sr, sc=sc, num_warps=2,
    )
    dbases1.add_(dbases2)
    return dbases1, dalpha_row.sum(dim=1), dbeta_row.sum(dim=1), dA, dB, dC, dD
