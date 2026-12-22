"""
hip_v14_fused_unpack.py
=======================
Native RDNA4 (gfx1201) Fused HIP C++ Unpack Kernel for ODM V14 Standalone,
compiled at runtime via AMD's bundled `hiprtc0715.dll` + `amdhip64_7.dll`
(ZERO Visual Studio / external compiler required!).

Replaces ~80-100 eager PyTorch kernels + ~400 MB intermediate VRAM copies per layer
with ONE single fused GPU kernel per weight matrix (4 launches per layer):
  W_l = A_l (sum_k alpha_k B_k) B_l^T + C_l roll(sum_k beta_k B_k) D_l^T + U_l V_l
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import torch

_KERNEL_SRC = r"""
extern "C" {

__device__ __forceinline__ float bf16_to_f(unsigned short h) {
    unsigned int u = ((unsigned int)h) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short f_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return (unsigned short)(u >> 16);
}

__global__ void v14_fused_unpack_b8_k3_bf16(
    const unsigned short* __restrict__ bases, // [3, od, id]
    const unsigned short* __restrict__ A,     // [nbo, 8, 8]
    const unsigned short* __restrict__ B,     // [nbi, 8, 8]
    const unsigned short* __restrict__ C,     // [nbo, 8, 8]
    const unsigned short* __restrict__ D,     // [nbi, 8, 8]
    const unsigned short* __restrict__ U,     // [od, r_svd] or nullptr
    const unsigned short* __restrict__ V,     // [r_svd, id] or nullptr
    unsigned short* __restrict__ out,         // [od, id]
    float a0, float a1, float a2,
    float b0, float b1, float b2,
    int od, int id, int sr, int sc, int r_svd
) {
    const int bj = blockIdx.x;
    const int bi = blockIdx.y;
    const int c  = threadIdx.x; // 0..7
    const int r  = threadIdx.y; // 0..7
    const int tid = r * 8 + c;  // 0..63

    const int row = bi * 8 + r;
    const int col = bj * 8 + c;
    const int stride_k = od * id;

    __shared__ float sA[8][8];
    __shared__ float sB[8][8];
    __shared__ float sC[8][8];
    __shared__ float sD[8][8];
    __shared__ float sM1[8][8];
    __shared__ float sM2[8][8];
    __shared__ float sT1[8][8];
    __shared__ float sT2[8][8];

    // Load 8x8 adapters
    const int off_o = bi * 64 + tid;
    const int off_i = bj * 64 + tid;
    sA[r][c] = bf16_to_f(A[off_o]);
    sB[r][c] = bf16_to_f(B[off_i]);
    sC[r][c] = bf16_to_f(C[off_o]);
    sD[r][c] = bf16_to_f(D[off_i]);

    // Branch 1 base mix
    const int idx1 = row * id + col;
    float m1 = a0 * bf16_to_f(bases[idx1])
             + a1 * bf16_to_f(bases[stride_k + idx1])
             + a2 * bf16_to_f(bases[2 * stride_k + idx1]);
    sM1[r][c] = m1;

    // Branch 2 rolled base mix: roll(M, (sr, sc)) => read (row - sr, col - sc)
    int r_src = row - sr; if (r_src < 0) r_src += od;
    int c_src = col - sc; if (c_src < 0) c_src += id;
    const int idx2 = r_src * id + c_src;
    float m2 = b0 * bf16_to_f(bases[idx2])
             + b1 * bf16_to_f(bases[stride_k + idx2])
             + b2 * bf16_to_f(bases[2 * stride_k + idx2]);
    sM2[r][c] = m2;

    __syncthreads();

    // T1 = M1 @ B^T, T2 = M2 @ D^T
    float t1 = 0.0f;
    float t2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        t1 += sM1[r][k] * sB[c][k];
        t2 += sM2[r][k] * sD[c][k];
    }
    sT1[r][c] = t1;
    sT2[r][c] = t2;

    __syncthreads();

    // W = A @ T1 + C @ T2
    float val = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        val += sA[r][k] * sT1[k][c] + sC[r][k] * sT2[k][c];
    }

    // Optional folded SVD residual (U[row, :r_svd] @ V[:r_svd, col])
    if (r_svd > 0) {
        const unsigned short* u_row = U + row * r_svd;
        #pragma unroll 4
        for (int t = 0; t < r_svd; ++t) {
            val += bf16_to_f(u_row[t]) * bf16_to_f(V[t * id + col]);
        }
    }

    out[idx1] = f_to_bf16(val);
}

// 100% ZERO-ATOMIC Fused Backward — 3 tiny kernels, zero global atomicAdd contention!
// Kernel 1: grid=(nbo, L) -> dA, dC, dalpha_row, dbeta_row (0 atomics)
__global__ void v14_bwd_row_b8_k3_bf16(
    const unsigned short* __restrict__ bases,
    const unsigned short* __restrict__ G_all,
    const unsigned short* __restrict__ A_all,
    const unsigned short* __restrict__ B_all,
    const unsigned short* __restrict__ C_all,
    const unsigned short* __restrict__ D_all,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ dalpha_row,
    float* __restrict__ dbeta_row,
    float* __restrict__ dA,
    float* __restrict__ dC,
    int L, int od, int id, int sr, int sc
) {
    const int bi = blockIdx.x, l = blockIdx.y;
    const int c = threadIdx.x, r = threadIdx.y, tid = r * 8 + c;
    const int nbo = od >> 3, nbi = id >> 3;
    const int row = bi * 8 + r;
    int r_src = row - sr; if (r_src < 0) r_src += od;
    const int stride_k = od * id, g_off = l * stride_k;
    const float a0 = alpha[l*3+0], a1 = alpha[l*3+1], a2 = alpha[l*3+2];
    const float bt0 = beta[l*3+0], bt1 = beta[l*3+1], bt2 = beta[l*3+2];

    __shared__ float sA[8][8], sC[8][8], sB[8][8], sG[8][8], sM[8][8], sT[8][8], sdT[8][8];
    __shared__ float sR0[64], sR1[64], sR2[64];
    const int off_o = (l * nbo + bi) * 64 + tid;
    sA[r][c] = bf16_to_f(A_all[off_o]);
    sC[r][c] = bf16_to_f(C_all[off_o]);

    float acc_dA = 0.0f, acc_dC = 0.0f;
    float acc_da0 = 0.0f, acc_da1 = 0.0f, acc_da2 = 0.0f;
    float acc_db0 = 0.0f, acc_db1 = 0.0f, acc_db2 = 0.0f;

    for (int bj = 0; bj < nbi; ++bj) {
        const int col = bj * 8 + c;
        int c_src = col - sc; if (c_src < 0) c_src += id;
        const int idx1 = row * id + col, idx2 = r_src * id + c_src;
        const int off_i = (l * nbi + bj) * 64 + tid;

        const float b1_0 = bf16_to_f(bases[idx1]);
        const float b1_1 = bf16_to_f(bases[stride_k + idx1]);
        const float b1_2 = bf16_to_f(bases[2 * stride_k + idx1]);
        sG[r][c] = bf16_to_f(G_all[g_off + idx1]);

        sB[r][c] = bf16_to_f(B_all[off_i]);
        sM[r][c] = a0 * b1_0 + a1 * b1_1 + a2 * b1_2;
        __syncthreads();
        float t1 = 0.0f, dt1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { t1 += sM[r][k] * sB[c][k]; dt1 += sA[k][r] * sG[k][c]; }
        sT[r][c] = t1; sdT[r][c] = dt1;
        __syncthreads();
        float dm1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { acc_dA += sG[r][k] * sT[c][k]; dm1 += sdT[r][k] * sB[k][c]; }
        acc_da0 += dm1 * b1_0; acc_da1 += dm1 * b1_1; acc_da2 += dm1 * b1_2;

        const float b2_0 = bf16_to_f(bases[idx2]);
        const float b2_1 = bf16_to_f(bases[stride_k + idx2]);
        const float b2_2 = bf16_to_f(bases[2 * stride_k + idx2]);
        sB[r][c] = bf16_to_f(D_all[off_i]);
        sM[r][c] = bt0 * b2_0 + bt1 * b2_1 + bt2 * b2_2;
        __syncthreads();
        float t2 = 0.0f, dt2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { t2 += sM[r][k] * sB[c][k]; dt2 += sC[k][r] * sG[k][c]; }
        sT[r][c] = t2; sdT[r][c] = dt2;
        __syncthreads();
        float dm2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { acc_dC += sG[r][k] * sT[c][k]; dm2 += sdT[r][k] * sB[k][c]; }
        acc_db0 += dm2 * b2_0; acc_db1 += dm2 * b2_1; acc_db2 += dm2 * b2_2;
        __syncthreads();
    }
    dA[off_o] = acc_dA;
    dC[off_o] = acc_dC;
    sR0[tid] = acc_da0; sR1[tid] = acc_da1; sR2[tid] = acc_da2;
    __syncthreads();
    if (tid < 32) { sR0[tid] += sR0[tid+32]; sR1[tid] += sR1[tid+32]; sR2[tid] += sR2[tid+32]; } __syncthreads();
    if (tid < 16) { sR0[tid] += sR0[tid+16]; sR1[tid] += sR1[tid+16]; sR2[tid] += sR2[tid+16]; } __syncthreads();
    if (tid < 8)  { sR0[tid] += sR0[tid+8];  sR1[tid] += sR1[tid+8];  sR2[tid] += sR2[tid+8];  } __syncthreads();
    if (tid == 0) {
        const int ro = (l * nbo + bi) * 3;
        dalpha_row[ro+0] = sR0[0]+sR0[1]+sR0[2]+sR0[3]+sR0[4]+sR0[5]+sR0[6]+sR0[7];
        dalpha_row[ro+1] = sR1[0]+sR1[1]+sR1[2]+sR1[3]+sR1[4]+sR1[5]+sR1[6]+sR1[7];
        dalpha_row[ro+2] = sR2[0]+sR2[1]+sR2[2]+sR2[3]+sR2[4]+sR2[5]+sR2[6]+sR2[7];
    }
    __syncthreads();
    sR0[tid] = acc_db0; sR1[tid] = acc_db1; sR2[tid] = acc_db2;
    __syncthreads();
    if (tid < 32) { sR0[tid] += sR0[tid+32]; sR1[tid] += sR1[tid+32]; sR2[tid] += sR2[tid+32]; } __syncthreads();
    if (tid < 16) { sR0[tid] += sR0[tid+16]; sR1[tid] += sR1[tid+16]; sR2[tid] += sR2[tid+16]; } __syncthreads();
    if (tid < 8)  { sR0[tid] += sR0[tid+8];  sR1[tid] += sR1[tid+8];  sR2[tid] += sR2[tid+8];  } __syncthreads();
    if (tid == 0) {
        const int ro = (l * nbo + bi) * 3;
        dbeta_row[ro+0] = sR0[0]+sR0[1]+sR0[2]+sR0[3]+sR0[4]+sR0[5]+sR0[6]+sR0[7];
        dbeta_row[ro+1] = sR1[0]+sR1[1]+sR1[2]+sR1[3]+sR1[4]+sR1[5]+sR1[6]+sR1[7];
        dbeta_row[ro+2] = sR2[0]+sR2[1]+sR2[2]+sR2[3]+sR2[4]+sR2[5]+sR2[6]+sR2[7];
    }
}

// Kernel 2: grid=(nbi, L) -> dB, dD (0 atomics)
__global__ void v14_bwd_col_b8_k3_bf16(
    const unsigned short* __restrict__ bases,
    const unsigned short* __restrict__ G_all,
    const unsigned short* __restrict__ A_all,
    const unsigned short* __restrict__ C_all,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ dB,
    float* __restrict__ dD,
    int L, int od, int id, int sr, int sc
) {
    const int bj = blockIdx.x, l = blockIdx.y;
    const int c = threadIdx.x, r = threadIdx.y, tid = r * 8 + c;
    const int nbo = od >> 3, nbi = id >> 3;
    const int col = bj * 8 + c;
    int c_src = col - sc; if (c_src < 0) c_src += id;
    const int stride_k = od * id, g_off = l * stride_k;
    const float a0 = alpha[l*3+0], a1 = alpha[l*3+1], a2 = alpha[l*3+2];
    const float bt0 = beta[l*3+0], bt1 = beta[l*3+1], bt2 = beta[l*3+2];

    __shared__ float sA[8][8], sG[8][8], sM[8][8], sdT[8][8];
    float acc_dB = 0.0f, acc_dD = 0.0f;

    for (int bi = 0; bi < nbo; ++bi) {
        const int row = bi * 8 + r;
        int r_src = row - sr; if (r_src < 0) r_src += od;
        const int idx1 = row * id + col, idx2 = r_src * id + c_src;
        const int off_o = (l * nbo + bi) * 64 + tid;

        sG[r][c] = bf16_to_f(G_all[g_off + idx1]);

        sA[r][c] = bf16_to_f(A_all[off_o]);
        sM[r][c] = a0 * bf16_to_f(bases[idx1]) + a1 * bf16_to_f(bases[stride_k + idx1]) + a2 * bf16_to_f(bases[2 * stride_k + idx1]);
        __syncthreads();
        float dt1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dt1 += sA[k][r] * sG[k][c];
        sdT[r][c] = dt1;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc_dB += sdT[k][r] * sM[k][c];

        sA[r][c] = bf16_to_f(C_all[off_o]);
        sM[r][c] = bt0 * bf16_to_f(bases[idx2]) + bt1 * bf16_to_f(bases[stride_k + idx2]) + bt2 * bf16_to_f(bases[2 * stride_k + idx2]);
        __syncthreads();
        float dt2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dt2 += sA[k][r] * sG[k][c];
        sdT[r][c] = dt2;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc_dD += sdT[k][r] * sM[k][c];
        __syncthreads();
    }
    const int off_i = (l * nbi + bj) * 64 + tid;
    dB[off_i] = acc_dB;
    dD[off_i] = acc_dD;
}

// Kernel 3: grid=(nbi, nbo) -> dbases1, dbases2 (0 atomics, zero bases reads!)
__global__ void v14_bwd_bases_b8_k3_bf16(
    const unsigned short* __restrict__ G_all,
    const unsigned short* __restrict__ A_all,
    const unsigned short* __restrict__ B_all,
    const unsigned short* __restrict__ C_all,
    const unsigned short* __restrict__ D_all,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ dbases1,
    float* __restrict__ dbases2,
    int L, int od, int id, int sr, int sc
) {
    const int bj = blockIdx.x, bi = blockIdx.y;
    const int c = threadIdx.x, r = threadIdx.y, tid = r * 8 + c;
    const int nbo = od >> 3, nbi = id >> 3;
    const int row = bi * 8 + r, col = bj * 8 + c;
    const int stride_k = od * id, idx1 = row * id + col;
    int r_src = row - sr; if (r_src < 0) r_src += od;
    int c_src = col - sc; if (c_src < 0) c_src += id;
    const int idx2 = r_src * id + c_src;

    __shared__ float sG[8][8], sA[8][8], sB[8][8], sdT[8][8];
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f;
    float acc2_0 = 0.0f, acc2_1 = 0.0f, acc2_2 = 0.0f;

    for (int l = 0; l < L; ++l) {
        const int off_o = (l * nbo + bi) * 64 + tid;
        const int off_i = (l * nbi + bj) * 64 + tid;
        sG[r][c] = bf16_to_f(G_all[l * stride_k + idx1]);

        sA[r][c] = bf16_to_f(A_all[off_o]);
        sB[r][c] = bf16_to_f(B_all[off_i]);
        __syncthreads();
        float dt1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dt1 += sA[k][r] * sG[k][c];
        sdT[r][c] = dt1;
        __syncthreads();
        float dm1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dm1 += sdT[r][k] * sB[k][c];
        acc1_0 += alpha[l*3+0] * dm1;
        acc1_1 += alpha[l*3+1] * dm1;
        acc1_2 += alpha[l*3+2] * dm1;

        sA[r][c] = bf16_to_f(C_all[off_o]);
        sB[r][c] = bf16_to_f(D_all[off_i]);
        __syncthreads();
        float dt2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dt2 += sA[k][r] * sG[k][c];
        sdT[r][c] = dt2;
        __syncthreads();
        float dm2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dm2 += sdT[r][k] * sB[k][c];
        acc2_0 += beta[l*3+0] * dm2;
        acc2_1 += beta[l*3+1] * dm2;
        acc2_2 += beta[l*3+2] * dm2;
        __syncthreads();
    }
    dbases1[idx1] = acc1_0; dbases1[stride_k + idx1] = acc1_1; dbases1[2 * stride_k + idx1] = acc1_2;
    dbases2[idx2] = acc2_0; dbases2[stride_k + idx2] = acc2_1; dbases2[2 * stride_k + idx2] = acc2_2;
}

} // extern "C"
"""


class _HipFusedUnpacker:
    def __init__(self):
        rocm_bin = Path(sys.executable).resolve().parent.parent / "Lib" / "site-packages" / "_rocm_sdk_core" / "bin"
        self.hiprtc = ctypes.CDLL(str(rocm_bin / "hiprtc0715.dll"))
        self.hip = ctypes.CDLL(str(rocm_bin / "amdhip64_7.dll"))

        # Ensure PyTorch CUDA/HIP context is initialized on current device
        _ = torch.empty(1, device="cuda")

        # Detect gfx arch (e.g., gfx1201) and cache compiled HSACO binary on disk (2 ms reload!)
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        arch = getattr(props, "gcnArchName", "gfx1201").split(":")[0]
        import hashlib
        src_hash = hashlib.sha256(_KERNEL_SRC.encode("utf-8")).hexdigest()[:12]
        cache_dir = Path(__file__).resolve().parent / ".hip_cache"
        cache_dir.mkdir(exist_ok=True)
        hsaco_path = cache_dir / f"v14_fused_unpack_{arch}_{src_hash}.hsaco"

        if hsaco_path.exists():
            code_bytes = hsaco_path.read_bytes()
            code = ctypes.create_string_buffer(code_bytes, len(code_bytes))
        else:
            prog = ctypes.c_void_p()
            rc = self.hiprtc.hiprtcCreateProgram(
                ctypes.byref(prog),
                _KERNEL_SRC.encode("utf-8"),
                b"v14_fused_unpack.hip",
                0,
                None,
                None,
            )
            assert rc == 0, f"hiprtcCreateProgram failed: {rc}"

            opts = (ctypes.c_char_p * 2)(f"--offload-arch={arch}".encode("utf-8"), b"-O3")
            rc = self.hiprtc.hiprtcCompileProgram(prog, 2, opts)
            if rc != 0:
                log_sz = ctypes.c_size_t()
                self.hiprtc.hiprtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                buf = ctypes.create_string_buffer(log_sz.value)
                self.hiprtc.hiprtcGetProgramLog(prog, buf)
                raise RuntimeError(f"hiprtcCompileProgram failed ({rc}):\n{buf.value.decode('utf-8', errors='replace')}")

            code_sz = ctypes.c_size_t()
            self.hiprtc.hiprtcGetCodeSize(prog, ctypes.byref(code_sz))
            code = ctypes.create_string_buffer(code_sz.value)
            self.hiprtc.hiprtcGetCode(prog, code)
            self.hiprtc.hiprtcDestroyProgram(ctypes.byref(prog))
            hsaco_path.write_bytes(code.raw)

        self.module = ctypes.c_void_p()
        rc = self.hip.hipModuleLoadData(ctypes.byref(self.module), code)
        assert rc == 0, f"hipModuleLoadData failed: {rc}"

        self.func = ctypes.c_void_p()
        rc = self.hip.hipModuleGetFunction(ctypes.byref(self.func), self.module, b"v14_fused_unpack_b8_k3_bf16")
        assert rc == 0, f"hipModuleGetFunction failed: {rc}"

        self.func_bwd_row = ctypes.c_void_p()
        rc = self.hip.hipModuleGetFunction(ctypes.byref(self.func_bwd_row), self.module, b"v14_bwd_row_b8_k3_bf16")
        assert rc == 0, f"hipModuleGetFunction(bwd_row) failed: {rc}"
        self.func_bwd_col = ctypes.c_void_p()
        rc = self.hip.hipModuleGetFunction(ctypes.byref(self.func_bwd_col), self.module, b"v14_bwd_col_b8_k3_bf16")
        assert rc == 0, f"hipModuleGetFunction(bwd_col) failed: {rc}"
        self.func_bwd_bases = ctypes.c_void_p()
        rc = self.hip.hipModuleGetFunction(ctypes.byref(self.func_bwd_bases), self.module, b"v14_bwd_bases_b8_k3_bf16")
        assert rc == 0, f"hipModuleGetFunction(bwd_bases) failed: {rc}"

        self.hip.hipModuleLaunchKernel.argtypes = [
            ctypes.c_void_p,  # f
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # grid
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,  # block
            ctypes.c_uint,    # sharedMemBytes
            ctypes.c_void_p,  # stream
            ctypes.POINTER(ctypes.c_void_p),  # kernelParams
            ctypes.c_void_p,  # extra
        ]
        self.hip.hipModuleLaunchKernel.restype = ctypes.c_int

    def launch(
        self,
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
        if out is None:
            out = torch.empty((od, id_), dtype=torch.bfloat16, device=bases.device)

        p_bases = ctypes.c_void_p(bases.data_ptr())
        p_A = ctypes.c_void_p(A.data_ptr())
        p_B = ctypes.c_void_p(B.data_ptr())
        p_C = ctypes.c_void_p(C.data_ptr())
        p_D = ctypes.c_void_p(D.data_ptr())
        p_U = ctypes.c_void_p(U.data_ptr() if U is not None else 0)
        p_V = ctypes.c_void_p(V.data_ptr() if V is not None else 0)
        p_out = ctypes.c_void_p(out.data_ptr())
        ca0, ca1, ca2 = ctypes.c_float(a0), ctypes.c_float(a1), ctypes.c_float(a2)
        cb0, cb1, cb2 = ctypes.c_float(b0), ctypes.c_float(b1), ctypes.c_float(b2)
        cod, cid, csr, csc, cr = ctypes.c_int(od), ctypes.c_int(id_), ctypes.c_int(sr), ctypes.c_int(sc), ctypes.c_int(r_svd)

        params = (ctypes.c_void_p * 19)(
            ctypes.addressof(p_bases),
            ctypes.addressof(p_A),
            ctypes.addressof(p_B),
            ctypes.addressof(p_C),
            ctypes.addressof(p_D),
            ctypes.addressof(p_U),
            ctypes.addressof(p_V),
            ctypes.addressof(p_out),
            ctypes.addressof(ca0), ctypes.addressof(ca1), ctypes.addressof(ca2),
            ctypes.addressof(cb0), ctypes.addressof(cb1), ctypes.addressof(cb2),
            ctypes.addressof(cod), ctypes.addressof(cid),
            ctypes.addressof(csr), ctypes.addressof(csc), ctypes.addressof(cr),
        )
        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(bases.device).cuda_stream)
        rc = self.hip.hipModuleLaunchKernel(
            self.func,
            id_ // 8, od // 8, 1,
            8, 8, 1,
            0,
            stream_ptr,
            params,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"hipModuleLaunchKernel failed: {rc}")
        return out

    def launch_backward_bank(
        self,
        bases: torch.Tensor,   # [3, od, id] bf16
        G_all: torch.Tensor,   # [L, od, id] bf16
        A_all: torch.Tensor,   # [L, nbo, 8, 8] bf16
        B_all: torch.Tensor,   # [L, nbi, 8, 8] bf16
        C_all: torch.Tensor,   # [L, nbo, 8, 8] bf16
        D_all: torch.Tensor,   # [L, nbi, 8, 8] bf16
        alpha: torch.Tensor,   # [L, 3] float32
        beta: torch.Tensor,    # [L, 3] float32
        sr: int, sc: int,
    ):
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

        stream_ptr = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        ints = [ctypes.c_int(v) for v in (L, od, id_, sr, sc)]
        int_addrs = [ctypes.addressof(x) for x in ints]

        # 1. Row kernel: dA, dC, dalpha_row, dbeta_row (0 atomics!)
        p1 = [ctypes.c_void_p(t.data_ptr()) for t in (bases, G_all, A_all, B_all, C_all, D_all, alpha, beta, dalpha_row, dbeta_row, dA, dC)]
        params1 = (ctypes.c_void_p * (len(p1) + 5))(*[ctypes.addressof(x) for x in p1], *int_addrs)
        rc = self.hip.hipModuleLaunchKernel(self.func_bwd_row, nbo, L, 1, 8, 8, 1, 0, stream_ptr, params1, None)
        if rc != 0: raise RuntimeError(f"hipModuleLaunchKernel(bwd_row) failed: {rc}")

        # 2. Col kernel: dB, dD (0 atomics!)
        p2 = [ctypes.c_void_p(t.data_ptr()) for t in (bases, G_all, A_all, C_all, alpha, beta, dB, dD)]
        params2 = (ctypes.c_void_p * (len(p2) + 5))(*[ctypes.addressof(x) for x in p2], *int_addrs)
        rc = self.hip.hipModuleLaunchKernel(self.func_bwd_col, nbi, L, 1, 8, 8, 1, 0, stream_ptr, params2, None)
        if rc != 0: raise RuntimeError(f"hipModuleLaunchKernel(bwd_col) failed: {rc}")

        # 3. Bases kernel: dbases1, dbases2 (0 atomics!)
        p3 = [ctypes.c_void_p(t.data_ptr()) for t in (G_all, A_all, B_all, C_all, D_all, alpha, beta, dbases1, dbases2)]
        params3 = (ctypes.c_void_p * (len(p3) + 5))(*[ctypes.addressof(x) for x in p3], *int_addrs)
        rc = self.hip.hipModuleLaunchKernel(self.func_bwd_bases, nbi, nbo, 1, 8, 8, 1, 0, stream_ptr, params3, None)
        if rc != 0: raise RuntimeError(f"hipModuleLaunchKernel(bwd_bases) failed: {rc}")

        dbases1.add_(dbases2)
        return dbases1, dalpha_row.sum(dim=1), dbeta_row.sum(dim=1), dA, dB, dC, dD


_UNPACKERS: dict[int, _HipFusedUnpacker] = {}


def get_fused_unpacker(device: torch.device) -> _HipFusedUnpacker:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    u = _UNPACKERS.get(idx)
    if u is None:
        with torch.cuda.device(idx):
            u = _HipFusedUnpacker()
        _UNPACKERS[idx] = u
    return u
