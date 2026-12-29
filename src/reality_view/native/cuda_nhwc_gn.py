"""Native CUDA NHWC GroupNorm kernel for channels_last FP16 inference (e.g. Difix VAE/UNet).

Eliminates NCHW<->NHWC cuDNN layout transposes and PyTorch's slow channels_last
native_group_norm fallback while preserving FP32 mean/variance accumulation parity.
"""

from __future__ import annotations
import os

import logging
import threading

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

_MOD = None
_LOCK = threading.Lock()
_FAILED = False

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor nhwc_group_norm_f16(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, int64_t num_groups, double eps, bool apply_silu);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

// High-occupancy vectorized half2 NHWC stats kernel when C is even and D is even.
// Processes `px_step = blockDim.x / C2` (when C2 <= 256) or 1 pixel per iteration.
__global__ void nhwc_gn_stats_h2_k(
    const __half2* __restrict__ x2,
    float* __restrict__ stats,
    int64_t HW,
    int C2,
    int G,
    int D2) {
    extern __shared__ float smem[];  // 2 * G floats if C2 > 256, else 2 * blockDim.x floats
    const int n = blockIdx.y;
    const int64_t total_h2 = HW * (int64_t)C2;
    const __half2* base = x2 + (int64_t)n * total_h2;

    if (C2 <= 256 && (256 % C2 == 0)) {
        // Every thread tid owns channel-pair c2 = tid % C2 across multiple pixels in parallel!
        float* s_sum = smem;
        float* s_sq = smem + 256;
        const int tid = threadIdx.x;
        const int px_step = 256 / C2;
        const int my_px = tid / C2;
        const int c2 = tid % C2;

        float sum = 0.0f;
        float sq = 0.0f;
        for (int64_t hw = (int64_t)blockIdx.x * px_step + my_px; hw < HW; hw += (int64_t)gridDim.x * px_step) {
            float2 f = __half22float2(base[hw * C2 + c2]);
            sum += f.x + f.y;
            sq += f.x * f.x + f.y * f.y;
        }
        s_sum[tid] = sum;
        s_sq[tid] = sq;
        __syncthreads();

        // First C2 threads sum across the px_step slots for their channel-pair.
        if (tid < C2) {
            float cs = 0.0f, cq = 0.0f;
            for (int p = 0; p < px_step; ++p) {
                cs += s_sum[p * C2 + tid];
                cq += s_sq[p * C2 + tid];
            }
            s_sum[tid] = cs;
            s_sq[tid] = cq;
        }
        __syncthreads();

        if (tid < G) {
            float gs = 0.0f, gq = 0.0f;
            const int c0 = tid * D2;
            for (int i = 0; i < D2; ++i) {
                gs += s_sum[c0 + i];
                gq += s_sq[c0 + i];
            }
            float* st = stats + n * (2 * G);
            atomicAdd(st + tid, gs);
            atomicAdd(st + G + tid, gq);
        }
    } else {
        // Generic C2 (e.g. 160, 320, 640): thread loops over hw, warp-shuffle reduces contiguous D2 channels where possible.
        float* g_sum = smem;
        float* g_sq = smem + G;
        for (int i = threadIdx.x; i < 2 * G; i += blockDim.x) {
            smem[i] = 0.0f;
        }
        __syncthreads();

        if (C2 <= 512) {
            // Fast register accumulation when C2 <= 512 (e.g. C=320->C2=160, C=640->C2=320).
            // blockDim.x == C2
            float sum = 0.0f, sq = 0.0f;
            const int c2 = threadIdx.x;
            for (int64_t hw = blockIdx.x; hw < HW; hw += gridDim.x) {
                float2 f = __half22float2(base[hw * C2 + c2]);
                sum += f.x + f.y;
                sq += f.x * f.x + f.y * f.y;
            }
            const int g = c2 / D2;
            atomicAdd(g_sum + g, sum);
            atomicAdd(g_sq + g, sq);
        } else {
            for (int64_t hw = blockIdx.x; hw < HW; hw += gridDim.x) {
                const __half2* row = base + hw * C2;
                for (int c2 = threadIdx.x; c2 < C2; c2 += blockDim.x) {
                    float2 f = __half22float2(row[c2]);
                    int g = c2 / D2;
                    atomicAdd(g_sum + g, f.x + f.y);
                    atomicAdd(g_sq + g, f.x * f.x + f.y * f.y);
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < G) {
            int g = threadIdx.x;
            float* st = stats + n * (2 * G);
            atomicAdd(st + g, g_sum[g]);
            atomicAdd(st + G + g, g_sq[g]);
        }
    }
}

__global__ void nhwc_gn_apply_h2_k(
    const __half2* __restrict__ x2,
    __half2* __restrict__ y2,
    const float* __restrict__ stats,
    const __half2* __restrict__ gamma2,
    const __half2* __restrict__ beta2,
    int64_t HW,
    int C2,
    int G,
    int D2,
    float inv_N,
    float eps,
    bool apply_silu) {
    extern __shared__ float smem[];  // 2 * C2 float2 packed as 4 * C2 floats: sc2, sh2
    float2* sc2 = reinterpret_cast<float2*>(smem);
    float2* sh2 = reinterpret_cast<float2*>(smem) + C2;

    const int n = blockIdx.y;
    const float* st = stats + n * (2 * G);
    for (int c2 = threadIdx.x; c2 < C2; c2 += blockDim.x) {
        int g = c2 / D2;
        float mean = st[g] * inv_N;
        float ex2 = st[G + g] * inv_N;
        float var = fmaxf(ex2 - mean * mean, 0.0f);
        float rstd = rsqrtf(var + eps);
        float2 w = gamma2 ? __half22float2(gamma2[c2]) : make_float2(1.0f, 1.0f);
        float2 b = beta2 ? __half22float2(beta2[c2]) : make_float2(0.0f, 0.0f);
        float2 sc = make_float2(rstd * w.x, rstd * w.y);
        float2 sh = make_float2(b.x - mean * sc.x, b.y - mean * sc.y);
        sc2[c2] = sc;
        sh2[c2] = sh;
    }
    __syncthreads();

    const int64_t total_h2 = HW * (int64_t)C2;
    const __half2* in_b = x2 + (int64_t)n * total_h2;
    __half2* out_b = y2 + (int64_t)n * total_h2;

    if (C2 <= 256 && (256 % C2 == 0)) {
        const int px_step = 256 / C2;
        const int my_px = threadIdx.x / C2;
        const int c2 = threadIdx.x % C2;
        const float2 sc = sc2[c2];
        const float2 sh = sh2[c2];
        if (apply_silu) {
            for (int64_t hw = (int64_t)blockIdx.x * px_step + my_px; hw < HW; hw += (int64_t)gridDim.x * px_step) {
                float2 v = __half22float2(in_b[hw * C2 + c2]);
                float ox = v.x * sc.x + sh.x;
                float oy = v.y * sc.y + sh.y;
                ox = ox * __frcp_rn(1.0f + __expf(-ox));
                oy = oy * __frcp_rn(1.0f + __expf(-oy));
                out_b[hw * C2 + c2] = __float22half2_rn(make_float2(ox, oy));
            }
        } else {
            for (int64_t hw = (int64_t)blockIdx.x * px_step + my_px; hw < HW; hw += (int64_t)gridDim.x * px_step) {
                float2 v = __half22float2(in_b[hw * C2 + c2]);
                out_b[hw * C2 + c2] = __float22half2_rn(make_float2(v.x * sc.x + sh.x, v.y * sc.y + sh.y));
            }
        }
    } else {
        for (int64_t hw = blockIdx.x; hw < HW; hw += gridDim.x) {
            const __half2* row_in = in_b + hw * C2;
            __half2* row_out = out_b + hw * C2;
            for (int c2 = threadIdx.x; c2 < C2; c2 += blockDim.x) {
                float2 v = __half22float2(row_in[c2]);
                float2 sc = sc2[c2];
                float2 sh = sh2[c2];
                float ox = v.x * sc.x + sh.x;
                float oy = v.y * sc.y + sh.y;
                if (apply_silu) {
                    ox = ox * __frcp_rn(1.0f + __expf(-ox));
                    oy = oy * __frcp_rn(1.0f + __expf(-oy));
                }
                row_out[c2] = __float22half2_rn(make_float2(ox, oy));
            }
        }
    }
}

}  // namespace

torch::Tensor nhwc_group_norm_f16(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t num_groups,
    double eps,
    bool apply_silu) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16, "x must be CUDA float16");
    TORCH_CHECK(x.dim() == 4, "x must be 4D NCHW");
    const int64_t N = x.size(0);
    const int64_t C = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t HW = H * W;
    TORCH_CHECK(C % num_groups == 0 && (C / num_groups) % 2 == 0 && HW > 0, "requires even D=C/G");
    const int C2 = (int)(C / 2);
    const int D2 = (int)(C2 / num_groups);

    auto x_cl = x.contiguous(at::MemoryFormat::ChannelsLast);
    auto out = at::empty_like(x_cl, at::MemoryFormat::ChannelsLast);

    auto stream = at::cuda::getCurrentCUDAStream();
    auto stats = at::zeros({N, 2 * num_groups}, x.options().dtype(torch::kFloat32));

    const __half2* x2p = reinterpret_cast<const __half2*>(x_cl.data_ptr<at::Half>());
    float* stp = stats.data_ptr<float>();

    if (C2 <= 256 && (256 % C2 == 0)) {
        int px_step = 256 / C2;
        int64_t max_tiles = 1024;
        int64_t need_tiles = (HW + px_step - 1) / px_step;
        int64_t tiles = need_tiles < max_tiles ? need_tiles : max_tiles;
        dim3 grid((unsigned int)tiles, (unsigned int)N);
        size_t sh_stats = 512 * sizeof(float);
        nhwc_gn_stats_h2_k<<<grid, 256, sh_stats, stream>>>(x2p, stp, HW, C2, (int)num_groups, D2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        const __half2* g2p = weight.defined() ? reinterpret_cast<const __half2*>(weight.contiguous().data_ptr<at::Half>()) : nullptr;
        const __half2* b2p = bias.defined() ? reinterpret_cast<const __half2*>(bias.contiguous().data_ptr<at::Half>()) : nullptr;
        __half2* y2p = reinterpret_cast<__half2*>(out.data_ptr<at::Half>());
        float inv_N = 1.0f / (float)(HW * (C / num_groups));
        size_t sh_apply = (size_t)(4 * C2) * sizeof(float);
        nhwc_gn_apply_h2_k<<<grid, 256, sh_apply, stream>>>(
            x2p, y2p, stp, g2p, b2p, HW, C2, (int)num_groups, D2, inv_N, (float)eps, apply_silu);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        int threads = (C2 <= 512) ? C2 : 256;
        int64_t tiles = HW < 512 ? HW : 512;
        dim3 grid((unsigned int)tiles, (unsigned int)N);
        size_t sh_stats = (size_t)(2 * num_groups) * sizeof(float);
        nhwc_gn_stats_h2_k<<<grid, (unsigned int)threads, sh_stats, stream>>>(x2p, stp, HW, C2, (int)num_groups, D2);
        C10_CUDA_KERNEL_LAUNCH_CHECK();

        int apply_threads = C2 < 256 ? C2 : 256;
        const __half2* g2p = weight.defined() ? reinterpret_cast<const __half2*>(weight.contiguous().data_ptr<at::Half>()) : nullptr;
        const __half2* b2p = bias.defined() ? reinterpret_cast<const __half2*>(bias.contiguous().data_ptr<at::Half>()) : nullptr;
        __half2* y2p = reinterpret_cast<__half2*>(out.data_ptr<at::Half>());
        float inv_N = 1.0f / (float)(HW * (C / num_groups));
        size_t sh_apply = (size_t)(4 * C2) * sizeof(float);
        nhwc_gn_apply_h2_k<<<grid, (unsigned int)apply_threads, sh_apply, stream>>>(
            x2p, y2p, stp, g2p, b2p, HW, C2, (int)num_groups, D2, inv_N, (float)eps, apply_silu);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
"""


def _load():
    global _MOD, _FAILED
    if _MOD is not None or _FAILED:
        return _MOD
    with _LOCK:
        if _MOD is not None or _FAILED:
            return _MOD
        try:
            # Reuse reality_view.native.cuda_kernels MSVC/CUDA toolchain setup if not yet initialized.
            from reality_view.native.cuda_kernels import lib as _load_base_cuda

            _load_base_cuda()
            from torch.utils.cpp_extension import load_inline

            _MOD = load_inline(
                name="rv_cuda_nhwc_gn_v3",
                cpp_sources=[_CPP_SRC],
                cuda_sources=[_CUDA_SRC],
                functions=["nhwc_group_norm_f16"],
                extra_cflags=(["/O2", "/Zc:preprocessor"] if os.name == "nt" else ["-O3"]),
                extra_cuda_cflags=(
                    ["-O3", "-Xcompiler", "/Zc:preprocessor"] if os.name == "nt" else ["-O3"]
                ),
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("nhwc_group_norm_f16 CUDA build failed (%s); using PyTorch fallback", exc)
            _FAILED = True
            _MOD = None
    return _MOD


def nhwc_group_norm(
    x: torch.Tensor,
    num_groups: int,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
    apply_silu: bool = False,
) -> torch.Tensor:
    """GroupNorm (with optional fused SiLU) optimized for CUDA float16 channels_last tensors."""
    if (
        x.is_cuda
        and x.dtype == torch.float16
        and x.dim() == 4
        and x.size(1) % num_groups == 0
        and (x.size(1) // num_groups) % 2 == 0
        and x.size(2) * x.size(3) > 0
        and x.is_contiguous(memory_format=torch.channels_last)
        and (weight is None or (weight.is_cuda and weight.dtype == torch.float16))
        and (bias is None or (bias.is_cuda and bias.dtype == torch.float16))
    ):
        mod = _load()
        if mod is not None:
            w = weight if weight is not None else torch.Tensor()
            b = bias if bias is not None else torch.Tensor()
            return mod.nhwc_group_norm_f16(x, w, b, int(num_groups), float(eps), bool(apply_silu))
    out = F.group_norm(x, num_groups, weight, bias, eps)
    return F.silu(out) if apply_silu else out


class NHWCGroupNorm(nn.Module):
    """Drop-in replacement for nn.GroupNorm (optionally fused with SiLU) for channels_last CUDA FP16."""

    def __init__(self, gn: nn.GroupNorm, apply_silu: bool = False) -> None:
        super().__init__()
        self.num_groups = int(gn.num_groups)
        self.num_channels = int(gn.num_channels)
        self.eps = float(gn.eps)
        self.affine = bool(gn.affine)
        self.apply_silu = bool(apply_silu)
        self.weight = gn.weight
        self.bias = gn.bias

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        return nhwc_group_norm(
            inp, self.num_groups, self.weight, self.bias, self.eps, apply_silu=self.apply_silu
        )


def install_nhwc_groupnorm(root: nn.Module) -> int:
    """Replace nn.GroupNorm submodules in-place with NHWCGroupNorm, fusing SiLU where safe."""
    if _load() is None:
        return 0
    replaced = 0
    for mod in list(root.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.GroupNorm):
                setattr(mod, name, NHWCGroupNorm(child))
                replaced += 1
        # Safely fuse norm1/norm2 + nonlinearity in ResnetBlock2D when no time_emb_proj uses nonlinearity
        if (
            isinstance(getattr(mod, "norm1", None), NHWCGroupNorm)
            and isinstance(getattr(mod, "norm2", None), NHWCGroupNorm)
            and isinstance(getattr(mod, "nonlinearity", None), nn.SiLU)
            and getattr(mod, "time_emb_proj", None) is None
            and getattr(mod, "time_embedding_norm", "default") == "default"
        ):
            mod.norm1.apply_silu = True
            mod.norm2.apply_silu = True
            mod.nonlinearity = nn.Identity()
        # Safely fuse conv_norm_out + conv_act (Encoder / Decoder / UNet tail)
        if isinstance(getattr(mod, "conv_norm_out", None), NHWCGroupNorm) and isinstance(
            getattr(mod, "conv_act", None), nn.SiLU
        ):
            mod.conv_norm_out.apply_silu = True
            mod.conv_act = nn.Identity()
    return replaced
