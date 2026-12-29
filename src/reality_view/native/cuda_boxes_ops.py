"""Native CUDA accelerated OBB + shadow + recent-seen carving for Boxes.

Replaces Boxes.carve_mask's BEV voxel-hash prefilter + chunked einsum allocations
with a single zero-temporary-VRAM tiled CUDA kernel (with exact PyTorch fallback).
"""

from __future__ import annotations
import os

import logging
import threading

import torch

log = logging.getLogger(__name__)

_MOD = None
_LOCK = threading.Lock()
_FAILED = False

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor boxes_carve_mask_cuda(
    torch::Tensor p,
    torch::Tensor c_adv,
    torch::Tensor R,
    torch::Tensor half,
    torch::Tensor aabb_half,
    torch::Tensor t_seen,
    double body_margin,
    double shadow_margin,
    double t_thresh,
    bool need_body);
torch::Tensor boxes_aabb_mask_cuda(
    torch::Tensor p,
    torch::Tensor c,
    torch::Tensor aabb_half);
torch::Tensor boxes_behind_mover_cuda(
    torch::Tensor o,
    torch::Tensor p,
    torch::Tensor c_base,
    torch::Tensor v,
    torch::Tensor R,
    torch::Tensor half_pad,
    torch::Tensor t_abs,
    double t_ref,
    double margin,
    double range_margin,
    bool has_t_tensor);
std::vector<torch::Tensor> boxes_label_zones_cuda(
    torch::Tensor p,
    torch::Tensor cen_xy,
    torch::Tensor rad_xy,
    torch::Tensor c_base,
    torch::Tensor v,
    torch::Tensor R,
    torch::Tensor half,
    torch::Tensor t_abs,
    double t_ref,
    double dt_scalar,
    double body_margin,
    torch::Tensor sh_t,
    double sh_s,
    torch::Tensor so_t,
    double so_s,
    bool has_t_tensor,
    bool need_sh,
    bool has_sh_tensor,
    bool need_so,
    bool has_so_tensor);
std::vector<torch::Tensor> carve_free_space_cuda(
    torch::Tensor xyz,
    double rig0,
    double rig1,
    double rig2,
    torch::Tensor T_cw,
    torch::Tensor K,
    torch::Tensor D,
    torch::Tensor lvl_size,
    torch::Tensor n_ghost,
    double max_dist,
    double confirm,
    double ratio,
    bool has_size);
std::vector<torch::Tensor> sky_vote_cuda(
    torch::Tensor xyz,
    double rig0,
    double rig1,
    double rig2,
    torch::Tensor T_cw,
    torch::Tensor K,
    torch::Tensor D,
    torch::Tensor SKY,
    torch::Tensor n_look,
    torch::Tensor n_skyv,
    double max_dist,
    double min_looks,
    double frac);
torch::Tensor contact_shadows_cuda(
    torch::Tensor depth,
    torch::Tensor ray,
    torch::Tensor T_wc,
    torch::Tensor c_b,
    torch::Tensor R_b,
    torch::Tensor h_b,
    torch::Tensor aabb_half,
    double ground_z,
    double strength,
    double soft_m);
torch::Tensor densify_interp4_cuda(
    torch::Tensor D_in,
    torch::Tensor rz,
    torch::Tensor cam_h,
    int64_t gap_v,
    int64_t gap_h,
    int64_t gap_v2);
std::vector<torch::Tensor> completion_lookup_cuda(
    torch::Tensor ks_all,
    torch::Tensor pts3,
    torch::Tensor bi_ids,
    torch::Tensor c_sum,
    torch::Tensor c_cnt,
    double cell,
    bool need_local);
torch::Tensor chunk_segment_sigs_cuda(
    torch::Tensor pts,
    torch::Tensor rgb,
    torch::Tensor rad,
    torch::Tensor seg_starts,
    torch::Tensor seg_counts);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

namespace {

constexpr int BOX_TILE = 64;

__global__ void boxes_carve_mask_k(
    const float* __restrict__ p,
    const float* __restrict__ c_adv,
    const float* __restrict__ R,
    const float* __restrict__ half,
    const float* __restrict__ aabb_half,
    const double* __restrict__ t_seen,
    bool* __restrict__ out,
    int64_t N,
    int B,
    float body_margin,
    float shadow_margin,
    double t_thresh,
    bool need_body) {
    __shared__ float s_c[BOX_TILE * 3];
    __shared__ float s_R[BOX_TILE * 9];
    __shared__ float s_h[BOX_TILE * 3];
    __shared__ float s_ab[BOX_TILE * 3];

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid_pt = (idx < N);
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    if (valid_pt) {
        const float* pt = p + idx * 3;
        px = pt[0];
        py = pt[1];
        pz = pt[2];
    }

    bool body = false;
    bool shadow = false;

    for (int base = 0; base < B; base += BOX_TILE) {
        const int count = (B - base) < BOX_TILE ? (B - base) : BOX_TILE;
        for (int t = threadIdx.x; t < count * 3; t += blockDim.x) {
            int b = base + (t / 3);
            int k = t % 3;
            s_c[t] = c_adv[b * 3 + k];
            s_h[t] = half[b * 3 + k];
            s_ab[t] = aabb_half[b * 3 + k];
        }
        for (int t = threadIdx.x; t < count * 9; t += blockDim.x) {
            s_R[t] = R[base * 9 + t];
        }
        __syncthreads();

        if (valid_pt && !(body || (!need_body && shadow))) {
            for (int i = 0; i < count; ++i) {
                const float* cb = s_c + i * 3;
                const float* ab = s_ab + i * 3;
                const float dx = px - cb[0];
                const float dy = py - cb[1];
                const float dz = pz - cb[2];
                if (fabsf(dx) >= ab[0] || fabsf(dy) >= ab[1] || fabsf(dz) >= ab[2]) {
                    continue;
                }
                const float* rb = s_R + i * 9;
                // local = R^T @ (p - c_adv)  (matching einsum("ji,j->i", R, d))
                const float lx = rb[0] * dx + rb[3] * dy + rb[6] * dz;
                const float ly = rb[1] * dx + rb[4] * dy + rb[7] * dz;
                const float lz = rb[2] * dx + rb[5] * dy + rb[8] * dz;
                const float* hb = s_h + i * 3;
                const float ax = fabsf(lx);
                const float ay = fabsf(ly);
                if (lz < hb[2] + 0.25f) {
                    if (need_body) {
                        if (ax < hb[0] + body_margin && ay < hb[1] + body_margin && lz > -hb[2] + 0.12f) {
                            body = true;
                        }
                    }
                    if (ax < hb[0] + shadow_margin && ay < hb[1] + shadow_margin && lz > -hb[2] - 0.3f) {
                        shadow = true;
                    }
                }
                if (body || (!need_body && shadow)) {
                    break;
                }
            }
        }
        __syncthreads();
    }

    if (valid_pt) {
        if (need_body) {
            bool hit = body;
            if (!hit && shadow) {
                hit = (t_seen[idx] > t_thresh);
            }
            out[idx] = hit;
        } else {
            out[idx] = shadow;
        }
    }
}

}  // namespace

torch::Tensor boxes_carve_mask_cuda(
    torch::Tensor p,
    torch::Tensor c_adv,
    torch::Tensor R,
    torch::Tensor half,
    torch::Tensor aabb_half,
    torch::Tensor t_seen,
    double body_margin,
    double shadow_margin,
    double t_thresh,
    bool need_body) {
    TORCH_CHECK(p.is_cuda() && p.scalar_type() == torch::kFloat32 && p.dim() == 2 && p.size(1) == 3, "p must be N x 3 float32 CUDA");
    const int64_t N = p.size(0);
    const int B = (int)c_adv.size(0);
    auto out = torch::empty({N}, p.options().dtype(torch::kBool));
    if (N == 0 || B == 0) {
        out.zero_();
        return out;
    }

    auto p_c = p.contiguous();
    auto c_c = c_adv.contiguous();
    auto r_c = R.contiguous();
    auto h_c = half.contiguous();
    auto ab_c = aabb_half.contiguous();
    const double* ts_ptr = nullptr;
    torch::Tensor ts_c;
    if (need_body) {
        ts_c = t_seen.to(torch::kFloat64).contiguous();
        ts_ptr = ts_c.data_ptr<double>();
    }

    const int threads = 256;
    const int64_t blocks = (N + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    boxes_carve_mask_k<<<(unsigned int)blocks, threads, 0, stream>>>(
        p_c.data_ptr<float>(),
        c_c.data_ptr<float>(),
        r_c.data_ptr<float>(),
        h_c.data_ptr<float>(),
        ab_c.data_ptr<float>(),
        ts_ptr,
        out.data_ptr<bool>(),
        N,
        B,
        (float)body_margin,
        (float)shadow_margin,
        t_thresh,
        need_body);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

__global__ void boxes_aabb_mask_k(
    const float* __restrict__ p,
    const float* __restrict__ c,
    const float* __restrict__ ab,
    bool* __restrict__ out,
    int64_t N,
    int B) {
    __shared__ float s_c[BOX_TILE * 3];
    __shared__ float s_ab[BOX_TILE * 3];

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid_pt = (idx < N);
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    if (valid_pt) {
        const float* pt = p + idx * 3;
        px = pt[0];
        py = pt[1];
        pz = pt[2];
    }
    bool hit = false;
    for (int base = 0; base < B; base += BOX_TILE) {
        const int count = (B - base) < BOX_TILE ? (B - base) : BOX_TILE;
        for (int t = threadIdx.x; t < count * 3; t += blockDim.x) {
            int b = base + (t / 3);
            int k = t % 3;
            s_c[t] = c[b * 3 + k];
            s_ab[t] = ab[b * 3 + k];
        }
        __syncthreads();
        if (valid_pt && !hit) {
            for (int i = 0; i < count; ++i) {
                const float* cb = s_c + i * 3;
                const float* abb = s_ab + i * 3;
                if (fabsf(px - cb[0]) <= abb[0] && fabsf(py - cb[1]) <= abb[1] && fabsf(pz - cb[2]) <= abb[2]) {
                    hit = true;
                    break;
                }
            }
        }
        __syncthreads();
    }
    if (valid_pt) {
        out[idx] = hit;
    }
}

torch::Tensor boxes_aabb_mask_cuda(torch::Tensor p, torch::Tensor c, torch::Tensor aabb_half) {
    TORCH_CHECK(p.is_cuda() && p.scalar_type() == torch::kFloat32 && p.dim() == 2 && p.size(1) == 3, "p must be N x 3 float32 CUDA");
    const int64_t N = p.size(0);
    const int B = (int)c.size(0);
    auto out = torch::empty({N}, p.options().dtype(torch::kBool));
    if (N == 0 || B == 0) {
        out.zero_();
        return out;
    }
    const int threads = 256;
    const int64_t blocks = (N + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    boxes_aabb_mask_k<<<(unsigned int)blocks, threads, 0, stream>>>(
        p.contiguous().data_ptr<float>(),
        c.contiguous().data_ptr<float>(),
        aabb_half.contiguous().data_ptr<float>(),
        out.data_ptr<bool>(),
        N,
        B);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

__global__ void boxes_behind_mover_k(
    const float* __restrict__ o,
    const float* __restrict__ p,
    const float* __restrict__ c_base,
    const float* __restrict__ v,
    const float* __restrict__ R,
    const float* __restrict__ half_pad,
    const double* __restrict__ t_abs,
    bool* __restrict__ out,
    int64_t N,
    int B,
    double t_ref,
    float range_margin,
    bool has_t_tensor) {
    __shared__ float s_c[BOX_TILE * 3];
    __shared__ float s_v[BOX_TILE * 3];
    __shared__ float s_R[BOX_TILE * 9];
    __shared__ float s_h[BOX_TILE * 3];

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid_pt = (idx < N);
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float dt = 0.0f;
    if (valid_pt) {
        ox = o[idx * 3 + 0]; oy = o[idx * 3 + 1]; oz = o[idx * 3 + 2];
        px = p[idx * 3 + 0]; py = p[idx * 3 + 1]; pz = p[idx * 3 + 2];
        dt = has_t_tensor ? (float)(t_abs[idx] - t_ref) : (float)t_ref;
    }
    const float dx_op = px - ox;
    const float dy_op = py - oy;
    const float dz_op = pz - oz;

    bool hit = false;
    for (int base = 0; base < B; base += BOX_TILE) {
        const int count = (B - base) < BOX_TILE ? (B - base) : BOX_TILE;
        for (int t = threadIdx.x; t < count * 3; t += blockDim.x) {
            int b = base + (t / 3);
            int k = t % 3;
            s_c[t] = c_base[b * 3 + k];
            s_v[t] = v[b * 3 + k];
            s_h[t] = half_pad[b * 3 + k];
        }
        for (int t = threadIdx.x; t < count * 9; t += blockDim.x) {
            s_R[t] = R[base * 9 + t];
        }
        __syncthreads();

        if (valid_pt && !hit) {
            for (int i = 0; i < count; ++i) {
                const float cx = s_c[i * 3 + 0] + s_v[i * 3 + 0] * dt;
                const float cy = s_c[i * 3 + 1] + s_v[i * 3 + 1] * dt;
                const float cz = s_c[i * 3 + 2] + s_v[i * 3 + 2] * dt;
                const float* rb = s_R + i * 9;
                const float* hb = s_h + i * 3;
                float hx = hb[0], hy = hb[1], hz = hb[2];
                if (range_margin > 0.0f) {
                    float cvx = cx - ox, cvy = cy - oy, cvz = cz - oz;
                    float dist = sqrtf(cvx * cvx + cvy * cvy + cvz * cvz);
                    float extra = range_margin * dist;
                    hx += extra; hy += extra; hz += extra;
                }
                // lo = (O - c) @ R, lp = (P - c) @ R  (row-vector times R -> column dot)
                const float ox_c = ox - cx, oy_c = oy - cy, oz_c = oz - cz;
                const float px_c = px - cx, py_c = py - cy, pz_c = pz - cz;
                const float lox = ox_c * rb[0] + oy_c * rb[3] + oz_c * rb[6];
                const float loy = ox_c * rb[1] + oy_c * rb[4] + oz_c * rb[7];
                const float loz = ox_c * rb[2] + oy_c * rb[5] + oz_c * rb[8];
                const float lpx = px_c * rb[0] + py_c * rb[3] + pz_c * rb[6];
                const float lpy = px_c * rb[1] + py_c * rb[4] + pz_c * rb[7];
                const float lpz = px_c * rb[2] + py_c * rb[5] + pz_c * rb[8];
                const float d0 = lpx - lox;
                const float d1 = lpy - loy;
                const float d2 = lpz - loz;
                const float id0 = 1.0f / (fabsf(d0) < 1e-6f ? 1e-6f : d0);
                const float id1 = 1.0f / (fabsf(d1) < 1e-6f ? 1e-6f : d1);
                const float id2 = 1.0f / (fabsf(d2) < 1e-6f ? 1e-6f : d2);
                const float t10 = (-hx - lox) * id0, t20 = (hx - lox) * id0;
                const float t11 = (-hy - loy) * id1, t21 = (hy - loy) * id1;
                const float t12 = (-hz - loz) * id2, t22 = (hz - loz) * id2;
                const float tmin = fmaxf(fminf(t10, t20), fmaxf(fminf(t11, t21), fminf(t12, t22)));
                const float tmax = fminf(fmaxf(t10, t20), fminf(fmaxf(t11, t21), fmaxf(t12, t22)));
                if (tmax >= tmin && tmin > 0.0f && tmin < 0.97f) {
                    hit = true;
                    break;
                }
            }
        }
        __syncthreads();
    }
    if (valid_pt) {
        out[idx] = hit;
    }
}

torch::Tensor boxes_behind_mover_cuda(
    torch::Tensor o,
    torch::Tensor p,
    torch::Tensor c_base,
    torch::Tensor v,
    torch::Tensor R,
    torch::Tensor half_pad,
    torch::Tensor t_abs,
    double t_ref,
    double margin,
    double range_margin,
    bool has_t_tensor) {
    TORCH_CHECK(p.is_cuda() && o.is_cuda() && p.scalar_type() == torch::kFloat32, "o/p must be float32 CUDA");
    const int64_t N = p.size(0);
    const int B = (int)c_base.size(0);
    auto out = torch::empty({N}, p.options().dtype(torch::kBool));
    if (N == 0 || B == 0) {
        out.zero_();
        return out;
    }
    const double* ta_ptr = nullptr;
    torch::Tensor ta_c;
    if (has_t_tensor) {
        ta_c = t_abs.to(torch::kFloat64).contiguous();
        ta_ptr = ta_c.data_ptr<double>();
    }
    const int threads = 256;
    const int64_t blocks = (N + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    boxes_behind_mover_k<<<(unsigned int)blocks, threads, 0, stream>>>(
        o.contiguous().data_ptr<float>(),
        p.contiguous().data_ptr<float>(),
        c_base.contiguous().data_ptr<float>(),
        v.contiguous().data_ptr<float>(),
        R.contiguous().data_ptr<float>(),
        half_pad.contiguous().data_ptr<float>(),
        ta_ptr,
        out.data_ptr<bool>(),
        N,
        B,
        t_ref,
        (float)range_margin,
        has_t_tensor);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

__global__ void boxes_label_zones_k(
    const float* __restrict__ p,
    const float* __restrict__ cen_xy,
    const float* __restrict__ rad_xy,
    const float* __restrict__ c_base,
    const float* __restrict__ v,
    const float* __restrict__ R,
    const float* __restrict__ half,
    const double* __restrict__ t_abs,
    const float* __restrict__ sh_t,
    const float* __restrict__ so_t,
    int64_t* __restrict__ body_out,
    bool* __restrict__ sh_out,
    bool* __restrict__ so_out,
    int64_t N,
    int B,
    double t_ref,
    float dt_scalar,
    float body_margin,
    float sh_s,
    float so_s,
    bool has_t_tensor,
    bool need_sh,
    bool has_sh_tensor,
    bool need_so,
    bool has_so_tensor) {
    __shared__ float s_cen[BOX_TILE * 2];
    __shared__ float s_rad[BOX_TILE];

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid_pt = (idx < N);
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    if (valid_pt) {
        const float* pt = p + idx * 3;
        px = pt[0];
        py = pt[1];
        pz = pt[2];
    }

    float d0 = 1e30f, d1 = 1e30f, d2 = 1e30f;
    int b0 = -1, b1 = -1, b2 = -1;

    for (int base = 0; base < B; base += BOX_TILE) {
        const int count = (B - base) < BOX_TILE ? (B - base) : BOX_TILE;
        for (int t = threadIdx.x; t < count; t += blockDim.x) {
            const int b = base + t;
            s_cen[t * 2 + 0] = cen_xy[b * 2 + 0];
            s_cen[t * 2 + 1] = cen_xy[b * 2 + 1];
            s_rad[t] = rad_xy[b];
        }
        __syncthreads();
        if (valid_pt) {
            for (int i = 0; i < count; ++i) {
                const float dx = px - s_cen[i * 2 + 0];
                const float dy = py - s_cen[i * 2 + 1];
                const float d = sqrtf(dx * dx + dy * dy) - s_rad[i];
                if (d < d0) {
                    d2 = d1; b2 = b1;
                    d1 = d0; b1 = b0;
                    d0 = d; b0 = base + i;
                } else if (d < d1) {
                    d2 = d1; b2 = b1;
                    d1 = d; b1 = base + i;
                } else if (d < d2) {
                    d2 = d; b2 = base + i;
                }
            }
        }
        __syncthreads();
    }

    if (!valid_pt) {
        return;
    }

    const float dt = has_t_tensor ? (float)(t_abs[idx] - t_ref) : dt_scalar;
    const float sh_m = has_sh_tensor ? sh_t[idx] : sh_s;
    const float so_m = has_so_tensor ? so_t[idx] : so_s;

    int64_t bidx = -1;
    bool shm = false;
    bool som = false;
    const int cands[3] = {b0, b1, b2};
    for (int k = 0; k < 3; ++k) {
        const int b = cands[k];
        if (b < 0) {
            break;
        }
        const float dx = px - (c_base[b * 3 + 0] + v[b * 3 + 0] * dt);
        const float dy = py - (c_base[b * 3 + 1] + v[b * 3 + 1] * dt);
        const float dz = pz - (c_base[b * 3 + 2] + v[b * 3 + 2] * dt);
        const float* rb = R + b * 9;
        const float lx = dx * rb[0] + dy * rb[3] + dz * rb[6];
        const float ly = dx * rb[1] + dy * rb[4] + dz * rb[7];
        const float lz = dx * rb[2] + dy * rb[5] + dz * rb[8];
        const float hx = half[b * 3 + 0];
        const float hy = half[b * 3 + 1];
        const float hz = half[b * 3 + 2];
        const float ax = fabsf(lx);
        const float ay = fabsf(ly);
        if (lz < hz + 0.25f) {
            if (bidx < 0 && ax < hx + body_margin && ay < hy + body_margin && lz > -hz + 0.12f) {
                bidx = (int64_t)b;
            }
            if (lz > -hz - 0.3f) {
                if (need_sh && ax < hx + sh_m && ay < hy + sh_m) {
                    shm = true;
                }
                if (need_so && ax < hx + so_m && ay < hy + so_m) {
                    som = true;
                }
            }
        }
    }
    body_out[idx] = bidx;
    if (need_sh) {
        sh_out[idx] = shm;
    }
    if (need_so) {
        so_out[idx] = som;
    }
}

__global__ void carve_free_space_k(
    const float* __restrict__ xyz,
    const float* __restrict__ T_cw,
    const float* __restrict__ K,
    const float* __restrict__ D,
    const float* __restrict__ lvl_size,
    const float* __restrict__ n_ghost_in,
    float* __restrict__ n_ghost_out,
    int* __restrict__ any_bad,
    int64_t N,
    int C,
    int GH,
    int GW,
    float rig0,
    float rig1,
    float rig2,
    float max_dist,
    float confirm,
    float ratio,
    bool has_size) {
    __shared__ float s_T[32 * 16];
    __shared__ float s_K[32 * 9];
    for (int t = threadIdx.x; t < C * 16; t += blockDim.x) {
        s_T[t] = T_cw[t];
    }
    for (int t = threadIdx.x; t < C * 9; t += blockDim.x) {
        s_K[t] = K[t];
    }
    __syncthreads();

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }
    const float ng0 = n_ghost_in[idx];
    const float* p = xyz + idx * 3;
    const float px = p[0], py = p[1], pz = p[2];
    const float dx = px - rig0, dy = py - rig1, dz = pz - rig2;
    const float r = sqrtf(dx * dx + dy * dy + dz * dz);
    if (!(r < max_dist + 6.0f)) {
        n_ghost_out[idx] = ng0;
        if (ng0 >= confirm) {
            *any_bad = 1;
        }
        return;
    }

    bool ghost = false;
    bool agree = false;
    bool coarse_ghost = false;
    const float sz = has_size ? lvl_size[idx] : 0.0f;
    const int64_t hw = (int64_t)GH * (int64_t)GW;

    for (int c = 0; c < C; ++c) {
        const float* Tc = s_T + c * 16;
        const float* Kc = s_K + c * 9;
        const float qx = px * Tc[0] + py * Tc[1] + pz * Tc[2] + Tc[3];
        const float qy = px * Tc[4] + py * Tc[5] + pz * Tc[6] + Tc[7];
        const float qz = px * Tc[8] + py * Tc[9] + pz * Tc[10] + Tc[11];
        if (!(qz > 1.0f && qz < max_dist)) {
            continue;
        }
        const float fx = Kc[0], cx = Kc[2], fy = Kc[4], cy = Kc[5];
        const int u = (int)floorf(fx * qx / qz + cx);  // qx/qz may be negative; wait: (int) casts truncate toward zero like .long()!
        const int v = (int)floorf(fy * qy / qz + cy);
        // Check exact .long() truncation semantics:
        const int u_l = (int)(fx * qx / qz + cx);
        const int v_l = (int)(fy * qy / qz + cy);
        (void)u; (void)v;
        if (u_l < 0 || u_l >= GW || v_l < 0 || v_l >= GH) {
            continue;
        }
        const float d_obs = D[(int64_t)c * hw + (int64_t)v_l * GW + u_l];
        if (!(d_obs > 0.0f)) {
            continue;
        }
        if (qz < d_obs * ratio - 0.25f) {
            ghost = true;
        }
        if (fabsf(qz - d_obs) < 0.08f * d_obs + 0.1f) {
            agree = true;
        }
        if (has_size && sz > 3.0f * qz / fx && qz < d_obs - (0.03f * d_obs + 0.10f)) {
            coarse_ghost = true;
        }
    }
    if (has_size) {
        agree = agree && !coarse_ghost;
        ghost = ghost || coarse_ghost;
    }
    const float ng_new = (ghost && !agree) ? (ng0 + 1.0f) : (agree ? 0.0f : ng0);
    n_ghost_out[idx] = ng_new;
    if (ng_new >= confirm) {
        *any_bad = 1;
    }
}

__global__ void sky_vote_k(
    const float* __restrict__ xyz,
    const float* __restrict__ T_cw,
    const float* __restrict__ K,
    const float* __restrict__ D,
    const bool* __restrict__ SKY,
    const float* __restrict__ n_look_in,
    const float* __restrict__ n_skyv_in,
    float* __restrict__ n_look_out,
    float* __restrict__ n_skyv_out,
    int* __restrict__ any_bad,
    int64_t N,
    int C,
    int GH,
    int GW,
    float rig0,
    float rig1,
    float rig2,
    float max_dist,
    float min_looks,
    float frac) {
    __shared__ float s_T[32 * 16];
    __shared__ float s_K[32 * 9];
    for (int t = threadIdx.x; t < C * 16; t += blockDim.x) {
        s_T[t] = T_cw[t];
    }
    for (int t = threadIdx.x; t < C * 9; t += blockDim.x) {
        s_K[t] = K[t];
    }
    __syncthreads();

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }
    const float nl0 = n_look_in[idx];
    const float ns0 = n_skyv_in[idx];
    const float* p = xyz + idx * 3;
    const float px = p[0], py = p[1], pz = p[2];
    const float dx = px - rig0, dy = py - rig1, dz = pz - rig2;
    const float r = sqrtf(dx * dx + dy * dy + dz * dz);
    if (!(r < max_dist + 6.0f)) {
        n_look_out[idx] = nl0;
        n_skyv_out[idx] = ns0;
        if (nl0 >= min_looks && ns0 >= frac * nl0) {
            *any_bad = 1;
        }
        return;
    }

    bool look = false;
    bool sky = false;
    bool solid = false;
    const int64_t hw = (int64_t)GH * (int64_t)GW;

    for (int c = 0; c < C; ++c) {
        const float* Tc = s_T + c * 16;
        const float* Kc = s_K + c * 9;
        const float qx = px * Tc[0] + py * Tc[1] + pz * Tc[2] + Tc[3];
        const float qy = px * Tc[4] + py * Tc[5] + pz * Tc[6] + Tc[7];
        const float qz = px * Tc[8] + py * Tc[9] + pz * Tc[10] + Tc[11];
        if (!(qz > 1.0f && qz < max_dist)) {
            continue;
        }
        const int u = (int)(Kc[0] * qx / qz + Kc[2]);
        const int v = (int)(Kc[4] * qy / qz + Kc[5]);
        if (u < 2 || u >= GW - 2 || v < 2 || v >= GH - 2) {
            continue;
        }
        const int64_t pix = (int64_t)c * hw + (int64_t)v * GW + u;
        look = true;
        if (SKY[pix]) {
            sky = true;
        } else {
            const float d_obs = D[pix];
            if (d_obs > 0.0f && d_obs < qz * 1.15f + 0.5f) {
                solid = true;
            }
        }
    }
    const float nl = nl0 + (look ? 1.0f : 0.0f);
    const float ns = ns0 + ((sky && !solid) ? 1.0f : 0.0f);
    n_look_out[idx] = nl;
    n_skyv_out[idx] = ns;
    if (nl >= min_looks && ns >= frac * nl) {
        *any_bad = 1;
    }
}

std::vector<torch::Tensor> boxes_label_zones_cuda(
    torch::Tensor p,
    torch::Tensor cen_xy,
    torch::Tensor rad_xy,
    torch::Tensor c_base,
    torch::Tensor v,
    torch::Tensor R,
    torch::Tensor half,
    torch::Tensor t_abs,
    double t_ref,
    double dt_scalar,
    double body_margin,
    torch::Tensor sh_t,
    double sh_s,
    torch::Tensor so_t,
    double so_s,
    bool has_t_tensor,
    bool need_sh,
    bool has_sh_tensor,
    bool need_so,
    bool has_so_tensor) {
    TORCH_CHECK(p.is_cuda() && p.scalar_type() == torch::kFloat32, "p must be float32 CUDA");
    const int64_t N = p.size(0);
    const int B = (int)c_base.size(0);
    auto body_out = torch::full({N}, -1, p.options().dtype(torch::kInt64));
    auto sh_out = need_sh ? torch::zeros({N}, p.options().dtype(torch::kBool)) : torch::empty({0}, p.options().dtype(torch::kBool));
    auto so_out = need_so ? torch::zeros({N}, p.options().dtype(torch::kBool)) : torch::empty({0}, p.options().dtype(torch::kBool));
    if (N == 0 || B == 0) {
        return {body_out, sh_out, so_out};
    }
    torch::Tensor ta_c, sh_c, so_c;
    const double* ta_ptr = nullptr;
    const float* sh_ptr = nullptr;
    const float* so_ptr = nullptr;
    if (has_t_tensor) {
        ta_c = t_abs.to(torch::kFloat64).contiguous();
        ta_ptr = ta_c.data_ptr<double>();
    }
    if (has_sh_tensor) {
        sh_c = sh_t.to(torch::kFloat32).contiguous();
        sh_ptr = sh_c.data_ptr<float>();
    }
    if (has_so_tensor) {
        so_c = so_t.to(torch::kFloat32).contiguous();
        so_ptr = so_c.data_ptr<float>();
    }
    const int threads = 256;
    const int64_t blocks = (N + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    boxes_label_zones_k<<<(unsigned int)blocks, threads, 0, stream>>>(
        p.contiguous().data_ptr<float>(),
        cen_xy.contiguous().data_ptr<float>(),
        rad_xy.contiguous().data_ptr<float>(),
        c_base.contiguous().data_ptr<float>(),
        v.contiguous().data_ptr<float>(),
        R.contiguous().data_ptr<float>(),
        half.contiguous().data_ptr<float>(),
        ta_ptr,
        sh_ptr,
        so_ptr,
        body_out.data_ptr<int64_t>(),
        need_sh ? sh_out.data_ptr<bool>() : nullptr,
        need_so ? so_out.data_ptr<bool>() : nullptr,
        N,
        B,
        t_ref,
        (float)dt_scalar,
        (float)body_margin,
        (float)sh_s,
        (float)so_s,
        has_t_tensor,
        need_sh,
        has_sh_tensor,
        need_so,
        has_so_tensor);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {body_out, sh_out, so_out};
}

std::vector<torch::Tensor> carve_free_space_cuda(
    torch::Tensor xyz,
    double rig0,
    double rig1,
    double rig2,
    torch::Tensor T_cw,
    torch::Tensor K,
    torch::Tensor D,
    torch::Tensor lvl_size,
    torch::Tensor n_ghost,
    double max_dist,
    double confirm,
    double ratio,
    bool has_size) {
    TORCH_CHECK(xyz.is_cuda() && xyz.scalar_type() == torch::kFloat32, "xyz must be float32 CUDA");
    const int64_t N = xyz.size(0);
    const int C = (int)D.size(0);
    const int GH = (int)D.size(1);
    const int GW = (int)D.size(2);
    TORCH_CHECK(C <= 32, "carve_free_space_cuda supports C <= 32 cameras");
    auto out_ng = torch::empty_like(n_ghost);
    auto any_bad = torch::zeros({1}, xyz.options().dtype(torch::kInt32));
    if (N == 0 || C == 0) {
        return {out_ng, any_bad};
    }
    torch::Tensor sz_c;
    const float* sz_ptr = nullptr;
    if (has_size) {
        sz_c = lvl_size.to(torch::kFloat32).contiguous();
        sz_ptr = sz_c.data_ptr<float>();
    }
    const int threads = 256;
    const int64_t blocks = (N + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    carve_free_space_k<<<(unsigned int)blocks, threads, 0, stream>>>(
        xyz.contiguous().data_ptr<float>(),
        T_cw.to(torch::kFloat32).contiguous().data_ptr<float>(),
        K.to(torch::kFloat32).contiguous().data_ptr<float>(),
        D.to(torch::kFloat32).contiguous().data_ptr<float>(),
        sz_ptr,
        n_ghost.to(torch::kFloat32).contiguous().data_ptr<float>(),
        out_ng.data_ptr<float>(),
        any_bad.data_ptr<int>(),
        N,
        C,
        GH,
        GW,
        (float)rig0,
        (float)rig1,
        (float)rig2,
        (float)max_dist,
        (float)confirm,
        (float)ratio,
        has_size);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_ng, any_bad};
}

std::vector<torch::Tensor> sky_vote_cuda(
    torch::Tensor xyz,
    double rig0,
    double rig1,
    double rig2,
    torch::Tensor T_cw,
    torch::Tensor K,
    torch::Tensor D,
    torch::Tensor SKY,
    torch::Tensor n_look,
    torch::Tensor n_skyv,
    double max_dist,
    double min_looks,
    double frac) {
    TORCH_CHECK(xyz.is_cuda() && xyz.scalar_type() == torch::kFloat32, "xyz must be float32 CUDA");
    const int64_t N = xyz.size(0);
    const int C = (int)D.size(0);
    const int GH = (int)D.size(1);
    const int GW = (int)D.size(2);
    TORCH_CHECK(C <= 32, "sky_vote_cuda supports C <= 32 cameras");
    auto out_look = torch::empty_like(n_look);
    auto out_skyv = torch::empty_like(n_skyv);
    auto any_bad = torch::zeros({1}, xyz.options().dtype(torch::kInt32));
    if (N == 0 || C == 0) {
        return {out_look, out_skyv, any_bad};
    }
    const int threads = 256;
    const int64_t blocks = (N + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    sky_vote_k<<<(unsigned int)blocks, threads, 0, stream>>>(
        xyz.contiguous().data_ptr<float>(),
        T_cw.to(torch::kFloat32).contiguous().data_ptr<float>(),
        K.to(torch::kFloat32).contiguous().data_ptr<float>(),
        D.to(torch::kFloat32).contiguous().data_ptr<float>(),
        SKY.to(torch::kBool).contiguous().data_ptr<bool>(),
        n_look.to(torch::kFloat32).contiguous().data_ptr<float>(),
        n_skyv.to(torch::kFloat32).contiguous().data_ptr<float>(),
        out_look.data_ptr<float>(),
        out_skyv.data_ptr<float>(),
        any_bad.data_ptr<int>(),
        N,
        C,
        GH,
        GW,
        (float)rig0,
        (float)rig1,
        (float)rig2,
        (float)max_dist,
        (float)min_looks,
        (float)frac);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_look, out_skyv, any_bad};
}

__global__ void contact_shadows_k(
    const float* __restrict__ depth,
    const float* __restrict__ ray,
    const float* __restrict__ T_wc,
    const float* __restrict__ c_b,
    const float* __restrict__ R_b,
    const float* __restrict__ h_b,
    const float* __restrict__ aabb_half,
    float* __restrict__ out,
    int64_t N,
    int B,
    float ground_z,
    float strength,
    float inv_soft2) {
    __shared__ float s_T[12];
    __shared__ float s_c[BOX_TILE * 3];
    __shared__ float s_R[BOX_TILE * 9];
    __shared__ float s_h[BOX_TILE * 3];
    __shared__ float s_ab[BOX_TILE * 3];
    if (threadIdx.x < 12) {
        s_T[threadIdx.x] = T_wc[threadIdx.x];
    }
    __syncthreads();

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (idx < N);
    float px = 0.0f, py = 0.0f, pz = 0.0f;
    if (active) {
        const float* r = ray + idx * 3;
        const float rx = r[0], ry = r[1], rz = r[2];
        const float rwx = rx * s_T[0] + ry * s_T[1] + rz * s_T[2];
        const float rwy = rx * s_T[4] + ry * s_T[5] + rz * s_T[6];
        const float rwz = rx * s_T[8] + ry * s_T[9] + rz * s_T[10];
        const float ox = s_T[3], oy = s_T[7], oz = s_T[11];
        const float di = depth[idx];
        const float tg = (ground_z - oz) / fminf(rwz, -1e-4f);
        const float d = isfinite(di) ? di : ((rwz < 0.0f) ? tg : 1e9f);
        px = ox + rwx * d;
        py = oy + rwy * d;
        pz = oz + rwz * d;
        if (!(fabsf(pz - ground_z) < 1.0f)) {
            active = false;
        }
    }

    float occ = 0.0f;
    for (int base = 0; base < B; base += BOX_TILE) {
        const int count = (B - base) < BOX_TILE ? (B - base) : BOX_TILE;
        for (int t = threadIdx.x; t < count * 3; t += blockDim.x) {
            const int bk = base * 3 + t;
            s_c[t] = c_b[bk];
            s_h[t] = h_b[bk];
            s_ab[t] = aabb_half[bk];
        }
        for (int t = threadIdx.x; t < count * 9; t += blockDim.x) {
            s_R[t] = R_b[base * 9 + t];
        }
        __syncthreads();

        if (active) {
            for (int i = 0; i < count; ++i) {
                const float* cb = s_c + i * 3;
                const float* ab = s_ab + i * 3;
                const float dx_w = px - cb[0];
                const float dy_w = py - cb[1];
                const float dz_w = pz - cb[2];
                if (fabsf(dx_w) > ab[0] || fabsf(dy_w) > ab[1] || fabsf(dz_w) > ab[2]) {
                    continue;
                }
                const float* rb = s_R + i * 9;
                const float lx = dx_w * rb[0] + dy_w * rb[3] + dz_w * rb[6];
                const float ly = dx_w * rb[1] + dy_w * rb[4] + dz_w * rb[7];
                const float lz = dx_w * rb[2] + dy_w * rb[5] + dz_w * rb[8];
                const float* hb = s_h + i * 3;
                const float hx = hb[0], hy = hb[1], hz = hb[2];
                if (fabsf(lz + hz) >= 0.3f) {
                    continue;
                }
                const float dx = fmaxf(fabsf(lx) - hx * 0.95f, 0.0f);
                const float dy = fmaxf(fabsf(ly) - hy * 0.90f, 0.0f);
                const float rx_in = lx / (hx + 0.3f);
                const float ry_in = ly / (hy + 0.2f);
                const float inner = expf(-(rx_in * rx_in + ry_in * ry_in));
                const float s = expf((dx * dx + dy * dy) * inv_soft2) * (0.6f + 0.4f * inner);
                if (s > occ) {
                    occ = s;
                }
            }
        }
        __syncthreads();
    }
    if (idx < N) {
        out[idx] = 1.0f - strength * occ;
    }
}

torch::Tensor contact_shadows_cuda(
    torch::Tensor depth,
    torch::Tensor ray,
    torch::Tensor T_wc,
    torch::Tensor c_b,
    torch::Tensor R_b,
    torch::Tensor h_b,
    torch::Tensor aabb_half,
    double ground_z,
    double strength,
    double soft_m) {
    TORCH_CHECK(depth.is_cuda() && ray.is_cuda(), "depth and ray must be CUDA");
    const int64_t H = depth.size(0);
    const int64_t W = depth.size(1);
    const int64_t N = H * W;
    const int B = (int)c_b.size(0);
    auto out = torch::ones({H, W}, depth.options().dtype(torch::kFloat32));
    if (N == 0 || B == 0) {
        return out;
    }
    const int threads = 256;
    const int64_t blocks = (N + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    contact_shadows_k<<<(unsigned int)blocks, threads, 0, stream>>>(
        depth.to(torch::kFloat32).contiguous().data_ptr<float>(),
        ray.to(torch::kFloat32).contiguous().data_ptr<float>(),
        T_wc.to(torch::kFloat32).contiguous().data_ptr<float>(),
        c_b.to(torch::kFloat32).contiguous().data_ptr<float>(),
        R_b.to(torch::kFloat32).contiguous().data_ptr<float>(),
        h_b.to(torch::kFloat32).contiguous().data_ptr<float>(),
        aabb_half.to(torch::kFloat32).contiguous().data_ptr<float>(),
        out.data_ptr<float>(),
        N,
        B,
        (float)ground_z,
        (float)strength,
        (float)(-1.0 / (soft_m * soft_m)));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

__global__ void densify_interp_pass_k(
    float* __restrict__ D,
    const float* __restrict__ rz,
    const float* __restrict__ ch,
    int C,
    int GH,
    int GW,
    int dim,
    int max_gap,
    int mode) {
    const int orth = (dim == 1) ? GW : GH;
    const int L = (dim == 1) ? GH : GW;
    const int stride = (dim == 1) ? GW : 1;
    const int total_lines = C * orth;
    const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_lines) {
        return;
    }
    const int c = tid / orth;
    const int o_idx = tid % orth;
    const int64_t base = (dim == 1)
        ? ((int64_t)c * GH * GW + o_idx)
        : (((int64_t)c * GH + o_idx) * GW);
    const float BIG_F = 1e6f;
    const float ch_c = ch[c];
    int prev_i = -1;
    float prev_d = 0.0f;
    float prev_rz = 0.0f;

    for (int k = 0; k < L; ++k) {
        const int64_t off_k = base + (int64_t)k * stride;
        const float d = D[off_k];
        if (d < BIG_F) {
            const float rz_k = (mode != 2) ? rz[off_k] : 0.0f;
            const int gap = k - prev_i;
            if (prev_i >= 0 && gap > 1 && gap <= max_gap) {
                const float mx = fmaxf(prev_d, d);
                const float mn = fminf(prev_d, d);
                const float ratio = mx / mn;
                bool ok = false;
                if (mode == 2) {
                    ok = (ratio < 1.12f);
                } else if (mode == 0) {
                    const bool g0 = fabsf(ch_c + prev_d * prev_rz) < 0.35f;
                    const bool g1 = fabsf(ch_c + d * rz_k) < 0.35f;
                    ok = (ratio < 1.12f) || ((g0 && g1) && (ratio < 1.6f));
                } else {
                    const bool g0 = fabsf(ch_c + prev_d * prev_rz) < 0.30f;
                    const bool g1 = fabsf(ch_c + d * rz_k) < 0.30f;
                    ok = (g0 && g1) && (ratio < 2.5f);
                }
                if (ok) {
                    const float inv0 = 1.0f / prev_d;
                    const float inv1 = 1.0f / d;
                    const float inv_span = 1.0f / (float)gap;
                    for (int j = prev_i + 1; j < k; ++j) {
                        const float a = (float)(j - prev_i) * inv_span;
                        const float inv = (1.0f - a) * inv0 + a * inv1;
                        D[base + (int64_t)j * stride] = 1.0f / fmaxf(inv, 1e-6f);
                    }
                }
            }
            prev_i = k;
            prev_d = d;
            prev_rz = rz_k;
        }
    }
}

torch::Tensor densify_interp4_cuda(
    torch::Tensor D_in,
    torch::Tensor rz,
    torch::Tensor cam_h,
    int64_t gap_v,
    int64_t gap_h,
    int64_t gap_v2) {
    TORCH_CHECK(D_in.is_cuda() && rz.is_cuda() && cam_h.is_cuda(), "densify inputs must be CUDA");
    const int C = (int)D_in.size(0);
    const int GH = (int)D_in.size(1);
    const int GW = (int)D_in.size(2);
    auto D_out = D_in.to(torch::kFloat32).contiguous().clone();
    if (C == 0 || GH == 0 || GW == 0) {
        return D_out;
    }
    auto rz_c = rz.to(torch::kFloat32).contiguous();
    auto ch_c = cam_h.to(torch::kFloat32).contiguous();
    float* dp = D_out.data_ptr<float>();
    const float* rzp = rz_c.data_ptr<float>();
    const float* chp = ch_c.data_ptr<float>();
    auto stream = at::cuda::getCurrentCUDAStream();
    const int threads = 256;
    const int lines_v = C * GW;
    const int blocks_v = (lines_v + threads - 1) / threads;
    const int lines_h = C * GH;
    const int blocks_h = (lines_h + threads - 1) / threads;
    // 1. gate_v along dim=1
    densify_interp_pass_k<<<blocks_v, threads, 0, stream>>>(dp, rzp, chp, C, GH, GW, 1, (int)gap_v, 0);
    // 2. gate_ground along dim=1
    densify_interp_pass_k<<<blocks_v, threads, 0, stream>>>(dp, rzp, chp, C, GH, GW, 1, (int)(gap_v * 3), 1);
    // 3. gate_h along dim=2
    densify_interp_pass_k<<<blocks_h, threads, 0, stream>>>(dp, rzp, chp, C, GH, GW, 2, (int)gap_h, 2);
    // 4. gate_h along dim=1
    densify_interp_pass_k<<<blocks_v, threads, 0, stream>>>(dp, rzp, chp, C, GH, GW, 1, (int)gap_v2, 2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return D_out;
}

__global__ void completion_lookup_k(
    const int64_t* __restrict__ ks,
    int64_t M,
    const float* __restrict__ pts3,
    const int64_t* __restrict__ bi_ids,
    const float* __restrict__ c_sum,
    const float* __restrict__ c_cnt,
    bool* __restrict__ out_seen,
    float* __restrict__ out_rgb,
    int64_t P,
    float inv_cell,
    bool need_local) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    const int64_t b = bi_ids[i];
    const float px = pts3[i * 3 + 0];
    const float py = pts3[i * 3 + 1];
    const float pz = pts3[i * 3 + 2];

    int64_t ix = (int64_t)floorf(px * inv_cell) + 512;
    int64_t iy = (int64_t)floorf(py * inv_cell) + 512;
    int64_t iz = (int64_t)floorf(pz * inv_cell) + 512;
    ix = ix < 1 ? 1 : (ix > 1022 ? 1022 : ix);
    iy = iy < 1 ? 1 : (iy > 1022 ? 1022 : iy);
    iz = iz < 1 ? 1 : (iz > 1022 ? 1022 : iz);

    const int64_t base_k = (b << 48) | (ix << 32) | (iy << 16) | iz;
    bool hit_any = false;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, lcnt = 0.0f;

    for (int64_t dx = -1; dx <= 1; ++dx) {
        for (int64_t dy = -1; dy <= 1; ++dy) {
            for (int64_t dz = -1; dz <= 1; ++dz) {
                const int64_t target = base_k + ((dx << 32) + (dy << 16) + dz);
                int64_t lo = 0, hi = M;
                while (lo < hi) {
                    const int64_t mid = lo + ((hi - lo) >> 1);
                    if (ks[mid] < target) lo = mid + 1;
                    else hi = mid;
                }
                if (lo < M && ks[lo] == target) {
                    hit_any = true;
                    if (!need_local) {
                        out_seen[i] = true;
                        return;
                    }
                    r0 += c_sum[lo * 3 + 0];
                    r1 += c_sum[lo * 3 + 1];
                    r2 += c_sum[lo * 3 + 2];
                    lcnt += c_cnt[lo];
                }
            }
        }
    }
    out_seen[i] = hit_any;
    if (need_local && hit_any) {
        const float denom = lcnt > 1.0f ? lcnt : 1.0f;
        out_rgb[i * 3 + 0] = r0 / denom;
        out_rgb[i * 3 + 1] = r1 / denom;
        out_rgb[i * 3 + 2] = r2 / denom;
    }
}

std::vector<torch::Tensor> completion_lookup_cuda(
    torch::Tensor ks_all,
    torch::Tensor pts3,
    torch::Tensor bi_ids,
    torch::Tensor c_sum,
    torch::Tensor c_cnt,
    double cell,
    bool need_local) {
    TORCH_CHECK(ks_all.is_cuda() && pts3.is_cuda() && bi_ids.is_cuda(), "completion inputs must be CUDA");
    const int64_t M = ks_all.numel();
    const int64_t P = pts3.size(0);
    auto out_seen = torch::zeros({P}, torch::TensorOptions().dtype(torch::kBool).device(pts3.device()));
    auto out_rgb = torch::zeros({need_local ? P : 0, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(pts3.device()));
    if (M == 0 || P == 0) {
        return {out_seen, out_rgb};
    }
    auto ks_c = ks_all.contiguous();
    auto pts_c = pts3.to(torch::kFloat32).contiguous();
    auto bi_c = bi_ids.to(torch::kInt64).contiguous();
    const float* csp = nullptr;
    const float* ccp = nullptr;
    torch::Tensor cs_c, cc_c;
    if (need_local) {
        cs_c = c_sum.to(torch::kFloat32).contiguous();
        cc_c = c_cnt.to(torch::kFloat32).contiguous();
        csp = cs_c.data_ptr<float>();
        ccp = cc_c.data_ptr<float>();
    }
    const int threads = 256;
    const int blocks = (int)((P + threads - 1) / threads);
    completion_lookup_k<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ks_c.data_ptr<int64_t>(),
        M,
        pts_c.data_ptr<float>(),
        bi_c.data_ptr<int64_t>(),
        csp,
        ccp,
        out_seen.data_ptr<bool>(),
        need_local ? out_rgb.data_ptr<float>() : nullptr,
        P,
        (float)(1.0 / cell),
        need_local);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_seen, out_rgb};
}

__device__ __forceinline__ uint64_t splitmix64_d(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void chunk_segment_sigs_k(
    const float* __restrict__ pts,
    const uint8_t* __restrict__ rgb,
    const uint16_t* __restrict__ rad_u16,
    const int64_t* __restrict__ starts,
    const int64_t* __restrict__ counts,
    int64_t* __restrict__ out_sigs,
    int K) {
    __shared__ uint64_t sh_xor[256];
    __shared__ uint64_t sh_sum[256];
    const int k = blockIdx.x;
    if (k >= K) return;
    const int64_t s0 = starts[k];
    const int64_t cnt = counts[k];
    uint64_t lx = 0ULL, ls = 0ULL;
    for (int64_t j = threadIdx.x; j < cnt; j += blockDim.x) {
        const int64_t idx = s0 + j;
        const uint32_t ux = __float_as_uint(pts[idx * 3 + 0]);
        const uint32_t uy = __float_as_uint(pts[idx * 3 + 1]);
        const uint32_t uz = __float_as_uint(pts[idx * 3 + 2]);
        const uint64_t uc = ((uint64_t)rgb[idx * 3 + 0]) | (((uint64_t)rgb[idx * 3 + 1]) << 8) | (((uint64_t)rgb[idx * 3 + 2]) << 16) | (((uint64_t)rad_u16[idx]) << 24);
        const uint64_t p0 = ((uint64_t)ux << 32) | (uint64_t)uy;
        const uint64_t p1 = ((uint64_t)uz << 40) ^ uc ^ (uint64_t)j;
        const uint64_t m0 = splitmix64_d(p0 ^ splitmix64_d(p1));
        const uint64_t m1 = splitmix64_d(p1 + 0x9e3779b97f4a7c15ULL);
        lx ^= m0;
        ls += m1;
    }
    sh_xor[threadIdx.x] = lx;
    sh_sum[threadIdx.x] = ls;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sh_xor[threadIdx.x] ^= sh_xor[threadIdx.x + stride];
            sh_sum[threadIdx.x] += sh_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_sigs[k * 2 + 0] = (int64_t)sh_xor[0];
        out_sigs[k * 2 + 1] = (int64_t)sh_sum[0];
    }
}

torch::Tensor chunk_segment_sigs_cuda(
    torch::Tensor pts,
    torch::Tensor rgb,
    torch::Tensor rad,
    torch::Tensor seg_starts,
    torch::Tensor seg_counts) {
    TORCH_CHECK(pts.is_cuda() && rgb.is_cuda() && rad.is_cuda(), "chunk_segment_sigs inputs must be CUDA");
    const int K = (int)seg_starts.numel();
    auto out = torch::zeros({K, 2}, torch::TensorOptions().dtype(torch::kInt64).device(pts.device()));
    if (K == 0) return out;
    auto pts_c = pts.to(torch::kFloat32).contiguous();
    auto rgb_c = rgb.to(torch::kUInt8).contiguous();
    auto rad_c = rad.to(torch::kFloat16).contiguous();
    auto st_c = seg_starts.to(torch::kInt64).contiguous();
    auto cn_c = seg_counts.to(torch::kInt64).contiguous();
    chunk_segment_sigs_k<<<K, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        pts_c.data_ptr<float>(),
        rgb_c.data_ptr<uint8_t>(),
        reinterpret_cast<const uint16_t*>(rad_c.data_ptr<at::Half>()),
        st_c.data_ptr<int64_t>(),
        cn_c.data_ptr<int64_t>(),
        out.data_ptr<int64_t>(),
        K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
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
            from reality_view.native.cuda_kernels import lib as _load_base_cuda

            _load_base_cuda()
            from torch.utils.cpp_extension import load_inline

            _MOD = load_inline(
                name="rv_cuda_boxes_ops_v6",
                cpp_sources=[_CPP_SRC],
                cuda_sources=[_CUDA_SRC],
                functions=[
                    "boxes_carve_mask_cuda",
                    "boxes_aabb_mask_cuda",
                    "boxes_behind_mover_cuda",
                    "boxes_label_zones_cuda",
                    "carve_free_space_cuda",
                    "sky_vote_cuda",
                    "contact_shadows_cuda",
                    "densify_interp4_cuda",
                    "completion_lookup_cuda",
                    "chunk_segment_sigs_cuda",
                ],
                extra_cflags=(["/O2", "/Zc:preprocessor"] if os.name == "nt" else ["-O3"]),
                extra_cuda_cflags=(
                    ["-O3", "-Xcompiler", "/Zc:preprocessor"] if os.name == "nt" else ["-O3"]
                ),
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("boxes_carve_mask_cuda build failed (%s); using PyTorch fallback", exc)
            _FAILED = True
            _MOD = None
    return _MOD


def cuda_boxes_carve_mask(
    p: torch.Tensor,
    c: torch.Tensor,
    R: torch.Tensor,
    half: torch.Tensor,
    v: torch.Tensor,
    t_ref: float,
    t: float,
    t_seen: torch.Tensor | None,
    body_margin: float,
    shadow_margin: float,
    recent_s: float | None,
) -> torch.Tensor | None:
    """Fast CUDA OBB carve mask returning None if fallback is required."""
    if not p.is_cuda or p.dtype != torch.float32 or p.dim() != 2 or p.size(1) != 3:
        return None
    mod = _load()
    if mod is None:
        return None
    need_body = t_seen is not None and recent_s is not None
    dt = float(t - t_ref)
    c_adv = (c + v * dt).float()
    Rf = R.float()
    hf = half.float()
    # Tight world AABB half-extents of the expanded shadow/body OBB
    m_xy = max(float(body_margin), float(shadow_margin)) if need_body else float(shadow_margin)
    max_ext = torch.stack([hf[:, 0] + m_xy, hf[:, 1] + m_xy, hf[:, 2] + 0.35], dim=-1)
    aabb_half = (Rf.abs() * max_ext.unsqueeze(1)).sum(dim=-1) + 1e-4
    ts_in = t_seen if need_body else torch.empty(0, dtype=torch.float64, device=p.device)
    t_thresh = float(t - float(recent_s)) if need_body else 0.0
    return mod.boxes_carve_mask_cuda(
        p,
        c_adv,
        Rf,
        hf,
        aabb_half,
        ts_in,
        float(body_margin),
        float(shadow_margin),
        t_thresh,
        bool(need_body),
    )


def cuda_boxes_aabb_mask(
    p: torch.Tensor,
    c: torch.Tensor,
    R: torch.Tensor,
    half: torch.Tensor,
    pad: float = 1.5,
) -> torch.Tensor | None:
    """Fast CUDA AABB prefilter returning bool mask of points near any rotated box."""
    if not p.is_cuda or p.dtype != torch.float32 or p.dim() != 2 or p.size(1) != 3:
        return None
    mod = _load()
    if mod is None:
        return None
    if p.shape[0] == 0 or c.shape[0] == 0:
        return torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
    hf = half.float() + float(pad)
    aabb_half = (R.float().abs() * hf.unsqueeze(1)).sum(dim=-1) + 1e-4
    return mod.boxes_aabb_mask_cuda(p, c.float(), aabb_half)


def cuda_behind_mover(
    o: torch.Tensor,
    p: torch.Tensor,
    boxes,
    t_abs,
    margin: float = 0.2,
    range_margin: float = 0.0,
) -> torch.Tensor | None:
    """Fast CUDA ray-OBB segment intersection for _behind_mover_impl."""
    if not p.is_cuda or not o.is_cuda or p.dtype != torch.float32:
        return None
    mod = _load()
    if mod is None:
        return None
    has_t_tensor = torch.is_tensor(t_abs)
    ta = t_abs if has_t_tensor else torch.empty(0, dtype=torch.float64, device=p.device)
    t_ref_or_dt = float(boxes.t_ref) if has_t_tensor else float(t_abs - boxes.t_ref)
    half_pad = boxes.half.float() + float(margin)
    return mod.boxes_behind_mover_cuda(
        o.float(),
        p.float(),
        boxes.c.float(),
        boxes.v.float(),
        boxes.R.float(),
        half_pad,
        ta,
        t_ref_or_dt,
        float(margin),
        float(range_margin),
        bool(has_t_tensor),
    )


def cuda_boxes_label_zones(
    p: torch.Tensor,
    boxes,
    t,
    body_margin: float = 0.15,
    shadow_margin=None,
    soft_margin=None,
):
    """Fast CUDA equivalent of Boxes.label_zones returning (body_idx, sh_mask, so_mask) or None."""
    if not p.is_cuda or p.dtype != torch.float32 or p.dim() != 2 or p.size(1) != 3:
        return None
    mod = _load()
    if mod is None:
        return None
    has_t_tensor = torch.is_tensor(t)
    dt_mean = float((t - boxes.t_ref).mean()) if has_t_tensor else float(t - boxes.t_ref)
    cen_xy = (boxes.c[:, :2] + boxes.v[:, :2] * dt_mean).float()
    rad_xy = boxes.half[:, :2].float().norm(dim=1)
    need_sh = shadow_margin is not None
    need_so = soft_margin is not None
    has_sh_t = need_sh and torch.is_tensor(shadow_margin)
    has_so_t = need_so and torch.is_tensor(soft_margin)
    ta = t if has_t_tensor else torch.empty(0, dtype=torch.float64, device=p.device)
    sh_t = shadow_margin if has_sh_t else torch.empty(0, dtype=torch.float32, device=p.device)
    so_t = soft_margin if has_so_t else torch.empty(0, dtype=torch.float32, device=p.device)
    sh_s = 0.0 if (not need_sh or has_sh_t) else float(shadow_margin)
    so_s = 0.0 if (not need_so or has_so_t) else float(soft_margin)
    body_idx, sh_mask, so_mask = mod.boxes_label_zones_cuda(
        p,
        cen_xy,
        rad_xy,
        boxes.c.float(),
        boxes.v.float(),
        boxes.R.float(),
        boxes.half.float(),
        ta,
        float(boxes.t_ref),
        dt_mean,
        float(body_margin),
        sh_t,
        sh_s,
        so_t,
        so_s,
        bool(has_t_tensor),
        bool(need_sh),
        bool(has_sh_t),
        bool(need_so),
        bool(has_so_t),
    )
    return body_idx, (sh_mask if need_sh else None), (so_mask if need_so else None)


def cuda_carve_free_space(
    xyz: torch.Tensor,
    rig: torch.Tensor,
    T_cw: torch.Tensor,
    K: torch.Tensor,
    D: torch.Tensor,
    lvl_size: torch.Tensor | None,
    n_ghost: torch.Tensor,
    max_dist: float,
    confirm: float,
    ratio: float,
):
    """Fast CUDA implementation of StreamMap.carve_free_space evaluation."""
    if not xyz.is_cuda or xyz.dtype != torch.float32 or D.size(0) > 32:
        return None
    mod = _load()
    if mod is None:
        return None
    rig_cpu = rig.detach().cpu().tolist()
    has_size = lvl_size is not None
    sz = lvl_size if has_size else torch.empty(0, dtype=torch.float32, device=xyz.device)
    out_ng, any_bad = mod.carve_free_space_cuda(
        xyz,
        float(rig_cpu[0]),
        float(rig_cpu[1]),
        float(rig_cpu[2]),
        T_cw,
        K,
        D,
        sz,
        n_ghost,
        float(max_dist),
        float(confirm),
        float(ratio),
        bool(has_size),
    )
    return out_ng, bool(int(any_bad.item()))


def cuda_sky_vote(
    xyz: torch.Tensor,
    rig: torch.Tensor,
    T_cw: torch.Tensor,
    K: torch.Tensor,
    D: torch.Tensor,
    SKY: torch.Tensor,
    n_look: torch.Tensor,
    n_skyv: torch.Tensor,
    max_dist: float,
    min_looks: float,
    frac: float,
):
    """Fast CUDA implementation of StreamMap.sky_vote evaluation."""
    if not xyz.is_cuda or xyz.dtype != torch.float32 or D.size(0) > 32:
        return None
    mod = _load()
    if mod is None:
        return None
    rig_cpu = rig.detach().cpu().tolist()
    out_look, out_skyv, any_bad = mod.sky_vote_cuda(
        xyz,
        float(rig_cpu[0]),
        float(rig_cpu[1]),
        float(rig_cpu[2]),
        T_cw,
        K,
        D,
        SKY,
        n_look,
        n_skyv,
        float(max_dist),
        float(min_looks),
        float(frac),
    )
    return out_look, out_skyv, bool(int(any_bad.item()))


def cuda_contact_shadows(
    depth: torch.Tensor,
    ray: torch.Tensor,
    T_wc: torch.Tensor,
    boxes: dict,
    ground_z: float,
    strength: float,
    soft_m: float,
) -> torch.Tensor | None:
    """Fast CUDA implementation of contact_shadows with zero nonzero sync."""
    if not depth.is_cuda or depth.dtype != torch.float32:
        return None
    mod = _load()
    if mod is None:
        return None
    c_b = boxes["c"].float()
    R_b = boxes["R"].float()
    h_b = boxes["half"].float()
    if c_b.shape[0] == 0:
        return torch.ones_like(depth)
    # Conservative world AABB pad: only skip points beyond exp(-dx^2/soft_m^2) < 1e-4 (~3.1*soft_m)
    pad = max(3.5 * float(soft_m), 2.5)
    ext = h_b + pad
    aabb_half = (R_b.abs() * ext.unsqueeze(1)).sum(dim=-1) + 0.35
    return mod.contact_shadows_cuda(
        depth,
        ray,
        T_wc,
        c_b,
        R_b,
        h_b,
        aabb_half,
        float(ground_z),
        float(strength),
        float(soft_m),
    )


def cuda_densify_interp4(
    D: torch.Tensor,
    rz: torch.Tensor,
    cam_h: torch.Tensor,
    gap_v: int,
    gap_h: int,
    gap_v2: int,
) -> torch.Tensor | None:
    """Fast CUDA 4-pass inverse-depth interpolation along vertical & horizontal lines."""
    if not D.is_cuda or D.dtype != torch.float32:
        return None
    mod = _load()
    if mod is None:
        return None
    return mod.densify_interp4_cuda(D, rz, cam_h, int(gap_v), int(gap_h), int(gap_v2))


def cuda_completion_lookup(
    ks_all: torch.Tensor,
    pts3: torch.Tensor,
    bi_ids: torch.Tensor,
    c_sum: torch.Tensor | None,
    c_cnt: torch.Tensor | None,
    cell: float,
    need_local: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fast register-level 27-neighbor binary-search lookup for VehicleCompletion."""
    if not ks_all.is_cuda or not pts3.is_cuda or not bi_ids.is_cuda:
        return None
    mod = _load()
    if mod is None:
        return None
    z_sum = (
        c_sum if c_sum is not None else torch.zeros((0, 3), dtype=torch.float32, device=pts3.device)
    )
    z_cnt = (
        c_cnt if c_cnt is not None else torch.zeros((0,), dtype=torch.float32, device=pts3.device)
    )
    res = mod.completion_lookup_cuda(
        ks_all, pts3, bi_ids, z_sum, z_cnt, float(cell), bool(need_local)
    )
    return res[0], res[1]


def cuda_chunk_segment_sigs(
    pts: torch.Tensor,
    rgb: torch.Tensor,
    rad: torch.Tensor,
    seg_starts: torch.Tensor,
    seg_counts: torch.Tensor,
) -> torch.Tensor | None:
    """Deterministic per-chunk GPU hash signatures to skip unchanged CPU transfers in SpatialChunkMap."""
    if not (pts.is_cuda and rgb.is_cuda and rad.is_cuda):
        return None
    mod = _load()
    if mod is None:
        return None
    return mod.chunk_segment_sigs_cuda(pts, rgb, rad, seg_starts, seg_counts)
