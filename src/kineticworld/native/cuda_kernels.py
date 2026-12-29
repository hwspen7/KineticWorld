"""CUDA ports of the Metal kernels (splat rasterizer, multi-camera depth, projective texturing).

Line-for-line ports of `src/kineticworld/rendering/gaussian/raster_metal.py` and `src/kineticworld/rendering/composition/projective_texture.py` (same parameter
packing, same maths), JIT-compiled once with torch.utils.cpp_extension.load_inline (cached in
~/.cache/torch_extensions). Used automatically on CUDA; set RV_NO_CUDA_KERNELS=1 to fall back to the
PyTorch versions (parity: tests/test_cuda_kernels.py).
"""

from __future__ import annotations

import logging
import os

import torch

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

__global__ void splat_depth_k(unsigned int* zbuf, const float4* g, int W, int H, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 q = g[i];
    int R = max((int)ceilf(q.w) - 1, 0);
    int cu = (int)rintf(q.x), cv = (int)rintf(q.y);
    unsigned int zb = __float_as_uint(q.z);
    for (int dy = -R; dy <= R; ++dy) {
        int py = cv + dy;
        if (py < 0 || py >= H) continue;
        for (int dx = -R; dx <= R; ++dx) {
            int px = cu + dx;
            if (px < 0 || px >= W || dx * dx + dy * dy > R * R + R) continue;
            atomicMin(&zbuf[py * W + px], zb);
        }
    }
}

__global__ void splat_accum_k(float* acc, const unsigned int* zbuf, const float4* g, const float4* col,
                              int W, int H, int n, float tol) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 q = g[i];
    float4 c = col[i];
    int R = max((int)ceilf(q.w) - 1, 0);
    int cu = (int)rintf(q.x), cv = (int)rintf(q.y);
    float sigma = fmaxf(q.w * 0.6f, 0.5f);
    float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    for (int dy = -R; dy <= R; ++dy) {
        int py = cv + dy;
        if (py < 0 || py >= H) continue;
        for (int dx = -R; dx <= R; ++dx) {
            int px = cu + dx;
            if (px < 0 || px >= W || dx * dx + dy * dy > R * R + R) continue;
            int p = py * W + px;
            float zmin = __uint_as_float(zbuf[p]);
            if (q.z > zmin * (1.0f + tol) + 0.05f) continue;
            float ddx = (float)px - q.x, ddy = (float)py - q.y;
            float w = c.w * __expf(-(ddx * ddx + ddy * ddy) * inv2s2);
            atomicAdd(&acc[p * 4 + 0], c.x * w);
            atomicAdd(&acc[p * 4 + 1], c.y * w);
            atomicAdd(&acc[p * 4 + 2], c.z * w);
            atomicAdd(&acc[p * 4 + 3], w);
        }
    }
}

__global__ void splat_project_depth_k(unsigned int* zbuf, int* vis_count, const float* xyz, const float* rad,
                                      const float* cam, int W, int H, int n, float near_, float maxr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = false;
    float u = 0.0f, v = 0.0f, z = 0.0f, r = 0.5f;
    if (i < n) {
        float px_ = xyz[i * 3 + 0];
        float py_ = xyz[i * 3 + 1];
        float pz_ = xyz[i * 3 + 2];
        float rd = rad[i];
        if (isfinite(px_) && isfinite(py_) && isfinite(pz_) && isfinite(rd) && rd > 0.0f) {
            z = cam[8] * px_ + cam[9] * py_ + cam[10] * pz_ + cam[11];
            if (z > near_ && isfinite(z)) {
                float x = cam[0] * px_ + cam[1] * py_ + cam[2] * pz_ + cam[3];
                float y = cam[4] * px_ + cam[5] * py_ + cam[6] * pz_ + cam[7];
                u = cam[12] * x / z + cam[14];
                v = cam[13] * y / z + cam[15];
                r = fminf(fmaxf(cam[12] * rd / z, 0.5f), maxr);
                valid = (u > -r && u < (float)W + r && v > -r && v < (float)H + r);
            }
        }
    }
    if (vis_count != nullptr) {
        unsigned int m = __activemask();
        unsigned int hit = __ballot_sync(m, valid);
        if (hit != 0u && (__ffs((int)hit) - 1) == (int)(threadIdx.x & 31)) {
            atomicAdd(vis_count, __popc(hit));
        }
    }
    if (!valid) return;
    int R = max((int)ceilf(r) - 1, 0);
    int cu = (int)rintf(u), cv = (int)rintf(v);
    unsigned int zb = __float_as_uint(z);
    if (R == 0) {
        if (cu >= 0 && cu < W && cv >= 0 && cv < H) atomicMin(&zbuf[cv * W + cu], zb);
        return;
    }
    int y0 = max(cv - R, 0), y1 = min(cv + R, H - 1);
    int x0 = max(cu - R, 0), x1 = min(cu + R, W - 1);
    int rr = R * R + R;
    for (int py = y0; py <= y1; ++py) {
        int dy = py - cv;
        int dy2 = dy * dy;
        for (int px = x0; px <= x1; ++px) {
            int dx = px - cu;
            if (dx * dx + dy2 <= rr) atomicMin(&zbuf[py * W + px], zb);
        }
    }
}

__global__ void splat_project_accum_k(float* acc, const unsigned int* zbuf, const float* xyz, const float* rgb,
                                      const float* rad, const float* op, int has_op, const float* cam,
                                      int W, int H, int n, float near_, float maxr, float tol) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float px_ = xyz[i * 3 + 0];
    float py_ = xyz[i * 3 + 1];
    float pz_ = xyz[i * 3 + 2];
    float rd = rad[i];
    if (!(isfinite(px_) && isfinite(py_) && isfinite(pz_) && isfinite(rd) && rd > 0.0f)) return;
    float z = cam[8] * px_ + cam[9] * py_ + cam[10] * pz_ + cam[11];
    if (!(z > near_ && isfinite(z))) return;
    float x = cam[0] * px_ + cam[1] * py_ + cam[2] * pz_ + cam[3];
    float y = cam[4] * px_ + cam[5] * py_ + cam[6] * pz_ + cam[7];
    float u = cam[12] * x / z + cam[14];
    float v = cam[13] * y / z + cam[15];
    float r = fminf(fmaxf(cam[12] * rd / z, 0.5f), maxr);
    if (!(u > -r && u < (float)W + r && v > -r && v < (float)H + r)) return;

    float c0 = rgb[i * 3 + 0], c1 = rgb[i * 3 + 1], c2 = rgb[i * 3 + 2];
    float c3 = has_op ? op[i] : 1.0f;
    if (!(isfinite(c0) && isfinite(c1) && isfinite(c2) && isfinite(c3))) return;

    int R = max((int)ceilf(r) - 1, 0);
    int cu = (int)rintf(u), cv = (int)rintf(v);
    float sigma = fmaxf(r * 0.6f, 0.5f);
    float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    if (R == 0) {
        if (cu < 0 || cu >= W || cv < 0 || cv >= H) return;
        int p = cv * W + cu;
        float zmin = __uint_as_float(zbuf[p]);
        if (z > zmin * (1.0f + tol) + 0.05f) return;
        float ddx = (float)cu - u, ddy = (float)cv - v;
        float w = c3 * __expf(-(ddx * ddx + ddy * ddy) * inv2s2);
        atomicAdd(&acc[p * 4 + 0], c0 * w);
        atomicAdd(&acc[p * 4 + 1], c1 * w);
        atomicAdd(&acc[p * 4 + 2], c2 * w);
        atomicAdd(&acc[p * 4 + 3], w);
        return;
    }
    int y0 = max(cv - R, 0), y1 = min(cv + R, H - 1);
    int x0 = max(cu - R, 0), x1 = min(cu + R, W - 1);
    int rr = R * R + R;
    for (int py = y0; py <= y1; ++py) {
        int dy = py - cv;
        int dy2 = dy * dy;
        float ddy = (float)py - v;
        float ddy2 = ddy * ddy;
        for (int px = x0; px <= x1; ++px) {
            int dx = px - cu;
            if (dx * dx + dy2 > rr) continue;
            int p = py * W + px;
            float zmin = __uint_as_float(zbuf[p]);
            if (z > zmin * (1.0f + tol) + 0.05f) continue;
            float ddx = (float)px - u;
            float w = c3 * __expf(-(ddx * ddx + ddy2) * inv2s2);
            atomicAdd(&acc[p * 4 + 0], c0 * w);
            atomicAdd(&acc[p * 4 + 1], c1 * w);
            atomicAdd(&acc[p * 4 + 2], c2 * w);
            atomicAdd(&acc[p * 4 + 3], w);
        }
    }
}

__global__ void splat_project_depth_occl_k(unsigned int* zbuf, int* vis_count, const float* xyz, const float* rad,
                                           const float* cam, int W, int H, int n, float near_, float maxr,
                                           float ex, float ey, float ez, float zcut, float nh2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = false;
    float u = 0.0f, v = 0.0f, z = 0.0f, r = 0.5f;
    if (i < n) {
        float px_ = xyz[i * 3 + 0];
        float py_ = xyz[i * 3 + 1];
        float pz_ = xyz[i * 3 + 2];
        float rd = rad[i];
        if (isfinite(px_) && isfinite(py_) && isfinite(pz_) && isfinite(rd) && rd > 0.0f) {
            bool skip = false;
            if (nh2 > 0.0f && pz_ > zcut) {
                float ddx = px_ - ex, ddy = py_ - ey, ddz = pz_ - ez;
                if (fabsf(ddx) < nh2 && fabsf(ddy) < nh2 && (ddx * ddx + ddy * ddy + ddz * ddz) < nh2 * nh2) {
                    skip = true;
                }
            }
            if (!skip) {
                z = cam[8] * px_ + cam[9] * py_ + cam[10] * pz_ + cam[11];
                if (z > near_ && isfinite(z)) {
                    float x = cam[0] * px_ + cam[1] * py_ + cam[2] * pz_ + cam[3];
                    float y = cam[4] * px_ + cam[5] * py_ + cam[6] * pz_ + cam[7];
                    u = cam[12] * x / z + cam[14];
                    v = cam[13] * y / z + cam[15];
                    r = fminf(fmaxf(cam[12] * rd / z, 0.5f), maxr);
                    valid = (u > -r && u < (float)W + r && v > -r && v < (float)H + r);
                }
            }
        }
    }
    if (vis_count != nullptr) {
        unsigned int m = __activemask();
        unsigned int hit = __ballot_sync(m, valid);
        if (hit != 0u && (__ffs((int)hit) - 1) == (int)(threadIdx.x & 31)) {
            atomicAdd(vis_count, __popc(hit));
        }
    }
    if (!valid) return;
    int R = max((int)ceilf(r) - 1, 0);
    int cu = (int)rintf(u), cv = (int)rintf(v);
    unsigned int zb = __float_as_uint(z);
    if (R == 0) {
        if (cu >= 0 && cu < W && cv >= 0 && cv < H) atomicMin(&zbuf[cv * W + cu], zb);
        return;
    }
    int y0 = max(cv - R, 0), y1 = min(cv + R, H - 1);
    int x0 = max(cu - R, 0), x1 = min(cu + R, W - 1);
    int rr = R * R + R;
    for (int py = y0; py <= y1; ++py) {
        int dy = py - cv;
        int dy2 = dy * dy;
        for (int px = x0; px <= x1; ++px) {
            int dx = px - cu;
            if (dx * dx + dy2 <= rr) atomicMin(&zbuf[py * W + px], zb);
        }
    }
}

__global__ void splat_project_accum_occl_k(float* acc, const unsigned int* zbuf, const float* xyz, const float* rgb,
                                           const float* rad, const float* op, int has_op, const float* cam,
                                           int W, int H, int n, float near_, float maxr, float tol,
                                           float ex, float ey, float ez, float zcut, float nh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float px_ = xyz[i * 3 + 0];
    float py_ = xyz[i * 3 + 1];
    float pz_ = xyz[i * 3 + 2];
    float rd = rad[i];
    if (!(isfinite(px_) && isfinite(py_) && isfinite(pz_) && isfinite(rd) && rd > 0.0f)) return;
    if (nh > 0.0f && pz_ > zcut) {
        float ddx = px_ - ex, ddy = py_ - ey, ddz = pz_ - ez;
        if (fabsf(ddx) < nh && fabsf(ddy) < nh && (ddx * ddx + ddy * ddy + ddz * ddz) < nh * nh) return;
    }
    float z = cam[8] * px_ + cam[9] * py_ + cam[10] * pz_ + cam[11];
    if (!(z > near_ && isfinite(z))) return;
    float x = cam[0] * px_ + cam[1] * py_ + cam[2] * pz_ + cam[3];
    float y = cam[4] * px_ + cam[5] * py_ + cam[6] * pz_ + cam[7];
    float u = cam[12] * x / z + cam[14];
    float v = cam[13] * y / z + cam[15];
    float r = fminf(fmaxf(cam[12] * rd / z, 0.5f), maxr);
    if (!(u > -r && u < (float)W + r && v > -r && v < (float)H + r)) return;

    float c0 = rgb[i * 3 + 0], c1 = rgb[i * 3 + 1], c2 = rgb[i * 3 + 2];
    float c3 = has_op ? op[i] : 1.0f;
    if (!(isfinite(c0) && isfinite(c1) && isfinite(c2) && isfinite(c3))) return;

    int R = max((int)ceilf(r) - 1, 0);
    int cu = (int)rintf(u), cv = (int)rintf(v);
    float sigma = fmaxf(r * 0.6f, 0.5f);
    float inv2s2 = 1.0f / (2.0f * sigma * sigma);
    if (R == 0) {
        if (cu < 0 || cu >= W || cv < 0 || cv >= H) return;
        int p = cv * W + cu;
        float zmin = __uint_as_float(zbuf[p]);
        if (z > zmin * (1.0f + tol) + 0.05f) return;
        float ddx = (float)cu - u, ddy = (float)cv - v;
        float w = c3 * __expf(-(ddx * ddx + ddy * ddy) * inv2s2);
        atomicAdd(&acc[p * 4 + 0], c0 * w);
        atomicAdd(&acc[p * 4 + 1], c1 * w);
        atomicAdd(&acc[p * 4 + 2], c2 * w);
        atomicAdd(&acc[p * 4 + 3], w);
        return;
    }
    int y0 = max(cv - R, 0), y1 = min(cv + R, H - 1);
    int x0 = max(cu - R, 0), x1 = min(cu + R, W - 1);
    int rr = R * R + R;
    for (int py = y0; py <= y1; ++py) {
        int dy = py - cv;
        int dy2 = dy * dy;
        float ddy = (float)py - v;
        float ddy2 = ddy * ddy;
        for (int px = x0; px <= x1; ++px) {
            int dx = px - cu;
            if (dx * dx + dy2 > rr) continue;
            int p = py * W + px;
            float zmin = __uint_as_float(zbuf[p]);
            if (z > zmin * (1.0f + tol) + 0.05f) continue;
            float ddx = (float)px - u;
            float w = c3 * __expf(-(ddx * ddx + ddy2) * inv2s2);
            atomicAdd(&acc[p * 4 + 0], c0 * w);
            atomicAdd(&acc[p * 4 + 1], c1 * w);
            atomicAdd(&acc[p * 4 + 2], c2 * w);
            atomicAdd(&acc[p * 4 + 3], w);
        }
    }
}

__global__ void splat_depth_multi_k(unsigned int* zbuf, const float* xyz, const float* rad, const float* cam,
                                    const int* dims, int n, int C, float maxr, float near_) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float px_ = xyz[i * 3], py_ = xyz[i * 3 + 1], pz_ = xyz[i * 3 + 2];
    for (int c = 0; c < C; ++c) {
        const float* k = cam + c * 16;
        float z = k[8] * px_ + k[9] * py_ + k[10] * pz_ + k[11];
        if (z < near_) continue;
        float x = k[0] * px_ + k[1] * py_ + k[2] * pz_ + k[3];
        float y = k[4] * px_ + k[5] * py_ + k[6] * pz_ + k[7];
        float u = k[12] * x / z + k[14], v = k[13] * y / z + k[15];
        int W = dims[c * 3], H = dims[c * 3 + 1], off = dims[c * 3 + 2];
        float r = fminf(fmaxf(k[12] * rad[i] / z, 0.5f), maxr);
        if (u < -r || v < -r || u > (float)W + r || v > (float)H + r) continue;
        int R = max((int)ceilf(r) - 1, 0);
        int cu = (int)rintf(u), cv = (int)rintf(v);
        unsigned int zb = __float_as_uint(z);
        for (int dy = -R; dy <= R; ++dy) {
            int py = cv + dy;
            if (py < 0 || py >= H) continue;
            for (int dx = -R; dx <= R; ++dx) {
                int px = cu + dx;
                if (px < 0 || px >= W || dx * dx + dy * dy > R * R + R) continue;
                atomicMin(&zbuf[off + py * W + px], zb);
            }
        }
    }
}

__device__ __forceinline__ float3 f3(float a, float b, float c) { return make_float3(a, b, c); }
__device__ __forceinline__ float3 add3(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 sub3(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 mul3(float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 norm3(float3 a) { return mul3(a, rsqrtf(dot3(a, a))); }
__device__ __forceinline__ float3 px3(const unsigned char* im, unsigned int a) { return f3(im[a], im[a + 1], im[a + 2]); }

__global__ void retexture_k(float* out, const float* rgb, const float* depth, const float* alpha, const float* prm,
                            const float* cam, const int* off, const unsigned char* img, const float* vdep,
                            float* sky_out, float* obs_out) {
    int W = (int)prm[16], H = (int)prm[17], C = (int)prm[18];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= W * H) return;
    out[i * 3] = rgb[i * 3]; out[i * 3 + 1] = rgb[i * 3 + 1]; out[i * 3 + 2] = rgb[i * 3 + 2];
    sky_out[i] = 0.0f;
    obs_out[i] = 0.0f;
    float d = depth[i];
    float px = (float)(i % W) + 0.5f, py = (float)(i / W) + 0.5f;
    int stride = (int)prm[19], GH = (int)prm[20], GW = (int)prm[21];
    if (!(d < 1e8f) || alpha[i] < 0.3f) {
        float3 rc = f3((px - prm[2]) / prm[0], (py - prm[3]) / prm[1], 1.0f);
        float3 dir = norm3(f3(prm[4] * rc.x + prm[5] * rc.y + prm[6] * rc.z,
                              prm[8] * rc.x + prm[9] * rc.y + prm[10] * rc.z,
                              prm[12] * rc.x + prm[13] * rc.y + prm[14] * rc.z));
        if (dir.z < 0.03f) return;
        float3 Ps = add3(f3(prm[7], prm[11], prm[15]), mul3(dir, 3000.0f));
        float3 sacc = f3(0.f, 0.f, 0.f);
        float sw = 0.0f;
        for (int c = 0; c < C; ++c) {
            const float* k = cam + c * 24;
            float3 q = f3(k[0] * Ps.x + k[1] * Ps.y + k[2] * Ps.z + k[3],
                          k[4] * Ps.x + k[5] * Ps.y + k[6] * Ps.z + k[7],
                          k[8] * Ps.x + k[9] * Ps.y + k[10] * Ps.z + k[11]);
            if (q.z < 1.0f || k[21] != 0.0f) continue;
            float u = k[12] * q.x / q.z + k[14], v = k[13] * q.y / q.z + k[15];
            int Wc = (int)k[19], Hc = (int)k[20];
            if (u < 0.0f || v < 0.0f || u >= (float)(Wc - 1) || v >= (float)(Hc - 1)) continue;
            int gu = min((int)u / stride, GW - 1), gv = min((int)v / stride, GH - 1);
            if (vdep[(c * GH + gv) * GW + gu] > 0.0f) continue;
            int u0 = (int)u, v0 = (int)v;
            const unsigned char* im = img + off[c];
            unsigned int a = ((unsigned int)v0 * (unsigned int)Wc + (unsigned int)u0) * 3u;
            float3 col = mul3(px3(im, a), 1.0f / 255.0f);
            float br = (col.x + col.y + col.z) / 3.0f;
            float sat = fmaxf(col.x, fmaxf(col.y, col.z)) - fminf(col.x, fminf(col.y, col.z));
            if (!(br > 0.45f && (col.z > col.x + 0.02f || (sat < 0.12f && br > 0.6f)))) continue;
            float3 cdir = norm3(sub3(Ps, f3(k[16], k[17], k[18])));
            float w = expf((dot3(dir, cdir) - 1.0f) * 50.0f) + 1e-4f;
            sacc = add3(sacc, mul3(col, w));
            sw += w;
        }
        if (sw > 0.0f) {
            out[i * 3] = sacc.x / sw; out[i * 3 + 1] = sacc.y / sw; out[i * 3 + 2] = sacc.z / sw;
            sky_out[i] = 1.0f;
        }
        return;
    }
    float3 r = f3((px - prm[2]) / prm[0] * d, (py - prm[3]) / prm[1] * d, d);
    float3 P = f3(prm[4] * r.x + prm[5] * r.y + prm[6] * r.z + prm[7],
                  prm[8] * r.x + prm[9] * r.y + prm[10] * r.z + prm[11],
                  prm[12] * r.x + prm[13] * r.y + prm[14] * r.z + prm[15]);
    float3 vdir = norm3(sub3(P, f3(prm[7], prm[11], prm[15])));
    float sharp = prm[22];
    float high = P.z - prm[23];
    float3 acc = f3(0.f, 0.f, 0.f), acc1 = f3(0.f, 0.f, 0.f);
    float wsum = 0.0f, wsum1 = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float* k = cam + c * 24;
        if (k[21] < 0.0f) continue;
        float3 q = f3(k[0] * P.x + k[1] * P.y + k[2] * P.z + k[3],
                      k[4] * P.x + k[5] * P.y + k[6] * P.z + k[7],
                      k[8] * P.x + k[9] * P.y + k[10] * P.z + k[11]);
        if (q.z < 0.5f) continue;
        float u = k[12] * q.x / q.z + k[14], v = k[13] * q.y / q.z + k[15];
        int Wc = (int)k[19], Hc = (int)k[20];
        if (u < 0.0f || v < 0.0f || u >= (float)(Wc - 1) || v >= (float)(Hc - 1)) continue;
        int gu = min((int)u / stride, GW - 1), gv = min((int)v / stride, GH - 1);
        float dc = vdep[(c * GH + gv) * GW + gu];
        if (dc <= 0.0f || fabsf(q.z - dc) > 0.06f * dc + 0.15f) continue;
        int u0 = (int)u, v0 = (int)v;
        float fu = u - (float)u0, fv = v - (float)v0;
        const unsigned char* im = img + off[c];
        unsigned int a = ((unsigned int)v0 * (unsigned int)Wc + (unsigned int)u0) * 3u, b = a + 3u;
        unsigned int e = a + (unsigned int)Wc * 3u, f = e + 3u;
        float3 col = mul3(add3(add3(mul3(px3(im, a), (1 - fu) * (1 - fv)), mul3(px3(im, b), fu * (1 - fv))),
                               add3(mul3(px3(im, e), (1 - fu) * fv), mul3(px3(im, f), fu * fv))), 1.0f / 255.0f);
        float br = (col.x + col.y + col.z) / 3.0f;
        float sat = fmaxf(col.x, fmaxf(col.y, col.z)) - fminf(col.x, fminf(col.y, col.z));
        if (high > 3.0f && br > 0.55f && (col.z > col.x + 0.04f || (sat < 0.08f && br > 0.75f))) continue;
        float3 cdir = norm3(sub3(P, f3(k[16], k[17], k[18])));
        float w = (expf((dot3(vdir, cdir) - 1.0f) * sharp) + 1e-4f) * k[22];
        if (k[21] < 0.5f) { acc = add3(acc, mul3(col, w)); wsum += w; }
        else { acc1 = add3(acc1, mul3(col, w)); wsum1 += w; }
    }
    if (wsum > 0.0f || wsum1 > 0.0f) {
        float3 t = wsum > 0.0f ? mul3(acc, 1.0f / wsum) : mul3(acc1, 1.0f / wsum1);
        out[i * 3] = t.x; out[i * 3 + 1] = t.y; out[i * 3 + 2] = t.z;
        obs_out[i] = 1.0f;
    }
}

static inline int nblk(int n) { return (n + 255) / 256; }

void splat_depth(torch::Tensor zbuf, torch::Tensor g, int64_t W, int64_t H) {
    TORCH_CHECK(zbuf.is_cuda() && g.is_cuda(), "splat_depth inputs must be CUDA tensors");
    int n = g.size(0); if (!n || W <= 0 || H <= 0) return;
    splat_depth_k<<<nblk(n), 256, 0, at::cuda::getCurrentCUDAStream(g.get_device())>>>(
        (unsigned int*)zbuf.data_ptr<int>(), (const float4*)g.data_ptr<float>(), W, H, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void splat_accum(torch::Tensor acc, torch::Tensor zbuf, torch::Tensor g, torch::Tensor col, int64_t W, int64_t H, double tol) {
    TORCH_CHECK(acc.is_cuda() && zbuf.is_cuda() && g.is_cuda() && col.is_cuda(), "splat_accum inputs must be CUDA");
    int n = g.size(0); if (!n || W <= 0 || H <= 0) return;
    splat_accum_k<<<nblk(n), 256, 0, at::cuda::getCurrentCUDAStream(g.get_device())>>>(
        acc.data_ptr<float>(), (const unsigned int*)zbuf.data_ptr<int>(), (const float4*)g.data_ptr<float>(),
        (const float4*)col.data_ptr<float>(), W, H, n, (float)tol);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void splat_project_depth(torch::Tensor zbuf, torch::Tensor vis_count, torch::Tensor xyz, torch::Tensor rad,
                         torch::Tensor cam, int64_t W, int64_t H, double near_, double maxr) {
    TORCH_CHECK(zbuf.is_cuda() && xyz.is_cuda() && rad.is_cuda() && cam.is_cuda(), "CUDA tensors required");
    int n = xyz.size(0); if (!n || W <= 0 || H <= 0) return;
    int* vp = vis_count.numel() > 0 ? vis_count.data_ptr<int>() : nullptr;
    splat_project_depth_k<<<nblk(n), 256, 0, at::cuda::getCurrentCUDAStream(xyz.get_device())>>>(
        (unsigned int*)zbuf.data_ptr<int>(), vp, xyz.data_ptr<float>(), rad.data_ptr<float>(),
        cam.data_ptr<float>(), W, H, n, (float)near_, (float)maxr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void splat_project_accum(torch::Tensor acc, torch::Tensor zbuf, torch::Tensor xyz, torch::Tensor rgb,
                         torch::Tensor rad, torch::Tensor op, torch::Tensor cam, int64_t W, int64_t H,
                         double near_, double maxr, double tol) {
    TORCH_CHECK(acc.is_cuda() && zbuf.is_cuda() && xyz.is_cuda() && rgb.is_cuda() && rad.is_cuda() && cam.is_cuda(),
                "CUDA tensors required");
    int n = xyz.size(0); if (!n || W <= 0 || H <= 0) return;
    int has_op = (op.numel() == n) ? 1 : 0;
    const float* opp = has_op ? op.data_ptr<float>() : nullptr;
    splat_project_accum_k<<<nblk(n), 256, 0, at::cuda::getCurrentCUDAStream(xyz.get_device())>>>(
        acc.data_ptr<float>(), (const unsigned int*)zbuf.data_ptr<int>(), xyz.data_ptr<float>(),
        rgb.data_ptr<float>(), rad.data_ptr<float>(), opp, has_op, cam.data_ptr<float>(),
        W, H, n, (float)near_, (float)maxr, (float)tol);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void splat_project_depth_occl(torch::Tensor zbuf, torch::Tensor vis_count, torch::Tensor xyz, torch::Tensor rad,
                              torch::Tensor cam, int64_t W, int64_t H, double near_, double maxr,
                              double ex, double ey, double ez, double zcut, double nh) {
    TORCH_CHECK(zbuf.is_cuda() && xyz.is_cuda() && rad.is_cuda() && cam.is_cuda(), "CUDA tensors required");
    int n = xyz.size(0); if (!n || W <= 0 || H <= 0) return;
    int* vp = vis_count.numel() > 0 ? vis_count.data_ptr<int>() : nullptr;
    splat_project_depth_occl_k<<<nblk(n), 256, 0, at::cuda::getCurrentCUDAStream(xyz.get_device())>>>(
        (unsigned int*)zbuf.data_ptr<int>(), vp, xyz.data_ptr<float>(), rad.data_ptr<float>(),
        cam.data_ptr<float>(), W, H, n, (float)near_, (float)maxr,
        (float)ex, (float)ey, (float)ez, (float)zcut, (float)nh);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void splat_project_accum_occl(torch::Tensor acc, torch::Tensor zbuf, torch::Tensor xyz, torch::Tensor rgb,
                              torch::Tensor rad, torch::Tensor op, torch::Tensor cam, int64_t W, int64_t H,
                              double near_, double maxr, double tol,
                              double ex, double ey, double ez, double zcut, double nh) {
    TORCH_CHECK(acc.is_cuda() && zbuf.is_cuda() && xyz.is_cuda() && rgb.is_cuda() && rad.is_cuda() && cam.is_cuda(),
                "CUDA tensors required");
    int n = xyz.size(0); if (!n || W <= 0 || H <= 0) return;
    int has_op = (op.numel() == n) ? 1 : 0;
    const float* opp = has_op ? op.data_ptr<float>() : nullptr;
    splat_project_accum_occl_k<<<nblk(n), 256, 0, at::cuda::getCurrentCUDAStream(xyz.get_device())>>>(
        acc.data_ptr<float>(), (const unsigned int*)zbuf.data_ptr<int>(), xyz.data_ptr<float>(),
        rgb.data_ptr<float>(), rad.data_ptr<float>(), opp, has_op, cam.data_ptr<float>(),
        W, H, n, (float)near_, (float)maxr, (float)tol,
        (float)ex, (float)ey, (float)ez, (float)zcut, (float)nh);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void splat_depth_multi(torch::Tensor zbuf, torch::Tensor xyz, torch::Tensor rad, torch::Tensor cam, torch::Tensor dims,
                       int64_t C, double maxr, double near_) {
    TORCH_CHECK(zbuf.is_cuda() && xyz.is_cuda() && rad.is_cuda() && cam.is_cuda() && dims.is_cuda(),
                "splat_depth_multi inputs must be CUDA");
    int n = xyz.size(0); if (!n || C <= 0) return;
    splat_depth_multi_k<<<nblk(n), 256, 0, at::cuda::getCurrentCUDAStream(xyz.get_device())>>>(
        (unsigned int*)zbuf.data_ptr<int>(), xyz.data_ptr<float>(), rad.data_ptr<float>(), cam.data_ptr<float>(),
        dims.data_ptr<int>(), n, C, (float)maxr, (float)near_);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void retexture(torch::Tensor out, torch::Tensor rgb, torch::Tensor depth, torch::Tensor alpha, torch::Tensor prm,
               torch::Tensor cam, torch::Tensor off, torch::Tensor img, torch::Tensor vdep, torch::Tensor sky,
               torch::Tensor obs, int64_t npix) {
    TORCH_CHECK(out.is_cuda() && rgb.is_cuda() && depth.is_cuda(), "retexture inputs must be CUDA");
    if (npix <= 0) return;
    retexture_k<<<nblk(npix), 256, 0, at::cuda::getCurrentCUDAStream(out.get_device())>>>(
        out.data_ptr<float>(), rgb.data_ptr<float>(), depth.data_ptr<float>(), alpha.data_ptr<float>(),
        prm.data_ptr<float>(), cam.data_ptr<float>(), off.data_ptr<int>(), img.data_ptr<uint8_t>(),
        vdep.data_ptr<float>(), sky.data_ptr<float>(), obs.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>
void splat_depth(torch::Tensor zbuf, torch::Tensor g, int64_t W, int64_t H);
void splat_accum(torch::Tensor acc, torch::Tensor zbuf, torch::Tensor g, torch::Tensor col, int64_t W, int64_t H, double tol);
void splat_project_depth(torch::Tensor zbuf, torch::Tensor vis_count, torch::Tensor xyz, torch::Tensor rad,
                         torch::Tensor cam, int64_t W, int64_t H, double near_, double maxr);
void splat_project_accum(torch::Tensor acc, torch::Tensor zbuf, torch::Tensor xyz, torch::Tensor rgb,
                         torch::Tensor rad, torch::Tensor op, torch::Tensor cam, int64_t W, int64_t H,
                         double near_, double maxr, double tol);
void splat_project_depth_occl(torch::Tensor zbuf, torch::Tensor vis_count, torch::Tensor xyz, torch::Tensor rad,
                              torch::Tensor cam, int64_t W, int64_t H, double near_, double maxr,
                              double ex, double ey, double ez, double zcut, double nh);
void splat_project_accum_occl(torch::Tensor acc, torch::Tensor zbuf, torch::Tensor xyz, torch::Tensor rgb,
                              torch::Tensor rad, torch::Tensor op, torch::Tensor cam, int64_t W, int64_t H,
                              double near_, double maxr, double tol,
                              double ex, double ey, double ez, double zcut, double nh);
void splat_depth_multi(torch::Tensor zbuf, torch::Tensor xyz, torch::Tensor rad, torch::Tensor cam, torch::Tensor dims,
                       int64_t C, double maxr, double near_);
void retexture(torch::Tensor out, torch::Tensor rgb, torch::Tensor depth, torch::Tensor alpha, torch::Tensor prm,
               torch::Tensor cam, torch::Tensor off, torch::Tensor img, torch::Tensor vdep, torch::Tensor sky,
               torch::Tensor obs, int64_t npix);
"""

_LIB = None
_FAILED = False


def _setup_windows_toolchain(ce) -> tuple[list[str], list[str]]:
    """Configure Windows Ninja/CUDA/MSVC environment and compiler flags for PyTorch load_inline."""
    extra_cflags: list[str] = []
    extra_cuda: list[str] = []
    if os.name != "nt":
        return extra_cflags, extra_cuda

    import glob
    import shutil
    import subprocess

    ce.SUBPROCESS_DECODE_ARGS = ("utf-8", "replace")

    if not os.environ.get("CUDA_HOME"):
        if os.environ.get("RV_CUDA_ROOT") or os.environ.get("CUDA_PATH"):
            os.environ["CUDA_HOME"] = os.environ.get("RV_CUDA_ROOT") or os.environ["CUDA_PATH"]
        elif shutil.which("nvcc"):
            os.environ["CUDA_HOME"] = os.path.dirname(os.path.dirname(shutil.which("nvcc")))
        else:
            candidates = sorted(
                glob.glob(
                    os.path.join(
                        os.environ.get("ProgramFiles", r"C:\Program Files"),
                        "NVIDIA GPU Computing Toolkit",
                        "CUDA",
                        "v*",
                    )
                ),
                reverse=True,
            )
            for cand in candidates:
                if os.path.isfile(os.path.join(cand, "bin", "nvcc.exe")):
                    os.environ["CUDA_HOME"] = cand
                    break

    if shutil.which("cl") is None or "INCLUDE" not in os.environ or "LIB" not in os.environ:
        vcvars = None
        vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
        roots: list[str] = [os.environ["RV_VS_ROOT"]] if os.environ.get("RV_VS_ROOT") else []
        if os.path.isfile(vswhere):
            try:
                out = subprocess.check_output(
                    [
                        vswhere,
                        "-latest",
                        "-products",
                        "*",
                        "-requires",
                        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                        "-property",
                        "installationPath",
                    ],
                    text=True,
                    errors="replace",
                ).strip()
                if out:
                    roots.append(out)
            except OSError:
                pass
        roots.extend(
            [
                r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools",
                r"C:\Program Files\Microsoft Visual Studio\2022\Community",
            ]
        )
        for root in roots:
            cand = os.path.join(root, "VC", "Auxiliary", "Build", "vcvars64.bat")
            if os.path.isfile(cand):
                vcvars = cand
                break
        if vcvars is not None:
            try:
                proc = subprocess.run(
                    f'call "{vcvars}" >nul && set',
                    shell=True,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=30,
                )
                if proc.returncode == 0:
                    for line in proc.stdout.splitlines():
                        if "=" in line:
                            k, v = line.split("=", 1)
                            if k.upper() in {
                                "PATH",
                                "INCLUDE",
                                "LIB",
                                "LIBPATH",
                                "VCINSTALLDIR",
                                "VSINSTALLDIR",
                                "WINDOWSSDKDIR",
                                "WINDOWSSDKVERSION",
                            }:
                                os.environ[k] = v
            except (OSError, subprocess.SubprocessError):
                pass

    extra_cflags = ["/Zc:preprocessor", "/utf-8"]
    extra_cuda = ["-Xcompiler=/Zc:preprocessor", "-Xcompiler=/utf-8"]
    return extra_cflags, extra_cuda


def lib():
    """The compiled extension, or None (non-CUDA device, RV_NO_CUDA_KERNELS=1, or compile failure)."""
    global _LIB, _FAILED
    if _LIB is not None or _FAILED:
        return _LIB
    if os.environ.get("RV_NO_CUDA_KERNELS") == "1" or not torch.cuda.is_available():
        _FAILED = True
        return None
    try:
        import sys

        import torch.utils.cpp_extension as ce
        from torch.utils.cpp_extension import load_inline

        exe_dir = os.path.dirname(sys.executable)
        for bindir in (exe_dir, os.path.join(exe_dir, "Scripts")):
            if os.path.isdir(bindir) and bindir not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")

        extra_cflags, win_cuda = _setup_windows_toolchain(ce)
        # Re-prepend Python/Scripts after vcvars64 PATH update so venv ninja stays visible
        for bindir in (exe_dir, os.path.join(exe_dir, "Scripts")):
            if os.path.isdir(bindir) and bindir not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")

        major, minor = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        _LIB = load_inline(
            "rv_cuda_kernels_p11",
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            functions=[
                "splat_depth",
                "splat_accum",
                "splat_project_depth",
                "splat_project_accum",
                "splat_project_depth_occl",
                "splat_project_accum_occl",
                "splat_depth_multi",
                "retexture",
            ],
            extra_cflags=extra_cflags or None,
            extra_cuda_cflags=["-O3", *win_cuda],
            verbose=False,
        )
    except Exception as e:  # noqa: BLE001 - fall back to the PyTorch versions
        logging.getLogger("kineticworld").warning(
            f"CUDA kernels unavailable, using PyTorch fallbacks: {e}"
        )
        _FAILED = True
    return _LIB


def available(dev: torch.device) -> bool:
    return dev.type == "cuda" and lib() is not None
