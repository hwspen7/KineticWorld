"""True CUDA regression for render quality-10 scratch lifetime and output ownership."""

import gc
import weakref

import pytest
import torch

from reality_view.native import cuda_kernels
from reality_view.rendering.gaussian.raster_metal import _cuda_scratch
from reality_view.rendering.gaussian.raster_metal import render
from reality_view.rendering.gaussian.raster_metal import render_parts
from reality_view.rendering.gaussian.raster_scratch import raster_scratch_scope


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_p11_cuda_scratch_48_sessions_no_live_alloc_growth():
    dev = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.synchronize(dev)
    base = torch.cuda.memory_allocated(dev)
    posts = []
    for _ in range(48):
        stream = torch.cuda.Stream(device=dev, priority=-1)
        with raster_scratch_scope(), torch.cuda.stream(stream):
            buf = _cuda_scratch(dev, 1280 * 720)
            refs = [weakref.ref(t) for t in buf]
            assert _cuda_scratch(dev, 1280 * 720)[0] is buf[0]
            del buf
        stream.synchronize()
        gc.collect()
        assert all(ref() is None for ref in refs), "scratch retained across sessions"
        posts.append(torch.cuda.memory_allocated(dev))
    # Check live allocations, not reserved allocator blocks. No empty_cache masking.
    assert max(posts) - base <= 1024 * 1024, posts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_p11_cuda_raster_output_not_aliased_to_scratch():
    dev = torch.device("cuda", torch.cuda.current_device())
    assert cuda_kernels.available(dev), "native CUDA is required for this regression"
    from types import SimpleNamespace

    xyz = torch.tensor([[0.0, 0.0, 3.0]], device=dev)
    rgb = torch.tensor([[1.0, 0.0, 0.0]], device=dev)
    rad = torch.tensor([0.1], device=dev)
    K = torch.tensor([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], device=dev)
    T = torch.eye(4, device=dev)
    with raster_scratch_scope():
        for parts_mode in (False, True):

            def draw(x):
                if parts_mode:
                    return render_parts(
                        [SimpleNamespace(xyz=x, rgb=rgb, radius=rad)], K, T, 32, 32, fill_holes=0
                    )
                return render(x, rgb, rad, K, T, 32, 32, fill_holes=0)

            out = draw(xyz)
            depth, color, alpha = out.depth.clone(), out.rgb.clone(), out.alpha.clone()
            draw(xyz + torch.tensor([[0.0, 0.0, 2.0]], device=dev))
            assert torch.equal(out.depth, depth)
            assert torch.equal(out.rgb, color)
            assert torch.equal(out.alpha, alpha)
