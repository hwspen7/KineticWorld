"""Final pass: NVIDIA Difix (Difix3D+, CVPR 2025), a one-step diffusion model trained to repair 3D-render artifacts
(floaters, blur, holes, splat noise) in novel views.

Unlike a generic img2img model it starts from the render's own latent (no added noise, timestep 199), so it
cleans the render rather than re-imagining it: real detail stays where it is. Weights: HF `nvidia/difix` (custom
VAE with encoder->decoder skip connections, loaded from the snapshot's own autoencoder_kl.py; needs `peft`).
Licence: NVIDIA License, research / non-commercial (NVIDIA's commercial successor is `nvidia/Fixer`).

Minimal inference path (equivalent to DifixPipeline with num_inference_steps=1, timesteps=[199],
guidance_scale=0): encode -> one UNet call -> x0 -> decode with skip activations.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import sys

import torch
import torch.nn.functional as F

from kineticworld.rendering.refinement.base import MultiViewSelfAttn as _MultiViewSelfAttn
from kineticworld.rendering.refinement.base import blend_observed, load_difix_components

log = logging.getLogger(__name__)


class _TrtEngine:
    """Fixed-shape TensorRT engine called with torch CUDA tensors (W62)."""

    def __init__(self, path):
        import tensorrt as trt

        self.trt = trt
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = rt.deserialize_cuda_engine(open(path, "rb").read())
        self.ctx = self.engine.create_execution_context()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]

    def __call__(self, **inputs):
        trt = self.trt
        outs = {}
        for n in self.names:
            dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}[
                self.engine.get_tensor_dtype(n)
            ]
            if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT:
                t = inputs[n].to(dt).contiguous()
                inputs[n] = t
                self.ctx.set_tensor_address(n, t.data_ptr())
            else:
                t = torch.empty(tuple(self.engine.get_tensor_shape(n)), dtype=dt, device="cuda")
                outs[n] = t
                self.ctx.set_tensor_address(n, t.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return outs


class DifixRefiner:
    def __init__(
        self,
        device: torch.device,
        model: str = "nvidia/difix",
        width: int = 1024,
        height: int = 576,
        prompt: str = "remove degradation",
        timestep: int = 199,
        dtype=torch.float16,
        fast: bool = True,
    ):
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            _, self.vae, self.unet, self.emb, self.sa, self.s1a = load_difix_components(
                device,
                model=model,
                prompt=prompt,
                timestep=timestep,
                dtype=dtype,
                local_files_only=True,
            )
        except (LocalEntryNotFoundError, OSError) as exc:
            if os.environ.get("HF_HUB_OFFLINE") == "1":
                raise
            log.info(
                "Difix model '%s' not found in local cache (%s); retrying with local_files_only=False",
                model,
                exc,
            )
            _, self.vae, self.unet, self.emb, self.sa, self.s1a = load_difix_components(
                device,
                model=model,
                prompt=prompt,
                timestep=timestep,
                dtype=dtype,
                local_files_only=False,
            )
        self.unet.eval()
        self.ref = "ref" in model
        if self.ref:
            from diffusers.models.attention_processor import AttnProcessor2_0

            procs = {
                k: (
                    _MultiViewSelfAttn(AttnProcessor2_0())
                    if k.endswith("attn1.processor")
                    else AttnProcessor2_0()
                )
                for k in self.unet.attn_processors
            }
            self.unet.set_attn_processor(procs)
        self.t = torch.tensor([timestep], device=device)
        self.dev, self.w, self.h, self.dtype = device, width, height, dtype
        self.sf = self.vae.config.scaling_factor
        self.fast = fast and not self.ref
        self.trt = None
        import os as _os

        trt_dir = _os.path.expanduser(f"~/rv_data/trt/difix_{width}x{height}")
        if (
            fast
            and not self.ref
            and _os.environ.get("RV_DIFIX_TRT", "1") == "1"
            and _os.path.exists(f"{trt_dir}/dec.plan")
        ):
            # encoder stays in compiled PyTorch: its TRT engine hits a fused GroupNorm kernel launch failure on GB10
            self.trt = {k: _TrtEngine(f"{trt_dir}/{k}.plan") for k in ("unet", "dec")}
        if self.fast:
            self._make_fast()

    def _make_fast(self) -> None:
        """Speed (W33): LoRA adapters merged into the base weights and unwrapped (-25%), and the encoder / decoder
        rewritten as pure functions with the skip activations passed explicitly (the model's own forward stashes
        them on a module attribute, which defeats torch.compile), then compiled: the VAE is bandwidth-bound
        GroupNorm / SiLU / add chains that inductor fuses."""
        from peft.tuners.lora import LoraLayer

        for root in (self.vae, self.unet):
            for m in list(root.modules()):
                for cn, c in list(m.named_children()):
                    if isinstance(c, LoraLayer):
                        c.merge()
                        setattr(m, cn, c.get_base_layer())
        enc, dec, vae = self.vae.encoder, self.vae.decoder, self.vae

        def encode(x):
            h = enc.conv_in(x)
            skips = []
            for blk in enc.down_blocks:
                skips.append(h)
                h = blk(h)
            h = enc.conv_out(enc.conv_act(enc.conv_norm_out(enc.mid_block(h))))
            mom = vae.quant_conv(h) if vae.quant_conv is not None else h
            return mom[:, :4], skips  # posterior mode (mean)

        def decode(z, skips):
            h = vae.post_quant_conv(z) if vae.post_quant_conv is not None else z
            h = dec.conv_in(h)
            h = dec.mid_block(h, None)
            convs = [dec.skip_conv_1, dec.skip_conv_2, dec.skip_conv_3, dec.skip_conv_4]
            for i, blk in enumerate(dec.up_blocks):
                h = blk(h + convs[i](skips[::-1][i] * dec.gamma), None)
            return dec.conv_out(dec.conv_act(dec.conv_norm_out(h)))

        def unet(z):
            return self.unet(z, self.t, encoder_hidden_states=self.emb, return_dict=False)[0]

        disable_env = os.environ.get("TORCH_COMPILE_DISABLE")
        has_cl = shutil.which("cl") is not None
        has_triton = importlib.util.find_spec("triton") is not None
        win_no_inductor = (
            sys.platform == "win32"
            and disable_env != "0"
            and (not has_cl or (self.dev.type == "cuda" and not has_triton))
        )
        if disable_env == "1" or win_no_inductor:
            log.info(
                "Skipping torch.compile in DifixRefiner (TORCH_COMPILE_DISABLE=%r, platform=%s, cl=%s, triton=%s); using eager mode",
                disable_env,
                sys.platform,
                has_cl,
                has_triton,
            )
            if (
                self.dev.type == "cuda"
                and self.dtype == torch.float16
                and os.environ.get("RV_DIFIX_NHWC", "1") == "1"
                and os.environ.get("RV_NO_CUDA_KERNELS", "0") != "1"
            ):
                from kineticworld.native.cuda_nhwc_gn import install_nhwc_groupnorm

                n_rep = install_nhwc_groupnorm(self.vae) + install_nhwc_groupnorm(self.unet)
                if n_rep > 0:
                    self.vae.to(memory_format=torch.channels_last)
                    self.unet.to(memory_format=torch.channels_last)
                    self._nhwc = True
            self._enc, self._dec, self._unet = encode, decode, unet
        else:
            self._enc = torch.compile(encode, dynamic=False)
            self._dec = torch.compile(decode, dynamic=False)
            self._unet = torch.compile(unet, dynamic=False)

    @torch.inference_mode()
    def fix(self, img: torch.Tensor, ref: torch.Tensor | None = None) -> torch.Tensor:
        """img 1 x 3 x h x w in [0, 1] (h, w multiples of 8) -> same. ref (difix_ref only): 1 x 3 x h x w reference
        view (clean image of the same scene); the model attends to it jointly."""
        from kineticworld.runtime.system.thermal import ensure_headroom

        if os.environ.get("RV_THERMAL", "1") != "0":
            ensure_headroom(15.0)  # start each burst with GPU thermal headroom
        if self.trt is not None:  # TensorRT engines (W62)
            m, skips = self._enc((img * 2 - 1).to(self.dtype))
            z = m * self.sf
            eps = self.trt["unet"](z=z)["eps"]
            z0 = (z - self.s1a * eps.float()) / self.sa
            out = self.trt["dec"](
                z=z0 / self.sf, s0=skips[0], s1=skips[1], s2=skips[2], s3=skips[3]
            )["img"]
            return ((out.float() + 1) / 2).clamp(0, 1)
        if self.fast:
            if self.dev.type == "cuda":
                from torch.nn.attention import SDPBackend, sdpa_kernel

                with sdpa_kernel(
                    [
                        SDPBackend.CUDNN_ATTENTION,
                        SDPBackend.FLASH_ATTENTION,
                        SDPBackend.EFFICIENT_ATTENTION,
                    ]
                ):
                    x_in = (img * 2 - 1).to(self.dtype)
                    if getattr(self, "_nhwc", False):
                        x_in = x_in.contiguous(memory_format=torch.channels_last)
                    m, skips = self._enc(x_in)
                    z = m * self.sf
                    z0 = (z - self.s1a * self._unet(z)) / self.sa
                    return ((self._dec(z0 / self.sf, skips).float() + 1) / 2).clamp(0, 1)
            x_in = (img * 2 - 1).to(self.dtype)
            m, skips = self._enc(x_in)
            z = m * self.sf
            z0 = (z - self.s1a * self._unet(z)) / self.sa
            return ((self._dec(z0 / self.sf, skips).float() + 1) / 2).clamp(0, 1)
        if self.ref:
            img = torch.cat([img, img if ref is None else ref])
        x = (img * 2 - 1).to(self.dtype)
        z = (
            self.vae.encode(x).latent_dist.mode() * self.sf
        )  # deterministic (no sampling) = temporally stable
        eps = self.unet(
            z,
            self.t.expand(len(z)),
            encoder_hidden_states=self.emb.expand(len(z), -1, -1),
            return_dict=False,
        )[0]
        z0 = (z - self.s1a * eps) / self.sa
        self.vae.decoder.incoming_skip_acts = [a[:1] for a in self.vae.encoder.current_down_blocks]
        out = self.vae.decode(z0[:1] / self.sf, return_dict=False)[
            0
        ]  # only the target view is decoded
        return ((out.float() + 1) / 2).clamp(0, 1)

    @torch.inference_mode()
    def __call__(
        self,
        img: torch.Tensor,
        observed: torch.Tensor | None = None,
        feather: int = 9,
        ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """img H x W x 3 (0..1, GPU), observed H x W (1 = keep the input pixel) or None (whole image fixed),
        ref H' x W' x 3 reference view for difix_ref (e.g. the previous output) or None."""
        H, W = img.shape[:2]
        x = img.permute(2, 0, 1)[None].to(
            self.dtype if (self.fast and self.dev.type == "cuda") else torch.float32
        )
        if H != self.h or W != self.w:
            x = F.interpolate(x, size=(self.h, self.w), mode="area")
        r = (
            None
            if ref is None
            else F.interpolate(
                ref.permute(2, 0, 1)[None].to(x.dtype), size=(self.h, self.w), mode="area"
            )
        )
        out = self.fix(x, r)
        if H != self.h or W != self.w:
            out = F.interpolate(out, size=(H, W), mode="bicubic", align_corners=False)
        out = out[0].permute(1, 2, 0).clamp(0, 1)
        return blend_observed(img, out, observed, feather)

    def close(self) -> None:
        """Release module and closure references cleanly to break cyclic GC holds on CUDA tensors."""
        self._enc = None
        self._dec = None
        self._unet = None
        self.vae = None
        self.unet = None
        self.trt = None
