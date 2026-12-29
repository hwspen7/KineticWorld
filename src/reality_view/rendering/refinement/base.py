"""Shared abstractions and helpers for render-repair / refinement models."""

from __future__ import annotations

import importlib.util
import sys
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F


@runtime_checkable
class Refiner(Protocol):
    """Common call contract for one-step render repair / refinement passes."""

    def __call__(
        self,
        img: torch.Tensor,
        observed: torch.Tensor | None = None,
        feather: int = 9,
        ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Refine an H x W x 3 RGB tensor in [0, 1], optionally preserving `observed` pixels."""
        ...


def blend_observed(
    img: torch.Tensor,
    out: torch.Tensor,
    observed: torch.Tensor | None,
    feather: int = 9,
) -> torch.Tensor:
    """Blend repaired `out` with original `img`, keeping eroded+feathered `observed` pixels."""
    if observed is None:
        return out
    m = observed[None, None].float()
    m = -F.max_pool2d(-m, feather, 1, feather // 2)
    m = F.avg_pool2d(m, feather, 1, feather // 2)[0, 0, ..., None]
    return img * m + out * (1 - m)


class MultiViewSelfAttn:
    """Self-attention wrapper running jointly over all views of a sample ((b v) n d -> b (v n) d)."""

    def __init__(self, base, views: int = 2):
        self.base = base
        self.v = views

    def __call__(
        self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kw
    ):
        bv, n, d = hidden_states.shape
        h = hidden_states.reshape(bv // self.v, self.v * n, d)
        out = self.base(attn, h, encoder_hidden_states, attention_mask, temb, **kw)
        return out.reshape(bv, n, d)


def load_difix_components(
    device: torch.device,
    model: str = "nvidia/difix_ref",
    prompt: str = "remove degradation",
    timestep: int = 199,
    dtype: torch.dtype | None = None,
    local_files_only: bool = True,
):
    """Load Difix / Difix-Ref VAE (with skip connections), UNet, prompt embedding, and alpha_cumprod terms."""
    import diffusers.loaders as dl
    from diffusers import DDPMScheduler, UNet2DConditionModel
    from diffusers.loaders.peft import PeftAdapterMixin
    from huggingface_hub import snapshot_download
    from transformers import CLIPTextModel, CLIPTokenizer

    root = snapshot_download(model, local_files_only=local_files_only)
    if not hasattr(dl, "FromOriginalVAEMixin"):  # renamed in newer diffusers
        dl.FromOriginalVAEMixin = dl.FromOriginalModelMixin
    spec = importlib.util.spec_from_file_location(
        "difix_autoencoder_kl", f"{root}/vae/autoencoder_kl.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["difix_autoencoder_kl"] = mod
    spec.loader.exec_module(mod)
    vae_cls = (
        mod.AutoencoderKL
        if hasattr(mod.AutoencoderKL, "add_adapter")
        else type("DifixAutoencoderKL", (mod.AutoencoderKL, PeftAdapterMixin), {})
    )
    vae = vae_cls.from_pretrained(root, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(root, subfolder="unet")
    if dtype is not None:
        vae = vae.to(device, dtype).eval()
        unet = unet.to(device, dtype)
    else:
        vae = vae.to(device).eval()
        unet = unet.to(device)
    tok = CLIPTokenizer.from_pretrained(root, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(root, subfolder="text_encoder").to(device).eval()
    ids = tok(
        [prompt],
        padding="max_length",
        max_length=tok.model_max_length,
        truncation=True,
        return_tensors="pt",
    ).input_ids.to(device)
    with torch.no_grad():
        emb = te(ids)[0]
    if dtype is not None:
        emb = emb.to(dtype)
    del te
    sch = DDPMScheduler.from_pretrained(root, subfolder="scheduler")
    a = sch.alphas_cumprod[timestep]
    return root, vae, unet, emb, float(a.sqrt()), float((1 - a).sqrt())
