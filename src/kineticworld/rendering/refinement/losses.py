"""Shared adversarial and perceptual training losses for render-repair generators."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchDisc(nn.Module):
    """Patch discriminator with spectral norm: judges local realism (sharp, photo-like texture)."""

    def __init__(self, cin: int = 3, ch: int = 64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(cin, ch, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch, ch * 2, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)),
            nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 4, ch * 8, 4, 1, 1)),
            nn.LeakyReLU(0.2),
            sn(nn.Conv2d(ch * 8, 1, 4, 1, 1)),
        )

    def forward(self, x):
        return self.net(x * 2 - 1)


class DinoPerceptual(nn.Module):
    """Perceptual distance on frozen DINOv2-S features (Apache-2.0 weights), several layers."""

    def __init__(self, layers=(3, 6, 9, 12)):
        super().__init__()
        from transformers import AutoModel

        self.net = AutoModel.from_pretrained("facebook/dinov2-small").eval().requires_grad_(False)
        self.layers = layers
        self.register_buffer(
            "mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False
        )

    def feats(self, x):
        hs = self.net(
            pixel_values=(x - self.mean) / self.std, output_hidden_states=True
        ).hidden_states
        return [F.normalize(hs[i][:, 1:], dim=-1) for i in self.layers]

    def forward(self, pred, target):
        """Sides must be multiples of 14."""
        with torch.no_grad():
            ft = self.feats(target)
        return sum((a - b).abs().mean() for a, b in zip(self.feats(pred), ft)) / len(self.layers)
