#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Matched-parameter UNet2DModel architectures for LDM-4, LDM-8, and Pixel-DDPM (LDM-1),
plus clean EMA helper."""
from __future__ import annotations

import copy
import torch
import torch.nn as nn
from diffusers import UNet2DModel


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_unet(arch: str) -> UNet2DModel:
    """Build parameter-matched (~55M-60M) UNet2DModel architectures:
      - ldm4  : 32x32x3  (Attn at 16x16 and 8x8)
      - ldm8  : 16x16x4  (Attn at 16x16 and 8x8)
      - pixel : 128x128x3 (Attn STRICTLY at 16x16 and 8x8 ONLY; zero high-res OOM)
    """
    if arch == "ldm4":
        return UNet2DModel(
            sample_size=32,
            in_channels=3,
            out_channels=3,
            layers_per_block=2,
            block_out_channels=(128, 256, 384, 384),
            down_block_types=(
                "DownBlock2D",      # 32 -> 16
                "AttnDownBlock2D",  # 16 -> 8
                "AttnDownBlock2D",  # 8 -> 4
                "DownBlock2D",      # 4
            ),
            up_block_types=(
                "UpBlock2D",        # 4 -> 8
                "AttnUpBlock2D",    # 8 -> 16
                "AttnUpBlock2D",    # 16 -> 32
                "UpBlock2D",        # 32
            ),
            attention_head_dim=64,
        )
    elif arch == "ldm8":
        return UNet2DModel(
            sample_size=16,
            in_channels=4,
            out_channels=4,
            layers_per_block=2,
            block_out_channels=(256, 384, 384),
            down_block_types=(
                "AttnDownBlock2D",  # 16 -> 8
                "AttnDownBlock2D",  # 8 -> 4
                "DownBlock2D",      # 4
            ),
            up_block_types=(
                "UpBlock2D",        # 4 -> 8
                "AttnUpBlock2D",    # 8 -> 16
                "AttnUpBlock2D",    # 16
            ),
            attention_head_dim=64,
        )
    elif arch == "pixel":
        return UNet2DModel(
            sample_size=128,
            in_channels=3,
            out_channels=3,
            layers_per_block=2,
            block_out_channels=(64, 64, 128, 256, 384, 384),
            down_block_types=(
                "DownBlock2D",      # 128 -> 64
                "DownBlock2D",      # 64 -> 32
                "DownBlock2D",      # 32 -> 16
                "AttnDownBlock2D",  # 16 -> 8
                "AttnDownBlock2D",  # 8 -> 4
                "DownBlock2D",      # 4
            ),
            up_block_types=(
                "UpBlock2D",        # 4 -> 8
                "AttnUpBlock2D",    # 8 -> 16
                "AttnUpBlock2D",    # 16 -> 32
                "UpBlock2D",        # 32 -> 64
                "UpBlock2D",        # 64 -> 128
                "UpBlock2D",        # 128
            ),
            attention_head_dim=64,
        )
    else:
        raise ValueError(f"Unknown arch: {arch}")


class EMAHelper:
    """Exponential Moving Average of model parameters with smooth warmup ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach().to(v.dtype), alpha=1.0 - d)
            else:
                v.copy_(msd[k])

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, sd: dict) -> None:
        self.shadow.load_state_dict(sd)
