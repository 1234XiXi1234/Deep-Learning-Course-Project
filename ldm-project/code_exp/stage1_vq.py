#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Standalone CompVis LDM Stage 1 (VQ / KL) Autoencoder loader & decoder.

Exact architectural match to CompVis/latent-diffusion + taming-transformers
without requiring legacy pytorch_lightning / omegaconf dependencies.
Supports:
  - Loading official vq-f4 / vq-f8 / kl-f4 / kl-f8 model.ckpt with strict key check
  - Decoding pre-cached scaled latents (z_scaled -> z_scaled / scale_factor -> quantize -> decode)
  - Freezing encoder + quant_conv + quantize for Decoder-only Finetuning
"""
from __future__ import annotations

import re
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def install_lightning_stub() -> None:
    if "pytorch_lightning" not in sys.modules:
        pkg = types.ModuleType("pytorch_lightning")
        pkg.__path__ = []
        sys.modules["pytorch_lightning"] = pkg
    if "pytorch_lightning.callbacks" not in sys.modules:
        cbpkg = types.ModuleType("pytorch_lightning.callbacks")
        cbpkg.__path__ = []
        sys.modules["pytorch_lightning.callbacks"] = cbpkg
        sys.modules["pytorch_lightning"].callbacks = cbpkg
    name = "pytorch_lightning.callbacks.model_checkpoint"
    if name in sys.modules:
        return

    class ModelCheckpoint:
        pass

    ModelCheckpoint.__module__ = name
    ModelCheckpoint.__qualname__ = "ModelCheckpoint"
    mod = types.ModuleType(name)
    mod.__path__ = []
    mod.ModelCheckpoint = ModelCheckpoint
    sys.modules[name] = mod
    sys.modules["pytorch_lightning.callbacks"].model_checkpoint = mod
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([ModelCheckpoint])


def load_ckpt_state_dict(path: Path) -> dict:
    install_lightning_stub()
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt


def _norm(in_channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=32, num_channels=in_channels, eps=1e-6, affine=True)


class Upsample(nn.Module):
    def __init__(self, in_channels: int, with_conv: bool = True):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        if self.with_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels: int, with_conv: bool = True):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.with_conv:
            x = F.pad(x, (0, 1, 0, 1), mode="constant", value=0)
            x = self.conv(x)
        else:
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
        return x


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int | None = None,
                 conv_shortcut: bool = False, dropout: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = _norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.norm2 = _norm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        if in_channels != out_channels:
            if conv_shortcut:
                self.conv_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
            else:
                self.nin_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.in_channels = in_channels
        self.norm = _norm(in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_ = self.norm(x)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w).permute(0, 2, 1)  # [b, hw, c]
        k = k.reshape(b, c, h * w)                   # [b, c, hw]
        w_ = torch.bmm(q, k) * (c ** -0.5)
        w_ = F.softmax(w_, dim=2)
        v = v.reshape(b, c, h * w)
        h_ = torch.bmm(v, w_.permute(0, 2, 1)).reshape(b, c, h, w)
        return x + self.proj_out(h_)


class Encoder(nn.Module):
    def __init__(self, *, ch: int, out_ch: int, ch_mult: list[int], num_res_blocks: int,
                 attn_resolutions: list[int], dropout: float = 0.0, resamp_with_conv: bool = True,
                 in_channels: int = 3, resolution: int = 256, z_channels: int = 3,
                 double_z: bool = False, has_mid_attn: bool = True, **ignore):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.conv_in = nn.Conv2d(in_channels, ch, kernel_size=3, stride=1, padding=1)

        curr_res = resolution
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(num_res_blocks):
                block.append(ResnetBlock(block_in, block_out, dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res //= 2
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(block_in, block_in, dropout=dropout)
        if has_mid_attn:
            self.mid.attn_1 = AttnBlock(block_in)
        else:
            self.mid.attn_1 = nn.Identity()
        self.mid.block_2 = ResnetBlock(block_in, block_in, dropout=dropout)

        self.norm_out = _norm(block_in)
        self.conv_out = nn.Conv2d(block_in, 2 * z_channels if double_z else z_channels,
                                  kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(x)
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
            if i_level != self.num_resolutions - 1:
                h = self.down[i_level].downsample(h)
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class Decoder(nn.Module):
    def __init__(self, *, ch: int, out_ch: int, ch_mult: list[int], num_res_blocks: int,
                 attn_resolutions: list[int], dropout: float = 0.0, resamp_with_conv: bool = True,
                 in_channels: int = 3, resolution: int = 256, z_channels: int = 3,
                 has_mid_attn: bool = True, **ignore):
        super().__init__()
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        block_in = ch * ch_mult[self.num_resolutions - 1]
        curr_res = resolution // (2 ** (self.num_resolutions - 1))

        self.conv_in = nn.Conv2d(z_channels, block_in, kernel_size=3, stride=1, padding=1)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(block_in, block_in, dropout=dropout)
        if has_mid_attn:
            self.mid.attn_1 = AttnBlock(block_in)
        else:
            self.mid.attn_1 = nn.Identity()
        self.mid.block_2 = ResnetBlock(block_in, block_in, dropout=dropout)

        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(num_res_blocks + 1):
                block.append(ResnetBlock(block_in, block_out, dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res *= 2
            self.up.insert(0, up)

        self.norm_out = _norm(block_in)
        self.conv_out = nn.Conv2d(block_in, out_ch, kernel_size=3, stride=1, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        h = self.mid.block_1(h)
        h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)
        return self.conv_out(F.silu(self.norm_out(h)))


class VectorQuantizer2(nn.Module):
    def __init__(self, n_e: int, e_dim: int, beta: float = 0.25):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.beta = beta
        self.embedding = nn.Embedding(n_e, e_dim)

    def forward(self, z: torch.Tensor):
        # z: [B, C, H, W] — compute L2 distances in fp32 for exact codebook lookup under bf16 autocast
        in_dtype = z.dtype
        z_perm = z.float().permute(0, 2, 3, 1).contiguous()
        z_flat = z_perm.view(-1, self.e_dim)
        emb = self.embedding.weight.float()
        d = (
            torch.sum(z_flat ** 2, dim=1, keepdim=True)
            + torch.sum(emb ** 2, dim=1)
            - 2.0 * torch.matmul(z_flat, emb.t())
        )
        min_idx = torch.argmin(d, dim=1)
        z_q = F.embedding(min_idx, emb).view(z_perm.shape)
        # straight-through estimator
        z_q = z_perm + (z_q - z_perm).detach()
        z_q = z_q.permute(0, 3, 1, 2).contiguous().to(in_dtype)
        return z_q, None, min_idx


def infer_config(sd: dict) -> tuple[str, dict, int, int | None]:
    kind = "vq" if "quantize.embedding.weight" in sd else "kl"
    ch = int(sd["encoder.conv_in.weight"].shape[0])
    enc_levels = sorted(
        {int(re.search(r"encoder\.down\.(\d+)", k).group(1))
         for k in sd if re.search(r"encoder\.down\.(\d+)", k)}
    )
    ch_mult, attn_res, nblocks = [], [], []
    for lv in enc_levels:
        blocks = sorted(
            {int(re.search(rf"encoder\.down\.{lv}\.block\.(\d+)", k).group(1))
             for k in sd if re.search(rf"encoder\.down\.{lv}\.block\.(\d+)", k)}
        )
        nblocks.append(len(blocks))
        outch = int(sd[f"encoder.down.{lv}.block.{blocks[-1]}.conv1.weight"].shape[0])
        ch_mult.append(outch // ch)
        if any(k.startswith(f"encoder.down.{lv}.attn.") for k in sd):
            attn_res.append(256 // (2 ** lv))
    has_mid_attn = any(k.startswith("encoder.mid.attn_1.") for k in sd)

    if kind == "vq":
        n_embed, embed_dim = (int(v) for v in sd["quantize.embedding.weight"].shape)
        z_channels = int(sd["encoder.conv_out.weight"].shape[0])
    else:
        n_embed = None
        embed_dim = int(sd["post_quant_conv.weight"].shape[0])
        z_channels = int(sd["encoder.conv_out.weight"].shape[0]) // 2

    ddconfig = {
        "double_z": kind == "kl",
        "z_channels": z_channels,
        "resolution": 256,
        "in_channels": int(sd["encoder.conv_in.weight"].shape[1]),
        "out_ch": int(sd["decoder.conv_out.weight"].shape[0]),
        "ch": ch,
        "ch_mult": ch_mult,
        "num_res_blocks": nblocks[0],
        "attn_resolutions": attn_res,
        "dropout": 0.0,
        "has_mid_attn": has_mid_attn,
    }
    return kind, ddconfig, embed_dim, n_embed


class Stage1Model(nn.Module):
    def __init__(self, kind: str, ddconfig: dict, embed_dim: int, n_embed: int | None = None):
        super().__init__()
        self.kind = kind
        self.embed_dim = embed_dim
        self.ddconfig = ddconfig
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        if kind == "kl":
            self.quant_conv = nn.Conv2d(2 * ddconfig["z_channels"], 2 * embed_dim, 1)
            self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        else:
            assert n_embed is not None
            self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
            self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
            self.quantize = VectorQuantizer2(n_embed, embed_dim, beta=0.25)

    def encode_pre_quant(self, x: torch.Tensor) -> torch.Tensor:
        """Matches build_latents.py: continuous h = quant_conv(encoder(x)) for VQ, mean for KL."""
        h = self.quant_conv(self.encoder(x))
        if self.kind == "kl":
            mean, _ = h.chunk(2, dim=1)
            return mean
        return h

    def decode_from_pre_quant(self, h: torch.Tensor) -> torch.Tensor:
        """Matches official LDM VQModelInterface.decode: quantize(h) -> post_quant_conv -> decoder."""
        if self.kind == "vq":
            z_q, _, _ = self.quantize(h)
        else:
            z_q = h
        return self.decoder(self.post_quant_conv(z_q))

    def decode_scaled(self, z_scaled: torch.Tensor, scale_factor: float) -> torch.Tensor:
        return self.decode_from_pre_quant(z_scaled / scale_factor)

    def freeze_for_decoder_finetune(self) -> list[nn.Parameter]:
        """Freeze encoder + quant_conv + quantize; unfreeze ONLY post_quant_conv + decoder."""
        for p in self.parameters():
            p.requires_grad_(False)
        self.encoder.eval()
        self.quant_conv.eval()
        if hasattr(self, "quantize"):
            self.quantize.eval()
        trainable = []
        for mod in (self.post_quant_conv, self.decoder):
            mod.train()
            for p in mod.parameters():
                p.requires_grad_(True)
                trainable.append(p)
        return trainable

    def load_finetuned_decoder(self, path: Path) -> None:
        sd = torch.load(path, map_location="cpu", weights_only=True)
        self.post_quant_conv.load_state_dict(sd["post_quant_conv"])
        self.decoder.load_state_dict(sd["decoder"])


def load_stage1(ckpt_path: str | Path, device: torch.device | str = "cuda") -> Stage1Model:
    sd = load_ckpt_state_dict(Path(ckpt_path))
    kind, ddconfig, embed_dim, n_embed = infer_config(sd)
    model = Stage1Model(kind, ddconfig, embed_dim, n_embed)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_unexpected = [k for k in unexpected if not k.startswith("loss.")]
    if missing or bad_unexpected:
        raise RuntimeError(f"State dict mismatch! missing={missing[:10]}, unexpected={bad_unexpected[:10]}")
    return model.to(device).eval()
