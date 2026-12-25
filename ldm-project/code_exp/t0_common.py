#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared helpers for T0-3/T0-4/T0-5 Phase-0 diagnostics."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler
from scipy.linalg import sqrtm

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DIFFUSION_DIR = PROJECT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "stage1_eval"))

from quick_mech import (  # noqa: E402
    KL_SCALE, VQ_SCALE, encode_raw, load_stage1, setup_ldm_paths,
    load_val_images, batch_to_tensor,
)
from models import build_unet  # noqa: E402
from eval_metrics import _build_inception, INCEPTION_MEAN, INCEPTION_STD  # noqa: E402


def load_unet(path: Path, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["ema_state_dict"] if isinstance(ck, dict) and "ema_state_dict" in ck else ck
    unet = build_unet("ldm4").to(device)
    missing, unexpected = unet.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"load_state_dict missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    unet.eval()
    return unet, ck


def make_sched(name: str):
    base = DDPMScheduler(
        num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
        beta_schedule="linear", prediction_type="epsilon", clip_sample=False,
    )
    if name == "ddim":
        return DDIMScheduler.from_config(base.config), base
    if name == "dpmsolver++":
        return DPMSolverMultistepScheduler.from_config(
            base.config, algorithm_type="dpmsolver++", solver_order=2
        ), base
    return base, base


@torch.inference_mode()
def generate_latents(unet, sampler: str, steps: int, n: int, seed: int,
                     batch_size: int, device: torch.device, shape=(3, 32, 32)):
    sched, _ = make_sched(sampler)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    out = []
    done = 0
    while done < n:
        bs = min(batch_size, n - done)
        sched.set_timesteps(steps, device=device)
        x = torch.randn((bs, *shape), generator=gen, device=device, dtype=torch.float32)
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet(x, t).sample
            x = sched.step(eps.float(), t, x).prev_sample
        out.append(x.cpu())
        done += bs
    return torch.cat(out, 0)


@torch.inference_mode()
def encode_images(stage1, imgs_u8: np.ndarray, n: int, device: torch.device,
                  batch_size: int = 64):
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = batch_to_tensor(imgs_u8, start, end, device)
        x = x * 2.0 - 1.0
        h = encode_raw(stage1, x)
        chunks.append(h.detach().float().cpu().numpy())
    return np.concatenate(chunks, 0)


@torch.inference_mode()
def decode_latents(stage1, lat_scaled: np.ndarray, sf: float, quantize: bool,
                   device: torch.device, batch_size: int = 16, return_01: bool = True):
    out = []
    for start in range(0, len(lat_scaled), batch_size):
        z = torch.from_numpy(lat_scaled[start:start + batch_size]).to(device).float()
        raw = z / sf
        if stage1.kind == "vq" and quantize:
            raw, _, _ = stage1.quantize(raw)
        rec = stage1.decode(raw)
        if return_01:
            rec = rec.clamp(-1.0, 1.0) * 0.5 + 0.5
        out.append(rec.detach().float().cpu())
    return torch.cat(out, 0)


def quantize_and_error(stage1, lat_scaled: np.ndarray, sf: float, device: torch.device,
                       batch_size: int = 16):
    """Return quantized scaled latents and per-sample relative/absolute errors."""
    q_all, abs_err, rel_err = [], [], []
    for start in range(0, len(lat_scaled), batch_size):
        z = torch.from_numpy(lat_scaled[start:start + batch_size]).to(device).float()
        q, _, _ = stage1.quantize(z / sf)
        q_s = q * sf
        r = z - q_s
        q_all.append(q_s.cpu().numpy())
        abs_err.append(r.square().mean(dim=(1, 2, 3)).cpu().numpy())
        rel_err.append((r.square().mean(dim=(1, 2, 3)) / z.square().mean(dim=(1, 2, 3)).clamp_min(1e-12)).cpu().numpy())
    return np.concatenate(q_all, 0), np.concatenate(abs_err), np.concatenate(rel_err)


@torch.inference_mode()
def inception_features(imgs01: torch.Tensor, inception, device: torch.device, batch_size: int = 64):
    mean = torch.tensor(INCEPTION_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(INCEPTION_STD, device=device).view(1, 3, 1, 1)
    feats = []
    for start in range(0, len(imgs01), batch_size):
        x = imgs01[start:start + batch_size].to(device).float().clamp(0, 1)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        f = inception(x)
        feats.append(f.float().cpu().numpy())
    return np.concatenate(feats, 0)


def build_inception(device: torch.device):
    return _build_inception(device)


def fid_decomp(real_feats: np.ndarray, fake_feats: np.ndarray):
    f1 = np.asarray(real_feats, dtype=np.float64)
    f2 = np.asarray(fake_feats, dtype=np.float64)
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1 = np.cov(f1, rowvar=False)
    s2 = np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    mean_term = float(diff @ diff)
    covmean = sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    cov_term = float(np.trace(s1 + s2 - 2.0 * covmean))
    return {"fid": mean_term + cov_term, "mean_term": mean_term, "cov_term": cov_term}


def fit_whiten(real_scaled: np.ndarray):
    """Per-spatial-position 3x3 channel whitening, fitted on real latents."""
    X = real_scaled.transpose(0, 2, 3, 1).reshape(-1, 3).astype(np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(len(X) - 1, 1)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-8, None)
    W = (evecs @ np.diag(evals ** -0.5) @ evecs.T).astype(np.float32)
    W_inv = (evecs @ np.diag(evals ** 0.5) @ evecs.T).astype(np.float32)
    return mu.astype(np.float32), W, W_inv


def whiten_torch(z: torch.Tensor, mu, W, device):
    mu_t = torch.from_numpy(mu).to(device).view(1, 3, 1, 1)
    W_t = torch.from_numpy(W).to(device)
    return torch.einsum("ij,njhw->nihw", W_t, z.to(device) - mu_t)


def unwhiten_torch(z: torch.Tensor, mu, W_inv, device):
    mu_t = torch.from_numpy(mu).to(device).view(1, 3, 1, 1)
    W_t = torch.from_numpy(W_inv).to(device)
    return torch.einsum("ij,njhw->nihw", W_t, z.to(device)) + mu_t


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2), flush=True)
