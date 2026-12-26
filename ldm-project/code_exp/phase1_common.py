#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Zero-confounding shared primitives for LDM KL-f4 vs VQ-f4 Causal Audit (Phase 1).

Enforces docs/07 §6 & A800_Phase1_交接方案_20261226.md invariants:
  - Pure FP32 Stage-1 encoding (NO bf16 autocast, TF32 disabled during encode)
  - Exact float64 3x3 ZCA whitening with hard pre-training assertions
  - Exact FID mean/cov decomposition + Unbiased KID x1e3 + Precision/Recall (k=3)
  - Full 13-field standard evaluation record schema
  - Deterministic seed=999 10-bin t-bucket Train 3k vs Val 3k loss audit
"""
from __future__ import annotations

import io
import json
import math
import os
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.linalg import sqrtm
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler

import sys
_STAGE1_EVAL_DIR = Path(__file__).resolve().parent.parent / "stage1_eval"
if _STAGE1_EVAL_DIR.is_dir() and str(_STAGE1_EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(_STAGE1_EVAL_DIR))
import eval_metrics

EVAL_SEEDS_3: tuple[int, int, int] = (42, 123, 819)
EVAL_SAMPLERS_FULL: tuple[tuple[str, int], ...] = (
    ("ddim", 50),
    ("dpmsolver++", 10),
    ("dpmsolver++", 20),
    ("dpmsolver++", 50),
    ("dpmsolver++", 100),
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_image_grid(imgs_m11: torch.Tensor, out_path: Path, nrow: int = 4) -> None:
    x = ((imgs_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().cpu().numpy()
    n, _, h, w = x.shape
    ncol = math.ceil(n / nrow)
    canvas = np.zeros((ncol * h, nrow * w, 3), dtype=np.uint8)
    for idx in range(n):
        r, c = divmod(idx, nrow)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = x[idx].transpose(1, 2, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)


def load_images_from_dir_or_zip(split_file: Path, data_dir: Path, max_n: int = 0) -> torch.Tensor:
    names = [l.strip() for l in split_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_n > 0:
        names = names[:max_n]
    img_dir = data_dir / "celebahq_128"
    zip_path = data_dir / "celebahq_128.zip"
    t0 = time.time()
    arr = np.empty((len(names), 3, 128, 128), dtype=np.uint8)
    if img_dir.is_dir():
        log(f"Loading {len(names)} images from directory {img_dir}...")
        for i, n in enumerate(names):
            with Image.open(img_dir / n) as im:
                arr[i] = np.asarray(im.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
    elif zip_path.is_file():
        log(f"Loading {len(names)} images directly from {zip_path} (zero extraction)...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            znames = set(zf.namelist())
            prefix = "celebahq_128/" if f"celebahq_128/{names[0]}" in znames else ""
            for i, n in enumerate(names):
                with Image.open(io.BytesIO(zf.read(prefix + n))) as im:
                    arr[i] = np.asarray(im.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
    else:
        raise FileNotFoundError(f"Neither {img_dir} nor {zip_path} exists!")
    log(f"Loaded {len(names)} images into RAM in {time.time() - t0:.1f}s ({arr.nbytes / 1e9:.2f} GB)")
    return torch.from_numpy(arr)


def get_or_cache_val_inception_feats(
    val_split: Path,
    data_dir: Path,
    cache_path: Path,
    torch_home: Path,
    device: torch.device,
) -> tuple[np.ndarray, torch.nn.Module]:
    inception = eval_metrics._build_inception(device, torch_home)
    if cache_path.is_file():
        arr = np.load(cache_path)
        log(f"Loaded cached val InceptionV3 features {tuple(arr.shape)} from {cache_path}")
        return arr, inception
    val_u8 = load_images_from_dir_or_zip(val_split, data_dir)
    mean = torch.tensor(eval_metrics.INCEPTION_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(eval_metrics.INCEPTION_STD, device=device).view(1, 3, 1, 1)
    log(f"Caching InceptionV3 features for {len(val_u8)} real val images -> {cache_path}")
    feats = []
    with torch.inference_mode():
        for s in range(0, len(val_u8), 64):
            x = val_u8[s:s + 64].to(device, non_blocking=True).float() / 255.0
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            feats.append(inception(x).float().cpu().numpy())
    arr = np.concatenate(feats, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr, inception


@torch.inference_mode()
def encode_images_fp32(
    stage1: nn.Module,
    imgs_u8: torch.Tensor,
    device: torch.device,
    *,
    return_moments: bool = False,
    batch_size: int = 128,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """STRICT pure FP32 Stage-1 encoding (ZERO bf16 autocast, TF32 temporarily disabled)."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        stage1.float().eval().to(device)
        n = len(imgs_u8)
        out_mean = None
        out_std = None
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            x = imgs_u8[s:e].to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
            if return_moments:
                mu, std = stage1.encode_kl_moments(x)
                mu_cpu = mu.float().cpu()
                std_cpu = std.float().cpu()
                if out_mean is None:
                    out_mean = torch.empty((n, *mu_cpu.shape[1:]), dtype=torch.float32)
                    out_std = torch.empty((n, *std_cpu.shape[1:]), dtype=torch.float32)
                out_mean[s:e].copy_(mu_cpu)
                out_std[s:e].copy_(std_cpu)
            else:
                z = stage1.encode_pre_quant(x).float().cpu()
                if out_mean is None:
                    out_mean = torch.empty((n, *z.shape[1:]), dtype=torch.float32)
                out_mean[s:e].copy_(z)
        if return_moments:
            return out_mean, out_std
        return out_mean
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm
        torch.backends.cudnn.allow_tf32 = prev_cudnn


# ---------------------------------------------------------------------------
# Exact float64 3x3 ZCA whitening (docs/07 §6.1 #2)
# ---------------------------------------------------------------------------
def fit_zca_float64(z_raw_train: torch.Tensor, eps: float = 1e-6) -> dict[str, Any]:
    """Fit reversible 3x3 ZCA whitening on [N, C, H, W] FP32 latents in float64."""
    assert z_raw_train.ndim == 4 and z_raw_train.shape[1] == 3, f"Expected [N,3,H,W], got {tuple(z_raw_train.shape)}"
    z_flat = z_raw_train.permute(0, 2, 3, 1).reshape(-1, 3).double()
    mu = z_flat.mean(dim=0)
    xc = z_flat - mu
    cov = (xc.T @ xc) / (z_flat.shape[0] - 1)
    eigvals, eigvecs = torch.linalg.eigh(cov)
    if float(eigvals.min().item()) <= 0.0:
        raise RuntimeError(f"Non-positive covariance eigenvalue in ZCA fit: {eigvals.tolist()}")
    W_64 = eigvecs @ torch.diag((eigvals + eps).rsqrt()) @ eigvecs.T
    W_inv_64 = eigvecs @ torch.diag((eigvals + eps).sqrt()) @ eigvecs.T
    return {
        "mu": mu.float(),
        "W": W_64.float(),
        "W_inv": W_inv_64.float(),
        "eigvals": eigvals.tolist(),
        "cov_raw": cov.tolist(),
        "eps": float(eps),
    }


def whiten_zca(z: torch.Tensor, zca: dict[str, Any]) -> torch.Tensor:
    mu = zca["mu"].to(device=z.device, dtype=torch.float32).view(1, 3, 1, 1)
    W = zca["W"].to(device=z.device, dtype=torch.float32)
    return torch.einsum("ij,njhw->nihw", W, z.float() - mu)


def unwhiten_zca(zt: torch.Tensor, zca: dict[str, Any]) -> torch.Tensor:
    mu = zca["mu"].to(device=zt.device, dtype=torch.float32).view(1, 3, 1, 1)
    W_inv = zca["W_inv"].to(device=zt.device, dtype=torch.float32)
    return torch.einsum("ij,njhw->nihw", W_inv, zt.float()) + mu


@torch.inference_mode()
def verify_zca_and_roundtrip(
    z_raw_train: torch.Tensor,
    z_white_train: torch.Tensor,
    zca: dict[str, Any],
    stage1: nn.Module,
    gt_imgs_u8_16: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Hard pre-training assertions required by docs/07 §6.1 #2."""
    I3 = torch.eye(3, dtype=torch.float32)
    inv_err = float((zca["W_inv"] @ zca["W"] - I3).abs().max().item())
    if inv_err >= 1e-5:
        raise RuntimeError(f"ZCA inverse check failed: |W_inv @ W - I|_max = {inv_err:.3e} >= 1e-5")

    wf = z_white_train.permute(0, 2, 3, 1).reshape(-1, 3).double()
    w_mean = wf.mean(dim=0)
    mean_err = float(w_mean.abs().max().item())
    wc = wf - w_mean
    w_cov = (wc.T @ wc) / (wf.shape[0] - 1)
    cov_err = float((w_cov - torch.eye(3, dtype=torch.float64)).abs().max().item())
    if mean_err >= 1e-5:
        raise RuntimeError(f"ZCA whitened mean check failed: |mean_c|_max = {mean_err:.3e} >= 1e-5")
    if cov_err >= 1e-4:
        raise RuntimeError(f"ZCA whitened cov check failed: |Cov_C - I|_max = {cov_err:.3e} >= 1e-4")

    # 16-image round-trip PSNR comparison (pure FP32)
    stage1.float().eval().to(device)
    gt16 = gt_imgs_u8_16[:16].to(device).float() / 255.0
    zr16 = z_raw_train[:16].to(device)
    zw16 = z_white_train[:16].to(device)
    rec_orig = stage1.decode_from_pre_quant(zr16).float().clamp(-1.0, 1.0) * 0.5 + 0.5
    rec_zca = stage1.decode_from_pre_quant(unwhiten_zca(zw16, zca)).float().clamp(-1.0, 1.0) * 0.5 + 0.5
    mse_orig = ((rec_orig - gt16) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    mse_zca = ((rec_zca - gt16) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    psnr_orig = float((10.0 * torch.log10(1.0 / mse_orig)).mean().item())
    psnr_zca = float((10.0 * torch.log10(1.0 / mse_zca)).mean().item())
    psnr_diff = abs(psnr_zca - psnr_orig)
    if psnr_diff >= 0.01:
        raise RuntimeError(
            f"ZCA 16-img roundtrip PSNR mismatch: orig={psnr_orig:.4f} vs zca={psnr_zca:.4f} (diff={psnr_diff:.5f} >= 0.01 dB)"
        )
    if psnr_zca < 25.0:
        raise RuntimeError(f"ZCA 16-img roundtrip PSNR too low: {psnr_zca:.2f} dB")

    return {
        "inv_max_err": inv_err,
        "whitened_mean_max_err": mean_err,
        "whitened_cov_max_err": cov_err,
        "roundtrip_psnr_orig_db": round(psnr_orig, 4),
        "roundtrip_psnr_zca_db": round(psnr_zca, 4),
        "roundtrip_psnr_abs_diff_db": round(psnr_diff, 6),
    }


def compute_latent_stats(z: torch.Tensor) -> dict[str, Any]:
    """Compute exact global & per-channel geometry stats in float64."""
    c = int(z.shape[1])
    flat_all = z.reshape(-1).double()
    g_mean = float(flat_all.mean().item())
    g_std = float(flat_all.std(unbiased=True).item())
    g_var = float(flat_all.var(unbiased=True).item())

    zf = z.permute(0, 2, 3, 1).reshape(-1, c).double()
    ch_mean = zf.mean(dim=0)
    ch_std = zf.std(dim=0, unbiased=True)
    xc = zf - ch_mean
    cov = (xc.T @ xc) / (zf.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov)
    cond = float((eigvals.max() / eigvals.min().clamp_min(1e-12)).item())
    denom = torch.outer(ch_std, ch_std).clamp_min(1e-12)
    corr = (cov / denom).tolist()
    eta_mu = float((ch_mean.var(unbiased=False) / max(g_var, 1e-12)).item())
    z_norm = (flat_all - g_mean) / max(g_std, 1e-12)
    kurt = float(((z_norm ** 4).mean() - 3.0).item())
    outlier_4s = float((z_norm.abs() > 4.0).double().mean().item())
    return {
        "global_mean": g_mean,
        "global_std": g_std,
        "channel_mean": [float(v) for v in ch_mean.tolist()],
        "channel_std": [float(v) for v in ch_std.tolist()],
        "channel_std_ratio_max_min": float((ch_std.max() / ch_std.min().clamp_min(1e-12)).item()),
        "eta_mu": eta_mu,
        "cov_eigvals": [float(v) for v in eigvals.tolist()],
        "cov_condition_number": cond,
        "channel_corr_matrix": [[round(float(x), 6) for x in row] for row in corr],
        "excess_kurtosis": kurt,
        "outlier_gt_4sigma_frac": outlier_4s,
    }


# ---------------------------------------------------------------------------
# Metrics: Decomposed FID + Unbiased KID + Improved P/R (exact 13-field schema)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def extract_inception_feats(
    imgs_m11_list: list[torch.Tensor],
    inception: nn.Module,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    mean = torch.tensor(eval_metrics.INCEPTION_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(eval_metrics.INCEPTION_STD, device=device).view(1, 3, 1, 1)
    all_imgs = torch.cat(imgs_m11_list, dim=0)
    feats = []
    for s in range(0, len(all_imgs), batch_size):
        x = ((all_imgs[s:s + batch_size].to(device).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round() / 255.0
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        feats.append(inception(x).float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def compute_fid_decomposed(real_feats: np.ndarray, fake_feats: np.ndarray) -> tuple[float, float, float]:
    """Return (fid, fid_mean_term, fid_cov_term) matching eval_metrics._fid_from_features exactly."""
    f1 = np.asarray(real_feats, dtype=np.float64)
    f2 = np.asarray(fake_feats, dtype=np.float64)
    mu1, mu2 = f1.mean(0), f2.mean(0)
    sigma1 = np.cov(f1, rowvar=False)
    sigma2 = np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    covmean = sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    mean_term = float(diff @ diff)
    cov_term = float(np.trace(sigma1 + sigma2 - 2.0 * covmean))
    return float(mean_term + cov_term), mean_term, cov_term


def compute_unbiased_kid(
    real_feats: np.ndarray,
    fake_feats: np.ndarray,
    n_subsets: int = 100,
    subset_size: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    d = float(real_feats.shape[1])
    m = min(subset_size, len(real_feats), len(fake_feats))
    vals = []
    for _ in range(n_subsets):
        r = real_feats[rng.choice(len(real_feats), m, replace=False)]
        f = fake_feats[rng.choice(len(fake_feats), m, replace=False)]
        k_rr = (r @ r.T / d + 1.0) ** 3
        k_ff = (f @ f.T / d + 1.0) ** 3
        k_rf = (r @ f.T / d + 1.0) ** 3
        np.fill_diagonal(k_rr, 0.0)
        np.fill_diagonal(k_ff, 0.0)
        mmd2 = (k_rr.sum() + k_ff.sum()) / (m * (m - 1)) - 2.0 * k_rf.mean()
        vals.append(float(mmd2) * 1000.0)
    return float(np.mean(vals)), float(np.std(vals))


@torch.inference_mode()
def compute_precision_recall(
    real_feats: np.ndarray,
    fake_feats: np.ndarray,
    k: int = 3,
    device: torch.device = torch.device("cuda"),
) -> tuple[float, float]:
    r = torch.from_numpy(real_feats).to(device=device, dtype=torch.float32)
    f = torch.from_numpy(fake_feats).to(device=device, dtype=torch.float32)
    k_eff = min(k, len(r) - 1, len(f) - 1)
    d_rr = torch.cdist(r, r)
    r_rad = torch.topk(d_rr, k=k_eff + 1, largest=False, dim=1).values[:, -1]
    d_ff = torch.cdist(f, f)
    f_rad = torch.topk(d_ff, k=k_eff + 1, largest=False, dim=1).values[:, -1]
    d_fr = torch.cdist(f, r)
    precision = float((d_fr <= r_rad.unsqueeze(0)).any(dim=1).float().mean().item())
    recall = float((d_fr.T <= f_rad.unsqueeze(0)).any(dim=1).float().mean().item())
    return precision, recall


def full_causal_metrics(
    real_feats: np.ndarray,
    fake_feats: np.ndarray,
    device: torch.device,
    *,
    ckpt_step: int,
    ema_dtype: str,
    sampler: str,
    steps: int,
    seed: int,
    throughput_img_s: float | None = None,
) -> dict[str, Any]:
    """Standard 13-field record required by docs/07 §6.2 #5 + handoff §5."""
    fid_val, fid_mean, fid_cov = compute_fid_decomposed(real_feats, fake_feats)
    kid_mean, kid_std = compute_unbiased_kid(real_feats, fake_feats)
    prec, rec = compute_precision_recall(real_feats, fake_feats, k=3, device=device)
    rec_dict: dict[str, Any] = {
        "ckpt_step": int(ckpt_step),
        "ema_dtype": str(ema_dtype),
        "sampler": str(sampler),
        "steps": int(steps),
        "seed": int(seed),
        "n_samples": int(len(fake_feats)),
        "fid_3k": round(fid_val, 4),
        "fid_mean_term": round(fid_mean, 4),
        "fid_cov_term": round(fid_cov, 4),
        "kid_x1e3_mean": round(kid_mean, 4),
        "kid_x1e3_std": round(kid_std, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
    }
    if throughput_img_s is not None:
        rec_dict["throughput_img_s"] = round(float(throughput_img_s), 3)
    return rec_dict


def summarize_3seed_records(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Group evaluation records by (sampler, steps) and compute mean/std across seeds."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        key = f"{r['sampler']}_{int(r['steps'])}s"
        groups.setdefault(key, []).append(r)
    summary: dict[str, dict[str, Any]] = {}
    for key, rows in groups.items():
        fids = [float(x["fid_3k"]) for x in rows]
        m_terms = [float(x["fid_mean_term"]) for x in rows]
        c_terms = [float(x["fid_cov_term"]) for x in rows]
        kids = [float(x["kid_x1e3_mean"]) for x in rows]
        precs = [float(x["precision"]) for x in rows]
        recs = [float(x["recall"]) for x in rows]
        summary[key] = {
            "sampler": rows[0]["sampler"],
            "steps": int(rows[0]["steps"]),
            "seeds": [int(x["seed"]) for x in rows],
            "n_samples": int(rows[0]["n_samples"]),
            "fid_3k_mean": round(float(np.mean(fids)), 4),
            "fid_3k_std": round(float(np.std(fids)), 4),
            "fid_mean_term_mean": round(float(np.mean(m_terms)), 4),
            "fid_cov_term_mean": round(float(np.mean(c_terms)), 4),
            "kid_x1e3_mean": round(float(np.mean(kids)), 4),
            "precision_mean": round(float(np.mean(precs)), 4),
            "recall_mean": round(float(np.mean(recs)), 4),
        }
    return summary


# ---------------------------------------------------------------------------
# Samplers, FP32 Decode, Val Recon, and 10-bin t-bucket Train vs Val Loss
# ---------------------------------------------------------------------------
def make_sched(name: str, clip_sample: bool = False):
    base = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="epsilon",
        clip_sample=clip_sample,
    )
    if name == "ddim":
        return DDIMScheduler.from_config(base.config)
    if name == "dpmsolver++":
        return DPMSolverMultistepScheduler.from_config(
            base.config, algorithm_type="dpmsolver++", solver_order=2
        )
    if name == "ddpm":
        return base
    raise ValueError(f"Unknown sampler: {name}")


@torch.inference_mode()
def generate_latents_uncond(
    unet: nn.Module,
    sampler_name: str,
    steps: int,
    n_samples: int,
    shape: tuple[int, int, int],
    batch_size: int,
    device: torch.device,
    seed: int,
    clip_sample: bool = False,
) -> tuple[list[torch.Tensor], float]:
    unet.eval()
    sched = make_sched(sampler_name, clip_sample=clip_sample)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    out: list[torch.Tensor] = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    done = 0
    while done < n_samples:
        bs = min(batch_size, n_samples - done)
        sched.set_timesteps(steps, device=device)
        x = torch.randn((bs, *shape), generator=gen, device=device, dtype=torch.float32)
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet(x, t).sample
            x = sched.step(eps.float(), t, x).prev_sample
        out.append(x.cpu())
        done += bs
    torch.cuda.synchronize()
    return out, n_samples / max(time.perf_counter() - t0, 1e-6)


@torch.inference_mode()
def decode_latents_fp32(
    latents_list: list[torch.Tensor],
    stage1: nn.Module,
    device: torch.device,
    *,
    scale_factor: float = 1.0,
    zca: dict[str, Any] | None = None,
    bypass_quant: bool = False,
) -> list[torch.Tensor]:
    """Decode generated latents in pure FP32 (supports scalar scale_factor, ZCA, and bypass_quant)."""
    stage1.float().eval().to(device)
    imgs = []
    for z in latents_list:
        zd = z.to(device=device, dtype=torch.float32)
        if zca is not None:
            zr = unwhiten_zca(zd, zca)
            im = stage1.decode_from_pre_quant(zr, bypass_quant=bypass_quant)
        else:
            im = stage1.decode_scaled(zd, scale_factor, bypass_quant=bypass_quant)
        imgs.append(im.float().clamp(-1.0, 1.0).cpu())
    return imgs


@torch.inference_mode()
def evaluate_val_recon_fp32(
    stage1: nn.Module,
    val_imgs_u8: torch.Tensor,
    real_feats: np.ndarray,
    inception: nn.Module,
    device: torch.device,
    *,
    bypass_quant: bool = False,
    batch_size: int = 64,
) -> tuple[dict[str, float], torch.Tensor]:
    """Pure FP32 Val reconstruction evaluation (PSNR / SSIM / R-FID + mean/cov terms)."""
    stage1.float().eval().to(device)
    window = eval_metrics._make_ssim_window(device, 3)
    psnrs, ssims, rec_list = [], [], []
    n = len(val_imgs_u8)
    for s in range(0, n, batch_size):
        x01 = val_imgs_u8[s:s + batch_size].to(device).float() / 255.0
        xm11 = x01 * 2.0 - 1.0
        h = stage1.encode_pre_quant(xm11)
        rec_m11 = stage1.decode_from_pre_quant(h, bypass_quant=bypass_quant).float().clamp(-1.0, 1.0)
        rec01 = rec_m11 * 0.5 + 0.5
        mse = ((rec01 - x01) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnrs.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
        ssims.extend(eval_metrics._ssim_per_image(rec01, x01, window).cpu().tolist())
        rec_list.append(rec_m11.cpu())
    feats = extract_inception_feats(rec_list, inception, device)
    rfid, r_mean, r_cov = compute_fid_decomposed(real_feats, feats)
    return {
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "rfid": round(float(rfid), 4),
        "rfid_mean_term": round(float(r_mean), 4),
        "rfid_cov_term": round(float(r_cov), 4),
        "bypass_quant": bool(bypass_quant),
    }, torch.cat(rec_list, 0)


@torch.inference_mode()
def eval_t_binned_train_vs_val_loss(
    unet_ema: nn.Module,
    train_latents_3k: torch.Tensor,
    val_latents_3k: torch.Tensor,
    noise_sched: DDPMScheduler,
    alphas_cumprod: torch.Tensor,
    device: torch.device,
    *,
    seed: int = 999,
    min_snr_gamma: float = 5.0,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Fixed-seed (999) 10-bin t-bucket Train 3k vs Val 3k unweighted eps-MSE & Min-SNR-5 loss."""
    unet_ema.eval()
    bins_out: list[dict[str, Any]] = []
    n_train = len(train_latents_3k)
    n_val = len(val_latents_3k)

    def _eval_split(latents: torch.Tensor, t_low: int, t_high: int, gen_seed: int) -> tuple[float, float]:
        gen = torch.Generator(device=device).manual_seed(gen_seed)
        mse_sum = 0.0
        msnr_sum = 0.0
        cnt = 0
        for s in range(0, len(latents), batch_size):
            x0 = latents[s:s + batch_size].to(device=device, dtype=torch.float32, non_blocking=True)
            bs = x0.shape[0]
            t = torch.randint(t_low, t_high, (bs,), generator=gen, device=device, dtype=torch.long)
            noise = torch.randn(x0.shape, generator=gen, device=device, dtype=torch.float32)
            xt = noise_sched.add_noise(x0, noise, t)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps_pred = unet_ema(xt, t).sample
            mse = F.mse_loss(eps_pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
            ab = alphas_cumprod[t].float()
            snr = ab / (1.0 - ab).clamp_min(1e-8)
            w5 = torch.clamp(snr, max=min_snr_gamma) / snr.clamp_min(1e-8)
            mse_sum += float(mse.sum().item())
            msnr_sum += float((w5 * mse).sum().item())
            cnt += bs
        return mse_sum / max(cnt, 1), msnr_sum / max(cnt, 1)

    for b in range(10):
        t_lo = b * 100
        t_hi = (b + 1) * 100
        tr_mse, tr_msnr = _eval_split(train_latents_3k, t_lo, t_hi, seed + b)
        va_mse, va_msnr = _eval_split(val_latents_3k, t_lo, t_hi, seed + b)
        bins_out.append({
            "bin": f"[{t_lo},{t_hi})",
            "t_low": t_lo,
            "t_high": t_hi,
            "train_eps_mse": round(tr_mse, 6),
            "val_eps_mse": round(va_mse, 6),
            "gap_val_minus_train_mse": round(va_mse - tr_mse, 6),
            "train_minsnr5_loss": round(tr_msnr, 6),
            "val_minsnr5_loss": round(va_msnr, 6),
            "gap_val_minus_train_minsnr5": round(va_msnr - tr_msnr, 6),
        })

    return {
        "seed": int(seed),
        "n_train": int(n_train),
        "n_val": int(n_val),
        "train_eps_mse_mean": round(float(np.mean([x["train_eps_mse"] for x in bins_out])), 6),
        "val_eps_mse_mean": round(float(np.mean([x["val_eps_mse"] for x in bins_out])), 6),
        "train_minsnr5_mean": round(float(np.mean([x["train_minsnr5_loss"] for x in bins_out])), 6),
        "val_minsnr5_mean": round(float(np.mean([x["val_minsnr5_loss"] for x in bins_out])), 6),
        "bins": bins_out,
    }
