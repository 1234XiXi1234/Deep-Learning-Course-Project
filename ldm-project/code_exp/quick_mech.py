#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Quick Stage-1 mechanism diagnostics for KL-f4 vs VQ-f4.

No training. Two inference-only experiments on the 3,000-image val split:
  A. latent geometry: per-channel std, excess kurtosis, effective rank,
     lag-1 spatial autocorrelation, VQ quantization residual.
  B. decoder robustness: add Gaussian noise to scaled latents, decode with
     the actual model pipeline, and report PSNR/SSIM vs noise std.

The VQ model's Stage-2 input is the pre-quantization continuous latent h,
while its decoder sees q(h).  Both are measured separately.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
DIFFUSION_DIR = PROJECT_DIR.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "stage1_eval"))

from eval_stage1 import (  # noqa: E402
    load_stage1,
    setup_ldm_paths,
    load_val_images,
    batch_to_tensor,
    log,
)
from eval_metrics import _make_ssim_window, _ssim_per_image  # noqa: E402


# Stage-2 scale factors used by the repo's KL/VQ runs.
KL_SCALE = 0.16563967506963154
VQ_SCALE = 0.9303169058757875

COLORS = {
    "kl": "#9DC3E6",
    "vq_h": "#F4B183",
    "vq_q": "#A9D18E",
    "vq_nq": "#B4A7D6",
}


def quality_stats(gt01: torch.Tensor, rec01: torch.Tensor, window: torch.Tensor):
    mse = ((rec01 - gt01) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
    psnr = 10.0 * torch.log10(1.0 / mse)
    ssim = _ssim_per_image(rec01, gt01, window)
    return psnr, ssim


def encode_raw(model, x: torch.Tensor):
    h = model.quant_conv(model.encoder(x))
    if model.kind == "kl":
        mean, _ = h.chunk(2, dim=1)
        return mean
    return h


def latent_stats(x: np.ndarray, variant: str):
    """x: [N,C,H,W] float32, already scaled to Stage-2 scale."""
    X = x.reshape(x.shape[0], -1).astype(np.float64)
    n, d = X.shape
    mean = X.mean(axis=0)
    Xc = X - mean
    cov = (Xc.T @ Xc) / max(n - 1, 1)
    eig = np.linalg.eigvalsh(cov)[::-1]
    eig = np.clip(eig, 0.0, None)
    total = eig.sum()
    p = eig[eig > 0] / total
    effective_rank = float(np.exp(-(p * np.log(p)).sum()))
    top1 = float(eig[0] / total) if total > 0 else 0.0
    top64 = float(eig[:64].sum() / total) if total > 0 else 0.0

    x64 = X.astype(np.float64)
    gmean = x64.mean()
    gstd = x64.std(ddof=1)
    z = (x64 - gmean) / max(gstd, 1e-12)
    excess_kurtosis = float((z ** 4).mean() - 3.0)
    per_channel_std = x.reshape(n, x.shape[1], -1).std(axis=(0, 2), ddof=1).tolist()

    # lag-1 autocorrelation along H and W, averaged
    v = x[:, :, :-1, :].reshape(-1).astype(np.float64)
    v2 = x[:, :, 1:, :].reshape(-1).astype(np.float64)
    h = x[:, :, :, :-1].reshape(-1).astype(np.float64)
    h2 = x[:, :, :, 1:].reshape(-1).astype(np.float64)
    def corr(a, b):
        a0 = a - a.mean(); b0 = b - b.mean()
        den = np.sqrt((a0 * a0).sum() * (b0 * b0).sum())
        return float((a0 * b0).sum() / den) if den > 0 else 0.0
    autocorr = 0.5 * (corr(v, v2) + corr(h, h2))

    return {
        "variant": variant,
        "n_images": int(n),
        "latent_dim": int(d),
        "mean": float(gmean),
        "std": float(gstd),
        "per_channel_std": [float(t) for t in per_channel_std],
        "excess_kurtosis": excess_kurtosis,
        "effective_rank": effective_rank,
        "top1_variance_ratio": top1,
        "top64_variance_ratio": top64,
        "lag1_spatial_autocorr": autocorr,
    }


def robust_eval(model, raw: np.ndarray, gt_u8: np.ndarray, sf: float,
                n_images: int, sigmas: list[float], seeds: list[int],
                window: torch.Tensor, device: torch.device, batch_size: int,
                quantize_vq: bool | None, log_prefix: str):
    """raw: [N,C,H,W] raw latent for one model. quantize_vq: None for KL,
    True for VQ quantized, False for VQ no-quant."""
    n = min(n_images, len(raw))
    raw_t = torch.from_numpy(raw[:n].astype(np.float32))
    gt_all = batch_to_tensor(gt_u8, 0, n, device)
    out = []
    for sigma in sigmas:
        vals_psnr = []
        vals_ssim = []
        for seed in seeds:
            psnrs = []
            ssims = []
            gen = torch.Generator(device=device).manual_seed(int(seed))
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                z_raw = raw_t[start:end].to(device, non_blocking=True)
                gt = gt_all[start:end]
                eps = torch.randn(z_raw.shape, generator=gen, device=device, dtype=torch.float32)
                z_noisy = z_raw + (float(sigma) / sf) * eps
                with torch.inference_mode():
                    if quantize_vq is True:
                        zq, _, _ = model.quantize(z_noisy)
                        rec = model.decode(zq)
                    else:
                        rec = model.decode(z_noisy)
                rec01 = rec.clamp(-1.0, 1.0) * 0.5 + 0.5
                psnr, ssim = quality_stats(gt, rec01, window)
                psnrs.append(psnr.cpu())
                ssims.append(ssim.cpu())
            vals_psnr.append(torch.cat(psnrs).mean().item())
            vals_ssim.append(torch.cat(ssims).mean().item())
        out.append({
            "sigma": float(sigma),
            "psnr": float(np.mean(vals_psnr)),
            "psnr_std_seed": float(np.std(vals_psnr)),
            "ssim": float(np.mean(vals_ssim)),
            "ssim_std_seed": float(np.std(vals_ssim)),
        })
        log(f"{log_prefix} sigma={sigma:.2f} PSNR={out[-1]['psnr']:.3f} SSIM={out[-1]['ssim']:.4f}")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=PROJECT_DIR / "data")
    p.add_argument("--image-dir", type=Path, default=None)
    p.add_argument("--weights-dir", type=Path, default=DIFFUSION_DIR / "weights" / "stage1")
    p.add_argument("--third-party", type=Path, default=DIFFUSION_DIR / "third_party")
    p.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "quick_results")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--n-geometry", type=int, default=3000)
    p.add_argument("--n-robust", type=int, default=256)
    p.add_argument("--noise-sigmas", default="0,0.05,0.1,0.25,0.5,1.0")
    p.add_argument("--noise-seeds", default="42,123,819")
    p.add_argument("--models", nargs="+", default=["kl-f4", "vq-f4"])
    args = p.parse_args()
    if args.image_dir is None:
        c1 = args.data_root / "celebahq_128"
        c2 = DIFFUSION_DIR / "celebahq_128"
        args.image_dir = c1 if c1.is_dir() else c2

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    setup_ldm_paths(args.third_party.resolve())
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    split_file = args.data_root / "val_split.txt"
    names = [l.strip() for l in split_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    log(f"val split: {len(names)} images | {args.image_dir}")
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    imgs_u8 = load_val_images(args.image_dir.resolve(), names)

    geometry = {}
    robustness = {}
    sigmas = [float(s) for s in args.noise_sigmas.split(",") if s.strip()]
    seeds = [int(s) for s in args.noise_seeds.split(",") if s.strip()]
    window = _make_ssim_window(device, 3)

    for model_name in args.models:
        t0 = time.time()
        model, meta = load_stage1(model_name, args.weights_dir.resolve(), device)
        is_vq = model.kind == "vq"
        sf = VQ_SCALE if is_vq else KL_SCALE
        log(f"===== {model_name} ({meta['type']}) | scale={sf:.6f} =====")

        n_geom = min(args.n_geometry, len(names))
        raw_chunks = []
        q_chunks = []
        for start in range(0, n_geom, args.batch_size):
            end = min(start + args.batch_size, n_geom)
            x01 = batch_to_tensor(imgs_u8, start, end, device)
            x = x01 * 2.0 - 1.0
            with torch.inference_mode():
                h = encode_raw(model, x)
                if is_vq:
                    q, _, _ = model.quantize(h)
                else:
                    q = None
            raw_chunks.append(h.detach().float().cpu().numpy())
            if is_vq:
                q_chunks.append(q.detach().float().cpu().numpy())
            if (start // args.batch_size) % 50 == 0:
                log(f"  encode {model_name}: {end}/{n_geom}")

        raw = np.concatenate(raw_chunks, axis=0)
        raw_scaled = raw * sf
        if is_vq:
            q = np.concatenate(q_chunks, axis=0)
            q_scaled = q * sf
            h_stats = latent_stats(raw_scaled, "h_pre_quant")
            q_stats = latent_stats(q_scaled, "q_post_quant")
            resid = raw_scaled - q_scaled
            h_stats["quant_residual_mse"] = float(np.mean(resid ** 2))
            h_stats["quant_residual_rel_mse"] = float(np.mean(resid ** 2) / max(np.mean(raw_scaled ** 2), 1e-12))
            h_stats["quant_residual_mean_abs"] = float(np.mean(np.abs(resid)))
            geometry[model_name] = {"h": h_stats, "q": q_stats}
            log(f"{model_name} h effective_rank={h_stats['effective_rank']:.2f} kurt={h_stats['excess_kurtosis']:.3f} "
                f"per_ch_std={[round(x,3) for x in h_stats['per_channel_std']]} "
                f"q_rel_mse={h_stats['quant_residual_rel_mse']:.4f}")
        else:
            z_stats = latent_stats(raw_scaled, "z")
            geometry[model_name] = {"z": z_stats}
            log(f"{model_name} z effective_rank={z_stats['effective_rank']:.2f} kurt={z_stats['excess_kurtosis']:.3f} "
                f"per_ch_std={[round(x,3) for x in z_stats['per_channel_std']]}")

        # Decoder robustness: process the same subset of images.
        n_rob = min(args.n_robust, len(names))
        robustness[model_name] = {}
        if is_vq:
            robustness[model_name]["quant"] = robust_eval(
                model, raw, imgs_u8, sf, n_rob, sigmas, seeds, window, device,
                args.batch_size, True, f"{model_name} quant")
            robustness[model_name]["no_quant"] = robust_eval(
                model, raw, imgs_u8, sf, n_rob, sigmas, seeds, window, device,
                args.batch_size, False, f"{model_name} no_quant")
        else:
            robustness[model_name]["kl"] = robust_eval(
                model, raw, imgs_u8, sf, n_rob, sigmas, seeds, window, device,
                args.batch_size, None, f"{model_name} kl")

        log(f"{model_name}: done in {time.time()-t0:.1f}s")
        del model, raw, raw_chunks, q_chunks
        if is_vq:
            del q
        torch.cuda.empty_cache()

    result = {
        "protocol": {
            "data": "CelebA-HQ val, 3000 images, 128x128",
            "latent": "KL: posterior mean; VQ: pre-quantization and quantized latents",
            "scale": {"kl-f4": KL_SCALE, "vq-f4": VQ_SCALE},
            "geometry_split": f"first {min(args.n_geometry, len(names))} val images",
            "robustness_split": f"first {min(args.n_robust, len(names))} val images",
            "noise": "Gaussian in globally-scaled latent space",
            "sigmas": sigmas,
            "seeds": seeds,
            "device": f"cuda: {torch.cuda.get_device_name(0)}" if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
        },
        "geometry": geometry,
        "robustness": robustness,
    }
    (out_dir / "quick_mechanism.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"JSON saved: {out_dir / 'quick_mechanism.json'}")


if __name__ == "__main__":
    main()
