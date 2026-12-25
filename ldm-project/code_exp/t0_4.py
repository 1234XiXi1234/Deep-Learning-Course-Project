#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T0-4: whitened latent fit + t-binned train/val overfit audit."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from t0_common import (
    KL_SCALE, VQ_SCALE, SCRIPT_DIR, DIFFUSION_DIR, PROJECT_DIR,
    load_unet, load_stage1, setup_ldm_paths, load_val_images, batch_to_tensor,
    generate_latents, encode_images, quantize_and_error,
    fid_decomp, fit_whiten, whiten_torch, save_json,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "phase0_results")
    ap.add_argument("--cache-dir", type=Path, default=SCRIPT_DIR / "phase0_cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--skip-tbins", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    setup_ldm_paths((DIFFUSION_DIR / "third_party").resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    real_kl = np.load(args.cache_dir / "real_kl.npy")[:args.n]
    real_vq = np.load(args.cache_dir / "real_vq.npy")[:args.n]
    result = {"protocol": {"n": args.n, "device": str(device),
                           "whiten": "per-spatial-position 3x3 ZCA on val latents",
                           "w_swd_projections": 512, "patch_lfd": "3x4x4 adaptive pool Frechet"},
              "latent_fit": {}, "t_bins": {}}

    # Generate missing KL DPM20/100 (DPM50 seed42 comes from T0-3).
    need = []
    for steps in [20, 50, 100]:
        p = args.cache_dir / f"gen_kl_dpmsolver++_{steps}_seed42.npy"
        if not p.exists():
            need.append(steps)
    if need:
        unet_kl, _ = load_unet(SCRIPT_DIR / "stage2_ckpts" / "ldm4_klf4_60k_ema.pt", device)
        for steps in need:
            lat = generate_latents(unet_kl, "dpmsolver++", steps, args.n, 42, args.batch, device)
            np.save(args.cache_dir / f"gen_kl_dpmsolver++_{steps}_seed42.npy",
                    lat.numpy().astype(np.float32))
            print(f"generated KL DPM {steps}", flush=True)
            del lat
        del unet_kl
        torch.cuda.empty_cache()

    def project(x: torch.Tensor, proj: torch.Tensor):
        # x [N,3072] -> [N,512]
        return x.matmul(proj)

    def w_swd(gen_scaled: np.ndarray, real_scaled: np.ndarray, W, mu, seed=123):
        G = torch.from_numpy(gen_scaled).to(device).float()
        R = torch.from_numpy(real_scaled).to(device).float()
        G = whiten_torch(G, mu, W, device).reshape(len(G), -1)
        R = whiten_torch(R, mu, W, device).reshape(len(R), -1)
        gen = torch.Generator(device=device).manual_seed(seed)
        proj = torch.randn((G.shape[1], 512), generator=gen, device=device, dtype=torch.float32)
        proj = proj / proj.norm(dim=0, keepdim=True).clamp_min(1e-8)
        Gp = project(G, proj).sort(dim=0).values
        Rp = project(R, proj).sort(dim=0).values
        return float((Gp - Rp).abs().mean().item())

    def patch_lfd(gen_scaled: np.ndarray, real_scaled: np.ndarray, W, mu):
        G = torch.from_numpy(gen_scaled).to(device).float()
        R = torch.from_numpy(real_scaled).to(device).float()
        G = whiten_torch(G, mu, W, device)
        R = whiten_torch(R, mu, W, device)
        G = F.adaptive_avg_pool2d(G, (4, 4)).flatten(1).cpu().numpy()
        R = F.adaptive_avg_pool2d(R, (4, 4)).flatten(1).cpu().numpy()
        return fid_decomp(R, G)

    def radial_psd(z: np.ndarray):
        X = torch.from_numpy(z).to(device).float()
        f = torch.fft.fftshift(torch.fft.fft2(X, dim=(-2, -1)), dim=(-2, -1))
        p = f.abs().square().mean(dim=(0, 1))  # H,W
        H = p.shape[0]
        yy = torch.fft.fftshift(torch.fft.fftfreq(H, device=device)).view(-1, 1)
        xx = torch.fft.fftshift(torch.fft.fftfreq(H, device=device)).view(1, -1)
        r = torch.sqrt(yy ** 2 + xx ** 2)
        rmax = float(r.max().item())
        bins = torch.clamp((r / rmax * 16).long(), 0, 15)
        out = torch.zeros(16, device=device, dtype=torch.float64)
        for i in range(16):
            m = bins == i
            out[i] = p[m].double().mean() if m.any() else 0.0
        return out.cpu().numpy()

    def fit_one(name, real_scaled, gen_paths, use_q_for_vq=False):
        mu, W, _ = fit_whiten(real_scaled[:args.n])
        vals = {}
        for label, p in gen_paths:
            gen = np.load(p)[:args.n].astype(np.float32)
            if label.endswith("_qh"):
                stage1, _ = load_stage1("vq-f4", (DIFFUSION_DIR / "weights" / "stage1").resolve(), device)
                gen, _, _ = quantize_and_error(stage1, gen, VQ_SCALE, device, batch_size=16)
                del stage1
                torch.cuda.empty_cache()
            Gt = torch.from_numpy(gen).to(device).float()
            Wg = whiten_torch(Gt, mu, W, device).cpu().numpy()
            Wr = whiten_torch(torch.from_numpy(real_scaled[:args.n]).to(device).float(), mu, W, device).cpu().numpy()
            vals[label] = {
                "w_swd": w_swd(gen, real_scaled[:args.n], W, mu),
                "patch_lfd": patch_lfd(gen, real_scaled[:args.n], W, mu),
                "mean_drift_abs": float(np.abs(Wg.mean(axis=(0, 2, 3))).mean()),
                "std_drift_abs": float(np.abs(Wg.std(axis=(0, 2, 3)) - 1.0).mean()),
                "outlier4_ratio": float((np.abs(Wg) > 4.0).mean()),
                "real_outlier4_ratio": float((np.abs(Wr) > 4.0).mean()),
                "psd_log_ratio_mean": float(np.log((radial_psd(gen) + 1e-12) / (radial_psd(real_scaled[:args.n]) + 1e-12)).mean()),
            }
            print(f"{name} {label} w_swd={vals[label]['w_swd']:.4f} pLFD={vals[label]['patch_lfd']['fid']:.4f} "
                  f"out4={vals[label]['outlier4_ratio']:.4f}", flush=True)
        return vals

    vq_paths = [(f"dpm{s}", args.cache_dir / f"gen_vq_minsnr5_dpmsolver++_{s}.npy") for s in [20, 50, 100]]
    kl_paths = [(f"dpm{s}", args.cache_dir / f"gen_kl_dpmsolver++_{s}_seed42.npy") for s in [20, 50, 100]]
    result["latent_fit"]["kl"] = fit_one("kl", real_kl, kl_paths)
    result["latent_fit"]["vq_h"] = fit_one("vq_h", real_vq, vq_paths)
    result["latent_fit"]["vq_q"] = fit_one("vq_q", real_vq, [(f"{k}_qh", p) for k, p in vq_paths])
    save_json(args.out_dir / "t0_4_latent_fit.json", result["latent_fit"])
    print("latent_fit done", flush=True)

    # --- t-binned train/val epsilon MSE and x0 per-channel NMSE ---
    if not args.skip_tbins:
        train_names = [l.strip() for l in (PROJECT_DIR / "data" / "train_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        tr_imgs = load_val_images((DIFFUSION_DIR / "celebahq_128").resolve(), train_names[:args.n])
        for tag, model_name, sf in [("kl", "kl-f4", KL_SCALE), ("vq", "vq-f4", VQ_SCALE)]:
            p = args.cache_dir / f"train_{tag}.npy"
            if p.exists():
                tr = np.load(p)[:args.n]
                continue
            stage1, _ = load_stage1(model_name, (DIFFUSION_DIR / "weights" / "stage1").resolve(), device)
            raw = encode_images(stage1, tr_imgs, args.n, device, batch_size=64)
            tr = (raw * sf).astype(np.float32)
            np.save(p, tr)
            del stage1
            torch.cuda.empty_cache()
        from diffusers import DDPMScheduler
        base = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                             beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
        ac = base.alphas_cumprod.to(device)
        t_centers = [50, 150, 250, 350, 450, 550, 650, 750, 850, 950]
        for tag, ck in [("kl", "ldm4_klf4_60k_ema.pt"), ("vq", "ldm4_vqf4_minsnr5_60k_ema.pt")]:
            unet, _ = load_unet(SCRIPT_DIR / "stage2_ckpts" / ck, device)
            val = np.load(args.cache_dir / f"real_{tag}.npy")[:args.n]
            tr = np.load(args.cache_dir / f"train_{tag}.npy")[:args.n]
            rows = []
            bs = 64
            for t in t_centers:
                vals = {}
                gen = torch.Generator(device=device).manual_seed(999 + t)
                for split, z in [("train", tr), ("val", val)]:
                    nsum = 0
                    mse_sum = 0.0
                    x0_err = torch.zeros(3, device=device, dtype=torch.float64)
                    x0_pow = torch.zeros(3, device=device, dtype=torch.float64)
                    for start in range(0, len(z), bs):
                        end = min(start + bs, len(z))
                        zt = torch.from_numpy(z[start:end]).to(device).float()
                        eps = torch.randn(zt.shape, generator=gen, device=device, dtype=torch.float32)
                        tt = torch.tensor([t], device=device)
                        xt = base.add_noise(zt, eps, tt)
                        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pred = unet(xt, t).sample.float()
                        mse_sum += (pred - eps).square().mean().item() * len(zt)
                        a = ac[t].float()
                        x0hat = (xt - (1 - a).sqrt() * pred) / a.sqrt()
                        x0_err += (x0hat - zt).square().sum(dim=(0, 2, 3)).double()
                        x0_pow += zt.square().sum(dim=(0, 2, 3)).double()
                        nsum += len(zt)
                        del xt, pred, x0hat
                    nm = (x0_err / x0_pow.clamp_min(1e-12)).cpu().numpy()
                    vals[split] = {"eps_mse": float(mse_sum / max(nsum, 1)),
                                   "x0_nmse_ch": [float(v) for v in nm]}
                    torch.cuda.empty_cache()
                rows.append({"t": t, **vals})
                print(f"t-bin {tag} t={t} train={vals['train']['eps_mse']:.4f} val={vals['val']['eps_mse']:.4f}", flush=True)
            result["t_bins"][tag] = rows
            del unet
            torch.cuda.empty_cache()

    save_json(args.out_dir / "t0_4.json", result)
    print("saved t0_4", flush=True)


if __name__ == "__main__":
    main()
