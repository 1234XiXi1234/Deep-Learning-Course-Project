#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T0-5: SDEdit real diffusion residual roundtrip + white-noise control."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler

from t0_common import (
    KL_SCALE, VQ_SCALE, SCRIPT_DIR, DIFFUSION_DIR, PROJECT_DIR,
    load_unet, load_stage1, setup_ldm_paths, load_val_images, batch_to_tensor,
    generate_latents, decode_latents, build_inception, inception_features,
    fid_decomp, make_sched, fit_whiten, whiten_torch, unwhiten_torch, save_json,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "phase0_results")
    ap.add_argument("--cache-dir", type=Path, default=SCRIPT_DIR / "phase0_cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    setup_ldm_paths((DIFFUSION_DIR / "third_party").resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    real_imgs = load_val_images((DIFFUSION_DIR / "celebahq_128").resolve(),
                                [l.strip() for l in (PROJECT_DIR / "data" / "val_split.txt").read_text().splitlines() if l.strip()])
    n = min(args.n, len(real_imgs))
    real_feats = np.load(args.cache_dir / "real_feats.npy")[:n]
    inception = build_inception(device)
    base = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                         beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    ac = base.alphas_cumprod.to(device)
    result = {"protocol": {"n": n, "sampler": "DPM-Solver++", "steps": args.steps,
                           "t0_targets": [50, 100, 200, 300], "device": str(device)},
              "models": {}}

    for tag, model_name, ck_name, sf in [
        ("kl", "kl-f4", "ldm4_klf4_60k_ema.pt", KL_SCALE),
        ("vq", "vq-f4", "ldm4_vqf4_minsnr5_60k_ema.pt", VQ_SCALE),
    ]:
        print(f"===== {tag} =====", flush=True)
        stage1, _ = load_stage1(model_name, (DIFFUSION_DIR / "weights" / "stage1").resolve(), device)
        unet, _ = load_unet(SCRIPT_DIR / "stage2_ckpts" / ck_name, device)
        z0 = np.load(args.cache_dir / f"real_{tag}.npy")[:n].astype(np.float32)
        mu, W, W_inv = fit_whiten(z0)
        if tag == "vq":
            stage1_q = stage1
            quantize = True
        else:
            quantize = False
        base_imgs = decode_latents(stage1, z0, sf, quantize, device, batch_size=16)
        base_f = fid_decomp(real_feats, inception_features(base_imgs, inception, device, batch_size=128))
        result["models"][tag] = {"base_fid": base_f, "t0": {}}
        print(f"{tag} base FID {base_f['fid']:.3f}", flush=True)
        del base_imgs
        torch.cuda.empty_cache()

        sched, _ = make_sched("dpmsolver++")
        for t_target in [50, 100, 200, 300]:
            t0 = time.time()
            sched.set_timesteps(args.steps, device=device)
            ts = sched.timesteps.detach().cpu().numpy()
            idx = int(np.argmin(np.abs(ts - t_target)))
            t_start = int(ts[idx])
            timesteps = sched.timesteps[idx:]
            zhat_all, e_all = [], []
            gen = torch.Generator(device=device).manual_seed(1000 + t_target)
            for start in range(0, n, args.batch):
                end = min(start + args.batch, n)
                z0b = torch.from_numpy(z0[start:end]).to(device).float()
                noise = torch.randn(z0b.shape, generator=gen, device=device, dtype=torch.float32)
                xt = base.add_noise(z0b, noise, torch.tensor([t_start], device=device))
                # repo-style single-set step sequence
                sched.set_timesteps(args.steps, device=device)
                for t in sched.timesteps[idx:]:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        eps = unet(xt, t).sample
                    xt = sched.step(eps.float(), t, xt).prev_sample
                # whitened residual
                wz = whiten_torch(xt, mu, W, device)
                w0 = whiten_torch(z0b, mu, W, device)
                e = (wz - w0).square().mean(dim=(1, 2, 3)).sqrt()
                e_all.append(e.cpu().numpy())
                zhat_all.append(xt.cpu().numpy())
            zhat = np.concatenate(zhat_all, 0)
            e_lat = float(np.mean(np.concatenate(e_all, 0)))
            # decode real-diffusion result
            zhat_imgs = decode_latents(stage1, zhat, sf, quantize, device, batch_size=16)
            f_real = fid_decomp(real_feats, inception_features(zhat_imgs, inception, device, batch_size=128))
            # white-noise control with same per-sample whitened RMS
            zwhite = []
            gen2 = torch.Generator(device=device).manual_seed(2000 + t_target)
            for start in range(0, n, args.batch):
                end = min(start + args.batch, n)
                z0b = torch.from_numpy(z0[start:end]).to(device).float()
                w0 = whiten_torch(z0b, mu, W, device)
                noise = torch.randn(w0.shape, generator=gen2, device=device, dtype=torch.float32)
                e = torch.from_numpy(np.concatenate(e_all, 0)[start:end]).to(device).view(-1, 1, 1, 1)
                noise = noise / noise.square().mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-8) * e
                zwhite.append(unwhiten_torch(w0 + noise, mu, W_inv, device).cpu().numpy())
            zwhite = np.concatenate(zwhite, 0)
            zwhite_imgs = decode_latents(stage1, zwhite, sf, quantize, device, batch_size=16)
            f_white = fid_decomp(real_feats, inception_features(zwhite_imgs, inception, device, batch_size=128))
            d_real = f_real["fid"] - base_f["fid"]
            d_white = f_white["fid"] - base_f["fid"]
            result["models"][tag]["t0"][str(t_target)] = {
                "t_start": t_start, "e_lat_rms_white": e_lat,
                "fid_real": f_real, "fid_white": f_white,
                "delta_fid_real": d_real, "delta_fid_white": d_white,
                "decoder_gain": d_real / max(e_lat, 1e-12),
                "elapsed_sec": round(time.time() - t0, 1),
            }
            print(f"{tag} t0={t_target} t_start={t_start} e_lat={e_lat:.4f} "
                  f"FID_real={f_real['fid']:.3f} dFID_real={d_real:.3f} "
                  f"FID_white={f_white['fid']:.3f} dFID_white={d_white:.3f} "
                  f"G={d_real/max(e_lat,1e-12):.3f} ({time.time()-t0:.1f}s)", flush=True)
            del zhat_imgs, zwhite_imgs, zhat, zwhite
            torch.cuda.empty_cache()
        del unet, stage1
        torch.cuda.empty_cache()

    save_json(args.out_dir / "t0_5.json", result)
    print("saved t0_5", flush=True)


if __name__ == "__main__":
    main()
