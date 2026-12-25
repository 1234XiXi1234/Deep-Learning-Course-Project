#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T0-3: VQ Quant ON/OFF double difference, KL seeds, vanilla VQ, FID decomposition."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from t0_common import (
    KL_SCALE, VQ_SCALE, SCRIPT_DIR, DIFFUSION_DIR, PROJECT_DIR,
    load_unet, load_stage1, setup_ldm_paths, load_val_images, batch_to_tensor,
    generate_latents, encode_images, decode_latents,
    quantize_and_error, build_inception, inception_features,
    fid_decomp, save_json,
)

CKPT = SCRIPT_DIR / "stage2_ckpts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "phase0_results")
    ap.add_argument("--cache-dir", type=Path, default=SCRIPT_DIR / "phase0_cache")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    setup_ldm_paths((DIFFUSION_DIR / "third_party").resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    val_names = [l.strip() for l in (PROJECT_DIR / "data" / "val_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    imgs = load_val_images((DIFFUSION_DIR / "celebahq_128").resolve(), val_names)
    n = min(args.n, len(imgs))
    imgs = imgs[:n]
    print(f"T0-3 n={n}", flush=True)

    # --- real images / features (cached) ---
    rf_path = args.cache_dir / "real_feats.npy"
    if rf_path.exists():
        real_feats = np.load(rf_path)
        if real_feats.shape[0] != n:
            rf_path.unlink(); real_feats = None
    else:
        real_feats = None
    inception = build_inception(device)
    if real_feats is None:
        t0 = time.time()
        real_t = batch_to_tensor(imgs, 0, n, device)
        real_feats = inception_features(real_t, inception, device, batch_size=128)
        np.save(rf_path, real_feats)
        print(f"real features {real_feats.shape} in {time.time()-t0:.1f}s", flush=True)

    # --- real latents (cached, scaled) ---
    real = {}
    for model_name, tag, sf in [("kl-f4", "kl", KL_SCALE), ("vq-f4", "vq", VQ_SCALE)]:
        p = args.cache_dir / f"real_{tag}.npy"
        if p.exists():
            z = np.load(p)
            if len(z) != n:
                p.unlink(); z = None
        else:
            stage1, _ = load_stage1(model_name, (DIFFUSION_DIR / "weights" / "stage1").resolve(), device)
            t0 = time.time()
            raw = encode_images(stage1, imgs, n, device, batch_size=64)
            z = raw * sf
            np.save(p, z.astype(np.float32))
            print(f"real {tag} {z.shape} in {time.time()-t0:.1f}s", flush=True)
            del stage1
            torch.cuda.empty_cache()
        real[tag] = z.astype(np.float32)

    result = {
        "protocol": {"n": n, "sampler_batch": args.batch, "device": str(device),
                     "scale": {"kl-f4": KL_SCALE, "vq-f4": VQ_SCALE},
                     "real_feats": str(rf_path)},
        "real_val": {},
        "vq_minsnr5": {},
        "kl": {},
        "vq_vanilla": {},
    }

    # --- real VQ quant ON/OFF FID (for DiD) ---
    stage1_vq, _ = load_stage1("vq-f4", (DIFFUSION_DIR / "weights" / "stage1").resolve(), device)
    real_vq = real["vq"]
    real_on_imgs = decode_latents(stage1_vq, real_vq, VQ_SCALE, True, device, batch_size=16)
    real_off_imgs = decode_latents(stage1_vq, real_vq, VQ_SCALE, False, device, batch_size=16)
    real_on = fid_decomp(real_feats, inception_features(real_on_imgs, inception, device, batch_size=128))
    real_off = fid_decomp(real_feats, inception_features(real_off_imgs, inception, device, batch_size=128))
    result["real_val"]["vq_on"] = real_on
    result["real_val"]["vq_off"] = real_off
    print("real VQ ON", real_on, "OFF", real_off, flush=True)
    del real_on_imgs, real_off_imgs
    torch.cuda.empty_cache()

    # --- VQ minsnr5: quant ON/OFF DiD for 5 settings ---
    unet_vq, ck_vq = load_unet(CKPT / "ldm4_vqf4_minsnr5_60k_ema.pt", device)
    for sampler, steps in [("dpmsolver++", 10), ("dpmsolver++", 20), ("dpmsolver++", 50), ("dpmsolver++", 100), ("ddim", 50)]:
        key = f"{sampler}_{steps}"
        t0 = time.time()
        lat = generate_latents(unet_vq, sampler, steps, n, 42, args.batch, device)
        np.save(args.cache_dir / f"gen_vq_minsnr5_{sampler}_{steps}.npy", lat.numpy().astype(np.float32))
        lat_np = lat.numpy()
        # projection error
        _, proj_abs, proj_rel = quantize_and_error(stage1_vq, lat_np, VQ_SCALE, device, batch_size=16)
        # ON / OFF decode
        on_imgs = decode_latents(stage1_vq, lat_np, VQ_SCALE, True, device, batch_size=16)
        off_imgs = decode_latents(stage1_vq, lat_np, VQ_SCALE, False, device, batch_size=16)
        on = fid_decomp(real_feats, inception_features(on_imgs, inception, device, batch_size=128))
        off = fid_decomp(real_feats, inception_features(off_imgs, inception, device, batch_size=128))
        did = (off["fid"] - on["fid"]) - (real_off["fid"] - real_on["fid"])
        result["vq_minsnr5"][key] = {
            "fid_on": on, "fid_off": off, "did": float(did),
            "projection_l2_mean": float(np.mean(proj_abs)),
            "projection_rel_mean": float(np.mean(proj_rel)),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print(f"VQ minsnr {key} ON={on['fid']:.3f} OFF={off['fid']:.3f} DiD={did:.3f} "
              f"proj_rel={np.mean(proj_rel):.4f} ({time.time()-t0:.1f}s)", flush=True)
        del on_imgs, off_imgs, lat, lat_np
        torch.cuda.empty_cache()
    del unet_vq
    torch.cuda.empty_cache()

    # --- KL: 3 sampling seeds x DDIM50/DPM50 ---
    unet_kl, ck_kl = load_unet(CKPT / "ldm4_klf4_60k_ema.pt", device)
    stage1_kl, _ = load_stage1("kl-f4", (DIFFUSION_DIR / "weights" / "stage1").resolve(), device)
    for sampler, steps in [("ddim", 50), ("dpmsolver++", 50)]:
        for seed in [42, 123, 819]:
            t0 = time.time()
            lat = generate_latents(unet_kl, sampler, steps, n, seed, args.batch, device)
            np.save(args.cache_dir / f"gen_kl_{sampler}_{steps}_seed{seed}.npy", lat.numpy().astype(np.float32))
            imgs01 = decode_latents(stage1_kl, lat.numpy(), KL_SCALE, False, device, batch_size=32)
            f = fid_decomp(real_feats, inception_features(imgs01, inception, device, batch_size=128))
            result["kl"][f"{sampler}_{steps}_seed{seed}"] = {
                "fid": f, "elapsed_sec": round(time.time()-t0, 1),
                "ckpt_step": ck_kl.get("step"),
            }
            print(f"KL {sampler} {steps} seed{seed} FID={f['fid']:.3f} ({time.time()-t0:.1f}s)", flush=True)
            del imgs01, lat
            torch.cuda.empty_cache()
    del unet_kl
    torch.cuda.empty_cache()

    # --- Vanilla VQ: DPM++ 10/20/50/100 ---
    unet_vqv, ck_vqv = load_unet(CKPT / "ldm4_vqf4_60k_ema.pt", device)
    for steps in [10, 20, 50, 100]:
        t0 = time.time()
        lat = generate_latents(unet_vqv, "dpmsolver++", steps, n, 42, args.batch, device)
        np.save(args.cache_dir / f"gen_vq_vanilla_dpmsolver++_{steps}.npy", lat.numpy().astype(np.float32))
        imgs01 = decode_latents(stage1_vq, lat.numpy(), VQ_SCALE, True, device, batch_size=16)
        f = fid_decomp(real_feats, inception_features(imgs01, inception, device, batch_size=128))
        result["vq_vanilla"][f"dpmsolver++_{steps}"] = {
            "fid": f, "ckpt_step": ck_vqv.get("step"), "elapsed_sec": round(time.time()-t0, 1),
        }
        print(f"VQ vanilla DPM {steps} FID={f['fid']:.3f} ({time.time()-t0:.1f}s)", flush=True)
        del imgs01, lat
        torch.cuda.empty_cache()
    del unet_vqv
    torch.cuda.empty_cache()

    save_json(args.out_dir / "t0_3.json", result)
    print("saved t0_3", flush=True)


if __name__ == "__main__":
    main()
