#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Control: add noise proportional to each latent channel's std.

Same as quick_mech robustness, but the Gaussian noise is multiplied by the
per-channel std (measured on 3000 val latents), so every channel receives the
same *relative* perturbation.  This separates "decoder robustness" from
"KL channels have very unequal scales".
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR.parent / "stage1_eval"))

from quick_mech import (  # noqa: E402
    KL_SCALE, VQ_SCALE, encode_raw, quality_stats,
    load_stage1, setup_ldm_paths, load_val_images, batch_to_tensor,
)
from eval_metrics import _make_ssim_window  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image-dir", type=Path, default=None)
    p.add_argument("--weights-dir", type=Path, default=SCRIPT_DIR.parents[1] / "weights" / "stage1")
    p.add_argument("--third-party", type=Path, default=SCRIPT_DIR.parents[1] / "third_party")
    p.add_argument("--data-root", type=Path, default=SCRIPT_DIR.parent / "data")
    p.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "quick_results")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--noise-sigmas", default="0,0.05,0.1,0.25,0.5,1.0")
    p.add_argument("--noise-seeds", default="42,123,819")
    p.add_argument("--kl-ch-std", default="1.2577462196350098,1.0169354677200317,0.48168230056762695")
    p.add_argument("--vq-ch-std", default="0.7781243920326233,0.9652031064033508,1.1731011867523193")
    args = p.parse_args()
    if args.image_dir is None:
        c1 = args.data_root / "celebahq_128"
        c2 = SCRIPT_DIR.parents[1] / "celebahq_128"
        args.image_dir = c1 if c1.is_dir() else c2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_ldm_paths(args.third_party.resolve())
    names = [l.strip() for l in (args.data_root / "val_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    imgs_u8 = load_val_images(args.image_dir.resolve(), names)
    n = min(args.n, len(names))
    sigmas = [float(s) for s in args.noise_sigmas.split(",") if s.strip()]
    seeds = [int(s) for s in args.noise_seeds.split(",") if s.strip()]
    window = _make_ssim_window(device, 3)
    out = {"protocol": {"n": n, "noise": "sigma * per-channel std in scaled latent space",
                        "sigmas": sigmas, "seeds": seeds}, "models": {}}

    for model_name, ch_std in [("kl-f4", args.kl_ch_std), ("vq-f4", args.vq_ch_std)]:
        model, meta = load_stage1(model_name, args.weights_dir.resolve(), device)
        is_vq = model.kind == "vq"
        sf = VQ_SCALE if is_vq else KL_SCALE
        scale = torch.tensor([float(x) for x in ch_std.split(",")], device=device).view(1, 3, 1, 1)
        raw_list = []
        for start in range(0, n, args.batch_size):
            end = min(start + args.batch_size, n)
            x = batch_to_tensor(imgs_u8, start, end, device) * 2.0 - 1.0
            with torch.inference_mode():
                raw_list.append(encode_raw(model, x).detach().float().cpu().numpy())
        raw = torch.from_numpy(np.concatenate(raw_list, 0).astype(np.float32))
        gt_all = batch_to_tensor(imgs_u8, 0, n, device)
        variants = ["quant", "no_quant"] if is_vq else ["kl"]
        out["models"][model_name] = {}
        for variant in variants:
            rows = []
            for sigma in sigmas:
                psnrs, ssims = [], []
                for seed in seeds:
                    gen = torch.Generator(device=device).manual_seed(seed)
                    per_psnr, per_ssim = [], []
                    for start in range(0, n, args.batch_size):
                        end = min(start + args.batch_size, n)
                        z_raw = raw[start:end].to(device)
                        eps = torch.randn(z_raw.shape, generator=gen, device=device, dtype=torch.float32) * scale
                        z_noisy = z_raw + (sigma / sf) * eps
                        with torch.inference_mode():
                            if variant == "quant":
                                zq, _, _ = model.quantize(z_noisy)
                                rec = model.decode(zq)
                            else:
                                rec = model.decode(z_noisy)
                        rec01 = rec.clamp(-1.0, 1.0) * 0.5 + 0.5
                        psnr, ssim = quality_stats(gt_all[start:end], rec01, window)
                        per_psnr.append(psnr.cpu())
                        per_ssim.append(ssim.cpu())
                    psnrs.append(torch.cat(per_psnr).mean().item())
                    ssims.append(torch.cat(per_ssim).mean().item())
                rows.append({"sigma": sigma, "psnr": float(np.mean(psnrs)), "ssim": float(np.mean(ssims))})
            out["models"][model_name][variant] = rows
            print(model_name, variant, [(r["sigma"], round(r["psnr"], 3)) for r in rows], flush=True)
        del model
        torch.cuda.empty_cache()

    (args.out_dir / "quick_channelnoise.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
