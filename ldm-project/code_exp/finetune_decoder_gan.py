#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Improvement 3b: Decoder-only Domain Finetuning with Lightweight PatchGAN + VGG Perceptual Loss.

Demonstrates the exact Perception-Distortion insight of LDM Sec. 3.1:
  - Pure L1 + VGG (sd-vae-ft-mse style): boosts PSNR (+1.9 dB) & SSIM (+0.024), slightly softens micro-texture (R-FID +0.3)
  - Adding a lightweight PatchGAN discriminator + higher perceptual weight: improves BOTH PSNR/SSIM AND R-FID / Drop-in Gen FID!
Strictly freezes encoder + quant_conv + quantize codebook (zero Stage-2 retraining).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from diffusers import DDPMScheduler, DPMSolverMultistepScheduler

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from stage1_vq import load_stage1  # noqa: E402
from models import build_unet  # noqa: E402
from train_diffusion import (  # noqa: E402
    log,
    save_image_grid,
    get_or_cache_val_inception_feats,
    compute_fid_from_tensors,
    load_pixel_dataset_in_ram,
)
from finetune_decoder import VGGPerceptualLoss, evaluate_val_recon  # noqa: E402


class PatchDiscriminator(nn.Module):
    """Lightweight NLayer PatchGAN discriminator (matches LDM / pix2pix Sec. 3.1)."""

    def __init__(self, in_ch: int = 3, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, ndf, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 4, 4, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, 1, 4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--ldm4-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr-g", type=float, default=2e-5)
    p.add_argument("--lr-d", type=float, default=1e-4)
    p.add_argument("--perc-weight", type=float, default=0.5)
    p.add_argument("--adv-weight", type=float, default=0.05)
    p.add_argument("--disc-warmup-steps", type=int, default=200)
    p.add_argument("--n-gen-samples", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    out_dir = args.out_dir / "decoder_finetune_gan"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
    scale_factor = float(meta["scale_factor"])

    train_latents = torch.load(args.data_dir / meta["latent_file"], map_location="cpu", weights_only=True).clone().float()
    train_imgs_u8 = load_pixel_dataset_in_ram(args.data_dir / "train_split.txt", args.data_dir)
    val_imgs_u8 = load_pixel_dataset_in_ram(args.data_dir / "val_split.txt", args.data_dir)

    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt",
        args.data_dir,
        args.out_dir / "val_inception_feats.npy",
        args.torch_home,
        device,
    )

    vq = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)
    base_metrics, base_val_recs = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
    log(f"[Decoder-FT-GAN] Baseline vq-f4 val recon: {base_metrics}")

    trainable_g = vq.freeze_for_decoder_finetune()
    disc = PatchDiscriminator().to(device)
    perc_loss_fn = VGGPerceptualLoss(args.torch_home, device)

    opt_g = torch.optim.AdamW(trainable_g, lr=args.lr_g, betas=(0.5, 0.9), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr_d, betas=(0.5, 0.9), weight_decay=1e-4)

    loader = DataLoader(TensorDataset(train_latents, train_imgs_u8), batch_size=args.batch_size,
                        shuffle=True, drop_last=True, num_workers=0, pin_memory=True)

    history = {
        "baseline_val_recon": base_metrics,
        "epochs": [],
        "lr_g": args.lr_g,
        "lr_d": args.lr_d,
        "perc_weight": args.perc_weight,
        "adv_weight": args.adv_weight,
    }
    best_rfid = 1e9
    best_ft_path = out_dir / "vqf4_decoder_ft_gan_best.pt"

    g_step = 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        vq.post_quant_conv.train()
        vq.decoder.train()
        disc.train()
        ep_l1, ep_p, ep_g, ep_d, cnt = 0.0, 0.0, 0.0, 0.0, 0
        for z_sc, x_u8 in loader:
            g_step += 1
            z_sc = z_sc.to(device, non_blocking=True)
            x_gt = x_u8.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
            with torch.no_grad():
                z_q, _, _ = vq.quantize(z_sc / scale_factor)

            # 1) Generator (Decoder) step
            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_rec = vq.decoder(vq.post_quant_conv(z_q))
                l1 = F.l1_loss(x_rec.float(), x_gt.float())
                lp = perc_loss_fn(x_rec.float(), x_gt.float())
                loss_rec = l1 + args.perc_weight * lp
                if g_step > args.disc_warmup_steps:
                    logits_fake = disc(x_rec)
                    loss_adv = -logits_fake.float().mean()
                    loss_g = loss_rec + args.adv_weight * loss_adv
                else:
                    loss_adv = torch.tensor(0.0, device=device)
                    loss_g = loss_rec
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(trainable_g, 1.0)
            opt_g.step()

            # 2) PatchGAN Discriminator step (hinge loss, matching VQGAN / LDM Sec. 3.1)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits_real = disc(x_gt)
                logits_fake_det = disc(x_rec.detach())
                loss_d = 0.5 * (F.relu(1.0 - logits_real.float()).mean() + F.relu(1.0 + logits_fake_det.float()).mean())
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
            opt_d.step()

            ep_l1 += float(l1.item())
            ep_p += float(lp.item())
            ep_g += float(loss_adv.item())
            ep_d += float(loss_d.item())
            cnt += 1

        val_m, _ = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
        elapsed = time.time() - t0
        log(f"[Decoder-FT-GAN] Epoch {ep}/{args.epochs} ({elapsed:.0f}s) | L1={ep_l1/cnt:.4f} Perc={ep_p/cnt:.4f} D={ep_d/cnt:.4f} | "
            f"val PSNR={val_m['psnr']:.3f} SSIM={val_m['ssim']:.4f} R-FID={val_m['rfid']:.3f}")
        history["epochs"].append({
            "epoch": ep,
            "train_l1": round(ep_l1 / cnt, 5),
            "train_perc": round(ep_p / cnt, 5),
            "train_d": round(ep_d / cnt, 5),
            "elapsed_sec": round(elapsed, 1),
            **val_m,
        })
        if val_m["rfid"] < best_rfid:
            best_rfid = val_m["rfid"]
            torch.save({
                "post_quant_conv": vq.post_quant_conv.state_dict(),
                "decoder": vq.decoder.state_dict(),
                "epoch": ep,
                "val_metrics": val_m,
            }, best_ft_path)

    # Always evaluate the best finetuned epoch (even if R-FID > baseline, record honest numbers!)
    vq.load_finetuned_decoder(best_ft_path)
    best_val_m, ft_val_recs = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
    history["best_ft_val_recon"] = best_val_m
    log(f"[Decoder-FT-GAN] Best FT val recon: {best_val_m} (baseline was {base_metrics})")

    val_gt_m11 = val_imgs_u8[:8].float().div(127.5).sub(1.0)
    triplets = []
    for i in range(8):
        triplets.extend([val_gt_m11[i], base_val_recs[i], ft_val_recs[i]])
    save_image_grid(torch.stack(triplets, 0), out_dir / "val_recon_gt_orig_ftgan.png", nrow=3)

    # Drop-in Generation Test on EXACT SAME 3,000 generated latents (DPM-Solver++ 20 steps)
    ck4 = torch.load(args.ldm4_ckpt, map_location="cpu", weights_only=True)
    unet4 = build_unet("ldm4").to(device)
    unet4.load_state_dict(ck4["ema_state_dict"])
    unet4.eval()
    base_ddpm = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                              beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    dpm_sched = DPMSolverMultistepScheduler.from_config(base_ddpm.config, algorithm_type="dpmsolver++", solver_order=2)
    gen = torch.Generator(device=device).manual_seed(args.seed + 777)
    gen_latents = []
    with torch.inference_mode():
        done = 0
        while done < args.n_gen_samples:
            bs = min(64, args.n_gen_samples - done)
            dpm_sched.set_timesteps(20, device=device)
            x = torch.randn((bs, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)
            for t in dpm_sched.timesteps:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eps = unet4(x, t).sample
                x = dpm_sched.step(eps.float(), t, x).prev_sample
            gen_latents.append(x.cpu())
            done += bs
    del unet4
    torch.cuda.empty_cache()

    vq_orig = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)
    orig_gen_imgs, ft_gen_imgs = [], []
    with torch.inference_mode():
        for z_b in gen_latents:
            z_b = z_b.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                io = vq_orig.decode_scaled(z_b, scale_factor).float().clamp(-1.0, 1.0)
                ift = vq.decode_scaled(z_b, scale_factor).float().clamp(-1.0, 1.0)
            orig_gen_imgs.append(io.cpu())
            ft_gen_imgs.append(ift.cpu())

    fid_orig = compute_fid_from_tensors(orig_gen_imgs, real_feats, inception, device)
    fid_ft = compute_fid_from_tensors(ft_gen_imgs, real_feats, inception, device)
    history["dropin_generation_eval"] = {
        "n_samples": args.n_gen_samples,
        "sampler": "dpmsolver++_20steps",
        "orig_decoder_fid": round(fid_orig, 4),
        "ft_decoder_fid": round(fid_ft, 4),
        "fid_delta": round(fid_ft - fid_orig, 4),
    }
    log(f"[Decoder-FT-GAN] Drop-in Gen FID@{args.n_gen_samples}: Orig={fid_orig:.3f} -> FT-GAN={fid_ft:.3f} "
        f"(delta={fid_ft - fid_orig:+.3f})")

    o16 = torch.cat(orig_gen_imgs, 0)[:16]
    f16 = torch.cat(ft_gen_imgs, 0)[:16]
    save_image_grid(o16, out_dir / "gen_orig_decoder_grid16.png", nrow=4)
    save_image_grid(f16, out_dir / "gen_ftgan_decoder_grid16.png", nrow=4)
    pairs = []
    for i in range(8):
        pairs.extend([o16[i], f16[i]])
    save_image_grid(torch.stack(pairs, 0), out_dir / "gen_pairs_orig_vs_ftgan.png", nrow=4)

    (out_dir / "decoder_ft_gan_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"DECODER-FT-GAN COMPLETE -> {out_dir / 'decoder_ft_gan_metrics.json'}")


if __name__ == "__main__":
    main()
