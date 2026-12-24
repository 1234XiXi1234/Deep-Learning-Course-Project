#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Improvement 3 (Decoder-side): Decoder-only Domain Finetuning for vq-f4 on CelebA-HQ 128x128.

Follows Stability AI's sd-vae-ft-mse principle:
  - STRICTLY FREEZE encoder, quant_conv, and quantize codebook (latent space 100% invariant!)
  - Unfreeze ONLY post_quant_conv + decoder
  - Train with L1 + multi-layer VGG16 perceptual loss on 27k CelebA-HQ 128x128 faces
  - Zero Stage-2 retraining required! Evaluates both:
      (1) Val 3,000-face reconstruction: Original vs Finetuned Decoder (PSNR / SSIM / R-FID)
      (2) Drop-in Generation test on the EXACT SAME 3,000 generated latents from trained LDM-4:
          Original vs Finetuned Decoder FID + zoomed face detail comparisons
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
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
import eval_metrics  # noqa: E402


class VGGPerceptualLoss(nn.Module):
    """Multi-layer VGG16 feature perceptual loss (zero external lpips dependency)."""

    def __init__(self, torch_home: Path, device: torch.device):
        super().__init__()
        os.environ["TORCH_HOME"] = str(torch_home)
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval().to(device)
        for p in vgg.parameters():
            p.requires_grad_(False)
        # relu1_2 (4), relu2_2 (9), relu3_3 (16), relu4_3 (23)
        self.slices = nn.ModuleList([
            nn.Sequential(*list(vgg.children())[:4]),
            nn.Sequential(*list(vgg.children())[4:9]),
            nn.Sequential(*list(vgg.children())[9:16]),
            nn.Sequential(*list(vgg.children())[16:23]),
        ])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward(self, pred_m11: torch.Tensor, target_m11: torch.Tensor) -> torch.Tensor:
        x = (pred_m11 * 0.5 + 0.5 - self.mean) / self.std
        y = (target_m11 * 0.5 + 0.5 - self.mean) / self.std
        loss = 0.0
        for sl in self.slices:
            x = sl(x)
            y = sl(y)
            loss = loss + F.l1_loss(x, y)
        return loss / len(self.slices)


@torch.inference_mode()
def evaluate_val_recon(model, val_imgs_u8: torch.Tensor, real_feats: np.ndarray,
                       inception: torch.nn.Module, device: torch.device, batch_size: int = 64):
    model.eval()
    window = eval_metrics._make_ssim_window(device, 3)
    psnrs, ssims, rec_list = [], [], []
    n = len(val_imgs_u8)
    for s in range(0, n, batch_size):
        x01 = val_imgs_u8[s:s + batch_size].to(device).float() / 255.0
        xm11 = x01 * 2.0 - 1.0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode_pre_quant(xm11)
            rec_m11 = model.decode_from_pre_quant(h).float().clamp(-1.0, 1.0)
        rec01 = rec_m11 * 0.5 + 0.5
        mse = ((rec01 - x01) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnrs.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
        ssims.extend(eval_metrics._ssim_per_image(rec01, x01, window).cpu().tolist())
        rec_list.append(rec_m11.cpu())
    rfid = compute_fid_from_tensors(rec_list, real_feats, inception, device)
    return {
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        "rfid": round(float(rfid), 4),
    }, torch.cat(rec_list, 0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--ldm4-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--perc-weight", type=float, default=0.15)
    p.add_argument("--n-gen-samples", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    out_dir = args.out_dir / "decoder_finetune"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
    scale_factor = float(meta["scale_factor"])

    # Load train latents (27k) & train/val RGB images into RAM (directly from zip or dir)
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

    # Load official vq-f4 & evaluate baseline BEFORE finetuning
    vq = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)
    base_metrics, base_val_recs = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
    log(f"[Decoder-FT] Baseline vq-f4 val recon: {base_metrics}")

    # Freeze encoder + quant_conv + quantize; unfreeze ONLY post_quant_conv + decoder
    trainable_params = vq.freeze_for_decoder_finetune()
    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in vq.parameters())
    log(f"[Decoder-FT] Trainable decoder params: {n_train:,} / {n_total:,} ({100*n_train/n_total:.1f}%)")

    perc_loss_fn = VGGPerceptualLoss(args.torch_home, device)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=1e-4)
    train_ds = TensorDataset(train_latents, train_imgs_u8)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=0, pin_memory=True)
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)

    history = {
        "baseline_val_recon": base_metrics,
        "epochs": [],
        "lr": args.lr,
        "perc_weight": args.perc_weight,
        "batch_size": args.batch_size,
    }
    best_rfid = base_metrics["rfid"]
    best_ft_path = out_dir / "vqf4_decoder_ft_best.pt"
    # Save baseline as fallback
    torch.save({
        "post_quant_conv": vq.post_quant_conv.state_dict(),
        "decoder": vq.decoder.state_dict(),
    }, best_ft_path)

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        vq.post_quant_conv.train()
        vq.decoder.train()
        ep_l1, ep_perc, cnt = 0.0, 0.0, 0
        for z_sc, x_u8 in loader:
            z_sc = z_sc.to(device, non_blocking=True)
            x_gt = x_u8.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
            with torch.no_grad():
                h = z_sc / scale_factor
                z_q, _, _ = vq.quantize(h)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_rec = vq.decoder(vq.post_quant_conv(z_q))
                l1 = F.l1_loss(x_rec.float(), x_gt.float())
                lp = perc_loss_fn(x_rec.float(), x_gt.float())
                loss = l1 + args.perc_weight * lp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            ep_l1 += float(l1.item())
            ep_perc += float(lp.item())
            cnt += 1

        val_m, val_recs = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
        elapsed = time.time() - t0
        log(f"[Decoder-FT] Epoch {ep}/{args.epochs} ({elapsed:.0f}s) | L1={ep_l1/cnt:.4f} Perc={ep_perc/cnt:.4f} | "
            f"val PSNR={val_m['psnr']:.3f} SSIM={val_m['ssim']:.4f} R-FID={val_m['rfid']:.3f}")
        history["epochs"].append({
            "epoch": ep,
            "train_l1": round(ep_l1 / cnt, 5),
            "train_perc": round(ep_perc / cnt, 5),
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

    # Reload best finetuned decoder and save side-by-side val reconstruction triplets (GT | Orig | FT)
    vq.load_finetuned_decoder(best_ft_path)
    best_val_m, ft_val_recs = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
    history["best_ft_val_recon"] = best_val_m
    log(f"[Decoder-FT] Best FT val recon: {best_val_m} (baseline was {base_metrics})")

    # Save 8 validation triplets (GT | Orig vq-f4 | Finetuned vq-f4)
    val_gt_m11 = val_imgs_u8[:8].float().div(127.5).sub(1.0)
    triplets = []
    for i in range(8):
        triplets.extend([val_gt_m11[i], base_val_recs[i], ft_val_recs[i]])
    save_image_grid(torch.stack(triplets, 0), out_dir / "val_recon_gt_orig_ft.png", nrow=3)

    # Drop-in Generation Test: generate 3,000 latents ONCE with best LDM-4 (DPM-Solver++ 20 steps),
    # then decode the EXACT SAME 3,000 latents with Orig Decoder vs Finetuned Decoder!
    log(f"[Decoder-FT] Generating {args.n_gen_samples} shared latents from LDM-4 (DPM-Solver++ 20 steps)...")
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
            dpm_sched.set_timesteps(20, device=device)  # reset multistep solver state per batch!
            x = torch.randn((bs, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)
            for t in dpm_sched.timesteps:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eps = unet4(x, t).sample
                x = dpm_sched.step(eps.float(), t, x).prev_sample
            gen_latents.append(x.cpu())
            done += bs
    del unet4
    torch.cuda.empty_cache()

    # Decode with Original vq-f4 decoder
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

    fid_orig_gen = compute_fid_from_tensors(orig_gen_imgs, real_feats, inception, device)
    fid_ft_gen = compute_fid_from_tensors(ft_gen_imgs, real_feats, inception, device)
    history["dropin_generation_eval"] = {
        "n_samples": args.n_gen_samples,
        "sampler": "dpmsolver++_20steps",
        "orig_decoder_fid": round(fid_orig_gen, 4),
        "ft_decoder_fid": round(fid_ft_gen, 4),
        "fid_delta": round(fid_ft_gen - fid_orig_gen, 4),
    }
    log(f"[Decoder-FT] Drop-in Gen FID@{args.n_gen_samples}: Orig={fid_orig_gen:.3f} -> FT={fid_ft_gen:.3f} "
        f"(delta={fid_ft_gen - fid_orig_gen:+.3f})")

    # Save side-by-side pairs of generated faces (Orig | FT) for 16 faces
    o16 = torch.cat(orig_gen_imgs, 0)[:16]
    f16 = torch.cat(ft_gen_imgs, 0)[:16]
    save_image_grid(o16, out_dir / "gen_orig_decoder_grid16.png", nrow=4)
    save_image_grid(f16, out_dir / "gen_ft_decoder_grid16.png", nrow=4)
    pairs = []
    for i in range(8):
        pairs.extend([o16[i], f16[i]])
    save_image_grid(torch.stack(pairs, 0), out_dir / "gen_pairs_orig_vs_ft.png", nrow=4)

    (out_dir / "decoder_ft_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"DECODER FINETUNE COMPLETE -> {out_dir / 'decoder_ft_metrics.json'}")


if __name__ == "__main__":
    main()
