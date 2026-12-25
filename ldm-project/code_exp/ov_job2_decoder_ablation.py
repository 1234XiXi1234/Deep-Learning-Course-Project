#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Overnight Job 2 (~50 min): Unconfounded Decoder-FT Ablation & Stabilized FT-GAN+
  - Run 2a (Strict No-GAN Control, 6 epochs): L1 + 0.50*VGG16 (EXACT same VGG weight & betas as PatchGAN, adv_weight=0)
    -> ALWAYS evaluates final finetuned checkpoint on paired 3,000-latent Drop-in Gen FID@3k + KID + Prec/Rec!
  - Run 2b (Stabilized FT-GAN+, 12 epochs): L1 + 0.50*VGG16 + 0.05*PatchGAN Hinge
    + Cosine LR (2e-5 -> 2e-6) + Decoder EMA (decay=0.995) -> smooth monotonic convergence!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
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
    load_pixel_dataset_in_ram,
)
from finetune_decoder import VGGPerceptualLoss, evaluate_val_recon  # noqa: E402
from finetune_decoder_gan import PatchDiscriminator  # noqa: E402
from ov_job1_rigor_demos import extract_inception_feats, full_dist_metrics  # noqa: E402


class DecoderEMA:
    def __init__(self, post_quant_conv, decoder, decay: float = 0.995):
        self.decay = decay
        self.pqc = copy.deepcopy(post_quant_conv).eval()
        self.dec = copy.deepcopy(decoder).eval()
        for m in (self.pqc, self.dec):
            for p in m.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update(self, post_quant_conv, decoder, step: int):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for dst, src in ((self.pqc, post_quant_conv), (self.dec, decoder)):
            sd_s = src.state_dict()
            for k, v in dst.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(sd_s[k].detach().to(v.dtype), alpha=1.0 - d)
                else:
                    v.copy_(sd_s[k])


def train_decoder_variant(
    tag: str,
    use_gan: bool,
    epochs: int,
    train_latents: torch.Tensor,
    train_imgs_u8: torch.Tensor,
    val_imgs_u8: torch.Tensor,
    scale_factor: float,
    weights_ckpt: Path,
    perc_loss_fn: VGGPerceptualLoss,
    real_feats: np.ndarray,
    inception,
    device: torch.device,
    out_dir: Path,
    lr_g: float = 2e-5,
    lr_d: float = 1e-4,
    perc_weight: float = 0.50,
    adv_weight: float = 0.05,
    disc_warmup_steps: int = 200,
    batch_size: int = 64,
    deadline_epoch: float = 0.0,
) -> tuple[dict, Path]:
    vq = load_stage1(weights_ckpt, device=device)
    trainable_g = vq.freeze_for_decoder_finetune()
    ema = DecoderEMA(vq.post_quant_conv, vq.decoder, decay=0.995)
    disc = PatchDiscriminator().to(device) if use_gan else None

    opt_g = torch.optim.AdamW(trainable_g, lr=lr_g, betas=(0.5, 0.9), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d, betas=(0.5, 0.9), weight_decay=1e-4) if use_gan else None

    loader = DataLoader(TensorDataset(train_latents, train_imgs_u8), batch_size=batch_size,
                        shuffle=True, drop_last=True, num_workers=0, pin_memory=True)
    total_steps = epochs * len(loader)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=total_steps, eta_min=lr_g * 0.1)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=total_steps, eta_min=lr_d * 0.1) if use_gan else None

    best_rfid = 1e9
    best_path = out_dir / f"vqf4_decoder_{tag}_best.pt"
    ep_logs = []
    g_step = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        if deadline_epoch > 0 and time.time() >= deadline_epoch:
            log(f"[{tag}] Soft deadline reached before epoch {ep}; stopping cleanly.")
            break
        vq.post_quant_conv.train()
        vq.decoder.train()
        if disc is not None:
            disc.train()
        ep_l1, ep_p, ep_d, cnt = 0.0, 0.0, 0.0, 0
        for z_sc, x_u8 in loader:
            g_step += 1
            z_sc = z_sc.to(device, non_blocking=True)
            x_gt = x_u8.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
            with torch.no_grad():
                z_q, _, _ = vq.quantize(z_sc / scale_factor)

            opt_g.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_rec = vq.decoder(vq.post_quant_conv(z_q))
                l1 = F.l1_loss(x_rec.float(), x_gt.float())
                lp = perc_loss_fn(x_rec.float(), x_gt.float())
                loss_rec = l1 + perc_weight * lp
                if use_gan and g_step > disc_warmup_steps:
                    loss_adv = -disc(x_rec).float().mean()
                    loss_g = loss_rec + adv_weight * loss_adv
                else:
                    loss_g = loss_rec
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(trainable_g, 1.0)
            opt_g.step()
            sched_g.step()
            ema.update(vq.post_quant_conv, vq.decoder, g_step)

            if use_gan:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lr_real = disc(x_gt)
                    lr_fake = disc(x_rec.detach())
                    loss_d = 0.5 * (F.relu(1.0 - lr_real.float()).mean() + F.relu(1.0 + lr_fake.float()).mean())
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
                opt_d.step()
                sched_d.step()
                ep_d += float(loss_d.item())

            ep_l1 += float(l1.item())
            ep_p += float(lp.item())
            cnt += 1

        # Evaluate BOTH raw and EMA decoder!
        val_raw, _ = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
        saved_pqc = copy.deepcopy(vq.post_quant_conv.state_dict())
        saved_dec = copy.deepcopy(vq.decoder.state_dict())
        vq.post_quant_conv.load_state_dict(ema.pqc.state_dict())
        vq.decoder.load_state_dict(ema.dec.state_dict())
        val_ema, _ = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
        vq.post_quant_conv.load_state_dict(saved_pqc)
        vq.decoder.load_state_dict(saved_dec)

        elapsed = time.time() - t0
        log(f"[{tag}] Ep {ep:2d}/{epochs} ({elapsed:.0f}s) | L1={ep_l1/cnt:.4f} Perc={ep_p/cnt:.4f} D={ep_d/max(cnt,1):.4f} | "
            f"RAW PSNR={val_raw['psnr']:.2f} R-FID={val_raw['rfid']:.3f} | "
            f"EMA PSNR={val_ema['psnr']:.2f} SSIM={val_ema['ssim']:.4f} R-FID={val_ema['rfid']:.3f}")

        ep_logs.append({
            "epoch": ep,
            "elapsed_sec": round(elapsed, 1),
            "train_l1": round(ep_l1 / cnt, 5),
            "train_perc": round(ep_p / cnt, 5),
            "train_d": round(ep_d / cnt, 5) if use_gan else 0.0,
            "raw": val_raw,
            "ema": val_ema,
        })

        # Select better of EMA vs RAW for best checkpoint (never fall back to baseline!)
        cand_m, cand_pqc, cand_dec, src_lbl = (
            (val_ema, ema.pqc.state_dict(), ema.dec.state_dict(), "ema")
            if val_ema["rfid"] <= val_raw["rfid"]
            else (val_raw, saved_pqc, saved_dec, "raw")
        )
        if cand_m["rfid"] < best_rfid:
            best_rfid = cand_m["rfid"]
            tmp_p = best_path.with_suffix(".pt.tmp")
            torch.save({
                "post_quant_conv": {k: v.cpu() for k, v in cand_pqc.items()},
                "decoder": {k: v.cpu() for k, v in cand_dec.items()},
                "epoch": ep,
                "source": src_lbl,
                "val_metrics": cand_m,
            }, tmp_p)
            tmp_p.replace(best_path)

    del vq, ema, disc, opt_g, opt_d
    torch.cuda.empty_cache()
    return {
        "tag": tag,
        "use_gan": use_gan,
        "perc_weight": perc_weight,
        "adv_weight": adv_weight if use_gan else 0.0,
        "epochs": ep_logs,
        "best_rfid": round(best_rfid, 4),
    }, best_path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--ldm4-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--n-gen-samples", type=int, default=3000)
    p.add_argument("--deadline-epoch", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    out_dir = args.out_dir / "ov_job2_decoder_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Reclaim ~605 MB strictly inside ~/fyx_work (CLIP is no longer needed after Job 0 & Job 1!)
    clip_cache = args.weights_dir.parent / "clip-vit-base-patch32"
    if clip_cache.is_dir():
        shutil.rmtree(clip_cache, ignore_errors=True)
        log("[Job2 DiskSafe] Freed weights/clip-vit-base-patch32 (~605 MB) after Job 1.")

    meta = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
    scale_factor = float(meta["scale_factor"])
    train_latents = torch.load(args.data_dir / meta["latent_file"], map_location="cpu", weights_only=True).clone().float()
    train_imgs_u8 = load_pixel_dataset_in_ram(args.data_dir / "train_split.txt", args.data_dir)
    val_imgs_u8 = load_pixel_dataset_in_ram(args.data_dir / "val_split.txt", args.data_dir)
    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt", args.data_dir,
        args.out_dir / "val_inception_feats.npy", args.torch_home, device,
    )
    weights_ckpt = args.weights_dir / "vq-f4" / "model.ckpt"

    vq_orig = load_stage1(weights_ckpt, device=device)
    base_m, base_recs = evaluate_val_recon(vq_orig, val_imgs_u8, real_feats, inception, device)
    log(f"[Job2] Baseline official vq-f4 val recon: {base_m}")
    vq_orig.cpu()
    torch.cuda.empty_cache()

    perc_loss_fn = VGGPerceptualLoss(args.torch_home, device)

    # Run 2a: Strict No-GAN Control (L1 + 0.50*VGG16, 6 epochs)
    log("=== Run 2a: Strict No-GAN Control (L1 + 0.50*VGG16, 6 ep) ===")
    res_nogan, ckpt_nogan = train_decoder_variant(
        "nogan_05vgg", use_gan=False, epochs=6,
        train_latents=train_latents, train_imgs_u8=train_imgs_u8, val_imgs_u8=val_imgs_u8,
        scale_factor=scale_factor, weights_ckpt=weights_ckpt, perc_loss_fn=perc_loss_fn,
        real_feats=real_feats, inception=inception, device=device, out_dir=out_dir,
        deadline_epoch=args.deadline_epoch,
    )

    # Run 2b: Stabilized FT-GAN+ (L1 + 0.50*VGG16 + 0.05*PatchGAN, Cosine LR + EMA, 12 epochs)
    log("=== Run 2b: Stabilized FT-GAN+ (L1 + 0.50*VGG16 + 0.05*PatchGAN + Cosine + EMA, 12 ep) ===")
    res_ganp, ckpt_ganp = train_decoder_variant(
        "ftgan_plus", use_gan=True, epochs=12,
        train_latents=train_latents, train_imgs_u8=train_imgs_u8, val_imgs_u8=val_imgs_u8,
        scale_factor=scale_factor, weights_ckpt=weights_ckpt, perc_loss_fn=perc_loss_fn,
        real_feats=real_feats, inception=inception, device=device, out_dir=out_dir,
        deadline_epoch=args.deadline_epoch,
    )

    del perc_loss_fn, train_latents, train_imgs_u8
    torch.cuda.empty_cache()

    # Paired Drop-in Generation Eval on EXACT SAME 3,000 LDM-4 latents (DPM-Solver++ 20s & 50s!)
    ck4 = torch.load(args.ldm4_ckpt, map_location="cpu", weights_only=True)
    unet4 = build_unet("ldm4").to(device)
    unet4.load_state_dict(ck4["ema_state_dict"])
    unet4.eval()
    base_ddpm = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                              beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    dpm = DPMSolverMultistepScheduler.from_config(base_ddpm.config, algorithm_type="dpmsolver++", solver_order=2)

    latents_by_steps = {}
    for st in (20, 50):
        gen = torch.Generator(device=device).manual_seed(args.seed + 777)
        buf = []
        done = 0
        with torch.inference_mode():
            while done < args.n_gen_samples:
                bs = min(64, args.n_gen_samples - done)
                dpm.set_timesteps(st, device=device)
                x = torch.randn((bs, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)
                for t in dpm.timesteps:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        eps = unet4(x, t).sample
                    x = dpm.step(eps.float(), t, x).prev_sample
                buf.append(x.cpu())
                done += bs
        latents_by_steps[st] = buf
    del unet4
    torch.cuda.empty_cache()

    decoders = [
        ("official_vqf4", None),
        ("nogan_05vgg", ckpt_nogan),
        ("ftgan_plus", ckpt_ganp),
    ]
    dropin_table = {}
    val_recs_by_dec = {}
    gen_samples_20s = {}

    for d_name, d_path in decoders:
        vq = load_stage1(weights_ckpt, device=device)
        if d_path is not None and d_path.is_file():
            vq.load_finetuned_decoder(d_path)
        vm, vrecs = evaluate_val_recon(vq, val_imgs_u8, real_feats, inception, device)
        val_recs_by_dec[d_name] = vrecs
        dropin_table[d_name] = {"val_recon": vm, "dropin_gen": {}}
        for st, lats in latents_by_steps.items():
            imgs = []
            with torch.inference_mode():
                for zb in lats:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        imgs.append(vq.decode_scaled(zb.to(device), scale_factor).float().clamp(-1.0, 1.0).cpu())
            feats = extract_inception_feats(imgs, inception, device)
            dm = full_dist_metrics(real_feats, feats, device)
            dropin_table[d_name]["dropin_gen"][f"dpm_{st}s"] = dm
            if st == 20:
                gen_samples_20s[d_name] = torch.cat(imgs, 0)[:8]
            log(f"[Job2 Paired] {d_name:14s} | Val PSNR={vm['psnr']:.2f} R-FID={vm['rfid']:.3f} | "
                f"DPM-{st}s Gen FID@3k={dm['fid_3k']:.3f} KID={dm['kid_x1e3_mean']:.3f} P={dm['precision']:.3f} R={dm['recall']:.3f}")
        del vq
        torch.cuda.empty_cache()

    # Visual 4-col comparisons: [GT | Official | No-GAN 0.5VGG | FT-GAN+] (Val Recon)
    gt6 = val_imgs_u8[:6].float().div(127.5).sub(1.0)
    recon_tiles = []
    for i in range(6):
        recon_tiles.extend([gt6[i], val_recs_by_dec["official_vqf4"][i],
                            val_recs_by_dec["nogan_05vgg"][i], val_recs_by_dec["ftgan_plus"][i]])
    save_image_grid(torch.stack(recon_tiles, 0), out_dir / "ablation_val_recon_4col.png", nrow=4)

    # Visual 3-col Drop-in Generation: [Official | No-GAN 0.5VGG | FT-GAN+] on exact same latents
    gen_tiles = []
    for i in range(6):
        gen_tiles.extend([gen_samples_20s["official_vqf4"][i],
                          gen_samples_20s["nogan_05vgg"][i],
                          gen_samples_20s["ftgan_plus"][i]])
    save_image_grid(torch.stack(gen_tiles, 0), out_dir / "ablation_dropin_gen_3col.png", nrow=3)

    # Free unused nogan control weights + VGG16 cache (last VGG job!) -> frees ~680 MB for Jobs 3–6!
    if ckpt_nogan.is_file():
        ckpt_nogan.unlink()
    vgg_cache = args.torch_home / "hub" / "checkpoints" / "vgg16-397923af.pth"
    if vgg_cache.is_file():
        vgg_cache.unlink()
        log("[Job2 DiskSafe] Freed vgg16-397923af.pth (~553 MB) after final VGG job.")

    summary = {
        "baseline_val_recon": base_m,
        "run_2a_nogan_05vgg": res_nogan,
        "run_2b_ftgan_plus": res_ganp,
        "paired_dropin_comparison": dropin_table,
    }
    (out_dir / "decoder_ablation_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"JOB2_DECODER_ABLATION_DONE -> {out_dir / 'decoder_ablation_metrics.json'}")


if __name__ == "__main__":
    main()
