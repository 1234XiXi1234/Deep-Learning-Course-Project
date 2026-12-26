#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Zero-Confounding Factor C Decoder-Only Finetuning & 3-Seed Drop-in Evaluator:
  - C1a (--variant c1a_vq_on)    : vq-f4 Quantizer-ON  Clean-FT (rebuilds deleted 14.11 baseline + 3-seed VQ official baseline!)
  - C1b (--variant c1b_vq_off)   : vq-f4 Quantizer-OFF Clean-FT (adapts decoder to continuous h; C1b - C1a isolates VQ codebook projection)
  - C2a (--variant c2a_kl_clean) : kl-f4 Clean-FT               (isolates OpenImages -> CelebA-HQ domain adaptation)
  - C2b (--variant c2b_kl_rae)   : kl-f4 RAE Noise-Aug FT       (C2b - C2a isolates decoder OOD exposure bias; selects by Epoch 2/4/6 Gen-FID@3k!)

Unified recipe (docs/07 §4, §6 & A800_Phase1_交接方案_20261226.md):
  - ONLY post_quant_conv + decoder unfrozen (encoder, quant_conv, quantize strictly frozen)
  - 6 epochs, BS=64, L1 + 0.50*VGG16 (NO GAN), AdamW(lr=2e-5, betas=(0.5, 0.9), wd=1e-4)
  - CosineAnnealingLR (2e-5 -> 2e-6), DecoderEMA(decay=0.995)
  - Pure FP32 Stage-1 latent encoding & Val Recon evaluation
  - NEVER deletes saved decoder checkpoints!
  - Full 3-seed (42, 123, 819) paired Drop-in Gen-FID@3k across DDIM-50 + DPM++ {10, 20, 50, 100s}
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import build_unet  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
from phase1_common import (  # noqa: E402
    EVAL_SAMPLERS_FULL,
    EVAL_SEEDS_3,
    atomic_torch_save,
    atomic_write_json,
    decode_latents_fp32,
    encode_images_fp32,
    evaluate_val_recon_fp32,
    extract_inception_feats,
    full_causal_metrics,
    generate_latents_uncond,
    get_or_cache_val_inception_feats,
    load_images_from_dir_or_zip,
    log,
    save_image_grid,
    summarize_3seed_records,
)


class VGGPerceptualLoss(nn.Module):
    """Multi-layer VGG16 feature perceptual loss (exact match to finetune_decoder.py / ov_job2)."""

    def __init__(self, torch_home: Path, device: torch.device):
        super().__init__()
        os.environ["TORCH_HOME"] = str(torch_home)
        from torchvision.models import vgg16, VGG16_Weights
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval().to(device)
        for p in vgg.parameters():
            p.requires_grad_(False)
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


class DecoderEMA:
    def __init__(self, post_quant_conv: nn.Module, decoder: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.pqc = copy.deepcopy(post_quant_conv).eval()
        self.dec = copy.deepcopy(decoder).eval()
        for m in (self.pqc, self.dec):
            for p in m.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update(self, post_quant_conv: nn.Module, decoder: nn.Module, step: int) -> None:
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        for dst, src in ((self.pqc, post_quant_conv), (self.dec, decoder)):
            sd_s = src.state_dict()
            for k, v in dst.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(sd_s[k].detach().to(v.dtype), alpha=1.0 - d)
                else:
                    v.copy_(sd_s[k])


def sample_rae_noise_mixture(
    z_raw: torch.Tensor,
    scale_factor: float,
    channel_weights: torch.Tensor,
    sigma_max: float,
) -> torch.Tensor:
    """Exact docs/07 §6.1 #3 C2b noise mixture in std=1 space, mapped back to raw scale:
      - p=0.25 clean (delta=0)
      - p=0.45 RAE Gaussian noise: tau ~ U(0, sigma_max), delta = tau * w_c * eps
      - p=0.30 spatially correlated low-pass noise: 3x3 avg_pool(eps) renormalized to unit std * tau * w_c
    """
    bs = z_raw.shape[0]
    dev = z_raw.device
    u = torch.rand(bs, device=dev)
    tau = torch.rand(bs, 1, 1, 1, device=dev) * float(sigma_max)
    eps = torch.randn_like(z_raw)

    # Low-pass spatially correlated noise normalized to unit std per sample & channel
    lp = F.avg_pool2d(eps, kernel_size=3, stride=1, padding=1)
    lp_std = lp.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    lp = lp / lp_std

    delta = torch.zeros_like(z_raw)
    mask_gauss = (u >= 0.25) & (u < 0.70)
    mask_lp = (u >= 0.70)
    w_c = channel_weights.to(device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    if mask_gauss.any():
        delta[mask_gauss] = (tau[mask_gauss] * w_c) * eps[mask_gauss]
    if mask_lp.any():
        delta[mask_lp] = (tau[mask_lp] * w_c) * lp[mask_lp]
    return z_raw + delta / float(scale_factor)


def load_stage2_ckpt_for_eval(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, int, str, float, dict | None]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck["ema_state_dict"]
    first_tensor = next(iter(sd.values()))
    stored_dtype = str(ck.get("ema_dtype") or "")
    if stored_dtype == "float32" or first_tensor.dtype == torch.float32:
        ema_dtype = "float32"
    elif first_tensor.dtype == torch.bfloat16:
        ema_dtype = "bfloat16_reloaded_to_fp32"
    else:
        ema_dtype = f"{first_tensor.dtype}_reloaded_to_fp32"
    unet = build_unet("ldm4").to(device)
    unet.load_state_dict({k: v.float() for k, v in sd.items()})
    unet.eval()
    ckpt_step = int(ck.get("step", 60000))
    scale_factor = float(ck["scale_factor"])
    zca_raw = ck.get("zca_params")
    zca = None
    if zca_raw is not None:
        zca = {
            "mu": zca_raw["mu"].float(),
            "W": zca_raw["W"].float(),
            "W_inv": zca_raw["W_inv"].float(),
        }
    return unet, ckpt_step, ema_dtype, scale_factor, zca


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["c1a_vq_on", "c1b_vq_off", "c2a_kl_clean", "c2b_kl_rae"])
    p.add_argument("--run-tag", type=str, default="", help="Override output dir name (default phase1_<variant>)")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--stage2-ckpt", type=Path, required=True,
                   help="Stage-2 EMA checkpoint for paired 3-seed Drop-in Gen-FID eval")
    p.add_argument("--extra-stage2-ckpt", type=Path, default=None,
                   help="Optional extra Stage-2 ckpt (e.g. S0 @ 40k) for 1-seed paired drop-in check")
    p.add_argument("--out-dir", type=Path, required=True, help="Root outputs/causal_audit directory")
    p.add_argument("--val-feats-cache", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--perc-weight", type=float, default=0.50)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--sigma-max", type=float, default=0.0,
                   help="Required for c2b_kl_rae: calibrated from T0-5 via clip(1.5*sigma_trunc, 0.15, 0.30)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    variant = args.variant
    is_vq = variant in ("c1a_vq_on", "c1b_vq_off")
    bypass_quant = (variant == "c1b_vq_off")
    is_rae = (variant == "c2b_kl_rae")

    if is_rae and not (0.0 < args.sigma_max <= 1.0):
        raise SystemExit("c2b_kl_rae requires explicit --sigma-max in (0, 1.0] calibrated from T0-5!")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    run_tag = args.run_tag.strip() or f"phase1_{variant}"
    if args.smoke_test and not run_tag.startswith("_smoke_"):
        run_tag = f"_smoke_{run_tag}"

    res_dir = args.out_dir / run_tag
    ckpt_dir = res_dir / "checkpoints"
    sample_dir = res_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    stage1_name = "vq-f4" if is_vq else "kl-f4"
    stage1_ckpt = args.weights_dir / stage1_name / "model.ckpt"
    if not stage1_ckpt.is_file():
        raise FileNotFoundError(f"Missing Stage-1 checkpoint: {stage1_ckpt}")
    if not args.stage2_ckpt.is_file():
        raise FileNotFoundError(f"Missing Stage-2 checkpoint: {args.stage2_ckpt}")

    log(f"=== [{run_tag}] Starting variant={variant} | stage1={stage1_name} | bypass_quant={bypass_quant} "
        f"| epochs={args.epochs} | perc_weight={args.perc_weight} | sigma_max={args.sigma_max} ===")

    max_img_n = 256 if args.smoke_test else 0
    train_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "train_split.txt", args.data_dir, max_n=max_img_n)
    val_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "val_split.txt", args.data_dir, max_n=max_img_n)

    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt", args.data_dir,
        args.val_feats_cache, args.torch_home, device,
    )

    # 1. Prepare Pure FP32 Training Latents
    model = load_stage1(stage1_ckpt, device=device)
    if is_vq:
        meta = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
        scale_factor = float(meta["scale_factor"])
        lat_pt = args.data_dir / meta["latent_file"]
        train_latents_scaled = torch.load(lat_pt, map_location="cpu", weights_only=True).clone().float()
        if max_img_n > 0:
            train_latents_scaled = train_latents_scaled[:max_img_n]
        train_latents_raw = train_latents_scaled / scale_factor
        del train_latents_scaled
        log(f"[{run_tag}] Loaded pure-FP32 vq-f4 train latents {tuple(train_latents_raw.shape)} from {lat_pt} (sf={scale_factor:.6f})")
    else:
        t0_enc = time.time()
        train_latents_raw = encode_images_fp32(model, train_imgs_u8, device, return_moments=False)
        z_std = float(train_latents_raw.std(unbiased=True).item())
        scale_factor = 1.0 / z_std
        log(f"[{run_tag}] Pure FP32 encoded {len(train_latents_raw)} kl-f4 train latents in {time.time() - t0_enc:.1f}s (sf={scale_factor:.6f})")

    # Channel weights for C2b (docs/07 §6.1 #3)
    ch_std_scaled = (train_latents_raw * scale_factor).std(dim=(0, 2, 3), unbiased=True)
    ch_ratio = float((ch_std_scaled.max() / ch_std_scaled.min().clamp_min(1e-12)).item())
    if is_rae and ch_ratio > 1.5:
        rae_channel_weights = ch_std_scaled.clone().float()
    else:
        rae_channel_weights = torch.ones_like(ch_std_scaled, dtype=torch.float32)

    # For C2b: pre-generate 3,000 DPM-50s (seed=42) latents from Stage-2 ckpt for Epoch {2, 4, 6} selection
    c2b_sel_latents = None
    c2b_sel_sf = scale_factor
    c2b_sel_zca = None
    c2b_sel_step = 60000
    c2b_sel_dtype = "float32"
    if is_rae:
        n_sel = 64 if args.smoke_test else 3000
        sel_steps = 10 if args.smoke_test else 50
        unet_s, c2b_sel_step, c2b_sel_dtype, c2b_sel_sf, c2b_sel_zca = load_stage2_ckpt_for_eval(args.stage2_ckpt, device)
        c2b_sel_latents, _ = generate_latents_uncond(
            unet_s, "dpmsolver++", sel_steps, n_sel, (3, 32, 32), 64, device, seed=42, clip_sample=False
        )
        del unet_s
        torch.cuda.empty_cache()
        log(f"[{run_tag}] Pre-generated {n_sel} DPM++ {sel_steps}s latents for C2b Epoch 2/4/6 Gen-FID selection.")

    # 2. Baseline Val Recon (pure FP32)
    base_val_m, base_val_recs = evaluate_val_recon_fp32(
        model, val_imgs_u8, real_feats, inception, device, bypass_quant=bypass_quant
    )
    log(f"[{run_tag}] Baseline official {stage1_name} (bypass_quant={bypass_quant}) val recon: {base_val_m}")

    # 3. Freeze encoder + quant_conv + quantize; unfreeze ONLY post_quant_conv + decoder
    trainable_params = model.freeze_for_decoder_finetune()
    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    log(f"[{run_tag}] Trainable decoder params: {n_train:,} / {n_total:,} ({100.0 * n_train / n_total:.2f}%)")

    ema = DecoderEMA(model.post_quant_conv, model.decoder, decay=args.ema_decay)
    perc_loss_fn = VGGPerceptualLoss(args.torch_home, device)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.5, 0.9), weight_decay=1e-4)

    epochs = 2 if args.smoke_test else args.epochs
    loader = DataLoader(
        TensorDataset(train_latents_raw, train_imgs_u8),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
        pin_memory=True,
    )
    total_steps = max(epochs * len(loader), 1)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)

    history: dict = {
        "status": "RUNNING",
        "run_tag": run_tag,
        "variant": variant,
        "smoke_test": bool(args.smoke_test),
        "stage1_model": stage1_name,
        "bypass_quant": bypass_quant,
        "stage2_ckpt": str(args.stage2_ckpt),
        "epochs_target": epochs,
        "batch_size": args.batch_size,
        "lr_start": args.lr,
        "lr_end": args.lr * 0.1,
        "betas": [0.5, 0.9],
        "weight_decay": 1e-4,
        "perc_weight": args.perc_weight,
        "use_gan": False,
        "ema_decay": args.ema_decay,
        "rae_noise_aug": is_rae,
        "rae_sigma_max": args.sigma_max if is_rae else None,
        "rae_channel_std_scaled": [round(float(x), 6) for x in ch_std_scaled.tolist()],
        "rae_channel_weights": [round(float(x), 6) for x in rae_channel_weights.tolist()],
        "scale_factor": scale_factor,
        "baseline_val_recon": base_val_m,
        "epoch_log": [],
        "selected_checkpoints": {},
        "paired_3seed_records": [],
        "paired_3seed_summary": {},
        "extra_stage2_records": [],
    }
    atomic_write_json(res_dir / "metrics.json", history)

    best_val_rfid = 1e9
    best_val_path = ckpt_dir / f"{variant}_best_val_rfid.pt"
    final_ep_ema_path = ckpt_dir / f"{variant}_final_ep{epochs}_ema.pt"
    best_gen_fid = 1e9
    best_gen_path = ckpt_dir / f"{variant}_best_gen_ema.pt"

    g_step = 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.post_quant_conv.train()
        model.decoder.train()
        ep_l1, ep_p, cnt = 0.0, 0.0, 0
        for z_raw_b, x_u8_b in loader:
            g_step += 1
            z_raw_b = z_raw_b.to(device, non_blocking=True)
            x_gt = x_u8_b.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
            with torch.no_grad():
                if is_vq and not bypass_quant:
                    z_in, _, _ = model.quantize(z_raw_b)
                elif is_rae:
                    z_in = sample_rae_noise_mixture(z_raw_b, scale_factor, rae_channel_weights, args.sigma_max)
                else:
                    z_in = z_raw_b

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x_rec = model.decoder(model.post_quant_conv(z_in))
                l1 = F.l1_loss(x_rec.float(), x_gt.float())
                lp = perc_loss_fn(x_rec.float(), x_gt.float())
                loss = l1 + args.perc_weight * lp
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite decoder loss at ep={ep} step={g_step}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model.post_quant_conv, model.decoder, g_step)

            ep_l1 += float(l1.item())
            ep_p += float(lp.item())
            cnt += 1

        # Evaluate BOTH raw and EMA on Val Recon (pure FP32!)
        val_raw, _ = evaluate_val_recon_fp32(
            model, val_imgs_u8, real_feats, inception, device, bypass_quant=bypass_quant
        )
        saved_pqc = copy.deepcopy(model.post_quant_conv.state_dict())
        saved_dec = copy.deepcopy(model.decoder.state_dict())
        model.post_quant_conv.load_state_dict(ema.pqc.state_dict())
        model.decoder.load_state_dict(ema.dec.state_dict())
        val_ema, _ = evaluate_val_recon_fp32(
            model, val_imgs_u8, real_feats, inception, device, bypass_quant=bypass_quant
        )

        # For C2b: Epoch {2, 4, 6} Drop-in Gen-FID@3k selection (NEVER clean Val R-FID!)
        ep_gen_ema = None
        if is_rae and (ep in (2, 4, 6) or (args.smoke_test and ep == epochs)):
            assert c2b_sel_latents is not None
            imgs_sel = decode_latents_fp32(c2b_sel_latents, model, device, scale_factor=c2b_sel_sf, zca=c2b_sel_zca)
            feats_sel = extract_inception_feats(imgs_sel, inception, device)
            sel_st = 10 if args.smoke_test else 50
            ep_gen_ema = full_causal_metrics(
                real_feats, feats_sel, device,
                ckpt_step=c2b_sel_step, ema_dtype=c2b_sel_dtype,
                sampler="dpmsolver++", steps=sel_st, seed=42,
            )
            ep_ckpt = ckpt_dir / f"{variant}_ep{ep}_ema.pt"
            atomic_torch_save({
                "post_quant_conv": {k: v.cpu() for k, v in ema.pqc.state_dict().items()},
                "decoder": {k: v.cpu() for k, v in ema.dec.state_dict().items()},
                "epoch": ep,
                "source": "ema",
                "val_metrics": val_ema,
                "dropin_gen_dpm50_seed42": ep_gen_ema,
                "sigma_max": args.sigma_max,
            }, ep_ckpt)
            if ep_gen_ema["fid_3k"] < best_gen_fid:
                best_gen_fid = ep_gen_ema["fid_3k"]
                atomic_torch_save({
                    "post_quant_conv": {k: v.cpu() for k, v in ema.pqc.state_dict().items()},
                    "decoder": {k: v.cpu() for k, v in ema.dec.state_dict().items()},
                    "epoch": ep,
                    "source": "ema",
                    "val_metrics": val_ema,
                    "dropin_gen_dpm50_seed42": ep_gen_ema,
                    "sigma_max": args.sigma_max,
                }, best_gen_path)
            log(f"[{run_tag}] C2b Ep {ep} EMA Drop-in Gen-FID@3k (DPM-{sel_st}s) = {ep_gen_ema['fid_3k']:.3f}")

        # Restore raw weights to model for next epoch
        model.post_quant_conv.load_state_dict(saved_pqc)
        model.decoder.load_state_dict(saved_dec)

        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]
        log(f"[{run_tag}] Ep {ep}/{epochs} ({elapsed:.0f}s) lr={cur_lr:.2e} | "
            f"L1={ep_l1 / cnt:.4f} Perc={ep_p / cnt:.4f} | "
            f"RAW PSNR={val_raw['psnr']:.2f} R-FID={val_raw['rfid']:.3f} | "
            f"EMA PSNR={val_ema['psnr']:.2f} SSIM={val_ema['ssim']:.4f} R-FID={val_ema['rfid']:.3f}")

        ep_rec = {
            "epoch": ep,
            "elapsed_sec": round(elapsed, 1),
            "lr_end_epoch": cur_lr,
            "train_l1": round(ep_l1 / cnt, 5),
            "train_perc": round(ep_p / cnt, 5),
            "raw": val_raw,
            "ema": val_ema,
        }
        if ep_gen_ema is not None:
            ep_rec["c2b_dropin_gen_dpm50_seed42"] = ep_gen_ema
        history["epoch_log"].append(ep_rec)

        # Save best clean Val R-FID checkpoint (used by C1a/C1b/C2a; logged only for C2b)
        cand_m, cand_pqc, cand_dec, src_lbl = (
            (val_ema, ema.pqc.state_dict(), ema.dec.state_dict(), "ema")
            if val_ema["rfid"] <= val_raw["rfid"]
            else (val_raw, saved_pqc, saved_dec, "raw")
        )
        if cand_m["rfid"] < best_val_rfid:
            best_val_rfid = cand_m["rfid"]
            if not is_rae:
                atomic_torch_save({
                    "post_quant_conv": {k: v.cpu() for k, v in cand_pqc.items()},
                    "decoder": {k: v.cpu() for k, v in cand_dec.items()},
                    "epoch": ep,
                    "source": src_lbl,
                    "val_metrics": cand_m,
                }, best_val_path)
                history["selected_checkpoints"]["best_val_rfid"] = {
                    "path": str(best_val_path),
                    "epoch": ep,
                    "source": src_lbl,
                    "val_metrics": cand_m,
                }

        if ep == epochs:
            atomic_torch_save({
                "post_quant_conv": {k: v.cpu() for k, v in ema.pqc.state_dict().items()},
                "decoder": {k: v.cpu() for k, v in ema.dec.state_dict().items()},
                "epoch": ep,
                "source": "ema",
                "val_metrics": val_ema,
            }, final_ep_ema_path)
            history["selected_checkpoints"]["final_ep_ema"] = {
                "path": str(final_ep_ema_path),
                "epoch": ep,
                "source": "ema",
                "val_metrics": val_ema,
            }
            if is_rae:
                history["selected_checkpoints"]["best_gen_ema"] = {
                    "path": str(best_gen_path),
                    "best_gen_fid_3k": round(best_gen_fid, 4),
                }

        atomic_write_json(res_dir / "metrics.json", history)

    del perc_loss_fn, optimizer, scheduler, train_latents_raw, train_imgs_u8, ema, model
    if c2b_sel_latents is not None:
        del c2b_sel_latents
    torch.cuda.empty_cache()

    # 4. Visual Val Recon comparison (GT | Official | Selected FT)
    primary_ft_path = best_gen_path if is_rae else best_val_path
    s1_primary = load_stage1(stage1_ckpt, device=device)
    s1_primary.load_finetuned_decoder(primary_ft_path)
    primary_val_m, primary_val_recs = evaluate_val_recon_fp32(
        s1_primary, val_imgs_u8, real_feats, inception, device, bypass_quant=bypass_quant
    )
    history["primary_ft_val_recon"] = primary_val_m
    val_gt8 = val_imgs_u8[:8].float().div(127.5).sub(1.0)
    triplets = []
    for i in range(8):
        triplets.extend([val_gt8[i], base_val_recs[i], primary_val_recs[i]])
    save_image_grid(torch.stack(triplets, 0), sample_dir / "val_recon_gt_orig_ft.png", nrow=3)
    del s1_primary, val_imgs_u8, base_val_recs, primary_val_recs
    torch.cuda.empty_cache()

    # 5. Paired 3-seed Drop-in Gen-FID@3k Evaluation (EXACT SAME latents across decoders!)
    unet, ckpt_step, ema_dtype, s2_sf, s2_zca = load_stage2_ckpt_for_eval(args.stage2_ckpt, device)
    log(f"[{run_tag}] Loaded Stage-2 ckpt step={ckpt_step} ema_dtype={ema_dtype} sf={s2_sf:.6f} for 3-seed Drop-in eval")

    decoder_specs: list[tuple[str, Path | None, bool]] = []
    if variant == "c1b_vq_off":
        decoder_specs.append(("official_vq_on", None, False))
        decoder_specs.append(("official_vq_off", None, True))
        decoder_specs.append((f"{variant}_best_val", best_val_path, True))
        decoder_specs.append((f"{variant}_final_ep{epochs}_ema", final_ep_ema_path, True))
    elif is_rae:
        decoder_specs.append((f"official_{stage1_name}", None, False))
        decoder_specs.append((f"{variant}_best_gen_ema", best_gen_path, False))
        decoder_specs.append((f"{variant}_final_ep{epochs}_ema", final_ep_ema_path, False))
    else:
        decoder_specs.append((f"official_{stage1_name}", None, bypass_quant))
        decoder_specs.append((f"{variant}_best_val", best_val_path, bypass_quant))
        decoder_specs.append((f"{variant}_final_ep{epochs}_ema", final_ep_ema_path, bypass_quant))

    # Load all candidate decoders on CPU and swap to GPU cleanly (fast & low VRAM)
    loaded_decs: list[tuple[str, nn.Module, bool]] = []
    for d_label, d_path, d_bypass in decoder_specs:
        m = load_stage1(stage1_ckpt, device="cpu")
        if d_path is not None:
            m.load_finetuned_decoder(d_path)
        m.float().eval()
        loaded_decs.append((d_label, m, d_bypass))

    n_gen = 64 if args.smoke_test else 3000
    eval_seeds = (42,) if args.smoke_test else EVAL_SEEDS_3
    eval_samplers = (("ddim", 10), ("dpmsolver++", 10)) if args.smoke_test else EVAL_SAMPLERS_FULL

    records_by_dec: dict[str, list[dict]] = {lbl: [] for lbl, _, _ in loaded_decs}
    grid_samples_dpm50: dict[str, torch.Tensor] = {}

    for sname, st in eval_samplers:
        for sd in eval_seeds:
            lats, tput = generate_latents_uncond(
                unet, sname, st, n_gen, (3, 32, 32), 64, device, seed=sd, clip_sample=False
            )
            off_fid = None
            for idx_d, (d_label, d_mod, d_bypass) in enumerate(loaded_decs):
                d_mod.to(device)
                imgs = decode_latents_fp32(
                    lats, d_mod, device, scale_factor=s2_sf, zca=s2_zca, bypass_quant=d_bypass
                )
                d_mod.cpu()
                feats = extract_inception_feats(imgs, inception, device)
                rec = full_causal_metrics(
                    real_feats, feats, device,
                    ckpt_step=ckpt_step, ema_dtype=ema_dtype,
                    sampler=sname, steps=st, seed=sd, throughput_img_s=tput,
                )
                rec["decoder_label"] = d_label
                rec["bypass_quant"] = bool(d_bypass)
                if idx_d == 0:
                    off_fid = rec["fid_3k"]
                rec["fid_delta_vs_official"] = round(rec["fid_3k"] - float(off_fid), 4)
                records_by_dec[d_label].append(rec)
                history["paired_3seed_records"].append(rec)
                log(f"[{run_tag}] DROP-IN {d_label:24s} | {sname:11s} {st:3d}s seed={sd:3d} | "
                    f"FID={rec['fid_3k']:.3f} (d={rec['fid_delta_vs_official']:+.3f}, "
                    f"mean={rec['fid_mean_term']:.3f} cov={rec['fid_cov_term']:.3f}) | "
                    f"KID={rec['kid_x1e3_mean']:.3f} P={rec['precision']:.3f} R={rec['recall']:.3f}")

                if sd == 42 and ((sname == "dpmsolver++" and st == 50) or (args.smoke_test and sname == "dpmsolver++")):
                    grid_samples_dpm50[d_label] = torch.cat(imgs, 0)[:8]

        history["paired_3seed_summary"] = {
            lbl: summarize_3seed_records(recs) for lbl, recs in records_by_dec.items()
        }
        atomic_write_json(res_dir / "metrics.json", history)

    # Save visual paired comparison grid for DPM++ 50s (seed 42)
    if grid_samples_dpm50:
        labels = list(grid_samples_dpm50.keys())
        tiles = []
        for i in range(8):
            for lbl in labels:
                tiles.append(grid_samples_dpm50[lbl][i])
        save_image_grid(torch.stack(tiles, 0), sample_dir / "dropin_dpm50_paired_compare.png", nrow=len(labels))

    del unet
    torch.cuda.empty_cache()

    # 6. Optional extra Stage-2 checkpoint (e.g. S0 @ 40k) single-seed paired check
    if args.extra_stage2_ckpt is not None and args.extra_stage2_ckpt.is_file():
        unet_ex, ex_step, ex_dtype, ex_sf, ex_zca = load_stage2_ckpt_for_eval(args.extra_stage2_ckpt, device)
        ex_samplers = (("ddim", 10),) if args.smoke_test else (("ddim", 50), ("dpmsolver++", 20), ("dpmsolver++", 50), ("dpmsolver++", 100))
        log(f"[{run_tag}] Extra Stage-2 paired eval on {args.extra_stage2_ckpt} (step={ex_step}, seed=42)...")
        for sname, st in ex_samplers:
            lats, tput = generate_latents_uncond(
                unet_ex, sname, st, n_gen, (3, 32, 32), 64, device, seed=42, clip_sample=False
            )
            off_fid = None
            for idx_d, (d_label, d_mod, d_bypass) in enumerate(loaded_decs):
                d_mod.to(device)
                imgs = decode_latents_fp32(
                    lats, d_mod, device, scale_factor=ex_sf, zca=ex_zca, bypass_quant=d_bypass
                )
                d_mod.cpu()
                feats = extract_inception_feats(imgs, inception, device)
                rec = full_causal_metrics(
                    real_feats, feats, device,
                    ckpt_step=ex_step, ema_dtype=ex_dtype,
                    sampler=sname, steps=st, seed=42, throughput_img_s=tput,
                )
                rec["decoder_label"] = d_label
                rec["bypass_quant"] = bool(d_bypass)
                if idx_d == 0:
                    off_fid = rec["fid_3k"]
                rec["fid_delta_vs_official"] = round(rec["fid_3k"] - float(off_fid), 4)
                history["extra_stage2_records"].append(rec)
                log(f"[{run_tag}] EXTRA step={ex_step} {d_label:24s} | {sname:11s} {st:3d}s | "
                    f"FID={rec['fid_3k']:.3f} (d={rec['fid_delta_vs_official']:+.3f})")
        del unet_ex
        torch.cuda.empty_cache()

    # Explicitly confirm ZERO deletion of checkpoints (docs/07 §6.1 #1)
    saved_ckpts = sorted(str(p) for p in ckpt_dir.glob("*.pt"))
    history["preserved_checkpoints"] = saved_ckpts
    history["status"] = "COMPLETED"
    atomic_write_json(res_dir / "metrics.json", history)
    log(f"=== [{run_tag}] COMPLETED | preserved checkpoints: {saved_ckpts} ===")


if __name__ == "__main__":
    main()
