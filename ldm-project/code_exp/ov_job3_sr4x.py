#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Overnight Job 3 (Sec. 4.4 LDM-SR 4x Super-Resolution, 32x32 -> 128x128, ~80 min):
  - Demonstrates the SECOND half of LDM Fig. 3 / Sec. 3.3: Spatial Concatenation conditioning (tau_theta = id)!
  - Mathematical elegance: 4x downsampled 128x128 RGB is literally 3x32x32 == exact vq-f4 latent grid!
    Concatenate [z_t (3), x_LR_32x32 (3)] -> UNet2DModel(in_channels=6, out_channels=3) (~64.64M)!
  - Warm-started from ldm4_vqf4_minsnr5/best_ema.pt (copy conv_in[:, :3], zero-init conv_in[:, 3:6]).
  - Trains 60k steps (Min-SNR-5, Cosine LR, FP32 EMA, --deadline-epoch) + lightweight 10k-step deterministic
    L1-Regression baseline to reproduce LDM Table 5's exact Perception-Distortion insight (Bicubic / L1-Reg win PSNR
    but look blurry; LDM-SR crushes them on FID/KID/visual sharpness!).
  - Also evaluates zero-retrain transfer of our PatchGAN-FT decoder on LDM-SR!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from diffusers import UNet2DModel, DDPMScheduler, DPMSolverMultistepScheduler

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import count_params, EMAHelper  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
from train_diffusion import (  # noqa: E402
    log,
    save_image_grid,
    get_or_cache_val_inception_feats,
    load_images_from_dir_or_zip,
)
from ov_job1_rigor_demos import extract_inception_feats, full_dist_metrics  # noqa: E402
import eval_metrics  # noqa: E402


def build_sr_unet(in_channels: int = 6) -> UNet2DModel:
    return UNet2DModel(
        sample_size=32,
        in_channels=in_channels,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(128, 256, 384, 384),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        attention_head_dim=64,
    )


def warm_start_unet_concat(unet: UNet2DModel, ckpt_path: Path | None) -> None:
    if ckpt_path is None or not ckpt_path.is_file():
        return
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    src = ck["ema_state_dict"]
    dst = unet.state_dict()
    loaded = 0
    for k, v in src.items():
        if k not in dst:
            continue
        if k == "conv_in.weight":
            w = torch.zeros_like(dst[k])
            w[:, :3] = v.float()
            dst[k].copy_(w)
            loaded += 1
        elif dst[k].shape == v.shape:
            dst[k].copy_(v.float())
            loaded += 1
    unet.load_state_dict(dst)
    log(f"[SR] Warm-started {loaded}/{len(dst)} tensors from {ckpt_path.name} (zero-init extra concat channels)")


def make_lr32_from_u8(imgs_u8: torch.Tensor) -> torch.Tensor:
    """Compute bicubic 4x downsampled [N, 3, 32, 32] uint8 tensor directly in RAM (0 MB disk)."""
    out = torch.empty((len(imgs_u8), 3, 32, 32), dtype=torch.uint8)
    for s in range(0, len(imgs_u8), 512):
        x = imgs_u8[s:s + 512].float() / 255.0
        lr = F.interpolate(x, size=(32, 32), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        out[s:s + 512] = (lr * 255.0).round().byte()
    return out


class SimpleL1SRNet(nn.Module):
    """Lightweight deterministic L1-regression 4x SR baseline (reproduces LDM Table 5 regression baseline)."""

    def __init__(self, ch: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(ch, ch // 2, 3, padding=1), nn.SiLU(),
            nn.Conv2d(ch // 2, 3, 3, padding=1),
        )

    def forward(self, lr_m11: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(lr_m11, size=(128, 128), mode="bicubic", align_corners=False)
        return (base + self.net(lr_m11)).clamp(-1.0, 1.0)


@torch.inference_mode()
def evaluate_sr_metrics(preds_m11_list: list[torch.Tensor], gt_u8: torch.Tensor,
                        real_feats: np.ndarray, inception, device: torch.device) -> dict:
    preds = torch.cat(preds_m11_list, dim=0)
    n = len(preds)
    window = eval_metrics._make_ssim_window(device, 3)
    psnrs, ssims = [], []
    for s in range(0, n, 128):
        p01 = ((preds[s:s + 128].to(device).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round() / 255.0
        g01 = gt_u8[s:s + 128].to(device).float() / 255.0
        mse = ((p01 - g01) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnrs.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
        ssims.extend(eval_metrics._ssim_per_image(p01, g01, window).cpu().tolist())
    feats = extract_inception_feats(preds_m11_list, inception, device)
    dm = full_dist_metrics(real_feats, feats, device)
    return {
        "psnr": round(float(np.mean(psnrs)), 4),
        "ssim": round(float(np.mean(ssims)), 4),
        **dm,
    }


@torch.inference_mode()
def sample_sr_latents(unet, lr_u8: torch.Tensor, steps: int, batch_size: int, device: torch.device, seed: int = 42) -> list[torch.Tensor]:
    unet.eval()
    base = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                         beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    sched = DPMSolverMultistepScheduler.from_config(base.config, algorithm_type="dpmsolver++", solver_order=2)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for s in range(0, len(lr_u8), batch_size):
        lr_b = lr_u8[s:s + batch_size].to(device).float().div_(127.5).sub_(1.0)
        bs = len(lr_b)
        sched.set_timesteps(steps, device=device)
        z = torch.randn((bs, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet(torch.cat([z, lr_b], dim=1), t).sample
            z = sched.step(eps.float(), t, z).prev_sample
        out.append(z.cpu())
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--warm-start-ckpt", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dpm-steps", type=int, default=25)
    p.add_argument("--deadline-epoch", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    res_dir = args.out_dir / "ov_job3_ldm_sr4x"
    ckpt_dir = res_dir / "checkpoints"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
    scale_factor = float(meta["scale_factor"])
    train_latents = torch.load(args.data_dir / meta["latent_file"], map_location="cpu", weights_only=True).clone().float()
    train_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "train_split.txt", args.data_dir)
    val_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "val_split.txt", args.data_dir)

    t0_lr = time.time()
    train_lr_u8 = make_lr32_from_u8(train_imgs_u8)
    val_lr_u8 = make_lr32_from_u8(val_imgs_u8)
    log(f"[SR] Built bicubic 32x32 LR pairs in RAM in {time.time() - t0_lr:.1f}s (0 MB disk)")

    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt", args.data_dir,
        args.out_dir / "val_inception_feats.npy", args.torch_home, device,
    )

    # Baseline 1: Bicubic 4x upsampling
    bic_list = []
    for s in range(0, len(val_lr_u8), 256):
        lr_m11 = val_lr_u8[s:s + 256].float().div(127.5).sub(1.0)
        bic_list.append(F.interpolate(lr_m11, size=(128, 128), mode="bicubic", align_corners=False).clamp(-1.0, 1.0))
    bic_m = evaluate_sr_metrics(bic_list, val_imgs_u8, real_feats, inception, device)
    log(f"[SR] Baseline Bicubic 4x: PSNR={bic_m['psnr']:.2f} SSIM={bic_m['ssim']:.4f} FID@3k={bic_m['fid_3k']:.2f} KID={bic_m['kid_x1e3_mean']:.2f}")

    # Baseline 2: Deterministic L1 Regression Net (8k steps, ~2.5 min on A800)
    reg_net = SimpleL1SRNet(ch=64).to(device)
    opt_r = torch.optim.AdamW(reg_net.parameters(), lr=3e-4)
    reg_loader = DataLoader(TensorDataset(train_lr_u8, train_imgs_u8), batch_size=64, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)
    reg_iter = iter(reg_loader)
    t0_r = time.time()
    for r_step in range(1, 8001):
        try:
            lr_b, hr_b = next(reg_iter)
        except StopIteration:
            reg_iter = iter(reg_loader)
            lr_b, hr_b = next(reg_iter)
        lr_b = lr_b.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
        hr_b = hr_b.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
        opt_r.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = reg_net(lr_b)
            loss_r = F.l1_loss(pred.float(), hr_b.float())
        loss_r.backward()
        opt_r.step()
    reg_net.eval()
    reg_list = []
    with torch.inference_mode():
        for s in range(0, len(val_lr_u8), 128):
            lr_b = val_lr_u8[s:s + 128].to(device).float().div_(127.5).sub_(1.0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                reg_list.append(reg_net(lr_b).float().clamp(-1.0, 1.0).cpu())
    reg_m = evaluate_sr_metrics(reg_list, val_imgs_u8, real_feats, inception, device)
    log(f"[SR] Baseline L1-Regression (8k steps, {time.time()-t0_r:.0f}s): PSNR={reg_m['psnr']:.2f} SSIM={reg_m['ssim']:.4f} FID@3k={reg_m['fid_3k']:.2f} KID={reg_m['kid_x1e3_mean']:.2f}")
    del reg_net, opt_r, train_imgs_u8
    inception.cpu()
    torch.cuda.empty_cache()

    # Build & train LDM-SR (in_channels=6, warm-started from LDM-4!)
    unet = build_sr_unet(in_channels=6).to(device)
    warm_start_unet_concat(unet, args.warm_start_ckpt)
    n_params = count_params(unet)
    ema = EMAHelper(unet, decay=0.999)
    log(f"[SR] Built LDM-SR UNet (in_ch=6) | params={n_params:,} ({n_params/1e6:.2f}M)")

    noise_sched = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                                beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    alphas_cumprod = noise_sched.alphas_cumprod.to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    loader = DataLoader(TensorDataset(train_latents, train_lr_u8), batch_size=args.batch_size,
                        shuffle=True, drop_last=True, num_workers=0, pin_memory=True)

    torch.cuda.reset_peak_memory_stats()
    step = 0
    train_wall = 0.0
    running_loss, loss_cnt = 0.0, 0
    loss_log = []
    data_iter = iter(loader)
    t_seg = time.perf_counter()

    while step < args.total_steps:
        if args.deadline_epoch > 0 and time.time() >= args.deadline_epoch:
            log(f"[SR] Soft deadline reached at step {step}; finishing cleanly.")
            break
        try:
            z0, lr_b = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            z0, lr_b = next(data_iter)
        z0 = z0.to(device, non_blocking=True)
        lr_b = lr_b.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
        bs = z0.shape[0]
        step += 1

        # 1k linear warmup + cosine decay to 0.1*lr
        if step <= 1000:
            cur_lr = args.lr * (step / 1000.0)
        else:
            prog = (step - 1000) / max(args.total_steps - 1000, 1)
            cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        t = torch.randint(0, 1000, (bs,), device=device, dtype=torch.long)
        noise = torch.randn_like(z0)
        zt = noise_sched.add_noise(z0, noise, t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            eps_pred = unet(torch.cat([zt, lr_b], dim=1), t).sample
            mse = F.mse_loss(eps_pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
            ab = alphas_cumprod[t].float()
            snr = ab / (1.0 - ab).clamp_min(1e-8)
            w = torch.minimum(snr, torch.full_like(snr, 5.0)) / snr.clamp_min(1e-8)
            loss = (mse * w).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
        ema.update(unet, step)

        running_loss += float(loss.item())
        loss_cnt += 1
        if step % 2000 == 0 or step == 100:
            torch.cuda.synchronize()
            train_wall += time.perf_counter() - t_seg
            t_seg = time.perf_counter()
            it_s = step / max(train_wall, 1e-6)
            pk = torch.cuda.max_memory_allocated() / 1e9
            loss_log.append({"step": step, "loss": round(running_loss / loss_cnt, 5),
                             "wall_sec": round(train_wall, 1), "it_s": round(it_s, 2), "vram_gb": round(pk, 2)})
            log(f"[SR] step {step:6d}/{args.total_steps} | loss={running_loss/loss_cnt:.4f} | it/s={it_s:.2f} | wall={train_wall/60:.1f}m | vram={pk:.2f} GB")
            running_loss, loss_cnt = 0.0, 0

    torch.cuda.synchronize()
    train_wall += time.perf_counter() - t_seg
    pure_vram = torch.cuda.max_memory_allocated() / 1e9

    # Save ONE atomic BF16 EMA checkpoint (~125 MB; final eval runs from live FP32 ema.shadow -> zero drift!)
    ckpt_out = ckpt_dir / "best_ema.pt"
    tmp_p = ckpt_out.with_suffix(".pt.tmp")
    torch.save({
        "step": step,
        "ema_state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in ema.state_dict().items()},
        "scale_factor": scale_factor,
    }, tmp_p)
    tmp_p.replace(ckpt_out)
    del unet, optimizer, train_latents, train_lr_u8
    torch.cuda.empty_cache()

    # Final Val 3,000 evaluation: Official vq-f4 vs Best PatchGAN-FT decoder (zero-retrain transfer!)
    inception.to(device)
    ema_u = ema.shadow.to(device).eval()
    sr_lats = sample_sr_latents(ema_u, val_lr_u8, steps=args.dpm_steps, batch_size=64, device=device, seed=42)
    # Also draw a 2nd stochastic sample for first 8 faces to show realistic multi-sample SR diversity!
    sr_lats_s2 = sample_sr_latents(ema_u, val_lr_u8[:8], steps=args.dpm_steps, batch_size=8, device=device, seed=999)
    del ema_u
    torch.cuda.empty_cache()

    weights_ckpt = args.weights_dir / "vq-f4" / "model.ckpt"
    ft_cand1 = args.out_dir / "ov_job2_decoder_ablation" / "vqf4_decoder_ftgan_plus_best.pt"
    ft_cand2 = args.out_dir / "decoder_finetune_gan" / "vqf4_decoder_ft_gan_best.pt"
    ft_ckpt = ft_cand1 if ft_cand1.is_file() else (ft_cand2 if ft_cand2.is_file() else None)

    vq_o = load_stage1(weights_ckpt, device=device)
    sr_imgs_o = []
    with torch.inference_mode():
        for zb in sr_lats:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sr_imgs_o.append(vq_o.decode_scaled(zb.to(device), scale_factor).float().clamp(-1.0, 1.0).cpu())
    m_sr_o = evaluate_sr_metrics(sr_imgs_o, val_imgs_u8, real_feats, inception, device)
    log(f"[SR FINAL] LDM-SR (Official vq-f4): PSNR={m_sr_o['psnr']:.2f} SSIM={m_sr_o['ssim']:.4f} "
        f"FID@3k={m_sr_o['fid_3k']:.3f} KID={m_sr_o['kid_x1e3_mean']:.3f} P={m_sr_o['precision']:.3f} R={m_sr_o['recall']:.3f}")

    m_sr_ft = None
    sr_imgs_best = sr_imgs_o
    sr_s2_img = None
    if ft_ckpt is not None:
        vq_o.load_finetuned_decoder(ft_ckpt)
        sr_imgs_ft = []
        with torch.inference_mode():
            for zb in sr_lats:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sr_imgs_ft.append(vq_o.decode_scaled(zb.to(device), scale_factor).float().clamp(-1.0, 1.0).cpu())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sr_s2_img = vq_o.decode_scaled(sr_lats_s2[0].to(device), scale_factor).float().clamp(-1.0, 1.0).cpu()
        m_sr_ft = evaluate_sr_metrics(sr_imgs_ft, val_imgs_u8, real_feats, inception, device)
        sr_imgs_best = sr_imgs_ft
        log(f"[SR FINAL] LDM-SR (+FT-GAN Transfer {ft_ckpt.name}): PSNR={m_sr_ft['psnr']:.2f} SSIM={m_sr_ft['ssim']:.4f} "
            f"FID@3k={m_sr_ft['fid_3k']:.3f} KID={m_sr_ft['kid_x1e3_mean']:.3f}")
    else:
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sr_s2_img = vq_o.decode_scaled(sr_lats_s2[0].to(device), scale_factor).float().clamp(-1.0, 1.0).cpu()

    # Build 6-row x 6-col hero visual: [32x32 Nearest | Bicubic | L1-Reg | LDM-SR #1 | LDM-SR #2 | GT]
    all_bic = torch.cat(bic_list, 0)[:6]
    all_reg = torch.cat(reg_list, 0)[:6]
    all_sr1 = torch.cat(sr_imgs_best, 0)[:6]
    gt6 = val_imgs_u8[:6].float().div(127.5).sub(1.0)
    lr6_nn = F.interpolate(val_lr_u8[:6].float().div(127.5).sub(1.0), size=(128, 128), mode="nearest")

    tiles = []
    for i in range(6):
        tiles.extend([lr6_nn[i], all_bic[i], all_reg[i], all_sr1[i], sr_s2_img[i], gt6[i]])
    save_image_grid(torch.stack(tiles, 0), res_dir / "sr4x_compare_6x6.png", nrow=6)

    summary = {
        "n_params": n_params,
        "steps_trained": step,
        "train_wall_sec": round(train_wall, 1),
        "avg_it_s": round(step / max(train_wall, 1e-6), 3),
        "pure_train_vram_gb": round(pure_vram, 3),
        "ft_decoder_used": str(ft_ckpt.name) if ft_ckpt else None,
        "baselines": {"bicubic_4x": bic_m, "l1_regression_8k": reg_m},
        "ldm_sr_official_dec": m_sr_o,
        "ldm_sr_ftgan_dec": m_sr_ft,
        "loss_log": loss_log,
    }
    (res_dir / "sr4x_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"JOB3_SR4X_DONE -> {res_dir / 'sr4x_metrics.json'}")


if __name__ == "__main__":
    main()
