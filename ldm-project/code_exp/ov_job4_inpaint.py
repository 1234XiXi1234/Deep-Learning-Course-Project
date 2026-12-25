#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Overnight Job 4 (Sec. 4.5 LDM-Inpaint Face Inpainting, 128x128, ~95 min):
  - Demonstrates general encoded Spatial Concatenation conditioning (Sec. 3.3 + Sec. 4.5, Tables 6-7, Fig. 11-12).
  - Architecture: UNet2DModel(in_channels=7, out_channels=3): [z_t (3), z_masked (3), mask_32 (1)] (~64.65M),
    warm-started from ldm4_vqf4_minsnr5/best_ema.pt (copy conv_in[:, :3], zero-init conv_in[:, 3:7]).
  - Strict pixel-space masking (no latent border leakage!): generate mixed LaMa-style brush/box/eye/mouth/half-face
    masks on 128x128 RGB, encode x*(1-m) via frozen vq-f4 encoder * scale_factor on GPU in BF16.
  - Compares against Zero-Shot RePaint-style Latent Blending baseline (using existing uncond LDM-4!)
    stratified by Small (10-30%) vs Large (30-50%) masks on 3,000 Val faces, PLUS a stunning 5-face x 4 diverse
    completions hero grid ("One Masked Face, Four Plausible Identities")!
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
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from diffusers import UNet2DModel, DDPMScheduler, DPMSolverMultistepScheduler

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import build_unet, count_params, EMAHelper  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
from train_diffusion import (  # noqa: E402
    log,
    save_image_grid,
    get_or_cache_val_inception_feats,
    load_images_from_dir_or_zip,
)
from ov_job1_rigor_demos import extract_inception_feats, full_dist_metrics  # noqa: E402
from ov_job3_sr4x import build_sr_unet, warm_start_unet_concat  # noqa: E402
import eval_metrics  # noqa: E402


def sample_random_masks(bs: int, h: int = 128, w: int = 128, mode: str = "mixed", rng: np.random.Generator | None = None) -> torch.Tensor:
    """Return binary mask [B, 1, H, W] where 1.0 = HOLE (to inpaint), 0.0 = KNOWN."""
    if rng is None:
        rng = np.random.default_rng()
    masks = np.zeros((bs, 1, h, w), dtype=np.float32)
    for i in range(bs):
        if mode == "small":
            # 10-30% box/strip mask
            mh = int(rng.integers(int(h * 0.25), int(h * 0.52)))
            mw = int(rng.integers(int(w * 0.30), int(w * 0.60)))
            y0 = int(rng.integers(0, h - mh + 1))
            x0 = int(rng.integers(0, w - mw + 1))
            masks[i, 0, y0:y0 + mh, x0:x0 + mw] = 1.0
        elif mode == "large":
            # 35-50% large box or half-face mask
            kind = int(rng.integers(0, 3))
            if kind == 0:  # left/right half
                if rng.random() < 0.5:
                    masks[i, 0, :, :w // 2] = 1.0
                else:
                    masks[i, 0, :, w // 2:] = 1.0
            elif kind == 1:  # lower half (surgical mask / mouth+chin)
                masks[i, 0, int(h * 0.52):, :] = 1.0
            else:  # large central rectangle (~42%)
                mh = int(rng.integers(int(h * 0.58), int(h * 0.72)))
                mw = int(rng.integers(int(w * 0.58), int(w * 0.72)))
                y0 = int(rng.integers(0, h - mh + 1))
                x0 = int(rng.integers(0, w - mw + 1))
                masks[i, 0, y0:y0 + mh, x0:x0 + mw] = 1.0
        else:
            # Mixed training masks: rectangles, eye/mouth strips, half-face, multi-patch brush strokes
            u = rng.random()
            if u < 0.35:  # random rectangle(s)
                n_box = int(rng.integers(1, 4))
                for _ in range(n_box):
                    mh = int(rng.integers(24, 84))
                    mw = int(rng.integers(24, 84))
                    y0 = int(rng.integers(0, h - mh + 1))
                    x0 = int(rng.integers(0, w - mw + 1))
                    masks[i, 0, y0:y0 + mh, x0:x0 + mw] = 1.0
            elif u < 0.55:  # eye strip
                y0 = int(rng.integers(34, 52))
                mh = int(rng.integers(22, 36))
                x0 = int(rng.integers(12, 30))
                x1 = int(rng.integers(w - 30, w - 12))
                masks[i, 0, y0:y0 + mh, x0:x1] = 1.0
            elif u < 0.75:  # lower face / mouth
                y0 = int(rng.integers(68, 86))
                masks[i, 0, y0:, int(rng.integers(10, 26)):int(rng.integers(w - 26, w - 10))] = 1.0
            elif u < 0.90:  # left or right half-face
                if rng.random() < 0.5:
                    masks[i, 0, :, :int(w * rng.uniform(0.42, 0.55))] = 1.0
                else:
                    masks[i, 0, :, int(w * rng.uniform(0.45, 0.58)):] = 1.0
            else:  # random thick polygonal strokes
                for _ in range(int(rng.integers(3, 7))):
                    y0, x0 = int(rng.integers(8, h - 8)), int(rng.integers(8, w - 8))
                    y1, x1 = int(rng.integers(8, h - 8)), int(rng.integers(8, w - 8))
                    rad = int(rng.integers(7, 16))
                    steps_s = max(abs(y1 - y0), abs(x1 - x0), 1)
                    for k in range(0, steps_s + 1, 3):
                        yy = int(y0 + (y1 - y0) * k / steps_s)
                        xx = int(x0 + (x1 - x0) * k / steps_s)
                        masks[i, 0, max(0, yy - rad):min(h, yy + rad), max(0, xx - rad):min(w, xx + rad)] = 1.0
    return torch.from_numpy(masks)


def build_showcase_masks(h: int = 128, w: int = 128) -> torch.Tensor:
    """5 dramatic, storytelling structured masks for PPT hero visual."""
    m = torch.zeros((5, 1, h, w), dtype=torch.float32)
    m[0, 0, 40:72, 16:112] = 1.0     # Row 1: Eye blindfold strip
    m[1, 0, 74:124, 16:112] = 1.0    # Row 2: Lower-face / mouth surgical mask
    m[2, 0, :, :64] = 1.0            # Row 3: Left half-face wipe
    m[3, 0, 28:100, 28:100] = 1.0    # Row 4: Large central cutout
    # Row 5: Diagonal thick brush stroke across eyes & cheek
    for t_i in range(0, 128, 2):
        yy = int(20 + 0.72 * t_i)
        xx = int(14 + 0.78 * t_i)
        m[4, 0, max(0, yy - 14):min(h, yy + 14), max(0, xx - 14):min(w, xx + 14)] = 1.0
    return m


@torch.inference_mode()
def inpaint_concat_batch(unet_in7, vq, scale_factor: float, imgs_u8: torch.Tensor, masks_128: torch.Tensor,
                         steps: int, batch_size: int, device: torch.device, seed: int = 42) -> list[torch.Tensor]:
    unet_in7.eval()
    base = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                         beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    sched = DPMSolverMultistepScheduler.from_config(base.config, algorithm_type="dpmsolver++", solver_order=2)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for s in range(0, len(imgs_u8), batch_size):
        x_gt = imgs_u8[s:s + batch_size].to(device).float().div_(127.5).sub_(1.0)
        m_128 = masks_128[s:s + batch_size].to(device)
        m_32 = F.interpolate(m_128, size=(32, 32), mode="nearest")
        x_masked = x_gt * (1.0 - m_128)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_masked = vq.encode_pre_quant(x_masked).float() * scale_factor
        bs = len(x_gt)
        sched.set_timesteps(steps, device=device)
        z = torch.randn((bs, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet_in7(torch.cat([z, z_masked, m_32], dim=1), t).sample
            z = sched.step(eps.float(), t, z).prev_sample
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec = vq.decode_scaled(z, scale_factor).float().clamp(-1.0, 1.0)
        # Keep unmasked pixel region clean & exact! (standard inpainting composition)
        comp = x_gt * (1.0 - m_128) + rec * m_128
        out.append(comp.cpu())
    return out


@torch.inference_mode()
def inpaint_zeroshot_repaint_batch(unet_uncond, vq, scale_factor: float, imgs_u8: torch.Tensor, masks_128: torch.Tensor,
                                   steps: int, batch_size: int, device: torch.device, seed: int = 42) -> list[torch.Tensor]:
    """Zero-shot latent-blending inpainting baseline using UNCONDITIONAL LDM-4 (no inpainting training!)."""
    unet_uncond.eval()
    base = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                         beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    sched = DPMSolverMultistepScheduler.from_config(base.config, algorithm_type="dpmsolver++", solver_order=2)
    alphas_cumprod = base.alphas_cumprod.to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    for s in range(0, len(imgs_u8), batch_size):
        x_gt = imgs_u8[s:s + batch_size].to(device).float().div_(127.5).sub_(1.0)
        m_128 = masks_128[s:s + batch_size].to(device)
        m_32 = F.interpolate(m_128, size=(32, 32), mode="nearest")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z0_known = vq.encode_pre_quant(x_gt).float() * scale_factor
        bs = len(x_gt)
        sched.set_timesteps(steps, device=device)
        z = torch.randn((bs, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)
        for i_t, t in enumerate(sched.timesteps):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet_uncond(z, t).sample
            z = sched.step(eps.float(), t, z).prev_sample
            if i_t < len(sched.timesteps) - 1:
                t_next = sched.timesteps[i_t + 1]
                ab = alphas_cumprod[t_next].float()
                n_k = torch.randn(z.shape, generator=gen, device=device, dtype=torch.float32)
                z_known_t = torch.sqrt(ab) * z0_known + torch.sqrt(1.0 - ab) * n_k
                z = z_known_t * (1.0 - m_32) + z * m_32
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec = vq.decode_scaled(z, scale_factor).float().clamp(-1.0, 1.0)
        comp = x_gt * (1.0 - m_128) + rec * m_128
        out.append(comp.cpu())
    return out


@torch.inference_mode()
def evaluate_inpaint(preds_list: list[torch.Tensor], gt_u8: torch.Tensor,
                     real_feats: np.ndarray, inception, device: torch.device) -> dict:
    preds = torch.cat(preds_list, 0)
    window = eval_metrics._make_ssim_window(device, 3)
    psnrs, ssims = [], []
    for s in range(0, len(preds), 128):
        p01 = ((preds[s:s + 128].to(device).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round() / 255.0
        g01 = gt_u8[s:s + 128].to(device).float() / 255.0
        mse = ((p01 - g01) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnrs.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
        ssims.extend(eval_metrics._ssim_per_image(p01, g01, window).cpu().tolist())
    feats = extract_inception_feats(preds_list, inception, device)
    dm = full_dist_metrics(real_feats, feats, device)
    return {"psnr": round(float(np.mean(psnrs)), 4), "ssim": round(float(np.mean(ssims)), 4), **dm}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--warm-start-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=50000)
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

    res_dir = args.out_dir / "ov_job4_ldm_inpaint"
    ckpt_dir = res_dir / "checkpoints"
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
    scale_factor = float(meta["scale_factor"])
    train_latents = torch.load(args.data_dir / meta["latent_file"], map_location="cpu", weights_only=True).clone().float()
    train_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "train_split.txt", args.data_dir)
    val_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "val_split.txt", args.data_dir)

    weights_ckpt = args.weights_dir / "vq-f4" / "model.ckpt"
    vq = load_stage1(weights_ckpt, device=device)
    ft_cand1 = args.out_dir / "ov_job2_decoder_ablation" / "vqf4_decoder_ftgan_plus_best.pt"
    ft_cand2 = args.out_dir / "decoder_finetune_gan" / "vqf4_decoder_ft_gan_best.pt"
    ft_ckpt = ft_cand1 if ft_cand1.is_file() else (ft_cand2 if ft_cand2.is_file() else None)
    if ft_ckpt is not None:
        vq.load_finetuned_decoder(ft_ckpt)
        log(f"[Inpaint] Loaded FT-GAN decoder (encoder strictly untouched!): {ft_ckpt.name}")
    for p_v in vq.parameters():
        p_v.requires_grad_(False)
    vq.eval()

    # Build inpainting UNet (in_channels=7) warm-started from LDM-4
    unet = build_sr_unet(in_channels=7).to(device)
    warm_start_unet_concat(unet, args.warm_start_ckpt)
    n_params = count_params(unet)
    ema = EMAHelper(unet, decay=0.999)
    log(f"[Inpaint] Built LDM-Inpaint UNet (in_ch=7) | params={n_params:,} ({n_params/1e6:.2f}M)")

    noise_sched = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                                beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    alphas_cumprod = noise_sched.alphas_cumprod.to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    loader = DataLoader(TensorDataset(train_latents, train_imgs_u8), batch_size=args.batch_size,
                        shuffle=True, drop_last=True, num_workers=0, pin_memory=True)

    torch.cuda.reset_peak_memory_stats()
    rng_mask = np.random.default_rng(args.seed)
    step = 0
    train_wall = 0.0
    running_loss, loss_cnt = 0.0, 0
    loss_log = []
    data_iter = iter(loader)
    t_seg = time.perf_counter()

    while step < args.total_steps:
        if args.deadline_epoch > 0 and time.time() >= args.deadline_epoch:
            log(f"[Inpaint] Soft deadline reached at step {step}; finishing cleanly.")
            break
        try:
            z0, x_u8 = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            z0, x_u8 = next(data_iter)
        z0 = z0.to(device, non_blocking=True)
        x_m11 = x_u8.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
        bs = z0.shape[0]
        m_128 = sample_random_masks(bs, 128, 128, mode="mixed", rng=rng_mask).to(device, non_blocking=True)
        m_32 = F.interpolate(m_128, size=(32, 32), mode="nearest")

        # Strict pixel-space masked encoding (zero latent border leakage!)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_masked = vq.encode_pre_quant(x_m11 * (1.0 - m_128)).float() * scale_factor

        step += 1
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
            eps_pred = unet(torch.cat([zt, z_masked, m_32], dim=1), t).sample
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
            log(f"[Inpaint] step {step:6d}/{args.total_steps} | loss={running_loss/loss_cnt:.4f} | it/s={it_s:.2f} | wall={train_wall/60:.1f}m | vram={pk:.2f} GB")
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
    del unet, optimizer, train_latents, train_imgs_u8
    torch.cuda.empty_cache()

    # Final Val 3,000 Stratified Evaluation (Small 10-30% vs Large 35-50% Masks) + Zero-Shot Baseline!
    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt", args.data_dir,
        args.out_dir / "val_inception_feats.npy", args.torch_home, device,
    )
    rng_val = np.random.default_rng(12345)
    val_masks_small = sample_random_masks(len(val_imgs_u8), 128, 128, mode="small", rng=rng_val)
    val_masks_large = sample_random_masks(len(val_imgs_u8), 128, 128, mode="large", rng=rng_val)

    ema_in7 = ema.shadow.to(device).eval()
    eval_res = {}
    for m_name, m_tensor in [("small_10_30pct", val_masks_small), ("large_35_50pct", val_masks_large)]:
        preds_in = inpaint_concat_batch(ema_in7, vq, scale_factor, val_imgs_u8, m_tensor, args.dpm_steps, 64, device, seed=42)
        m_in = evaluate_inpaint(preds_in, val_imgs_u8, real_feats, inception, device)
        eval_res[f"ldm_inpaint_{m_name}"] = m_in
        log(f"[Inpaint FINAL] Dedicated LDM-Inpaint ({m_name}): PSNR={m_in['psnr']:.2f} SSIM={m_in['ssim']:.4f} "
            f"FID@3k={m_in['fid_3k']:.3f} KID={m_in['kid_x1e3_mean']:.3f}")

    # Zero-shot RePaint-style Latent Blending Baseline (using unconditional LDM-4!)
    ck_u = torch.load(args.warm_start_ckpt, map_location="cpu", weights_only=True)
    unet_u = build_unet("ldm4").to(device)
    unet_u.load_state_dict(ck_u["ema_state_dict"])
    unet_u.eval()
    for m_name, m_tensor in [("small_10_30pct", val_masks_small), ("large_35_50pct", val_masks_large)]:
        preds_zs = inpaint_zeroshot_repaint_batch(unet_u, vq, scale_factor, val_imgs_u8, m_tensor, args.dpm_steps, 64, device, seed=42)
        m_zs = evaluate_inpaint(preds_zs, val_imgs_u8, real_feats, inception, device)
        eval_res[f"zeroshot_repaint_{m_name}"] = m_zs
        log(f"[Inpaint BASE] Zero-Shot RePaint ({m_name}): PSNR={m_zs['psnr']:.2f} SSIM={m_zs['ssim']:.4f} "
            f"FID@3k={m_zs['fid_3k']:.3f} KID={m_zs['kid_x1e3_mean']:.3f}")

    # Hero Visual: 5 Storytelling Masks x 7 Columns:
    # [Real GT | Masked Input | Zero-Shot RePaint | LDM-Inpaint Sample #1 | #2 | #3 | #4]
    hero_indices = [0, 3, 5, 7, 10]
    hero_u8 = val_imgs_u8[hero_indices]
    hero_gt = hero_u8.float().div(127.5).sub(1.0)
    hero_masks = build_showcase_masks(128, 128)
    # Visual masked input with bright warm-gray hole so back-row audience sees mask immediately
    hole_fill = torch.tensor([0.65, 0.25, 0.25]).view(1, 3, 1, 1)  # vivid muted crimson hole overlay
    hero_masked_vis = hero_gt * (1.0 - hero_masks) + hole_fill * hero_masks

    zs_hero = torch.cat(inpaint_zeroshot_repaint_batch(unet_u, vq, scale_factor, hero_u8, hero_masks, args.dpm_steps, 5, device, seed=77), 0)
    in_samples = [
        torch.cat(inpaint_concat_batch(ema_in7, vq, scale_factor, hero_u8, hero_masks, args.dpm_steps, 5, device, seed=100 + k * 37), 0)
        for k in range(4)
    ]
    tiles = []
    for r_i in range(5):
        tiles.extend([hero_gt[r_i], hero_masked_vis[r_i], zs_hero[r_i],
                      in_samples[0][r_i], in_samples[1][r_i], in_samples[2][r_i], in_samples[3][r_i]])
    save_image_grid(torch.stack(tiles, 0), res_dir / "inpaint_hero_5x7.png", nrow=7)

    summary = {
        "n_params": n_params,
        "steps_trained": step,
        "train_wall_sec": round(train_wall, 1),
        "avg_it_s": round(step / max(train_wall, 1e-6), 3),
        "pure_train_vram_gb": round(pure_vram, 3),
        "ft_decoder_used": str(ft_ckpt.name) if ft_ckpt else None,
        "eval_stratified": eval_res,
        "hero_indices": hero_indices,
        "loss_log": loss_log,
    }
    (res_dir / "inpaint_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"JOB4_INPAINT_DONE -> {res_dir / 'inpaint_metrics.json'}")


if __name__ == "__main__":
    main()
