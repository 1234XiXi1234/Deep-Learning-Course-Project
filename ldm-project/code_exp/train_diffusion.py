#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Unified Diffusion Trainer for:
  - LDM-4 (vq-f4, 32x32x3) vanilla Eq.(2) and Min-SNR-gamma (ICCV 2023)
  - LDM-8 (vq-f8, 16x16x4)
  - Pixel-DDPM / LDM-1 (128x128x3)

Guarantees identical schedule (T=1000 linear 1e-4..0.02, eps-prediction),
identical optimizer (AdamW lr=1e-4 + warmup), BF16 mixed precision, EMA=0.999,
and identical InceptionV3 FID evaluation matching eval_metrics.py.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from diffusers import DDPMScheduler, DDIMScheduler

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import build_unet, count_params, EMAHelper  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
import eval_metrics  # noqa: E402


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_image_grid(imgs_m11: torch.Tensor, out_path: Path, nrow: int = 4) -> None:
    """Save [N, 3, H, W] in [-1, 1] as nrow x ncol PNG grid."""
    x = ((imgs_m11.detach().float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().byte().cpu().numpy()
    n, _, h, w = x.shape
    ncol = math.ceil(n / nrow)
    canvas = np.zeros((ncol * h, nrow * w, 3), dtype=np.uint8)
    for idx in range(n):
        r, c = divmod(idx, nrow)
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = x[idx].transpose(1, 2, 0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out_path)


def load_images_from_dir_or_zip(split_file: Path, data_dir: Path) -> torch.Tensor:
    """Load split images (128x128 uint8 [N,3,128,128]) from celebahq_128/ OR directly from celebahq_128.zip (zero disk inode bloat!)."""
    names = [l.strip() for l in split_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    img_dir = data_dir / "celebahq_128"
    zip_path = data_dir / "celebahq_128.zip"
    t0 = time.time()
    arr = np.empty((len(names), 3, 128, 128), dtype=np.uint8)
    if img_dir.is_dir():
        log(f"Loading {len(names)} images from directory {img_dir}...")
        for i, n in enumerate(names):
            with Image.open(img_dir / n) as im:
                arr[i] = np.asarray(im.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
    elif zip_path.is_file():
        log(f"Loading {len(names)} images directly from {zip_path} (zero extraction)...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            znames = set(zf.namelist())
            prefix = "celebahq_128/" if f"celebahq_128/{names[0]}" in znames else ""
            for i, n in enumerate(names):
                with Image.open(io.BytesIO(zf.read(prefix + n))) as im:
                    arr[i] = np.asarray(im.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
    else:
        raise FileNotFoundError(f"Neither {img_dir} nor {zip_path} exists!")
    log(f"Loaded {len(names)} images into RAM in {time.time() - t0:.1f}s ({arr.nbytes / 1e9:.2f} GB)")
    return torch.from_numpy(arr)


def get_or_cache_val_inception_feats(val_split: Path, data_dir: Path, cache_path: Path,
                                     torch_home: Path, device: torch.device) -> tuple[np.ndarray, torch.nn.Module]:
    inception = eval_metrics._build_inception(device, torch_home)
    if cache_path.is_file():
        return np.load(cache_path), inception
    val_u8 = load_images_from_dir_or_zip(val_split, data_dir)
    mean = torch.tensor(eval_metrics.INCEPTION_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(eval_metrics.INCEPTION_STD, device=device).view(1, 3, 1, 1)
    log(f"Caching InceptionV3 features for {len(val_u8)} real val images -> {cache_path}")
    feats = []
    with torch.inference_mode():
        for s in range(0, len(val_u8), 64):
            x = val_u8[s:s + 64].to(device, non_blocking=True).float() / 255.0
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            feats.append(inception(x).float().cpu().numpy())
    arr = np.concatenate(feats, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr, inception


@torch.inference_mode()
def compute_fid_from_tensors(imgs_m11_list: list[torch.Tensor], real_feats: np.ndarray,
                             inception: torch.nn.Module, device: torch.device,
                             batch_size: int = 64) -> float:
    """Compute exact InceptionV3 FID matching eval_metrics.py directly from generated [-1,1] tensors."""
    mean = torch.tensor(eval_metrics.INCEPTION_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(eval_metrics.INCEPTION_STD, device=device).view(1, 3, 1, 1)
    all_imgs = torch.cat(imgs_m11_list, dim=0)
    feats = []
    for s in range(0, len(all_imgs), batch_size):
        # Match PNG uint8 quantization so FID is 100% consistent with saved PNGs
        x = ((all_imgs[s:s + batch_size].to(device).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round() / 255.0
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        f = inception(x)
        feats.append(f.float().cpu().numpy())
    fake_feats = np.concatenate(feats, axis=0)
    return eval_metrics._fid_from_features(real_feats, fake_feats)


@torch.inference_mode()
def sample_images(unet: torch.nn.Module, scheduler: DDIMScheduler, num_samples: int,
                  sample_shape: tuple[int, int, int], steps: int, batch_size: int,
                  device: torch.device, seed: int = 42,
                  stage1=None, scale_factor: float = 1.0) -> tuple[list[torch.Tensor], float]:
    unet.eval()
    scheduler.set_timesteps(steps, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    imgs_out = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    done = 0
    while done < num_samples:
        bs = min(batch_size, num_samples - done)
        x = torch.randn((bs, *sample_shape), generator=gen, device=device, dtype=torch.float32)
        for t in scheduler.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet(x, t).sample
            x = scheduler.step(eps.float(), t, x).prev_sample
        if stage1 is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                img = stage1.decode_scaled(x, scale_factor).float()
        else:
            img = x.float()
        imgs_out.append(img.clamp(-1.0, 1.0).cpu())
        done += bs
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return imgs_out, num_samples / max(elapsed, 1e-6)


def load_pixel_dataset_in_ram(train_split: Path, data_dir: Path) -> torch.Tensor:
    return load_images_from_dir_or_zip(train_split, data_dir)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["ldm4", "ldm8", "pixel"])
    p.add_argument("--run-name", required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--min-snr-gamma", type=float, default=0.0, help="0=vanilla Eq.(2), 5.0=Min-SNR-5")
    p.add_argument("--eval-steps", type=str, default="5000,10000,20000,40000,60000")
    p.add_argument("--eval-fid-samples", type=int, default=1000)
    p.add_argument("--final-fid-samples", type=int, default=3000)
    p.add_argument("--ddim-steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    run_dir = args.out_dir / args.run_name
    ckpt_dir = run_dir / "checkpoints"
    sample_dir = run_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage 1 (for latent modes) & training tensor
    stage1 = None
    scale_factor = 1.0
    if args.mode in ("ldm4", "ldm8"):
        slug = "vqf4" if args.mode == "ldm4" else "vqf8"
        mname = "vq-f4" if args.mode == "ldm4" else "vq-f8"
        meta = json.loads((args.data_dir / f"latent_meta_{slug}.json").read_text(encoding="utf-8"))
        scale_factor = float(meta["scale_factor"])
        latents = torch.load(args.data_dir / meta["latent_file"], map_location="cpu", weights_only=True)
        # Ensure normal tensor (not inference tensor)
        latents = latents.clone().float()
        sample_shape = tuple(latents.shape[1:])
        log(f"[{args.run_name}] Loaded {meta['latent_file']} shape={tuple(latents.shape)} scale_factor={scale_factor:.6f}")
        stage1 = load_stage1(args.weights_dir / mname / "model.ckpt", device=device)
        for param in stage1.parameters():
            param.requires_grad_(False)
        stage1.eval()
        train_ds = TensorDataset(latents)
        is_u8 = False
    else:
        imgs_u8 = load_pixel_dataset_in_ram(args.data_dir / "train_split.txt", args.data_dir)
        sample_shape = (3, 128, 128)
        train_ds = TensorDataset(imgs_u8)
        is_u8 = True

    # 2. Smoke-test Stage 1 decode fidelity on first 16 real latents vs real images
    if stage1 is not None:
        gt_u8_all = load_images_from_dir_or_zip(args.data_dir / "train_split.txt", args.data_dir) if False else None
        # Load just first 16 train images cleanly from dir or zip
        names = [l.strip() for l in (args.data_dir / "train_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()][:16]
        gt_imgs = []
        img_dir = args.data_dir / "celebahq_128"
        zip_path = args.data_dir / "celebahq_128.zip"
        if img_dir.is_dir():
            for n in names:
                with Image.open(img_dir / n) as im:
                    gt_imgs.append(torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1))
        else:
            with zipfile.ZipFile(zip_path, "r") as zf:
                znames = set(zf.namelist())
                prefix = "celebahq_128/" if f"celebahq_128/{names[0]}" in znames else ""
                for n in names:
                    with Image.open(io.BytesIO(zf.read(prefix + n))) as im:
                        gt_imgs.append(torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1))
        gt_t = torch.stack(gt_imgs, 0).to(device)
        with torch.inference_mode():
            rec_t = stage1.decode_scaled(latents[:16].to(device), scale_factor).clamp(-1.0, 1.0)
        mse = ((rec_t * 0.5 + 0.5 - (gt_t * 0.5 + 0.5)) ** 2).mean(dim=(1, 2, 3))
        psnr_check = float((10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))).mean().item())
        log(f"[{args.run_name}] Stage 1 round-trip decode PSNR check (16 train latents): {psnr_check:.2f} dB")
        save_image_grid(rec_t, sample_dir / "sanity_stage1_decode16.png", nrow=4)
        if psnr_check < 20.0:
            raise RuntimeError(f"Stage 1 decode sanity failed! PSNR={psnr_check:.2f} dB")

    # 3. Build model + EMA + schedulers
    unet = build_unet(args.mode).to(device)
    n_params = count_params(unet)
    ema = EMAHelper(unet, decay=args.ema_decay)
    log(f"[{args.run_name}] Built {args.mode} UNet | params={n_params:,} ({n_params/1e6:.2f}M) | min_snr_gamma={args.min_snr_gamma}")

    noise_sched = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="epsilon",
        clip_sample=(args.mode == "pixel"),
    )
    ddim_sched = DDIMScheduler.from_config(noise_sched.config)
    alphas_cumprod = noise_sched.alphas_cumprod.to(device)

    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=0, pin_memory=True)

    # Pre-cache val Inception features
    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt",
        args.data_dir,
        args.out_dir / "val_inception_feats.npy",
        args.torch_home,
        device,
    )

    if args.smoke_test:
        args.total_steps = 50
        eval_steps = {50}
        args.eval_fid_samples = 32
        args.final_fid_samples = 32
        args.ddim_steps = 10
    else:
        eval_steps = {int(s) for s in args.eval_steps.split(",") if s.strip()}
        eval_steps.add(args.total_steps)

    # 4. Training loop
    torch.cuda.reset_peak_memory_stats()
    history = {
        "run_name": args.run_name,
        "mode": args.mode,
        "n_params": n_params,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "min_snr_gamma": args.min_snr_gamma,
        "scale_factor": scale_factor,
        "total_steps": args.total_steps,
        "gpu_name": torch.cuda.get_device_name(0),
        "loss_log": [],
        "eval_log": [],
    }

    step = 0
    train_wall_sec = 0.0
    running_loss = 0.0
    loss_count = 0
    best_fid = 1e9
    data_iter = iter(loader)

    log(f"[{args.run_name}] Starting training for {args.total_steps} steps (BS={args.batch_size})...")
    t_seg = time.perf_counter()
    while step < args.total_steps:
        try:
            (x0,) = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            (x0,) = next(data_iter)

        if is_u8:
            x0 = x0.to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
        else:
            x0 = x0.to(device, non_blocking=True)

        step += 1
        # LR warmup
        if step <= args.warmup_steps:
            cur_lr = args.lr * (step / float(args.warmup_steps))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

        bs = x0.shape[0]
        t = torch.randint(0, 1000, (bs,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = noise_sched.add_noise(x0, noise, t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            eps_pred = unet(xt, t).sample
            mse = F.mse_loss(eps_pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
            if args.min_snr_gamma > 0.0:
                a_bar = alphas_cumprod[t]
                snr = a_bar / (1.0 - a_bar).clamp_min(1e-8)
                weight = torch.clamp(snr, max=args.min_snr_gamma) / snr
                loss = (weight * mse).mean()
            else:
                loss = mse.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
        ema.update(unet, step)

        running_loss += float(loss.item())
        loss_count += 1

        if step % 500 == 0 or step == 100 or step == args.total_steps:
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_seg
            train_wall_sec += dt
            t_seg = time.perf_counter()
            avg_loss = running_loss / max(loss_count, 1)
            steps_per_sec = step / max(train_wall_sec, 1e-6)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            log(f"[{args.run_name}] step {step}/{args.total_steps} | loss={avg_loss:.5f} | "
                f"train_sec={train_wall_sec:.1f}s ({steps_per_sec:.2f} it/s) | peak_vram={peak_gb:.2f} GB")
            history["loss_log"].append({
                "step": step,
                "loss": avg_loss,
                "train_wall_sec": round(train_wall_sec, 2),
                "steps_per_sec": round(steps_per_sec, 3),
                "peak_vram_gb": round(peak_gb, 3),
            })
            running_loss = 0.0
            loss_count = 0

        if step in eval_steps:
            # Pause training wall clock during evaluation
            torch.cuda.synchronize()
            dt = time.perf_counter() - t_seg
            train_wall_sec += dt

            n_fid = args.final_fid_samples if step == args.total_steps else args.eval_fid_samples
            eval_bs = 64 if args.mode != "pixel" else 32
            imgs_list, throughput = sample_images(
                ema.shadow, ddim_sched, num_samples=n_fid, sample_shape=sample_shape,
                steps=args.ddim_steps, batch_size=eval_bs, device=device, seed=args.seed,
                stage1=stage1, scale_factor=scale_factor,
            )
            grid_imgs = torch.cat(imgs_list, dim=0)[:16]
            save_image_grid(grid_imgs, sample_dir / f"step_{step:06d}_grid16.png", nrow=4)
            fid_val = compute_fid_from_tensors(imgs_list, real_feats, inception, device)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            log(f"[{args.run_name}] EVAL step={step} | FID@{n_fid} (DDIM-{args.ddim_steps})={fid_val:.3f} | "
                f"sample_tput={throughput:.2f} img/s | train_wall={train_wall_sec:.1f}s")

            rec = {
                "step": step,
                "train_wall_sec": round(train_wall_sec, 2),
                "fid": round(fid_val, 4),
                "n_fid_samples": n_fid,
                "ddim_steps": args.ddim_steps,
                "sample_throughput_img_s": round(throughput, 3),
                "peak_vram_gb": round(peak_gb, 3),
            }
            history["eval_log"].append(rec)

            # Save compact bf16 EMA checkpoint (best + final only to stay ultra-light on Lustre quota!)
            ema_bf16 = {k: (v.to(torch.bfloat16) if v.is_floating_point() else v).cpu() for k, v in ema.state_dict().items()}
            ckpt_payload = {
                "step": step,
                "mode": args.mode,
                "n_params": n_params,
                "scale_factor": scale_factor,
                "min_snr_gamma": args.min_snr_gamma,
                "ema_state_dict": ema_bf16,
                "fid": fid_val,
                "train_wall_sec": train_wall_sec,
            }
            if fid_val < best_fid:
                best_fid = fid_val
                torch.save(ckpt_payload, ckpt_dir / "best_ema.pt")
            if step == args.total_steps:
                torch.save(ckpt_payload, ckpt_dir / "final_ema.pt")

            (run_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            unet.train()
            t_seg = time.perf_counter()

    history["best_fid"] = round(best_fid, 4)
    history["final_train_wall_sec"] = round(train_wall_sec, 2)
    history["avg_steps_per_sec"] = round(args.total_steps / max(train_wall_sec, 1e-6), 3)
    history["peak_train_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    (run_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"[{args.run_name}] DONE! best_fid={best_fid:.3f}, total_train_sec={train_wall_sec:.1f}s")


if __name__ == "__main__":
    main()
