#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Zero-retraining Sampling Acceleration Benchmark & Cross-Model Speed/VRAM Audit:
  1. DDPM vs DDIM vs DPM-Solver++ on the same trained LDM-4 EMA checkpoint
     across {10, 20, 50, 100} (+250 DDPM / 200 DDIM) steps:
       - Fixed-seed 3x4 face comparison matrix
       - Full 3,000-sample FID + throughput (samples/sec) Pareto curve
  2. Denoising trajectory visualization (t=1000 -> 0)
  3. Same-GPU (A800) throughput & peak VRAM benchmark for Pixel-DDPM vs LDM-4 vs LDM-8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from diffusers import DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import build_unet, count_params  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
from train_diffusion import (  # noqa: E402
    log,
    save_image_grid,
    get_or_cache_val_inception_feats,
    compute_fid_from_tensors,
)


def make_scheduler(name: str, clip_sample: bool = False):
    base = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="epsilon",
        clip_sample=clip_sample,
    )
    if name == "ddpm":
        return base
    elif name == "ddim":
        return DDIMScheduler.from_config(base.config)
    elif name == "dpmsolver++":
        return DPMSolverMultistepScheduler.from_config(
            base.config,
            algorithm_type="dpmsolver++",
            solver_order=2,
        )
    raise ValueError(f"Unknown sampler: {name}")


@torch.inference_mode()
def run_sampler(unet, sampler_name: str, steps: int, num_samples: int,
                sample_shape: tuple[int, int, int], batch_size: int,
                device: torch.device, seed: int = 42,
                stage1=None, scale_factor: float = 1.0,
                clip_sample: bool = False):
    sched = make_scheduler(sampler_name, clip_sample=clip_sample)
    gen = torch.Generator(device=device).manual_seed(seed)
    imgs_out = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    done = 0
    while done < num_samples:
        bs = min(batch_size, num_samples - done)
        sched.set_timesteps(steps, device=device)  # reset multistep solver state per batch!
        x = torch.randn((bs, *sample_shape), generator=gen, device=device, dtype=torch.float32)
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet(x, t).sample
            x = sched.step(eps.float(), t, x).prev_sample
        if stage1 is not None:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                img = stage1.decode_scaled(x, scale_factor).float()
        else:
            img = x.float()
        imgs_out.append(img.clamp(-1.0, 1.0).cpu())
        done += bs
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return imgs_out, num_samples / max(elapsed, 1e-6), elapsed, peak_gb


@torch.inference_mode()
def save_denoising_trajectory(unet, stage1, scale_factor: float, device: torch.device,
                              out_path: Path, steps: int = 50, n_faces: int = 4, seed: int = 123):
    sched = make_scheduler("ddim", clip_sample=False)
    sched.set_timesteps(steps, device=device)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n_faces, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)

    # Capture 7 snapshots across denoising progression
    snap_indices = [0, 8, 16, 25, 34, 42, steps - 1]
    rows = []  # list of [n_faces, 3, 128, 128]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        img0 = stage1.decode_scaled(x, scale_factor).float().clamp(-1.0, 1.0).cpu()
    rows.append(img0)  # pure noise decoded (t=1000)

    for idx, t in enumerate(sched.timesteps):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            eps = unet(x, t).sample
        out = sched.step(eps.float(), t, x)
        x = out.prev_sample
        if idx in snap_indices[1:]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                img = stage1.decode_scaled(x, scale_factor).float().clamp(-1.0, 1.0).cpu()
            rows.append(img)

    # Layout: n_faces rows x len(rows) columns
    ncols = len(rows)
    tiles = []
    for f_i in range(n_faces):
        for c_i in range(ncols):
            tiles.append(rows[c_i][f_i])
    save_image_grid(torch.stack(tiles, 0), out_path, nrow=ncols)
    log(f"Saved denoising trajectory ({n_faces}x{ncols}) -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ldm4-ckpt", type=Path, required=True)
    p.add_argument("--ldm8-ckpt", type=Path, default=None)
    p.add_argument("--pixel-ckpt", type=Path, default=None)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--n-fid-samples", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    out_dir = args.out_dir / "sampler_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt",
        args.data_dir,
        args.out_dir / "val_inception_feats.npy",
        args.torch_home,
        device,
    )

    # Load LDM-4 + vq-f4
    ck4 = torch.load(args.ldm4_ckpt, map_location="cpu", weights_only=True)
    unet4 = build_unet("ldm4").to(device)
    unet4.load_state_dict(ck4["ema_state_dict"])
    unet4.eval()
    sf4 = float(ck4["scale_factor"])
    vq4 = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)

    # 1. Denoising trajectory figure
    save_denoising_trajectory(unet4, vq4, sf4, device, out_dir / "fig_denoising_trajectory.png")

    # 2. Sampler acceleration benchmark on LDM-4
    grid_configs = [
        ("ddpm", [10, 20, 50, 100, 250]),
        ("ddim", [10, 20, 50, 100, 200]),
        ("dpmsolver++", [10, 20, 50, 100]),
    ]
    results = {
        "ldm4_ckpt": str(args.ldm4_ckpt),
        "n_fid_samples": args.n_fid_samples,
        "gpu_name": torch.cuda.get_device_name(0),
        "sampler_curves": [],
        "cross_model_speed": [],
    }

    # For 3x4 fixed-seed visual comparison (steps = 10, 20, 50, 100)
    matrix_steps = [10, 20, 50, 100]
    matrix_faces_per_cell = 4  # we save 4 separate 3x4 matrices + 1 combined strip
    saved_visuals = {}  # (sampler, step) -> [16, 3, 128, 128]

    for sampler_name, step_list in grid_configs:
        for steps in step_list:
            imgs_list, tput, elapsed, peak_gb = run_sampler(
                unet4, sampler_name, steps, num_samples=args.n_fid_samples,
                sample_shape=(3, 32, 32), batch_size=64, device=device,
                seed=args.seed, stage1=vq4, scale_factor=sf4, clip_sample=False,
            )
            fid_val = compute_fid_from_tensors(imgs_list, real_feats, inception, device)
            first16 = torch.cat(imgs_list, 0)[:16]
            save_image_grid(first16, out_dir / f"ldm4_{sampler_name}_s{steps:03d}_grid16.png", nrow=4)
            if steps in matrix_steps:
                saved_visuals[(sampler_name, steps)] = first16
            rec = {
                "sampler": sampler_name,
                "steps": steps,
                "fid": round(fid_val, 4),
                "throughput_img_s": round(tput, 3),
                "elapsed_sec": round(elapsed, 2),
                "peak_vram_gb": round(peak_gb, 3),
            }
            results["sampler_curves"].append(rec)
            log(f"[LDM-4] {sampler_name:11s} steps={steps:3d} | FID@{args.n_fid_samples}={fid_val:.3f} | "
                f"tput={tput:.2f} img/s | peak_vram={peak_gb:.2f} GB")

    # Build fixed-seed 3x4 comparison matrices for individual faces (face indices 0..3)
    for fi in range(matrix_faces_per_cell):
        tiles = []
        for sname in ("ddpm", "ddim", "dpmsolver++"):
            for st in matrix_steps:
                tiles.append(saved_visuals[(sname, st)][fi])
        save_image_grid(torch.stack(tiles, 0), out_dir / f"matrix_3x4_face{fi}.png", nrow=4)

    # Also build a 3x4 matrix where each cell shows a 2x2 mini-collage (clean macro view)
    # 3 rows (DDPM/DDIM/DPM-Solver++) x 4 cols (10/20/50/100) for face 0 & 1 side-by-side (3 rows x 8 cols)
    tiles_pair = []
    for sname in ("ddpm", "ddim", "dpmsolver++"):
        for st in matrix_steps:
            tiles_pair.append(saved_visuals[(sname, st)][0])
        for st in matrix_steps:
            tiles_pair.append(saved_visuals[(sname, st)][1])
    save_image_grid(torch.stack(tiles_pair, 0), out_dir / "matrix_3x8_two_faces.png", nrow=8)

    # 3. Cross-model same-GPU sampling benchmark (Pixel-DDPM vs LDM-4 vs LDM-8 at 50 & 100 DDIM)
    for steps in (50, 100):
        # LDM-4 already measured above, pull its entry
        m4 = [r for r in results["sampler_curves"] if r["sampler"] == "ddim" and r["steps"] == steps][0]
        results["cross_model_speed"].append({
            "model": "LDM-4 (vq-f4)",
            "n_params": count_params(unet4),
            "ddim_steps": steps,
            "fid": m4["fid"],
            "throughput_img_s": m4["throughput_img_s"],
            "peak_vram_gb": m4["peak_vram_gb"],
        })

    del unet4, vq4
    torch.cuda.empty_cache()

    if args.ldm8_ckpt is not None and args.ldm8_ckpt.is_file():
        ck8 = torch.load(args.ldm8_ckpt, map_location="cpu", weights_only=True)
        unet8 = build_unet("ldm8").to(device)
        unet8.load_state_dict(ck8["ema_state_dict"])
        unet8.eval()
        sf8 = float(ck8["scale_factor"])
        vq8 = load_stage1(args.weights_dir / "vq-f8" / "model.ckpt", device=device)
        for steps in (50, 100):
            imgs_list, tput, elapsed, peak_gb = run_sampler(
                unet8, "ddim", steps, num_samples=args.n_fid_samples,
                sample_shape=(4, 16, 16), batch_size=64, device=device,
                seed=args.seed, stage1=vq8, scale_factor=sf8, clip_sample=False,
            )
            fid_val = compute_fid_from_tensors(imgs_list, real_feats, inception, device)
            save_image_grid(torch.cat(imgs_list, 0)[:16], out_dir / f"ldm8_ddim_s{steps:03d}_grid16.png", nrow=4)
            results["cross_model_speed"].append({
                "model": "LDM-8 (vq-f8)",
                "n_params": count_params(unet8),
                "ddim_steps": steps,
                "fid": round(fid_val, 4),
                "throughput_img_s": round(tput, 3),
                "peak_vram_gb": round(peak_gb, 3),
            })
            log(f"[LDM-8] ddim steps={steps:3d} | FID={fid_val:.3f} | tput={tput:.2f} img/s | peak_vram={peak_gb:.2f} GB")
        del unet8, vq8
        torch.cuda.empty_cache()

    if args.pixel_ckpt is not None and args.pixel_ckpt.is_file():
        ckp = torch.load(args.pixel_ckpt, map_location="cpu", weights_only=True)
        unetp = build_unet("pixel").to(device)
        unetp.load_state_dict(ckp["ema_state_dict"])
        unetp.eval()
        for steps in (50, 100):
            imgs_list, tput, elapsed, peak_gb = run_sampler(
                unetp, "ddim", steps, num_samples=args.n_fid_samples,
                sample_shape=(3, 128, 128), batch_size=32, device=device,
                seed=args.seed, stage1=None, scale_factor=1.0, clip_sample=True,
            )
            fid_val = compute_fid_from_tensors(imgs_list, real_feats, inception, device)
            save_image_grid(torch.cat(imgs_list, 0)[:16], out_dir / f"pixel_ddim_s{steps:03d}_grid16.png", nrow=4)
            results["cross_model_speed"].append({
                "model": "Pixel-DDPM (LDM-1)",
                "n_params": count_params(unetp),
                "ddim_steps": steps,
                "fid": round(fid_val, 4),
                "throughput_img_s": round(tput, 3),
                "peak_vram_gb": round(peak_gb, 3),
            })
            log(f"[Pixel] ddim steps={steps:3d} | FID={fid_val:.3f} | tput={tput:.2f} img/s | peak_vram={peak_gb:.2f} GB")
        del unetp
        torch.cuda.empty_cache()

    (out_dir / "sampler_benchmark.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"ALL SAMPLER BENCHMARKS SAVED -> {out_dir / 'sampler_benchmark.json'}")


if __name__ == "__main__":
    main()
