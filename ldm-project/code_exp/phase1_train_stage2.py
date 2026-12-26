#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Zero-Confounding Stage-2 Diffusion Trainer for Phase 1 Causal Audit:
  - S0  (--variant s0_klf4)   : KL-f4, scalar 1/z_std, Min-SNR-5, Constant LR 1e-4, FP32 encode
  - S1  (--variant s1_zca)    : KL-f4, float64 reversible 3x3 ZCA whitening, Min-SNR-5, Constant LR 1e-4, FP32 encode
  - S2  (--variant s2_vanilla): KL-f4, scalar 1/z_std, Vanilla Eq.(2) (min_snr_gamma=0), Constant LR 1e-4, FP32 encode
  - S3a (--variant s3a_sample): KL-f4, official stochastic .sample(), Min-SNR-5, Constant LR 1e-4, FP32 encode

Hard invariants enforced (docs/07 §6):
  1. build_unet("ldm4") (64.64M), AdamW(lr=1e-4, wd=0), BS=64, EMA=0.999, seed=42, clip_sample=False
  2. 1,000-step linear warmup + STRICTLY CONSTANT 1e-4 to 60,000 steps (ZERO Cosine decay!)
  3. Pure FP32 Stage-1 encoding (NO bf16 autocast!)
  4. Unified FID@3k at {10k, 20k, 40k, 60k} + seed=999 10-bin Train 3k vs Val 3k loss audit
  5. Saves BOTH step_040000_ema.pt and step_060000_ema.pt in FP32
  6. Final 3-seed (42, 123, 819) DDIM-50 + DPM++ {10, 20, 50, 100s} evaluated directly on LIVE FP32 ema.shadow
     (plus optional paired hot-swap of a finetuned decoder such as C2a on the exact same latents!)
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
from diffusers import DDPMScheduler

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import build_unet, count_params, EMAHelper  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
from phase1_common import (  # noqa: E402
    EVAL_SAMPLERS_FULL,
    EVAL_SEEDS_3,
    atomic_torch_save,
    atomic_write_json,
    compute_latent_stats,
    decode_latents_fp32,
    encode_images_fp32,
    eval_t_binned_train_vs_val_loss,
    extract_inception_feats,
    fit_zca_float64,
    full_causal_metrics,
    generate_latents_uncond,
    get_or_cache_val_inception_feats,
    load_images_from_dir_or_zip,
    log,
    save_image_grid,
    summarize_3seed_records,
    verify_zca_and_roundtrip,
    whiten_zca,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["s0_klf4", "s1_zca", "s2_vanilla", "s3a_sample"])
    p.add_argument("--run-tag", type=str, default="", help="Override output dir name (default phase1_<variant>)")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True, help="Root outputs/causal_audit directory")
    p.add_argument("--val-feats-cache", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hotswap-decoder-ckpt", type=Path, default=None,
                   help="Optional finetuned KL decoder ckpt (e.g. C2a) evaluated on identical 60k 3-seed latents")
    p.add_argument("--hotswap-label", type=str, default="c2a_decoder")
    p.add_argument("--smoke-test", action="store_true", help="Short 20-step verification run ONLY")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Deterministic seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    variant = args.variant
    use_zca = (variant == "s1_zca")
    use_sample_posterior = (variant == "s3a_sample")
    min_snr_gamma = 0.0 if variant == "s2_vanilla" else 5.0
    run_tag = args.run_tag.strip() or f"phase1_{variant}"
    if args.smoke_test and not run_tag.startswith("_smoke_"):
        run_tag = f"_smoke_{run_tag}"

    res_dir = args.out_dir / run_tag
    ckpt_dir = res_dir / "checkpoints"
    sample_dir = res_dir / "samples"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    log(f"=== [{run_tag}] Starting variant={variant} | use_zca={use_zca} | min_snr_gamma={min_snr_gamma} "
        f"| posterior={'sample' if use_sample_posterior else 'mode'} | lr={args.lr} (CONSTANT after {args.warmup_steps} warmup) ===")

    # 1. Load Stage-1 kl-f4 & Pure FP32 encode Train (27k) and Val (3k)
    stage1_ckpt = args.weights_dir / "kl-f4" / "model.ckpt"
    if not stage1_ckpt.is_file():
        raise FileNotFoundError(f"Missing kl-f4 checkpoint: {stage1_ckpt}")
    stage1 = load_stage1(stage1_ckpt, device=device)
    if stage1.kind != "kl":
        raise RuntimeError(f"Expected kl Stage-1 model, got {stage1.kind}")

    max_img_n = 256 if args.smoke_test else 0
    train_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "train_split.txt", args.data_dir, max_n=max_img_n)
    val_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "val_split.txt", args.data_dir, max_n=max_img_n)

    t0_enc = time.time()
    if use_sample_posterior:
        z_raw_train, z_std_train_post = encode_images_fp32(stage1, train_imgs_u8, device, return_moments=True)
        z_raw_val, z_std_val_post = encode_images_fp32(stage1, val_imgs_u8, device, return_moments=True)
        r_post = float(
            (torch.sqrt((z_std_train_post.double() ** 2).mean()) / z_raw_train.double().std(unbiased=True)).item()
        )
        log(f"[{run_tag}] Pure FP32 encoded moments in {time.time() - t0_enc:.1f}s | r_post={r_post:.5f}")
    else:
        z_raw_train = encode_images_fp32(stage1, train_imgs_u8, device, return_moments=False)
        z_raw_val = encode_images_fp32(stage1, val_imgs_u8, device, return_moments=False)
        z_std_train_post = None
        z_std_val_post = None
        r_post = None
        log(f"[{run_tag}] Pure FP32 encoded {len(z_raw_train)} train + {len(z_raw_val)} val latents in {time.time() - t0_enc:.1f}s")

    raw_stats_train = compute_latent_stats(z_raw_train)
    raw_stats_val = compute_latent_stats(z_raw_val)

    zca: dict | None = None
    zca_asserts: dict | None = None
    scale_factor = 1.0
    if use_zca:
        zca = fit_zca_float64(z_raw_train, eps=1e-6)
        train_latents = whiten_zca(z_raw_train, zca)
        val_latents = whiten_zca(z_raw_val, zca)
        zca_asserts = verify_zca_and_roundtrip(z_raw_train, train_latents, zca, stage1, train_imgs_u8, device)
        log(f"[{run_tag}] ZCA HARD ASSERTIONS PASSED: {json.dumps(zca_asserts)}")
        with torch.inference_mode():
            rec16 = decode_latents_fp32([train_latents[:16]], stage1, device, zca=zca)[0]
        save_image_grid(rec16, sample_dir / "sanity_stage1_zca_decode16.png", nrow=4)
    else:
        z_std = float(z_raw_train.std(unbiased=True).item())
        if not math.isfinite(z_std) or z_std <= 0.0:
            raise RuntimeError(f"Invalid z_std={z_std}")
        scale_factor = 1.0 / z_std
        train_latents = z_raw_train * scale_factor
        val_latents = z_raw_val * scale_factor
        with torch.inference_mode():
            rec16 = decode_latents_fp32([train_latents[:16]], stage1, device, scale_factor=scale_factor)[0]
        gt16 = train_imgs_u8[:16].float().div(127.5).sub(1.0)
        mse16 = ((rec16 * 0.5 + 0.5 - (gt16 * 0.5 + 0.5)) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
        psnr_chk = float((10.0 * torch.log10(1.0 / mse16)).mean().item())
        save_image_grid(rec16, sample_dir / "sanity_stage1_decode16.png", nrow=4)
        log(f"[{run_tag}] Scalar scaling z_std={z_std:.6f} scale_factor={scale_factor:.8f} | 16-img FP32 roundtrip PSNR={psnr_chk:.2f} dB")
        if psnr_chk < 25.0:
            raise RuntimeError(f"Stage-1 FP32 roundtrip sanity failed: {psnr_chk:.2f} dB")

    scaled_stats_train = compute_latent_stats(train_latents)
    if use_sample_posterior:
        assert z_std_train_post is not None and z_std_val_post is not None
        train_post_std_scaled = z_std_train_post * scale_factor
        val_post_std_scaled = z_std_val_post * scale_factor
    else:
        train_post_std_scaled = None
        val_post_std_scaled = None

    # Fixed 3,000 train & val subsets for 10-bin t-bucket loss audit (docs/07 §6.2 #4)
    n_loss_eval = min(3000, len(train_latents), len(val_latents))
    train_latents_eval3k = train_latents[:n_loss_eval].clone()
    val_latents_eval3k = val_latents[:n_loss_eval].clone()

    del train_imgs_u8, val_imgs_u8, z_raw_train, z_raw_val
    if z_std_train_post is not None:
        del z_std_train_post, z_std_val_post

    # Load cached val Inception features (3,000 real val faces)
    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt", args.data_dir,
        args.val_feats_cache, args.torch_home, device,
    )
    stage1.cpu()
    inception.cpu()
    torch.cuda.empty_cache()

    # 2. Build 64.64M LDM-4 UNet + FP32 EMA + Optimizer (STRICT Constant LR after warmup!)
    unet = build_unet("ldm4").to(device)
    n_params = count_params(unet)
    if n_params != 64640771:
        raise RuntimeError(f"Unexpected ldm4 param count: {n_params} != 64640771")
    ema = EMAHelper(unet, decay=args.ema_decay)
    noise_sched = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="epsilon",
        clip_sample=False,
    )
    alphas_cumprod = noise_sched.alphas_cumprod.to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    if use_sample_posterior:
        assert train_post_std_scaled is not None
        ds = TensorDataset(train_latents, train_post_std_scaled)
    else:
        ds = TensorDataset(train_latents)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)

    if args.smoke_test:
        total_steps = 20
        warmup_steps = 5
        eval_milestones = {10, 20}
        save_steps = {10, 20}
        n_fid_samples = 64
        eval_seeds = (42,)
        eval_samplers = (("ddim", 10), ("dpmsolver++", 10))
        dpm40k_steps: tuple[int, ...] = (10,)
        log_every = 10
    else:
        total_steps = args.total_steps
        warmup_steps = args.warmup_steps
        eval_milestones = {10000, 20000, 40000, total_steps}
        save_steps = {40000, total_steps}
        n_fid_samples = 3000
        eval_seeds = EVAL_SEEDS_3
        eval_samplers = EVAL_SAMPLERS_FULL
        dpm40k_steps = (10, 20, 50, 100)
        log_every = 2000

    history: dict = {
        "status": "RUNNING",
        "run_tag": run_tag,
        "variant": variant,
        "smoke_test": bool(args.smoke_test),
        "n_params": n_params,
        "total_steps": total_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "lr_schedule": f"{warmup_steps}_linear_warmup_then_constant_{args.lr}",
        "warmup_steps": warmup_steps,
        "ema_decay": args.ema_decay,
        "min_snr_gamma": min_snr_gamma,
        "encode_dtype": "float32_no_autocast_no_tf32",
        "decode_dtype": "float32",
        "posterior_mode": "sample" if use_sample_posterior else "mode",
        "r_post": r_post,
        "use_zca": use_zca,
        "scale_factor": scale_factor,
        "zca_stats": None if zca is None else {
            "mu": zca["mu"].tolist(),
            "W": zca["W"].tolist(),
            "W_inv": zca["W_inv"].tolist(),
            "eigvals": zca["eigvals"],
            "eps": zca["eps"],
            "assertions": zca_asserts,
        },
        "latent_stats_raw_train": raw_stats_train,
        "latent_stats_raw_val": raw_stats_val,
        "latent_stats_stage2_input_train": scaled_stats_train,
        "seed": args.seed,
        "gpu_name": torch.cuda.get_device_name(0),
        "loss_log": [],
        "milestone_eval_log": [],
        "t_binned_loss_log": [],
        "step40k_dpm_single_seed": [],
        "final_60k_3seed_records": [],
        "final_60k_3seed_summary": {},
        "hotswap_60k_3seed_records": [],
        "hotswap_60k_3seed_summary": {},
    }
    atomic_write_json(res_dir / "metrics.json", history)

    def _save_fp32_ema(cur_step: int, milestone_rec: dict) -> Path:
        ckpt_path = ckpt_dir / f"step_{cur_step:06d}_ema.pt"
        payload = {
            "step": int(cur_step),
            "variant": variant,
            "ema_dtype": "float32",
            "n_params": n_params,
            "min_snr_gamma": min_snr_gamma,
            "use_zca": use_zca,
            "scale_factor": scale_factor,
            "zca_params": None if zca is None else {
                "mu": zca["mu"].cpu(),
                "W": zca["W"].cpu(),
                "W_inv": zca["W_inv"].cpu(),
                "eigvals": zca["eigvals"],
                "eps": zca["eps"],
            },
            "posterior_mode": "sample" if use_sample_posterior else "mode",
            "ema_state_dict": {k: v.detach().float().cpu() for k, v in ema.state_dict().items()},
            "milestone_ddim50": milestone_rec,
        }
        atomic_torch_save(payload, ckpt_path)
        log(f"[{run_tag}] Saved FP32 EMA checkpoint -> {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.1f} MB)")
        return ckpt_path

    def _run_milestone(cur_step: int, cur_wall: float) -> dict:
        stage1.to(device)
        inception.to(device)
        # 1. Unified FID@3k (DDIM-50, seed=42) on live FP32 ema.shadow
        ddim_st = 10 if args.smoke_test else 50
        lats, tput = generate_latents_uncond(
            ema.shadow, "ddim", ddim_st, n_fid_samples, (3, 32, 32), 64, device, seed=42, clip_sample=False
        )
        imgs = decode_latents_fp32(lats, stage1, device, scale_factor=scale_factor, zca=zca)
        feats = extract_inception_feats(imgs, inception, device)
        m = full_causal_metrics(
            real_feats, feats, device,
            ckpt_step=cur_step, ema_dtype="float32",
            sampler="ddim", steps=ddim_st, seed=42, throughput_img_s=tput,
        )
        m["train_wall_sec"] = round(cur_wall, 1)
        save_image_grid(torch.cat(imgs, 0)[:16], sample_dir / f"step_{cur_step:06d}_ddim{ddim_st}_grid16.png", nrow=4)
        history["milestone_eval_log"].append(m)
        log(f"[{run_tag}] MILESTONE step={cur_step:6d} | FID@{n_fid_samples}={m['fid_3k']:.3f} "
            f"(mean={m['fid_mean_term']:.3f} cov={m['fid_cov_term']:.3f}) | "
            f"KID={m['kid_x1e3_mean']:.3f} | P={m['precision']:.3f} R={m['recall']:.3f}")

        # 2. Fixed seed=999 10-bin Train 3k vs Val 3k loss audit
        tb = eval_t_binned_train_vs_val_loss(
            ema.shadow, train_latents_eval3k, val_latents_eval3k,
            noise_sched, alphas_cumprod, device, seed=999, min_snr_gamma=5.0, batch_size=128,
        )
        tb["ckpt_step"] = int(cur_step)
        history["t_binned_loss_log"].append(tb)
        log(f"[{run_tag}] T-BIN LOSS step={cur_step:6d} | Train MSE={tb['train_eps_mse_mean']:.5f} Val MSE={tb['val_eps_mse_mean']:.5f} | "
            f"Train MinSNR5={tb['train_minsnr5_mean']:.5f} Val MinSNR5={tb['val_minsnr5_mean']:.5f}")

        # 3. Save 40k / 60k FP32 checkpoints
        if cur_step in save_steps:
            _save_fp32_ema(cur_step, m)

        # 4. At 40k, also run single-seed (42) DPM++ curve for apples-to-apples check vs ov_job5 @ 40k
        if cur_step == 40000 or (args.smoke_test and cur_step == 10):
            for dst in dpm40k_steps:
                l40, tp40 = generate_latents_uncond(
                    ema.shadow, "dpmsolver++", dst, n_fid_samples, (3, 32, 32), 64, device, seed=42, clip_sample=False
                )
                i40 = decode_latents_fp32(l40, stage1, device, scale_factor=scale_factor, zca=zca)
                f40 = extract_inception_feats(i40, inception, device)
                r40 = full_causal_metrics(
                    real_feats, f40, device,
                    ckpt_step=cur_step, ema_dtype="float32",
                    sampler="dpmsolver++", steps=dst, seed=42, throughput_img_s=tp40,
                )
                history["step40k_dpm_single_seed"].append(r40)
                log(f"[{run_tag}] 40k DPM++ {dst:3d}s (seed=42) | FID={r40['fid_3k']:.3f} "
                    f"(mean={r40['fid_mean_term']:.3f} cov={r40['fid_cov_term']:.3f}) | P={r40['precision']:.3f} R={r40['recall']:.3f}")

        stage1.cpu()
        inception.cpu()
        torch.cuda.empty_cache()
        atomic_write_json(res_dir / "metrics.json", history)
        return m

    # 3. Training Loop
    torch.cuda.reset_peak_memory_stats()
    step = 0
    train_wall = 0.0
    pure_train_vram = 0.0
    running_loss = 0.0
    loss_cnt = 0
    data_iter = iter(loader)
    t_seg = time.perf_counter()

    log(f"[{run_tag}] Entering training loop: total_steps={total_steps}, BS={args.batch_size}...")
    while step < total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        if use_sample_posterior:
            x_mu, x_sd = batch
            x0 = x_mu.to(device, non_blocking=True) + x_sd.to(device, non_blocking=True) * torch.randn_like(x_mu, device=device)
        else:
            x0 = batch[0].to(device, non_blocking=True)

        step += 1
        # STRICT 1k linear warmup + STRICTLY CONSTANT args.lr (ZERO Cosine decay!)
        if step <= warmup_steps:
            cur_lr = args.lr * (step / float(warmup_steps))
        else:
            cur_lr = args.lr
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if step in (warmup_steps + 1, total_steps // 2, total_steps):
            actual_lr = optimizer.param_groups[0]["lr"]
            if abs(actual_lr - args.lr) > 1e-12:
                raise RuntimeError(f"Constant LR invariant violated at step {step}: {actual_lr} != {args.lr}")

        bs = x0.shape[0]
        t = torch.randint(0, 1000, (bs,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = noise_sched.add_noise(x0, noise, t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            eps_pred = unet(xt, t).sample
            mse = F.mse_loss(eps_pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
            if min_snr_gamma > 0.0:
                ab = alphas_cumprod[t].float()
                snr = ab / (1.0 - ab).clamp_min(1e-8)
                w = torch.clamp(snr, max=min_snr_gamma) / snr.clamp_min(1e-8)
                loss = (w * mse).mean()
            else:
                loss = mse.mean()

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
        ema.update(unet, step)

        running_loss += float(loss.item())
        loss_cnt += 1

        if step == 100 or step % log_every == 0 or step == total_steps:
            torch.cuda.synchronize()
            train_wall += time.perf_counter() - t_seg
            t_seg = time.perf_counter()
            avg_loss = running_loss / max(loss_cnt, 1)
            it_s = step / max(train_wall, 1e-6)
            pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
            if not history["milestone_eval_log"]:
                pure_train_vram = max(pure_train_vram, pk)
            history["loss_log"].append({
                "step": step,
                "lr": cur_lr,
                "loss": round(avg_loss, 6),
                "train_wall_sec": round(train_wall, 1),
                "it_s": round(it_s, 3),
                "peak_vram_gb": round(pk, 3),
            })
            log(f"[{run_tag}] step={step:6d}/{total_steps} | lr={cur_lr:.2e} | loss={avg_loss:.5f} | "
                f"it/s={it_s:.2f} | wall={train_wall / 60:.1f}m | vram={pk:.2f} GB")
            running_loss, loss_cnt = 0.0, 0

        if step in eval_milestones:
            torch.cuda.synchronize()
            train_wall += time.perf_counter() - t_seg
            _run_milestone(step, train_wall)
            unet.train()
            t_seg = time.perf_counter()

    # Release training-only buffers before final 3-seed eval on LIVE FP32 ema.shadow
    del unet, optimizer, train_latents, val_latents
    if train_post_std_scaled is not None:
        del train_post_std_scaled, val_post_std_scaled
    torch.cuda.empty_cache()

    # 4. Final 3-seed evaluation directly on LIVE FP32 ema.shadow (docs/07 §6.2 #3)
    log(f"[{run_tag}] Starting final 3-seed eval directly on LIVE FP32 ema.shadow (step={total_steps})...")
    stage1.to(device)
    inception.to(device)
    stage1_hotswap = None
    if args.hotswap_decoder_ckpt is not None and args.hotswap_decoder_ckpt.is_file():
        stage1_hotswap = load_stage1(stage1_ckpt, device=device)
        stage1_hotswap.load_finetuned_decoder(args.hotswap_decoder_ckpt)
        stage1_hotswap.float().eval().to(device)
        history["hotswap_decoder_ckpt"] = str(args.hotswap_decoder_ckpt)
        history["hotswap_label"] = args.hotswap_label
        log(f"[{run_tag}] Loaded hot-swap decoder ({args.hotswap_label}) from {args.hotswap_decoder_ckpt}")

    for sname, st in eval_samplers:
        for sd in eval_seeds:
            lats, tput = generate_latents_uncond(
                ema.shadow, sname, st, n_fid_samples, (3, 32, 32), 64, device, seed=sd, clip_sample=False
            )
            imgs = decode_latents_fp32(lats, stage1, device, scale_factor=scale_factor, zca=zca)
            feats = extract_inception_feats(imgs, inception, device)
            rec = full_causal_metrics(
                real_feats, feats, device,
                ckpt_step=total_steps, ema_dtype="float32",
                sampler=sname, steps=st, seed=sd, throughput_img_s=tput,
            )
            history["final_60k_3seed_records"].append(rec)
            log(f"[{run_tag}] FINAL 60k {sname:11s} {st:3d}s seed={sd:3d} | FID={rec['fid_3k']:.3f} "
                f"(mean={rec['fid_mean_term']:.3f} cov={rec['fid_cov_term']:.3f}) | "
                f"KID={rec['kid_x1e3_mean']:.3f} | P={rec['precision']:.3f} R={rec['recall']:.3f}")

            if sd == 42 and (st in (20, 50, 100) or args.smoke_test):
                save_image_grid(torch.cat(imgs, 0)[:16], sample_dir / f"final_{sname}_{st:03d}s_seed42_grid16.png", nrow=4)

            if stage1_hotswap is not None:
                imgs_hs = decode_latents_fp32(lats, stage1_hotswap, device, scale_factor=scale_factor, zca=zca)
                feats_hs = extract_inception_feats(imgs_hs, inception, device)
                rec_hs = full_causal_metrics(
                    real_feats, feats_hs, device,
                    ckpt_step=total_steps, ema_dtype="float32",
                    sampler=sname, steps=st, seed=sd, throughput_img_s=tput,
                )
                rec_hs["decoder_label"] = args.hotswap_label
                rec_hs["fid_delta_vs_official"] = round(rec_hs["fid_3k"] - rec["fid_3k"], 4)
                history["hotswap_60k_3seed_records"].append(rec_hs)
                log(f"[{run_tag}] HOTSWAP({args.hotswap_label}) {sname:11s} {st:3d}s seed={sd:3d} | "
                    f"FID={rec_hs['fid_3k']:.3f} (delta={rec_hs['fid_delta_vs_official']:+.3f}) | "
                    f"P={rec_hs['precision']:.3f} R={rec_hs['recall']:.3f}")
                if sd == 42 and st == 50:
                    save_image_grid(
                        torch.cat(imgs_hs, 0)[:16],
                        sample_dir / f"final_{sname}_{st:03d}s_{args.hotswap_label}_seed42_grid16.png",
                        nrow=4,
                    )

        # Persist progress after every sampler
        history["final_60k_3seed_summary"] = summarize_3seed_records(history["final_60k_3seed_records"])
        if history["hotswap_60k_3seed_records"]:
            history["hotswap_60k_3seed_summary"] = summarize_3seed_records(history["hotswap_60k_3seed_records"])
        atomic_write_json(res_dir / "metrics.json", history)

    history["final_train_wall_sec"] = round(train_wall, 1)
    history["avg_steps_per_sec"] = round(total_steps / max(train_wall, 1e-6), 3)
    history["pure_train_vram_gb"] = round(pure_train_vram, 3)
    history["status"] = "COMPLETED"
    atomic_write_json(res_dir / "metrics.json", history)
    log(f"=== [{run_tag}] COMPLETED -> {res_dir / 'metrics.json'} ===")


if __name__ == "__main__":
    main()
