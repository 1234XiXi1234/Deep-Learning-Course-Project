#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Overnight Job 5 & 6 Dual-Mode Trainer (FP32 EMA, Unified FID@3k + KID + Prec/Rec, --deadline-epoch):
  --task klf4       : Controlled KL-f4 vs VQ-f4 Stage-2 Ablation (64.64M UNet, 60k steps, in-RAM encoding)
  --task scaling180k: Converged LDM-4 Scaling Run (60k -> 180k, random HFlip latents in RAM = 54k faces,
                      Cosine LR, step+60000 EMA offset, FP32 EMA, Official vs FT-GAN+ drop-in eval!)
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
from diffusers import DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler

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
from ov_job1_rigor_demos import (  # noqa: E402
    extract_inception_feats,
    full_dist_metrics,
    generate_latents_uncond,
    decode_latents_list,
)


@torch.inference_mode()
def encode_images_in_ram(stage1, imgs_u8: torch.Tensor, device: torch.device,
                         hflip: bool = False, batch_size: int = 128) -> torch.Tensor:
    stage1.eval().to(device)
    out = None
    n = len(imgs_u8)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        x = imgs_u8[s:e].to(device, non_blocking=True).float().div_(127.5).sub_(1.0)
        if hflip:
            x = torch.flip(x, dims=[3])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z = stage1.encode_pre_quant(x).float().cpu()
        if out is None:
            out = torch.empty((n, *z.shape[1:]), dtype=torch.float32)
        out[s:e].copy_(z)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["klf4", "scaling180k"])
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--warm-start-ckpt", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--deadline-epoch", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    is_kl = (args.task == "klf4")
    run_name = "ov_job5_ldm4_klf4" if is_kl else "ov_job6_ldm4_scaling180k"
    res_dir = args.out_dir / run_name
    sample_dir = res_dir / "samples"
    ckpt_dir = res_dir / "checkpoints"
    sample_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Stage 1 & Prepare In-RAM Latents (0 MB new disk cache!)
    if is_kl:
        stage1_ckpt = args.weights_dir / "kl-f4" / "model.ckpt"
        if not stage1_ckpt.is_file():
            raise FileNotFoundError(f"Missing kl-f4 checkpoint: {stage1_ckpt}")
        stage1 = load_stage1(stage1_ckpt, device=device)
        assert stage1.kind == "kl", f"Expected kl model, got {stage1.kind}"
        train_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "train_split.txt", args.data_dir)
        t0_enc = time.time()
        z_raw = encode_images_in_ram(stage1, train_imgs_u8, device, hflip=False)
        z_std = float(z_raw.std(unbiased=True).item())
        scale_factor = 1.0 / z_std
        train_latents = z_raw * scale_factor
        # Round-trip PSNR check
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rec16 = stage1.decode_scaled(train_latents[:16].to(device), scale_factor).float().clamp(-1.0, 1.0).cpu()
        gt16 = train_imgs_u8[:16].float().div(127.5).sub(1.0)
        mse16 = ((rec16 * 0.5 + 0.5 - (gt16 * 0.5 + 0.5)) ** 2).mean(dim=(1, 2, 3))
        psnr_chk = float((10.0 * torch.log10(1.0 / mse16.clamp_min(1e-12))).mean().item())
        save_image_grid(rec16, sample_dir / "sanity_klf4_decode16.png", nrow=4)
        log(f"[KL-f4] Encoded 27k train latents in RAM in {time.time()-t0_enc:.1f}s | z_std={z_std:.5f} "
            f"scale_factor={scale_factor:.6f} | roundtrip PSNR={psnr_chk:.2f} dB")
        if psnr_chk < 25.0:
            raise RuntimeError(f"KL-f4 round-trip sanity failed: {psnr_chk:.2f} dB")
        train_latents_flip = None
        del train_imgs_u8
    else:
        meta4 = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
        scale_factor = float(meta4["scale_factor"])
        train_latents = torch.load(args.data_dir / meta4["latent_file"], map_location="cpu", weights_only=True).clone().float()
        stage1_ckpt = args.weights_dir / "vq-f4" / "model.ckpt"
        stage1 = load_stage1(stage1_ckpt, device=device)
        # Pre-encode horizontally flipped 27k train images in RAM -> 54k effective unique faces!
        train_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "train_split.txt", args.data_dir)
        t0_fl = time.time()
        train_latents_flip = encode_images_in_ram(stage1, train_imgs_u8, device, hflip=True) * scale_factor
        log(f"[Scaling180k] Pre-encoded 27k HFlip vq-f4 latents in RAM in {time.time()-t0_fl:.1f}s (54k effective faces, 0 MB disk)")
        del train_imgs_u8

    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt", args.data_dir,
        args.out_dir / "val_inception_feats.npy", args.torch_home, device,
    )
    stage1.cpu()
    inception.cpu()
    torch.cuda.empty_cache()

    # 2. Build parameter-matched 64.64M LDM-4 UNet + EMA
    unet = build_unet("ldm4").to(device)
    n_params = count_params(unet)
    step_offset = 0
    if not is_kl and args.warm_start_ckpt is not None and args.warm_start_ckpt.is_file():
        ck = torch.load(args.warm_start_ckpt, map_location="cpu", weights_only=True)
        sd_fp32 = {k: v.float() for k, v in ck["ema_state_dict"].items()}
        unet.load_state_dict(sd_fp32)
        step_offset = int(ck.get("step", 60000))
        log(f"[Scaling180k] Warm-started FP32 weights from {args.warm_start_ckpt} (step_offset={step_offset})")

    ema_decay = 0.999 if is_kl else 0.9995
    ema = EMAHelper(unet, decay=ema_decay)
    noise_sched = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                                beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    alphas_cumprod = noise_sched.alphas_cumprod.to(device)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    if train_latents_flip is not None:
        ds = TensorDataset(train_latents, train_latents_flip)
    else:
        ds = TensorDataset(train_latents)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0, pin_memory=True)

    # Unified FID@3k eval milestones (ZERO 1k->3k cliff!)
    if is_kl:
        eval_steps = {10000, 20000, 40000, args.total_steps}
    else:
        eval_steps = {30000, 60000, 90000, args.total_steps}  # corresponds to global 90k, 120k, 150k, 180k!

    torch.cuda.reset_peak_memory_stats()
    history = {
        "run_name": run_name,
        "task": args.task,
        "n_params": n_params,
        "step_offset": step_offset,
        "target_new_steps": args.total_steps,
        "scale_factor": scale_factor,
        "ema_decay": ema_decay,
        "hflip_aug": train_latents_flip is not None,
        "loss_log": [],
        "eval_log": [],
    }

    step = 0
    train_wall = 0.0
    pure_vram = 0.0
    running_loss, loss_cnt = 0.0, 0
    best_fid = 1e9
    ckpt_out = ckpt_dir / "best_ema.pt"
    data_iter = iter(loader)
    t_seg = time.perf_counter()

    def run_unified_eval(cur_step: int) -> dict:
        nonlocal best_fid
        stage1.to(device)
        inception.to(device)
        lats, tput = generate_latents_uncond(ema.shadow, "ddim", 50, 3000, (3, 32, 32), 64, device, seed=42, clip_sample=False)
        imgs = decode_latents_list(lats, stage1, scale_factor, device)
        feats = extract_inception_feats(imgs, inception, device)
        m = full_dist_metrics(real_feats, feats, device)
        g_step = cur_step + step_offset
        save_image_grid(torch.cat(imgs, 0)[:16], sample_dir / f"step_{g_step:06d}_grid16.png", nrow=4)
        rec = {
            "local_step": cur_step,
            "global_step": g_step,
            "train_wall_sec": round(train_wall, 1),
            "throughput_img_s": round(tput, 2),
            **m,
        }
        history["eval_log"].append(rec)
        log(f"[{run_name}] EVAL global_step={g_step:6d} (DDIM-50, 3k) | FID@3k={m['fid_3k']:.3f} | "
            f"KID={m['kid_x1e3_mean']:.3f} | P={m['precision']:.3f} R={m['recall']:.3f}")
        if m["fid_3k"] < best_fid:
            best_fid = m["fid_3k"]
            tmp_p = ckpt_out.with_suffix(".pt.tmp")
            torch.save({
                "step": g_step,
                "ema_state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in ema.state_dict().items()},
                "scale_factor": scale_factor,
                "fid_3k": m["fid_3k"],
            }, tmp_p)
            tmp_p.replace(ckpt_out)
        stage1.cpu()
        inception.cpu()
        torch.cuda.empty_cache()
        return rec

    while step < args.total_steps:
        if args.deadline_epoch > 0 and time.time() >= args.deadline_epoch:
            log(f"[{run_name}] Soft deadline reached at local step {step} (global {step + step_offset}); stopping gracefully!")
            break
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        if train_latents_flip is not None:
            x_orig, x_flip = batch
            use_flip = (torch.rand(x_orig.shape[0]) < 0.5).view(-1, 1, 1, 1)
            x0 = torch.where(use_flip, x_flip, x_orig).to(device, non_blocking=True)
        else:
            x0 = batch[0].to(device, non_blocking=True)

        bs = x0.shape[0]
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
        noise = torch.randn_like(x0)
        xt = noise_sched.add_noise(x0, noise, t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            eps_pred = unet(xt, t).sample
            mse = F.mse_loss(eps_pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
            ab = alphas_cumprod[t].float()
            snr = ab / (1.0 - ab).clamp_min(1e-8)
            w = torch.minimum(snr, torch.full_like(snr, 5.0)) / snr.clamp_min(1e-8)
            loss = (mse * w).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
        # CRITICAL: pass step + step_offset so warm-started EMA keeps high decay (0.9995)!
        ema.update(unet, step + step_offset)

        running_loss += float(loss.item())
        loss_cnt += 1
        if step % 2000 == 0 or step == 100:
            torch.cuda.synchronize()
            train_wall += time.perf_counter() - t_seg
            t_seg = time.perf_counter()
            it_s = step / max(train_wall, 1e-6)
            pk = torch.cuda.max_memory_allocated() / 1e9
            if not history["eval_log"]:
                pure_vram = max(pure_vram, pk)
            history["loss_log"].append({
                "global_step": step + step_offset,
                "loss": round(running_loss / loss_cnt, 5),
                "wall_sec": round(train_wall, 1),
                "it_s": round(it_s, 2),
                "vram_gb": round(pk, 2),
            })
            log(f"[{run_name}] global_step={step+step_offset:6d} ({step}/{args.total_steps}) | "
                f"loss={running_loss/loss_cnt:.4f} | it/s={it_s:.2f} | wall={train_wall/60:.1f}m | vram={pk:.2f} GB")
            running_loss, loss_cnt = 0.0, 0

        if step in eval_steps and step < args.total_steps:
            torch.cuda.synchronize()
            train_wall += time.perf_counter() - t_seg
            if not history["eval_log"]:
                pure_vram = max(pure_vram, torch.cuda.max_memory_allocated() / 1e9)
            run_unified_eval(step)
            unet.train()
            t_seg = time.perf_counter()

    torch.cuda.synchronize()
    train_wall += time.perf_counter() - t_seg
    if pure_vram == 0.0:
        pure_vram = torch.cuda.max_memory_allocated() / 1e9

    # Final DDIM-50 eval (always runs even if soft-deadline truncated early!)
    run_unified_eval(step)
    del unet, optimizer, train_latents
    if train_latents_flip is not None:
        del train_latents_flip
    torch.cuda.empty_cache()

    # Final DPM-Solver++ {10, 20, 50, 100} benchmark on best FP32 EMA (and FT-GAN+ drop-in for scaling180k!)
    ck_best = torch.load(ckpt_out, map_location="cpu", weights_only=True)
    ema_best = build_unet("ldm4").to(device)
    ema_best.load_state_dict(ck_best["ema_state_dict"])
    ema_best.eval()

    stage1.to(device)
    inception.to(device)
    stage1_ft = None
    ft_name = None
    if not is_kl:
        ft_c1 = args.out_dir / "ov_job2_decoder_ablation" / "vqf4_decoder_ftgan_plus_best.pt"
        ft_c2 = args.out_dir / "decoder_finetune_gan" / "vqf4_decoder_ft_gan_best.pt"
        ft_ckpt = ft_c1 if ft_c1.is_file() else (ft_c2 if ft_c2.is_file() else None)
        if ft_ckpt is not None:
            stage1_ft = load_stage1(stage1_ckpt, device=device)
            stage1_ft.load_finetuned_decoder(ft_ckpt)
            ft_name = ft_ckpt.name

    dpm_curves = []
    for st in [10, 20, 50, 100]:
        lats, tput = generate_latents_uncond(ema_best, "dpmsolver++", st, 3000, (3, 32, 32), 64, device, seed=42, clip_sample=False)
        imgs_o = decode_latents_list(lats, stage1, scale_factor, device)
        mo = full_dist_metrics(real_feats, extract_inception_feats(imgs_o, inception, device), device)
        row = {"steps": st, "throughput_img_s": round(tput, 2), "official_dec": mo}
        if st == 20:
            save_image_grid(torch.cat(imgs_o, 0)[:16], sample_dir / "final_dpm20_official_grid16.png", nrow=4)
        if stage1_ft is not None:
            imgs_f = decode_latents_list(lats, stage1_ft, scale_factor, device)
            mf = full_dist_metrics(real_feats, extract_inception_feats(imgs_f, inception, device), device)
            row["ftgan_dec"] = mf
            row["fid_delta"] = round(mf["fid_3k"] - mo["fid_3k"], 4)
            if st in (20, 50):
                save_image_grid(torch.cat(imgs_f, 0)[:16], sample_dir / f"final_dpm{st}_ftgan_grid16.png", nrow=4)
            log(f"[{run_name} DPM++ {st:3d}s] Orig={mo['fid_3k']:.3f} -> FT-GAN({ft_name})={mf['fid_3k']:.3f} "
                f"(delta={mf['fid_3k']-mo['fid_3k']:+.3f}) | P={mf['precision']:.3f} R={mf['recall']:.3f}")
        else:
            log(f"[{run_name} DPM++ {st:3d}s] FID@3k={mo['fid_3k']:.3f} KID={mo['kid_x1e3_mean']:.3f} "
                f"P={mo['precision']:.3f} R={mo['recall']:.3f}")
        dpm_curves.append(row)

    history["final_global_step"] = step + step_offset
    history["final_train_wall_sec"] = round(train_wall, 1)
    history["avg_steps_per_sec"] = round(step / max(train_wall, 1e-6), 3)
    history["pure_train_vram_gb"] = round(pure_vram, 3)
    history["best_ddim50_fid_3k"] = round(best_fid, 4)
    history["ft_decoder_used"] = ft_name
    history["dpm_curves"] = dpm_curves

    (res_dir / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"TASK_{args.task.upper()}_DONE -> {res_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
