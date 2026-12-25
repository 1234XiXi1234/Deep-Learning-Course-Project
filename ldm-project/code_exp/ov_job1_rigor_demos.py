#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Overnight Job 1 (Pure Inference, ~30 min):
  Part A: Statistical Rigor Audit — 3-seed FID@3k, Unbiased KID x1e3, Precision & Recall (k=3),
          and 60k FID@1k across Pixel-DDPM, LDM-8, LDM-4 Vanilla, LDM-4 + Min-SNR-5.
  Part B: Apples-to-Apples LDM-8 DPM-Solver++ {10, 20, 50, 100}.
  Part C: FT-GAN Decoder Drop-in across key sampler curve points (DPM++ 10/20/50/100, DDIM 50)
          + T2I paired Official vs FT-GAN check across CFG scales.
  Part D: Visual Demo 1 — Zero-Shot SDEdit Text-Guided Real Face Editing (4 faces x 5 edits + t0 dial).
  Part E: Visual Demo 2 — Pixel Linear Blend vs Latent ODE SLERP Face Morphing (8-frame strips).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler, DDIMScheduler, DPMSolverMultistepScheduler
from transformers import CLIPModel, CLIPTokenizer

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import build_unet  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
from train_diffusion import (  # noqa: E402
    log,
    save_image_grid,
    get_or_cache_val_inception_feats,
    load_images_from_dir_or_zip,
)
from train_t2i import (  # noqa: E402
    build_cond_unet,
    encode_captions_clip,
    compute_clip_score,
    sample_t2i_dpm,
    sanitize_caption,
)
import eval_metrics  # noqa: E402


@torch.inference_mode()
def extract_inception_feats(imgs_m11_list: list[torch.Tensor], inception, device: torch.device, batch_size: int = 64) -> np.ndarray:
    mean = torch.tensor(eval_metrics.INCEPTION_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(eval_metrics.INCEPTION_STD, device=device).view(1, 3, 1, 1)
    all_imgs = torch.cat(imgs_m11_list, dim=0)
    feats = []
    for s in range(0, len(all_imgs), batch_size):
        x = ((all_imgs[s:s + batch_size].to(device).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round() / 255.0
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        feats.append(inception(x).float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def compute_unbiased_kid(real_feats: np.ndarray, fake_feats: np.ndarray, n_subsets: int = 100, subset_size: int = 500, seed: int = 42) -> tuple[float, float]:
    """Unbiased polynomial-kernel KID (degree=3, Bińkowski et al. ICLR 2018), returned in x1e3 units."""
    rng = np.random.default_rng(seed)
    d = float(real_feats.shape[1])
    m = min(subset_size, len(real_feats), len(fake_feats))
    vals = []
    for _ in range(n_subsets):
        r = real_feats[rng.choice(len(real_feats), m, replace=False)]
        f = fake_feats[rng.choice(len(fake_feats), m, replace=False)]
        k_rr = (r @ r.T / d + 1.0) ** 3
        k_ff = (f @ f.T / d + 1.0) ** 3
        k_rf = (r @ f.T / d + 1.0) ** 3
        np.fill_diagonal(k_rr, 0.0)
        np.fill_diagonal(k_ff, 0.0)
        mmd2 = (k_rr.sum() + k_ff.sum()) / (m * (m - 1)) - 2.0 * k_rf.mean()
        vals.append(float(mmd2) * 1000.0)
    return float(np.mean(vals)), float(np.std(vals))


@torch.inference_mode()
def compute_precision_recall(real_feats: np.ndarray, fake_feats: np.ndarray, k: int = 3, device: torch.device = torch.device("cuda")) -> tuple[float, float]:
    """Improved Precision & Recall (Kynkäänniemi et al. NeurIPS 2019) in InceptionV3 feature space."""
    r = torch.from_numpy(real_feats).to(device=device, dtype=torch.float32)
    f = torch.from_numpy(fake_feats).to(device=device, dtype=torch.float32)

    d_rr = torch.cdist(r, r)
    r_rad = torch.topk(d_rr, k=k + 1, largest=False, dim=1).values[:, -1]  # [Nr]
    d_ff = torch.cdist(f, f)
    f_rad = torch.topk(d_ff, k=k + 1, largest=False, dim=1).values[:, -1]  # [Nf]

    d_fr = torch.cdist(f, r)  # [Nf, Nr]
    precision = float((d_fr <= r_rad.unsqueeze(0)).any(dim=1).float().mean().item())
    recall = float((d_fr.T <= f_rad.unsqueeze(0)).any(dim=1).float().mean().item())
    return precision, recall


def full_dist_metrics(real_feats: np.ndarray, fake_feats: np.ndarray, device: torch.device) -> dict:
    fid_full = eval_metrics._fid_from_features(real_feats, fake_feats)
    fid_1k = eval_metrics._fid_from_features(real_feats, fake_feats[:1000]) if len(fake_feats) >= 1000 else fid_full
    kid_mean, kid_std = compute_unbiased_kid(real_feats, fake_feats)
    prec, rec = compute_precision_recall(real_feats, fake_feats, k=3, device=device)
    return {
        "fid_3k": round(fid_full, 4),
        "fid_1k": round(fid_1k, 4),
        "kid_x1e3_mean": round(kid_mean, 4),
        "kid_x1e3_std": round(kid_std, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
    }


def make_sched(name: str, clip_sample: bool = False):
    base = DDPMScheduler(
        num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
        beta_schedule="linear", prediction_type="epsilon", clip_sample=clip_sample,
    )
    if name == "ddim":
        return DDIMScheduler.from_config(base.config)
    elif name == "dpmsolver++":
        return DPMSolverMultistepScheduler.from_config(base.config, algorithm_type="dpmsolver++", solver_order=2)
    else:
        return base


@torch.inference_mode()
def generate_latents_uncond(unet, sampler_name: str, steps: int, n_samples: int, shape: tuple[int, int, int],
                            batch_size: int, device: torch.device, seed: int, clip_sample: bool = False) -> tuple[list[torch.Tensor], float]:
    unet.eval()
    sched = make_sched(sampler_name, clip_sample=clip_sample)
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    done = 0
    while done < n_samples:
        bs = min(batch_size, n_samples - done)
        sched.set_timesteps(steps, device=device)
        x = torch.randn((bs, *shape), generator=gen, device=device, dtype=torch.float32)
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet(x, t).sample
            x = sched.step(eps.float(), t, x).prev_sample
        out.append(x.cpu())
        done += bs
    torch.cuda.synchronize()
    return out, n_samples / max(time.perf_counter() - t0, 1e-6)


@torch.inference_mode()
def decode_latents_list(latents_list: list[torch.Tensor], vq, scale_factor: float, device: torch.device) -> list[torch.Tensor]:
    imgs = []
    for z in latents_list:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            im = vq.decode_scaled(z.to(device), scale_factor).float().clamp(-1.0, 1.0)
        imgs.append(im.cpu())
    return imgs


def slerp(z0: torch.Tensor, z1: torch.Tensor, alpha: float) -> torch.Tensor:
    z0_f = z0.flatten()
    z1_f = z1.flatten()
    dot = torch.clamp(torch.dot(z0_f, z1_f) / (z0_f.norm() * z1_f.norm() + 1e-8), -0.9995, 0.9995)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    if so.abs() < 1e-5:
        return (1.0 - alpha) * z0 + alpha * z1
    return (torch.sin((1.0 - alpha) * omega) / so) * z0 + (torch.sin(alpha * omega) / so) * z1


@torch.inference_mode()
def run_sdedit_demo(
    t2i_unet, vq_ft, scale_factor: float, val_imgs_u8: torch.Tensor,
    tokenizer, clip_model, null_emb: torch.Tensor, device: torch.device, out_dir: Path,
) -> dict:
    """Zero-Shot SDEdit Text-Guided Real Face Editing (no editing training!)."""
    base_ddpm = DDPMScheduler(
        num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
        beta_schedule="linear", prediction_type="epsilon", clip_sample=False,
    )
    sched = DPMSolverMultistepScheduler.from_config(base_ddpm.config, algorithm_type="dpmsolver++", solver_order=2)
    alphas_cumprod = base_ddpm.alphas_cumprod.to(device)

    # Pick 6 diverse, clean real val faces (save indices 0..11 preview too, use 4 best diverse indices)
    face_indices = [0, 3, 5, 10]
    real_m11 = val_imgs_u8[face_indices].float().div(127.5).sub(1.0).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z0_real = vq_ft.encode_pre_quant(real_m11).float() * scale_factor  # [4, 3, 32, 32]

    edit_prompts = [
        "A person wearing dark black sunglasses in a portrait.",
        "A person with bright blonde hair smiling in a portrait.",
        "A person with a thick beard and glasses in a portrait.",
        "A person wearing a black hat smiling in a portrait.",
    ]
    cond_emb, _ = encode_captions_clip(edit_prompts, tokenizer, clip_model, device)
    uncond_dev = null_emb.to(device=device, dtype=torch.bfloat16)

    def sdedit_batch(z0: torch.Tensor, c_emb: torch.Tensor, strength: float, cfg_scale: float = 5.0,
                     total_steps: int = 30, seed: int = 42) -> torch.Tensor:
        bs = len(z0)
        sched.set_timesteps(total_steps, device=device)
        start_idx = max(0, min(total_steps - 2, int(round((1.0 - strength) * total_steps))))
        t_start = sched.timesteps[start_idx]
        gen = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(z0.shape, generator=gen, device=device, dtype=torch.float32)
        ab = alphas_cumprod[t_start].float()
        x = torch.sqrt(ab) * z0 + torch.sqrt(1.0 - ab) * noise

        both_cond = torch.cat([uncond_dev.expand(bs, -1, -1), c_emb.to(device=device, dtype=torch.bfloat16)], dim=0)
        for t in sched.timesteps[start_idx:]:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps_both = t2i_unet(torch.cat([x, x], dim=0), t, encoder_hidden_states=both_cond).sample
                eps_u, eps_c = eps_both.chunk(2, dim=0)
                eps = eps_u.float() + cfg_scale * (eps_c.float() - eps_u.float())
            x = sched.step(eps, t, x).prev_sample
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return vq_ft.decode_scaled(x, scale_factor).float().clamp(-1.0, 1.0).cpu()

    # Hero 4x5 Matrix: [Real Photo | +Sunglasses | +Blonde+Smile | +Beard+Glasses | +Black Hat]
    cols = [real_m11.cpu()]
    for e_i in range(len(edit_prompts)):
        c_rep = cond_emb[e_i:e_i + 1].expand(len(z0_real), -1, -1)
        cols.append(sdedit_batch(z0_real, c_rep, strength=0.58, cfg_scale=5.5, total_steps=30, seed=77 + e_i))

    tiles = []
    for r_i in range(len(z0_real)):
        for c_i in range(len(cols)):
            tiles.append(cols[c_i][r_i])
    save_image_grid(torch.stack(tiles, 0), out_dir / "demo_sdedit_matrix_4x5.png", nrow=len(cols))

    # Strength Dial Strip (2 faces x [Real, 0.25, 0.40, 0.55, 0.70, 0.85] for "+ sunglasses" & "+ blonde hair")
    strengths = [0.25, 0.40, 0.55, 0.70, 0.85]
    dial_tiles = []
    dial_pairs = [(0, 0), (1, 1)]  # (face_idx, prompt_idx)
    for fi, pi in dial_pairs:
        dial_tiles.append(real_m11[fi].cpu())
        z_one = z0_real[fi:fi + 1]
        c_one = cond_emb[pi:pi + 1]
        for st in strengths:
            dial_tiles.append(sdedit_batch(z_one, c_one, strength=st, cfg_scale=5.5, total_steps=30, seed=123)[0])
    save_image_grid(torch.stack(dial_tiles, 0), out_dir / "demo_sdedit_strength_dial.png", nrow=1 + len(strengths))
    log("[Job1] Saved Zero-Shot SDEdit 4x5 matrix & strength dial!")
    return {"face_indices": face_indices, "edit_prompts": edit_prompts, "strengths": strengths}


@torch.inference_mode()
def run_slerp_morph_demo(unet4, vq_ft, scale_factor: float, device: torch.device, out_dir: Path) -> None:
    """Pixel Linear Blend vs Latent ODE SLERP Face Morphing (3 pairs x 8 frames)."""
    sched = make_sched("dpmsolver++", clip_sample=False)
    gen = torch.Generator(device=device).manual_seed(2026)
    endpoints = torch.randn((6, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)

    alphas = np.linspace(0.0, 1.0, 8)
    all_rows = []
    for pair_i in range(3):
        zA, zB = endpoints[2 * pair_i], endpoints[2 * pair_i + 1]
        z_interp = torch.stack([slerp(zA, zB, float(a)) for a in alphas], dim=0)  # [8, 3, 32, 32]
        sched.set_timesteps(25, device=device)
        x = z_interp.clone()
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet4(x, t).sample
            x = sched.step(eps.float(), t, x).prev_sample
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ode_imgs = vq_ft.decode_scaled(x, scale_factor).float().clamp(-1.0, 1.0).cpu()
        # Pixel linear alpha-blend between decoded endpoints (pair 0 only for clean top/bottom contrast)
        if pair_i == 0:
            pix_imgs = torch.stack([(1.0 - float(a)) * ode_imgs[0] + float(a) * ode_imgs[-1] for a in alphas], dim=0)
            save_image_grid(torch.cat([pix_imgs, ode_imgs], dim=0), out_dir / "demo_pixel_vs_slerp_2x8.png", nrow=8)
        all_rows.append(ode_imgs)
    save_image_grid(torch.cat(all_rows, dim=0), out_dir / "demo_slerp_3pairs_3x8.png", nrow=8)
    log("[Job1] Saved Pixel-Blend vs Latent-ODE SLERP morphing strips!")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--clip-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--n-samples", type=int, default=3000)
    args = p.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    res_dir = args.out_dir / "ov_job1_rigor_demos"
    res_dir.mkdir(parents=True, exist_ok=True)
    results = {"n_samples": args.n_samples, "multi_seed_audit": {}, "ldm8_dpmsolver": [], "ftgan_sampler_shift": [], "t2i_decoder_paired": []}

    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt", args.data_dir,
        args.out_dir / "val_inception_feats.npy", args.torch_home, device,
    )
    meta4 = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
    meta8 = json.loads((args.data_dir / "latent_meta_vqf8.json").read_text(encoding="utf-8"))
    sf4, sf8 = float(meta4["scale_factor"]), float(meta8["scale_factor"])

    vq4_orig = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)
    vq4_ft = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)
    ft_ckpt = args.out_dir / "decoder_finetune_gan" / "vqf4_decoder_ft_gan_best.pt"
    if ft_ckpt.is_file():
        vq4_ft.load_finetuned_decoder(ft_ckpt)
        log(f"[Job1] Loaded FT-GAN decoder: {ft_ckpt}")

    # --- PART A: 3-Seed Statistical Rigor Audit (DDIM-50, FID@3k + KID + Prec/Rec + 60k FID@1k) ---
    seeds = [42, 123, 819]
    audit_specs = [
        ("ldm4_vqf4_base", "ldm4", (3, 32, 32), sf4, vq4_orig, False),
        ("ldm4_vqf4_minsnr5", "ldm4", (3, 32, 32), sf4, vq4_orig, False),
        ("ldm8_vqf8_base", "ldm8", (4, 16, 16), sf8, None, False),
        ("pixel_ddpm_base", "pixel", (3, 128, 128), 1.0, None, True),
    ]
    vq8 = None
    for run_name, arch, shape, sf, stage1_dec, clip_s in audit_specs:
        ck_path = args.out_dir / run_name / "checkpoints" / "best_ema.pt"
        if not ck_path.is_file():
            continue
        if arch == "ldm8":
            if vq8 is None:
                vq8 = load_stage1(args.weights_dir / "vq-f8" / "model.ckpt", device=device)
            stage1_dec = vq8
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        unet = build_unet(arch).to(device)
        unet.load_state_dict(ck["ema_state_dict"])
        unet.eval()

        per_seed = []
        for sd in seeds:
            bs_eval = 32 if arch == "pixel" else 64
            lats, tput = generate_latents_uncond(unet, "ddim", 50, args.n_samples, shape, bs_eval, device, sd, clip_sample=clip_s)
            imgs = decode_latents_list(lats, stage1_dec, sf, device) if stage1_dec is not None else [x.clamp(-1.0, 1.0) for x in lats]
            feats = extract_inception_feats(imgs, inception, device)
            m = full_dist_metrics(real_feats, feats, device)
            m["seed"] = sd
            m["throughput_img_s"] = round(tput, 3)
            per_seed.append(m)
            log(f"[Audit] {run_name} seed={sd} | FID@3k={m['fid_3k']:.3f} FID@1k={m['fid_1k']:.3f} | "
                f"KID={m['kid_x1e3_mean']:.3f} | P={m['precision']:.3f} R={m['recall']:.3f}")

        fids = [r["fid_3k"] for r in per_seed]
        kids = [r["kid_x1e3_mean"] for r in per_seed]
        precs = [r["precision"] for r in per_seed]
        recs = [r["recall"] for r in per_seed]
        results["multi_seed_audit"][run_name] = {
            "per_seed": per_seed,
            "fid_3k_mean": round(float(np.mean(fids)), 4),
            "fid_3k_std": round(float(np.std(fids)), 4),
            "kid_x1e3_mean": round(float(np.mean(kids)), 4),
            "precision_mean": round(float(np.mean(precs)), 4),
            "recall_mean": round(float(np.mean(recs)), 4),
        }

        # --- PART B: Apples-to-Apples LDM-8 DPM-Solver++ ---
        if arch == "ldm8":
            for st in [10, 20, 50, 100]:
                lats8, tput8 = generate_latents_uncond(unet, "dpmsolver++", st, args.n_samples, shape, 64, device, 42, clip_sample=False)
                imgs8 = decode_latents_list(lats8, vq8, sf8, device)
                f8 = extract_inception_feats(imgs8, inception, device)
                m8 = full_dist_metrics(real_feats, f8, device)
                m8["steps"] = st
                m8["throughput_img_s"] = round(tput8, 3)
                results["ldm8_dpmsolver"].append(m8)
                log(f"[LDM-8 DPM++] steps={st:3d} | FID@3k={m8['fid_3k']:.3f} KID={m8['kid_x1e3_mean']:.3f} "
                    f"P={m8['precision']:.3f} R={m8['recall']:.3f} | tput={tput8:.2f}")

        # --- PART C & E: FT-GAN Pareto Shift & SLERP Morph on LDM-4 + Min-SNR-5 ---
        if run_name == "ldm4_vqf4_minsnr5":
            for sname, st in [("dpmsolver++", 10), ("dpmsolver++", 20), ("dpmsolver++", 50), ("dpmsolver++", 100), ("ddim", 50)]:
                lats4, tput4 = generate_latents_uncond(unet, sname, st, args.n_samples, shape, 64, device, 42, clip_sample=False)
                imgs_o = decode_latents_list(lats4, vq4_orig, sf4, device)
                imgs_f = decode_latents_list(lats4, vq4_ft, sf4, device)
                mo = full_dist_metrics(real_feats, extract_inception_feats(imgs_o, inception, device), device)
                mf = full_dist_metrics(real_feats, extract_inception_feats(imgs_f, inception, device), device)
                results["ftgan_sampler_shift"].append({
                    "sampler": sname,
                    "steps": st,
                    "throughput_img_s": round(tput4, 3),
                    "orig_decoder": mo,
                    "ftgan_decoder": mf,
                    "fid_delta": round(mf["fid_3k"] - mo["fid_3k"], 4),
                })
                log(f"[FT-GAN Shift] {sname:11s} {st:3d}s | Orig={mo['fid_3k']:.3f} -> FT-GAN={mf['fid_3k']:.3f} "
                    f"(delta={mf['fid_3k']-mo['fid_3k']:+.3f}) | P={mf['precision']:.3f} R={mf['recall']:.3f}")
            run_slerp_morph_demo(unet, vq4_ft, sf4, device, res_dir)

        del unet
        torch.cuda.empty_cache()

    if vq8 is not None:
        del vq8
        torch.cuda.empty_cache()

    # --- PART C2 & D: T2I Paired Decoder Check + Zero-Shot SDEdit Real Face Editing ---
    t2i_ckpt = args.out_dir / "ldm4_t2i_clip" / "checkpoints" / "final_ema.pt"
    if not t2i_ckpt.is_file():
        t2i_ckpt = args.out_dir / "ldm4_t2i_clip" / "checkpoints" / "best_ema.pt"
    if t2i_ckpt.is_file():
        log(f"[Job1] Loading T2I checkpoint for paired decoder check & SDEdit: {t2i_ckpt}")
        ck_t = torch.load(t2i_ckpt, map_location="cpu", weights_only=True)
        t2i_unet = build_cond_unet(512).to(device)
        t2i_unet.load_state_dict(ck_t["ema_state_dict"])
        t2i_unet.eval()

        tokenizer = CLIPTokenizer.from_pretrained(str(args.clip_dir), local_files_only=True)
        clip_model = CLIPModel.from_pretrained(str(args.clip_dir), local_files_only=True).eval().to(device)
        val_names = [l.strip() for l in (args.data_dir / "val_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        cap_map = json.loads((args.data_dir / "celebahq_captions_30k.json").read_text(encoding="utf-8"))
        val_caps = [sanitize_caption(cap_map[n]) for n in val_names]
        val_emb, val_pooled = encode_captions_clip(val_caps, tokenizer, clip_model, device)
        null_emb, _ = encode_captions_clip([""], tokenizer, clip_model, device)

        # Paired Official vs FT-GAN check on T2I at CFG s = 2.0, 3.0, 5.0
        for s_cfg in [2.0, 3.0, 5.0]:
            imgs_ft, _ = sample_t2i_dpm(t2i_unet, vq4_ft, sf4, val_emb[:args.n_samples], null_emb, s_cfg, 25, 64, device, seed=42)
            imgs_or, _ = sample_t2i_dpm(t2i_unet, vq4_orig, sf4, val_emb[:args.n_samples], null_emb, s_cfg, 25, 64, device, seed=42)
            mf = full_dist_metrics(real_feats, extract_inception_feats(imgs_ft, inception, device), device)
            mo = full_dist_metrics(real_feats, extract_inception_feats(imgs_or, inception, device), device)
            cs_f = compute_clip_score(imgs_ft, val_pooled[:args.n_samples], clip_model, device)
            cs_o = compute_clip_score(imgs_or, val_pooled[:args.n_samples], clip_model, device)
            results["t2i_decoder_paired"].append({
                "cfg_scale": s_cfg,
                "orig_decoder": {**mo, "clip_score": round(cs_o, 4)},
                "ftgan_decoder": {**mf, "clip_score": round(cs_f, 4)},
                "fid_delta": round(mf["fid_3k"] - mo["fid_3k"], 4),
                "clip_delta": round(cs_f - cs_o, 4),
            })
            log(f"[T2I Paired] CFG s={s_cfg:.1f} | Orig FID={mo['fid_3k']:.3f} CLIP={cs_o:.3f} -> "
                f"FT-GAN FID={mf['fid_3k']:.3f} CLIP={cs_f:.3f} (dFID={mf['fid_3k']-mo['fid_3k']:+.3f})")

        # Zero-Shot SDEdit Real Face Editing
        val_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "val_split.txt", args.data_dir)
        results["sdedit_demo"] = run_sdedit_demo(
            t2i_unet, vq4_ft, sf4, val_imgs_u8, tokenizer, clip_model, null_emb, device, res_dir
        )
        del t2i_unet, clip_model, val_imgs_u8
        torch.cuda.empty_cache()
    else:
        log("[Job1] WARN: T2I checkpoint not found; skipping T2I paired check & SDEdit.")

    (res_dir / "rigor_demos_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"JOB1_RIGOR_DEMOS_DONE -> {res_dir / 'rigor_demos_metrics.json'}")


if __name__ == "__main__":
    main()
