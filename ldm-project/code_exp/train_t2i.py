#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sec. 4.3.1 Text-to-Image Latent Diffusion Model (Text-to-Face LDM-4):
  - Stage 1: Frozen vq-f4 pre-cached latents (3x32x32) + PatchGAN-finetuned Decoder
  - Text Encoder tau_theta(y): Frozen CLIP ViT-B/32 Text Encoder (512-d, strictly offline)
  - Denoiser: UNet2DConditionModel with real Cross-Attention (Q=latent, K/V=text tokens) at 16x16 & 8x8
  - Training: Min-SNR-5 loss weighting + 10% unconditional dropout for Classifier-Free Guidance (CFG)
  - Evaluation:
      (1) Val 3,000-caption CFG sweep (s = 1.0, 2.0, 3.0, 5.0, 7.5): FID@3k + CLIP Score
      (2) 8 custom prompts x 4 seeds showcase grid
      (3) 4 prompts x 5 CFG scales fixed-seed ablation grid
      (4) Cross-Attention (Q, K, V) 16x16 spatial heatmap extraction per English word!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from diffusers import UNet2DConditionModel, DDPMScheduler, DPMSolverMultistepScheduler
from transformers import CLIPModel, CLIPTokenizer

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import count_params, EMAHelper  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
from train_diffusion import (  # noqa: E402
    log,
    save_image_grid,
    get_or_cache_val_inception_feats,
    compute_fid_from_tensors,
    load_images_from_dir_or_zip,
)

CLIP_IMG_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_IMG_STD = (0.26862954, 0.26130258, 0.27577711)


def build_cond_unet(cross_attention_dim: int = 512) -> UNet2DConditionModel:
    return UNet2DConditionModel(
        sample_size=32,
        in_channels=3,
        out_channels=3,
        layers_per_block=2,
        block_out_channels=(128, 256, 384, 384),
        down_block_types=(
            "DownBlock2D",           # 32 -> 16
            "CrossAttnDownBlock2D",  # 16 -> 8 (SelfAttn + CrossAttn Q/K/V)
            "CrossAttnDownBlock2D",  # 8 -> 4  (SelfAttn + CrossAttn Q/K/V)
            "DownBlock2D",           # 4
        ),
        up_block_types=(
            "UpBlock2D",             # 4 -> 8
            "CrossAttnUpBlock2D",    # 8 -> 16 (SelfAttn + CrossAttn Q/K/V)
            "CrossAttnUpBlock2D",    # 16 -> 32 (SelfAttn + CrossAttn Q/K/V)
            "UpBlock2D",             # 32
        ),
        cross_attention_dim=cross_attention_dim,
        attention_head_dim=64,
    )


def sanitize_caption(text: str) -> str:
    if not isinstance(text, str):
        return ""
    ascii_chars = sum(1 for c in text if 32 <= ord(c) < 127)
    if ascii_chars < 10:
        return ""
    return " ".join(text.strip().split())


@torch.inference_mode()
def encode_captions_clip(
    captions: list[str],
    tokenizer: CLIPTokenizer,
    clip_model: CLIPModel,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (seq_hidden_bf16 [N, 77, 512] on CPU, pooled_norm_fp32 [N, 512] on CPU)."""
    seq_list, pool_list = [], []
    for s in range(0, len(captions), batch_size):
        batch_txt = captions[s:s + batch_size]
        tok = tokenizer(
            batch_txt,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(device)
        attn_mask = tok["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            text_out = clip_model.text_model(input_ids=input_ids, attention_mask=attn_mask)
            seq_h = text_out.last_hidden_state  # [B, 77, 512]
            pooled = clip_model.text_projection(text_out.pooler_output)  # [B, 512]
        pooled = F.normalize(pooled.float(), dim=-1)
        seq_list.append(seq_h.to(torch.bfloat16).cpu())
        pool_list.append(pooled.cpu())
    return torch.cat(seq_list, dim=0), torch.cat(pool_list, dim=0)


@torch.inference_mode()
def compute_clip_score(
    imgs_m11_list: list[torch.Tensor],
    text_pooled_norm: torch.Tensor,
    clip_model: CLIPModel,
    device: torch.device,
    batch_size: int = 128,
) -> float:
    """Compute average CLIP cosine similarity * 100 between generated [-1,1] images and text embeddings."""
    mean = torch.tensor(CLIP_IMG_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_IMG_STD, device=device).view(1, 3, 1, 1)
    all_imgs = torch.cat(imgs_m11_list, dim=0)
    n = len(all_imgs)
    txt_norm = text_pooled_norm[:n].to(device)
    sims = []
    for s in range(0, n, batch_size):
        x = ((all_imgs[s:s + batch_size].to(device).float().clamp(-1.0, 1.0) + 1.0) * 127.5).round() / 255.0
        x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x = (x - mean) / std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            img_feat = clip_model.get_image_features(pixel_values=x)
        img_feat = F.normalize(img_feat.float(), dim=-1)
        sims.append((img_feat * txt_norm[s:s + len(x)]).sum(dim=-1))
    return float(torch.cat(sims, dim=0).mean().item() * 100.0)


@torch.inference_mode()
def sample_t2i_dpm(
    unet: UNet2DConditionModel,
    stage1,
    scale_factor: float,
    cond_embeds: torch.Tensor,
    null_embed: torch.Tensor,
    cfg_scale: float,
    steps: int,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
    fixed_noise: torch.Tensor | None = None,
) -> tuple[list[torch.Tensor], float]:
    """Sample images conditioned on text embeddings using DPM-Solver++ (2nd order) + CFG."""
    unet.eval()
    base_ddpm = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        beta_schedule="linear",
        prediction_type="epsilon",
        clip_sample=False,
    )
    sched = DPMSolverMultistepScheduler.from_config(
        base_ddpm.config, algorithm_type="dpmsolver++", solver_order=2
    )
    gen = torch.Generator(device=device).manual_seed(seed)
    n_total = len(cond_embeds)
    null_dev = null_embed.to(device=device, dtype=torch.bfloat16)

    imgs_out = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(0, n_total, batch_size):
        e = min(s + batch_size, n_total)
        bs = e - s
        sched.set_timesteps(steps, device=device)
        if fixed_noise is not None:
            x = fixed_noise[s:e].to(device=device, dtype=torch.float32).clone()
        else:
            x = torch.randn((bs, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)

        cond_b = cond_embeds[s:e].to(device=device, dtype=torch.bfloat16)
        if abs(cfg_scale - 1.0) > 1e-6:
            uncond_b = null_dev.expand(bs, -1, -1)
            both_cond = torch.cat([uncond_b, cond_b], dim=0)

        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if abs(cfg_scale - 1.0) > 1e-6:
                    x_in = torch.cat([x, x], dim=0)
                    eps_both = unet(x_in, t, encoder_hidden_states=both_cond).sample
                    eps_u, eps_c = eps_both.chunk(2, dim=0)
                    eps = eps_u.float() + cfg_scale * (eps_c.float() - eps_u.float())
                else:
                    eps = unet(x, t, encoder_hidden_states=cond_b).sample.float()
            x = sched.step(eps, t, x).prev_sample

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            img = stage1.decode_scaled(x, scale_factor).float().clamp(-1.0, 1.0)
        imgs_out.append(img.cpu())

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return imgs_out, n_total / max(elapsed, 1e-6)


class CrossAttnMapRecorder:
    """Custom Attention processor ONLY used during 4-face Q/K/V heatmap visualization."""

    def __init__(self, collector: list[torch.Tensor], record_flag: list[bool]):
        self.collector = collector
        self.record_flag = record_flag

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        temb: torch.Tensor | None = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)

        batch_size, seq_len, _ = hidden_states.shape
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)
        is_cross = encoder_hidden_states is not None
        enc = encoder_hidden_states if is_cross else hidden_states
        if is_cross and attn.norm_cross:
            enc = attn.norm_encoder_hidden_states(enc)

        key = attn.to_k(enc)
        value = attn.to_v(enc)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        # Compute explicit softmax(Q K^T / sqrt(d)) in FP32
        probs = attn.get_attention_scores(query.float(), key.float(), attention_mask)
        if is_cross and self.record_flag[0] and seq_len == 256:  # 16x16 spatial cross-attn
            # Only keep the conditional half (second half under CFG batch=[uncond, cond])
            hm = probs.view(batch_size, attn.heads, 256, -1).mean(dim=1)  # [B, 256, 77]
            if batch_size % 2 == 0:
                hm = hm[batch_size // 2:]  # conditional half only!
            self.collector.append(hm.detach().cpu())

        out = torch.bmm(probs.to(value.dtype), value)
        out = attn.batch_to_head_dim(out)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)

        if input_ndim == 4:
            out = out.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


@torch.inference_mode()
def extract_cross_attention_heatmaps(
    unet: UNet2DConditionModel,
    stage1,
    scale_factor: float,
    prompts: list[str],
    tokenizer: CLIPTokenizer,
    clip_model: CLIPModel,
    null_embed: torch.Tensor,
    cfg_scale: float,
    steps: int,
    device: torch.device,
    out_dir: Path,
    seed: int = 2026,
) -> dict:
    """Generate faces for prompts while recording 16x16 Q/K/V cross-attention maps per token."""
    orig_procs = dict(unet.attn_processors)
    collector: list[torch.Tensor] = []
    record_flag = [False]

    new_procs = {}
    for k, v in orig_procs.items():
        if "attn2" in k:
            new_procs[k] = CrossAttnMapRecorder(collector, record_flag)
        else:
            new_procs[k] = v
    unet.set_attn_processor(new_procs)

    cond_emb, _ = encode_captions_clip(prompts, tokenizer, clip_model, device)
    tok = tokenizer(prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    token_lists = [tokenizer.convert_ids_to_tokens(ids.tolist()) for ids in tok["input_ids"]]

    base_ddpm = DDPMScheduler(
        num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
        beta_schedule="linear", prediction_type="epsilon", clip_sample=False,
    )
    sched = DPMSolverMultistepScheduler.from_config(
        base_ddpm.config, algorithm_type="dpmsolver++", solver_order=2
    )
    sched.set_timesteps(steps, device=device)

    n = len(prompts)
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((n, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)
    cond_dev = cond_emb.to(device=device, dtype=torch.bfloat16)
    uncond_dev = null_embed.to(device=device, dtype=torch.bfloat16).expand(n, -1, -1)
    both_cond = torch.cat([uncond_dev, cond_dev], dim=0)

    for step_idx, t in enumerate(sched.timesteps):
        # Record mid-denoising steps (where semantic layout & attributes align strongest)
        record_flag[0] = (4 <= step_idx <= 19)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            eps_both = unet(torch.cat([x, x], dim=0), t, encoder_hidden_states=both_cond).sample
            eps_u, eps_c = eps_both.chunk(2, dim=0)
            eps = eps_u.float() + cfg_scale * (eps_c.float() - eps_u.float())
        x = sched.step(eps, t, x).prev_sample

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        imgs = stage1.decode_scaled(x, scale_factor).float().clamp(-1.0, 1.0).cpu()

    # Restore native SDPA processors immediately
    unet.set_attn_processor(orig_procs)

    # Average all collected [n, 256, 77] attention maps -> [n, 16, 16, 77]
    avg_maps = torch.stack(collector, dim=0).mean(dim=0).view(n, 16, 16, 77).numpy()
    log(f"[CrossAttn] Collected {len(collector)} 16x16 Q/K/V maps -> averaged shape {avg_maps.shape}")

    save_image_grid(imgs, out_dir / "t2i_attn_faces_grid.png", nrow=n)
    for i in range(n):
        save_image_grid(imgs[i:i + 1], out_dir / f"t2i_attn_face{i}.png", nrow=1)

    # Save compact token maps (only non-padding tokens!) into JSON for zero-dependency local plotting
    payload = {"cfg_scale": cfg_scale, "steps": steps, "seed": seed, "samples": []}
    for i in range(n):
        toks = token_lists[i]
        # Find EOT index
        eot_idx = next((idx for idx, tk in enumerate(toks) if tk == "<|endoftext|>" and idx > 0), 25)
        keep_len = min(eot_idx + 1, 30)
        payload["samples"].append({
            "prompt": prompts[i],
            "image_file": f"t2i_attn_face{i}.png",
            "tokens": toks[:keep_len],
            "maps_16x16": np.round(avg_maps[i, :, :, :keep_len], 5).tolist(),
        })
    (out_dir / "t2i_cross_attn_maps.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--clip-dir", type=Path, required=True)
    p.add_argument("--ft-decoder-ckpt", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=60000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--min-snr-gamma", type=float, default=5.0)
    p.add_argument("--cfg-drop-prob", type=float, default=0.10)
    p.add_argument("--eval-steps", type=str, default="10000,20000,40000,60000")
    p.add_argument("--dpm-steps", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    run_dir = args.out_dir / "ldm4_t2i_clip"
    sample_dir = run_dir / "samples"
    ckpt_dir = run_dir / "checkpoints"
    sample_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load pre-cached vq-f4 latents + aligned 30k captions
    meta = json.loads((args.data_dir / "latent_meta_vqf4.json").read_text(encoding="utf-8"))
    scale_factor = float(meta["scale_factor"])
    train_latents = torch.load(args.data_dir / meta["latent_file"], map_location="cpu", weights_only=True).clone().float()

    train_names = [l.strip() for l in (args.data_dir / "train_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_names = [l.strip() for l in (args.data_dir / "val_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    cap_map = json.loads((args.data_dir / "celebahq_captions_30k.json").read_text(encoding="utf-8"))
    assert len(train_names) == len(train_latents), f"Mismatch: {len(train_names)} vs {len(train_latents)}"

    train_caps = [sanitize_caption(cap_map[n]) for n in train_names]
    val_caps = [sanitize_caption(cap_map[n]) for n in val_names]
    n_empty_tr = sum(1 for c in train_caps if not c)
    log(f"[T2I] Loaded {len(train_caps)} train captions ({n_empty_tr} sanitized->empty) & {len(val_caps)} val captions")

    # 2. Load offline CLIP-ViT-B/32 & pre-encode all captions into RAM
    t0_clip = time.time()
    tokenizer = CLIPTokenizer.from_pretrained(str(args.clip_dir), local_files_only=True)
    clip_model = CLIPModel.from_pretrained(str(args.clip_dir), local_files_only=True).eval().to(device)
    for p_c in clip_model.parameters():
        p_c.requires_grad_(False)
    train_cond_emb, _ = encode_captions_clip(train_caps, tokenizer, clip_model, device)
    val_cond_emb, val_text_pooled = encode_captions_clip(val_caps, tokenizer, clip_model, device)
    null_emb, _ = encode_captions_clip([""], tokenizer, clip_model, device)
    log(f"[T2I] Pre-encoded 30k CLIP text embeddings in {time.time() - t0_clip:.1f}s | "
        f"train_emb={tuple(train_cond_emb.shape)} ({train_cond_emb.nbytes / 1e9:.2f} GB RAM)")

    # Compute Real Val Ground-Truth CLIP Score (upper bound reference!)
    val_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "val_split.txt", args.data_dir)
    val_real_m11 = [val_imgs_u8[s:s + 256].float().div(127.5).sub(1.0) for s in range(0, len(val_imgs_u8), 256)]
    real_val_clip_score = compute_clip_score(val_real_m11, val_text_pooled, clip_model, device)
    del val_imgs_u8, val_real_m11
    log(f"[T2I] Real Val Ground-Truth CLIP Score (3,000 real faces): {real_val_clip_score:.3f}")

    # Load Stage 1 vq-f4 (+ PatchGAN-finetuned decoder if provided!)
    vq = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)
    decoder_tag = "official_vqf4"
    if args.ft_decoder_ckpt is not None and args.ft_decoder_ckpt.is_file():
        vq.load_finetuned_decoder(args.ft_decoder_ckpt)
        decoder_tag = "ft_gan_vqf4"
        log(f"[T2I] Loaded PatchGAN-finetuned vq-f4 decoder: {args.ft_decoder_ckpt}")

    # Cache val Inception features (reuses existing cache!)
    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt",
        args.data_dir,
        args.out_dir / "val_inception_feats.npy",
        args.torch_home,
        device,
    )

    # Offload CLIP, Stage 1, and Inception to CPU during pure training so pure training VRAM is clean!
    clip_model.cpu()
    vq.cpu()
    inception.cpu()
    torch.cuda.empty_cache()

    # 3. Build Conditional UNet with real Cross-Attention (Q, K, V) + EMA
    unet = build_cond_unet(cross_attention_dim=512).to(device)
    n_params = count_params(unet)
    ema = EMAHelper(unet, decay=args.ema_decay)
    attn2_cnt = sum(1 for k in unet.attn_processors.keys() if "attn2" in k)
    log(f"[T2I] Built UNet2DConditionModel | params={n_params:,} ({n_params / 1e6:.2f}M) | "
        f"CrossAttn(attn2) layers={attn2_cnt} | min_snr={args.min_snr_gamma} | cfg_drop={args.cfg_drop_prob}")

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

    train_ds = TensorDataset(train_latents, train_cond_emb)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=0, pin_memory=True)

    if args.smoke_test:
        args.total_steps = 40
        eval_steps = {40}
        n_mid_eval = 32
        n_final_eval = 32
        cfg_sweep = [1.0, 3.0]
    else:
        eval_steps = {int(s) for s in args.eval_steps.split(",") if s.strip()}
        eval_steps.add(args.total_steps)
        n_mid_eval = 1000
        n_final_eval = 3000
        cfg_sweep = [1.0, 2.0, 3.0, 5.0, 7.5]

    null_dev = null_emb.to(device=device, dtype=torch.bfloat16)

    # 4. Training loop
    torch.cuda.reset_peak_memory_stats()
    history = {
        "run_name": "ldm4_t2i_clip",
        "arch": "UNet2DConditionModel (CrossAttn Q/K/V at 16x16 & 8x8)",
        "text_encoder": "openai/clip-vit-base-patch32 (frozen)",
        "decoder_tag": decoder_tag,
        "n_params": n_params,
        "cross_attn_layers": attn2_cnt,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "min_snr_gamma": args.min_snr_gamma,
        "cfg_drop_prob": args.cfg_drop_prob,
        "scale_factor": scale_factor,
        "total_steps": args.total_steps,
        "real_val_clip_score": round(real_val_clip_score, 4),
        "gpu_name": torch.cuda.get_device_name(0),
        "loss_log": [],
        "eval_log": [],
    }

    step = 0
    train_wall_sec = 0.0
    pure_train_peak_gb = 0.0
    running_loss = 0.0
    loss_count = 0
    best_fid = 1e9
    data_iter = iter(loader)

    log(f"[T2I] Starting training for {args.total_steps} steps (BS={args.batch_size})...")
    t_seg = time.perf_counter()
    while step < args.total_steps:
        try:
            x0, c_emb = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x0, c_emb = next(data_iter)

        x0 = x0.to(device, non_blocking=True)
        c_emb = c_emb.to(device, non_blocking=True)
        bs = x0.shape[0]

        # CFG conditioning dropout (10% -> null prompt "")
        if args.cfg_drop_prob > 0.0:
            drop_mask = (torch.rand(bs, device=device) < args.cfg_drop_prob).view(bs, 1, 1)
            c_emb = torch.where(drop_mask, null_dev.expand(bs, -1, -1), c_emb)

        step += 1
        if step <= args.warmup_steps:
            cur_lr = args.lr * (step / float(args.warmup_steps))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

        t = torch.randint(0, 1000, (bs,), device=device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = noise_sched.add_noise(x0, noise, t)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            eps_pred = unet(xt, t, encoder_hidden_states=c_emb).sample
            mse = F.mse_loss(eps_pred.float(), noise.float(), reduction="none").mean(dim=(1, 2, 3))
            if args.min_snr_gamma > 0.0:
                ab = alphas_cumprod[t].float()
                snr = ab / (1.0 - ab).clamp_min(1e-8)
                w = torch.minimum(snr, torch.full_like(snr, args.min_snr_gamma)) / snr.clamp_min(1e-8)
                loss = (mse * w).mean()
            else:
                loss = mse.mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        optimizer.step()
        ema.update(unet, step)

        running_loss += float(loss.item())
        loss_count += 1

        if step % 500 == 0 or step == 100:
            torch.cuda.synchronize()
            train_wall_sec += time.perf_counter() - t_seg
            t_seg = time.perf_counter()
            avg_loss = running_loss / max(loss_count, 1)
            running_loss, loss_count = 0.0, 0
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            if len(history["eval_log"]) == 0:
                pure_train_peak_gb = max(pure_train_peak_gb, peak_gb)
            it_s = step / max(train_wall_sec, 1e-6)
            history["loss_log"].append({
                "step": step,
                "loss": round(avg_loss, 6),
                "train_wall_sec": round(train_wall_sec, 2),
                "steps_per_sec": round(it_s, 3),
                "peak_vram_gb": round(peak_gb, 3),
            })
            if step % 2000 == 0 or step == 100:
                log(f"[T2I] step {step:6d}/{args.total_steps} | loss={avg_loss:.4f} | "
                    f"it/s={it_s:.2f} | wall={train_wall_sec/60:.1f}m | vram={peak_gb:.2f} GB")

        if step in eval_steps and step < args.total_steps:
            torch.cuda.synchronize()
            train_wall_sec += time.perf_counter() - t_seg
            pure_train_peak_gb = max(pure_train_peak_gb, torch.cuda.max_memory_allocated() / 1e9) if not history["eval_log"] else pure_train_peak_gb

            vq.to(device)
            inception.to(device)
            clip_model.to(device)
            imgs_list, tput = sample_t2i_dpm(
                ema.shadow, vq, scale_factor,
                val_cond_emb[:n_mid_eval], null_emb,
                cfg_scale=3.0, steps=args.dpm_steps, batch_size=64,
                device=device, seed=args.seed,
            )
            fid_val = compute_fid_from_tensors(imgs_list, real_feats, inception, device)
            cs_val = compute_clip_score(imgs_list, val_text_pooled[:n_mid_eval], clip_model, device)
            save_image_grid(torch.cat(imgs_list, 0)[:16], sample_dir / f"step_{step:06d}_grid16.png", nrow=4)
            history["eval_log"].append({
                "step": step,
                "train_wall_sec": round(train_wall_sec, 2),
                "n_samples": n_mid_eval,
                "cfg_scale": 3.0,
                "dpm_steps": args.dpm_steps,
                "fid": round(fid_val, 4),
                "clip_score": round(cs_val, 4),
                "throughput_img_s": round(tput, 3),
            })
            log(f"[T2I] EVAL step {step:6d} (cfg=3.0, n={n_mid_eval}) | FID={fid_val:.3f} | "
                f"CLIP={cs_val:.3f} | tput={tput:.2f} img/s")
            if fid_val < best_fid:
                best_fid = fid_val
                torch.save({
                    "step": step,
                    "ema_state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in ema.state_dict().items()},
                    "scale_factor": scale_factor,
                    "fid": fid_val,
                    "clip_score": cs_val,
                }, ckpt_dir / "best_ema.pt")
            vq.cpu()
            inception.cpu()
            clip_model.cpu()
            torch.cuda.empty_cache()
            unet.train()
            t_seg = time.perf_counter()

    # Final wall-clock & checkpoint save
    torch.cuda.synchronize()
    train_wall_sec += time.perf_counter() - t_seg
    if pure_train_peak_gb == 0.0:
        pure_train_peak_gb = torch.cuda.max_memory_allocated() / 1e9
    history["final_train_wall_sec"] = round(train_wall_sec, 2)
    history["avg_steps_per_sec"] = round(args.total_steps / max(train_wall_sec, 1e-6), 3)
    history["pure_train_peak_vram_gb"] = round(pure_train_peak_gb, 3)

    torch.save({
        "step": args.total_steps,
        "ema_state_dict": {k: v.to(torch.bfloat16).cpu() for k, v in ema.state_dict().items()},
        "scale_factor": scale_factor,
    }, ckpt_dir / "final_ema.pt")
    log(f"[T2I] Training finished in {train_wall_sec/60:.1f} min ({history['avg_steps_per_sec']:.2f} it/s) | "
        f"pure_train_vram={pure_train_peak_gb:.2f} GB")

    # Free training UNet & optimizer before comprehensive final eval
    del unet, optimizer
    torch.cuda.empty_cache()

    # 5. Comprehensive Final Evaluation on EMA weights
    vq.to(device)
    inception.to(device)
    clip_model.to(device)
    ema_unet = ema.shadow.to(device).eval()

    # 5a. Val 3,000-caption CFG Sweep
    cfg_results = []
    best_cfg_fid = 1e9
    best_cfg_scale = 3.0
    for s_cfg in cfg_sweep:
        imgs_list, tput = sample_t2i_dpm(
            ema_unet, vq, scale_factor,
            val_cond_emb[:n_final_eval], null_emb,
            cfg_scale=s_cfg, steps=args.dpm_steps, batch_size=64,
            device=device, seed=args.seed,
        )
        fid_v = compute_fid_from_tensors(imgs_list, real_feats, inception, device)
        cs_v = compute_clip_score(imgs_list, val_text_pooled[:n_final_eval], clip_model, device)
        save_image_grid(torch.cat(imgs_list, 0)[:16], sample_dir / f"val_cfg_s{s_cfg:.1f}_grid16.png", nrow=4)
        rec = {
            "cfg_scale": s_cfg,
            "n_samples": n_final_eval,
            "dpm_steps": args.dpm_steps,
            "fid": round(fid_v, 4),
            "clip_score": round(cs_v, 4),
            "throughput_img_s": round(tput, 3),
        }
        cfg_results.append(rec)
        log(f"[T2I FINAL] CFG s={s_cfg:3.1f} | FID@{n_final_eval}={fid_v:.3f} | "
            f"CLIP={cs_v:.3f} (Real={real_val_clip_score:.3f}) | tput={tput:.2f} img/s")
        if fid_v < best_cfg_fid:
            best_cfg_fid = fid_v
            best_cfg_scale = s_cfg

    history["cfg_sweep"] = cfg_results
    history["best_fid"] = round(best_cfg_fid, 4)
    history["best_cfg_scale"] = best_cfg_scale

    # 5b. Custom Prompt Showcase (8 prompts x 4 diverse seeds = 32 faces)
    custom_prompts = [
        "A smiling young woman with blonde hair and red lipstick in a portrait.",
        "A young man wearing black sunglasses and a dark suit in a portrait.",
        "A man with a thick beard and glasses smiling at the camera in a portrait.",
        "A woman with curly red hair smiling against a white background in a portrait.",
        "A young man wearing a black hat and a dark jacket in a portrait.",
        "A woman with black hair wearing glasses in a studio portrait.",
        "A smiling older man with a mustache wearing a white shirt and a suit in a portrait.",
        "A glamorous woman with blonde wavy hair and earrings smiling on a red carpet.",
    ]
    showcase_cfg = 4.0
    rep_prompts = [p_txt for p_txt in custom_prompts for _ in range(4)]
    rep_emb, rep_pooled = encode_captions_clip(rep_prompts, tokenizer, clip_model, device)
    cust_imgs, _ = sample_t2i_dpm(
        ema_unet, vq, scale_factor,
        rep_emb, null_emb,
        cfg_scale=showcase_cfg, steps=args.dpm_steps, batch_size=32,
        device=device, seed=args.seed + 100,
    )
    cust_clip = compute_clip_score(cust_imgs, rep_pooled, clip_model, device)
    save_image_grid(torch.cat(cust_imgs, 0), run_dir / "t2i_custom_prompts_grid.png", nrow=4)
    history["custom_prompts"] = {
        "cfg_scale": showcase_cfg,
        "clip_score": round(cust_clip, 4),
        "prompts": custom_prompts,
    }
    log(f"[T2I] Saved 8x4 custom prompt showcase (cfg={showcase_cfg}, CLIP={cust_clip:.3f})")

    # 5c. Fixed-Seed CFG Ablation Matrix (4 prompts x 5 CFG scales)
    ablation_prompts = [custom_prompts[0], custom_prompts[1], custom_prompts[2], custom_prompts[4]]
    abl_emb, _ = encode_captions_clip(ablation_prompts, tokenizer, clip_model, device)
    abl_scales = [1.0, 2.0, 3.0, 5.0, 7.5]
    gen_fix = torch.Generator(device="cpu").manual_seed(args.seed + 555)
    fixed_z = torch.randn((len(ablation_prompts), 3, 32, 32), generator=gen_fix, dtype=torch.float32)

    cols_by_scale = []
    for s_cfg in abl_scales:
        im_b, _ = sample_t2i_dpm(
            ema_unet, vq, scale_factor,
            abl_emb, null_emb,
            cfg_scale=s_cfg, steps=args.dpm_steps, batch_size=4,
            device=device, fixed_noise=fixed_z,
        )
        cols_by_scale.append(torch.cat(im_b, 0))  # [4, 3, 128, 128]
    tiles_cfg = []
    for r_i in range(len(ablation_prompts)):
        for c_i in range(len(abl_scales)):
            tiles_cfg.append(cols_by_scale[c_i][r_i])
    save_image_grid(torch.stack(tiles_cfg, 0), run_dir / "t2i_cfg_ablation_grid.png", nrow=len(abl_scales))
    history["cfg_ablation_visual"] = {"prompts": ablation_prompts, "scales": abl_scales}
    log("[T2I] Saved 4x5 fixed-seed CFG ablation matrix")

    # 5d. Cross-Attention (Q, K, V) 16x16 Spatial Heatmap Extraction
    attn_prompts = [
        "A smiling young woman with blonde hair wearing glasses in a portrait.",
        "A man with a thick beard wearing sunglasses and a black suit in a portrait.",
        "A young man wearing a black hat smiling in a portrait.",
        "A woman with red hair and bright lipstick smiling in a studio portrait.",
    ]
    extract_cross_attention_heatmaps(
        ema_unet, vq, scale_factor, attn_prompts,
        tokenizer, clip_model, null_emb,
        cfg_scale=4.5, steps=args.dpm_steps, device=device,
        out_dir=run_dir, seed=args.seed + 999,
    )

    (run_dir / "t2i_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"T2I_ALL_DONE -> {run_dir / 't2i_metrics.json'}")


if __name__ == "__main__":
    main()
