#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fast (~5 min) Final Evaluation of Trained Text-to-Face LDM-4 (40k best_ema.pt):
  - Val 3,000-caption CFG Sweep (s = 1.0, 2.0, 3.0, 5.0, 7.5): FID@3k + CLIP Score
  - 8x4 Custom Prompt Showcase (t2i_custom_prompts_grid.png)
  - 4x5 Fixed-Seed CFG Ablation (t2i_cfg_ablation_grid.png)
  - 4-Face Cross-Attention (Q, K, V) 16x16 Word Heatmaps (t2i_cross_attn_maps.json + t2i_attn_face0..3.png)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizer

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from models import count_params  # noqa: E402
from stage1_vq import load_stage1  # noqa: E402
from train_diffusion import (  # noqa: E402
    log,
    save_image_grid,
    get_or_cache_val_inception_feats,
    compute_fid_from_tensors,
    load_images_from_dir_or_zip,
)
from train_t2i import (  # noqa: E402
    build_cond_unet,
    sanitize_caption,
    encode_captions_clip,
    compute_clip_score,
    sample_t2i_dpm,
    extract_cross_attention_heatmaps,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--clip-dir", type=Path, required=True)
    p.add_argument("--ft-decoder-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--dpm-steps", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    run_dir = args.out_dir / "ldm4_t2i_clip"
    sample_dir = run_dir / "samples"
    ckpt_path = run_dir / "checkpoints" / "best_ema.pt"
    assert ckpt_path.is_file(), f"Missing T2I checkpoint: {ckpt_path}"

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    scale_factor = float(ck["scale_factor"])
    ckpt_step = int(ck.get("step", 40000))
    ema_unet = build_cond_unet(512).to(device)
    ema_unet.load_state_dict({k: v.float() for k, v in ck["ema_state_dict"].items()})
    ema_unet.eval()
    n_params = count_params(ema_unet)
    log(f"[T2I Eval] Loaded {ckpt_path.name} (step={ckpt_step}, params={n_params/1e6:.2f}M)")

    vq = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)
    decoder_tag = "official_vqf4"
    if args.ft_decoder_ckpt.is_file():
        vq.load_finetuned_decoder(args.ft_decoder_ckpt)
        decoder_tag = "ft_gan_vqf4"
        log(f"[T2I Eval] Loaded PatchGAN-finetuned decoder: {args.ft_decoder_ckpt.name}")

    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt", args.data_dir,
        args.out_dir / "val_inception_feats.npy", args.torch_home, device,
    )

    tokenizer = CLIPTokenizer.from_pretrained(str(args.clip_dir), local_files_only=True)
    clip_model = CLIPModel.from_pretrained(str(args.clip_dir), local_files_only=True).eval().to(device)

    val_names = [l.strip() for l in (args.data_dir / "val_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    cap_map = json.loads((args.data_dir / "celebahq_captions_30k.json").read_text(encoding="utf-8"))
    val_caps = [sanitize_caption(cap_map[n]) for n in val_names]
    val_cond_emb, val_text_pooled = encode_captions_clip(val_caps, tokenizer, clip_model, device)
    null_emb, _ = encode_captions_clip([""], tokenizer, clip_model, device)

    val_imgs_u8 = load_images_from_dir_or_zip(args.data_dir / "val_split.txt", args.data_dir)
    val_real_m11 = [val_imgs_u8[s:s + 256].float().div(127.5).sub(1.0) for s in range(0, len(val_imgs_u8), 256)]
    real_val_clip_score = compute_clip_score(val_real_m11, val_text_pooled, clip_model, device)
    del val_imgs_u8, val_real_m11
    log(f"[T2I Eval] Real Val Ground-Truth CLIP Score (3,000 real faces): {real_val_clip_score:.3f}")

    # 1. Val 3,000-caption CFG Sweep
    cfg_sweep = [1.0, 2.0, 3.0, 5.0, 7.5]
    cfg_results = []
    best_cfg_fid, best_cfg_scale = 1e9, 3.0
    for s_cfg in cfg_sweep:
        imgs_list, tput = sample_t2i_dpm(
            ema_unet, vq, scale_factor,
            val_cond_emb, null_emb,
            cfg_scale=s_cfg, steps=args.dpm_steps, batch_size=64,
            device=device, seed=args.seed,
        )
        fid_v = compute_fid_from_tensors(imgs_list, real_feats, inception, device)
        cs_v = compute_clip_score(imgs_list, val_text_pooled, clip_model, device)
        save_image_grid(torch.cat(imgs_list, 0)[:16], sample_dir / f"val_cfg_s{s_cfg:.1f}_grid16.png", nrow=4)
        cfg_results.append({
            "cfg_scale": s_cfg,
            "n_samples": len(val_cond_emb),
            "dpm_steps": args.dpm_steps,
            "fid": round(fid_v, 4),
            "clip_score": round(cs_v, 4),
            "throughput_img_s": round(tput, 3),
        })
        log(f"[T2I FINAL] CFG s={s_cfg:3.1f} | FID@3k={fid_v:.3f} | CLIP={cs_v:.3f} (Real={real_val_clip_score:.3f}) | tput={tput:.2f} img/s")
        if fid_v < best_cfg_fid:
            best_cfg_fid = fid_v
            best_cfg_scale = s_cfg

    # 2. Custom Prompt Showcase (8x4)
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
    rep_prompts = [pt for pt in custom_prompts for _ in range(4)]
    rep_emb, rep_pooled = encode_captions_clip(rep_prompts, tokenizer, clip_model, device)
    cust_imgs, _ = sample_t2i_dpm(
        ema_unet, vq, scale_factor, rep_emb, null_emb,
        cfg_scale=showcase_cfg, steps=args.dpm_steps, batch_size=32,
        device=device, seed=args.seed + 100,
    )
    cust_clip = compute_clip_score(cust_imgs, rep_pooled, clip_model, device)
    save_image_grid(torch.cat(cust_imgs, 0), run_dir / "t2i_custom_prompts_grid.png", nrow=4)
    log(f"[T2I Eval] Saved 8x4 custom prompt showcase (cfg={showcase_cfg}, CLIP={cust_clip:.3f})")

    # 3. Fixed-Seed CFG Ablation Matrix (4x5)
    ablation_prompts = [custom_prompts[0], custom_prompts[1], custom_prompts[2], custom_prompts[4]]
    abl_emb, _ = encode_captions_clip(ablation_prompts, tokenizer, clip_model, device)
    abl_scales = [1.0, 2.0, 3.0, 5.0, 7.5]
    gen_fix = torch.Generator(device="cpu").manual_seed(args.seed + 555)
    fixed_z = torch.randn((len(ablation_prompts), 3, 32, 32), generator=gen_fix, dtype=torch.float32)
    cols = []
    for s_cfg in abl_scales:
        imb, _ = sample_t2i_dpm(ema_unet, vq, scale_factor, abl_emb, null_emb,
                                cfg_scale=s_cfg, steps=args.dpm_steps, batch_size=4,
                                device=device, fixed_noise=fixed_z)
        cols.append(torch.cat(imb, 0))
    tiles = []
    for r_i in range(len(ablation_prompts)):
        for c_i in range(len(abl_scales)):
            tiles.append(cols[c_i][r_i])
    save_image_grid(torch.stack(tiles, 0), run_dir / "t2i_cfg_ablation_grid.png", nrow=len(abl_scales))

    # 4. Cross-Attention (Q, K, V) 16x16 Spatial Heatmaps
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

    history = {
        "run_name": "ldm4_t2i_clip",
        "arch": "UNet2DConditionModel (CrossAttn Q/K/V at 16x16 & 8x8)",
        "text_encoder": "openai/clip-vit-base-patch32 (frozen)",
        "decoder_tag": decoder_tag,
        "n_params": n_params,
        "cross_attn_layers": 11,
        "ckpt_step": ckpt_step,
        "scale_factor": scale_factor,
        "real_val_clip_score": round(real_val_clip_score, 4),
        "train_milestones_fid1k_cfg3": [
            {"step": 10000, "fid_1k": 25.396, "clip_score": 26.875, "wall_min": 19.4},
            {"step": 20000, "fid_1k": 23.441, "clip_score": 27.152, "wall_min": 38.7},
            {"step": 40000, "fid_1k": 22.961, "clip_score": 27.292, "wall_min": 77.5},
        ],
        "cfg_sweep": cfg_results,
        "best_fid": round(best_cfg_fid, 4),
        "best_cfg_scale": best_cfg_scale,
        "custom_prompts": {"cfg_scale": showcase_cfg, "clip_score": round(cust_clip, 4), "prompts": custom_prompts},
        "cfg_ablation_visual": {"prompts": ablation_prompts, "scales": abl_scales},
    }
    (run_dir / "t2i_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    log(f"T2I_EVAL_ALL_DONE -> {run_dir / 't2i_metrics.json'}")


if __name__ == "__main__":
    main()
