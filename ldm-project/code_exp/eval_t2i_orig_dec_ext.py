#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Official vq-f4 Decoder Extension for Text-to-Face LDM-4 (40k best_ema.pt):
  1. Complete official vq-f4 decoder quantitative evaluation at CFG s = 1.0 and s = 7.5
     (exact same protocol as ov_job1_rigor_demos.py: DPM++ 25s, Val 3,000 captions, seed=42,
      FID@3k, KIDx1e3, Precision, Recall, CLIP Score).
  2. Re-export qualitative visual grids using official vq-f4 decoder (no FT-GAN):
     - t2i_cfg_ablation_grid_orig.png (4x5 fixed-seed CFG s=1.0, 2.0, 3.0, 5.0, 7.5)
     - t2i_custom_prompts_grid_orig.png (8x4 custom prompt showcase + exact CLIP score)
     - Cross-attention faces & maps (t2i_attn_face0..3.png + t2i_cross_attn_maps.json)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import CLIPModel, CLIPTokenizer

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from stage1_vq import load_stage1  # noqa: E402
from train_diffusion import (  # noqa: E402
    log,
    save_image_grid,
    get_or_cache_val_inception_feats,
)
from train_t2i import (  # noqa: E402
    build_cond_unet,
    sanitize_caption,
    encode_captions_clip,
    compute_clip_score,
    sample_t2i_dpm,
    extract_cross_attention_heatmaps,
)
from ov_job1_rigor_demos import (  # noqa: E402
    extract_inception_feats,
    full_dist_metrics,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--weights-dir", type=Path, required=True)
    p.add_argument("--clip-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--torch-home", type=Path, required=True)
    p.add_argument("--dpm-steps", type=int, default=25)
    p.add_argument("--n-samples", type=int, default=3000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    res_dir = args.out_dir / "t2i_orig_dec_ext"
    res_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = args.out_dir / "ldm4_t2i_clip" / "checkpoints" / "best_ema.pt"
    assert ckpt_path.is_file(), f"Missing T2I checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    scale_factor = float(ck["scale_factor"])
    ckpt_step = int(ck.get("step", 40000))

    ema_unet = build_cond_unet(512).to(device)
    ema_unet.load_state_dict({k: v.float() for k, v in ck["ema_state_dict"].items()})
    ema_unet.eval()
    log(f"[T2I OrigDec Ext] Loaded {ckpt_path.name} (step={ckpt_step}, sf={scale_factor:.6f})")

    # STRICTLY OFFICIAL vq-f4 DECODER ONLY (no FT-GAN!)
    vq_orig = load_stage1(args.weights_dir / "vq-f4" / "model.ckpt", device=device)
    log("[T2I OrigDec Ext] Loaded OFFICIAL vq-f4 decoder (no finetuning).")

    real_feats, inception = get_or_cache_val_inception_feats(
        args.data_dir / "val_split.txt",
        args.data_dir,
        args.out_dir / "val_inception_feats.npy",
        args.torch_home,
        device,
    )

    tokenizer = CLIPTokenizer.from_pretrained(str(args.clip_dir), local_files_only=True)
    clip_model = CLIPModel.from_pretrained(str(args.clip_dir), local_files_only=True).eval().to(device)

    val_names = [
        line.strip()
        for line in (args.data_dir / "val_split.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cap_map = json.loads((args.data_dir / "celebahq_captions_30k.json").read_text(encoding="utf-8"))
    val_caps = [sanitize_caption(cap_map[n]) for n in val_names[: args.n_samples]]
    val_emb, val_pooled = encode_captions_clip(val_caps, tokenizer, clip_model, device)
    null_emb, _ = encode_captions_clip([""], tokenizer, clip_model, device)

    # 1. Quantitative evaluation at CFG s = 1.0 and s = 7.5 with OFFICIAL vq-f4 decoder
    ext_sweep = []
    for s_cfg in [1.0, 7.5]:
        imgs_or, tput = sample_t2i_dpm(
            ema_unet,
            vq_orig,
            scale_factor,
            val_emb,
            null_emb,
            cfg_scale=s_cfg,
            steps=args.dpm_steps,
            batch_size=64,
            device=device,
            seed=args.seed,
        )
        feats_or = extract_inception_feats(imgs_or, inception, device)
        mo = full_dist_metrics(real_feats, feats_or, device)
        cs_or = compute_clip_score(imgs_or, val_pooled, clip_model, device)
        mo["clip_score"] = round(float(cs_or), 4)
        mo["throughput_img_s"] = round(float(tput), 3)
        ext_sweep.append({"cfg_scale": s_cfg, "orig_decoder": mo})
        log(
            f"[T2I OrigDec] CFG s={s_cfg:3.1f} | FID@3k={mo['fid_3k']:.4f} | KID={mo['kid_x1e3_mean']:.4f} "
            f"| P={mo['precision']:.4f} R={mo['recall']:.4f} | CLIP={mo['clip_score']:.4f} | tput={tput:.2f} img/s"
        )

    # 2. Custom Prompt Showcase (8x4) with OFFICIAL vq-f4 decoder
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
        ema_unet,
        vq_orig,
        scale_factor,
        rep_emb,
        null_emb,
        cfg_scale=showcase_cfg,
        steps=args.dpm_steps,
        batch_size=32,
        device=device,
        seed=args.seed + 100,
    )
    cust_clip = compute_clip_score(cust_imgs, rep_pooled, clip_model, device)
    save_image_grid(torch.cat(cust_imgs, 0), res_dir / "t2i_custom_prompts_grid_orig.png", nrow=4)
    log(f"[T2I OrigDec] Saved 8x4 custom prompt showcase (CLIP={cust_clip:.4f})")

    # 3. Fixed-Seed CFG Ablation Matrix (4x5: s = 1.0, 2.0, 3.0, 5.0, 7.5) with OFFICIAL vq-f4 decoder
    ablation_prompts = [custom_prompts[0], custom_prompts[1], custom_prompts[2], custom_prompts[4]]
    abl_emb, _ = encode_captions_clip(ablation_prompts, tokenizer, clip_model, device)
    abl_scales = [1.0, 2.0, 3.0, 5.0, 7.5]
    gen_fix = torch.Generator(device="cpu").manual_seed(args.seed + 555)
    fixed_z = torch.randn((len(ablation_prompts), 3, 32, 32), generator=gen_fix, dtype=torch.float32)
    cols = []
    for s_cfg in abl_scales:
        imb, _ = sample_t2i_dpm(
            ema_unet,
            vq_orig,
            scale_factor,
            abl_emb,
            null_emb,
            cfg_scale=s_cfg,
            steps=args.dpm_steps,
            batch_size=4,
            device=device,
            fixed_noise=fixed_z,
        )
        cols.append(torch.cat(imb, 0))
    tiles = []
    for r_i in range(len(ablation_prompts)):
        for c_i in range(len(abl_scales)):
            tiles.append(cols[c_i][r_i])
    save_image_grid(torch.stack(tiles, 0), res_dir / "t2i_cfg_ablation_grid_orig.png", nrow=len(abl_scales))
    log("[T2I OrigDec] Saved 4x5 fixed-seed CFG visual ablation grid.")

    # 4. Cross-Attention (Q, K, V) faces decoded with OFFICIAL vq-f4 decoder
    attn_prompts = [
        "A smiling young woman with blonde hair wearing glasses in a portrait.",
        "A man with a thick beard wearing sunglasses and a black suit in a portrait.",
        "A young man wearing a black hat smiling in a portrait.",
        "A woman with red hair and bright lipstick smiling in a studio portrait.",
    ]
    extract_cross_attention_heatmaps(
        ema_unet,
        vq_orig,
        scale_factor,
        attn_prompts,
        tokenizer,
        clip_model,
        null_emb,
        cfg_scale=4.5,
        steps=args.dpm_steps,
        device=device,
        out_dir=res_dir,
        seed=args.seed + 999,
    )
    log("[T2I OrigDec] Saved official-decoder cross-attention faces & maps.")

    # Merge with existing official-decoder 2.0 / 3.0 / 5.0 from rigor_demos_metrics.json for full 5-point table
    rigor_path = args.out_dir / "ov_job1_rigor_demos" / "rigor_demos_metrics.json"
    full_5pt = list(ext_sweep)
    if rigor_path.is_file():
        rig = json.loads(rigor_path.read_text(encoding="utf-8"))
        for row in rig.get("t2i_decoder_paired", []):
            full_5pt.append({"cfg_scale": row["cfg_scale"], "orig_decoder": row["orig_decoder"]})
    full_5pt.sort(key=lambda r: float(r["cfg_scale"]))

    out_payload = {
        "decoder_tag": "official_vqf4",
        "dpm_steps": args.dpm_steps,
        "n_samples": args.n_samples,
        "seed": args.seed,
        "real_val_clip_score": 25.8144,
        "new_scales_run": ext_sweep,
        "full_5pt_orig_decoder": full_5pt,
        "custom_prompts_orig": {
            "cfg_scale": showcase_cfg,
            "clip_score": round(float(cust_clip), 4),
            "prompts": custom_prompts,
        },
    }
    out_json = res_dir / "t2i_orig_dec_ext_metrics.json"
    out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    log(f"T2I_ORIG_DEC_EXT_ALL_DONE -> {out_json}")


if __name__ == "__main__":
    main()
