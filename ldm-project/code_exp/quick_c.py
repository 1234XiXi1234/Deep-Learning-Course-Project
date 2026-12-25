#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""C: generated-latent diagnostics for KL-f4 vs VQ-f4 Stage2.

Generates 1000 latents per model with DPM-Solver++ 50 steps, then computes:
  - VQ quantization error on real vs generated latents
  - nearest-neighbour distance of generated latents to real latents, normalised
    by the real-to-real nearest-neighbour distance
  - generated/real per-channel std and kurtosis
No training, no decoding/FID.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, DPMSolverMultistepScheduler

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR.parent / "stage1_eval"))

from quick_mech import (  # noqa: E402
    KL_SCALE, VQ_SCALE, encode_raw, load_stage1, setup_ldm_paths,
    load_val_images, batch_to_tensor,
)
from models import build_unet  # noqa: E402


def load_unet(path: Path, device: torch.device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["ema_state_dict"] if isinstance(ck, dict) and "ema_state_dict" in ck else ck
    unet = build_unet("ldm4").to(device)
    missing, unexpected = unet.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print("load_state_dict missing=", len(missing), "unexpected=", len(unexpected), flush=True)
    unet.eval()
    return unet, ck


def make_dpm_scheduler():
    base = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                         beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    return DPMSolverMultistepScheduler.from_config(base.config, algorithm_type="dpmsolver++", solver_order=2)


@torch.inference_mode()
def generate_latents(unet, n: int, steps: int, seed: int, batch_size: int, device: torch.device):
    sched = make_dpm_scheduler()
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    done = 0
    shape = (3, 32, 32)
    while done < n:
        bs = min(batch_size, n - done)
        sched.set_timesteps(steps, device=device)
        x = torch.randn((bs, *shape), generator=gen, device=device, dtype=torch.float32)
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet(x, t).sample
            x = sched.step(eps.float(), t, x).prev_sample
        out.append(x.cpu())
        done += bs
    return torch.cat(out, 0)


def tensor_stats(x: np.ndarray):
    X = x.reshape(len(x), -1).astype(np.float64)
    mean = X.mean()
    std = X.std(ddof=1)
    z = (X - mean) / max(std, 1e-12)
    kurt = float((z ** 4).mean() - 3.0)
    per_ch = x.reshape(len(x), x.shape[1], -1).std(axis=(0, 2), ddof=1).tolist()
    return {"mean": float(mean), "std": float(std), "excess_kurtosis": kurt,
            "per_channel_std": [float(v) for v in per_ch]}


def nn_distances(gen: torch.Tensor, real: torch.Tensor):
    """Return generated->real NN mean and real->real NN mean (matched 1000 query)."""
    G = gen.reshape(len(gen), -1).float()
    R = real.reshape(len(real), -1).float()
    rg = torch.cdist(G, R, p=2.0)
    gen_nn = float(rg.min(dim=1).values.mean().item())
    # real-to-real baseline: first 1000 queries vs remaining 2000
    Rq = R[:1000]
    Rr = R[1000:]
    rr = torch.cdist(Rq, Rr, p=2.0)
    real_nn = float(rr.min(dim=1).values.mean().item())
    return gen_nn, real_nn, gen_nn / max(real_nn, 1e-12)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image-dir", type=Path, default=None)
    p.add_argument("--weights-dir", type=Path, default=SCRIPT_DIR.parents[1] / "weights" / "stage1")
    p.add_argument("--third-party", type=Path, default=SCRIPT_DIR.parents[1] / "third_party")
    p.add_argument("--data-root", type=Path, default=SCRIPT_DIR.parent / "data")
    p.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "quick_results")
    p.add_argument("--ckpt-dir", type=Path, default=SCRIPT_DIR / "stage2_ckpts")
    p.add_argument("--n-gen", type=int, default=1000)
    p.add_argument("--n-real", type=int, default=3000)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if args.image_dir is None:
        c1 = args.data_root / "celebahq_128"
        c2 = args.image_dir or (SCRIPT_DIR.parents[1] / "celebahq_128")
        args.image_dir = c1 if c1.is_dir() else c2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    setup_ldm_paths(args.third_party.resolve())
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = [l.strip() for l in (args.data_root / "val_split.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    imgs_u8 = load_val_images(args.image_dir.resolve(), names)
    n = min(args.n_real, len(names))
    print(f"loading {n} real images", flush=True)

    results = {"protocol": {"data": "CelebA-HQ val", "n_gen": args.n_gen, "n_real": n,
                            "sampler": "DPM-Solver++", "steps": args.steps, "seed": args.seed,
                            "device": str(device)}, "real": {}, "generated": {}, "nn": {}, "quant": {}}

    for model_name, ck_name in [("kl-f4", "ldm4_klf4_60k_ema.pt"),
                                 ("vq-f4", "ldm4_vqf4_minsnr5_60k_ema.pt")]:
        print(f"===== {model_name} =====", flush=True)
        # real latents from Stage1
        stage1, meta = load_stage1(model_name, args.weights_dir.resolve(), device)
        sf = VQ_SCALE if model_name == "vq-f4" else KL_SCALE
        raw_chunks = []
        for start in range(0, n, 64):
            end = min(start + 64, n)
            x = batch_to_tensor(imgs_u8, start, end, device) * 2.0 - 1.0
            with torch.inference_mode():
                raw_chunks.append(encode_raw(stage1, x).detach().float().cpu().numpy())
            if (start // 64) % 20 == 0:
                print(f"  encode {model_name}: {end}/{n}", flush=True)
        real_raw = np.concatenate(raw_chunks, 0)
        real_scaled = real_raw * sf
        results["real"][model_name] = tensor_stats(real_scaled)

        # Stage2 U-Net
        unet, ck = load_unet(args.ckpt_dir / ck_name, device)
        print(f"  {model_name} ckpt step={ck.get('step')} fid={ck.get('fid_3k', ck.get('fid'))}", flush=True)
        t0 = time.time()
        gen = generate_latents(unet, args.n_gen, args.steps, args.seed, args.batch_size, device)
        print(f"  generated {args.n_gen} latents in {time.time()-t0:.1f}s", flush=True)
        gen_np = gen.numpy()
        results["generated"][model_name] = tensor_stats(gen_np)
        results["nn"][model_name] = {}
        gen_nn, real_nn, ratio = nn_distances(gen, torch.from_numpy(real_scaled))
        results["nn"][model_name] = {"gen_to_real_mean": gen_nn, "real_to_real_mean": real_nn, "ratio": ratio}
        print(f"  NN {model_name}: gen={gen_nn:.4f} real={real_nn:.4f} ratio={ratio:.4f}", flush=True)

        if model_name == "vq-f4":
            # quantization error on real and generated VQ latents
            def quant_err(x_scaled):
                x = torch.from_numpy(x_scaled).to(device).float()
                outs = []
                for start in range(0, len(x), 128):
                    with torch.inference_mode():
                        q, _, _ = stage1.quantize(x[start:start+128] / sf)
                    outs.append(((x[start:start+128] / sf - q) ** 2).sum(dim=(1, 2, 3)).cpu())
                return outs
            # use mean over elements as "MSE in scaled latent"; vector norm squared / numel
            def quant_mse(x_scaled):
                total = 0.0; count = 0
                for start in range(0, len(x_scaled), 128):
                    x = torch.from_numpy(x_scaled[start:start+128]).to(device).float()
                    with torch.inference_mode():
                        q, _, _ = stage1.quantize(x / sf)
                    res = (x / sf - q) * sf
                    total += float((res ** 2).sum().item())
                    count += res.numel()
                return total / max(count, 1)
            real_q = quant_mse(real_scaled[:3000])
            gen_q = quant_mse(gen_np)
            results["quant"]["vq-f4"] = {"real_mse_scaled": real_q, "gen_mse_scaled": gen_q,
                                          "gen_over_real": gen_q / max(real_q, 1e-12)}
            print(f"  quant MSE real={real_q:.6f} gen={gen_q:.6f} ratio={gen_q/max(real_q,1e-12):.3f}", flush=True)
            np.save(args.out_dir / "gen_vq.npy", gen_np)
        else:
            np.save(args.out_dir / "gen_kl.npy", gen_np)

        del unet, stage1
        torch.cuda.empty_cache()

    (args.out_dir / "quick_c.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("saved", args.out_dir / "quick_c.json", flush=True)


if __name__ == "__main__":
    main()
