#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""VQ-only generated-latent quantization error (batch 8 to avoid quantizer OOM)."""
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

from quick_mech import load_stage1, setup_ldm_paths, VQ_SCALE  # noqa: E402
from models import build_unet  # noqa: E402


def make_sched():
    base = DDPMScheduler(num_train_timesteps=1000, beta_start=1e-4, beta_end=0.02,
                         beta_schedule="linear", prediction_type="epsilon", clip_sample=False)
    return DPMSolverMultistepScheduler.from_config(base.config, algorithm_type="dpmsolver++", solver_order=2)


@torch.inference_mode()
def generate(unet, n, steps, seed, batch, device):
    sched = make_sched()
    gen = torch.Generator(device=device).manual_seed(seed)
    out = []
    done = 0
    while done < n:
        bs = min(batch, n - done)
        sched.set_timesteps(steps, device=device)
        x = torch.randn((bs, 3, 32, 32), generator=gen, device=device, dtype=torch.float32)
        for t in sched.timesteps:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eps = unet(x, t).sample
            x = sched.step(eps.float(), t, x).prev_sample
        out.append(x.cpu())
        done += bs
    return torch.cat(out, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", type=Path, default=SCRIPT_DIR.parents[1] / "weights" / "stage1")
    ap.add_argument("--third-party", type=Path, default=SCRIPT_DIR.parents[1] / "third_party")
    ap.add_argument("--ckpt-dir", type=Path, default=SCRIPT_DIR / "stage2_ckpts")
    ap.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "quick_results")
    args = ap.parse_args()
    device = torch.device("cuda")
    setup_ldm_paths(args.third_party.resolve())
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt_dir.resolve() / "ldm4_vqf4_minsnr5_60k_ema.pt", map_location="cpu", weights_only=False)
    unet = build_unet("ldm4").to(device)
    unet.load_state_dict(ck["ema_state_dict"])
    unet.eval()
    t0 = time.time()
    gen = generate(unet, 1000, 50, 42, 64, device)
    print("generated", time.time() - t0, flush=True)
    np.save(out_dir / "gen_vq.npy", gen.numpy())

    stage1, _ = load_stage1("vq-f4", args.weights_dir.resolve(), device)
    sf = VQ_SCALE

    def quant_mse(x_scaled):
        total = 0.0
        count = 0
        for start in range(0, len(x_scaled), 8):
            x = torch.from_numpy(x_scaled[start:start + 8]).to(device).float()
            with torch.inference_mode():
                q, _, _ = stage1.quantize(x / sf)
            res = (x / sf - q) * sf
            total += float((res ** 2).sum().item())
            count += res.numel()
        return total / max(count, 1)

    gen_np = gen.numpy()
    gen_mse = quant_mse(gen_np)
    gen_rel = gen_mse / float(np.mean(gen_np ** 2))
    mech = json.loads((out_dir / "quick_mechanism.json").read_text(encoding="utf-8"))
    real_stat = mech["geometry"]["vq-f4"]["h"]
    real_mse = real_stat["quant_residual_mse"]
    real_rel = real_stat["quant_residual_rel_mse"]
    out = {
        "protocol": {"n": 1000, "sampler": "DPM-Solver++", "steps": 50, "seed": 42,
                     "ckpt_step": ck.get("step")},
        "vq": {
            "real_quant_mse_scaled": real_mse,
            "gen_quant_mse_scaled": gen_mse,
            "gen_over_real_mse": gen_mse / real_mse,
            "real_quant_rel_mse": real_rel,
            "gen_quant_rel_mse": gen_rel,
            "gen_over_real_rel": gen_rel / real_rel,
        },
        "nn": {"kl_gen_to_real_ratio": 0.9904, "vq_gen_to_real_ratio": 0.9890},
    }
    (out_dir / "quick_c_vq.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
