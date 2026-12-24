#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""任务 3：为选定的 Stage 1 底座预缓存训练集潜变量并计算 scale_factor。

默认针对团队最终选定的两个底座：vq-f4 与 vq-f8。

重要口径（官方 LDM 对齐）
------------------------
* VQ 底座：Stage 2 训练使用的是 **量化前的连续潜变量**
      h = quant_conv(encoder(x))
  这等价于官方 ldm 的 `VQModelInterface.encode`（decode 时才做 vector quantization）。
  因此本脚本缓存的是 h，而不是量化后的 z_q；`scale_factor` 也是在 h 上统计。
* KL 底座（保留支持）：使用后验均值 posterior mean。
* 潜变量缩放：
      z_std = std(all elements of all training latents)   (torch.std, unbiased=True)
      scale_factor = 1 / z_std
      缓存内容 = z * scale_factor
  缓存文件里的 latent **已经乘过 scale_factor**，下游训练时不要重复乘。

缓存文件格式
------------
每个底座一个 `.pt` 文件，内容是纯 `torch.Tensor`（float32），形状 `[27000, C, H, W]`，
行顺序与 `data/train_split.txt` 的行顺序完全一致。缩放/形状/顺序等元信息写在
`latent_meta_<slug>.json` 以及汇总的 `latent_meta.json` 里。

用法（在 GPU 上，项目根目录 ldm-project/ 下）：
    python build_latents.py --device cuda --batch-size 64
    python build_latents.py --models vq-f4          # 只跑一个底座
    python build_latents.py --max-samples 100       # 调试用
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent          # ldm-project/
DIFFUSION_DIR = SCRIPT_DIR.parent                     # diffusion/
# 复用 eval_stage1.py 中已验证的官方模型加载/图片读取工具
sys.path.insert(0, str(SCRIPT_DIR / "stage1_eval"))
from eval_stage1 import (  # noqa: E402
    load_stage1,
    setup_ldm_paths,
    load_val_images,
    batch_to_tensor,
    log,
)

ALL_MODELS = ["kl-f4", "vq-f4", "kl-f8", "vq-f8", "vq-f16"]
DEFAULT_MODELS = ["vq-f4", "vq-f8"]
IMG_SIZE = 128


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_stage2_latent(model, x: torch.Tensor) -> torch.Tensor:
    """返回 Stage-2 使用的 latent（与官方 LDM first_stage encode 对齐）。

    VQ: quant_conv(encoder(x)) 的连续 h（量化前）；KL: 后验均值。
    """
    h = model.quant_conv(model.encoder(x))
    if model.kind == "kl":
        mean, _ = h.chunk(2, dim=1)
        return mean
    return h


def main() -> None:
    parser = argparse.ArgumentParser(description="任务3：构建训练集 latent 缓存与 scale_factor")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=DEFAULT_MODELS)
    parser.add_argument("--data-root", type=Path, default=SCRIPT_DIR / "data")
    parser.add_argument("--split-file", type=Path, default=None,
                        help="默认 <data-root>/train_split.txt")
    parser.add_argument("--image-dir", type=Path, default=None,
                        help="默认自动查找 data-root/celebahq_128 或 diffusion/celebahq_128")
    parser.add_argument("--weights-dir", type=Path, default=DIFFUSION_DIR / "weights" / "stage1")
    parser.add_argument("--third-party", type=Path, default=DIFFUSION_DIR / "third_party")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "data")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=0, help="调试用，0=全部 27000")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else (args.device if args.device != "auto" else "cpu")
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda 不可用")
    if device.type == "cpu" and args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    setup_ldm_paths(args.third_party.resolve())

    data_root = args.data_root.resolve()
    split_file = (args.split_file or data_root / "train_split.txt").resolve()
    if args.image_dir is None:
        c1 = data_root / "celebahq_128"
        c2 = DIFFUSION_DIR / "celebahq_128"
        image_dir = c1 if c1.is_dir() else c2
    else:
        image_dir = args.image_dir.resolve()
    if not split_file.is_file():
        raise SystemExit(f"找不到划分文件: {split_file}")
    if not image_dir.is_dir():
        raise SystemExit(f"找不到图片目录: {image_dir}")

    names = [l.strip() for l in split_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.max_samples and args.max_samples > 0:
        names = names[: args.max_samples]
    n_images = len(names)
    if not names:
        raise SystemExit("训练划分文件为空")
    split_sha = sha256_of_file(split_file)
    log(f"train images: {n_images} | image_dir: {image_dir} | split: {split_file}")
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    log(f"models: {args.models} | split sha256: {split_sha[:16]}...")

    # 一次性读入训练图像（27000×128×128×3 uint8 ≈ 1.33GB）；GPU 机器 32GB 内存可承受
    imgs_u8 = load_val_images(image_dir, names)
    batch_size = args.batch_size or (64 if device.type == "cuda" else 16)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    combined = {
        "selected_bases": list(args.models),
        "note": "Each model has its own latent file and per-model meta file; "
                "latent files contain float32 tensors already multiplied by scale_factor.",
        "models": {},
    }

    for model_name in args.models:
        t0 = time.time()
        log(f"===== {model_name} =====")
        model, meta = load_stage1(model_name, args.weights_dir.resolve(), device)
        log(f"{model_name}: type={meta['type']} ddconfig={meta['ddconfig']} "
            f"embed_dim={meta['embed_dim']} n_embed={meta['n_embed']}")

        latents = None
        encode_desc = (
            "VQ pre-quantization continuous latent h = quant_conv(encoder(x)) "
            "(official LDM VQModelInterface.encode; quantization happens in decode)"
            if model.kind == "vq" else
            "KL posterior mean (mode), deterministic"
        )
        with torch.inference_mode():
            for start in range(0, n_images, batch_size):
                end = min(start + batch_size, n_images)
                x01 = batch_to_tensor(imgs_u8, start, end, device)
                x = x01 * 2.0 - 1.0
                z = encode_stage2_latent(model, x).detach().float().cpu()
                if latents is None:
                    shape = (n_images, *z.shape[1:])
                    latents = torch.empty(shape, dtype=torch.float32)
                latents[start:end].copy_(z)
                if (start // batch_size) % 20 == 0:
                    log(f"  {model_name}: encoded {end}/{n_images}")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # latents 是在 inference_mode 下构造的 inference tensor，
        # 统计与原地缩放仍放在 inference_mode 内，避免 “Inplace update ... outside InferenceMode” 报错
        with torch.inference_mode():
            z_mean = float(latents.mean().item())
            z_std = float(latents.std(unbiased=True).item())
            if not np.isfinite(z_std) or z_std <= 0:
                raise RuntimeError(f"{model_name}: 非法 z_std={z_std}")
            scale_factor = 1.0 / z_std
            latents.mul_(scale_factor)
            post_scale_std = float(latents.std(unbiased=True).item())

        c, h, w = (int(v) for v in latents.shape[1:])
        if h != w or IMG_SIZE % h != 0:
            raise RuntimeError(f"{model_name}: 非方形/不可整除潜空间 {(c, h, w)}")
        f_down = IMG_SIZE // h
        latent_dim = int(c * h * w)
        compression = (IMG_SIZE * IMG_SIZE * 3) / latent_dim
        slug = model_name.replace("-", "")
        pt_name = f"latents_{slug}_train.pt"
        pt_path = out_dir / pt_name
        torch.save(latents, pt_path)
        file_sha = sha256_of_file(pt_path)

        latent_meta = {
            "model": model_name,
            "model_slug": slug,
            "regularization": meta["type"],
            "f": f_down,
            "z_shape": [c, h, w],
            "latent_dim": latent_dim,
            "compression_ratio": round(compression, 2),
            "num_images": n_images,
            "scale_factor": scale_factor,
            "z_std": z_std,
            "z_mean": z_mean,
            "post_scale_std": post_scale_std,
            "latents_scaled": True,
            "latent_file": pt_name,
            "latent_tensor_shape": [n_images, c, h, w],
            "latent_dtype": "float32",
            "latent_file_sha256": file_sha,
            "split": "train",
            "split_file": "train_split.txt",
            "split_sha256": split_sha,
            "order": "line order of train_split.txt",
            "encode": encode_desc,
            "scale_formula": "scale_factor = 1 / z_std; z_std = std of all elements of all "
                             "training latents (torch.std, unbiased=True)",
            "scale_applied": "z_scaled = z * scale_factor (stored in latent_file)",
            "downstream_note": "Latents in the .pt file are ALREADY multiplied by scale_factor. "
                               "Do not multiply by scale_factor again.",
            "weights": f"weights/stage1/{model_name}",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        meta_name = f"latent_meta_{slug}.json"
        (out_dir / meta_name).write_text(
            json.dumps(latent_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        combined["models"][model_name] = latent_meta
        log(f"{model_name}: latent={c}x{h}x{w} f={f_down} z_shape={latent_meta['z_shape']} "
            f"z_std={z_std:.6f} scale_factor={scale_factor:.6f} "
            f"post_scale_std={post_scale_std:.6f}")
        log(f"{model_name}: saved {pt_path.name} ({pt_path.stat().st_size / 1e6:.1f} MB) "
            f"in {time.time() - t0:.1f}s")
        # 释放前一个模型使用的图像/潜变量之外，不释放 imgs_u8（下一个模型复用）

    (out_dir / "latent_meta.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    log("done: latent_meta.json written")


if __name__ == "__main__":
    main()
