#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage 1（第一级自编码器）官方预训练权重重建评测脚本。

在 CelebA-HQ 128×128 验证集（默认 3,000 张）上对 CompVis LDM 官方五款
OpenImages 预训练自编码器做纯推理重建评测（不做任何训练/微调）：

    kl-f4, vq-f4, kl-f8, vq-f8, vq-f16

每个模型输出：
    * 下采样因子 f、潜空间 shape [C, H, W]、潜空间维度、像素压缩比
    * PSNR ↑、SSIM ↑、R-FID ↓
    * 单张图像 encode+decode 耗时（batch=1，毫秒）
    * 指定验证集样本的重建 PNG（用于生成局部放大对比图）

实现约定（写进 stage1_results.json，报告里请引用）：
    * 输入输出：Stage 1 输入为 [-1, 1]；重建结果映射到 [0, 1] 后裁剪再做指标。
    * KL-VAE：encode 取后验均值 posterior.mode()（确定性，不采样）。
    * VQ-VAE：encode 经过 quant_conv + vector quantization 后取离散潜变量。
    * PSNR/SSIM：逐图计算后取 3,000 张均值；SSIM 为 11×11 高斯窗(σ=1.5)，
      data_range=1，RGB 三通道平均。
    * R-FID：把原图/重建图 resize 到 299×299，用 torchvision InceptionV3
      (IMAGENET1K_V1) pool3 特征（2048 维）计算 FID（同分布两两比较）。
    * 耗时：GPU 上测量时前后 torch.cuda.synchronize()。

用法（在 GPU 机器上）：
    python ldm-project/stage1_eval/eval_stage1.py --device cuda --batch-size 32

快速自检（少量图片、跳过 FID）：
    python ldm-project/stage1_eval/eval_stage1.py --device cuda \
        --max-samples 32 --skip-fid --models kl-f4

输出（默认写到本脚本所在 stage1_eval/）：
    stage1_results.csv
    stage1_results.json
    samples/<model>/<filename>.png
    samples/gt/<filename>.png
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAMES = ["kl-f4", "vq-f4", "kl-f8", "vq-f8", "vq-f16"]
IMG_SIZE = 128
SCRIPT_DIR = Path(__file__).resolve().parent          # ldm-project/stage1_eval
PROJECT_DIR = SCRIPT_DIR.parent                       # ldm-project
DIFFUSION_DIR = PROJECT_DIR.parent                    # diffusion/


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 读取官方旧版 PyTorch Lightning ckpt 所需的最小 stub
# ---------------------------------------------------------------------------
def install_lightning_stub() -> None:
    """官方 ckpt 的 callbacks 里引用了旧版 ModelCheckpoint；weights_only 加载
    只需要能 unpickle 这个类即可。"""
    if "pytorch_lightning" not in sys.modules:
        pkg = types.ModuleType("pytorch_lightning")
        pkg.__path__ = []
        sys.modules["pytorch_lightning"] = pkg
    if "pytorch_lightning.callbacks" not in sys.modules:
        cbpkg = types.ModuleType("pytorch_lightning.callbacks")
        cbpkg.__path__ = []
        sys.modules["pytorch_lightning.callbacks"] = cbpkg
        sys.modules["pytorch_lightning"].callbacks = cbpkg
    name = "pytorch_lightning.callbacks.model_checkpoint"
    if name in sys.modules:
        return

    class ModelCheckpoint:  # noqa: D401 - 仅用于 unpickle，不参与推理
        pass

    ModelCheckpoint.__module__ = name
    ModelCheckpoint.__qualname__ = "ModelCheckpoint"
    mod = types.ModuleType(name)
    mod.__path__ = []
    mod.ModelCheckpoint = ModelCheckpoint
    sys.modules[name] = mod
    sys.modules["pytorch_lightning.callbacks"].model_checkpoint = mod
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([ModelCheckpoint])


def load_checkpoint(path: Path) -> dict:
    install_lightning_stub()
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as e:  # pragma: no cover - 兼容不同 torch 版本
        log(f"weights_only+mmap 加载失败，改用 weights_only=False: {type(e).__name__}: {e}")
        return torch.load(path, map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# 从 state_dict 推断官方 ddconfig（权重 zip 中只有 model.ckpt，没有 config）
# ---------------------------------------------------------------------------
def infer_config(sd: dict) -> tuple[str, dict, int, int | None]:
    kind = "vq" if "quantize.embedding.weight" in sd else "kl"
    ch = int(sd["encoder.conv_in.weight"].shape[0])
    enc_levels = sorted(
        {int(re.search(r"encoder\.down\.(\d+)", k).group(1))
         for k in sd if re.search(r"encoder\.down\.(\d+)", k)}
    )
    ch_mult, attn_res, nblocks = [], [], []
    for lv in enc_levels:
        blocks = sorted(
            {int(re.search(rf"encoder\.down\.{lv}\.block\.(\d+)", k).group(1))
             for k in sd if re.search(rf"encoder\.down\.{lv}\.block\.(\d+)", k)}
        )
        nblocks.append(len(blocks))
        # conv1 的输出通道数 = 该 level 的 block_out
        outch = int(sd[f"encoder.down.{lv}.block.{blocks[-1]}.conv1.weight"].shape[0])
        ch_mult.append(outch // ch)
        if any(k.startswith(f"encoder.down.{lv}.attn.") for k in sd):
            # 官方所有自编码器训练分辨率均为 256；level i 的空间分辨率 = 256 / 2^i
            attn_res.append(256 // (2 ** lv))
    if len(set(nblocks)) != 1:
        raise ValueError(f"各 level 的 ResBlock 数不一致: {nblocks}")

    if kind == "vq":
        n_embed, embed_dim = (int(v) for v in sd["quantize.embedding.weight"].shape)
        z_channels = int(sd["encoder.conv_out.weight"].shape[0])
    else:
        n_embed = None
        embed_dim = int(sd["post_quant_conv.weight"].shape[0])
        z_channels = int(sd["encoder.conv_out.weight"].shape[0]) // 2

    ddconfig = {
        "double_z": kind == "kl",
        "z_channels": z_channels,
        "resolution": 256,
        "in_channels": int(sd["encoder.conv_in.weight"].shape[1]),
        "out_ch": int(sd["decoder.conv_out.weight"].shape[0]),
        "ch": ch,
        "ch_mult": ch_mult,
        "num_res_blocks": nblocks[0],
        "attn_resolutions": attn_res,
        "dropout": 0.0,
    }
    return kind, ddconfig, embed_dim, n_embed


# ---------------------------------------------------------------------------
# 最小 Stage 1 包装器（只构建 encoder/decoder/量化相关模块，不需要 loss）
# ---------------------------------------------------------------------------
class Stage1Autoencoder(nn.Module):
    def __init__(self, kind: str, ddconfig: dict, embed_dim: int, n_embed: int | None = None):
        super().__init__()
        from ldm.modules.diffusionmodules.model import Encoder, Decoder
        from taming.modules.vqvae.quantize import VectorQuantizer2

        self.kind = kind
        self.embed_dim = embed_dim
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        if kind == "kl":
            self.quant_conv = nn.Conv2d(2 * ddconfig["z_channels"], 2 * embed_dim, 1)
            self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        else:
            if n_embed is None:
                raise ValueError("VQ model needs n_embed")
            self.quant_conv = nn.Conv2d(ddconfig["z_channels"], embed_dim, 1)
            self.post_quant_conv = nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
            self.quantize = VectorQuantizer2(n_embed, embed_dim, beta=0.25)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.quant_conv(self.encoder(x))
        if self.kind == "kl":
            mean, _ = h.chunk(2, dim=1)   # 后验均值（mode），确定性重建
            return mean
        quant, _, _ = self.quantize(h)
        return quant

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(z))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def setup_ldm_paths(third_party: Path) -> None:
    ldm_root = third_party / "latent-diffusion-main"
    for p in (ldm_root, third_party):
        if not p.is_dir():
            raise FileNotFoundError(f"缺少官方 LDM 代码目录: {p}")
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if not (ldm_root / "ldm").is_dir():
        raise FileNotFoundError(f"缺少 {ldm_root / 'ldm'}")
    if not (third_party / "taming").is_dir():
        raise FileNotFoundError(f"缺少 {third_party / 'taming'}")


def load_stage1(model_name: str, weights_dir: Path, device: torch.device):
    ckpt_path = weights_dir / model_name / "model.ckpt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"找不到权重: {ckpt_path}")
    ckpt = load_checkpoint(ckpt_path)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    else:
        sd = ckpt
    kind, ddconfig, embed_dim, n_embed = infer_config(sd)
    model = Stage1Autoencoder(kind, ddconfig, embed_dim, n_embed)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad_unexpected = [k for k in unexpected if not k.startswith("loss.")]
    if missing or bad_unexpected:
        raise RuntimeError(
            f"{model_name}: state_dict 不完全匹配；missing={missing[:10]} "
            f"unexpected(non-loss)={bad_unexpected[:10]}"
        )
    model = model.to(device).eval()
    meta = {
        "type": kind.upper(),
        "ddconfig": ddconfig,
        "embed_dim": embed_dim,
        "n_embed": n_embed,
        "ignored_loss_keys": len(unexpected),
    }
    return model, meta


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_val_images(image_dir: Path, names: list[str]) -> np.ndarray:
    arrs = []
    for name in names:
        p = image_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"找不到图片: {p}")
        with Image.open(p) as im:
            im = im.convert("RGB")
            if im.size != (IMG_SIZE, IMG_SIZE):
                raise ValueError(f"{p.name}: 期望 {IMG_SIZE}×{IMG_SIZE}，实际 {im.size}")
            arrs.append(np.asarray(im, dtype=np.uint8))
    return np.stack(arrs, 0)


def batch_to_tensor(imgs_u8: np.ndarray, start: int, end: int, device: torch.device) -> torch.Tensor:
    """uint8 [N,H,W,C] -> float32 [B,C,H,W] in [0,1]"""
    arr = imgs_u8[start:end].astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device, non_blocking=True)


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def make_ssim_window(device: torch.device, channels: int = 3) -> torch.Tensor:
    size, sigma = 11, 1.5
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] * g[None, :]
    return w.expand(channels, 1, size, size).contiguous()


def ssim_per_image(x: torch.Tensor, y: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """x,y: [B,3,H,W] in [0,1]；返回 [B]。11×11 高斯窗，valid 区域平均。"""
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    g = x.shape[1]
    mu_x = F.conv2d(x, window, padding=0, groups=g)
    mu_y = F.conv2d(y, window, padding=0, groups=g)
    sigma_x = F.conv2d(x * x, window, padding=0, groups=g) - mu_x * mu_x
    sigma_y = F.conv2d(y * y, window, padding=0, groups=g) - mu_y * mu_y
    sigma_xy = F.conv2d(x * y, window, padding=0, groups=g) - mu_x * mu_y
    num = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    den = (mu_x * mu_x + mu_y * mu_y + C1) * (sigma_x + sigma_y + C2)
    return (num / den).mean(dim=(1, 2, 3))


def compute_fid(feats_real: np.ndarray, feats_fake: np.ndarray) -> float:
    from scipy.linalg import sqrtm
    f1 = np.asarray(feats_real, dtype=np.float64)
    f2 = np.asarray(feats_fake, dtype=np.float64)
    mu1, mu2 = f1.mean(0), f2.mean(0)
    sigma1 = np.cov(f1, rowvar=False)
    sigma2 = np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    covmean = sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


# ---------------------------------------------------------------------------
# InceptionV3 FID 特征
# ---------------------------------------------------------------------------
def build_inception(device: torch.device, torch_home: Path):
    os.environ["TORCH_HOME"] = str(torch_home)
    torch_home.mkdir(parents=True, exist_ok=True)
    from torchvision.models import inception_v3
    try:
        from torchvision.models import Inception_V3_Weights
        weights = Inception_V3_Weights.IMAGENET1K_V1
        model = inception_v3(weights=weights, transform_input=False, aux_logits=True)
    except Exception as e:  # 兼容旧版本 torchvision
        log(f"新版 torchvision weights 加载失败，尝试 pretrained=True: {e}")
        model = inception_v3(pretrained=True, transform_input=False)
    model.fc = nn.Identity()
    model.eval().to(device)
    return model


INCEPTION_MEAN = (0.485, 0.456, 0.406)
INCEPTION_STD = (0.229, 0.224, 0.225)


def inception_features(imgs01: torch.Tensor, inception, device: torch.device) -> np.ndarray:
    """imgs01: [B,3,128,128] float in [0,1] -> [B,2048] numpy float32."""
    mean = torch.tensor(INCEPTION_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(INCEPTION_STD, device=device).view(1, 3, 1, 1)
    x = F.interpolate(imgs01, size=(299, 299), mode="bilinear", align_corners=False)
    x = (x - mean) / std
    with torch.inference_mode():
        feats = inception(x)
    return feats.float().cpu().numpy()


# ---------------------------------------------------------------------------
# 其他工具
# ---------------------------------------------------------------------------
def measure_ms_per_image(model, x: torch.Tensor, device: torch.device,
                         warmup: int, iters: int) -> float:
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    return float(np.mean(times) * 1000.0)


def save_png(arr_hwc01: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr_hwc01, 0.0, 1.0)
    Image.fromarray((arr * 255.0 + 0.5).astype(np.uint8), mode="RGB").save(path)


def parse_indices(s: str) -> list[int]:
    return [int(v) for v in s.replace(" ", "").split(",") if v != ""]


CSV_FIELDS = [
    "model", "type", "f", "latent_shape", "latent_dim", "compression_ratio",
    "psnr", "psnr_std", "ssim", "ssim_std", "rfid", "ms_per_image",
    "n_images", "device",
]


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 官方预训练自编码器重建评测")
    parser.add_argument("--data-root", type=Path, default=PROJECT_DIR / "data",
                        help="包含 val_split.txt 的目录（默认 ldm-project/data）")
    parser.add_argument("--split-file", type=Path, default=None,
                        help="默认 <data-root>/val_split.txt")
    parser.add_argument("--image-dir", type=Path, default=None,
                        help="128×128 图片目录；默认自动查找 data/celebahq_128 或 diffusion/celebahq_128")
    parser.add_argument("--weights-dir", type=Path, default=DIFFUSION_DIR / "weights" / "stage1")
    parser.add_argument("--third-party", type=Path, default=DIFFUSION_DIR / "third_party",
                        help="包含 latent-diffusion-main/ 与 taming/ 的目录")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="只用前 N 张验证图（0=全部 3000 张，正式评测请用 0）")
    parser.add_argument("--sample-indices", default="0,2,4,9,13,16",
                        help="需要保存重建 PNG 的验证集索引（逗号分隔）")
    parser.add_argument("--skip-fid", action="store_true")
    parser.add_argument("--speed-warmup", type=int, default=5)
    parser.add_argument("--speed-iters", type=int, default=20)
    parser.add_argument("--threads", type=int, default=0, help="仅 CPU 有效")
    parser.add_argument("--torch-home", type=Path,
                        default=DIFFUSION_DIR / "weights" / "torch_cache")
    parser.add_argument("--proxy", default=None, help="需要时设置 HTTP(S)_PROXY 下载 Inception 权重")
    args = parser.parse_args()

    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else (args.device if args.device != "auto" else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("指定了 cuda 但当前 torch.cuda.is_available() 为 False")
    if device.type == "cpu" and args.threads:
        torch.set_num_threads(args.threads)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    setup_ldm_paths(args.third_party.resolve())

    data_root = args.data_root.resolve()
    split_file = (args.split_file or data_root / "val_split.txt").resolve()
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
    if n_images == 0:
        raise SystemExit("验证集为空")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    sample_indices = [i for i in parse_indices(args.sample_indices) if 0 <= i < n_images]
    log(f"data: {image_dir} | {n_images} images | split: {split_file}")
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    log(f"models: {args.models} | batch_size: {args.batch_size} | skip_fid: {args.skip_fid}")

    imgs_u8 = load_val_images(image_dir, names)
    for i in sample_indices:
        save_png(imgs_u8[i].astype(np.float32) / 255.0,
                 samples_dir / "gt" / names[i])

    # ---- Inception + 真实图片特征（只算一次）----
    inception = None
    real_feats = None
    if not args.skip_fid:
        log("loading InceptionV3 (torchvision pretrained) ...")
        inception = build_inception(device, args.torch_home.resolve())
        batch_size = args.batch_size or (32 if device.type == "cuda" else 8)
        feats = []
        for start in range(0, n_images, batch_size):
            end = min(start + batch_size, n_images)
            x01 = batch_to_tensor(imgs_u8, start, end, device)
            feats.append(inception_features(x01, inception, device))
        real_feats = np.concatenate(feats, 0)

    batch_size = args.batch_size or (32 if device.type == "cuda" else 8)
    device_name = (f"cuda: {torch.cuda.get_device_name(0)}" if device.type == "cuda" else "cpu")
    rows: list[dict] = []
    details = {
        "dataset": {
            "name": "CelebA-HQ", "split": "val", "n_images": n_images,
            "image_size": [IMG_SIZE, IMG_SIZE], "image_dir": str(image_dir),
            "split_file": str(split_file),
        },
        "device": device_name,
        "batch_size": batch_size,
        "torch": torch.__version__,
        "eval_protocol": {
            "input_range": "[-1, 1]",
            "kl_latent": "posterior mean (mode), deterministic",
            "recon_metric_range": "[0, 1], clipped",
            "psnr": "per-image RGB MSE, data_range=1",
            "ssim": "11x11 Gaussian window sigma=1.5, data_range=1, channel mean",
            "rfid": "FID between real and recon using torchvision InceptionV3 "
                     "(IMAGENET1K_V1) pool3 2048-d features, input resized to 299x299",
            "speed": "batch=1 encode+decode, milliseconds/image, mean",
        },
        "models": {},
        "fid_enabled": not args.skip_fid,
        "sample_indices": sample_indices,
    }

    for model_name in args.models:
        log(f"===== {model_name} =====")
        model, meta = load_stage1(model_name, args.weights_dir.resolve(), device)
        log(f"{model_name}: type={meta['type']} ddconfig={meta['ddconfig']} "
            f"embed_dim={meta['embed_dim']} n_embed={meta['n_embed']}")

        x1 = (batch_to_tensor(imgs_u8, 0, 1, device) * 2.0 - 1.0)
        ms = measure_ms_per_image(model, x1, device, args.speed_warmup, args.speed_iters)
        with torch.inference_mode():
            z = model.encode(x1)
        latent_shape = [int(v) for v in z.shape[1:]]
        latent_dim = int(np.prod(latent_shape))
        c, h, w = latent_shape
        if h != w or IMG_SIZE % h != 0:
            raise RuntimeError(f"{model_name}: 非方形/不可整除的潜空间 {latent_shape}")
        f_down = IMG_SIZE // h
        compression = (IMG_SIZE * IMG_SIZE * 3) / latent_dim
        log(f"{model_name}: latent={c}x{h}x{w}, f={f_down}, compression={compression:.2f}x, "
            f"ms/img(batch1)={ms:.3f}")

        ssim_window = make_ssim_window(device, 3)
        psnrs: list[float] = []
        ssims: list[float] = []
        recon_feats: list[np.ndarray] = []
        sample_set = set(sample_indices)
        saved_samples: dict[int, np.ndarray] = {}
        t0 = time.time()

        for start in range(0, n_images, batch_size):
            end = min(start + batch_size, n_images)
            ref01 = batch_to_tensor(imgs_u8, start, end, device)
            x = ref01 * 2.0 - 1.0
            with torch.inference_mode():
                rec = model(x)
                rec01 = ((rec + 1.0) / 2.0).clamp(0.0, 1.0)
                mse = ((rec01 - ref01) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
                psnr = 10.0 * torch.log10(1.0 / mse)
                ssim = ssim_per_image(rec01, ref01, ssim_window)
                psnrs.extend(psnr.float().cpu().tolist())
                ssims.extend(ssim.float().cpu().tolist())
                if inception is not None:
                    recon_feats.append(inception_features(rec01, inception, device))
            for j in range(end - start):
                gi = start + j
                if gi in sample_set:
                    saved_samples[gi] = rec01[j].permute(1, 2, 0).detach().float().cpu().numpy()
            if (start // batch_size) % 10 == 0:
                log(f"  {model_name}: {end}/{n_images}")

        for gi, arr in saved_samples.items():
            save_png(arr, samples_dir / model_name / names[gi])

        rfid = None
        if inception is not None:
            fake_feats = np.concatenate(recon_feats, 0)
            log(f"{model_name}: computing FID ...")
            rfid = compute_fid(real_feats, fake_feats)

        row = {
            "model": model_name,
            "type": meta["type"],
            "f": f_down,
            "latent_shape": f"{c}x{h}x{w}",
            "latent_dim": latent_dim,
            "compression_ratio": round(compression, 2),
            "psnr": round(float(np.mean(psnrs)), 4),
            "psnr_std": round(float(np.std(psnrs)), 4),
            "ssim": round(float(np.mean(ssims)), 4),
            "ssim_std": round(float(np.std(ssims)), 4),
            "rfid": "" if rfid is None else round(rfid, 4),
            "ms_per_image": round(ms, 3),
            "n_images": n_images,
            "device": device_name,
        }
        rows.append(row)
        details["models"][model_name] = {**meta, **row}
        write_csv(out_dir / "stage1_results.csv", rows)
        (out_dir / "stage1_results.json").write_text(
            json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"{model_name}: PSNR={row['psnr']:.4f} SSIM={row['ssim']:.4f} "
            f"R-FID={row['rfid']} time={time.time() - t0:.1f}s")
        del model, x1, z
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    log("done")
    write_csv(out_dir / "stage1_results.csv", rows)


if __name__ == "__main__":
    main()
