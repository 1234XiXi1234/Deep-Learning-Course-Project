#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全组统一评测工具：PSNR / SSIM / FID / 生成速度与显存。

提供的标准接口（任务 3 交付）：
    calc_recon_metrics(real_dir, recon_dir) -> dict(psnr, ssim, rfid, n_images)
        对 real_dir / recon_dir 中同名图片逐对计算 PSNR、SSIM，并计算 real vs recon 的 R-FID。

    calc_gen_fid(real_dir, fake_dir) -> float
        计算真实图片集与生成/重建图片集之间的 FID。

    measure_speed_vram(fn) -> dict
        统一记录一次可调用对象（通常是一次前向或生成）的峰值显存（GB）与吞吐（samples/sec）。
        用法：
            from eval_metrics import measure_speed_vram
            stats = measure_speed_vram(lambda: model(batch), samples_per_call=batch.shape[0])

统一口径（与 stage1 评测脚本一致）：
    * PSNR：逐图 RGB MSE，data_range=1（图片按 [0,1] 读入）。
    * SSIM：11×11 高斯窗（σ=1.5），data_range=1，RGB 三通道平均，valid 区域。
    * FID：图片（按原尺寸或 128×128）bilinear resize 到 299×299，用 torchvision
      InceptionV3 (IMAGENET1K_V1) 的 pool3 特征（2048 维）计算 FID。
    * 默认 device="auto"：有 CUDA 用 GPU，否则 CPU。CPU 上可用但 FID 较慢。

命令行：
    python eval_metrics.py recon --real-dir REAL --recon-dir RECON
    python eval_metrics.py fid   --real-dir REAL --fake-dir FAKE
可选 --device cuda / cpu / auto、--batch-size、--torch-home。
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
INCEPTION_MEAN = (0.485, 0.456, 0.406)
INCEPTION_STD = (0.229, 0.224, 0.225)


def _resolve_device(device="auto") -> torch.device:
    if isinstance(device, torch.device):
        dev = device
    elif str(device).lower() == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求了 cuda，但 torch.cuda.is_available() 为 False")
    return dev


def _list_images(directory) -> list[Path]:
    d = Path(directory)
    if not d.is_dir():
        raise FileNotFoundError(f"目录不存在: {d}")
    files = sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if not files:
        raise FileNotFoundError(f"目录中没有图片: {d}")
    return files


def _image_to_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _load_batch(files: list[Path], start: int, end: int) -> torch.Tensor:
    imgs = []
    for p in files[start:end]:
        with Image.open(p) as im:
            imgs.append(_image_to_tensor(im))
    shapes = {tuple(t.shape) for t in imgs}
    if len(shapes) != 1:
        raise ValueError(f"同一个 batch 内图片尺寸不一致: {sorted(shapes)}")
    return torch.stack(imgs, 0)


# ---------------------------------------------------------------------------
# PSNR / SSIM
# ---------------------------------------------------------------------------
def _make_ssim_window(device: torch.device, channels: int = 3,
                      size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] * g[None, :]
    return w.expand(channels, 1, size, size).contiguous()


def _ssim_per_image(x: torch.Tensor, y: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """x,y: [B,3,H,W] in [0,1]；返回 [B]。"""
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


# ---------------------------------------------------------------------------
# Inception / FID
# ---------------------------------------------------------------------------
def _build_inception(device: torch.device, torch_home=None):
    if torch_home is not None:
        os.environ["TORCH_HOME"] = str(torch_home)
        Path(torch_home).mkdir(parents=True, exist_ok=True)
    from torchvision.models import inception_v3
    try:
        from torchvision.models import Inception_V3_Weights
        weights = Inception_V3_Weights.IMAGENET1K_V1
        model = inception_v3(weights=weights, transform_input=False, aux_logits=True)
    except Exception:
        model = inception_v3(pretrained=True, transform_input=False)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    return model


def _inception_features(files: list[Path], model, device: torch.device,
                        batch_size: int = 32, verbose: bool = False) -> np.ndarray:
    mean = torch.tensor(INCEPTION_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(INCEPTION_STD, device=device).view(1, 3, 1, 1)
    feats = []
    n = len(files)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = _load_batch(files, start, end).to(device, non_blocking=True)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        with torch.inference_mode():
            f = model(x)
        feats.append(f.float().cpu().numpy())
        if verbose and (start // batch_size) % 10 == 0:
            print(f"    Inception features {end}/{n}", flush=True)
    return np.concatenate(feats, 0)


def _fid_from_features(feats_real: np.ndarray, feats_fake: np.ndarray) -> float:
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


def calc_gen_fid(real_dir, fake_dir, *, device="auto", batch_size: int = 32,
                 torch_home=None, verbose: bool = False) -> float:
    """计算 real_dir 与 fake_dir 两组图片的 FID（InceptionV3 pool3 特征）。"""
    real_files = _list_images(real_dir)
    fake_files = _list_images(fake_dir)
    if len(real_files) < 2 or len(fake_files) < 2:
        raise ValueError("FID 至少需要每组 2 张图片")
    dev = _resolve_device(device)
    if verbose:
        print(f"FID: {len(real_files)} real vs {len(fake_files)} fake; device={dev}", flush=True)
    inception = _build_inception(dev, torch_home)
    fr = _inception_features(real_files, inception, dev, batch_size, verbose)
    ff = _inception_features(fake_files, inception, dev, batch_size, verbose)
    return _fid_from_features(fr, ff)


# ---------------------------------------------------------------------------
# 重建指标
# ---------------------------------------------------------------------------
def calc_recon_metrics(real_dir, recon_dir, *, device="auto", batch_size: int = 32,
                       torch_home=None, skip_fid: bool = False,
                       verbose: bool = False) -> dict:
    """对 real_dir 与 recon_dir 同名图片计算 PSNR、SSIM、R-FID。"""
    real_files = _list_images(real_dir)
    recon_files = _list_images(recon_dir)
    real_map = {p.name: p for p in real_files}
    recon_map = {p.name: p for p in recon_files}
    if set(real_map) != set(recon_map):
        missing = sorted(set(real_map) - set(recon_map))[:5]
        extra = sorted(set(recon_map) - set(real_map))[:5]
        raise ValueError(
            f"real_dir 与 recon_dir 文件名不一致（缺少 {len(set(real_map)-set(recon_map))}，"
            f"多出 {len(set(recon_map)-set(real_map))}；示例 missing={missing}, extra={extra}）"
        )
    names = sorted(real_map)
    pairs = [(real_map[n], recon_map[n]) for n in names]
    dev = _resolve_device(device)
    window = _make_ssim_window(dev, 3)
    psnr_values, ssim_values = [], []
    n = len(pairs)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        real = _load_batch([p[0] for p in pairs], start, end).to(dev, non_blocking=True)
        rec = _load_batch([p[1] for p in pairs], start, end).to(dev, non_blocking=True)
        if real.shape != rec.shape:
            raise ValueError(f"图片尺寸不一致: real={tuple(real.shape)}, recon={tuple(rec.shape)}")
        if real.shape[-2] < 11 or real.shape[-1] < 11:
            raise ValueError(f"SSIM 需要至少 11×11 的图片，实际 {tuple(real.shape)}")
        with torch.inference_mode():
            mse = ((rec - real) ** 2).mean(dim=(1, 2, 3)).clamp_min(1e-12)
            psnr_values.extend((10.0 * torch.log10(1.0 / mse)).cpu().tolist())
            ssim_values.extend(_ssim_per_image(rec, real, window).cpu().tolist())
        if verbose and (start // batch_size) % 10 == 0:
            print(f"SSIM/PSNR {end}/{n}", flush=True)
    rfid = None
    if not skip_fid:
        rfid = calc_gen_fid(real_dir, recon_dir, device=dev, batch_size=batch_size,
                            torch_home=torch_home, verbose=verbose)
    return {
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "rfid": rfid,
        "n_images": n,
    }


# ---------------------------------------------------------------------------
# 速度 / 显存
# ---------------------------------------------------------------------------
def _infer_batch_size(output, depth: int = 0) -> int | None:
    if depth > 4:
        return None
    if isinstance(output, torch.Tensor):
        return int(output.shape[0]) if output.dim() >= 1 else None
    if isinstance(output, (list, tuple)):
        for v in output:
            n = _infer_batch_size(v, depth + 1)
            if n is not None:
                return n
        return None
    if isinstance(output, dict):
        for v in output.values():
            n = _infer_batch_size(v, depth + 1)
            if n is not None:
                return n
    return None


def measure_speed_vram(fn, *, warmup: int = 5, iters: int = 20,
                       samples_per_call: int | None = None) -> dict:
    """统一记录峰值显存（GB）与吞吐（samples/sec）。

    fn: 无参数可调用对象，执行一次前向/生成并返回 batch 结果（Tensor 或包含 Tensor 的结构）。
        batch 大小会自动从返回值的第 0 维读取；若无法推断请传 samples_per_call。
    注意：
        * 在有 CUDA 时用 `torch.cuda.max_memory_allocated()` 统计峰值（GB），
          在 warmup 后 reset_peak_memory_stats()；显存包含已加载在 GPU 上的模型。
        * 计时前后做 cuda synchronize，吞吐为 samples_per_call * iters / elapsed。
        * 吞吐只统计 fn 调用时间，不包含数据加载。
    """
    if not callable(fn):
        raise TypeError("fn 必须是 callable")
    if iters < 1:
        raise ValueError("iters 必须 >= 1")
    if warmup < 0:
        raise ValueError("warmup 必须 >= 0")
    use_cuda = torch.cuda.is_available()
    out = None
    with torch.inference_mode():
        for _ in range(warmup):
            out = fn()
        if use_cuda:
            torch.cuda.synchronize()
        out = None
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
        if use_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    if samples_per_call is None:
        samples_per_call = _infer_batch_size(out)
    if not samples_per_call:
        raise ValueError("无法从 fn 返回值推断 batch 大小，请传 samples_per_call=...")
    n_total = int(samples_per_call) * iters
    peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 3 if use_cuda else None
    peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 3 if use_cuda else None
    return {
        "peak_vram_gb": peak_alloc,
        "peak_vram_reserved_gb": peak_reserved,
        "samples_per_sec": n_total / elapsed,
        "ms_per_sample": elapsed / n_total * 1000.0,
        "seconds_per_call": elapsed / iters,
        "n_samples_per_call": int(samples_per_call),
        "iters": iters,
        "device": "cuda" if use_cuda else "cpu",
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _main() -> None:
    parser = argparse.ArgumentParser(description="全组统一评测：PSNR/SSIM/R-FID")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("recon", help="计算重建指标")
    pr.add_argument("--real-dir", required=True)
    pr.add_argument("--recon-dir", required=True)
    pr.add_argument("--device", default="auto")
    pr.add_argument("--batch-size", type=int, default=32)
    pr.add_argument("--torch-home", default=None)
    pr.add_argument("--skip-fid", action="store_true")
    pr.add_argument("--verbose", action="store_true")

    pf = sub.add_parser("fid", help="计算生成 FID")
    pf.add_argument("--real-dir", required=True)
    pf.add_argument("--fake-dir", required=True)
    pf.add_argument("--device", default="auto")
    pf.add_argument("--batch-size", type=int, default=32)
    pf.add_argument("--torch-home", default=None)
    pf.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    if args.cmd == "recon":
        res = calc_recon_metrics(
            args.real_dir, args.recon_dir, device=args.device,
            batch_size=args.batch_size, torch_home=args.torch_home,
            skip_fid=args.skip_fid, verbose=args.verbose)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "fid":
        fid = calc_gen_fid(
            args.real_dir, args.fake_dir, device=args.device,
            batch_size=args.batch_size, torch_home=args.torch_home,
            verbose=args.verbose)
        print(json.dumps({"fid": fid, "n_real": len(_list_images(args.real_dir)),
                          "n_fake": len(_list_images(args.fake_dir))},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
