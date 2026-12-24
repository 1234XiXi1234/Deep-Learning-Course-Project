#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""下载 CompVis LDM 官方 Stage 1 预训练自编码器权重（用于任务 2）。

五款官方权重（对应交接文档的 5 个测试对象）：
    kl-f4, vq-f4, kl-f8, vq-f8, vq-f16

用法：
    python download_weights.py --proxy http://127.0.0.1:7890
    python download_weights.py --only kl-f4   # 只下某一个（调试用）

下载目录默认: <本脚本父目录的父目录>/weights/stage1
每个模型下载为 <model>.zip，并解压到 <model>/（通常包含 model.ckpt 与 config.yaml）。
"""
from __future__ import annotations

import argparse
import time
import zipfile
from pathlib import Path

MODELS = {
    "kl-f4": {
        "url": "https://ommer-lab.com/files/latent-diffusion/kl-f4.zip",
        "size": 695_417_379,
    },
    "vq-f4": {
        "url": "https://ommer-lab.com/files/latent-diffusion/vq-f4.zip",
        "size": 696_655_056,
    },
    "kl-f8": {
        "url": "https://ommer-lab.com/files/latent-diffusion/kl-f8.zip",
        "size": 1_008_808_648,
    },
    "vq-f8": {
        "url": "https://ommer-lab.com/files/latent-diffusion/vq-f8.zip",
        "size": 809_904_148,
    },
    # 官方 model zoo: f=16, VQ (Z=16384, d=8)  (README 链接位于 heibox)
    "vq-f16": {
        "url": "https://heibox.uni-heidelberg.de/f/0e42b04e2e904890a9b6/?dl=1",
        "size": 830_288_652,
    },
}


def human(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def download(url: str, dest: Path, size: int, session) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size == size:
        print(f"[skip] {dest.name} 已完整", flush=True)
        return
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    t0, last = time.time(), 0.0
    with session.get(url, headers=headers, stream=True, timeout=120) as r:
        if r.status_code == 416:
            part.replace(dest)
            return
        if have and r.status_code != 206:
            print(f"[warn] {dest.name}: 不支持续传，重新下载", flush=True)
            have, mode = 0, "wb"
        else:
            mode = "ab" if have else "wb"
        r.raise_for_status()
        with open(part, mode) as f:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                have += len(chunk)
                now = time.time()
                if now - last > 5:
                    last = now
                    speed = have / max(now - t0, 1e-6)
                    print(
                        f"  {dest.name}: {human(have)}/{human(size)} "
                        f"({100 * have / max(size, 1):.1f}%) {human(speed)}/s",
                        flush=True,
                    )
    if part.stat().st_size != size:
        raise RuntimeError(
            f"{dest.name} 大小 {part.stat().st_size} != 预期 {size}，请重试"
        )
    part.replace(dest)
    print(f"[done] {dest.name} ({human(dest.stat().st_size)})", flush=True)


def extract(zip_path: Path, out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[skip] 已解压: {out_dir}", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    print(f"[extract] {zip_path.name} -> {out_dir}", flush=True)
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"    {p.relative_to(out_dir)}  ({human(p.stat().st_size)})", flush=True)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    # 脚本位于 ldm-project/stage1_eval/ -> 默认权重放在 diffusion/weights/stage1
    parser.add_argument("--out-dir", type=Path, default=here.parents[1] / "weights" / "stage1")
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()

    import requests

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0 (stage1-weights-downloader)"})
    if args.proxy:
        session.proxies.update({"http": args.proxy, "https": args.proxy})

    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = args.only or list(MODELS)
    for name in names:
        if name not in MODELS:
            raise SystemExit(f"未知模型: {name}，可选: {list(MODELS)}")
        info = MODELS[name]
        zip_path = args.out_dir / f"{name}.zip"
        url = info["url"]
        for attempt in range(1, 5):
            try:
                print(f"=== {name} ===", flush=True)
                download(url, zip_path, info["size"], session)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[error] {name} 第 {attempt}/4 次失败: {e}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(5 * attempt)
        if not args.no_extract:
            extract(zip_path, args.out_dir / name)


if __name__ == "__main__":
    main()
