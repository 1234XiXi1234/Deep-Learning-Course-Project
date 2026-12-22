#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""CelebA-HQ 数据准备脚本（LDM 项目 · 模块一 任务 1）。

数据来源
--------
tkarras/progressive_growing_of_gans 仓库本身不直接托管 30,000 张图片，官方发布的是
需要 CelebA 原始图 + 27.6GB deltas 才能重建的脚本。本脚本使用 Hugging Face 上
"bitmind/celeb-a-hq" 镜像（30,000 张 1024x1024，经校验与原版一致的 CelebA-HQ），
省去重建流程。原始 CelebA-HQ 为 CC BY-NC 4.0（仅限非商业用途）。

处理流程
--------
1. 下载 6 个 parquet 分片（约 2.76 GB）。
2. 读取每张图 -> RGB -> 中心裁剪为正方形 -> LANCZOS 缩放到 128x128 -> 保存 PNG。
3. 固定随机种子（默认 42）打乱 30,000 张，生成 27,000 / 3,000 的固定划分。
4. 写出 data_meta.json（来源、参数、划分文件 SHA256）。

用法
----
    python prepare_data.py                    # 下载 + 处理 + 划分
    python prepare_data.py --skip-download    # 原始 parquet 已存在时只做处理
    python prepare_data.py --download-only    # 只下载原始数据
    python prepare_data.py --proxy http://127.0.0.1:7890   # 需要代理时

输出（默认位于本脚本同级的 data/ 下）
--------------------------------------
    data/raw_celebahq/data/train-*.parquet   # 原始分片（约 2.76 GB）
    data/celebahq_128/imgHQ00000.png ...     # 30,000 张 128x128 PNG
    data/train_split.txt                     # 27,000 行文件名
    data/val_split.txt                       # 3,000 行文件名
    data/filenames.txt                       # 30,000 行文件名（按编号顺序）
    data/data_meta.json                      # 元信息
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------------------
# 数据源配置
# ---------------------------------------------------------------------------
HF_REPO = "bitmind/celeb-a-hq"
HF_FILES = [
    "data/train-00000-of-00006.parquet",
    "data/train-00001-of-00006.parquet",
    "data/train-00002-of-00006.parquet",
    "data/train-00003-of-00006.parquet",
    "data/train-00004-of-00006.parquet",
    "data/train-00005-of-00006.parquet",
]
# 精确字节数（来自 HF API），用于断点续传与完整性校验
HF_SIZES = {
    "data/train-00000-of-00006.parquet": 472603669,
    "data/train-00001-of-00006.parquet": 440697913,
    "data/train-00002-of-00006.parquet": 426558314,
    "data/train-00003-of-00006.parquet": 410349880,
    "data/train-00004-of-00006.parquet": 493137805,
    "data/train-00005-of-00006.parquet": 516646206,
}
EXPECTED_TOTAL = 30_000
SCRIPT_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 下载
# ---------------------------------------------------------------------------
def _human(n: float) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def download_file(url: str, dest: Path, expected_size: int | None, session) -> None:
    """支持断点续传的下载；文件名写 .part，完整后再改名。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        print(f"[skip] {dest.name} 已完整 ({_human(dest.stat().st_size)})")
        return

    headers = {}
    have = 0
    if part.exists():
        have = part.stat().st_size
        if expected_size is not None and have >= expected_size:
            part.replace(dest)
            print(f"[done] {dest.name} 已存在完整文件")
            return
        headers["Range"] = f"bytes={have}-"

    t0 = time.time()
    mode = "ab" if have else "wb"
    with session.get(url, headers=headers, stream=True, timeout=120, allow_redirects=True) as r:
        if r.status_code == 416:  # 已下载完
            part.replace(dest)
            return
        if have and r.status_code != 206:
            # 服务端不支持续传，重新开始
            print(f"[warn] {dest.name} 服务端不支持断点续传，重新下载")
            mode, have = "wb", 0
        r.raise_for_status()
        total = expected_size or (have + int(r.headers.get("Content-Length", 0) or 0))
        last = 0.0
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
                        f"  {dest.name}: {_human(have)}/{_human(total)} "
                        f"({100.0 * have / max(total, 1):.1f}%) {_human(speed)}/s",
                        flush=True,
                    )
    if expected_size is not None and part.stat().st_size != expected_size:
        print(f"[warn] {dest.name} 大小 {part.stat().st_size} != 预期 {expected_size}")
    part.replace(dest)
    print(f"[done] {dest.name} ({_human(dest.stat().st_size)})", flush=True)


def download_all(raw_dir: Path, proxy: str | None, sizes: dict[str, int], endpoint: str) -> None:
    import requests

    session = requests.Session()
    if proxy:
        session.proxies.update({"http": proxy, "https": proxy})
    session.headers.update({"User-Agent": "ldm-project-data-prep/1.0"})
    base = endpoint.rstrip("/")
    for rel in HF_FILES:
        dest = raw_dir / rel
        url = f"{base}/datasets/{HF_REPO}/resolve/main/{rel}?download=true"
        size = sizes.get(rel)
        for attempt in range(1, 5):
            try:
                download_file(url, dest, size, session)
                break
            except Exception as e:  # noqa: BLE001
                print(f"[error] 下载 {rel} 失败（第 {attempt}/4 次）: {e}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(5 * attempt)


# ---------------------------------------------------------------------------
# 图像处理
# ---------------------------------------------------------------------------
def process_one(args: tuple[int, bytes, str, int]) -> int:
    """解码 -> 中心裁剪 -> 缩放 -> 保存 PNG。返回序号。"""
    idx, img_bytes, out_path, size = args
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    img.save(out_path, format="PNG")
    return idx


def iter_parquet_images(raw_files: list[Path]):
    """按分片顺序逐张产出原始图片字节。"""
    import pyarrow.parquet as pq

    for path in raw_files:
        pf = pq.ParquetFile(path)
        schema_names = pf.schema_arrow.names
        if "image" in schema_names:
            col = "image"
        else:
            col = schema_names[0]
        for batch in pf.iter_batches(batch_size=256, columns=[col]):
            column = batch.column(0)
            for i in range(batch.num_rows):
                val = column[i].as_py()
                if isinstance(val, dict):
                    val = val.get("bytes") or val.get("data")
                if not val:
                    raise RuntimeError(f"空图像数据：{path} 行 {i}")
                yield val


def process_all(raw_dir: Path, out_dir: Path, size: int, workers: int) -> int:
    raw_files = [raw_dir / rel for rel in HF_FILES]
    missing = [str(p) for p in raw_files if not p.exists()]
    if missing:
        raise FileNotFoundError("缺少原始 parquet：\n" + "\n".join(missing))

    img_dir = out_dir / "celebahq_128"
    img_dir.mkdir(parents=True, exist_ok=True)

    tasks = (
        (idx, img_bytes, str(img_dir / f"imgHQ{idx:05d}.png"), size)
        for idx, img_bytes in enumerate(iter_parquet_images(raw_files))
    )

    t0 = time.time()
    count = 0
    last = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done_idx in pool.map(process_one, tasks, chunksize=16):
            count += 1
            now = time.time()
            if now - last >= 10:
                last = now
                print(
                    f"  已处理 {count} 张 ({count / max(now - t0, 1e-6):.0f} 张/秒)",
                    flush=True,
                )

    expected = len(HF_FILES)
    print(f"共处理 {count} 张 -> {img_dir}", flush=True)
    if count != EXPECTED_TOTAL:
        print(f"[warn] 实际 {count} 张，不等于预期的 {EXPECTED_TOTAL} 张", flush=True)
    return count


# ---------------------------------------------------------------------------
# 划分与校验
# ---------------------------------------------------------------------------
def make_splits(out_dir: Path, n_images: int, val_size: int, seed: int) -> dict:
    names = [f"imgHQ{i:05d}.png" for i in range(n_images)]
    rng = random.Random(seed)
    order = list(range(n_images))
    rng.shuffle(order)
    if not (0 < val_size < n_images):
        raise ValueError("val_size 必须在 (0, n_images) 内")
    val_idx = sorted(order[:val_size])
    train_idx = sorted(order[val_size:])
    train_names = [names[i] for i in train_idx]
    val_names = [names[i] for i in val_idx]
    assert not (set(train_names) & set(val_names))
    assert len(train_names) + len(val_names) == n_images

    (out_dir / "train_split.txt").write_text("\n".join(train_names) + "\n", encoding="utf-8")
    (out_dir / "val_split.txt").write_text("\n".join(val_names) + "\n", encoding="utf-8")
    (out_dir / "filenames.txt").write_text("\n".join(names) + "\n", encoding="utf-8")

    def sha256_of(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    return {
        "train": len(train_names),
        "val": len(val_names),
        "seed": seed,
        "train_split_sha256": sha256_of(out_dir / "train_split.txt"),
        "val_split_sha256": sha256_of(out_dir / "val_split.txt"),
    }


def verify_images(img_dir: Path, n_images: int, size: int, workers: int) -> None:
    """检查 30,000 张 PNG 均为 size x size RGB（仅读文件头，速度快）。"""
    from concurrent.futures import ThreadPoolExecutor

    def check(idx: int) -> None:
        p = img_dir / f"imgHQ{idx:05d}.png"
        if not p.exists():
            raise FileNotFoundError(str(p))
        with Image.open(p) as im:
            if im.size != (size, size) or im.mode != "RGB":
                raise ValueError(f"{p.name}: size={im.size}, mode={im.mode}")

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(check, range(n_images)))
    print(f"[verify] {n_images} 张图片均为 {size}x{size} RGB PNG", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CelebA-HQ -> 128x128 数据管线")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR / "data")
    parser.add_argument("--raw-dir", type=Path, default=None, help="默认 <out-dir>/raw_celebahq")
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--val-size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 4)))
    parser.add_argument("--proxy", type=str, default=None)
    parser.add_argument(
        "--endpoint",
        type=str,
        default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    if args.proxy:
        os.environ["HTTP_PROXY"] = args.proxy
        os.environ["HTTPS_PROXY"] = args.proxy

    out_dir = args.out_dir.resolve()
    raw_dir = (args.raw_dir or out_dir / "raw_celebahq").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 每个分片的大小（来自 HF API，用于断点完整性判断）
    sizes = dict(HF_SIZES)
    print(f"预期分片大小：{len(sizes)} 个", flush=True)

    if not args.skip_download:
        download_all(raw_dir, args.proxy, sizes, args.endpoint)
    if args.download_only:
        return

    n = process_all(raw_dir, out_dir, args.size, args.workers)
    split_info = make_splits(out_dir, n, args.val_size, args.seed)
    if not args.skip_verify:
        verify_images(out_dir / "celebahq_128", n, args.size, args.workers)

    meta = {
        "name": "celebahq_128",
        "num_images": n,
        "image_dir": "celebahq_128",
        "image_size": [args.size, args.size],
        "channels": 3,
        "format": "PNG",
        "preprocess": "RGB; center-crop to square; PIL LANCZOS resize",
        "source_dataset": HF_REPO,
        "source_url": f"https://huggingface.co/datasets/{HF_REPO}",
        "upstream": "tkarras/progressive_growing_of_gans (CelebA-HQ, 30,000 x 1024x1024, CC BY-NC 4.0)",
        "license": "CC BY-NC 4.0 (non-commercial)",
        "split": split_info,
        "pixel_normalization": "[-1, 1] via dataset.py (x/127.5 - 1)",
        "generated_by": "prepare_data.py",
    }
    (out_dir / "data_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
