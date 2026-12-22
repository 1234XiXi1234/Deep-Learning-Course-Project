#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全组统一数据加载器：CelebA-HQ 128x128。

严格约定
--------
* 图像目录:  <data_root>/celebahq_128/            (30,000 张 128x128 RGB PNG)
* 划分文件:  <data_root>/train_split.txt          (27,000 行文件名)
             <data_root>/val_split.txt            (3,000 行文件名)
* 输出张量:  torch.float32, 形状 [3, 128, 128]
* 像素范围:  严格 [-1, 1]
             x = uint8 / 127.5 - 1.0   (0 -> -1, 255 -> +1)

用法
----
    from dataset import CelebAHQ128, build_dataloader

    ds = CelebAHQ128("D:/ldm-project/data", split="train")
    x = ds[0]                       # [3, 128, 128], float32, [-1, 1]

    loader = build_dataloader("D:/ldm-project/data", split="train",
                              batch_size=32, num_workers=4)
    for batch in loader:            # batch: [B, 3, 128, 128]
        ...

    # 需要图片路径时（例如 Stage 1 重建评测）:
    ds = CelebAHQ128("D:/ldm-project/data", split="val", return_path=True)
    x, path = ds[0]

自检
----
    python dataset.py --data-root D:/ldm-project/data
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMG_SIZE = 128
NORMALIZATION = "x = uint8 / 127.5 - 1.0 => strictly in [-1, 1]"


def _open_rgb(path: Path, size: int = IMG_SIZE) -> Image.Image:
    """读取 RGB 图像；非 128x128 时做中心裁剪 + LANCZOS 缩放兜底。"""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (size, size):
            w, h = im.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            im = im.crop((left, top, left + side, top + side))
            im = im.resize((size, size), Image.Resampling.LANCZOS)
    return im


def load_image(path: str | Path, size: int = IMG_SIZE) -> torch.Tensor:
    """读取单张图并归一化到 [-1, 1]，返回 float32 张量 [3, size, size]。"""
    im = _open_rgb(Path(path), size)
    arr = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    arr = np.ascontiguousarray(arr.transpose(2, 0, 1))
    return torch.from_numpy(arr)


class CelebAHQ128(Dataset):
    """CelebA-HQ 128x128 数据集，输出范围严格为 [-1, 1]。

    Parameters
    ----------
    data_root : 数据根目录（包含 celebahq_128/ 与 train_split.txt / val_split.txt）
    split     : "train" 或 "val"（兼容 "valid" / "validation" / "test" -> val）
    transform : 可选，对 [-1, 1] 张量做额外变换（默认 None）
    return_path : 为 True 时返回 (tensor, 图片路径字符串)
    verify_files : 为 True 时初始化阶段检查每个文件是否存在
    """

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        transform=None,
        return_path: bool = False,
        verify_files: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = {"valid": "val", "validation": "val", "test": "val"}.get(split, split)
        self.image_dir = self.data_root / "celebahq_128"
        split_file = self.data_root / f"{self.split}_split.txt"
        if not split_file.is_file():
            raise FileNotFoundError(
                f"找不到划分文件 {split_file}（split={split!r}）；"
                "请先运行 prepare_data.py 生成数据与划分。"
            )
        self.filenames = [
            line.strip()
            for line in split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not self.filenames:
            raise ValueError(f"划分文件为空: {split_file}")
        if verify_files:
            missing = [
                name for name in self.filenames if not (self.image_dir / name).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} 张图片缺失，例如 {self.image_dir / missing[0]}"
                )
        self.transform = transform
        self.return_path = return_path

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int):
        path = self.image_dir / self.filenames[index]
        x = load_image(path)
        if self.transform is not None:
            x = self.transform(x)
        if self.return_path:
            return x, str(path)
        return x


def build_dataloader(
    data_root: str | Path,
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle: bool | None = None,
    **loader_kwargs,
) -> DataLoader:
    """构造 DataLoader；默认 train 打乱、val 不打乱。"""
    ds = CelebAHQ128(data_root, split=split)
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        **loader_kwargs,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CelebAHQ128 数据加载器自检")
    parser.add_argument(
        "--data-root", default=str(Path(__file__).resolve().parent / "data")
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--n", type=int, default=8)
    args = parser.parse_args()

    ds = CelebAHQ128(args.data_root, split=args.split, verify_files=True)
    xs = torch.stack([ds[i] for i in range(min(args.n, len(ds)))])
    print(f"split={args.split} | size={len(ds)}")
    print(f"sample batch: {tuple(xs.shape)} | dtype={xs.dtype}")
    print(
        "min/max/mean/std: "
        f"{xs.min().item():.4f} / {xs.max().item():.4f} / "
        f"{xs.mean().item():.4f} / {xs.std().item():.4f}"
    )
    assert xs.min().item() >= -1.0 and xs.max().item() <= 1.0, "像素范围超出 [-1, 1]"
    assert tuple(xs.shape[1:]) == (3, IMG_SIZE, IMG_SIZE)

    loader = build_dataloader(
        args.data_root, split=args.split, batch_size=4, num_workers=0, shuffle=False
    )
    batch = next(iter(loader))
    print(
        f"dataloader batch: {tuple(batch.shape)} | dtype={batch.dtype} | "
        f"range=[{batch.min().item():.4f}, {batch.max().item():.4f}]"
    )
    print("OK: 输出严格位于 [-1, 1]")
