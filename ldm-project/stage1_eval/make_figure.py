#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""根据 eval_stage1.py 保存的样张重建图生成 Stage 1 定性对比图。

生成：
    fig_stage1_zoom_compare.png   眼睛/睫毛与头发局部放大对比（3 张验证图 × 5 款模型 + 原图）
    fig_stage1_full_compare.png   完整人脸重建对比（带裁剪切框标记）

用法：
    python make_figure.py
（默认读取同目录 samples/，输出到同目录）
"""
from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
MODELS = ["kl-f4", "vq-f4", "kl-f8", "vq-f8", "vq-f16"]
COLS = ["GT (orig)"] + MODELS

# 选定的 3 张验证集图片（val_split 索引 2 / 4 / 9），裁剪框为 128×128 坐标 (x0, y0, x1, y1)
SAMPLES = [
    {"name": "imgHQ00030.png", "eye": (32, 42, 100, 78), "hair": (0, 0, 64, 48)},
    {"name": "imgHQ00038.png", "eye": (26, 42, 94, 78), "hair": (76, 0, 128, 39)},
    {"name": "imgHQ00072.png", "eye": (34, 42, 102, 78), "hair": (80, 0, 128, 48)},
]

TITLE = "Stage 1 Reconstruction: Local Detail Comparison (CelebA-HQ 128×128)"
FULL_TITLE = "Stage 1 Reconstruction: Full Faces (CelebA-HQ 128×128)"


def load_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates += [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\msyhbd.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    else:
        candidates += [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\msyh.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    candidates.append(
        str(SCRIPT_DIR.parent.parent / "third_party" / "latent-diffusion-main" / "data" / "DejaVuSans.ttf")
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def load_sample(samples_dir: Path, model: str, name: str) -> Image.Image:
    sub = "gt" if model is None else model
    p = samples_dir / sub / name
    if not p.is_file():
        raise FileNotFoundError(p)
    with Image.open(p) as im:
        return im.convert("RGB")


def draw_zoom_figure(samples_dir: Path, out_path: Path) -> None:
    cell_w = 280
    label_w = 220
    margin = 16
    gap = 4
    title_h = 46
    header_h = 36
    footnote_h = 26
    font_title = load_font(28, bold=True)
    font_header = load_font(21, bold=True)
    font_label = load_font(17)
    font_foot = load_font(14)

    # 每个样本两块：eye/eyelash、hair；按裁剪长宽比计算显示高度
    row_specs = []
    for s in SAMPLES:
        for region, label in (("eye", "Eyes / eyelashes"), ("hair", "Hair")):
            x0, y0, x1, y1 = s[region]
            row_specs.append((s, region, label, cell_w * (y1 - y0) / (x1 - x0)))

    total_w = margin + label_w + 3 * gap + 6 * cell_w + margin
    total_h = margin + title_h + header_h + sum(round(h) + gap for _, _, _, h in row_specs) + footnote_h + margin
    canvas = Image.new("RGB", (total_w, total_h), "white")
    d = ImageDraw.Draw(canvas)

    d.text((margin, margin), TITLE, fill=(0, 0, 0), font=font_title)
    y = margin + title_h
    # 列标题
    for c, name in enumerate(COLS):
        cx = margin + label_w + c * (cell_w + gap)
        d.text((cx + 4, y + 2), name, fill=(0, 0, 0), font=font_header)
    y += header_h
    d.line([(margin, y - 2), (total_w - margin, y - 2)], fill=(180, 180, 180), width=1)

    for s, region, label, h in row_specs:
        ch = round(h)
        name = s["name"]
        x0, y0, x1, y1 = s[region]
        # 行标签
        d.text((margin, y + ch // 2 - 20), name, fill=(0, 0, 0), font=font_label)
        d.text((margin, y + ch // 2 + 2), label, fill=(80, 80, 80), font=font_label)
        for c, col in enumerate(COLS):
            im = load_sample(samples_dir, None if c == 0 else col, name)
            crop = im.crop((x0, y0, x1, y1)).resize((cell_w, ch), Image.Resampling.LANCZOS)
            cx = margin + label_w + c * (cell_w + gap)
            canvas.paste(crop, (cx, y))
        y += ch + gap

    d.line([(margin, y + 2), (total_w - margin, y + 2)], fill=(180, 180, 180), width=1)
    foot = ("Official CompVis OpenImages Stage 1 weights; KL uses posterior mean. "
            "Crops are enlarged for visibility; images were not resized before cropping.")
    d.text((margin, y + 6), foot, fill=(110, 110, 110), font=font_foot)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"saved {out_path} ({canvas.size[0]}x{canvas.size[1]})")


def draw_box(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], color, width=3) -> None:
    x0, y0, x1, y1 = box
    d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=color, width=width)


def draw_full_figure(samples_dir: Path, out_path: Path) -> None:
    cell = 200
    label_w = 220
    margin = 16
    gap = 4
    title_h = 46
    header_h = 36
    footnote_h = 28
    font_title = load_font(28, bold=True)
    font_header = load_font(21, bold=True)
    font_label = load_font(18)
    font_foot = load_font(14)

    total_w = margin + label_w + 3 * gap + 6 * cell + margin
    total_h = margin + title_h + header_h + len(SAMPLES) * (cell + gap) + footnote_h + margin
    canvas = Image.new("RGB", (total_w, total_h), "white")
    d = ImageDraw.Draw(canvas)
    d.text((margin, margin), FULL_TITLE, fill=(0, 0, 0), font=font_title)
    y = margin + title_h
    for c, name in enumerate(COLS):
        cx = margin + label_w + c * (cell + gap)
        d.text((cx + 4, y + 2), name, fill=(0, 0, 0), font=font_header)
    y += header_h
    d.line([(margin, y - 2), (total_w - margin, y - 2)], fill=(180, 180, 180), width=1)

    scale = cell / 128.0
    for s in SAMPLES:
        name = s["name"]
        d.text((margin, y + cell // 2 - 24), name, fill=(0, 0, 0), font=font_label)
        d.text((margin, y + cell // 2), "full face", fill=(80, 80, 80), font=font_label)
        for c, col in enumerate(COLS):
            im = load_sample(samples_dir, None if c == 0 else col, name)
            im = im.resize((cell, cell), Image.Resampling.LANCZOS)
            cx = margin + label_w + c * (cell + gap)
            canvas.paste(im, (cx, y))
            if c == 0:
                # 在 GT 上标出眼睛/睫毛（绿色）与头发（橙色）裁剪框
                for region, color in (("eye", (0, 170, 0)), ("hair", (230, 120, 0))):
                    x0, y0, x1, y1 = s[region]
                    draw_box(d, (cx + int(x0 * scale), y + int(y0 * scale),
                                 cx + int(x1 * scale), y + int(y1 * scale)), color, width=3)
        y += cell + gap

    d.line([(margin, y + 2), (total_w - margin, y + 2)], fill=(180, 180, 180), width=1)
    foot = "Green box = eye/eyelash zoom region; orange box = hair zoom region."
    d.text((margin, y + 6), foot, fill=(110, 110, 110), font=font_foot)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"saved {out_path} ({canvas.size[0]}x{canvas.size[1]})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, default=SCRIPT_DIR / "samples")
    parser.add_argument("--out-dir", type=Path, default=SCRIPT_DIR)
    args = parser.parse_args()
    draw_zoom_figure(args.samples_dir, args.out_dir / "fig_stage1_zoom_compare.png")
    draw_full_figure(args.samples_dir, args.out_dir / "fig_stage1_full_compare.png")


if __name__ == "__main__":
    main()
