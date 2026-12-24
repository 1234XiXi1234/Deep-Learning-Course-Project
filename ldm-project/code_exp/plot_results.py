#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate clean, publication-grade PPT figures from all experiment JSONs & PNGs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 220


def plot_compression_comparison(out_dir: Path, fig_dir: Path) -> None:
    runs = [
        ("Pixel-DDPM (f=1, 16.8 GB)", out_dir / "pixel_ddpm_base" / "metrics.json", "#d62728", "s"),
        ("LDM-4 (vq-f4, 4.2 GB)", out_dir / "ldm4_vqf4_base" / "metrics.json", "#1f77b4", "o"),
        ("LDM-8 (vq-f8, 3.0 GB)", out_dir / "ldm8_vqf8_base" / "metrics.json", "#2ca02c", "^"),
    ]
    loaded = []
    for label, p, col, mk in runs:
        if p.is_file():
            loaded.append((label, json.loads(p.read_text(encoding="utf-8")), col, mk))
    if not loaded:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for label, d, col, mk in loaded:
        steps = [e["step"] / 1000.0 for e in d["eval_log"]]
        mins = [e["train_wall_sec"] / 60.0 for e in d["eval_log"]]
        fids = [e["fid"] for e in d["eval_log"]]
        axes[0].plot(steps, fids, marker=mk, lw=2.3, ms=6, color=col,
                     label=f"{label} [{d['n_params']/1e6:.1f}M]")
        axes[1].plot(mins, fids, marker=mk, lw=2.3, ms=6, color=col, label=label)

    # Annotate equal-wall-clock (~67 min) advantage on right panel
    axes[1].axvline(67.5, color="#666666", ls="--", lw=1.2, alpha=0.75)
    axes[1].text(70.5, 118, "Same ~67 min compute:\nPixel-DDPM: FID 46.9 (20k)\nLDM-4: FID 18.0 (60k)",
                 fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="#fff8e6", ec="#cc9900", alpha=0.92))

    axes[0].set_xlabel("Training Steps (×1k)", fontsize=10.5)
    axes[0].set_ylabel("FID ↓ (DDIM-50)", fontsize=10.5)
    axes[0].set_title("FID vs. Training Steps (LDM Fig. 6 Analogue)", fontsize=11.5, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.8, loc="upper right")

    axes[1].set_xlabel("A800 Wall-Clock Training Time (Minutes)", fontsize=10.5)
    axes[1].set_ylabel("FID ↓ (DDIM-50)", fontsize=10.5)
    axes[1].set_title("FID vs. Compute Time (LDM App. Fig. 17 Analogue)", fontsize=11.5, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.8, loc="center right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp1_pixel_vs_ldm.png", bbox_inches="tight")
    plt.close(fig)


def plot_faces_compare(out_dir: Path, fig_dir: Path) -> None:
    panels = [
        ("Pixel-DDPM @ 20k\n(67 min, Same Compute)\nFID@1k = 46.9",
         out_dir / "pixel_ddpm_base" / "samples" / "step_020000_grid16.png"),
        ("Pixel-DDPM @ 60k\n(201 min, 3× Compute)\nFID@3k = 30.7",
         out_dir / "pixel_ddpm_base" / "samples" / "step_060000_grid16.png"),
        ("LDM-8 (vq-f8) @ 60k\n(53 min, 3.0 GB VRAM)\nFID@3k = 16.6",
         out_dir / "ldm8_vqf8_base" / "samples" / "step_060000_grid16.png"),
        ("LDM-4 + All 3 Improvements\n(DPM++ 20s + FT-GAN Dec)\nFID@3k = 15.85 | 122.8 img/s",
         out_dir / "decoder_finetune_gan" / "gen_ftgan_decoder_grid16.png"),
    ]
    if not all(p.is_file() for _, p in panels):
        return

    fig, axes = plt.subplots(1, 4, figsize=(14.4, 4.4))
    for ax, (title, p) in zip(axes, panels):
        im = Image.open(p)
        ax.imshow(im)
        ax.set_title(title, fontsize=9.8, fontweight="bold", pad=8)
        ax.axis("off")
    fig.suptitle("Visual Quality Comparison on 128×128 CelebA-HQ (Matched ~65M U-Net)",
                 fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(fig_dir / "fig_exp1_faces_compare.png", bbox_inches="tight")
    plt.close(fig)


def plot_minsnr_comparison(out_dir: Path, fig_dir: Path) -> None:
    p_base = out_dir / "ldm4_vqf4_base" / "metrics.json"
    p_snr = out_dir / "ldm4_vqf4_minsnr5" / "metrics.json"
    if not (p_base.is_file() and p_snr.is_file()):
        return
    d_base = json.loads(p_base.read_text(encoding="utf-8"))
    d_snr = json.loads(p_snr.read_text(encoding="utf-8"))

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    sb = [e["step"] / 1000.0 for e in d_base["eval_log"]]
    fb = [e["fid"] for e in d_base["eval_log"]]
    ss = [e["step"] / 1000.0 for e in d_snr["eval_log"]]
    fs = [e["fid"] for e in d_snr["eval_log"]]
    ax.plot(sb, fb, marker="o", lw=2.3, ms=6.5, color="#1f77b4", label="LDM-4 Vanilla Eq.(2)")
    ax.plot(ss, fs, marker="D", lw=2.3, ms=6.0, color="#ff7f0e", label="LDM-4 + Min-SNR-5 (ICCV 2023)")

    # Staggered clean value labels
    base_offsets = {5.0: (6, 8), 10.0: (-4, -14), 20.0: (0, 8), 40.0: (0, 8), 60.0: (-8, 9)}
    snr_offsets = {5.0: (6, -14), 10.0: (6, 8), 20.0: (0, -14), 40.0: (0, -14), 60.0: (-8, -15)}
    for x, y in zip(sb, fb):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                    xytext=base_offsets.get(x, (0, 8)), ha="center", fontsize=8.8, color="#1f77b4", fontweight="bold")
    for x, y in zip(ss, fs):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points",
                    xytext=snr_offsets.get(x, (0, -14)), ha="center", fontsize=8.8, color="#d95f02", fontweight="bold")

    ax.annotate("5k early convergence:\n-4.05 FID", xy=(5.0, 46.83), xytext=(15.5, 46.0),
                arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.2),
                fontsize=8.8, bbox=dict(boxstyle="round,pad=0.3", fc="#fff4e6", ec="#d95f02", alpha=0.95))

    ax.set_ylim(13.5, 56.0)
    ax.set_xlim(2.0, 64.0)
    ax.set_xlabel("Training Steps (×1k)", fontsize=10.5)
    ax.set_ylabel("FID ↓ (DDIM-50; 1k @ 5–40k, 3k @ 60k)", fontsize=10.0)
    ax.set_title("Improvement 1: Min-SNR-γ Loss Weighting Convergence", fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp2_minsnr_convergence.png", bbox_inches="tight")
    plt.close(fig)


def plot_sampler_pareto(out_dir: Path, fig_dir: Path) -> None:
    p = out_dir / "sampler_benchmark" / "sampler_benchmark.json"
    if not p.is_file():
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    curves = d["sampler_curves"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    styles = {
        "ddpm": ("DDPM", "#d62728", "s"),
        "ddim": ("DDIM (LDM Paper)", "#1f77b4", "o"),
        "dpmsolver++": ("DPM-Solver++ (NeurIPS 2022)", "#2ca02c", "D"),
    }
    # Hand-tuned offsets on right panel so ZERO text overlaps
    offsets = {
        ("ddpm", 10): (6, -3),
        ("ddpm", 20): (-22, 6),
        ("ddpm", 50): (-20, 7),
        ("ddpm", 100): (-22, 7),
        ("ddpm", 250): (-10, 9),
        ("ddim", 10): (6, 3),
        ("ddim", 20): (-20, 7),
        ("ddim", 50): (-14, 7),
        ("ddim", 100): (-14, 7),
        ("ddim", 200): (-12, -14),
        ("dpmsolver++", 10): (-8, -14),
        ("dpmsolver++", 20): (5, -13),
        ("dpmsolver++", 50): (4, -14),
        ("dpmsolver++", 100): (4, -14),
    }

    for key, (label, col, mk) in styles.items():
        pts = sorted([r for r in curves if r["sampler"] == key], key=lambda r: r["steps"])
        if not pts:
            continue
        steps = [r["steps"] for r in pts]
        tputs = [r["throughput_img_s"] for r in pts]
        fids = [r["fid"] for r in pts]
        axes[0].plot(steps, fids, marker=mk, lw=2.3, ms=6, color=col, label=label)
        axes[1].plot(tputs, fids, marker=mk, lw=2.3, ms=6, color=col, label=label)
        for r in pts:
            dx, dy = offsets.get((key, r["steps"]), (5, 4))
            axes[1].annotate(f"{r['steps']}s", (r["throughput_img_s"], r["fid"]),
                             textcoords="offset points", xytext=(dx, dy),
                             fontsize=8.2, color=col, fontweight="bold")

    axes[0].set_xscale("log")
    axes[0].set_xticks([10, 20, 50, 100, 200, 250])
    axes[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].set_xlabel("Sampling Steps (NFE)", fontsize=10.5)
    axes[0].set_ylabel("FID@3k ↓", fontsize=10.5)
    axes[0].set_title("FID vs. Sampling Steps (Zero Retraining)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylim(12.5, 60.0)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9.2)

    axes[1].set_xlabel("Sampling Throughput (images / sec on A800) ↑", fontsize=10.5)
    axes[1].set_ylabel("FID@3k ↓", fontsize=10.5)
    axes[1].set_title("Speed–Quality Pareto Frontier (LDM Fig. 7 Analogue)", fontsize=11.5, fontweight="bold")
    axes[1].set_ylim(12.5, 60.0)
    axes[1].set_xlim(0, 222)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9.2, loc="upper left")

    axes[1].annotate("DPM-Solver++ 20 steps:\nFID 17.17 @ 122.8 img/s\n(2.4× faster than DDIM-50!)",
                     xy=(122.78, 17.6), xytext=(12, 37.5),
                     arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.4, connectionstyle="arc3,rad=0.12"),
                     fontsize=8.6, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.38", fc="#eefbe8", ec="#2ca02c", alpha=0.96))

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp3_sampler_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # Labeled 3x4 visual matrix
    mpath = out_dir / "sampler_benchmark" / "matrix_3x4_face0.png"
    if mpath.is_file():
        im = Image.open(mpath)
        fig, ax = plt.subplots(figsize=(6.8, 5.4))
        ax.imshow(im)
        ax.set_xticks([64 + i * 128 for i in range(4)])
        ax.set_xticklabels(["10 steps", "20 steps", "50 steps", "100 steps"], fontsize=11, fontweight="bold")
        ax.set_yticks([64 + i * 128 for i in range(3)])
        ax.set_yticklabels(["DDPM", "DDIM", "DPM-Solver++"], fontsize=11, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_title("Fixed-Seed Sampling Comparison (Same LDM-4 Weights)", fontsize=12, fontweight="bold", pad=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp3_sampler_matrix_labeled.png", bbox_inches="tight")
        plt.close(fig)

    # Labeled 4x7 denoising trajectory
    tpath = out_dir / "sampler_benchmark" / "fig_denoising_trajectory.png"
    if tpath.is_file():
        im = Image.open(tpath)
        fig, ax = plt.subplots(figsize=(10.5, 6.2))
        ax.imshow(im)
        col_labels = ["t=1000\n(Noise)", "t≈820\n(Step 9)", "t≈660\n(Step 17)", "t≈480\n(Step 26)",
                      "t≈300\n(Step 35)", "t≈140\n(Step 43)", "t=0\n(Step 50)"]
        ax.set_xticks([64 + i * 128 for i in range(7)])
        ax.set_xticklabels(col_labels, fontsize=9.8, fontweight="bold")
        ax.set_yticks([64 + i * 128 for i in range(4)])
        ax.set_yticklabels([f"Sample #{i+1}" for i in range(4)], fontsize=10, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_title("Latent-Space Reverse Denoising Trajectory (LDM-4 + vq-f4 Decoder, DDIM-50)",
                     fontsize=11.8, fontweight="bold", pad=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp3_denoising_trajectory_labeled.png", bbox_inches="tight")
        plt.close(fig)


def plot_decoder_finetune(out_dir: Path, fig_dir: Path) -> None:
    p_l1 = out_dir / "decoder_finetune" / "decoder_ft_metrics.json"
    p_gan = out_dir / "decoder_finetune_gan" / "decoder_ft_gan_metrics.json"
    if not (p_l1.is_file() and p_gan.is_file()):
        return
    d_l1 = json.loads(p_l1.read_text(encoding="utf-8"))
    d_gan = json.loads(p_gan.read_text(encoding="utf-8"))

    base = d_gan["baseline_val_recon"]
    l1_best_ep = d_l1["epochs"][-1]  # Epoch 8: PSNR=31.458, SSIM=0.9247, R-FID=6.298
    gan_best = d_gan["best_ft_val_recon"]  # Epoch 6: PSNR=30.530, SSIM=0.9123, R-FID=5.613
    gen = d_gan["dropin_generation_eval"]  # Orig=16.945 -> FT-GAN=15.847

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Left panel: 3-way Perception-Distortion ablation (PSNR vs R-FID)
    names = ["Official vq-f4\n(OpenImages)", "Decoder-FT\n(L1 + VGG Only)", "Decoder-FT\n(L1 + VGG + PatchGAN)"]
    psnrs = [base["psnr"], l1_best_ep["psnr"], gan_best["psnr"]]
    rfids = [base["rfid"], l1_best_ep["rfid"], gan_best["rfid"]]

    x = np.arange(len(names))
    w = 0.34
    ax1 = axes[0]
    ax2 = ax1.twinx()

    b1 = ax1.bar(x - w / 2, psnrs, w, color="#2b7bba", edgecolor="#1b4f72", lw=0.8, label="Val PSNR (dB) ↑")
    b2 = ax2.bar(x + w / 2, rfids, w, color="#e67e22", edgecolor="#935116", lw=0.8, label="Val R-FID ↓")
    # Highlight winning PatchGAN R-FID bar with subtle green fill & thick border
    b2[2].set_facecolor("#2ca02c")
    b2[2].set_edgecolor("#145a32")
    b2[2].set_linewidth(1.4)

    ax1.set_ylim(28.0, 32.7)
    ax2.set_ylim(4.5, 7.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("Val PSNR (dB) ↑", color="#2b7bba", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Val R-FID ↓", color="#b95c00", fontsize=10.5, fontweight="bold")
    ax1.set_title("Perception–Distortion Ablation (Frozen Encoder & Codebook)", fontsize=10.8, fontweight="bold")
    ax1.grid(True, axis="y", alpha=0.25)

    for bar in b1:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color="#1b4f72")
    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        col_txt = "#145a32" if idx_b == 2 else "#935116"
        suffix = " ★" if idx_b == 2 else ""
        ax2.annotate(f"{h:.2f}{suffix}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color=col_txt)

    h1, l1_lbl = ax1.get_legend_handles_labels()
    h2, l2_lbl = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1_lbl + l2_lbl, loc="upper left", fontsize=8.5)

    # Right panel: Drop-in Generation Upgrade (Zero Stage-2 Retraining)
    labels = ["Val R-FID ↓\n(3k Real Faces)", "Drop-in Gen FID ↓\n(3k LDM-4 Latents, 20s)"]
    orig_v = [base["rfid"], gen["orig_decoder_fid"]]
    ft_v = [gan_best["rfid"], gen["ft_decoder_fid"]]
    x2 = np.arange(len(labels))
    b3 = axes[1].bar(x2 - w / 2, orig_v, w, label="Official vq-f4 Decoder", color="#7f7f7f")
    b4 = axes[1].bar(x2 + w / 2, ft_v, w, label="PatchGAN Finetuned Decoder\n(16 min, Zero U-Net Retrain)", color="#2ca02c")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(labels, fontsize=10.0, fontweight="bold")
    axes[1].set_ylabel("FID ↓ (Lower is Better)", fontsize=10.5)
    axes[1].set_ylim(0, 20.5)
    axes[1].set_title("Improvement 3: Drop-in Decoder Upgrade (Same Latents)", fontsize=11.0, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.8, loc="upper left")

    for bar in b3:
        h = bar.get_height()
        axes[1].annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9.5, fontweight="bold")
    deltas = [gan_best["rfid"] - base["rfid"], gen["ft_decoder_fid"] - gen["orig_decoder_fid"]]
    for bar, dv in zip(b4, deltas):
        h = bar.get_height()
        axes[1].annotate(f"{h:.2f}\n({dv:+.2f})", (bar.get_x() + bar.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9.0, fontweight="bold", color="#1b7837")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp4_decoder_finetune.png", bbox_inches="tight")
    plt.close(fig)

    # Visual comparison panel for Decoder-FT-GAN (Val recon + Drop-in Gen pairs)
    p_val = out_dir / "decoder_finetune_gan" / "val_recon_gt_orig_ftgan.png"
    p_gen = out_dir / "decoder_finetune_gan" / "gen_pairs_orig_vs_ftgan.png"
    if p_val.is_file() and p_gen.is_file():
        im_val = Image.open(p_val)
        # Crop first 4 rows (height = 4*128 = 512, width = 3*128 = 384) to match square gen_pairs (512x512)
        im_val_top4 = im_val.crop((0, 0, im_val.width, 512))
        im_gen = Image.open(p_gen)

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), gridspec_kw={"width_ratios": [3, 4]})
        axes[0].imshow(im_val_top4)
        axes[0].set_xticks([64, 192, 320])
        axes[0].set_xticklabels(["Ground Truth", "Official vq-f4", "FT-GAN Dec"], fontsize=9.8, fontweight="bold")
        axes[0].set_yticks([])
        axes[0].tick_params(length=0)
        axes[0].set_title("Val Reconstruction (+1.00 dB PSNR, R-FID -0.17)", fontsize=10.5, fontweight="bold", pad=8)

        axes[1].imshow(im_gen)
        axes[1].set_xticks([64, 192, 320, 448])
        axes[1].set_xticklabels(["Orig Dec", "FT-GAN Dec", "Orig Dec", "FT-GAN Dec"], fontsize=9.5, fontweight="bold")
        axes[1].set_yticks([])
        axes[1].tick_params(length=0)
        axes[1].set_title("Drop-in Same-Latent Generation (Gen FID 16.94 → 15.85)", fontsize=10.5, fontweight="bold", pad=8)

        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp4_decoder_visual_compare.png", bbox_inches="tight")
        plt.close(fig)


def plot_end_to_end_summary(out_dir: Path, fig_dir: Path) -> None:
    """Cumulative end-to-end summary chart: Pixel-DDPM -> LDM-4 -> +Min-SNR-5 -> +DPM++ 20s -> +FT-GAN Dec."""
    stages = [
        "Pixel-DDPM\n(60k, DDIM-50)\n201m | 15 img/s",
        "LDM-4 Vanilla\n(60k, DDIM-50)\n68m | 50 img/s",
        "+ Imp.1: Min-SNR-5\n(60k, DDIM-50)\n67m | 51 img/s",
        "+ Imp.2: DPM++ 20s\n(Zero Retrain)\n67m | 123 img/s",
        "+ Imp.3: FT-GAN Dec\n(Zero U-Net Retrain)\n+16m | 123 img/s",
    ]
    fids = [30.7089, 18.0304, 17.6917, 16.9446, 15.8471]
    colors = ["#d62728", "#4c78a8", "#f58518", "#54a24b", "#1b7837"]

    fig, ax = plt.subplots(figsize=(10.8, 4.5))
    x = np.arange(len(stages))
    bars = ax.bar(x, fids, width=0.56, color=colors, edgecolor="#222222", linewidth=0.8)

    for i, (bar, v) in enumerate(zip(bars, fids)):
        delta_txt = "" if i == 0 else f"\n({v - fids[i - 1]:+.2f})"
        ax.annotate(f"{v:.2f}{delta_txt}", (bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9.4, fontweight="bold",
                    color="#1b7837" if i == len(fids) - 1 else "#222222")

    ax.annotate("Total Gain vs. Pixel-DDPM:\n"
                "• FID: 30.71 → 15.85 (−14.86)\n"
                "• Train Speed: 3.0× faster\n"
                "• Train VRAM: 4.0× lower\n"
                "• Sample Speed: 8.2× faster",
                xy=(3.70, 15.85), xytext=(1.95, 24.5),
                arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.6, connectionstyle="arc3,rad=-0.08"),
                fontsize=9.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.45", fc="#eefbe8", ec="#1b7837", alpha=0.96))

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("FID@3k ↓ (CelebA-HQ 128×128)", fontsize=10.5)
    ax.set_ylim(0, 36.5)
    ax.set_title("End-to-End Cumulative Improvement Roadmap (Matched ~65M U-Net)", fontsize=12.0, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp5_end_to_end_summary.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    fig_dir = out_dir / "ppt_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_compression_comparison(out_dir, fig_dir)
    plot_faces_compare(out_dir, fig_dir)
    plot_minsnr_comparison(out_dir, fig_dir)
    plot_sampler_pareto(out_dir, fig_dir)
    plot_decoder_finetune(out_dir, fig_dir)
    plot_end_to_end_summary(out_dir, fig_dir)
    print("Generated PPT figures in:", fig_dir)
    for p in sorted(fig_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
