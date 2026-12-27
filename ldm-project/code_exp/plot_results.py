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

    # Annotate equal-actual-time (~68 min) advantage on right panel
    axes[1].axvline(68.0, color="#666666", ls="--", lw=1.2, alpha=0.75)
    axes[1].text(71.5, 114, "At ~68 min actual time:\nLDM-4 finishes 60k (FID@3k 18.0)\nPixel-DDPM only reaches 20k",
                 fontsize=8.5, bbox=dict(boxstyle="round,pad=0.35", fc="#fff8e6", ec="#cc9900", alpha=0.92))

    axes[0].set_xlabel("Training Steps (×1k)", fontsize=10.5)
    axes[0].set_ylabel("FID ↓ (DDIM-50)", fontsize=10.5)
    axes[0].set_title("FID vs. Training Steps (LDM Fig. 6 Analogue)", fontsize=11.5, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.8, loc="upper right")

    axes[1].set_xlabel("A800 Actual Training Time (Minutes)", fontsize=10.5)
    axes[1].set_ylabel("FID ↓ (DDIM-50)", fontsize=10.5)
    axes[1].set_title("FID vs. Compute Time (LDM App. Fig. 17 Analogue)", fontsize=11.5, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.8, loc="center right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp1_pixel_vs_ldm.png", bbox_inches="tight")
    plt.close(fig)


def plot_faces_compare(out_dir: Path, fig_dir: Path) -> None:
    panels = [
        ("Pixel-DDPM @ 20k\n(67 min, Same Compute)\nEarly Stage (Not Converged)",
         out_dir / "pixel_ddpm_base" / "samples" / "step_020000_grid16.png"),
        ("Pixel-DDPM @ 60k\n(201 min, 3× Compute)\nFID@3k = 30.7",
         out_dir / "pixel_ddpm_base" / "samples" / "step_060000_grid16.png"),
        ("LDM-8 (vq-f8) @ 60k\n(53 min, 3.0 GB VRAM)\nFID@3k = 16.6",
         out_dir / "ldm8_vqf8_base" / "samples" / "step_060000_grid16.png"),
        ("LDM-4 (vq-f4) @ 60k Baseline\n(68 min, 4.2 GB VRAM)\nFID@3k = 18.0 | 50.9 img/s",
         out_dir / "ldm4_vqf4_base" / "samples" / "step_060000_grid16.png"),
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


def plot_faces_60k_3col(out_dir: Path, fig_dir: Path) -> None:
    """Dedicated 3-column 60k baseline visual comparison for P03 (FID vs. human perception)."""
    panels = [
        ("Pixel-DDPM @ 60k\n(201 min, 16.8 GB VRAM)\nFID@3k = 30.7 | Precision = 0.608",
         out_dir / "pixel_ddpm_base" / "samples" / "step_060000_grid16.png"),
        ("LDM-8 (vq-f8) @ 60k\n(53 min, 3.0 GB VRAM)\nFID@3k = 16.6 | Recall = 0.512",
         out_dir / "ldm8_vqf8_base" / "samples" / "step_060000_grid16.png"),
        ("LDM-4 (vq-f4) @ 60k Baseline\n(68 min, 4.2 GB VRAM)\nFID@3k = 18.0 | Precision = 0.723",
         out_dir / "ldm4_vqf4_base" / "samples" / "step_060000_grid16.png"),
    ]
    if not all(p.is_file() for _, p in panels):
        return

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.85))
    for ax, (title, p) in zip(axes, panels):
        im = Image.open(p)
        ax.imshow(im)
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=8)
        ax.axis("off")
    fig.suptitle("Visual Quality vs. Metrics on 128×128 CelebA-HQ (All Models @ 60k Steps, ~65M U-Net)",
                 fontsize=13.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(fig_dir / "fig_exp1_faces_60k_3col.png", bbox_inches="tight")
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
    ax.plot(sb, fb, marker="o", lw=2.3, ms=6.5, color="#1f77b4", label="LDM-4 (Eq. 2)")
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
    ax.set_ylabel("FID ↓ (DDIM-50)", fontsize=10.5)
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
    axes[1].set_title("Speed vs. Quality Trade-Off (LDM Fig. 7 Analogue)", fontsize=11.5, fontweight="bold")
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
        "LDM-4\n(60k, DDIM-50)\n68m | 50 img/s",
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


def plot_t2i_results(out_dir: Path, fig_dir: Path) -> None:
    t2i_dir = out_dir / "ldm4_t2i_clip"
    p_m = t2i_dir / "t2i_metrics.json"
    if not p_m.is_file():
        return
    d = json.loads(p_m.read_text(encoding="utf-8"))

    # 1. CFG Scale Sweep Curve (FID@3k vs CLIP Score)
    sweep = d.get("cfg_sweep", [])
    if sweep:
        scales = [r["cfg_scale"] for r in sweep]
        fids = [r["fid"] for r in sweep]
        clips = [r["clip_score"] for r in sweep]
        real_clip = d.get("real_val_clip_score", None)

        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
        ax0, ax1 = axes

        ax0.plot(scales, fids, "o-", lw=2.4, ms=7, color="#1f77b4", label="T2I LDM-4 FID@3k ↓")
        for x, y in zip(scales, fids):
            ax0.annotate(f"{y:.2f}", (x, y), xytext=(0, 8), textcoords="offset points",
                         ha="center", fontsize=9.0, fontweight="bold", color="#1f77b4")
        ax0.annotate("Sweet Spot (s=2.0):\nFID 14.20 (beats uncond\n15.85!) & CLIP 26.81",
                     xy=(2.0, 14.20), xytext=(2.8, 25.0),
                     arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.4),
                     fontsize=8.6, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.35", fc="#eefbe8", ec="#1b7837", alpha=0.95))
        ax0.set_xlabel("Classifier-Free Guidance Scale (s)", fontsize=10.5)
        ax0.set_ylabel("FID@3k ↓ (Lower is Better)", fontsize=10.5)
        ax0.set_title("CFG Guidance Effect on Distribution Quality (FID)", fontsize=11.2, fontweight="bold")
        ax0.set_ylim(min(fids) - 2.5, max(fids) + 4.0)
        ax0.grid(True, alpha=0.3)
        ax0.legend(fontsize=9.2, loc="upper left")

        ax1.plot(scales, clips, "D-", lw=2.4, ms=6.5, color="#2ca02c", label="T2I LDM-4 CLIP Score ↑")
        for x, y in zip(scales, clips):
            ax1.annotate(f"{y:.2f}", (x, y), xytext=(0, -14), textcoords="offset points",
                         ha="center", fontsize=9.0, fontweight="bold", color="#1b7837")
        if real_clip is not None:
            ax1.axhline(real_clip, color="#d62728", ls="--", lw=1.6,
                        label=f"Real CelebA-HQ Val Reference ({real_clip:.2f})")
        ax1.set_xlabel("Classifier-Free Guidance Scale (s)", fontsize=10.5)
        ax1.set_ylabel("CLIP Score ↑ (Text-Image Alignment)", fontsize=10.5)
        ax1.set_title("CFG Guidance Effect on Text Alignment (CLIP Score)", fontsize=11.2, fontweight="bold")
        y_hi = max(clips + ([real_clip] if real_clip else [])) + 1.4
        ax1.set_ylim(min(clips) - 1.5, y_hi)
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=8.8, loc="lower right")

        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp6_t2i_cfg_curve.png", bbox_inches="tight")
        plt.close(fig)

    # 2. Labeled 4x5 Fixed-Seed CFG Ablation Visual Matrix
    p_cfg_img = t2i_dir / "t2i_cfg_ablation_grid.png"
    cfg_vis = d.get("cfg_ablation_visual", {})
    if p_cfg_img.is_file() and cfg_vis:
        im = Image.open(p_cfg_img)
        prompts_short = [
            '"Smiling woman,\nblonde hair, red lipstick"',
            '"Young man,\nblack sunglasses, dark suit"',
            '"Man with thick beard\nand glasses, smiling"',
            '"Young man wearing\nblack hat & dark jacket"',
        ]
        scales_v = cfg_vis.get("scales", [1.0, 2.0, 3.0, 5.0, 7.5])
        fig, ax = plt.subplots(figsize=(10.4, 7.4))
        ax.imshow(im)
        ax.set_xticks([64 + i * 128 for i in range(len(scales_v))])
        ax.set_xticklabels([f"CFG s = {s:g}" + ("\n(Uncond-free)" if s == 1.0 else "") for s in scales_v],
                           fontsize=10.2, fontweight="bold")
        ax.set_yticks([64 + i * 128 for i in range(len(prompts_short))])
        ax.set_yticklabels(prompts_short, fontsize=9.6, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_title("Text-to-Face LDM-4: Fixed-Seed Classifier-Free Guidance (CFG) Ablation",
                     fontsize=12.0, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp6_t2i_cfg_visual.png", bbox_inches="tight")
        plt.close(fig)

    # 3. 8 Custom Prompts x 4 Diverse Faces Showcase Wall
    p_cust_img = t2i_dir / "t2i_custom_prompts_grid.png"
    cust_info = d.get("custom_prompts", {})
    if p_cust_img.is_file() and cust_info:
        im = Image.open(p_cust_img)
        prompts = cust_info.get("prompts", [])
        short_lbls = [
            "1. Smiling blonde woman,\n    red lipstick",
            "2. Young man, black\n    sunglasses & dark suit",
            "3. Man with thick beard\n    & glasses, smiling",
            "4. Woman with curly red\n    hair, white background",
            "5. Young man wearing\n    black hat & dark jacket",
            "6. Woman with black hair\n    wearing glasses",
            "7. Older man with mustache,\n    white shirt & suit",
            "8. Glamorous blonde woman\n    with earrings, red carpet",
        ]
        fig, ax = plt.subplots(figsize=(9.2, 12.2))
        ax.imshow(im)
        ax.set_xticks([64 + i * 128 for i in range(4)])
        ax.set_xticklabels([f"Seed #{i + 1}" for i in range(4)], fontsize=10.2, fontweight="bold")
        ax.set_yticks([64 + i * 128 for i in range(len(short_lbls))])
        ax.set_yticklabels(short_lbls, fontsize=9.5, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_title(f"Sec. 4.3.1 Text-to-Face LDM-4 Showcase (CLIP Cross-Attn Q/K/V, CFG s={cust_info.get('cfg_scale', 4.0)})",
                     fontsize=11.8, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp6_t2i_custom_prompts.png", bbox_inches="tight")
        plt.close(fig)

    # 4. Cross-Attention (Q, K, V) Word-to-Pixel Spatial Heatmap Visualization
    p_attn = t2i_dir / "t2i_cross_attn_maps.json"
    if p_attn.is_file():
        ad = json.loads(p_attn.read_text(encoding="utf-8"))
        samples = ad.get("samples", [])
        target_words_per_row = [
            ["blonde", "glasses", "smiling"],
            ["beard", "sunglasses", "suit"],
            ["hat", "man", "smiling"],
            ["red", "lipstick", "smiling"],
        ]
        if len(samples) == 4:
            short_row_labels = [
                'Row 1: "Blonde woman,\nglasses, smiling"',
                'Row 2: "Bearded man,\nsunglasses, black suit"',
                'Row 3: "Young man,\nblack hat, smiling"',
                'Row 4: "Woman, red hair,\nred lipstick, smiling"',
            ]
            fig, axes = plt.subplots(4, 4, figsize=(11.4, 11.2))
            for r_i, (s_rec, kw_list) in enumerate(zip(samples, target_words_per_row)):
                face_path = t2i_dir / s_rec["image_file"]
                if not face_path.is_file():
                    continue
                face_im = np.asarray(Image.open(face_path).convert("RGB"))
                toks = [t.replace("</w>", "").lower() for t in s_rec["tokens"]]
                maps = np.asarray(s_rec["maps_16x16"], dtype=np.float32)  # [16, 16, L]
                # Content tokens only (exclude SOT=0 and EOT=-1) for baseline spatial reference
                content_maps = maps[:, :, 1:-1] if maps.shape[-1] > 3 else maps
                content_mean = content_maps.mean(axis=-1, keepdims=False)

                axes[r_i, 0].imshow(face_im)
                axes[r_i, 0].set_title(f"Generated Face #{r_i + 1}", fontsize=9.8, fontweight="bold")
                axes[r_i, 0].set_ylabel(short_row_labels[r_i], fontsize=8.8, fontweight="bold", labelpad=8)
                axes[r_i, 0].set_xticks([])
                axes[r_i, 0].set_yticks([])

                for c_i, kw in enumerate(kw_list, start=1):
                    idxs = [ti for ti, tk in enumerate(toks) if kw in tk or (len(kw) >= 4 and tk.startswith(kw[:4]))]
                    if not idxs:
                        idxs = [min(c_i + 1, maps.shape[-1] - 1)]
                    # Relative z-score / ratio vs mean content-token attention highlights word-specific regions!
                    raw_hm = maps[:, :, idxs].mean(axis=-1)
                    rel_hm = raw_hm / np.maximum(content_mean, 1e-6)
                    hm16 = (rel_hm - rel_hm.min()) / max(float(rel_hm.max() - rel_hm.min()), 1e-8)
                    hm128 = np.asarray(
                        Image.fromarray((hm16 * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.BICUBIC),
                        dtype=np.float32,
                    ) / 255.0
                    axes[r_i, c_i].imshow(face_im)
                    axes[r_i, c_i].imshow(hm128, cmap="jet", alpha=0.50, vmin=0.0, vmax=1.0)
                    axes[r_i, c_i].set_title(f'Attn(Q, K="{kw}")', fontsize=9.8, fontweight="bold", color="#b45309")
                    axes[r_i, c_i].axis("off")

            fig.suptitle("Cross-Attention (Q, K, V) Word-Specific Heatmaps (Relative to Mean Token Attn)",
                         fontsize=12.4, fontweight="bold", y=0.995)
            fig.tight_layout(rect=[0, 0, 1, 0.97])
            fig.savefig(fig_dir / "fig_exp6_t2i_cross_attn_heatmaps.png", bbox_inches="tight")
            plt.close(fig)


def plot_rigor_and_demos(out_dir: Path, fig_dir: Path) -> None:
    j1 = out_dir / "ov_job1_rigor_demos"
    p_m = j1 / "rigor_demos_metrics.json"
    if not p_m.is_file():
        return
    d = json.loads(p_m.read_text(encoding="utf-8"))

    # 1. 3-Seed Rigor Audit + Apples-to-Apples LDM-8 vs LDM-4 FT-GAN Pareto Shift
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Left: 3-Seed DDIM-50 Mean +- Std with Precision/Recall callouts
    ms = d["multi_seed_audit"]
    keys = ["pixel_ddpm_base", "ldm4_vqf4_base", "ldm4_vqf4_minsnr5", "ldm8_vqf8_base"]
    lbls = ["Pixel-DDPM\n(f=1)", "LDM-4\n(vq-f4)", "LDM-4\n+Min-SNR-5", "LDM-8\n(vq-f8)"]
    means = [ms[k]["fid_3k_mean"] for k in keys]
    stds = [ms[k]["fid_3k_std"] for k in keys]
    cols = ["#d62728", "#4c78a8", "#f58518", "#54a24b"]
    x = np.arange(len(keys))
    bars = axes[0].bar(x, means, yerr=stds, capsize=5, width=0.55, color=cols, edgecolor="#222222", lw=0.8)
    for i, (bar, k) in enumerate(zip(bars, keys)):
        rec = ms[k]
        h = bar.get_height()
        axes[0].annotate(
            f"{rec['fid_3k_mean']:.2f}±{rec['fid_3k_std']:.2f}\nP={rec['precision_mean']:.2f} R={rec['recall_mean']:.2f}",
            (bar.get_x() + bar.get_width() / 2, h + rec["fid_3k_std"]),
            xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=8.1, fontweight="bold",
        )
    axes[0].annotate("Beats LDM-4 on 3/3 seeds!\n(17.96 vs 18.29, KID 8.15 vs 8.59)",
                     xy=(2.0, 22.8), xytext=(1.15, 31.8),
                     arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.3),
                     fontsize=8.3, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.32", fc="#fff4e6", ec="#d95f02", alpha=0.95))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lbls, fontsize=9.6, fontweight="bold")
    axes[0].set_ylabel("3-Seed Mean FID@3k ↓ (DDIM-50)", fontsize=10.2)
    axes[0].set_ylim(0, 41.5)
    axes[0].set_title("3-Seed Statistical Rigor Audit (Seeds 42, 123, 819)", fontsize=11.2, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)

    # Right: Apples-to-Apples DPM++ Curves: LDM-8 Floor vs LDM-4 Orig vs LDM-4 + FT-GAN Shift
    l8 = sorted(d["ldm8_dpmsolver"], key=lambda r: r["steps"])
    ft_dpm = sorted([r for r in d["ftgan_sampler_shift"] if r["sampler"] == "dpmsolver++"], key=lambda r: r["steps"])
    s_l8 = [r["steps"] for r in l8]
    f_l8 = [r["fid_3k"] for r in l8]
    s_l4 = [r["steps"] for r in ft_dpm]
    f_l4_orig = [r["orig_decoder"]["fid_3k"] for r in ft_dpm]
    f_l4_ft = [r["ftgan_decoder"]["fid_3k"] for r in ft_dpm]

    axes[1].plot(s_l8, f_l8, "s--", lw=2.2, ms=6.5, color="#7f7f7f", label="LDM-8 (vq-f8, DPM++) — Stalls at 16.51")
    axes[1].plot(s_l4, f_l4_orig, "o-", lw=2.3, ms=6.5, color="#1f77b4", label="LDM-4 + Min-SNR-5 (Official vq-f4)")
    axes[1].plot(s_l4, f_l4_ft, "D-", lw=2.5, ms=7.0, color="#1b7837", label="LDM-4 + Min-SNR-5 + FT-GAN Decoder")
    axes[1].fill_between(s_l4, f_l4_ft, f_l4_orig, color="#2ca02c", alpha=0.14)

    for xv, y0, y1 in zip(s_l4, f_l4_orig, f_l4_ft):
        dy0 = 9 if xv == 20 else 7
        dy1 = -16 if xv == 10 else -14
        axes[1].annotate(f"{y0:.2f}", (xv, y0), xytext=(0, dy0), textcoords="offset points",
                         ha="center", fontsize=8.3, color="#1f77b4", fontweight="bold")
        axes[1].annotate(f"{y1:.2f}", (xv, y1), xytext=(0, dy1), textcoords="offset points",
                         ha="center", fontsize=8.5, color="#1b7837", fontweight="bold")
    for xv, y8 in zip(s_l8, f_l8):
        if xv == 10:
            ox, oy = (0, -14)
        elif xv == 20:
            ox, oy = (-18, -3)
        else:
            ox, oy = (0, 8)
        axes[1].annotate(f"{y8:.2f}", (xv, y8), xytext=(ox, oy), textcoords="offset points",
                         ha="center", fontsize=8.0, color="#555555", fontweight="bold")

    axes[1].annotate("LDM-4+FT-GAN breaks past LDM-8!\n100s: FID 14.63, KID 4.28\nP=0.747, R=0.496 (matches Table 1)",
                     xy=(50, 14.75), xytext=(22, 20.3),
                     arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.4),
                     fontsize=8.2, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.32", fc="#eefbe8", ec="#1b7837", alpha=0.95))

    axes[1].set_xscale("log")
    axes[1].set_xticks([10, 20, 50, 100])
    axes[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].set_xlabel("DPM-Solver++ Sampling Steps (NFE)", fontsize=10.2)
    axes[1].set_ylabel("FID@3k ↓", fontsize=10.2)
    axes[1].set_ylim(13.0, 24.5)
    axes[1].set_title("Apples-to-Apples DPM++: LDM-8 Floor vs. LDM-4 FT-GAN Shift", fontsize=11.0, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.4, loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp7_rigor_and_ftgan_shift.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Labeled Pixel Blend vs Latent ODE SLERP Showcase
    p_pvs = j1 / "demo_pixel_vs_slerp_2x8.png"
    p_3p = j1 / "demo_slerp_3pairs_3x8.png"
    if p_pvs.is_file() and p_3p.is_file():
        im_pvs = Image.open(p_pvs)  # 1024 x 256 (row 0 = pixel blend, row 1 = pair 1 slerp)
        im_3p = Image.open(p_3p)    # 1024 x 384 (3 pairs)
        # Combine: Row 0 = Pixel Blend (pair 1), Row 1 = Latent ODE SLERP (pair 1), Row 2 = SLERP Pair 2, Row 3 = SLERP Pair 3
        canvas = Image.new("RGB", (1024, 512))
        canvas.paste(im_pvs.crop((0, 0, 1024, 128)), (0, 0))
        canvas.paste(im_3p.crop((0, 0, 1024, 384)), (0, 128))

        fig, ax = plt.subplots(figsize=(13.2, 6.8))
        ax.imshow(canvas)
        alphas = [f"α={a:.2f}" for a in np.linspace(0.0, 1.0, 8)]
        alphas[0] = "α=0.00\n(Face A)"
        alphas[-1] = "α=1.00\n(Face B)"
        ax.set_xticks([64 + i * 128 for i in range(8)])
        ax.set_xticklabels(alphas, fontsize=9.8, fontweight="bold")
        ax.set_yticks([64, 192, 320, 448])
        ax.set_yticklabels([
            "Pixel Linear Blend\n(Ghosting / Double Face)",
            "Latent ODE SLERP #1\n(Smooth Glasses Morph)",
            "Latent ODE SLERP #2\n(Smooth Expression)",
            "Latent ODE SLERP #3\n(Cross-Gender Morph)",
        ], fontsize=9.5, fontweight="bold")
        ax.axhline(128, color="#ff4444", lw=2.2, ls="--")
        ax.tick_params(length=0)
        ax.set_title("Zero-Shot Latent Space Geometry: Pixel-Space Ghosting vs. Smooth Latent ODE SLERP",
                     fontsize=12.4, fontweight="bold", pad=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp7_latent_slerp.png", bbox_inches="tight")
        plt.close(fig)

    # 3. Zero-Shot SDEdit Editing Showcase (Strength Dial + Curated Clean Rows 3 & 4 of Matrix)
    p_dial = j1 / "demo_sdedit_strength_dial.png"
    p_mat = j1 / "demo_sdedit_matrix_4x5.png"
    if p_dial.is_file() and p_mat.is_file():
        im_dial = Image.open(p_dial)  # 768 x 256 (Orig + 5 strengths)
        im_mat = Image.open(p_mat)    # 640 x 512 (Orig + 4 prompts; Rows 2 & 3 [0-indexed] are cleanest!)
        im_mat_clean = im_mat.crop((0, 256, 640, 512))  # 640 x 256 (2 rows x 5 cols)

        fig, axes = plt.subplots(1, 2, figsize=(13.8, 3.6), gridspec_kw={"width_ratios": [6, 5]})
        axes[0].imshow(im_dial)
        axes[0].set_xticks([64 + i * 128 for i in range(6)])
        axes[0].set_xticklabels(["Input\nReal Face", "t₀=0.25", "t₀=0.40", "t₀=0.55", "t₀=0.70", "t₀=0.85"],
                                fontsize=9.2, fontweight="bold")
        axes[0].set_yticks([64, 192])
        axes[0].set_yticklabels(['Prompt A:\n"Sunglasses"', 'Prompt B:\n"Blonde\nSmiling"'], fontsize=9.0, fontweight="bold")
        axes[0].tick_params(length=0)
        axes[0].set_title("SDEdit Strength Dial (Faithfulness ↔ Editability)", fontsize=10.8, fontweight="bold", pad=8)

        axes[1].imshow(im_mat_clean)
        axes[1].set_xticks([64 + i * 128 for i in range(5)])
        axes[1].set_xticklabels(["Input\nReal Face", '+ "Black\nSunglasses"', '+ "Blonde\nSmiling"', '+ "Beard &\nGlasses"', '+ "Black Hat\nSmiling"'],
                                fontsize=8.8, fontweight="bold")
        axes[1].set_yticks([64, 192])
        axes[1].set_yticklabels(["Real Face #1", "Real Face #2"], fontsize=9.2, fontweight="bold")
        axes[1].tick_params(length=0)
        axes[1].set_title("Zero-Shot Text-Guided Face Editing (t₀=0.60, CFG=4.0)", fontsize=10.8, fontweight="bold", pad=8)

        fig.suptitle("Zero-Shot SDEdit Editing via Our Trained Text-to-Face LDM-4 (Zero Editing Training!)",
                     fontsize=12.4, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.90])
        fig.savefig(fig_dir / "fig_exp7_sdedit_editing.png", bbox_inches="tight")
        plt.close(fig)


def plot_decoder_ablation_v2(out_dir: Path, fig_dir: Path) -> None:
    j2 = out_dir / "ov_job2_decoder_ablation"
    p_m = j2 / "decoder_ablation_metrics.json"
    if not p_m.is_file():
        return
    d = json.loads(p_m.read_text(encoding="utf-8"))
    comp = d["paired_dropin_comparison"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.7))

    # Left: Stabilized 12-ep Cosine+EMA FT-GAN+ Val R-FID convergence curve vs No-GAN & Official
    ep_gan = d["run_2b_ftgan_plus"]["epochs"]
    ep_no = d["run_2a_nogan_05vgg"]["epochs"]
    xs_g = [e["epoch"] for e in ep_gan]
    y_g_raw = [e["raw"]["rfid"] for e in ep_gan]
    y_g_ema = [e["ema"]["rfid"] for e in ep_gan]
    xs_n = [e["epoch"] for e in ep_no]
    y_n_raw = [e["raw"]["rfid"] for e in ep_no]
    base_rfid = d["baseline_val_recon"]["rfid"]

    axes[0].axhline(base_rfid, color="#7f7f7f", ls="--", lw=1.7, label=f"Official vq-f4 ({base_rfid:.2f})")
    axes[0].plot(xs_n, y_n_raw, "s-", lw=2.1, ms=5.5, color="#1f77b4", label="No-GAN Control (L1+0.5VGG, best 5.62)")
    axes[0].plot(xs_g, y_g_raw, "o:", lw=1.6, ms=5.0, color="#2ca02c", alpha=0.65, label="FT-GAN+ Raw (best 5.38 @ ep11)")
    axes[0].plot(xs_g, y_g_ema, "D-", lw=2.5, ms=6.0, color="#145a32", label="FT-GAN+ EMA (smooth monotonic → 5.45)")
    axes[0].annotate("Best Real Val R-FID:\n5.38 (-0.40 vs Official!)",
                     xy=(11, 5.383), xytext=(5.8, 7.25),
                     arrowprops=dict(arrowstyle="->", color="#145a32", lw=1.4),
                     fontsize=8.5, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.32", fc="#eefbe8", ec="#145a32", alpha=0.95))
    axes[0].set_xlabel("Finetuning Epoch (Cosine LR + EMA 0.995)", fontsize=10.2)
    axes[0].set_ylabel("Validation R-FID ↓ (3,000 Real Faces)", fontsize=10.2)
    axes[0].set_xticks(range(1, 13))
    axes[0].set_ylim(5.0, 8.4)
    axes[0].set_title("Stabilized 12-Epoch Decoder-FT Convergence (Unconfounded)", fontsize=11.0, fontweight="bold")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8.2, loc="upper right")

    # Right: Unconfounded 3-Way Drop-in Gen FID Comparison (Same 0.5VGG, Same Latents)
    groups = ["Val R-FID ↓\n(Real Faces)", "Drop-in Gen FID ↓\n(DPM++ 20s)", "Drop-in Gen FID ↓\n(DPM++ 50s)"]
    v_off = [comp["official_vqf4"]["val_recon"]["rfid"],
             comp["official_vqf4"]["dropin_gen"]["dpm_20s"]["fid_3k"],
             comp["official_vqf4"]["dropin_gen"]["dpm_50s"]["fid_3k"]]
    v_nogan = [comp["nogan_05vgg"]["val_recon"]["rfid"],
               comp["nogan_05vgg"]["dropin_gen"]["dpm_20s"]["fid_3k"],
               comp["nogan_05vgg"]["dropin_gen"]["dpm_50s"]["fid_3k"]]
    v_gan = [comp["ftgan_plus"]["val_recon"]["rfid"],
             comp["ftgan_plus"]["dropin_gen"]["dpm_20s"]["fid_3k"],
             comp["ftgan_plus"]["dropin_gen"]["dpm_50s"]["fid_3k"]]

    x = np.arange(len(groups))
    w = 0.25
    b1 = axes[1].bar(x - w, v_off, w, color="#7f7f7f", label="Official vq-f4 (PSNR 29.53)")
    b2 = axes[1].bar(x, v_nogan, w, color="#1f77b4", edgecolor="#0d3b66", lw=1.0, label="No-GAN 0.5·VGG (PSNR 31.15)")
    b3 = axes[1].bar(x + w, v_gan, w, color="#2ca02c", edgecolor="#145a32", lw=1.0, label="FT-GAN+ 12ep (PSNR 30.34)")

    for bars, col in [(b1, "#444444"), (b2, "#0d3b66"), (b3, "#145a32")]:
        for bar in bars:
            h = bar.get_height()
            axes[1].annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                             xytext=(0, 3), textcoords="offset points", ha="center",
                             fontsize=8.3, fontweight="bold", color=col)

    axes[1].annotate("Key Scientific Finding:\n• 0.5·VGG (No-GAN) hits best\n  Gen FID 14.11 (P=0.75, R=0.50)\n• PatchGAN hits best Real R-FID 5.38!",
                     xy=(2.0, 14.9), xytext=(-0.38, 18.8),
                     arrowprops=dict(arrowstyle="->", color="#0d3b66", lw=1.3, connectionstyle="arc3,rad=-0.12"),
                     fontsize=8.0, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.32", fc="#eef6ff", ec="#1f77b4", alpha=0.95))

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(groups, fontsize=9.6, fontweight="bold")
    axes[1].set_ylabel("FID@3k ↓ (Lower is Better)", fontsize=10.2)
    axes[1].set_ylim(0, 25.0)
    axes[1].set_title("Unconfounded Ablation: VGG Perceptual Weight vs. PatchGAN", fontsize=11.0, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.1, loc="upper right")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp8_decoder_ablation_v2.png", bbox_inches="tight")
    plt.close(fig)


def plot_sr4x_showcase(out_dir: Path, fig_dir: Path) -> None:
    j3 = out_dir / "ov_job3_ldm_sr4x"
    p_m = j3 / "sr4x_metrics.json"
    p_img = j3 / "sr4x_compare_6x6.png"
    if not (p_m.is_file() and p_img.is_file()):
        return
    d = json.loads(p_m.read_text(encoding="utf-8"))
    im = Image.open(p_img)  # 768 x 768 (6 rows x 6 cols)

    fig = plt.figure(figsize=(13.6, 6.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.18)

    # Left: Labeled 6x6 Visual Comparison
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(im)
    col_lbls = [
        "32×32 LR\n(Nearest)",
        "Bicubic 4×\nFID 93.4",
        "L1-Reg UNet\nPSNR 27.9\nFID 33.9",
        "LDM-SR\n(Official)\nFID 10.58",
        "LDM-SR\n(+FT-GAN+)\nFID 10.10",
        "Ground\nTruth\n(128×128)",
    ]
    ax0.set_xticks([64 + i * 128 for i in range(6)])
    ax0.set_xticklabels(col_lbls, fontsize=8.4, fontweight="bold")
    ax0.set_yticks([])
    ax0.tick_params(length=0)
    ax0.set_title("4× Latent Super-Resolution Visual Comparison (32×32 → 128×128)", fontsize=10.6, fontweight="bold", pad=8)

    # Right: Perception-Distortion Trade-off Bar Chart (PSNR vs FID@3k)
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = ax1.twinx()
    names = ["Bicubic 4×", "L1-Reg\nUNet", "LDM-SR\n(Official)", "LDM-SR\n+FT-GAN+"]
    recs = [d["baselines"]["bicubic_4x"], d["baselines"]["l1_regression_8k"], d["ldm_sr_official_dec"], d["ldm_sr_ftgan_dec"]]
    psnrs = [r["psnr"] for r in recs]
    fids = [r["fid_3k"] for r in recs]

    x = np.arange(len(names))
    w = 0.35
    b1 = ax1.bar(x - w / 2, psnrs, w, color="#2b7bba", edgecolor="#1b4f72", lw=0.8, label="Val PSNR (dB) ↑")
    b2 = ax2.bar(x + w / 2, fids, w, color="#e67e22", edgecolor="#935116", lw=0.8, label="Val FID@3k ↓")
    b2[2].set_facecolor("#54a24b")
    b2[2].set_edgecolor("#145a32")
    b2[3].set_facecolor("#1b7837")
    b2[3].set_edgecolor("#0b3d1e")

    for bar in b1:
        h = bar.get_height()
        ax1.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#1b4f72")
    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        col_t = "#145a32" if idx_b >= 2 else "#935116"
        ax2.annotate(f"{h:.1f}" if h > 20 else f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=col_t)

    ax1.annotate("Perception–Distortion Trade-off:\n• L1-Reg wins PSNR (27.88) yet looks blurry\n• LDM-SR+FT-GAN+: FID 10.10 (-89% vs Bicubic)\n  Precision = 0.974, Recall = 0.951!",
                 xy=(3.18, 26.2), xytext=(0.68, 28.9),
                 fontsize=7.9, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.32", fc="#eefbe8", ec="#1b7837", alpha=0.96))

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("PSNR (dB) ↑", color="#2b7bba", fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("FID@3k ↓", color="#b95c00", fontsize=10.2, fontweight="bold")
    ax1.set_ylim(23.0, 31.8)
    ax2.set_ylim(0, 108.0)
    ax1.set_title("Quantitative Perception–Distortion Comparison (3k Val)", fontsize=10.6, fontweight="bold", pad=8)
    ax1.grid(True, axis="y", alpha=0.25)
    h1, l1_l = ax1.get_legend_handles_labels()
    h2, l2_l = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1_l + l2_l, loc="upper right", fontsize=8.5)

    fig.suptitle("Sec. 4.4 Latent Super-Resolution (Spatial Concat Conditioning, in_ch=6, 60k Steps)",
                 fontsize=12.4, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.87, bottom=0.14, left=0.04, right=0.94)
    fig.savefig(fig_dir / "fig_exp9_sr4x_showcase.png", bbox_inches="tight")
    plt.close(fig)


def plot_inpaint_showcase(out_dir: Path, fig_dir: Path) -> None:
    j4 = out_dir / "ov_job4_ldm_inpaint"
    p_m = j4 / "inpaint_metrics.json"
    p_img = j4 / "inpaint_hero_5x7.png"
    if not (p_m.is_file() and p_img.is_file()):
        return
    d = json.loads(p_m.read_text(encoding="utf-8"))
    ev = d["eval_stratified"]
    im = Image.open(p_img)  # 896 x 640 (5 rows x 7 cols)

    fig = plt.figure(figsize=(14.0, 6.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.48, 1.0], wspace=0.18)

    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(im)
    ax0.set_xticks([64 + i * 128 for i in range(7)])
    ax0.set_xticklabels(["Ground\nTruth", "Masked\nInput", "Zero-Shot\nRePaint", "LDM-Inp\nSeed #1", "LDM-Inp\nSeed #2", "LDM-Inp\nSeed #3", "LDM-Inp\nSeed #4"],
                        fontsize=8.6, fontweight="bold")
    ax0.set_yticks([64 + i * 128 for i in range(5)])
    ax0.set_yticklabels(["Eye\nMask", "Mouth/\nChin", "50% Half\nFace!", "Center\nBox", "Diagonal\nSlash"],
                        fontsize=8.8, fontweight="bold")
    ax0.tick_params(length=0)
    ax0.set_title("Diverse Seamless Completions: Trained LDM-Inpaint vs. Zero-Shot RePaint", fontsize=10.6, fontweight="bold", pad=8)

    ax1 = fig.add_subplot(gs[0, 1])
    groups = ["Small Masks (10–30%)\nFID@3k ↓", "Large Masks (35–50%)\nFID@3k ↓",
              "Small Masks\nPSNR (dB) ↑", "Large Masks\nPSNR (dB) ↑"]
    # Plot 2 clean subplots stacked vertically inside right half
    ax1.remove()
    sub_gs = gs[0, 1].subgridspec(2, 1, hspace=0.42)
    ax_top = fig.add_subplot(sub_gs[0, 0])
    ax_bot = fig.add_subplot(sub_gs[1, 0])

    x = np.arange(2)
    w = 0.32
    rp_fid = [ev["zeroshot_repaint_small_10_30pct"]["fid_3k"], ev["zeroshot_repaint_large_35_50pct"]["fid_3k"]]
    in_fid = [ev["ldm_inpaint_small_10_30pct"]["fid_3k"], ev["ldm_inpaint_large_35_50pct"]["fid_3k"]]
    b1 = ax_top.bar(x - w / 2, rp_fid, w, color="#d62728", alpha=0.85, label="Zero-Shot RePaint")
    b2 = ax_top.bar(x + w / 2, in_fid, w, color="#1b7837", label="Trained LDM-Inpaint (in_ch=7)")
    for b in b1:
        ax_top.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color="#a61c1c")
    for b, dv in zip(b2, [in_fid[0] - rp_fid[0], in_fid[1] - rp_fid[1]]):
        ax_top.annotate(f"{b.get_height():.2f} ({dv:+.2f})", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.6, fontweight="bold", color="#145a32")
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(["Small Masks (10–30%)", "Large Masks (35–50%)"], fontsize=9.2, fontweight="bold")
    ax_top.set_ylabel("FID@3k ↓", fontsize=9.8, fontweight="bold")
    ax_top.set_ylim(0, 16.5)
    ax_top.set_title("Stratified Val 3k FID@3k (Lower is Better)", fontsize=10.2, fontweight="bold")
    ax_top.grid(True, axis="y", alpha=0.3)
    ax_top.legend(fontsize=8.3, loc="upper left")

    rp_psnr = [ev["zeroshot_repaint_small_10_30pct"]["psnr"], ev["zeroshot_repaint_large_35_50pct"]["psnr"]]
    in_psnr = [ev["ldm_inpaint_small_10_30pct"]["psnr"], ev["ldm_inpaint_large_35_50pct"]["psnr"]]
    b3 = ax_bot.bar(x - w / 2, rp_psnr, w, color="#e67e22", alpha=0.88, label="Zero-Shot RePaint")
    b4 = ax_bot.bar(x + w / 2, in_psnr, w, color="#1f77b4", label="Trained LDM-Inpaint")
    for b in b3:
        ax_bot.annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color="#935116")
    for b, dv in zip(b4, [in_psnr[0] - rp_psnr[0], in_psnr[1] - rp_psnr[1]]):
        ax_bot.annotate(f"{b.get_height():.2f} (+{dv:.2f} dB)", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color="#0d3b66")
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(["Small (P=0.999, R=0.998)", "Large (P=0.941, R=0.904)"], fontsize=9.0, fontweight="bold")
    ax_bot.set_ylabel("PSNR (dB) ↑", fontsize=9.8, fontweight="bold")
    ax_bot.set_ylim(0, 32.0)
    ax_bot.set_title("Stratified Val 3k PSNR (Higher is Better)", fontsize=10.2, fontweight="bold")
    ax_bot.grid(True, axis="y", alpha=0.3)
    ax_bot.legend(fontsize=8.3, loc="upper right")

    fig.suptitle("Sec. 4.5 Latent Face Inpainting (Spatial Concat Conditioning, in_ch=7, 50k Steps)",
                 fontsize=12.4, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.88, bottom=0.10, left=0.05, right=0.97)
    fig.savefig(fig_dir / "fig_exp10_inpaint_showcase.png", bbox_inches="tight")
    plt.close(fig)


def plot_klf4_and_scaling(out_dir: Path, fig_dir: Path) -> None:
    p_kl = out_dir / "ov_job5_ldm4_klf4" / "metrics.json"
    p_j1 = out_dir / "ov_job1_rigor_demos" / "rigor_demos_metrics.json"
    p_sc = out_dir / "ov_job6_ldm4_scaling180k" / "scaling_summary.json"
    if not (p_kl.is_file() and p_j1.is_file() and p_sc.is_file()):
        return
    d_kl = json.loads(p_kl.read_text(encoding="utf-8"))
    d_j1 = json.loads(p_j1.read_text(encoding="utf-8"))
    d_sc = json.loads(p_sc.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    # Left: KL-f4 vs VQ-f4 Stage-1 vs Stage-2 Reversal (Confirming LDM Table 8!)
    cats = ["Stage 1\nVal R-FID ↓", "Stage 2\nDDIM-50 ↓", "Stage 2\nDPM++ 20s ↓", "Stage 2\nDPM++ 50s ↓", "Stage 2\nDPM++ 100s ↓"]
    kl_dpm = {r["steps"]: r["official_dec"]["fid_3k"] for r in d_kl["dpm_curves"]}
    vq_dpm = {r["steps"]: r["orig_decoder"]["fid_3k"] for r in d_j1["ftgan_sampler_shift"] if r["sampler"] == "dpmsolver++"}
    kl_vals = [3.61, d_kl["eval_log"][-1]["fid_3k"], kl_dpm[20], kl_dpm[50], kl_dpm[100]]
    vq_vals = [5.82, 17.84, vq_dpm[20], vq_dpm[50], vq_dpm[100]]

    x = np.arange(len(cats))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, kl_vals, w, color="#9467bd", edgecolor="#4a235a", lw=0.8, label="LDM-4 (KL-f4, Continuous)")
    b2 = axes[0].bar(x + w / 2, vq_vals, w, color="#1f77b4", edgecolor="#0d3b66", lw=0.8, label="LDM-4 (VQ-f4, Codebook)")
    for b in b1:
        axes[0].annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#4a235a")
    for b in b2:
        axes[0].annotate(f"{b.get_height():.2f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                         xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.0, fontweight="bold", color="#0d3b66")

    axes[0].annotate("Confirms LDM CVPR'22 Table 8!\nKL-f4 wins Stage 1 (3.61 vs 5.82),\nyet VQ-f4 wins ALL Stage-2 metrics!",
                     xy=(0.0, 6.4), xytext=(-0.42, 22.8),
                     arrowprops=dict(arrowstyle="->", color="#4a235a", lw=1.3),
                     fontsize=8.1, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.32", fc="#f5eef8", ec="#9467bd", alpha=0.95))

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cats, fontsize=8.8, fontweight="bold")
    axes[0].set_ylabel("FID@3k ↓ (Same 64.6M U-Net, 60k Steps)", fontsize=10.0)
    axes[0].set_ylim(0, 28.5)
    axes[0].set_title("Stage-1 vs. Stage-2 Reversal: KL-f4 vs. VQ-f4 Ablation", fontsize=11.0, fontweight="bold")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.4, loc="upper right")

    # Right: Long-Horizon Scaling (60k -> 156.9k) + DPM-50s Gain & Overfitting Insight
    traj = d_sc["eval_ddim50_trajectory"]
    steps_k = [r["global_step"] / 1000.0 for r in traj]
    fids_ddim = [r["fid_3k"] for r in traj]

    axes[1].plot(steps_k, fids_ddim, "o-", lw=2.3, ms=6.5, color="#1f77b4", label="DDIM-50 (Official vq-f4)")
    for xv, yv in zip(steps_k, fids_ddim):
        if xv == 90.0:
            ox, oy = (0, -14)
        elif xv == 150.0:
            ox, oy = (-8, 8)
        elif xv > 155.0:
            ox, oy = (6, -14)
        else:
            ox, oy = (0, 7)
        axes[1].annotate(f"{yv:.2f}", (xv, yv), xytext=(ox, oy), textcoords="offset points",
                         ha="center", fontsize=8.4, fontweight="bold", color="#1f77b4")

    # Add DPM++ 50s Official and +FT-GAN+ comparison points at 60k and 156.9k
    axes[1].plot([60.0, 156.854], [15.95, 15.27], "s--", lw=2.2, ms=6.8, color="#ff7f0e",
                 label="DPM++ 50s (Official vq-f4): 15.95 → 15.27")
    axes[1].plot([60.0, 156.854], [14.75, 14.59], "D-", lw=2.4, ms=7.2, color="#1b7837",
                 label="DPM++ 50s (+FT-GAN+): 14.75 → 14.59")
    for xv, yv, col, dy in [(60.0, 15.95, "#d95f02", 8), (156.854, 15.27, "#d95f02", 8),
                            (60.0, 14.75, "#1b7837", 8), (156.854, 14.59, "#1b7837", -14)]:
        axes[1].annotate(f"{yv:.2f}", (xv, yv), xytext=(0, dy),
                         textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=col)

    axes[1].annotate("Optimal DDIM-50 @ 90k (16.80)\nthen mild overfitting on 27k faces,\nyet DPM++ 50s hits 15.27 / 14.59!",
                     xy=(90.0, 16.95), xytext=(86.0, 19.15),
                     arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
                     fontsize=8.0, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.30", fc="#eef6ff", ec="#1f77b4", alpha=0.95))

    axes[1].set_xlabel("Global Training Steps (×1k, Warm-Started from 60k + HFlip 54k)", fontsize=9.8)
    axes[1].set_ylabel("FID@3k ↓", fontsize=10.2)
    axes[1].set_xlim(52, 168)
    axes[1].set_ylim(12.2, 21.0)
    axes[1].set_title("Long-Horizon Scaling Analysis (60k → 156.9k Steps, Cosine LR)", fontsize=11.0, fontweight="bold")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.1, loc="lower left")

    fig.tight_layout()
    fig.savefig(fig_dir / "fig_exp11_klf4_vs_vqf4_and_scaling.png", bbox_inches="tight")
    plt.close(fig)


def plot_t2i_orig_dec_curve(out_dir: Path, fig_dir: Path) -> None:
    """Plot complete 5-point Official vq-f4 Decoder T2I CFG trade-off & official-decoder visuals."""
    ext_dir = out_dir / "t2i_orig_dec_ext"
    p_ext = ext_dir / "t2i_orig_dec_ext_metrics.json"
    p_rig = out_dir / "ov_job1_rigor_demos" / "rigor_demos_metrics.json"

    real_clip = 25.8144
    rows = []
    if p_ext.is_file():
        d_ext = json.loads(p_ext.read_text(encoding="utf-8"))
        rows = sorted(d_ext.get("full_5pt_orig_decoder", []), key=lambda r: float(r["cfg_scale"]))
        if d_ext.get("real_val_clip_score") is not None:
            real_clip = float(d_ext["real_val_clip_score"])
    elif p_rig.is_file():
        d_rig = json.loads(p_rig.read_text(encoding="utf-8"))
        rows = sorted(d_rig.get("t2i_decoder_paired", []), key=lambda r: float(r["cfg_scale"]))
    if not rows:
        return

    scales = [float(r["cfg_scale"]) for r in rows]
    fids = [float(r["orig_decoder"]["fid_3k"]) for r in rows]
    clips = [float(r["orig_decoder"]["clip_score"]) for r in rows]
    precs = [float(r["orig_decoder"]["precision"]) for r in rows]
    recs = [float(r["orig_decoder"]["recall"]) for r in rows]

    # 1. 5-Point Official vq-f4 Decoder Curve (FID@3k vs CLIP Score)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.1))
    ax0, ax1 = axes

    ax0.plot(scales, fids, "o-", lw=2.6, ms=7.6, color="#1f77b4", label="Official vq-f4 Decoder FID@3k ↓")
    best_i = int(np.argmin(fids))
    for idx, (x, y) in enumerate(zip(scales, fids)):
        if x == 1.0:
            dx, dy = 6, 10
        elif idx == best_i:
            dx, dy = 0, -18
        elif x == 3.0:
            dx, dy = -4, 11
        elif x == 5.0:
            dx, dy = -12, 10
        else:
            dx, dy = -12, 10
        ax0.annotate(f"{y:.2f}", (x, y), xytext=(dx, dy), textcoords="offset points",
                     ha="center", fontsize=10.0, fontweight="bold", color="#1f77b4")

    ax0.annotate(
        f"Best Balance (s={scales[best_i]:g}):\nFID {fids[best_i]:.2f} | P={precs[best_i]:.3f}, R={recs[best_i]:.3f}",
        xy=(scales[best_i], fids[best_i] + 0.25), xytext=(1.55, 22.8),
        arrowprops=dict(arrowstyle="->", color="#1b7837", lw=1.6),
        fontsize=9.3, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.36", fc="#eefbe8", ec="#1b7837", alpha=0.97),
    )
    ax0.annotate(
        f"Over-guidance (s={scales[-1]:g}):\nPrecision drops {precs[best_i]:.3f} → {precs[-1]:.3f}",
        xy=(scales[-1], fids[-1] - 0.30), xytext=(4.35, 16.5),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.6),
        fontsize=9.2, fontweight="bold", color="#922b21",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fdf2f2", ec="#c0392b", alpha=0.97),
    )

    ax0.set_xticks(scales)
    ax0.set_xticklabels([f"{s:g}" for s in scales], fontsize=10.4, fontweight="bold")
    ax0.set_xlim(0.65, 7.95)
    ax0.set_ylim(12.2, 28.4)
    ax0.set_xlabel("Classifier-Free Guidance Scale s (DPM++ 25s)", fontsize=10.8, fontweight="bold")
    ax0.set_ylabel("FID@3k ↓ (Lower is Better)", fontsize=10.8, fontweight="bold")
    ax0.set_title("Official vq-f4 Decoder: Distribution Quality (FID)", fontsize=11.6, fontweight="bold", pad=8)
    ax0.grid(True, alpha=0.32)
    ax0.legend(fontsize=9.2, loc="lower right")

    ax1.plot(scales, clips, "D-", lw=2.6, ms=7.2, color="#2ca02c", label="Official vq-f4 Decoder CLIP Score ↑")
    for idx, (x, y) in enumerate(zip(scales, clips)):
        if x == 1.0:
            dx, dy = 2, 13
        elif x == 2.0:
            dx, dy = -4, 11
        elif x == 3.0:
            dx, dy = 0, 11
        elif x == 5.0:
            dx, dy = 0, 11
        else:
            dx, dy = -12, -18
        ax1.annotate(f"{y:.2f}", (x, y), xytext=(dx, dy), textcoords="offset points",
                     ha="center", fontsize=10.0, fontweight="bold", color="#1b7837")

    ax1.axhline(real_clip, color="#d62728", ls="--", lw=1.8,
                label=f"Real CelebA-HQ Val Reference ({real_clip:.2f})")
    ax1.set_xticks(scales)
    ax1.set_xticklabels([f"{s:g}" for s in scales], fontsize=10.4, fontweight="bold")
    ax1.set_xlim(0.65, 7.95)
    ax1.set_ylim(25.1, 29.4)
    ax1.set_xlabel("Classifier-Free Guidance Scale s (DPM++ 25s)", fontsize=10.8, fontweight="bold")
    ax1.set_ylabel("CLIP Score ↑ (Text-Image Alignment)", fontsize=10.8, fontweight="bold")
    ax1.set_title("Official vq-f4 Decoder: Text Alignment (CLIP)", fontsize=11.6, fontweight="bold", pad=8)
    ax1.grid(True, alpha=0.32)
    ax1.legend(fontsize=9.2, loc="lower right")

    fig.tight_layout(w_pad=2.4)
    fig.savefig(fig_dir / "fig_exp6_t2i_cfg_orig_dec.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Official-Decoder 4x5 Fixed-Seed CFG Visual Matrix
    p_cfg_orig = ext_dir / "t2i_cfg_ablation_grid_orig.png"
    if p_cfg_orig.is_file():
        im = Image.open(p_cfg_orig)
        prompts_short = [
            '"Smiling woman,\nblonde hair, red lipstick"',
            '"Young man,\nblack sunglasses, dark suit"',
            '"Man with thick beard\nand glasses, smiling"',
            '"Young man wearing\nblack hat & dark jacket"',
        ]
        scales_v = [1.0, 2.0, 3.0, 5.0, 7.5]
        fig, ax = plt.subplots(figsize=(10.4, 7.4))
        ax.imshow(im)
        ax.set_xticks([64 + i * 128 for i in range(len(scales_v))])
        ax.set_xticklabels([f"CFG s = {s:g}" + ("\n(Uncond-free)" if s == 1.0 else "") for s in scales_v],
                           fontsize=10.2, fontweight="bold")
        ax.set_yticks([64 + i * 128 for i in range(len(prompts_short))])
        ax.set_yticklabels(prompts_short, fontsize=9.6, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_title("Text-to-Face LDM-4: Fixed-Seed Classifier-Free Guidance (CFG) Ablation",
                     fontsize=12.0, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp6_t2i_cfg_visual_orig.png", bbox_inches="tight")
        plt.close(fig)

    # 3. Official-Decoder 8x4 Custom Prompt Showcase (clean title without CFG s=4.0)
    p_cust_orig = ext_dir / "t2i_custom_prompts_grid_orig.png"
    if p_cust_orig.is_file():
        im = Image.open(p_cust_orig)
        short_lbls = [
            "1. Smiling blonde woman,\n    red lipstick",
            "2. Young man, black\n    sunglasses & dark suit",
            "3. Man with thick beard\n    & glasses, smiling",
            "4. Woman with curly red\n    hair, white background",
            "5. Young man wearing\n    black hat & dark jacket",
            "6. Woman with black hair\n    wearing glasses",
            "7. Older man with mustache,\n    white shirt & suit",
            "8. Glamorous blonde woman\n    with earrings, red carpet",
        ]
        fig, ax = plt.subplots(figsize=(9.2, 12.2))
        ax.imshow(im)
        ax.set_xticks([64 + i * 128 for i in range(4)])
        ax.set_xticklabels([f"Seed #{i + 1}" for i in range(4)], fontsize=10.2, fontweight="bold")
        ax.set_yticks([64 + i * 128 for i in range(len(short_lbls))])
        ax.set_yticklabels(short_lbls, fontsize=9.5, fontweight="bold")
        ax.tick_params(length=0)
        ax.set_title("Sec. 4.3.1 Text-to-Face LDM-4 Showcase (CLIP Cross-Attn Q/K/V)",
                     fontsize=12.0, fontweight="bold", pad=12)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_exp6_t2i_custom_prompts_orig.png", bbox_inches="tight")
        plt.close(fig)

    # 4. Official-Decoder Cross-Attention Word-Specific Heatmaps
    p_attn_orig = ext_dir / "t2i_cross_attn_maps.json"
    if p_attn_orig.is_file():
        ad = json.loads(p_attn_orig.read_text(encoding="utf-8"))
        samples = ad.get("samples", [])
        target_words_per_row = [
            ["blonde", "glasses", "smiling"],
            ["beard", "sunglasses", "suit"],
            ["hat", "man", "smiling"],
            ["red", "lipstick", "smiling"],
        ]
        if len(samples) == 4:
            short_row_labels = [
                'Row 1: "Blonde woman,\nglasses, smiling"',
                'Row 2: "Bearded man,\nsunglasses, black suit"',
                'Row 3: "Young man,\nblack hat, smiling"',
                'Row 4: "Woman, red hair,\nred lipstick, smiling"',
            ]
            fig, axes = plt.subplots(4, 4, figsize=(11.4, 11.2))
            for r_i, (s_rec, kw_list) in enumerate(zip(samples, target_words_per_row)):
                face_path = ext_dir / s_rec["image_file"]
                if not face_path.is_file():
                    continue
                face_im = np.asarray(Image.open(face_path).convert("RGB"))
                toks = [t.replace("</w>", "").lower() for t in s_rec["tokens"]]
                maps = np.asarray(s_rec["maps_16x16"], dtype=np.float32)
                content_maps = maps[:, :, 1:-1] if maps.shape[-1] > 3 else maps
                content_mean = content_maps.mean(axis=-1, keepdims=False)

                axes[r_i, 0].imshow(face_im)
                axes[r_i, 0].set_title(f"Generated Face #{r_i + 1}", fontsize=9.8, fontweight="bold")
                axes[r_i, 0].set_ylabel(short_row_labels[r_i], fontsize=8.8, fontweight="bold", labelpad=8)
                axes[r_i, 0].set_xticks([])
                axes[r_i, 0].set_yticks([])

                for c_i, kw in enumerate(kw_list, start=1):
                    idxs = [ti for ti, tk in enumerate(toks) if kw in tk or (len(kw) >= 4 and tk.startswith(kw[:4]))]
                    if not idxs:
                        idxs = [min(c_i + 1, maps.shape[-1] - 1)]
                    raw_hm = maps[:, :, idxs].mean(axis=-1)
                    rel_hm = raw_hm / np.maximum(content_mean, 1e-6)
                    hm16 = (rel_hm - rel_hm.min()) / max(float(rel_hm.max() - rel_hm.min()), 1e-8)
                    hm128 = np.asarray(
                        Image.fromarray((hm16 * 255).astype(np.uint8)).resize((128, 128), Image.Resampling.BICUBIC),
                        dtype=np.float32,
                    ) / 255.0
                    axes[r_i, c_i].imshow(face_im)
                    axes[r_i, c_i].imshow(hm128, cmap="jet", alpha=0.50, vmin=0.0, vmax=1.0)
                    axes[r_i, c_i].set_title(f'Attn(Q, K="{kw}")', fontsize=9.8, fontweight="bold", color="#b45309")
                    axes[r_i, c_i].axis("off")

            fig.suptitle("Cross-Attention (Q, K, V) Word-Specific Heatmaps (Relative to Mean Token Attn)",
                         fontsize=12.4, fontweight="bold", y=0.995)
            fig.tight_layout(rect=[0, 0, 1, 0.97])
            fig.savefig(fig_dir / "fig_exp6_t2i_cross_attn_heatmaps_orig.png", bbox_inches="tight")
            plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs"
    fig_dir = out_dir / "ppt_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_compression_comparison(out_dir, fig_dir)
    plot_faces_compare(out_dir, fig_dir)
    plot_faces_60k_3col(out_dir, fig_dir)
    plot_minsnr_comparison(out_dir, fig_dir)
    plot_sampler_pareto(out_dir, fig_dir)
    plot_decoder_finetune(out_dir, fig_dir)
    plot_end_to_end_summary(out_dir, fig_dir)
    plot_t2i_results(out_dir, fig_dir)
    plot_t2i_orig_dec_curve(out_dir, fig_dir)
    plot_rigor_and_demos(out_dir, fig_dir)
    plot_decoder_ablation_v2(out_dir, fig_dir)
    plot_sr4x_showcase(out_dir, fig_dir)
    plot_inpaint_showcase(out_dir, fig_dir)
    plot_klf4_and_scaling(out_dir, fig_dir)
    print("Generated PPT figures in:", fig_dir)
    for p in sorted(fig_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
