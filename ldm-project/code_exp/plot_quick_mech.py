#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot the two quick mechanism diagnostics (simple, light colors)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {
    "kl": "#9DC3E6",
    "vq_h": "#F4B183",
    "vq_q": "#A9D18E",
    "vq_nq": "#B4A7D6",
}
EDGE = "#555555"


def main():
    data_path = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    d = json.loads(data_path.read_text(encoding="utf-8"))
    g = d["geometry"]
    r = d["robustness"]

    kl = g["kl-f4"]["z"]
    vqh = g["vq-f4"]["h"]
    vqq = g["vq-f4"]["q"]
    labels = ["KL-f4", "VQ-f4\nh (pre-quant)", "VQ-f4\nq (post-quant)"]
    colors = [COL["kl"], COL["vq_h"], COL["vq_q"]]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)
    # per-channel std
    ax = axes[0, 0]
    ch = np.arange(3)
    w = 0.26
    for i, (vals, lab, c) in enumerate(zip(
            [kl["per_channel_std"], vqh["per_channel_std"], vqq["per_channel_std"]],
            ["KL-f4", "VQ-f4 h", "VQ-f4 q"], colors)):
        ax.bar(ch + (i - 1) * w, vals, width=w, label=lab, color=c, edgecolor=EDGE, linewidth=0.7)
    ax.set_xticks(ch)
    ax.set_xticklabels(["ch 0", "ch 1", "ch 2"])
    ax.set_xlabel("channel")
    ax.set_ylabel("std (after scaling)")
    ax.set_title("Per-channel std")
    ax.set_ylim(0.0, 1.55)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    # scalar panels
    panels = [
        (axes[0, 1], "excess_kurtosis", "Excess kurtosis"),
        (axes[1, 0], "effective_rank", "Effective rank"),
        (axes[1, 1], "lag1_spatial_autocorr", "Lag-1 spatial autocorr."),
    ]
    for ax, key, title in panels:
        vals = [kl[key], vqh[key], vqq[key]]
        ax.bar(np.arange(3), vals, color=colors, edgecolor=EDGE, linewidth=0.7, width=0.62)
        ax.set_xticks(np.arange(3))
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Latent geometry: KL-f4 vs VQ-f4", fontsize=19, y=1.02)
    fig.savefig(out_dir / "fig_latent_geometry.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # robustness
    sig = np.array([p["sigma"] for p in r["kl-f4"]["kl"]], dtype=float)
    kl_ps = np.array([p["psnr"] for p in r["kl-f4"]["kl"]])
    kl_ss = np.array([p["ssim"] for p in r["kl-f4"]["kl"]])
    q_ps = np.array([p["psnr"] for p in r["vq-f4"]["quant"]])
    q_ss = np.array([p["ssim"] for p in r["vq-f4"]["quant"]])
    n_ps = np.array([p["psnr"] for p in r["vq-f4"]["no_quant"]])
    n_ss = np.array([p["ssim"] for p in r["vq-f4"]["no_quant"]])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7), constrained_layout=True)
    pairs = [
        (axes[0], "PSNR (dB)", kl_ps, q_ps, n_ps),
        (axes[1], "SSIM", kl_ss, q_ss, n_ss),
    ]
    for ax, ylabel, klv, qv, nv in pairs:
        ax.plot(sig, klv, marker="o", color=COL["kl"], lw=2.2, ms=6, label="KL-f4")
        ax.plot(sig, qv, marker="s", color=COL["vq_h"], lw=2.2, ms=6, label="VQ-f4 (quantized decode)")
        ax.plot(sig, nv, marker="^", color=COL["vq_nq"], lw=2.0, ms=6, ls="--",
                label="VQ-f4 (no quant)")
        ax.set_xlabel("latent noise std (scaled)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=9, frameon=False)
    fig.suptitle("Decoder robustness to latent noise", fontsize=19, y=1.03)
    fig.savefig(out_dir / "fig_decoder_robustness.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # concise LaTeX-free summary for the chat
    summary = {
        "geometry": {
            "kl": {k: kl[k] for k in ["per_channel_std", "excess_kurtosis", "effective_rank", "lag1_spatial_autocorr"]},
            "vq_h": {k: vqh[k] for k in ["per_channel_std", "excess_kurtosis", "effective_rank", "lag1_spatial_autocorr"]},
            "vq_q": {k: vqq[k] for k in ["per_channel_std", "excess_kurtosis", "effective_rank", "lag1_spatial_autocorr"]},
            "vq_quant_residual_rel_mse": vqh.get("quant_residual_rel_mse"),
        },
        "robustness": {
            "sigmas": sig.tolist(),
            "kl_psnr": kl_ps.tolist(),
            "vq_quant_psnr": q_ps.tolist(),
            "vq_noquant_psnr": n_ps.tolist(),
            "kl_ssim": kl_ss.tolist(),
            "vq_quant_ssim": q_ss.tolist(),
            "vq_noquant_ssim": n_ss.tolist(),
        },
    }
    (out_dir / "quick_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
