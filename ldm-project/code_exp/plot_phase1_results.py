#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate publication-grade summary figures for A800 Phase 1 Causal Experiments.

Reads sanitized JSON metrics from:
    ldm-project/outputs/phase1_a800_causal_20261226/
Produces 3 figures (200 DPI):
    1. fig_phase1_sampler_curves.png   - 5-sampler FID@3k across Stage-2 & Factor-C ablations
    2. fig_phase1_s0_vs_s1_paradox.png - H2 ZCA whitening loss paradox (+49.5% loss vs -4.06 DPM-10s FID)
    3. fig_phase1_decoder_asymmetry.png - Factor-C No-GAN asymmetry (C1a vs C2a vs C2b) & paired Delta-FID
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "phase1_a800_causal_20261226"


def load_json(name: str) -> dict:
    return json.loads((OUT_DIR / name).read_text(encoding="utf-8"))


def main() -> None:
    s0 = load_json("phase1_s0_klf4_metrics.json")
    s1 = load_json("phase1_s1_zca_metrics.json")
    c1a = load_json("phase1_c1a_vq_on_metrics.json")
    c2a = load_json("phase1_c2a_kl_clean_metrics.json")
    c2b = load_json("phase1_c2b_kl_rae_metrics.json")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#e2e8f0",
    })

    sampler_keys = ["dpmsolver++_10s", "dpmsolver++_20s", "dpmsolver++_50s", "dpmsolver++_100s", "ddim_50s"]
    sampler_labels = ["DPM++ 10s", "DPM++ 20s", "DPM++ 50s", "DPM++ 100s", "DDIM 50s"]
    x = np.arange(len(sampler_keys))

    def get_curve(summary_dict: dict, field: str = "fid_3k_mean"):
        return np.array([summary_dict[k][field] for k in sampler_keys], dtype=float)

    # =========================================================================
    # Figure 1: Full 5-Sampler Curves (Stage-2 Latent vs Factor-C Decoder FT)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), sharey=True)

    vq_off = c1a["paired_3seed_summary"]["official_vq-f4"]
    s0_sum = s0["final_60k_3seed_summary"]
    s1_sum = s1["final_60k_3seed_summary"]
    c1a_ep6 = c1a["paired_3seed_summary"]["c1a_vq_on_final_ep6_ema"]
    c2a_ep6 = c2a["paired_3seed_summary"]["c2a_kl_clean_final_ep6_ema"]
    c2b_best = c2b["paired_3seed_summary"]["c2b_kl_rae_best_gen_ema"]

    # Panel A: Stage-2 Latent Ablation
    ax = axes[0]
    curves_a = [
        ("Official VQ-f4 (Min-SNR-5)", vq_off, "#d97706", "s", "--"),
        ("S0: De-confounded KL-f4 (60k, Const LR)", s0_sum, "#2563eb", "o", "-"),
        ("S1: 3x3 ZCA-Whitened KL-f4 (60k)", s1_sum, "#059669", "^", "-"),
    ]
    for lab, d, col, mk, ls in curves_a:
        m = get_curve(d, "fid_3k_mean")
        sd = get_curve(d, "fid_3k_std")
        ax.errorbar(x, m, yerr=sd, marker=mk, ls=ls, lw=2.2, ms=7, capsize=3.5, color=col, label=lab)
    ax.annotate(
        "-4.06 FID\n(25.59 -> 21.52)",
        xy=(0, s1_sum["dpmsolver++_10s"]["fid_3k_mean"]),
        xytext=(0.55, 22.8),
        fontsize=9.5, fontweight="bold", color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#10b981", lw=1.0),
    )
    ax.annotate(
        "S0 & S1 both beat VQ-f4\nat 50s/100s/DDIM",
        xy=(2, s0_sum["dpmsolver++_50s"]["fid_3k_mean"]),
        xytext=(1.55, 13.0),
        fontsize=9, color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.28", fc="#eff6ff", ec="#93c5fd", lw=0.9),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(sampler_labels)
    ax.set_ylabel("FID@3k (3-seed mean +/- std, lower is better)")
    ax.set_title("(a) Stage-2 Latent Ablation: H1 De-confounding & H2 ZCA")
    ax.grid(axis="y", alpha=0.28, ls=":")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(12.0, 27.6)

    # Panel B: Factor-C No-GAN Decoder FT
    ax = axes[1]
    curves_b = [
        ("Official VQ-f4 (baseline)", vq_off, "#f59e0b", "s", ":"),
        ("C1a: VQ-f4 ON Clean-FT (ep6 EMA)", c1a_ep6, "#b45309", "D", "-"),
        ("S0: Official KL-f4 (baseline)", s0_sum, "#60a5fa", "o", ":"),
        ("C2a: KL-f4 Clean-FT (ep6 EMA)", c2a_ep6, "#1d4ed8", "o", "-"),
        ("C2b: KL-f4 RAE-FT (sigma=0.30, best)", c2b_best, "#7c3aed", "P", "-"),
    ]
    for lab, d, col, mk, ls in curves_b:
        m = get_curve(d, "fid_3k_mean")
        sd = get_curve(d, "fid_3k_std")
        ax.errorbar(x, m, yerr=sd, marker=mk, ls=ls, lw=2.0, ms=6.5, capsize=3.0, color=col, label=lab)
    ax.annotate(
        "C1a: 14.42 (50s) / 14.17 (100s)\n(-1.73 / -1.88 vs Official VQ)",
        xy=(3, c1a_ep6["dpmsolver++_100s"]["fid_3k_mean"] - 0.15),
        xytext=(0.7, 12.55),
        fontsize=8.8, fontweight="bold", color="#92400e",
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.28", fc="#fffbeb", ec="#f59e0b", lw=0.9),
    )
    ax.annotate(
        "C2b < C2a at 10s/20s\n(-0.24 / -0.75 FID)",
        xy=(1, c2b_best["dpmsolver++_20s"]["fid_3k_mean"]),
        xytext=(0.75, 22.6),
        fontsize=8.8, color="#6d28d9",
        arrowprops=dict(arrowstyle="->", color="#7c3aed", lw=1.3),
        bbox=dict(boxstyle="round,pad=0.28", fc="#f5f3ff", ec="#a78bfa", lw=0.9),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(sampler_labels)
    ax.set_title("(b) Factor-C No-GAN Decoder FT: VQ vs KL Asymmetry")
    ax.grid(axis="y", alpha=0.28, ls=":")
    ax.legend(loc="upper right", fontsize=8.6)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_phase1_sampler_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 2: H2 Loss Paradox (S0 vs S1 Training Loss vs FID & Latent Geometry)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.1))

    # Panel A: Training Min-SNR-5 Loss trajectory (2k..60k)
    ax = axes[0]
    s0_steps = [r["step"] / 1000.0 for r in s0["loss_log"] if r["step"] >= 2000]
    s0_loss = [r["loss"] for r in s0["loss_log"] if r["step"] >= 2000]
    s1_steps = [r["step"] / 1000.0 for r in s1["loss_log"] if r["step"] >= 2000]
    s1_loss = [r["loss"] for r in s1["loss_log"] if r["step"] >= 2000]

    ax.plot(s0_steps, s0_loss, lw=2.3, color="#2563eb", marker="o", ms=3.5, markevery=4,
            label="S0 Raw KL-f4 (60k loss = 0.0566)")
    ax.plot(s1_steps, s1_loss, lw=2.3, color="#059669", marker="^", ms=4.2, markevery=4,
            label="S1 ZCA KL-f4 (60k loss = 0.0846, +49.5%)")
    ax.fill_between(s0_steps, s0_loss, s1_loss, color="#10b981", alpha=0.10)
    ax.annotate(
        "+49.5% higher Min-SNR-5 loss\n(cond: 20.51 -> 1.00,\nkurtosis: 0.99 -> 0.23)",
        xy=(46, 0.0858), xytext=(20, 0.106),
        fontsize=9.2, fontweight="bold", color="#047857",
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.32", fc="#ecfdf5", ec="#10b981", lw=1.0),
    )
    ax.set_xlabel("Training Step (k)")
    ax.set_ylabel("Min-SNR-5 Training Loss")
    ax.set_title("(a) ZCA Raises Diffusion Loss by +49.5% Across All Steps")
    ax.grid(alpha=0.25, ls=":")
    ax.legend(loc="lower left", fontsize=9.2)
    ax.set_ylim(0.048, 0.132)

    # Panel B: 3-way Bar Comparison (Official VQ vs S0 vs S1) + Recall annotations
    ax = axes[1]
    bar_keys = ["dpmsolver++_10s", "dpmsolver++_20s", "ddim_50s", "dpmsolver++_50s", "dpmsolver++_100s"]
    bar_labels = ["DPM 10s", "DPM 20s", "DDIM 50s", "DPM 50s", "DPM 100s"]
    xb = np.arange(len(bar_keys))
    w = 0.26

    vq_m = [vq_off[k]["fid_3k_mean"] for k in bar_keys]
    s0_m = [s0_sum[k]["fid_3k_mean"] for k in bar_keys]
    s1_m = [s1_sum[k]["fid_3k_mean"] for k in bar_keys]
    vq_e = [vq_off[k]["fid_3k_std"] for k in bar_keys]
    s0_e = [s0_sum[k]["fid_3k_std"] for k in bar_keys]
    s1_e = [s1_sum[k]["fid_3k_std"] for k in bar_keys]

    b1 = ax.bar(xb - w, vq_m, w, yerr=vq_e, capsize=2.5, color="#f59e0b", edgecolor="#b45309", lw=0.8, label="Official VQ-f4")
    b2 = ax.bar(xb,     s0_m, w, yerr=s0_e, capsize=2.5, color="#3b82f6", edgecolor="#1d4ed8", lw=0.8, label="S0 De-confounded KL-f4")
    b3 = ax.bar(xb + w, s1_m, w, yerr=s1_e, capsize=2.5, color="#10b981", edgecolor="#047857", lw=0.8, label="S1 3x3 ZCA KL-f4")

    for b_idx, bars in enumerate((b1, b2, b3)):
        errs = (vq_e, s0_e, s1_e)[b_idx]
        for j, rect in enumerate(bars):
            h = rect.get_height()
            extra = 0.35 if (j >= 3 and b_idx == 1) else 0.0
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + errs[j] + 0.25 + extra, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.2, rotation=0)

    ax.set_xticks(xb)
    ax.set_xticklabels(bar_labels)
    ax.set_ylabel("FID@3k (lower is better)")
    ax.set_title("(b) Yet S1 Beats Official VQ-f4 on ALL 5 Samplers")
    ax.set_ylim(12.0, 28.0)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_phase1_s0_vs_s1_paradox.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 3: Factor-C No-GAN Asymmetry (Val R-FID Tradeoff & Paired Delta-FID)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))

    # Panel A: Val Recon R-FID Before vs After No-GAN FT (Explaining the Smoothness Tax)
    ax = axes[0]
    cats = ["VQ-f4\n(C1a Clean-FT)", "KL-f4\n(C2a Clean-FT)", "KL-f4\n(C2b RAE-FT)"]
    base_rfid = [
        c1a["baseline_val_recon"]["rfid"],
        c2a["baseline_val_recon"]["rfid"],
        c2b["baseline_val_recon"]["rfid"],
    ]
    ft_rfid = [
        c1a["selected_checkpoints"]["final_ep_ema"]["val_metrics"]["rfid"],
        c2a["selected_checkpoints"]["final_ep_ema"]["val_metrics"]["rfid"],
        c2b["primary_ft_val_recon"]["rfid"],
    ]
    xc = np.arange(len(cats))
    wc = 0.32
    r1 = ax.bar(xc - wc / 2, base_rfid, wc, color="#94a3b8", edgecolor="#475569", lw=0.9, label="Official Pretrained (with GAN)")
    r2 = ax.bar(xc + wc / 2, ft_rfid,   wc, color=["#d97706", "#2563eb", "#7c3aed"],
                edgecolor="#1e293b", lw=0.9, label="After 6-ep No-GAN FT (L1 + 0.50*VGG16)")
    for idx in range(len(cats)):
        delta = ft_rfid[idx] - base_rfid[idx]
        sign = "+" if delta > 0 else ""
        col = "#dc2626" if delta > 0 else "#059669"
        ax.text(xc[idx] - wc / 2, base_rfid[idx] + 0.14, f"{base_rfid[idx]:.2f}", ha="center", va="bottom", fontsize=9.2)
        ax.text(xc[idx] + wc / 2, ft_rfid[idx] + 0.14, f"{ft_rfid[idx]:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
        ax.text(xc[idx], max(base_rfid[idx], ft_rfid[idx]) + 0.72,
                f"Delta R-FID: {sign}{delta:.2f}", ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=col)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Validation Recon R-FID@3k (lower is better)")
    ax.set_title("(a) Why No-GAN FT Helped VQ (-0.11) Yet Taxed KL (+1.83/+2.12)")
    ax.set_ylim(0, 8.8)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(loc="upper right", fontsize=8.8)

    # Panel B: Paired Delta-FID (FT - Official) across all 5 samplers
    ax = axes[1]
    d_c1a = get_curve(c1a_ep6) - get_curve(vq_off)
    d_c2a = get_curve(c2a_ep6) - get_curve(c2a["paired_3seed_summary"]["official_kl-f4"])
    d_c2b = get_curve(c2b_best) - get_curve(c2b["paired_3seed_summary"]["official_kl-f4"])

    xd = np.arange(len(sampler_keys))
    wd = 0.25
    ax.axhline(0.0, color="#334155", lw=1.1)
    p1 = ax.bar(xd - wd, d_c1a, wd, color="#d97706", edgecolor="#92400e", lw=0.8, label="C1a VQ-f4 ON (ep6 EMA - Official VQ)")
    p2 = ax.bar(xd,      d_c2a, wd, color="#2563eb", edgecolor="#1e3a8a", lw=0.8, label="C2a KL-f4 Clean (ep6 EMA - Official KL)")
    p3 = ax.bar(xd + wd, d_c2b, wd, color="#7c3aed", edgecolor="#4c1d95", lw=0.8, label="C2b KL-f4 RAE (best_gen - Official KL)")

    for bars in (p1, p2, p3):
        for rect in bars:
            h = rect.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.06 if h >= 0 else -0.07
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + off, f"{h:+.2f}",
                    ha="center", va=va, fontsize=7.6)

    ax.set_xticks(xd)
    ax.set_xticklabels(sampler_labels)
    ax.set_ylabel("Paired Delta FID@3k (FT - Official; < 0 is better)")
    ax.set_title("(b) Paired Gen-FID Shift: C2b Wins Low-NFE (10s/20s) Over C2a")
    ax.set_ylim(-3.1, 2.55)
    ax.grid(axis="y", alpha=0.25, ls=":")
    ax.legend(loc="upper right", fontsize=8.4)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_phase1_decoder_asymmetry.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Generated 3 Phase 1 figures in:", OUT_DIR)


if __name__ == "__main__":
    main()
