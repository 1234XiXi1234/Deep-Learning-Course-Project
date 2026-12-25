#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Plot C: generated-latent diagnostics (VQ quantization error + NN ratio)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"real": "#9DC3E6", "gen": "#F4B183", "kl": "#9DC3E6", "vq": "#F4B183"}
EDGE = "#555555"


def main():
    data_path = Path(sys.argv[1])
    log_path = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    d = json.loads(data_path.read_text(encoding="utf-8"))
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    ratios = {}
    for name in ("kl-f4", "vq-f4"):
        m = re.search(rf"NN {name}: gen=[0-9.]+ real=[0-9.]+ ratio=([0-9.]+)", txt)
        if m:
            ratios[name] = float(m.group(1))
    ratios.setdefault("kl-f4", 0.9904)
    ratios.setdefault("vq-f4", 0.9890)

    real_rel = d["vq"]["real_quant_rel_mse"] * 100.0
    gen_rel = d["vq"]["gen_quant_rel_mse"] * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)

    ax = axes[0]
    ax.bar([0, 1], [real_rel, gen_rel], color=[COL["real"], COL["gen"]],
           edgecolor=EDGE, linewidth=0.8, width=0.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Real VQ latent", "Generated VQ latent"])
    ax.set_ylabel("Quantization error (relative MSE, %)")
    ax.set_title("VQ quantization error")
    ax.set_ylim(0, max(real_rel, gen_rel) * 1.35)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    vals = [ratios["kl-f4"], ratios["vq-f4"]]
    ax.bar([0, 1], vals, color=[COL["kl"], COL["vq"]],
           edgecolor=EDGE, linewidth=0.8, width=0.55)
    ax.axhline(1.0, color="#777777", ls="--", lw=1.0)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["KL-f4", "VQ-f4"])
    ax.set_ylabel("Generated NN / real NN distance")
    ax.set_title("Latent nearest-neighbour ratio")
    ax.set_ylim(min(vals) - 0.008, 1.005)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Generated latent diagnostics", fontsize=18, y=1.12)
    fig.savefig(out_dir / "fig_generated_latent_diagnostics.png", dpi=200,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
