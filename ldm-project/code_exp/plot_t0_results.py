import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RES = Path(r"C:\Users\邱千柔\Documents\deepseek-harness\default-workspace\github_repo\ldm-project\outputs\phase0_t0345_20261226")
d3 = json.loads((RES / "t0_3.json").read_text(encoding="utf-8"))
d4 = json.loads((RES / "t0_4.json").read_text(encoding="utf-8"))
d5 = json.loads((RES / "t0_5.json").read_text(encoding="utf-8"))

plt.rcParams.update({"font.size": 11, "axes.titlesize": 14, "axes.labelsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

# ---- T0-3 ----
keys = ["dpmsolver++_10", "dpmsolver++_20", "dpmsolver++_50", "dpmsolver++_100", "ddim_50"]
labels = ["DPM10", "DPM20", "DPM50", "DPM100", "DDIM50"]
on = [d3["vq_minsnr5"][k]["fid_on"]["fid"] for k in keys]
off = [d3["vq_minsnr5"][k]["fid_off"]["fid"] for k in keys]
did = [d3["vq_minsnr5"][k]["did"] for k in keys]
fig, ax = plt.subplots(2, 1, figsize=(8, 6.2), gridspec_kw={"height_ratios": [2, 1]})
x = np.arange(len(keys))
ax[0].plot(x, on, marker="o", lw=2, color="#2b6cb0", label="Quant ON")
ax[0].plot(x, off, marker="s", lw=2, color="#dd6b20", label="Quant OFF")
ax[0].set_xticks(x); ax[0].set_xticklabels(labels)
ax[0].set_ylabel("FID@3k"); ax[0].set_title("VQ-f4 Min-SNR5: generated FID with quantizer ON/OFF")
ax[0].legend(frameon=False); ax[0].grid(axis="y", alpha=.25)
ax[0].annotate("real val ON/OFF = 5.83/6.46 (ON better by 0.64)", xy=(0.02, 0.04), xycoords="axes fraction", fontsize=9, color="#555555")
ax[1].bar(x, did, color=["#c53030" if v > 0 else "#2f855a" for v in did], width=.6)
ax[1].axhline(0, color="#333333", lw=.8)
ax[1].set_xticks(x); ax[1].set_xticklabels(labels)
ax[1].set_ylabel("DiD"); ax[1].set_xlabel("Sampler")
ax[1].set_title("DiD = (Gen OFF−ON) − (Real OFF−ON)", fontsize=11)
fig.tight_layout(); fig.savefig(RES / "fig_t0_3_quant_onoff.png", dpi=180); plt.close(fig)

# ---- T0-4 ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
steps = ["dpm20", "dpm50", "dpm100"]
x = np.arange(3)
for lab, key, color, marker in [("KL", "kl", "#2b6cb0", "o"), ("VQ h", "vq_h", "#dd6b20", "s"), ("VQ Q(h)", "vq_q", "#38a169", "^")]:
    subkey = "dpm20_qh" if lab == "VQ Q(h)" else None
    vals = [d4["latent_fit"][key][("dpm20_qh" if lab == "VQ Q(h)" else "dpm20")]["patch_lfd"]["fid"],
            d4["latent_fit"][key][("dpm50_qh" if lab == "VQ Q(h)" else "dpm50")]["patch_lfd"]["fid"],
            d4["latent_fit"][key][("dpm100_qh" if lab == "VQ Q(h)" else "dpm100")]["patch_lfd"]["fid"]]
    ax[0].plot(x, vals, marker=marker, lw=2, color=color, label=lab)
ax[0].set_xticks(x); ax[0].set_xticklabels(["DPM20", "DPM50", "DPM100"])
ax[0].set_ylabel("Patch-LFD (48-d Frechet)"); ax[0].set_title("Whitened patch-level latent fit")
ax[0].legend(frameon=False); ax[0].grid(axis="y", alpha=.25)
for lab, key, color in [("KL", "kl", "#2b6cb0"), ("VQ", "vq", "#dd6b20")]:
    ts = [r["t"] for r in d4["t_bins"][key]]
    vals = [r["val"]["eps_mse"] for r in d4["t_bins"][key]]
    ax[1].plot(ts, vals, marker="o", lw=2, color=color, label=lab)
ax[1].set_yscale("log"); ax[1].set_xlabel("t bin"); ax[1].set_ylabel("val epsilon MSE (log)")
ax[1].set_title("Unweighted diffusion loss: KL fits eps better")
ax[1].legend(frameon=False); ax[1].grid(alpha=.25)
fig.tight_layout(); fig.savefig(RES / "fig_t0_4_latent_fit.png", dpi=180); plt.close(fig)

# ---- T0-5 ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
t0s = ["50", "100", "200", "300"]
x = np.arange(len(t0s))
for lab, tag, color, marker in [("KL", "kl", "#2b6cb0", "o"), ("VQ", "vq", "#dd6b20", "s")]:
    d = [d5["models"][tag]["t0"][t]["delta_fid_real"] for t in t0s]
    g = [d5["models"][tag]["t0"][t]["decoder_gain"] for t in t0s]
    ax[0].plot(x, d, marker=marker, lw=2, color=color, label=lab)
    ax[1].plot(x, g, marker=marker, lw=2, color=color, label=lab)
ax[0].set_xticks(x); ax[0].set_xticklabels(["t0=50", "t0=100", "t0=200", "t0=300"])
ax[0].set_ylabel("Delta FID (real SDEdit - base)"); ax[0].set_title("Real diffusion residual damage")
ax[0].legend(frameon=False); ax[0].grid(axis="y", alpha=.25)
ax[1].set_xticks(x); ax[1].set_xticklabels(["t0=50", "t0=100", "t0=200", "t0=300"])
ax[1].set_ylabel("Decoder gain G = DeltaFID / e_lat"); ax[1].set_title("Decoder amplification of real residual")
ax[1].legend(frameon=False); ax[1].grid(axis="y", alpha=.25)
fig.tight_layout(); fig.savefig(RES / "fig_t0_5_sdedit.png", dpi=180); plt.close(fig)
print("saved figures", RES)
