# T0-3 / T0-4 / T0-5 Phase 0 results (2026-12-26)

Executed on 3090 (`n=3000` val), not A800.  
KL: `ldm4_klf4_60k_ema.pt` (internal step 40000). VQ: `ldm4_vqf4_minsnr5_60k_ema.pt` (step 60000).

Files:

- `t0_3.json`: VQ Quant ON/OFF DiD, KL 3 seeds (DPM50/DDIM50), Vanilla VQ DPM curves, FID mean/cov decomposition.
- `t0_4.json`: whitened latent fit (W-SWD, Patch-LFD, outlier, PSD) + t-binned train/val epsilon MSE and x0 NMSE.
- `t0_4_latent_fit.json`: intermediate latent fit only.
- `t0_5.json`: SDEdit real residual roundtrip, same-RMS white-noise control, decoder gain.
- `fig_t0_3_quant_onoff.png`, `fig_t0_4_latent_fit.png`, `fig_t0_5_sdedit.png`.

Code: `ldm-project/code_exp/t0_common.py`, `t0_3.py`, `t0_4.py`, `t0_5.py`.  
Analysis: `docs/09_T0-3_4_5_Phase0结果_20261226.md`.

Caveats: KL is 40k, VQ 60k; no new training FID; T0-5 white-noise control is an extreme same-RMS control.
