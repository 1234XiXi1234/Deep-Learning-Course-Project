# Stage 2 机理诊断：KL-f4 vs VQ-f4（2026-12-25 新增）

本目录是给 `qqr_supplement_results_20261225` 的 **Stage 2 机理补充**，只做纯推理诊断，不重新训练 Stage 2，也不替代 fyx 的生成主表。要回答的问题是：

> Stage 1 重建上 KL-f4 优于 VQ-f4；为什么在 Stage 2 生成上反而是 VQ-f4 的 FID 更好？

所有实验都在 gpu4（10×RTX 3090，单卡）上完成；数据为 CelebA-HQ val 3,000 张（128×128），Stage1 权重和 latent 口径与包内 `full_20261225` 一致。

## 1. 协议与权重

- Stage2 权重来自 GitHub Release `weights-v1`：
  - KL：`ldm4_klf4_60k_ema.pt`
  - VQ：`ldm4_vqf4_minsnr5_60k_ema.pt`
- **重要**：KL 文件名带 60k，但 checkpoint 内部 `step=40000`（`fid_3k=18.6738`）；VQ 内部 `step=60000`（`fid=17.6917`）。C 实验使用 KL 的 **40k best** 与 VQ 的 **60k**；引用时不能写成“同为 60k”。
- A/B 只用 Stage1 模型推理，不训练、不生成图像。
- C 用 DPM-Solver++ 50 步、seed=42，分别为 KL/VQ 各生成 1,000 个 latent；只计算 latent 统计和量化误差，不重新计算生成 FID。
- gpu4 的 `dinomaly` 环境原本没有 `diffusers`；本次把 `diffusers==0.35.2` 安装到用户目录 `~/qqr_stage1_work/diffusers_libs`，通过 `PYTHONPATH` 使用，未改共享环境。
- 复现脚本在 `ldm-project/code_exp/`（`quick_mech.py` 等），依赖 `models.py`、`eval_stage1.py`、`eval_metrics.py` 的接口。

## 2. A：latent 几何盘点

![Latent geometry](results/fig_latent_geometry.png)

统计对象：3,000 张 val 图的 latent；KL 是 posterior mean，VQ 是 pre-quant `h`，同时统计量化后 `q(h)`。所有值都在各自 `scale_factor` 缩放后的空间里计算。

| 指标 | KL-f4 z | VQ-f4 h (pre-quant) | VQ-f4 q (post-quant) |
|---|---:|---:|---:|
| 有效秩 | **102.06** | 684.82 | 684.13 |
| excess kurtosis | **1.006** | -0.129 | -0.164 |
| 逐通道 std | 1.258 / 1.017 / 0.482 | 0.778 / 0.965 / 1.173 | 0.774 / 0.961 / 1.169 |
| lag-1 空间自相关 | **0.761** | 0.349 | 0.350 |
| 量化残差相对 MSE | — | 0.00534（0.53%） | — |

- **KL 才是更 compact、更平滑的 latent**：有效秩 102 vs 685，空间自相关 0.76 vs 0.35。因此“VQ 码本让 latent 更紧致，所以扩散更好拟合”这个解释与 A 的数据相反。
- VQ 的 pre-quant `h` 更接近高斯（峰度约 0），逐通道尺度也比 KL 更均衡；KL 峰度 1.006、逐通道 std 从 0.48 到 1.26，尾部更重、尺度更不均。
- VQ 的 `q(h)` 与 `h` 的几何统计几乎一样；VQ Stage2 实际输入是 `h`，不是 `q(h)`。
- 结论只覆盖“统计上的紧致/高斯/平滑”，不是“扩散更容易拟合”的因果证明。

## 3. B：decoder 对 latent 噪声的鲁棒性

![Decoder robustness](results/fig_decoder_robustness.png)

在 256 张 val 图的 scaled latent 上加各向同性高斯噪声（σ=0/0.05/0.1/0.25/0.5/1.0，3 个 noise seed），然后按实际管线解码：

- KL：`decode(z + noise)`
- VQ：`decode(quantize(h + noise))`
- 额外的 VQ no_quant：`decode(h + noise)`，只作诊断

PSNR（dB，256 张 val，seed 平均）：

| σ | KL-f4 | VQ-f4 quant | VQ-f4 no_quant |
|---:|---:|---:|---:|
| 0.00 | **30.36** | 29.64 | 29.83 |
| 0.10 | 28.01 | 28.97 | 29.12 |
| 0.25 | **22.90** | **26.36** | **26.35** |
| 0.50 | 17.26 | 21.49 | 21.28 |
| 1.00 | 12.72 | 14.66 | 14.07 |

- σ≥0.1 后 VQ 曲线明显更平；σ=0.5 时 KL 17.26 dB，VQ 约 21.3–21.5 dB。
- VQ 内部 quant/no_quant 几乎一样；按通道 std 归一化加噪后，KL 在 σ=0.25 为 23.01 dB（与 22.90 几乎一样），说明差距不是“KL 通道 std 不均”单独造成的。
- **限制**：`no_quant` 把连续 `h` 喂给只训练过 `q(h)` 的 decoder，是 off-distribution 诊断，不是可部署改进；B 是端到端 pipeline 鲁棒性，混合了 decoder 架构/训练差异与量化，不能纯归因于 quantizer。
- 但 B 是当前最强的线索：VQ decoder 对 latent 扰动更宽容，可能让生成 latent 的少量误差在解码时被吸收。

## 4. C：Stage2 生成 latent 的量化误差与离流形程度

![Generated latent diagnostics](results/fig_generated_latent_diagnostics.png)

- KL 用 40k best、VQ 用 60k；DPM-Solver++ 50，seed 42，各 1,000 个 latent。
- **VQ 量化误差**：真实 latent 0.5341% vs 生成 latent 0.5310%（相对 MSE；gen/real=0.994）。
- **最近邻距离比**（生成 latent 到真实 latent / 真实 latent 到真实 latent）：KL 0.9904，VQ 0.9890；两者都 <1，没有“生成 latent 明显离流形”的信号。
- 因此 C **不支持**“解码端量化在额外修正生成 latent 的离流形误差”这个假设；量化器在真实/生成 latent 上的作用几乎一样。

## 5. 结论

1. **“VQ latent 更 compact、更平滑，所以扩散更容易拟合”不成立**：A 显示 KL 才是更低秩、更平滑的。
2. KL 的“重尾、逐通道尺度不均”成立；VQ 更接近高斯、尺度更均衡，但这些是表示差异，尚未证明因果。
3. **VQ decoder/pipeline 对 latent 噪声明显更鲁棒**，是当前更强的候选；B 的 quant/no_quant 对照说明量化器不是主要来源。
4. **C 否定 quantizer/off-manifold 假设**：生成 latent 没有更大的量化误差，也没有离流形。
5. 最稳妥的表述：**KL/VQ 的 Stage 2 反转不能用“VQ 更紧致”解释；当前线索指向 VQ 表示/decoder 的鲁棒性，需进一步用受控 Stage1 重训或 decoder 对照确认。**

## 6. 限制

- 单数据集、单分辨率、单 seed；Stage1 是官方 OpenImages 预训练，不是“只改正则化”的受控重训。
- B 是端到端 pipeline 鲁棒性，混合 decoder 架构、训练目标和量化；不能当作纯因果。
- C 的 KL 是 40k best、VQ 是 60k；两者不同步数；生成 latent 只用 1,000 样本、DPM++ 50。
- C 不是新生成主表；Stage 2 的生成 FID 仍以 fyx 的 `docs/04`、`docs/05` 和相关 `metrics.json` 为准。
- A 的有效秩按 3,000 张 val 的协方差计算；样本数 < 3072 维，绝对数值受样本数影响，但 KL/VQ 的相对差异很大，方向稳定。
- 只测了 `kl-f4` / `vq-f4`；`f=8`、其他域或正则强度未覆盖。

## 7. 文件与复现

- 图：`results/fig_latent_geometry.png`、`results/fig_decoder_robustness.png`、`results/fig_generated_latent_diagnostics.png`
- 机器可读结果：`results/quick_mechanism.json`（A 几何 + B 鲁棒性）、`results/quick_channelnoise.json`（按通道 std 归一化对照）、`results/quick_c_vq.json`（C 量化误差 + NN 比值）
- 代码（在 `ldm-project/code_exp/`）：
  - `../../code_exp/quick_mech.py`：A/B 主脚本
  - `../../code_exp/quick_mech_channelnoise.py`：按通道 std 归一化噪声的对照
  - `../../code_exp/quick_c.py`：C 的生成 + NN 距离；注意其中 VQ quantizer 用 batch 128 会 OOM
  - `../../code_exp/quick_c_vq.py`：C 的 VQ 量化误差补算（batch 8），最终 C 量化数值来自这里
  - `../../code_exp/plot_quick_mech.py`、`../../code_exp/plot_quick_c.py`：绘图脚本
- 服务器原始输出：`/home/qiuqianrou/qqr_stage1_work/full/diffusion/ldm-project/stage1_extension/quick_results/`
- Stage2 权重不在本包内，位于 gpu4 `.../stage1_extension/stage2_ckpts/` 或 GitHub Release `weights-v1`。
