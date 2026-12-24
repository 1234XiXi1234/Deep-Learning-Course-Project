# 实验结果总览与 PPT 素材索引（全组统一口径）

> **数据集**：CelebA-HQ 全量 30,000 张人脸（统一 `128×128`，像素严格归一化至 `[-1, 1]`，固定划分 **27,000 训练 / 3,000 验证**）  
> **训练算力**：NVIDIA A800-SXM4-80GB（Stage 1 选型评测由 qqr 在 RTX 4090 完成；Stage 2 四组 60k 步训练与三大原位改进统一在同台 A800 上完成，同卡同口径测速）  
> **统一评测口径**：`torchvision` InceptionV3 (`IMAGENET1K_V1`) pool3 2048 维特征计算 FID；训练中 5k–40k 节点评 FID@1k（DDIM-50），60k 终评与全部改进评测统一评 **FID@3k**（与 3,000 张验证集等量对齐）。

---

## 一、全链路端到端成果速览（可直接放 PPT 总结页）

在**完全对齐参数量（~65M U-Net）、相同训练步数（60k）、相同批大小（BS=64）与相同验证集**条件下，本项目完成了从像素空间对照组到潜空间主线及三大原位改进的完整跃迁：

| 阶段 / 模型配置 | 负责人口径 | 参数量 | 纯训练显存 | 训练耗时 (A800) | 采样配置 | 采样吞吐 (img/s) | FID@3k ↓ | 相比上一步 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pixel-DDPM (LDM-1)** | lm（像素对照组） | 64.05M | 16.80 GB | 201.0 min (60k) | DDIM-50 | 14.98 | 30.71 | 像素基线 |
| **LDM-4 Vanilla (`vq-f4`)** | fyx（主线复现） | 64.64M | **4.20 GB** | **68.0 min** (60k) | DDIM-50 | 50.39 | **18.03** | **-12.68** |
| **+ 改进 1：Min-SNR-5**（训练端） | fyx | 64.64M | 4.20 GB | 67.3 min (60k) | DDIM-50 | 50.59 | **17.69** | **-0.34** (5k 快 -4.05) |
| **+ 改进 2：DPM-Solver++ 20 步**（采样端，零重训） | fyx | 64.64M | — | +0 min | DPM++ 20s | **122.78** | **16.94** *(17.17)* | **-0.75**（提速 2.4×） |
| **+ 改进 3：PatchGAN Decoder 微调**（解码端，零重训 U-Net） | fyx | 64.64M | — | +16.1 min (6 ep) | DPM++ 20s | **122.78** | **15.85** | **-1.10** |

> **端到端总收益（最终版 LDM-4 vs 像素空间 Pixel-DDPM）**：
> - **生成质量**：FID@3k 从 **`30.71` → `15.85`（净降 `14.86`）**；
> - **训练速度**：单步速度 `4.98 → 14.87 it/s`（**提速 `2.99×`**，同等 ~67 min 算力下 Pixel-DDPM 仅跑 20k 步、FID 高达 `46.91`）；
> - **训练显存**：纯训练峰值显存 `16.80 GB → 4.20 GB`（**降低 `4.00×`**，消费级显卡亦可轻松跑通）；
> - **采样速度**：从 `14.98 img/s`（Pixel DDIM-50）提升至 `122.78 img/s`（LDM-4 DPM++ 20s），**推理提速 `8.20×`**！
>
> *注：表中 DPM-Solver++ 20 步在 `sampler_benchmark`（seed=42）测得 `17.17`，在 `decoder_finetune_gan`（seed=819，同批 3,000 张潜变量对照测试）测得原解码器 `16.94` → 微调解码器 `15.85`（严格同噪声同潜变量配对，零方差偏差）。*

---

## 二、分模块完整实验数据

### 实验 0（模块一 · qqr）：Stage 1 五款官方自编码器实测选型

在 3,000 张 CelebA-HQ `128×128` 验证集上实测 CompVis 官方 OpenImages 预训练自编码器重建质量与潜空间压缩率：

| Stage 1 模型 | 类型 | 下采样倍率 `f` | 潜变量形状 | 空间+通道压缩比 | PSNR (dB) ↑ | SSIM ↑ | R-FID ↓ | 单图编解码 (ms) | 选型结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `kl-f4` | KL-VAE | 4 | `3×32×32` | 16× | **30.36** | **0.9046** | **3.61** | **7.60** | 重建上限最优 |
| **`vq-f4`** | **VQ-GAN** | **4** | **`3×32×32`** | **16×** | **29.65** | **0.9011** | **5.82** | 8.94 | **✅ 主线底座**（严格对齐原论文 CelebA-HQ 配置，`scale_factor=0.9303`） |
| `kl-f8` | KL-VAE | 8 | `4×16×16` | 48× | 25.62 | 0.7806 | 6.32 | 9.43 | 折中档位 |
| **`vq-f8`** | **VQ-GAN** | **8** | **`4×16×16`** | **48×** | 23.14 | 0.7129 | 8.97 | 11.45 | **✅ 副线压缩率对比底座**（`scale_factor=0.9736`） |
| `vq-f16` | VQ-GAN | 16 | `8×8×8` | 96× | 20.66 | 0.5898 | 20.13 | 13.45 | ❌ 过度压缩（五官明显失真，验证 Fig. 6 拐点） |

---

### 实验 1（模块二 · lm vs 模块三 · fyx）：空间压缩率对比（`f=1` vs `f=4` vs `f=8`）

严格控制三组 U-Net 参数量在 `64.0–66.0M`、Attention 统一仅放置于 `16×16` 与 `8×8` 分辨率、统一 BF16 + AdamW (`lr=1e-4`, `BS=64`, `EMA=0.999`, Linear Beta Schedule `1e-4→0.02`)：

| 模型 | 输入张量形状 | 参数量 | 纯训练峰值显存* | 训练速度 (it/s) | 60k 总耗时 | 5k FID@1k | 10k FID@1k | 20k FID@1k | 40k FID@1k | **60k FID@3k** | 同卡 DDIM-50 (img/s) | 同卡 DDIM-100 (img/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pixel-DDPM (`f=1`)** | `3×128×128` | 64.05M | 16.80 GB | 4.98 | 201.0 min | 141.17 | 60.88 | 46.91 *(67m)* | 40.05 | **30.71** | 14.91 | 7.48 |
| **LDM-4 (`vq-f4`)** | `3×32×32` | 64.64M | **4.20 GB** | **14.71** | **68.0 min** | 50.88 | 34.57 | 28.61 *(23m)* | 26.27 | **18.03** | **50.94** | **26.81** |
| **LDM-8 (`vq-f8`)** | `4×16×16` | 65.99M | **2.97 GB** | **18.81** | **53.2 min** | **44.59** | **33.93** | **28.15** *(18m)* | **25.40** | **16.64** | **68.14** | **36.00** |

> **关键发现（PPT 核心讲点）**：
> 1. **算力与显存碾压（复现论文 Fig. 6 & App. Fig. 17）**：在完全相同的 **67 分钟** A800 算力预算下，Pixel-DDPM 仅训到 20k 步（FID `46.91`，五官扭曲发糊），而 LDM-4 已跑完 60k 步（FID `18.03`）；即便让 Pixel-DDPM 多耗 **3 倍算力** 跑到 60k 步（201 分钟），其 FID 仍停在 `30.71`，被 LDM-4 甩开超过 `12.6` 分！
> 2. **`LDM-8` vs `LDM-4` 的深度洞察（极佳的 Q&A 亮点）**：`LDM-8` 因潜空间更紧凑（`4×16×16`），在有限 60k 步下全局分布收敛更快（训练仅 53 min、纯训练显存仅 `2.97 GB`、DDIM-50 吞吐高达 `68.1 img/s`、FID@3k 达 `16.64`）；但在 **视觉细节对比图**（`fig_exp1_faces_compare.png`）中可以清楚看到，`vq-f8` 解码器（自身 PSNR 仅 `23.14 dB`）会引入轻微的眼睛/嘴角高频伪影，而 `LDM-4` 结合三大改进后不仅 FID 进一步压低至 **`15.85`**，且人脸皮肤、瞳孔与发丝清晰度显著领先！

*\*注：纯训练峰值显存指前向+反向+优化器步峰值；训练中途执行在线 FID 评测时会临时加载 Stage 1 解码器与 InceptionV3（此时综合峰值约 `8.20 GB`）。*

---

### 实验 2（改进 1 · 训练端）：Min-SNR-$\gamma$ 损失加权（ICCV 2023）

将原论文 Eq. (2) 对所有时间步等权的 MSE 损失改为 $w_t = \min(\text{SNR}(t), \gamma) / \text{SNR}(t)$（$\gamma = 5.0$），抑制高信噪比阶段（低 $t$）过大梯度对低信噪比语义构图阶段（高 $t$）的干扰：

| 模型 | 5k FID@1k | 10k FID@1k | 20k FID@1k | 40k FID@1k | **60k FID@3k (DDIM-50)** | 额外算力开销 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LDM-4 Vanilla (Eq. 2) | 50.88 | **34.57** | 28.61 | 26.27 | 18.03 | 0% |
| **LDM-4 + Min-SNR-5** | **46.83** (**-4.05**) | 34.95 (+0.38) | **28.43** (-0.18) | **25.42** (**-0.85**) | **17.69** (**-0.34**) | **0%（仅 3 行代码）** |

> **亮点**：早期 5k 步即领先 `4.05` FID，中后期 40k/60k 持续占优，且训练耗时反而略快（`67.3 min` vs `68.0 min`），零额外显存、零额外参数。

---

### 实验 3（改进 2 · 采样端，零重训）：DPM-Solver++ 少步采样加速（NeurIPS 2022）

直接加载同一个 `LDM-4 + Min-SNR-5` 权重，**零重训**评测 3 类采样器共 14 组步数配置（每组严格生成 3,000 张计算 FID@3k 与同卡吞吐）：

| 采样器 | 10 步 FID / 吞吐 | 20 步 FID / 吞吐 | 50 步 FID / 吞吐 | 100 步 FID / 吞吐 | 200 / 250 步 FID / 吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DDPM** (随机 SDE) | 56.03 / 161.9 img/s | 34.09 / 109.0 img/s | 21.95 / 50.2 img/s | 19.04 / 26.5 img/s | *(250s)* 16.33 / 10.9 img/s |
| **DDIM** (原论文基线) | 33.95 / 183.0 img/s | 22.85 / 110.7 img/s | 17.89 / 50.9 img/s | 16.68 / 26.8 img/s | *(200s)* 16.22 / 13.8 img/s |
| **DPM-Solver++** (二阶 ODE) | **22.11** / **196.5 img/s** | **17.17** / **122.8 img/s** | **15.97** / **58.0 img/s** | **15.81** / **30.8 img/s** | — |

> **亮点（直击论文 Sec. 5 Limitation #1）**：
> - **10 步**即可达到 DDIM-20 水平（`22.11` vs `22.85`），吞吐高达 **`196.5 img/s`**；
> - **20 步（`17.17` @ `122.8 img/s`）** 全面超越 **DDIM-50（`17.89` @ `50.9 img/s`，提速 `2.41×`）** 和 **DDPM-100（`19.04` @ `26.5 img/s`，提速 `4.63×`）**；
> - **50 步（`15.97` @ `58.0 img/s`）** 直接击败 **DDIM-200（`16.22` @ `13.8 img/s`，提速 `4.20×`）** 和 **DDPM-250（`16.33` @ `10.9 img/s`，提速 `5.30×`）**！

---

### 实验 4（改进 3 · 解码端，零重训 U-Net）：Decoder-only 领域微调与感知-失真消融

严格冻结 `vq-f4` 的 `encoder`、`quant_conv` 与 `quantize` 离散码本（潜空间分布完全不变，**Stage 2 扩散 U-Net 零重训**），仅微调 `post_quant_conv + decoder`（在 CelebA-HQ 27k 训练集上仅需 **16 分钟**）：

| 解码器方案 | 损失函数 | Val PSNR (dB) ↑ | Val SSIM ↑ | Val R-FID ↓ | Drop-in Gen FID@3k ↓ *(同 3k 潜变量, DPM++ 20s)* |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **官方 `vq-f4`** (OpenImages 通用权重) | 预训练基线 | 29.53 | 0.9000 | 5.78 | 16.94 |
| **Decoder-FT (纯重建，无 GAN)** | `L1 + 0.15·VGG16` (8 ep) | **31.46 (+1.93)** | **0.9247 (+0.025)** | 6.30 (+0.52) | *(呈现经典感知-失真权衡)* |
| **Decoder-FT + PatchGAN（最终方案）** | **`L1 + 0.5·VGG16 + 0.05·PatchGAN Hinge` (6 ep)** | **30.53 (+1.00)** | **0.9123 (+0.012)** | **5.61 (-0.17)** | **15.85 (-1.10!)** |

> **亮点（直击论文 Sec. 5 Limitation #2 + 完美呼应 Sec. 3.1 理论）**：
> 1. **为什么不能只用 L1+VGG 微调？** 我们用消融实验亲手复现了经典的 **Perception–Distortion Trade-off（感知-失真权衡）**：纯 L1+VGG 虽然让 PSNR 飙升 `+1.93 dB`（达到 `31.46 dB`），却因缺少对抗判别器约束导致高频纹理略微平滑，R-FID 反而上升至 `6.30`——这恰恰反向证明了 **LDM Sec. 3.1 引入 PatchGAN 判别器的核心必要性**！
> 2. **加入轻量 PatchGAN 后全面胜利**：仅 16 分钟微调，三项重建指标（PSNR `+1.00 dB`、SSIM `+0.012`、R-FID `-0.17`）**同时超越官方权重**；将其直接热插拔替换到完全未重训的 `LDM-4 + Min-SNR-5`（DPM-Solver++ 20 步）上，**同一批 3,000 个潜变量的生成 FID 从 `16.94` 直降至 `15.85`（净降 `1.10` 分）**，肉眼可见牙齿、眼部高光与皮肤质感更自然干净！

---

## 三、PPT 高清图表与样图素材索引（全部已存仓库，直接插入 PPT）

### 1. 模块一（qqr）素材
| 文件路径 | 内容说明 | 建议放置页 |
| :--- | :--- | :--- |
| [`ldm-project/data/preview_grid.png`](../ldm-project/data/preview_grid.png) | CelebA-HQ `128×128` 验证集 8×8 样本预览 | 数据集与实验设置页 |
| [`ldm-project/stage1_eval/fig_stage1_full_compare.png`](../ldm-project/stage1_eval/fig_stage1_full_compare.png) | 5 款官方 Stage 1 自编码器全图重建对比 | Stage 1 实测选型页 |
| [`ldm-project/stage1_eval/fig_stage1_zoom_compare.png`](../ldm-project/stage1_eval/fig_stage1_zoom_compare.png) | 5 款 Stage 1 眼/鼻/唇局部放大对比（凸显 `f=4` 清晰 vs `f=16` 崩溃） | Stage 1 细节对比页 |

### 2. 模块二（lm）& 模块三（fyx）核心对比图表（统一位于 `ldm-project/outputs/ppt_figures/`）
| 图表文件 | 内容说明 | 建议放置页 |
| :--- | :--- | :--- |
| [`fig_exp1_pixel_vs_ldm.png`](../ldm-project/outputs/ppt_figures/fig_exp1_pixel_vs_ldm.png) | **核心双图**：FID vs 步数（复现 Fig. 6） & FID vs A800 训练分钟数（复现 App. Fig. 17），含 67 分钟等算力标注 | 基准复现主战果页（lm/fyx 衔接） |
| [`fig_exp1_faces_compare.png`](../ldm-project/outputs/ppt_figures/fig_exp1_faces_compare.png) | **4 列视觉大对比**：Pixel@20k(67m) vs Pixel@60k(201m) vs LDM-8@60k(53m) vs LDM-4+三大改进(15.85) | 视觉生成质量对比页 |
| [`fig_exp3_denoising_trajectory_labeled.png`](../ldm-project/outputs/ppt_figures/fig_exp3_denoising_trajectory_labeled.png) | **潜空间去噪全轨迹**（4 组人脸从 $t=1000$ 纯噪到 $t=0$ 清晰生成，带时间步标注） | 扩散逆过程直观演示页（lm 或 fyx） |
| [`fig_exp2_minsnr_convergence.png`](../ldm-project/outputs/ppt_figures/fig_exp2_minsnr_convergence.png) | **改进 1 曲线**：Vanilla LDM-4 vs +Min-SNR-5 收敛加速对比（标注 5k 步 `-4.05`） | 改进 1（训练端）页 |
| [`fig_exp3_sampler_pareto.png`](../ldm-project/outputs/ppt_figures/fig_exp3_sampler_pareto.png) | **改进 2 双图**：FID vs 采样步数 & 吞吐-质量帕累托前沿（复现 Fig. 7，标注 DPM++ 20 步 2.4× 提速） | 改进 2（采样端）定量页 |
| [`fig_exp3_sampler_matrix_labeled.png`](../ldm-project/outputs/ppt_figures/fig_exp3_sampler_matrix_labeled.png) | **改进 2 固定种子 3×4 视觉矩阵**：DDPM（随机变脸）vs DDIM（10 步糊）vs DPM-Solver++（10–20 步即锐利） | 改进 2（采样端）视觉页 |
| [`fig_exp4_decoder_finetune.png`](../ldm-project/outputs/ppt_figures/fig_exp4_decoder_finetune.png) | **改进 3 双图**：左图 3 方案感知-失真消融（PSNR vs R-FID）；右图零重训 U-Net 热插拔 Drop-in Gen FID (`16.94 → 15.85`) | 改进 3（解码端）定量页 |
| [`fig_exp4_decoder_visual_compare.png`](../ldm-project/outputs/ppt_figures/fig_exp4_decoder_visual_compare.png) | **改进 3 视觉对比**：左 GT / 原 vq-f4 / FT-GAN 重建；右同潜变量原解码器 vs FT-GAN 生成人脸配对 | 改进 3（解码端）视觉页 |
| [`fig_exp5_end_to_end_summary.png`](../ldm-project/outputs/ppt_figures/fig_exp5_end_to_end_summary.png) | **端到端阶梯总览图**：从 Pixel-DDPM (`30.71`) 一步步降到最终版 LDM-4 (`15.85`)，汇总 4 项总提升 | 全篇高光收尾页 |

### 3. 备选原始 16 宫格样图与多张固定种子矩阵
- `ldm-project/outputs/pixel_ddpm_base/samples/step_005000..060000_grid16.png`（Pixel-DDPM 训练演进过程）
- `ldm-project/outputs/ldm4_vqf4_minsnr5/samples/step_005000..060000_grid16.png`（LDM-4 训练演进过程）
- `ldm-project/outputs/sampler_benchmark/matrix_3x4_face{0,1,2,3}.png`（4 张不同人脸的 3×4 采样器对比矩阵）
- `ldm-project/outputs/decoder_finetune_gan/val_recon_gt_orig_ftgan.png`（完整 8 张人脸重建三列对比）

---

## 四、现场 10 分钟 Q&A 高频问题与实证回应弹药库

1. **Q：为什么 `LDM-8` 的 60k FID (`16.64`) 甚至比 `LDM-4 Vanilla` (`18.03`) 还略低？那为什么主线选 `vq-f4`？**
   - **A**：在 `128×128` 分辨率下，`vq-f8` 把潜变量压到了 `4×16×16`（仅 1,024 维），因此 60k 步内扩散模型更容易拟合全局人脸结构，收敛更快、显存更省（`2.97 GB`）；但从 Stage 1 实测看，`vq-f8` 本身的重建上限仅 PSNR `23.14 dB` / R-FID `8.97`（`vq-f4` 为 `29.65 dB` / `5.82`），放大 `LDM-8` 生成图可见眼睛和牙齿细节存在明显解码失真。而 `LDM-4` 叠加我们的三大改进后，在保持高保真五官细节的同时将 FID 压低至 **`15.85`**，全面反超 `LDM-8`！
2. **Q：改进 3 只微调 Decoder 而不微调 Encoder，为什么 U-Net 不用重新训练？**
   - **A**：因为 `encoder`、`quant_conv` 和离散码本 `quantize` 全部严格冻结，输入到 Stage 2 的潜空间分布 $p(z)$ **比特级完全不变**；Stage 2 扩散模型生成的潜变量 $\hat{z}_0$ 依然落在同一个码本空间内，只是负责从潜变量映射回像素空间的 `decoder` 更适配 CelebA-HQ `128×128` 人脸分布，因此实现了 **16 分钟微调、零重训 U-Net、Drop-in Gen FID 直降 `-1.10`**（类似于 Stability AI 官方后来发布 `sd-vae-ft-mse / ema` 的工程范式，且我们进一步证明了加入 PatchGAN 判别器才能打破感知-失真权衡）。
3. **Q：为什么固定种子 3×4 矩阵里，DDPM 四列生成的不是同一个人，而 DDIM 和 DPM-Solver++ 四列是同一个人？**
   - **A**：这直观展示了随机采样与确定性采样的本质区别！DDPM 每一步逆向去噪都会注入新的高斯随机噪声 $\sigma_t \epsilon$，采样步数不同导致噪声注入次数与轨迹完全不同，因此虽然起始 $x_T$ 相同但最终落到了不同人脸；而 DDIM（$\eta=0$）和 DPM-Solver++ 求解的是**确定性概率流 ODE**，固定初始噪声 $x_T$ 对应唯一确定的潜空间终端人脸，因此不同步数收敛向同一张脸，更能一针见血地对比出 **10 步时 DDIM 仍发糊而 DPM-Solver++ 已清晰锐利**。
