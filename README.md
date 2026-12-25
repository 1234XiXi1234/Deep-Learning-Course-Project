# Deep Learning Course Project — Latent Diffusion Models (LDM)

> **课程**：《神经网络与深度学习》翻转课堂项目（占比 20%）  
> **选定论文**：*High-Resolution Image Synthesis with Latent Diffusion Models*（CVPR 2022，Rombach et al.，Stable Diffusion 奠基之作）  
> **团队成员**：**qqr**（模块一） · **lm**（模块二） · **fyx**（模块三）  
> **共享算力**：RTX 4090 (24GB) + 学校 HPC NVIDIA A800 (80GB)  
> **汇报形式**：**40 分钟全员 PPT 报告**（论文前置与方法 + 全套复现与改进实证）+ **10 分钟现场提问讨论**

---

## 一、全链路核心实验战果速览（12 项实验全闭环 ✅）

本项目在 **CelebA-HQ 全量 30,000 张人脸数据集（`128×128`，固定 `27k 训练 / 3k 验证` + 30k 对齐英文描述）** 上，完整覆盖了 LDM 原论文 **Sec. 4.1–4.5 全部核心实验**（压缩率权衡、无条件生成、Cross-Attention 文生图、Spatial Concat 4×超分、人脸补全），并落地了 **训练/采样/解码全链路三大原位改进** 与 **无混淆因果消融、3 种子统计审计、Table 8 (`KL-f4 vs VQ-f4`) 复现及长步数缩放研究**：

| 实验 / 配置 | 对应论文板块 | 参数量 | 纯训练显存 | A800 耗时 | 采样 / 解码方案 | 核心指标 (**FID@3k ↓** / 辅助指标) | 核心亮点 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pixel-DDPM (`f=1`)** *(lm)* | Sec. 4.1 基线 | 64.05M | 16.80 GB | 201.0m (60k) | DDIM-50 (`15 img/s`) | `30.71` *(3-seed: `33.20±0.18`)* | 同 67m 算力仅跑 20k 步 (`46.91`) |
| **LDM-8 (`vq-f8`)** *(副线)* | Sec. 4.1 压缩 | 65.99M | **2.97 GB** | **53.2m** (60k) | DPM++ 20s (`207 img/s`) | `16.51` *(3-seed DDIM: `16.58±0.15`)* | 5.7× 省显存，但受 `vq-f8` 限制卡在 `16.51` |
| **LDM-4 Vanilla (`vq-f4`)** | Sec. 4.1–4.2 | 64.64M | **4.20 GB** | **68.0m** (60k) | DDIM-50 (`50 img/s`) | `18.03` *(3-seed: `18.29±0.15`)* | **3.0× 提速、4.0× 省显存、FID -12.68** |
| **+ 改进 1：Min-SNR-5** | 训练端加速 | 64.64M | 4.20 GB | 67.3m (60k) | DDIM-50 (`51 img/s`) | `17.69` *(3-seed: `17.96±0.22`)* | **5k 步快 -4.05；3/3 种子稳定胜 Vanilla** |
| **+ 改进 2：DPM-Solver++** | Sec. 5 Lim. #1 | 64.64M | — | +0m (零重训) | DPM++ 20s (`123–163 img/s`) | `16.94` *(50s: `15.76`)* | **20s 比 DDIM-50 快 2.4× 且质量更优** |
| **+ 改进 3：无混淆 Decoder-FT** | Sec. 5 Lim. #2 | 64.64M | — | +17m / +35m | DPM++ 50s + **`0.5·VGG` / `FT-GAN+`** | **`14.11`** *(P=0.745, R=0.500)* / **R-FID `5.38`** | **零重训 UNet！无条件最高纪录，对齐 Table 1！** |
| **Text-to-Face LDM-4** | **Sec. 4.3.1** | 87.76M | 5.21 GB | 59.0m (40k) | DPM++ 25s, **CFG `s=2.0`** | **`FID 14.20`**, **CLIP `26.81`** | **CLIP `Q, K, V` 跨模态热力图精准锁五官！** |
| **4× Latent SR (`32→128`)** | **Sec. 4.4** | 64.64M | 4.20 GB | 67.6m (60k) | Spatial Concat + `FT-GAN+` | **`FID 10.10`** *(Bicubic `93.4`, L1 `33.9`)* | **P=0.974, R=0.951，绝佳感知-失真教科书！** |
| **Latent Face Inpainting** | **Sec. 4.5** | 64.65M | 4.55 GB | 107.8m (50k) | Spatial Concat (`in_ch=7`) | **小掩码 `2.35`** / **大掩码 `7.19`** | **完胜 RePaint (`4.59/13.32`)，50% 半脸零接缝！** |
| **`KL-f4` vs `VQ-f4` 消融** | **Table 8 验证** | 64.64M | 4.17 GB | 67.6m (60k) | DDIM-50 / DPM++ 50s | `KL`: `19.48/17.39` vs **`VQ`: `17.84/15.95`** | **完美复现 Table 8：Stage 1 反转 Stage 2！** |
| **长步数缩放 (`60k→156.9k`)** | Scaling Law | 64.64M | 4.17 GB | +110.2m | HFlip 54k + DPM++ 50s | 原解码 `15.27` / `+FT-GAN+` **`14.59`** | 90k 达 DDIM 最优 (`16.80`)，定位过拟合拐点 |

> **端到端总提升（最终版无条件 LDM-4 vs 像素版 Pixel-DDPM）**：**FID `30.71 → 14.11 (-16.60, -54.1%)` · 训练提速 `3.0×` · 训练显存降 `4.0×` · 采样提速 `8.2×–10.8×`！**

![End-to-End Cumulative Improvement Roadmap](ldm-project/outputs/ppt_figures/fig_exp5_end_to_end_summary.png)

---

## 二、团队分工与项目进度看板

| 成员 | 模块与定位 | 核心代码与实验职责 | 40 分钟 PPT 分工 | 当前状态 |
| :--- | :--- | :--- | :--- | :---: |
| **qqr** | **模块一**：背景 + 基建 + Stage 1 选型 | ① `128×128` CelebA-HQ 预处理/固定划分/`dataset.py`<br>② 5 款官方 Stage 1 重建指标（PSNR/SSIM/R-FID）与局部放大图<br>③ 标定 `scale_factor`、预缓存潜变量与共用 `eval_metrics.py` | **第 1 棒（11–12 min）**<br>痛点引入、感知 vs 语义压缩（Fig. 2）、Stage 1 原理与 5 款实测选型 | ✅ **全部完成** |
| **lm** | **模块二**：Diffusion 核心理论 + 像素对照组 | 复现 **像素空间对照组 `Pixel-DDPM (LDM-1)`**（64.05M 参数、60k 步、3 种子统计审计与同卡吞吐实测） | **第 2 棒（14–15 min）**<br>DDPM/DDIM/CFG 前置速通、LDM 潜空间扩散（Sec. 3.2）、Cross-Attention / Concat 条件机制（Sec. 3.3） | ✅ **实验已完成**<br>⏳ PPT 制作中 |
| **fyx** | **模块三**：LDM 全套复现 + 改进 + 拓展 + 统筹 | ① 复现 `LDM-4 / LDM-8 / KL-f4` 与 `Pixel-DDPM` 全面对比<br>② **Min-SNR-5**、**DPM-Solver++** 14 组采样评测、**无混淆 Decoder-FT** 因果消融<br>③ **Sec. 4.3.1 Text-to-Face (`Q/K/V`)**、**SLERP & SDEdit**、**Sec. 4.4 4×SR**、**Sec. 4.5 Inpainting**、**156.9k Scaling** 与 20 张高清 PPT 图表 | **第 3 棒（13–14 min）**<br>原论文 Sec. 4 核心实验与全组实证精讲、三大改进 + 无混淆消融、文生图/超分/补全高光展示、局限与前沿演进 | ✅ **全 12 项实验与 20 张出图完成**<br>⏳ PPT 制作中 |

---

## 三、文档与 PPT 素材导航

- 🌐 **[交互式可视化实验展示网页（克隆/下载后双击直接用浏览器打开）](report.html)**
- 📖 **[完整实验过程、工程实录与结果详报（Markdown 全文）](docs/05_完整实验过程与结果详报.md)**
- 🏆 **[实验结果总览与 20 张 PPT 图表逐页索引（含 6 题答辩 Q&A 弹药库）](docs/04_实验结果汇总与PPT素材索引.md)**
- 📊 **[高清 PPT 图表目录（共 20 张 220 DPI，直接拖入 PPT）](ldm-project/outputs/ppt_figures/)**
- 📘 **[项目总计划与实验规范（含 40 分钟 PPT 时间轴）](docs/00_项目计划与实验规范.md)**
- 📄 **[交接文档 — qqr（模块一）](docs/01_交接文档_qqr_模块一.md)** · **[交接文档 — lm（模块二）](docs/02_交接文档_lm_模块二.md)** · **[行动指南 — fyx（模块三）](docs/03_行动指南_fyx_模块三.md)**
- 📑 **[原论文正文 1:1 中英对照 PDF（第 1–9 页，不含附录）](paper/16-Latent_Diffusion_Models_中英对照正文.pdf)**
- 🗂️ **[数据集下载与预处理说明](ldm-project/README.md)**

---

## 四、高光拓展视觉一览

### 1. Cross-Attention (`Q, K, V`) 词级热力图（Sec. 4.3.1 Text-to-Face）
![Cross-Attention Heatmaps](ldm-project/outputs/ppt_figures/fig_exp6_t2i_cross_attn_heatmaps.png)

### 2. Sec. 4.4 4× 超分 & Sec. 4.5 人脸补全（Spatial Concat 条件机制）
![4x Super-Resolution Showcase](ldm-project/outputs/ppt_figures/fig_exp9_sr4x_showcase.png)
![Face Inpainting Showcase](ldm-project/outputs/ppt_figures/fig_exp10_inpaint_showcase.png)
