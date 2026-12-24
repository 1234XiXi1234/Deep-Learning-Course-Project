# Deep Learning Course Project — Latent Diffusion Models (LDM)

> **课程**：《神经网络与深度学习》翻转课堂项目（占比 20%）  
> **选定论文**：*High-Resolution Image Synthesis with Latent Diffusion Models*（CVPR 2022，Rombach et al.，Stable Diffusion 奠基之作）  
> **团队成员**：**qqr**（模块一） · **lm**（模块二） · **fyx**（模块三）  
> **共享算力**：RTX 4090 (24GB) + 学校 HPC NVIDIA A800 (80GB)  
> **汇报形式**：**40 分钟全员 PPT 报告**（论文前置与方法 + 代码复现与改进实验）+ **10 分钟现场提问讨论**

---

## 一、核心实验战果速览（全流程已跑通 ✅）

本项目在 **CelebA-HQ 全量 30,000 张人脸数据集（统一 `128×128`，固定 `27k 训练 / 3k 验证`）** 上，严格对齐 U-Net 参数量（~65M），完成了从 **Stage 1 五款选型 → 像素 vs 潜空间基准复现（`f=1 / 4 / 8`）→ 训练/采样/解码全链路三大原位改进** 的完整实验闭环：

| 阶段 / 模型配置 | 负责模块 | 参数量 | 纯训练显存 | A800 训练耗时 | 采样方案 | 吞吐 (img/s) | FID@3k ↓ | 核心亮点 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pixel-DDPM (`f=1`)** | 模块二（lm） | 64.05M | 16.80 GB | 201.0 min (60k) | DDIM-50 | 14.98 | 30.71 | 同 67 min 算力仅跑 20k 步 (FID 46.9) |
| **LDM-8 (`vq-f8`)** | 模块三（副线） | 65.99M | **2.97 GB** | **53.2 min** (60k) | DDIM-50 | 68.00 | 16.64 | 5.7× 省显存，但 `f=8` 解码五官略糊 |
| **LDM-4 Vanilla (`vq-f4`)** | 模块三（主线） | 64.64M | **4.20 GB** | **68.0 min** (60k) | DDIM-50 | 50.39 | **18.03** | **3.0× 训练提速、4.0× 省显存、FID -12.68** |
| **+ 改进 1：Min-SNR-5** | 训练端 | 64.64M | 4.20 GB | 67.3 min (60k) | DDIM-50 | 50.59 | **17.69** | 5k 步早期收敛快 **-4.05 FID**，零开销 |
| **+ 改进 2：DPM-Solver++ 20s** | 采样端（零重训） | 64.64M | — | +0 min | DPM++ 20s | **122.78** | **16.94** *(17.17)* | **2.4× 提速**同时反超 DDIM-50 / DDPM-100 |
| **+ 改进 3：PatchGAN Decoder FT** | 解码端（零重训 U-Net） | 64.64M | — | +16.1 min | DPM++ 20s | **122.78** | **15.85** | **Drop-in FID 再降 -1.10**，R-FID `5.78→5.61` |

> **端到端总提升（最终版 LDM-4 vs 像素版 Pixel-DDPM）**：**FID `30.71 → 15.85 (-14.86)` · 训练提速 `3.0×` · 训练显存降 `4.0×` · 采样提速 `8.2×`！**

![End-to-End Cumulative Improvement Roadmap](ldm-project/outputs/ppt_figures/fig_exp5_end_to_end_summary.png)

---

## 二、团队分工与项目进度看板

| 成员 | 模块与定位 | 核心代码与实验职责 | 40 分钟 PPT 分工 | 当前状态 |
| :--- | :--- | :--- | :--- | :---: |
| **qqr** | **模块一**：背景 + 基建 + Stage 1 选型 | ① `128×128` CelebA-HQ 预处理/固定划分/`dataset.py`<br>② 5 款官方 Stage 1 重建指标（PSNR/SSIM/R-FID）与局部放大图<br>③ 标定 `scale_factor`、预缓存 `vq-f4`/`vq-f8` 潜变量与共用 `eval_metrics.py` | **第 1 棒（11–12 min）**<br>痛点引入、感知 vs 语义压缩（Fig. 2）、Stage 1 原理与 5 款实测选型 | ✅ **全部完成** |
| **lm** | **模块二**：Diffusion 核心理论 + 像素对照组 | 复现 **像素空间对照组 `Pixel-DDPM (LDM-1)`**（64.05M 参数、60k 步、同口径 FID@3k 与同卡吞吐实测） | **第 2 棒（14–15 min）**<br>DDPM/DDIM/CFG 前置速通、LDM 潜空间扩散（Sec. 3.2）、Cross-Attention / Concat 条件机制（Sec. 3.3） | ✅ **实验已完成**<br>⏳ PPT 制作中 |
| **fyx** | **模块三**：LDM-4 主线 + 全链路改进 + 统筹 | ① 复现 `LDM-4` 与 `LDM-8` 并与 `Pixel-DDPM` 全面对比<br>② **Min-SNR-5** 训练加速、**DPM-Solver++** 14 组零重训采样评测、**Decoder-only（L1+VGG vs PatchGAN）** 领域微调<br>③ 全组指标汇总与 9 张高清 PPT 图表生成 | **第 3 棒（13–14 min）**<br>原论文 Sec. 4 核心实验精讲、全组基准对比、三大改进实证展示、局限与前沿演进 | ✅ **实验与出图全部完成**<br>⏳ PPT 制作中 |

---

## 三、文档与 PPT 素材导航

- 🌐 **[交互式可视化实验展示网页（克隆/下载后双击直接用浏览器打开）](report.html)**
- 📖 **[完整实验过程、工程实录与结果详报（Markdown 全文）](docs/05_完整实验过程与结果详报.md)**
- 🏆 **[实验结果总览与 PPT 高清图表索引（含全套数据表 & Q&A 弹药库）](docs/04_实验结果汇总与PPT素材索引.md)**
- 📊 **[高清 PPT 图表目录（共 9 张，直接拖入 PPT）](ldm-project/outputs/ppt_figures/)**
- 📘 **[项目总计划与实验规范（含 40 分钟 PPT 时间轴）](docs/00_项目计划与实验规范.md)**
- 📄 **[交接文档 — qqr（模块一）](docs/01_交接文档_qqr_模块一.md)** · **[交接文档 — lm（模块二）](docs/02_交接文档_lm_模块二.md)** · **[行动指南 — fyx（模块三）](docs/03_行动指南_fyx_模块三.md)**
- 📑 **[原论文正文 1:1 中英对照 PDF（第 1–9 页，不含附录）](paper/16-Latent_Diffusion_Models_中英对照正文.pdf)**
- 🗂️ **[数据集下载与预处理说明](ldm-project/README.md)**

---

## 四、仓库完整目录结构与数据获取

> 预处理好的 `celebahq_128.zip`（0.82 GB）位于本仓库 **Releases** 页面；全部大型模型权重 `.pt` / 潜变量缓存均已通过 `.gitignore` 隔离，仓库内仅保留可复现代码、评测指标 `.json/.csv`、生成样图与高清 PPT 图表。

```text
Deep-Learning-Course-Project/
├── README.md                                       # 项目总览与成果看板（本文件）
├── docs/                                           # 计划、分工与最终实验总结
│   ├── 00_项目计划与实验规范.md
│   ├── 01_交接文档_qqr_模块一.md
│   ├── 02_交接文档_lm_模块二.md
│   ├── 03_行动指南_fyx_模块三.md
│   └── 04_实验结果汇总与PPT素材索引.md               # ✅ 全组最终实验数据表与 PPT 图表索引
├── paper/
│   └── 16-Latent_Diffusion_Models_中英对照正文.pdf  # 原论文正文 1:1 中英对照
└── ldm-project/
    ├── README.md                                   # 数据集校验说明
    ├── dataset.py / prepare_data.py                # ✅ qqr：统一数据加载器与划分脚本
    ├── build_latents.py / eval_metrics.py          # ✅ qqr：潜变量预缓存与共用评测库
    ├── data/                                       # 划分 txt、meta json 与预览图
    ├── stage1_eval/                                # ✅ qqr：5 款 Stage 1 实测代码、表格与放大图
    ├── code_exp/                                   # ✅ Stage 2 全部复现与改进代码
    │   ├── stage1_vq.py                            #    CompVis VQ/KL 独立加载器（支持 Decoder 冻结微调）
    │   ├── models.py                               #    参数对齐的 Pixel / LDM-4 / LDM-8 U-Net
    │   ├── train_diffusion.py                      #    统一扩散训练与在线 FID 评测（支持 Min-SNR-γ）
    │   ├── eval_samplers.py                        #    14 组采样器对比 + 固定种子矩阵 + 去噪轨迹
    │   ├── finetune_decoder.py                     #    Decoder-only 纯 L1+VGG 消融微调
    │   ├── finetune_decoder_gan.py                 #    Decoder-only L1+VGG+PatchGAN 最终微调
    │   ├── run_pipeline.sh                         #    A800 一键串联流水线脚本
    │   └── plot_results.py                         #    9 张高清 PPT 图表自动生成脚本
    └── outputs/                                    # ✅ 全套实验指标 json、生成样图与 PPT 图表
        ├── ppt_figures/                            #    9 张可直接插入 PPT 的高清成品图
        ├── pixel_ddpm_base/                        #    Pixel-DDPM 60k 指标与各步样图
        ├── ldm4_vqf4_base/                         #    LDM-4 Vanilla 60k 指标与各步样图
        ├── ldm4_vqf4_minsnr5/                      #    LDM-4 + Min-SNR-5 60k 指标与各步样图
        ├── ldm8_vqf8_base/                         #    LDM-8 60k 指标与各步样图
        ├── sampler_benchmark/                      #    14 组采样器曲线、3×4 矩阵与去噪轨迹
        ├── decoder_finetune/                       #    Decoder-only (L1+VGG) 消融指标与样图
        └── decoder_finetune_gan/                   #    Decoder-only (+PatchGAN) 指标与同潜变量对比图
```

### 视觉效果一览（匹配 ~65M 参数，CelebA-HQ `128×128`）

![Visual Quality Comparison](ldm-project/outputs/ppt_figures/fig_exp1_faces_compare.png)
