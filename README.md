# Deep Learning Course Project — Latent Diffusion Models (LDM)

> **课程**：《神经网络与深度学习》翻转课堂项目（占比 20%）  
> **选定论文**：*High-Resolution Image Synthesis with Latent Diffusion Models*（CVPR 2022，Rombach et al.，Stable Diffusion 奠基之作）  
> **团队成员**：**qqr**（模块一） · **lm**（模块二） · **fyx**（模块三）  
> **共享算力**：RTX 4090 (24GB) / A800 (80GB)  
> **汇报形式**：**40 分钟全员 PPT 报告**（论文前置与方法 + 代码复现与改进实验）+ **10 分钟现场提问讨论**

---

## 一、项目简介与核心技术路线

像素空间扩散模型（Pixel-space DM）虽然生成质量优异、无 GAN 模式崩溃问题，但直接在高维 RGB 像素空间执行数百步去噪与梯度反传，导致训练和推理算力极其高昂。LDM 提出将图像生成解耦为两阶段：
1. **Stage 1（感知压缩）**：使用预训练自编码器将高维图像压缩至低维 2D 潜空间，剔除人眼难以察觉的高频冗余细节；
2. **Stage 2（语义生成）**：冻结 Stage 1，在低维潜空间上训练时间条件 2D U-Net 扩散模型，并通过交叉注意力（Cross-Attention）或通道拼接（Concat）实现通用多模态条件控制。

本项目在 **CelebA-HQ 全量 30,000 张人脸数据集（统一 `128×128` 分辨率）** 上完成从**底座选型 → 像素 vs 潜空间基准复现 → 全链路原位改进**的完整实验闭环：

```text
[Stage 1: 感知压缩选型 (qqr)]
   5 款官方 OpenImages 预训练自编码器 (kl-f4 / vq-f4 / kl-f8 / vq-f8 / vq-f16)
   在 128×128 CelebA-HQ 实测 PSNR / SSIM / R-FID 与局部放大对比 → 拍板 f=4 底座 & 预缓存潜变量
                        │
       ┌────────────────┴────────────────┐
       ▼                                 ▼
[对照组: Pixel-DDPM (lm)]        [主线基准: LDM-4 (fyx)]
  直接基于 128×128 原图训练         基于 32×32×3 潜空间训练
  同参数量/同调度/同评测口径         对比显存、训练/采样加速倍数与 FID
                                         │
                                         ▼
              [全链路三大原位改进 (fyx，不换架构、紧扣 LDM 自身痛点)]
                ├─ 改进 1（训练端）：Min-SNR-γ 损失加权 (ICCV 2023) → 加速训练收敛
                ├─ 改进 2（采样端）：DPM-Solver++ 少步采样 (NeurIPS 2022, 零重训) → 直击 Limitation #1
                └─ 改进 3（解码端）：Decoder-only 领域微调 (冻结编码器) → 直击 Limitation #2
```

---

## 二、团队分工与实时进度看板

| 成员 | 模块与定位 | 核心代码与实验职责 | 40 分钟 PPT 分工 | 当前进度 |
| :--- | :--- | :--- | :--- | :--- |
| **qqr** | **模块一**：背景 + 基建 + Stage 1 选型 | ① `128×128` CelebA-HQ 预处理/固定划分/`dataset.py`<br>② 5 款官方 Stage 1 重建指标（PSNR/SSIM/R-FID）与局部放大图<br>③ 标定 `scale_factor`、预缓存 27k 潜变量、封装共用 `eval_metrics.py` | **第 1 棒（11–12 min）**<br>痛点引入、感知 vs 语义压缩（Fig. 2）、Stage 1 原理与 5 款实测选型 | ✅ 任务 1 数据集与加载器已完成并发布 Release<br>⏳ 任务 2–3 待推进 |
| **lm** | **模块二**：Diffusion 核心理论 + 像素对照组 | 复现 **像素空间对照组 `Pixel-DDPM (LDM-1)`**（直接读取 `ldm-project/dataset.py` 并行开训，与 `LDM-4` 对齐参数量、调度器与保存节点） | **第 2 棒（14–15 min）**<br>DDPM/DDIM/CFG 前置速通、LDM 潜空间扩散（Sec. 3.2）、Cross-Attention / Concat 条件机制（Sec. 3.3, Fig. 3） | ⏳ 数据已就绪，可直接开跑 |
| **fyx** | **模块三**：LDM-4 基准 + 全链路改进 + 统筹 | ① 复现潜空间基准 **`LDM-4`** 并与 `Pixel-DDPM` 全面对比<br>② **Min-SNR-$\gamma$** 训练加速、**DPM-Solver++** 少步采样（零重训）、**Decoder-only** 解码器微调<br>③ 全组指标汇总与统一高清作图 | **第 3 棒（13–14 min）**<br>原论文 Sec. 4 核心实验精讲、全组基准复现对比、三大改进实验展示、局限与前沿演进 | ⏳ 统筹与代码骨架准备中 |

---

## 三、文档与资料导航

组员查看详细计划、各自交接规范和论文译文，请直接点击以下链接：

- 📘 **[项目总计划与实验规范（含 40 分钟 PPT 时间轴 & Q&A 题库）](docs/00_项目计划与实验规范.md)**
- 📄 **[交接文档 — qqr（模块一）](docs/01_交接文档_qqr_模块一.md)**
- 📄 **[交接文档 — lm（模块二）](docs/02_交接文档_lm_模块二.md)**
- 📄 **[行动指南 — fyx（模块三）](docs/03_行动指南_fyx_模块三.md)**
- 📑 **[原论文正文 1:1 中英对照 PDF（第 1–9 页，不含附录）](paper/16-Latent_Diffusion_Models_中英对照正文.pdf)**
- 🗂️ **[数据集下载与预处理详细说明](ldm-project/README.md)**

---

## 四、快速上手（数据集获取与仓库目录结构）

### 1. 下载数据集（GitHub Releases）
本仓库已将预处理好的 **CelebA-HQ `128×128`（30,000 张）** 上传至本仓库的 **Releases** 页面（详情见 [ldm-project/README.md](ldm-project/README.md)）：
1. 克隆本仓库：`git clone https://github.com/1234XiXi1234/Deep-Learning-Course-Project.git`
2. 在右侧 **Releases** 下载 `celebahq_128.zip`（约 0.82 GB），解压至 `ldm-project/data/`，使目录为 `ldm-project/data/celebahq_128/imgHQ00000.png ... imgHQ29999.png`。
3. 统一使用 `ldm-project/dataset.py` 读取数据（**固定划分 27,000 训练 / 3,000 验证，像素严格归一化至 `[-1, 1]`**，请勿重新划分或改用 `[0, 1]`）：
   ```python
   from dataset import CelebAHQ128, build_dataloader
   train_loader = build_dataloader("ldm-project/data", split="train", batch_size=32, num_workers=4)
   ```

### 2. 规划中的仓库完整目录结构

```text
Deep-Learning-Course-Project/
├── README.md                                  # 项目总览与进度看板（本文件）
├── docs/                                      # 项目总计划与三人交接文档
│   ├── 00_项目计划与实验规范.md
│   ├── 01_交接文档_qqr_模块一.md
│   ├── 02_交接文档_lm_模块二.md
│   └── 03_行动指南_fyx_模块三.md
├── paper/
│   └── 16-Latent_Diffusion_Models_中英对照正文.pdf  # 论文正文 1:1 左右中英对照
└── ldm-project/                               # 代码与数据工作区
    ├── README.md                              # Release 数据下载与校验说明
    ├── dataset.py                             # ✅ 全组统一数据加载器（严格 [-1, 1]）
    ├── prepare_data.py                        # ✅ 数据下载、裁剪与固定划分脚本
    ├── eval_metrics.py                        # ⏳ qqr：全组共用 PSNR/SSIM/FID/显存/吞吐脚本
    ├── data/                                  # 划分文件与元信息（大图片目录不进 Git）
    │   ├── train_split.txt / val_split.txt
    │   ├── data_meta.json / preview_grid.png
    │   └── (解压后) celebahq_128/ & latents_klf4_train.pt & latent_meta.json
    ├── stage1_eval/                           # ⏳ qqr：5 款官方 Stage 1 评测与局部放大图
    ├── stage2_pixel_ddpm/                     # ⏳ lm：Pixel-DDPM (LDM-1) 像素对照组
    ├── stage2_ldm/                            # ⏳ fyx：LDM-4 基准与 Min-SNR-γ 训练
    ├── stage3_improve/                        # ⏳ fyx：DPM-Solver++ 采样加速 & Decoder-only 微调
    └── outputs/                               # 全组指标 json、生成样图与最终 PPT 图表
```

### 3. 数据集样本预览（CelebA-HQ `128×128` 验证集 8×8）

![CelebA-HQ 128x128 样本预览](ldm-project/data/preview_grid.png)
