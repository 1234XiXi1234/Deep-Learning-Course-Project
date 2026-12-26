# Deep Learning Course Project — Latent Diffusion Models (LDM)

> **课程**：《神经网络与深度学习》翻转课堂项目（占比 20%）  
> **选定论文**：*High-Resolution Image Synthesis with Latent Diffusion Models*（CVPR 2022，Rombach et al.，Stable Diffusion 奠基之作）  
> **团队成员与汇报顺序（2026-12-26 终版合并定案）**：**李萌（扩散与 LDM 原理）** → **邱千柔（Stage 1 VAE 框架与损失消融）** → **付钰茜（Stage 2 复现与三项改进）** → **邱千柔（5 款选型与 KL/VQ 矛盾探究）**  
> **汇报形式**：**约 30 分钟全组合并单文件 16:9 HTML 网页幻灯片（共 32 页，四大板块均配专属封面，[`slides/merged/LDM_Full_Deck.html`](slides/merged/LDM_Full_Deck.html)）**（统一 Canva 手绘花卉粉彩主题 `meng-floral-theme` + v4 投影大字号标准）+ **10 分钟现场提问讨论**

---

## 一、全链路核心实验战果速览（12 项实验全闭环 ✅）

本项目在 **CelebA-HQ 全量 30,000 张人脸数据集（`128×128`，固定 `27k 训练 / 3k 验证` + 30k 对齐英文描述）** 上，完整覆盖了 LDM 原论文 **Sec. 4.1–4.5 全部核心实验**（压缩率权衡、无条件生成、Cross-Attention 文生图、Spatial Concat 4×超分、人脸补全），并落地了 **训练/采样/解码全链路三大原位改进** 与 **无混淆因果消融、3 种子统计审计、Table 8 (`KL-f4 vs VQ-f4`) 复现及长步数缩放研究**：

| 实验 / 配置 | 对应论文板块 | 参数量 | 纯训练显存 | A800 耗时 | 采样 / 解码方案 | 核心指标 (**FID@3k ↓** / 辅助指标) | 核心亮点 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pixel-DDPM (`f=1`)** *(lm)* | Sec. 4.1 基线 | 64.05M | 16.80 GB | 201.0m (60k) | DDIM-50 (`15 img/s`) | `30.71` *(3-seed: `33.20±0.18`)* | 同 67m 算力仅跑 20k 步 (`46.91`) |
| **LDM-8 (`vq-f8`)** *(副线)* | Sec. 4.1 压缩 | 65.99M | **2.97 GB** | **53.2m** (60k) | DPM++ 20s (`207 img/s`) | `16.51` *(3-seed DDIM: `16.58±0.15`)* | 5.7× 省显存，但受 `vq-f8` 限制卡在 `16.51` |
| **LDM-4 (`vq-f4`)** | Sec. 4.1–4.2 | 64.64M | **4.20 GB** | **68.0m** (60k) | DDIM-50 (`50 img/s`) | `18.03` *(3-seed: `18.29±0.15`)* | **3.0× 提速、4.0× 省显存、FID -12.68** |
| **+ 改进 1：Min-SNR-5** | 训练端加速 | 64.64M | 4.20 GB | 67.3m (60k) | DDIM-50 (`51 img/s`) | `17.69` *(3-seed: `17.96±0.22`)* | **5k 步快 -4.05；3/3 种子稳定胜 LDM-4** |
| **+ 改进 2：DPM-Solver++** | Sec. 5 Lim. #1 | 64.64M | — | +0m (零重训) | DPM++ 20s (`123–163 img/s`) | `16.94` *(50s: `15.76`)* | **20s 比 DDIM-50 快 2.4× 且质量更优** |
| **+ 改进 3：无混淆 Decoder-FT** | Sec. 5 Lim. #2 | 64.64M | — | +17m / +35m | DPM++ 50s + **`0.5·VGG` / `FT-GAN+`** | **`14.11`** *(P=0.745, R=0.500)* / **R-FID `5.38`** | **零重训 UNet！无条件最高纪录，对齐 Table 1！** |
| **Text-to-Face LDM-4** | **Sec. 4.3.1** | 87.76M | 5.21 GB | 59.0m (40k) | DPM++ 25s, **CFG `s=2.0`** | **`FID 14.20`**, **CLIP `26.81`** | **CLIP `Q, K, V` 跨模态热力图精准锁五官！** |
| **4× Latent SR (`32→128`)** | **Sec. 4.4** | 64.64M | 4.20 GB | 67.6m (60k) | Spatial Concat + `FT-GAN+` | **`FID 10.10`** *(Bicubic `93.4`, L1 `33.9`)* | **P=0.974, R=0.951，绝佳感知-失真教科书！** |
| **Latent Face Inpainting** | **Sec. 4.5** | 64.65M | 4.55 GB | 107.8m (50k) | Spatial Concat (`in_ch=7`) | **小掩码 `2.35`** / **大掩码 `7.19`** | **完胜 RePaint (`4.59/13.32`)，50% 半脸零接缝！** |
| **`KL-f4` vs `VQ-f4` 因果探究** | **Table 8 深挖** | 64.64M | 3.89 GB | 69.2m (60k) | `S0` 同口径 / `S1` 3×3 ZCA / `C2b` RAE | `S0`: `15.63` (50s) / `25.59` (10s) → **`S1`: `21.52` (10s, `-4.06`)** | **零参数 ZCA 破 Loss 悖论，5/5 采样器全胜官方 VQ-f4！** |
| **长步数缩放 (`60k→156.9k`)** | Scaling Law | 64.64M | 4.17 GB | +110.2m | HFlip 54k + DPM++ 50s | 原解码 `15.27` / `+FT-GAN+` **`14.59`** | 90k 达 DDIM 最优 (`16.80`)，定位过拟合拐点 |

> **端到端总提升（最终版无条件 LDM-4 vs 像素版 Pixel-DDPM）**：**FID `30.71 → 14.11 (-16.60, -54.1%)` · 训练提速 `3.0×` · 训练显存降 `4.0×` · 采样提速 `8.2×–10.8×`！**

![End-to-End Cumulative Improvement Roadmap](ldm-project/outputs/ppt_figures/fig_exp5_end_to_end_summary.png)

---

## 二、团队分工与项目进度看板

> 🧭 **终版汇报故事主线与统一口径（2026-12-26 定案 · 三方智能体必读）**：详见 **[docs/11_全组汇报故事主线与统一口径_20261226.md](docs/11_全组汇报故事主线与统一口径_20261226.md)**（协作与主题规范见 **[docs/06_新版汇报分工与HTML协作规范.md](docs/06_新版汇报分工与HTML协作规范.md)**）

| 顺序 | 成员 | 实验与代码职责 | ~30 分钟全组合并 HTML 分工（32 页 · 四大板块均配专属封面） | 当前状态 |
| :---: | :---: | :--- | :--- | :---: |
| **第 1 段** | **lm（李萌）** | 复现 **像素空间对照组 `Pixel-DDPM (LDM-1)`**（64.05M 参数、60k 步、3 种子统计审计）+ **`LDM 文生图` 训练** + **A800 Phase 1 因果实验执行** | **合稿 P01–P11（总开场 3 页 + 板块 1 封面 P04 + 原理 6 页 + 可选扩展 P11）**<br>总封面、成员分工与四段脉络、板块 1 封面、多步扩散动机、15 拍前向推导、DDPM 架构、8 拍单槽位 DDIM 推导、LDM 动机、动态 Fig. 3（顶标 `Stage 1 / Stage 2`）与可选 Cross-Attn/CFG 扩展 | ✅ **v5.2 已合入终版**<br>[单份稿](slides/lm_part1/LDM_Part1_lm.html) |
| **第 2 段** | **qqr（邱千柔）** | ① `128×128` CelebA-HQ 预处理/固定划分/`dataset.py`<br>② 5 款官方 Stage 1 重建选型、预缓存潜变量与共用 `eval_metrics.py`<br>③ **Phase 0 机理诊断** | **合稿 P12–P14（Stage 1 框架与损失消融，3 页）**<br>`Stage 1` 板块封面（P12）+ VAE 感知压缩框架（P13）+ `L1/L2 vs LPIPS vs PatchGAN` 损失消融（P14） | ✅ **已合入终版**<br>[单份稿](slides/qqr_part2/LDM_Part2_qqr.html) |
| **第 3 段** | **fyx（付钰茜）** | ① 复现 `LDM-4 / LDM-8` 与 `Pixel-DDPM` 全面对比<br>② **Min-SNR-5**、**DPM-Solver++** 14 组采样评测、**无混淆 Decoder-FT 解码微调** 因果消融<br>③ **Text-to-Face 可视化 (`Q/K/V`)**、**SLERP & SDEdit**、**4×SR / Inpainting / 156.9k Scaling** | **合稿 P15–P26（Stage 2 复现与三项改进，12 页）**<br>`Stage 2 复现与三项改进` 板块封面（P15）+ 数据底座、空间压缩基准、FID 思考、三项原位改进（Min-SNR-5 / DPM-Solver++ / 无混淆 Decoder-FT 至 `14.11`）、CLIP 文生图实证与全链路总结 | ✅ **v4 已合入终版**<br>[单份稿](slides/fyx_part3/LDM_Part3_fyx.html) |
| **第 4 段** | **qqr（邱千柔）** | *(同上)* | **合稿 P27–P32（选型与 KL/VQ 探究，6 页）**<br>`KL vs VQ` 板块封面（P27）+ 5 款官方 Stage 1 冻结评估、原论文 KL vs VQ 矛盾、潜空间几何与平滑性、VQ 解码器抗噪鲁棒性、KL 通道条件数与 3×3 ZCA 白化验证收尾 | ✅ **已合入终版**<br>[合稿终版](slides/merged/LDM_Full_Deck.html) |

---

## 三、文档、HTML 幻灯片与主题 Skill 导航

- 🎬 **[全组汇报故事主线与统一口径（2026-12-26 终版定案 · `lm → fyx → qqr` · 三方智能体必读）](docs/11_全组汇报故事主线与统一口径_20261226.md)**
- 🧭 **[新版汇报分工、串联逻辑、v4 投影大字号标准与三方合稿 Prompt 规范（`lm → fyx → qqr`）](docs/06_新版汇报分工与HTML协作规范.md)**
- 🔬 **[`kl-f4` vs `vq-f4` Stage 1 / Stage 2 反转归因分析与 A800 因果解耦实验方案（三方智能体直接可执行）](docs/07_KL与VQ潜空间反转归因分析与A800因果实验方案.md)**
- 🧪 **[Stage 2 KL/VQ 反转快速机理诊断（2026-12-25，纯推理；A 几何 / B decoder 鲁棒性 / C 生成 latent）](docs/08_Stage2机理快速诊断结果_20261225.md)**
- 📊 **[T0-3/4/5 Phase 0 快速诊断（2026-12-26；Quant ON/OFF、白化 latent fit、分 t 误差、SDEdit 残差）](docs/09_T0-3_4_5_Phase0结果_20261226.md)**
- 🏆 **[A800 Phase 1 因果解耦实验交接与完整结果（2026-12-26；S0 去混淆、S1 3×3 ZCA 白化破 Loss 悖论、C1a/C2a/C2b 解码器微调）](docs/10_A800_Phase1因果实验交接与完整结果_20261226.md)**
- 🎨 **[统一 HTML 主题 Skill（`meng-floral-theme`，含 19 张 Canva 贴图、离线字体与自动子集化/探针脚本）](slides/skills/meng-floral-theme/SKILL.md)**
- 🎞️ **🏆 [全组合并终版展示 HTML（32 页 · 四板块专属封面 · `李萌 P01–P11 → 邱千柔 Stage 1 P12–P14 → 付钰茜 Stage 2 P15–P26 → 邱千柔选型探究 P27–P32`）](slides/merged/LDM_Full_Deck.html)**
- 🎞️ **[李萌（lm）独立版 HTML v5.2（10 页 + 15/8 拍慢速可逆编舞 + Stage 1/2 全景）](slides/lm_part1/LDM_Part1_lm.html)**
- 🎞️ **[付钰茜（fyx）独立版 HTML v4（12 页统一投影大字号版）](slides/fyx_part3/LDM_Part3_fyx.html)**
- 🎞️ **[邱千柔（qqr）独立版 HTML v5（8 页精简投影大字号版）](slides/qqr_part2/LDM_Part2_qqr.html)**
- 🌐 **[交互式可视化实验展示网页（克隆/下载后双击直接用浏览器打开）](report.html)**
- 📖 **[完整实验过程、工程实录与结果详报（Markdown 全文）](docs/05_完整实验过程与结果详报.md)**
- 🏆 **[实验结果总览与 20 张高清图表逐页索引（含 6 题答辩 Q&A 弹药库）](docs/04_实验结果汇总与PPT素材索引.md)**
- 📊 **[高清图表目录（共 20 张 220 DPI，HTML 直接相对路径引用）](ldm-project/outputs/ppt_figures/)**
- 📘 **[项目总计划与实验规范（已同步新版三棒顺序）](docs/00_项目计划与实验规范.md)**
- 📄 **[交接文档 — lm（第 1 棒）](docs/02_交接文档_lm_模块二.md)** · **[交接文档 — qqr（第 2 棒）](docs/01_交接文档_qqr_模块一.md)** · **[行动指南 — fyx（第 3 棒）](docs/03_行动指南_fyx_模块三.md)**
- 📑 **[原论文正文 1:1 中英对照 PDF（第 1–9 页，不含附录）](paper/16-Latent_Diffusion_Models_中英对照正文.pdf)**
- 🗂️ **[数据集下载与预处理说明（Release `v1.0`）](ldm-project/README.md)**
- 📦 **[全部 11 个训练模型权重与 SHA-256 校验清单（Release `weights-v1`，约 1.41 GB）](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/tag/weights-v1)**

---

## 四、高光拓展视觉一览

### 1. Cross-Attention (`Q, K, V`) 词级热力图（Sec. 4.3.1 Text-to-Face）
![Cross-Attention Heatmaps](ldm-project/outputs/ppt_figures/fig_exp6_t2i_cross_attn_heatmaps.png)

### 2. Sec. 4.4 4× 超分 & Sec. 4.5 人脸补全（Spatial Concat 条件机制）
![4x Super-Resolution Showcase](ldm-project/outputs/ppt_figures/fig_exp9_sr4x_showcase.png)
![Face Inpainting Showcase](ldm-project/outputs/ppt_figures/fig_exp10_inpaint_showcase.png)

---

## 五、训练模型权重下载（GitHub Releases [`weights-v1`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/tag/weights-v1)）

全部 11 个训练完成的 PyTorch 权重（`.pt`，每个 122–168 MB，总计约 1.41 GB）及 [`SHA256SUMS.txt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/SHA256SUMS.txt) 已统一托管在 **[GitHub Release `weights-v1`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/tag/weights-v1)**：

| 类别 | 权重文件 | 大小 | 对应实验 |
| :--- | :--- | ---: | :--- |
| 汇报核心（8 个） | [`pixel_ddpm_60k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/pixel_ddpm_60k_ema.pt) | 122.31 MB | Pixel-DDPM (`f=1`) 60k 像素基线 |
| | [`ldm4_vqf4_60k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/ldm4_vqf4_60k_ema.pt) | 123.41 MB | LDM-4 (`vq-f4`) 60k 基准 |
| | [`ldm4_vqf4_minsnr5_60k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/ldm4_vqf4_minsnr5_60k_ema.pt) | 123.41 MB | 改进 1：LDM-4 + Min-SNR-5（DPM-Solver++ 与微调解码器底座） |
| | [`ldm8_vqf8_60k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/ldm8_vqf8_60k_ema.pt) | 125.96 MB | LDM-8 (`vq-f8`) 60k 压缩率对比 |
| | [`ldm4_klf4_60k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/ldm4_klf4_60k_ema.pt) | 123.41 MB | LDM-4 (`kl-f4`) 60k Table 8 消融 |
| | [`vqf4_decoder_ft_gan_6ep_best.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/vqf4_decoder_ft_gan_6ep_best.pt) | 125.78 MB | 改进 3：Decoder-only 微调 + PatchGAN（6 epoch） |
| | [`vqf4_decoder_ftgan_plus_12ep_best.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/vqf4_decoder_ftgan_plus_12ep_best.pt) | 125.77 MB | 改进 3：稳定化 12 epoch Cosine+EMA FT-GAN+（Val R-FID `5.38`） |
| | [`ldm4_t2i_clip_40k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/ldm4_t2i_clip_40k_ema.pt) | 167.57 MB | 文生图 Text-to-Face LDM-4（CLIP Cross-Attention `Q/K/V`） |
| 夜间扩展（3 个） | [`ldm4_sr4x_60k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/ldm4_sr4x_60k_ema.pt) | 123.41 MB | Sec. 4.4 4× 潜空间超分 |
| | [`ldm4_inpaint_50k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/ldm4_inpaint_50k_ema.pt) | 123.42 MB | Sec. 4.5 人脸修复 Inpainting |
| | [`ldm4_scaling157k_ema.pt`](https://github.com/1234XiXi1234/Deep-Learning-Course-Project/releases/download/weights-v1/ldm4_scaling157k_ema.pt) | 123.41 MB | 156.9k 步长程缩放研究 |
