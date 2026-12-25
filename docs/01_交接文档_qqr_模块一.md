# 翻转课堂交接文档：qqr（第 2 棒 · Stage 1 原理拆解与实测选型 + 数据/评测基建）

> **⚠️ 2026-12-25 汇报顺序更新**：三人已一致同意改为 **单向三棒 HTML 汇报：`lm（第 1 棒）→ qqr（第 2 棒）→ fyx（第 3 棒）`**，总时长控在约 30 分钟 + 10 分钟 Q&A，全组统一采用主题 Skill [`slides/skills/meng-floral-theme/`](../slides/skills/meng-floral-theme/SKILL.md)。请务必配合 **[06_新版汇报分工与HTML协作规范.md](06_新版汇报分工与HTML协作规范.md)** 与第 1 棒初版样板 **[`slides/lm_part1/LDM_Part1_lm.html`](../slides/lm_part1/LDM_Part1_lm.html)** 制作你的第 2 棒 HTML！  
> **实测底座口径同步**：最终实测主线锁定 **`vq-f4`**（`scale_factor=0.9303`）+ 副线 **`vq-f8`**（`scale_factor=0.9736`），`kl-f4` 为 Stage 1 重建最优并在实验 11（Table 8）中验证了 Stage 2 反转。  
> **课程**：《神经网络与深度学习》翻转课堂（占 20% 成绩，约 30 分钟 HTML 汇报 + 10 分钟 Q&A，全员参与）  
> **选定论文**：*High-Resolution Image Synthesis with Latent Diffusion Models*（CVPR 2022，[中英对照正文 PDF](../paper/16-Latent_Diffusion_Models_%E4%B8%AD%E8%8B%B1%E5%AF%B9%E7%85%A7%E6%AD%A3%E6%96%87.pdf)）  
> **统一实验设定**：数据集 **CelebA-HQ 全量（30,000 张）**，分辨率 **`128×128`**，归一化 **`[-1, 1]`**，共享 **RTX 4090 / A800**  
> **你的定位**：**全组第 2 棒主讲（拆解 Stage 1 压缩黑盒）+ 数据/潜变量/评测基建负责人 + Stage 1 底座选型实验负责人**（实验已全部完成 ✅）

---

## 一、你需要精读的论文范围（配合 `paper/` 下中英对照 PDF）

只需重点看前半部分，不用啃后面的 Diffusion 公式推导：
1. **Abstract & 第 1 节 Introduction（第 1–2 页）**：搞清楚传统生成模型（GAN / VAE / 自回归 ARM / 像素级扩散模型）各自的优缺点，以及为什么像素级 Diffusion 算力开销巨大。
2. **图 2（第 2 页核心图）**：理解**感知压缩（Perceptual Compression）**与**语义压缩（Semantic Compression）**两阶段解耦的思想。
3. **第 2 节 Related Work（第 2–3 页）**：了解两阶段生成模型的发展脉络（VQ-VAE → VQGAN + Transformer → LDM）。
4. **第 3.1 节 Perceptual Image Compression & 图 1（第 1、3–4 页）**：理解 Stage 1 自编码器的作用、下采样倍率 $f = H/h = W/w$、**KL-reg vs VQ-reg** 两种正则化的区别，以及为什么 Stage 1 必须用 **感知损失（LPIPS）+ PatchGAN 对抗损失** 而不能只用纯 L1/L2 损失。

> **关于 Stage 2（Diffusion）你只需记住一句话用于串场**：  
> “选定并冻结我们的 Stage 1 自编码器后，Stage 2 只需在更低维的潜空间 $z$ 上做扩散去噪，最后再过一次解码器即可还原高清人脸——接下来交由 lm 介绍潜空间扩散的具体原理。”

---

## 二、你的 3 项代码与实验任务（全部零 Diffusion 门槛）

### ✅ 任务 1：搭建全组统一数据管线（已完成！）
- 已完成 `ldm-project/prepare_data.py`、`ldm-project/dataset.py`、固定划分（27k 训练 / 3k 验证，`seed=42`）、`data_meta.json`、`preview_grid.png` 以及 Release `celebahq_128.zip` 打包上传，非常赞！
- 详见 [ldm-project/README.md](../ldm-project/README.md)。

---

### ⏳ 任务 2：Stage 1 底座选型实测实验（在 `128×128` CelebA-HQ 上跑官方预训练权重）
原论文的 Stage 1 是在 OpenImages 上训好的通用自编码器，但原论文测试用的是 `256² / 512²` 的 ImageNet 和 DIV2K；**我们需要在自己的 `128×128` CelebA-HQ 人脸数据集上实测不同下采样率 $f$ 与正则化方式的重建画质上限，从而有理有据地为全组拍板 Stage 2 的底座**。

- **测试对象（CompVis 官方开源 OpenImages 预训练 Stage 1 权重，无需训练、直接跑前向重建 $\tilde{x} = \mathcal{D}(\mathcal{E}(x))$，全跑完约 10 分钟）**：
  1. **`kl-f4`**（$f=4$，潜空间 `32×32×3`，连续 KL 正则化）
  2. **`vq-f4`**（$f=4$，潜空间 `32×32×3`，VQ 量化正则化，原论文 CelebA-HQ 同款）
  3. **`kl-f8`**（$f=8$，潜空间 `16×16×4`，连续 KL 正则化，Stable Diffusion 同款）
  4. **`vq-f8`**（$f=8$，潜空间 `16×16×4`，VQ 量化正则化）
  5. **`vq-f16`（或 `kl-f16`）**（$f=16$，潜空间 `8×8×8`——**作为过度压缩反面教材**，直观展示 $f$ 太大时 `128×128` 人脸五官明显发糊，直接呼应论文 Fig. 1！）
- **需要输出的实验结果**：
  1. **定量对比表**（在 `val_split.txt` 的 3,000 张验证集上测得）：每个模型的 **下采样率 $f$、潜空间维度、像素压缩比、PSNR $\uparrow$、SSIM $\uparrow$、R-FID $\downarrow$、单张编解码耗时**；
  2. **定性局部放大对比图**（仿论文 Fig. 1）：挑选 2–3 张有代表性的人脸验证图，框出**眼睛、睫毛、头发丝**局部放大，将“原图 + 以上 5 款模型重建图”横向排成一排，直接放进 PPT！

---

### ⏳ 任务 3：标定潜空间 + 预缓存潜变量 + 封装全组共用评测工具
等根据任务 2 结果和 fyx 一起拍板最终底座（大概率选 **`kl-f4`**，兼顾 `128×128` 细节清晰度与 fyx 后续解码器微调便利性）后，请你交付两样关键工程产出：

1. **计算潜空间缩放系数 `scale_factor` 并预缓存潜变量（呼应论文附录 D.1，供 fyx 训 Stage 2）**
   - 在 `train_split.txt`（27,000 张）上跑一遍 `z = vae.encode(x)`，统计全量潜变量的标准差 `z_std = z.std().item()`，得到 `scale_factor = 1.0 / z_std`（写入 `ldm-project/data/latent_meta.json`）。
   - 将 27,000 张训练集图片预先编码并缩放为 `z_scaled = z * scale_factor`，保存成磁盘缓存文件（如 `latents_klf4_train.pt`，大文件走服务器共享或 Release，不直接 push 进 Git），让 fyx 训 Stage 2 时无需重复运行编码器，训练直接提速数倍！
2. **封装全组统一的评测脚本 `ldm-project/eval_metrics.py`**（提交到仓库，供 lm 和 fyx 共用！）
   - 提供统一标准接口保证全组口径一致：
     - `calc_recon_metrics(real_dir, recon_dir)` → 返回 `PSNR`、`SSIM`、`R-FID`
     - `calc_gen_fid(real_dir, fake_dir)` → 调用 `torch-fidelity` 或 `pytorch-fid` 统一计算生成模型的 `FID`
     - `measure_speed_vram(fn)` → 统一记录峰值显存（GB）与生成吞吐量（`samples/sec`）

---

## 三、交付路径约定（与仓库目录对齐）

```text
ldm-project/
├── data/
│   ├── train_split.txt / val_split.txt / data_meta.json   # ✅ 已在仓库
│   ├── latent_meta.json                                   # ⏳ 提交到 Git：{"model": "kl-f4", "f": 4, "z_shape": [3, 32, 32], "scale_factor": ...}
│   └── latents_klf4_train.pt                              # ⏳ 存共享服务器 / Release（已在 .gitignore 忽略）
├── stage1_eval/
│   ├── eval_stage1.py                                     # ⏳ 5 款官方 Stage 1 重建评测脚本
│   ├── stage1_results.csv                                 # ⏳ 5 款模型 PSNR / SSIM / R-FID 汇总表
│   └── fig_stage1_zoom_compare.png                        # ⏳ 眼睛/发丝局部放大对比图（直接贴 PPT）
├── dataset.py                                             # ✅ 已在仓库
└── eval_metrics.py                                        # ⏳ 全组共用的 PSNR / SSIM / FID / 显存 / 吞吐脚本
```

---

## 四、你在约 30 分钟 HTML 汇报中负责的部分（第 2 棒，约 7 分钟，建议 5–6 页正文）

> 完整衔接话术与 `meng-floral-theme` 制作步骤见 **[06_新版汇报分工与HTML协作规范.md](06_新版汇报分工与HTML协作规范.md)**。背景引入与 Fig. 2 / Fig. 3 全景已由第 1 棒 lm 讲完并把 $\mathcal{E}/\mathcal{D}$ 刻意留作黑盒，你直接开盒精讲，不重复铺垫：

1. **承接第 1 棒 $\mathcal{E}/\mathcal{D}$ 黑盒：Stage 1 VAE 架构（1 页，~1.5 min）**：直观展示编码器 $\mathcal{E}$ 与解码器 $\mathcal{D}$ 的输入输出维度变化（`128×128×3 → 32×32×3 / 16×16×4`）及下采样倍率 $f$。
2. **Stage 1 损失设计与 KL vs VQ 正则化（1–2 页，~2 min）**：讲透为什么不能只用 MSE/L1 损失（容易模糊），必须叠加 **LPIPS 感知损失 + PatchGAN 局部对抗损失**，并简述 KL-reg 与 VQ-reg 两种潜空间正则化区别（配论文 Fig. 1）。
3. **本组 5 款官方 Stage 1 实测选型展示（2 页，~2.5 min）**：展示你在 `128×128` CelebA-HQ 上测出的 **5 款模型指标表（`kl-f4 / vq-f4 / kl-f8 / vq-f8 / vq-f16`）+ 眼睛/发丝局部放大对比图**（直接相对路径引用 `../../ldm-project/stage1_eval/fig_stage1_zoom_compare.png` 与 `fig_stage1_full_compare.png`），突出 `vq-f16` 过度压缩失真反例。
4. **`scale_factor` 标定与交棒第 3 棒（1 页，~1 min）**：交代 `vq-f4 (sf=0.9303)` / `vq-f8 (sf=0.9736)` 潜空间单位方差缩放与预缓存管线，顺势抛出悬念——**“明明 `kl-f4` 的 Stage 1 重建 R-FID（`3.61`）优于 `vq-f4`（`5.82`），为什么团队主线依然锁定 `vq-f4`？”**——自然交棒给 **fyx（第 3 棒）** 用 Stage 2 实测揭晓答案。

---

## 五、10 分钟 Q&A 你提前准备的 3 个高频问题

1. **为什么 Stage 1 不能只用普通 MSE/L2 损失？**  
   → L2 损失会输出多种高频可能性的像素均值，导致重建人脸模糊；加入感知损失（LPIPS）与 PatchGAN 对抗损失才能把重建约束在真实清晰图像流形上。
2. **既然压缩率越高 Stage 2 越快，为什么我们不选 `f=8` 或 `f=16` 而是选 `f=4`？**  
   → 通过我们在 `128×128` CelebA-HQ 上的实测对比可以看出，`f=16` 压到 `8×8` 后五官严重失真，`f=8` 压到 `16×16` 也已有可见细节损失；Stage 1 的重建质量决定了 Stage 2 生成画质的天花板，因此 `128×128` 分辨率下 `f=4`（`32×32` 潜空间）是速度与保真度的最佳平衡点。
3. **为什么要把编码后的潜变量乘一个 `scale_factor`？**  
   → 扩散模型的标准加噪公式默认干净数据近似满足单位方差（$\text{Var}\approx 1$）；KL-VAE 直接输出的潜变量方差往往不为 1，乘以 `1 / z_std` 重新缩放到单位方差后，Stage 2 扩散训练的信噪比才准确、不易偏色或发散（对应论文附录 D.1）。
