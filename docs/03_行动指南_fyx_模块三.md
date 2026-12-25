# 个人行动指南：fyx（第 3 棒 · LDM 全套复现 + 三大改进 + 多模态拓展主讲）

> **⚠️ 2026-12-25 汇报顺序与 HTML 主题同步**：全组已正式确定采用 **单向三棒离线 HTML 汇报：`lm（第 1 棒）→ qqr（第 2 棒）→ fyx（第 3 棒）`**（总时长约 30 分钟 + 10 分钟 Q&A），统一复用 Canva 手绘花卉粉彩风主题 Skill **[`slides/skills/meng-floral-theme/`](../slides/skills/meng-floral-theme/SKILL.md)**。请配合 **[06_新版汇报分工与HTML协作规范.md](06_新版汇报分工与HTML协作规范.md)** 与第 1 棒样板 **[`slides/lm_part1/LDM_Part1_lm.html`](../slides/lm_part1/LDM_Part1_lm.html)** 制作第 3 棒 HTML（`slides/fyx_part3/`）！  
> **你的角色**：**LDM 核心基准复现 + 全链路三大原位改进 + 多模态拓展负责人 + 第 3 棒压轴主讲 + 全组实验进度统筹**（全部 12 项实验与 20 张高清出图已完成 ✅，完整结果见 [04_实验结果汇总与PPT素材索引.md](04_实验结果汇总与PPT素材索引.md)）  
> **统一实验设定**：数据集 **CelebA-HQ 全量 30,000 张**（27k 训练 / 3k 验证），分辨率 **`128×128`**，归一化 **`[-1, 1]`**，共享 **RTX 4090 / A800**

---

## 一、你现在立刻可以启动的 5 步执行清单

### 第 1 步（今天花 15 分钟）：在群里对齐 2 项关键参数
1. **和 lm 锁死 U-Net 公平对照口径**（详见 [项目总计划与实验规范](00_项目计划与实验规范.md)）：
   - 统一 $T=1000$、相同噪声调度（Linear 或 Cosine）、相同预测目标（$\epsilon$-prediction）、相同 EMA（`0.999`）；
   - **锁死相近参数量**（如均控在 **~70M–100M**），提醒 lm 像素版只在 `16×16` 和 `8×8` 层加 Self-Attention 防止 OOM；
   - **约定共同记录节点**：`1h / 2h / 4h`（同耗时）及 `10k / 20k / 50k / 100k steps`（同步数）。
2. **跟进 qqr 下一步交付**：
   - 跑完 5 款官方 Stage 1（`kl-f4 / vq-f4 / kl-f8 / vq-f8 / vq-f16`）在 `128×128` 验证集上的重建对比表与局部放大图；
   - 拍板底座（优先推荐 **`kl-f4`**，连续潜空间最方便你后面做 Decoder-only 微调），交付 `latent_meta.json`（含 `scale_factor`）、预缓存潜变量 `latents_klf4_train.pt` 与全组共用 `eval_metrics.py`。

---

### 第 2 步（今天～明天，不等队友即可开工）：精读原论文 Sec. 4–6 + 搭好代码骨架
1. 阅读仓库里的 **[16-Latent_Diffusion_Models_中英对照正文.pdf](../paper/16-Latent_Diffusion_Models_%E4%B8%AD%E8%8B%B1%E5%AF%B9%E7%85%A7%E6%AD%A3%E6%96%87.pdf)**（第 5–9 页），提炼 4 页精华 PPT 素材：
   - **Sec. 4.1 (Fig. 6 & Fig. 7)**：下采样率 $f \in \{1,2,4,8,16,32\}$ 的速度-质量权衡（2M 步后 LDM-8 比像素级 LDM-1 的 FID 低了 38 分）；
   - **Sec. 4.2 & 4.3 (Table 1–3, Fig. 4, 5, 8, 9)**：无条件（CelebA-HQ SOTA FID 5.11）、文生图（LAION 1.45B + CFG）、类条件（ImageNet FID 3.60 用更少参数超越 ADM）以及全卷积外推 512×1024 大图；
   - **Sec. 4.4 & 4.5 (Table 4–7, Fig. 10, 11)**：超分（LDM-SR）与图像修复（Places 上提速 2.7×+、超越专用 SOTA LaMa）；
   - **Sec. 5 (Limitations)**：重点圈出原论文两大局限——**① 序列采样仍慢于 GAN；② 第一阶段自编码器重建精度成为精细画质上限**——**完美引出你的三大改进实验！**
2. 先用随机潜变量张量 `[B, 3, 32, 32]` 写通 `stage2_ldm/` 和 `stage3_improve/` 的代码骨架，qqr 一交出 `latents_klf4_train.pt` 立刻秒开训。

---

### 第 3 步（核心主线）：复现潜空间基准 `LDM-4`（与 lm 的 `Pixel-DDPM` 严密对照）
- **输入**：直接加载 qqr 预缓存的缩放后潜变量 `z_scaled`（`[B, 3, 32, 32]`，标准差 $\approx 1$），训练期完全无需运行 VAE 编码器，**单卡 4090 / A800 每个 epoch 仅需数秒！**
- **骨干**：标准时间条件 2D U-Net（参数量与 lm 的 `Pixel-DDPM` 对齐；在 `16×16` 和 `8×8` 层加 Self-Attention）。
- **训练与汇总**：
  - 原论文标准 **Eq. (2) 均等权重 MSE Loss** + **BF16** + **EMA (`0.999`)**，导出 `ldm4_base_ema.pt`；
  - 汇总你与 lm 的对照数据，产出全组核心表：**Pixel-DDPM (`LDM-1`) vs `LDM-4`**（参数量、峰值显存、单千步训练耗时、采样吞吐、同算力/同训练步数 FID、生成人脸对比图）。

---

### 第 4 步（高分亮点）：全链路三大原位改进（紧扣 LDM 本身，不换 DiT！）

覆盖 **“训练损失 → 推理采样 → 解码重建”** 全生命周期，每项 1–2 页 PPT 即可讲透：

#### 改进 1（训练端 · 改 5 行 Loss 代码）：**Min-SNR-$\gamma$ 时间步损失加权（ICCV 2023）**
- **解决痛点**：原论文 Eq. (2) 对所有时间步 $t$ 均等赋权 1，导致高噪步（轮廓）与低噪步（纹理）梯度冲突、收敛偏慢。
- **实现**：仅在 `train_ldm.py` 中对 per-sample MSE 乘上截断信噪比权重（$\gamma = 5$）：
  ```python
  snr = alphas_cumprod[t] / (1.0 - alphas_cumprod[t])
  loss_weight = torch.clamp(snr, max=5.0) / snr   # eps-prediction 下的 Min-SNR-5 权重
  loss = (loss_weight * mse_per_sample).mean()
  ```
- **对比产出**：完全相同超参下对比 **原始 LDM-4 vs Min-SNR LDM-4** 的 **训练步数–FID 收敛曲线** 与早期同歩数人脸清晰度对比图。

#### 改进 2（采样端 · 零重训 · 直击原论文 Limitation #1）：**DPM-Solver++ 少步采样加速（NeurIPS 2022）**
- **解决痛点**：原论文第 5 节明确指出“序列采样仍慢于 GAN”（原文使用 100–250 步 DDIM）。
- **实现（零重训！）**：直接加载你上面训好的最优 LDM 权重，在推理时替换调度器为 `DPMSolverMultistepScheduler`（或简洁二阶 DPM-Solver 实现）。
- **对比产出**：
  1. **固定相同随机种子**，画出一张 **`3 × 4` 人脸对比矩阵**：纵轴 **DDPM / DDIM / DPM-Solver++**，横轴 **10 / 20 / 50 / 100 步**；
  2. 画出 **采样速度（`samples/sec`）vs FID 帕累托曲线**（直接复刻并超越原论文 **Fig. 7**）。
- *(可选 5 分钟零重训彩蛋：在同一权重上顺手测试 **FreeU (CVPR 2024)**，若实测 FID 有提升则增补 1 页展示，否则舍弃。)*

#### 改进 3（解码端 · 15–30 分钟 · 直击原论文 Limitation #2）：**Decoder-only 领域微调（参照 Stability AI `sd-vae-ft-mse`）**
- **解决痛点**：原论文第 5 节指出第一阶段自编码器的重建精度是精细细节瓶颈；通用 OpenImages `256²` 预训练解码器在 `128×128` 人脸上存在细微眼睛/牙齿/发丝伪影。
- **为什么不微调编码器**：放开编码器联训会破坏潜空间分布并诱发潜空间坍塌（原论文 Table 1 的 LSGM 已反面验证）。
- **正确实现**：
  1. **彻底冻结编码器 $\mathcal{E}$**（`requires_grad_(False)`），仅放开解码器 $\mathcal{D}$；
  2. 在 CelebA-HQ `128×128` 训练集上用 **`L1 + LPIPS` 感知损失** 微调解码器 $\mathcal{D}$（约 15–30 分钟）；
  3. **即插即用**：潜空间不变，**Stage 2 无需重训**，直接把推理最后一步的解码器替换为微调后的 $\mathcal{D}_{\text{ft}}$！
- **对比产出**：
  1. 验证集重建指标对比（原解码器 vs 微调解码器的 PSNR / SSIM / R-FID）；
  2. **最强视觉对比**：对 Stage 2 生成的**同一批潜变量 $z_0$**，分别用原 $\mathcal{D}$ 和 $\mathcal{D}_{\text{ft}}$ 解码，展示**眼睛/发丝局部放大对比** + 最终生成 **FID 改善**！

---

### 第 5 步：全组汇总作图（`outputs/`）
编写统一配色的 `plot_figures.py`，产出全组 5 组核心图表：
1. qqr 的 5 款官方 Stage 1 重建表 + 局部放大图；
2. lm 的 `Pixel-DDPM` vs 你的 `LDM-4` 综合对照表 + 生成人脸对比；
3. `原始 Eq. (2)` vs `Min-SNR-5` 收敛曲线；
4. 固定种子 `DDPM / DDIM / DPM-Solver++` 步数矩阵 + 速度–FID 曲线 + $t=1000\to 0$ 去噪演化图；
5. `原始解码器` vs `Decoder-only 微调解码器` 同潜变量局部放大对比 + FID 提升表。

---

## 二、你在约 30 分钟 HTML 汇报中负责的部分（第 3 棒压轴，约 12–13 分钟，建议 9–11 页正文）

> 详细制作规范与 `meng-floral-theme` 复用步骤见 **[06_新版汇报分工与HTML协作规范.md](06_新版汇报分工与HTML协作规范.md)**；实验图直接用相对路径 `../../ldm-project/outputs/ppt_figures/...` 引用，无需重复拷贝 PNG。

1. **承接前两棒伏笔：基准对比与 Table 8 反转真相（~3 min）**：展示 `Pixel-DDPM` vs `LDM-4 / LDM-8`（步数 & 67m 耗时双轴、3 种子审计），直接揭晓两个关键发现——① `LDM-8` 换 DPM++ 仍卡死 `16.51` 的解码地板；② 回收第 2 棒悬念：`KL-f4` 赢 Stage 1 却在 Stage 2 全面输给 `VQ-f4`，完整复现原论文 Table 8。
2. **全链路三大原位改进与无混淆因果消融（~5 min，全场最高光）**：按 **训练端（Min-SNR-5，回应第 1 棒 P04 伏笔）→ 采样端（DPM-Solver++，回应 P05 伏笔）→ 解码端（主动发现 `0.15 vs 0.50 VGG` 混淆后补做无混淆因果消融，实现无条件最高 `14.11` / P=0.745, R=0.500 与单调最优 R-FID `5.38`）** 递进展开，充分体现团队自己的质疑与排查思考。
3. **多模态条件拓展精选（~3 min）**：紧扣第 1 棒 Fig. 3 双路由，精选展示 **Text-to-Face（`CFG s=2.0` FID `14.20` + DAAM 词级 `Q/K/V` 热力图）**、**4× 超分（感知-失真权衡 `FID 10.10`）** 与 **人脸补全（50% 半脸零接缝 `FID 7.19`）**。
4. **诚实复盘、前沿演进与开启 Q&A（~1.5 min）**：展示长步数 `60k→156.9k` 在 90k 处的过拟合拐点复盘，串联 **LDM → SD3 / FLUX / DiT / Sora**，开启 10 分钟提问环节（SLERP / SDEdit 与完整细分表入附录按需呼出）。
