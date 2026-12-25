# 新版翻转课堂汇报分工、串联逻辑与 HTML 协作规范（2026-12-25 定案）

> **适用对象**：本组全体成员（**李萌 lm · 邱千柔 qqr · 付钰茜 fyx**）及**三方协作智能体**  
> **核心变动**：① 汇报顺序由旧版 `qqr → lm → fyx` 正式调整为 **单向三棒 `lm（第 1 棒）→ qqr（第 2 棒）→ fyx（第 3 棒）`**；② 汇报载体统一为 **离线单文件 16:9 HTML 网页幻灯片**，全组采用统一的 Canva 手绘花卉粉彩风主题（`meng-floral-theme`）；③ 总时长严格压缩至 **约 30 分钟正文汇报 + 10 分钟现场 Q&A**，突出因果主线与自主思考，不堆砌碎片信息。

---

## 一、为什么要调整顺序与精简节奏？

结合课程反馈（避免汇报变成零散信息拼接、缺少听众视角与团队独立思考），三人协商敲定以下逻辑重构：

1. **先建全局框架，再拆内部零件**：听众尚不了解 Diffusion 与 LDM 全局结构时，直接开讲 VAE / LPIPS / PatchGAN 会显得突兀。调整后由 **lm 先讲清“为何多步去噪 → 为何要迁入潜空间 → LDM 全景架构（Fig. 3）”**，并**刻意将第一阶段编解码器 $\mathcal{E}/\mathcal{D}$ 留作黑盒悬念**。
2. **顺滑拆盒，不做回跳**：**qqr 第 2 棒**顺势接住这个压缩黑盒，拆解 VAE + LPIPS + PatchGAN 为何能保住清晰纹理，并用 5 款官方自编码器在 `128×128` CelebA-HQ 上的实测选型敲定 `vq-f4` 主线与 `vq-f8` 副线，最后把“为何 `kl-f4` 重建更好却仍选 `vq-f4`”的悬念抛给第 3 棒。
3. **重头戏压轴，突出独立思考与实证闭环**：**fyx 第 3 棒**用全组 12 项 A800 实测数据一口气回应前两棒埋下的全部伏笔——`Pixel-DDPM vs LDM-4/8`（含 `KL-f4 vs VQ-f4` Table 8 反转真相）、全链路三大原位改进（尤其是**主动发现变量混淆并补做无混淆因果消融**的科学严谨性）、以及跨模态条件生成高光（Text-to-Face `Q/K/V` 热力图、4× SR 感知-失真权衡、零接缝 Inpainting）。
4. **正文极简、细节入附录**：每棒主流程只讲高信号核心内容；底层代码、长公式推导、额外消融表一律放入各棒末尾 **Q&A 附录页**，答辩被问到时一键直达。

---

## 二、最终定案：单向三棒时间轴与分工边界（总计 ~29–30 分钟）

| 棒次 | 主讲人 | 建议时长 | 建议页数 | 正文核心讲什么（必须讲透） | 刻意留白 / 放附录（不在正文展开） | 对下一棒的衔接悬念 / 承接点 |
| :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **第 1 棒** | **李萌（lm）** | **~10 min** | **8 页正文**<br>+ 4 页 Q&A 附录<br>*(初版已上传)* | 1. 全组封面、核心问题与三棒分工（P01）<br>2. 为何需要多步扩散 + 本组 A800 去噪轨迹（P02）<br>3. 扩散训练与生成双轨流程（白话 ↔ 公式切换，P03）<br>4. 前向符号 $\beta_t,\alpha_t,\bar{\alpha}_t,\text{SNR}(t)$ + 交互演示（P04）<br>5. DDIM 免重训跳步采样与 ODE/SDE 边界（P05）<br>6. LDM 失真-码率解耦动机（Fig. 2，对齐 `128²` 维度，P06）<br>7. LDM 全景架构（动态 Fig. 3，$\mathcal{E}/\mathcal{D}$ 留黑盒，P07）<br>8. 公平对照协议与 `128²` 防 OOM 线 + 交棒（P08） | 放附录 Q1–Q4：<br>• 2D 卷积偏置与冻结一阶段（Fig. 1）<br>• U-Net 层级与 3 段 PyTorch 代码<br>• Cross-Attention 词元热力图<br>• Concat 外推与 CFG 交互演示 | **埋下 3 个伏笔给第 3 棒**：<br>• P04 `SNR(t)` → `Min-SNR-5`<br>• P05 ODE → `DPM-Solver++`<br>• P07 条件双路由 → T2I / SR / Inpaint<br>**交棒第 2 棒**：打开 P07 的 $\mathcal{E}/\mathcal{D}$ 黑盒 |
| **第 2 棒** | **邱千柔（qqr）** | **~7 min** | **建议 5–6 页正文**<br>+ 1–2 页附录 | 1. 承接第 1 棒 $\mathcal{E}/\mathcal{D}$ 黑盒：1 页讲清 Stage 1 自编码器架构与输入输出维度<br>2. 为什么 Stage 1 不能只用 MSE/L1：直觉讲清 **LPIPS 感知损失 + PatchGAN 局部对抗损失**<br>3. 下采样倍率 $f$ 与 **KL-reg vs VQ-reg** 两种潜空间正则化差异<br>4. **本组 5 款官方自编码器实测选型**（`kl-f4 / vq-f4 / kl-f8 / vq-f8 / vq-f16` 指标表 + 眼睛/发丝局部放大图）<br>5. 潜空间 `scale_factor` 标定（`vq-f4: 0.9303`, `vq-f8: 0.9736`）、预缓存管线与最终选型拍板 + 交棒 | • 不重复讲 Diffusion 原理或背景痛点<br>• 详细数据下载脚本、全部 3k 细项统计放附录或备注 | **承接第 1 棒**：打开 $\mathcal{E}/\mathcal{D}$ 黑盒并呼应 `128²` 维度换算<br>**抛悬念给第 3 棒**：为什么 `kl-f4` Stage 1 重建更优（R-FID `3.61` vs `5.82`），主线却仍选 `vq-f4`？Stage 2 见分晓！ |
| **第 3 棒** | **付钰茜（fyx）** | **~12–13 min** | **建议 9–11 页正文**<br>+ 2–3 页附录 | 1. **基准对比主战果**：`Pixel-DDPM` vs `LDM-4 / LDM-8`（步数 & 67m 耗时双轴、3 种子审计、人脸对比，解开 `LDM-8` 卡死 `16.51` 与 `KL-f4 vs VQ-f4` Table 8 反转真相）<br>2. **三大原位改进主线**：<br>&nbsp;&nbsp;• 改进 1：`Min-SNR-5`（回应 P04 伏笔，5k 快 `-4.05`，3/3 种子胜出）<br>&nbsp;&nbsp;• 改进 2：`DPM-Solver++`（回应 P05 伏笔，20s 反超 DDIM-50 且快 `2.4×`）<br>&nbsp;&nbsp;• 改进 3：**无混淆 Decoder-FT 因果消融**（全组最高光：主动揪出 `0.15 vs 0.50 VGG` 混淆，补测无 GAN `0.5·VGG` 达无条件最高 **`14.11` / P=0.745, R=0.500**，`FT-GAN+` 达最优 **R-FID `5.38`**）<br>3. **多模态条件拓展精选**（呼应 Fig. 3 双路由）：<br>&nbsp;&nbsp;• Cross-Attn：`Text-to-Face`（`CFG s=2.0` FID `14.20` + DAAM 词级热力图）<br>&nbsp;&nbsp;• Spatial Concat：`4× SR`（感知-失真权衡 `FID 10.10`）& `Inpainting`（50% 半脸零接缝 `FID 7.19`）<br>4. **诚实复盘与总结**：长步数 `60k→156.9k` 过拟合拐点（90k 最优）+ LDM → SD3/FLUX/DiT 演进 + 开启 Q&A | • SLERP / SDEdit 编辑、全部 14 组采样细分表、原始训练日志细节可放附录按需展示<br>• 原论文 Sec. 4 表格仅挑 1–2 个与本组直接对照的关键数字（如 Table 1 `0.72/0.49`、Table 8），不逐表念稿 | **回收前两棒全部伏笔**，用完整因果链收束全组 30 分钟汇报 |

> **说明**：三人的代码与实验职责保持不变（qqr：数据基建 + Stage 1 5 款选型 + 潜变量预缓存与 `eval_metrics.py`；lm：像素空间对照组 `Pixel-DDPM` 复现 + 理论主讲；fyx：LDM 全套复现 + 三大改进 + 多模态拓展与统筹），本次变更聚焦**汇报先后顺序、叙事衔接与统一 HTML 视觉交付**。

---

## 三、全组必须统一的事实口径（三方智能体严禁写错！）

| 核对项 | 全组唯一权威口径（来源：`docs/04_实验结果汇总与PPT素材索引.md`） | 常见旧稿错误（禁止沿用） |
| :--- | :--- | :--- |
| **数据集** | CelebA-HQ 全量 30,000 张人脸，`128×128`，`[-1, 1]`，固定 `27,000 训练 / 3,000 验证` | 勿写 256×256 当本组尺寸（256² 仅用于引用原论文） |
| **主线 Stage 1 底座** | **`vq-f4`**（`3×32×32`, 16×, `scale_factor=0.9303`, R-FID `5.82`, PSNR `29.65`）+ 副线 **`vq-f8`**（`4×16×16`, 48×, `scale_factor=0.9736`, R-FID `8.97`） | **严禁再写“最终选定 `kl-f4` 为主线”**！`kl-f4` 为 Stage 1 重建最优 (`3.61`)，已在实验 11 中作为 Table 8 消融证实 Stage 2 输给 `vq-f4` |
| **三组 U-Net 参数量** | `Pixel-DDPM`: **64.05M** · `LDM-4 (vq-f4)`: **64.64M** · `LDM-8 (vq-f8)`: **65.99M**（均在 `16×16` 与 `8×8` 开启自注意力）；`Text-to-Face`: **87.76M** | 勿再用旧计划书里的估算“70M–100M” |
| **统一训练超参** | 60k 步 · `BS=64` · `lr=1e-4` · BF16 · `EMA=0.999` · 线性 $\beta \in [10^{-4}, 0.02]$ · 双轨同 60k 步（FID@3k）与同 67 min 墙钟耗时 | 勿再用旧计划书里的“1h/2h/4h”或“10k/20k/50k/100k” |
| **核心最终数字** | `Pixel-DDPM`: `30.71` (`16.80 GB`, `201.0m`) → `LDM-4 Vanilla`: `18.03` (`4.20 GB`, `68.0m`) → `+Min-SNR-5`: `17.69` → `+DPM++ 50s`: `15.76` → `+无混淆 0.5·VGG`: **`14.11` (`P=0.745, R=0.500`)** / `+FT-GAN+`: R-FID **`5.38`** | 勿混用 FID@1k 与 FID@3k |

---

## 四、给 qqr 与 fyx 智能体的统一 HTML 制作与换肤指南

为了让三人的 HTML 演示页面风格 100% 统一、无缝合并，本仓库已同步上传完整主题套件与第 1 棒参考样板：

### 1. 仓库内对应路径
- **统一视觉主题 Skill（完整离线包）**：[`slides/skills/meng-floral-theme/`](../slides/skills/meng-floral-theme/)
  - 使用说明书：[`SKILL.md`](../slides/skills/meng-floral-theme/SKILL.md)
  - 双主题（浅色奶油默认 + `T` 键暖棕深色）与弹性动效完整 CSS：[`references/floral-theme-kit.css`](../slides/skills/meng-floral-theme/references/floral-theme-kit.css)
  - 外壳 DOM、4 套分章植物氛围背景、19 张贴图清单与 60fps 切页 JS 引擎：[`references/shell-and-transition-guide.md`](../slides/skills/meng-floral-theme/references/shell-and-transition-guide.md)
  - 离线贴图安装 + 按页自动中文字体子集化 + Playwright 视觉探针脚本：[`scripts/install_floral_kit.py`](../slides/skills/meng-floral-theme/scripts/install_floral_kit.py)
  - 19 张 Canva 原版透明植物贴图与全量离线字体源文件：[`resources/floral/`](../slides/skills/meng-floral-theme/resources/floral/)、[`resources/fonts/`](../slides/skills/meng-floral-theme/resources/fonts/)
- **第 1 棒（lm）已完成初版样板（已通过三轮独立视觉审校 `[PASS]`）**：
  - 展示 HTML：[`slides/lm_part1/LDM_Part1_lm.html`](../slides/lm_part1/LDM_Part1_lm.html)（克隆仓库后直接浏览器双击打开，支持 `←/→/Space` 翻页、`T` 切深浅主题、`G` 全页总览、`N` 隐藏演讲备注、`F` 全屏、点击图表灯箱放大）
  - 离线资源目录：[`slides/lm_part1/assets/`](../slides/lm_part1/assets/)（含离线 KaTeX、贴图、子集字体与论文原图；本组实验图直接相对路径引用 `../../ldm-project/outputs/ppt_figures/...`，零重复大文件拷贝）

### 2. 三方并行开发目录约定（避免 Git 冲突）
请各自在独立子目录制作本棒 HTML，最后合稿时即可一键拼成完整 30 分钟单文件 Deck：
```text
slides/
├── skills/meng-floral-theme/          # 全组共用主题 Skill（只读复用）
├── lm_part1/                          # ✅ 第 1 棒（李萌）初版已就绪
│   ├── LDM_Part1_lm.html
│   └── assets/
├── qqr_part2/                         # ⏳ 第 2 棒（邱千柔）在此目录新建 LDM_Part2_qqr.html
└── fyx_part3/                         # ⏳ 第 3 棒（付钰茜）在此目录新建 LDM_Part3_fyx.html
```

### 3. 给组员智能体的 5 条硬性规范（请直接转给你的智能体执行）
1. **先读 Skill 与第 1 棒样板**：开工前先通读 `slides/skills/meng-floral-theme/SKILL.md`、`references/floral-theme-kit.css`、`references/shell-and-transition-guide.md` 及 `slides/lm_part1/LDM_Part1_lm.html`，**直接复用同款顶栏、浅/深双主题变量、4 套植物氛围背景、微风花瓣切页引擎、KaTeX 离线加载方式**，严禁另起炉灶改配色或混入外部 CDN。
2. **投影字号与布局底线（`1600×900` 教室投影）**：正文/列表/表格计算字号统一 **`≥ 16.5px`**（硬底线 `≥ 15px`），卡片标题 `≥ 20px`，内置 SVG 文字 `≥ 14.5px`；严禁出现 `0px` 以上的纵向/横向溢出、严禁 `flex: 1` 拉出大面积空心白框、严禁 1–2 字孤立折行。
3. **页面措辞洁净度**：页面正文**不标每页讲几分钟**（节奏统一写进每页 `<section data-notes="...">` 供 `N` 键查看）、**不写“点击切换/拖拽滑块”等界面操作提示语**、**不使用浮夸 AI 套话**（如“痛点/病根/手术刀/赋能/碾压/打脸/闭环/抓手/破局”）、标题不带冗长说明性冒号长尾巴。
4. **实验图直接相对路径引用仓库原图**：例如在 `slides/qqr_part2/` 中直接写 `../../ldm-project/stage1_eval/fig_stage1_zoom_compare.png`，在 `slides/fyx_part3/` 中直接写 `../../ldm-project/outputs/ppt_figures/fig_exp1_pixel_vs_ldm.png`，无需重复拷贝 PNG 造成仓库膨胀；所有实验图包在白底 `.chart-frame` 内并绑定 `openLightbox(...)` 放大。
5. **写完必跑字体子集化 + 探针自检**：
   ```bash
   # 第 1 步：自动复制用到贴图并按你的 HTML 全量汉字离线子集化（需 fontTools + brotli）
   python slides/skills/meng-floral-theme/scripts/install_floral_kit.py install --html slides/<your_dir>/<your_deck>.html --prune-unused

   # 第 2 步：无头 1600×900 截图 + 自动检查微软雅黑泄漏 / 断图 / 贴纸压字 / 溢出 / 深色模式 / 瞬切残影（需 Playwright）
   python slides/skills/meng-floral-theme/scripts/install_floral_kit.py probe --html slides/<your_dir>/<your_deck>.html --out <tmp_audit_dir>
   ```
   确认 `marker_miss=0`、`sym_miss=0`、`errors=0`、`broken_imgs=0`、`overflows=0`、`yahei_leaks=0`、`sticker_overlaps=0`、`dark_ok=True`、`instant_ok=True` 后再提交至本仓库。
