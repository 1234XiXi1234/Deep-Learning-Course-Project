# 新版翻转课堂汇报分工、串联逻辑与 HTML 协作规范（2026-12-26 终版更新）

> **适用对象**：本组全体成员（**李萌 lm · 付钰茜 fyx · 邱千柔 qqr**）及**三方协作智能体**  
> **核心变动（2026-12-26 终版定案）**：① 汇报顺序正式定案为 **单向三棒 `lm（第 1 棒）→ fyx（第 2 棒）→ qqr（第 3 棒）`**（详见配套故事主线文档 **[11_全组汇报故事主线与统一口径_20261226.md](11_全组汇报故事主线与统一口径_20261226.md)**）；② 汇报载体统一为 **离线单文件 16:9 HTML 网页幻灯片**，全组采用统一的 Canva 手绘花卉粉彩风主题（`meng-floral-theme`）；③ 总时长严格压缩至 **约 29–30 分钟正文汇报 + 10 分钟现场 Q&A**，突出因果主线与自主思考，不堆砌碎片信息。

---

## 一、为什么要调整顺序与精简节奏？

结合课程反馈（避免汇报变成零散信息拼接、缺少听众视角与团队独立思考）以及 Phase 0 + A800 Phase 1 因果实验的新战果，三人协商敲定以下逻辑重构：

1. **先建全局框架，立刻落地实测**：由 **lm（第 1 棒）** 先讲清“为何多步去噪 → DDPM / DDIM 推导 → LDM 潜空间动机与全景架构（Fig. 3）”，将第一阶段编解码器 $\mathcal{E}/\mathcal{D}$ 留作黑盒悬念，同时埋下 `SNR(t)`、`ODE` 采样与条件双路由伏笔。
2. **主线复现与三项改进一气呵成**：**fyx（第 2 棒）** 紧接原理，按论文配置选定 `vq-f4` 展示 `Pixel-DDPM vs LDM-4/8` 空间压缩基准、FID 与人眼分歧思考、三项原位改进（Min-SNR-5、DPM-Solver++、无混淆 Decoder-FT 达无条件最高 **`14.11`**）及 CLIP 文生图 `Q/K/V` 热力图，最后将“为何选 `vq-f4` 而不选 Stage 1 重建更好的 `kl-f4`”抛给第 3 棒。
3. **压轴深挖，独立科研探究收尾**：**qqr（第 3 棒）** 打开第一阶段 $\mathcal{E}/\mathcal{D}$ 黑盒并展示 5 款官方 VAE 实测选型，随后基于严格同口径 60k 实验（`S0`，不提早期排障插曲）引出 `kl-f4 vs vq-f4` 矛盾，聚焦展开两个被证实的核心猜想（潜空间通道各向异性 + 连续解码器残差敏感/去 GAN 平滑税）及 Phase 0 + A800 Phase 1 验证实验，以极强的自主思考完美收束。
4. **正文极简、细节入附录**：每棒主流程只讲高信号核心内容；底层代码、已证伪分支细节、额外消融表一律放入各棒末尾 **Q&A 附录页**，答辩被问到时一键直达。

---

## 二、最终定案：单向三棒时间轴与分工边界（总计 ~29–30 分钟）

| 棒次 | 主讲人 | 建议时长 | 建议页数 | 正文核心讲什么（必须讲透） | 刻意留白 / 放附录（不在正文展开） | 对下一棒的衔接悬念 / 承接点 |
| :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **第 1 棒** | **李萌（lm）** | **~9–10 min** | **9 页正文**<br>+ 1 页可选扩展<br>+ 页内 U-Net 弹窗<br>*(v3.1 已上传)* | 1. 封面、成员分工与三棒脉络（P01–P03）<br>2. 为什么需要多步扩散（真实 Plain-VAE 模糊图 vs 本组 5 步去噪演变，P04）<br>3. 前向加噪 4 步公式形变推导 + `SNR(t)`（P05）<br>4. 统一 DDPM 训练/生成双路径架构（P06）<br>5. DDIM 3 步跳步公式形变推导（P07）<br>6. LDM 失真-码率解耦动机（Fig. 2，对齐 `128²` 维度，P08）<br>7. 动态 Fig. 3（2×2 阶段/路由开关 + 页内 U-Net 详图弹窗，$\mathcal{E}/\mathcal{D}$ 留给第 3 棒，P09） | • P10 可选扩展：真实文生图 16×16 Cross-Attention 热力图 + CFG 向量外推<br>• U-Net 详细层级与精简 PyTorch 代码收进 P09 弹窗按需打开 | **埋下伏笔给第 2 棒（fyx）**：<br>• P05 `SNR(t)` → `Min-SNR-5`<br>• P07 ODE → `DPM-Solver++`<br>• P09 条件双路由 → 文生图实战<br>**留悬念给第 3 棒（qqr）**：左侧一阶段 $\mathcal{E}/\mathcal{D}$ 黑盒 |
| **第 2 棒** | **付钰茜（fyx）** | **~11–12 min** | **10 页正文**<br>+ 2 页附录<br>*(12 页版已上传)* | 1. **空间压缩基准**：按论文选 `vq-f4`，`Pixel-DDPM` vs `LDM-4 / LDM-8`（步数与 67m 耗时双轴、3 种子审计、人脸对比）<br>2. **延伸思考**：FID 指标与人类视觉感知分歧（剖析 `LDM-8` 指标低但发丝发糊）<br>3. **三大原位改进主线**：<br>&nbsp;&nbsp;• 改进 1：`Min-SNR-5`（回应 P05 伏笔，5k 快 `-4.05`，3/3 种子胜出）<br>&nbsp;&nbsp;• 改进 2：`DPM-Solver++`（回应 P07 伏笔，20s 反超 DDIM-50 且快 `2.4×`）<br>&nbsp;&nbsp;• 改进 3：**无混淆 Decoder-FT 因果消融**（无 GAN `0.5·VGG` 达无条件最高 **`14.11` / P=0.745, R=0.500**，`FT-GAN+` 达最优 **R-FID `5.38`**）<br>4. **文生图多模态实证**：`Text-to-Face`（`CFG s=2.0` FID `14.20`、CFG 演化、属性墙与 `Q/K/V` 词级热力图）+ 端到端总结与演进 | • 旧版 `KL-f4 vs VQ-f4` 页已移除并移交第 3 棒<br>• SLERP / SDEdit 编辑、全部采样器细分表与 3 种子审计放附录 Q1–Q2 | **回收第 1 棒伏笔**，交出 `30.71 → 14.11` 完整主线战果<br>**抛悬念给第 3 棒（qqr）**：为何主线选 `vq-f4` 而非重建更好的 `kl-f4`？打开 Stage 1 拆解矛盾！ |
| **第 3 棒** | **邱千柔（qqr）** | **~8–9 min** | **建议 6–7 页正文**<br>+ 1–2 页附录 | 1. **打开 Stage 1 黑盒与 5 款选型**：1 页讲清 VAE + `LPIPS` + `PatchGAN` 与 KL vs VQ 差异；展示 5 款实测表与局部放大图（`kl-f4` 重建 `3.69` 优于 `vq-f4` `5.94`）<br>2. **同口径实测矛盾**：不提早期未对齐插曲，直接用 A800 同配置 `S0` 对比 `vq-f4`——步数多时 `kl-f4` 小胜（`15.63 vs 16.15`），但 **Loss 低一半却在 `DPM-10s` 崩盘 `+3.06` FID**，且 `50→100s` 翘尾、无 GAN 微调反差大<br>3. **猜想 1 + 验证（潜空间通道各向异性）**：实验 A/T0-4 测出 `std=[1.26,1.02,0.48]`、$R_{01}=-0.868$、$\kappa=20.51$；`S1` 零参数 3×3 ZCA 白化使 **Loss 反升 `+49.5%`** 而 **`DPM-10s` 暴降 `-4.06` FID**，5/5 采样器全胜官方 `vq-f4`<br>4. **猜想 2 + 验证（解码器敏感度与去 GAN 税）**：实验 B/T0-5 测得 `kl-f4` 误差放大倍率 `2.3×`；`C2b` RAE 抗噪微调低步胜 `C2a` 并消除 `50→100s` 翘尾，同时阐明无 GAN 微调在 `kl-f4` 上的 `+1.83` 平滑税<br>5. **压轴收束全组**：肯定 `vq-f4 + FT`（`14.17/14.11`）的工程最优解，指明 `kl-f4` 释放上限路线（白化 + 保 GAN 抗噪微调） | • 已证伪的 H3a（T0-3 VQ 码本纠偏 DiD<0）与 H4a（T0-4 Min-SNR 低步饿死）不在正文展开，留作 1 句排雷或 Q&A 备答<br>• 详细数据预处理脚本放备注/附录 | **压轴收束全组 30 分钟汇报**，以“发现矛盾 → 双猜想 → 因果实证”展现独立思考 |

> **说明**：三人的代码与实验职责保持不变（qqr：数据基建 + Stage 1 5 款选型 + 潜变量预缓存与 `eval_metrics.py`；lm：像素空间对照组 `Pixel-DDPM` 复现 + 理论主讲；fyx：LDM 全套复现 + 三大改进 + 多模态拓展与统筹），本次变更聚焦**汇报先后顺序、叙事衔接与统一 HTML 视觉交付**。

---

## 三、全组必须统一的事实口径（三方智能体严禁写错！）

| 核对项 | 全组唯一权威口径（来源：`docs/04_实验结果汇总与PPT素材索引.md`） | 常见旧稿错误（禁止沿用） |
| :--- | :--- | :--- |
| **数据集** | CelebA-HQ 全量 30,000 张人脸，`128×128`，`[-1, 1]`，固定 `27,000 训练 / 3,000 验证` | 勿写 256×256 当本组尺寸（256² 仅用于引用原论文） |
| **主线 Stage 1 底座** | **`vq-f4`**（`3×32×32`, 16×, `scale_factor=0.9303`, R-FID `5.94`, PSNR `29.65`）+ 副线 **`vq-f8`**（`4×16×16`, 48×, `scale_factor=0.9736`, R-FID `8.97`）；**`kl-f4`** 在第 3 棒作为同口径矛盾探究与 ZCA/RAE 因果验证 | 勿提早期未对齐 LR/步数插曲或引用旧 `19.48/17.39` 数字；统一度量见 `docs/10` 与 `docs/11` |
| **三组 U-Net 参数量** | `Pixel-DDPM`: **64.05M** · `LDM-4 (vq-f4)`: **64.64M** · `LDM-8 (vq-f8)`: **65.99M**（均在 `16×16` 与 `8×8` 开启自注意力）；`Text-to-Face`: **87.76M** | 勿再用旧计划书里的估算“70M–100M” |
| **统一训练超参** | 60k 步 · `BS=64` · `lr=1e-4` · BF16 · `EMA=0.999` · 线性 $\beta \in [10^{-4}, 0.02]$ · 双轨同 60k 步（FID@3k）与同 67 min 墙钟耗时 | 勿再用旧计划书里的“1h/2h/4h”或“10k/20k/50k/100k” |
| **核心最终数字** | `Pixel-DDPM`: `30.71` (`16.80 GB`, `201.0m`) → `LDM-4`: `18.03` (`4.20 GB`, `68.0m`) → `+Min-SNR-5`: `17.69` → `+DPM++ 50s`: `15.76` → `+无混淆 0.5·VGG`: **`14.11` (`P=0.745, R=0.500`)** / `+FT-GAN+`: R-FID **`5.38`** | 勿混用 FID@1k 与 FID@3k |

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
├── lm_part1/                          # ✅ 第 1 棒（李萌）v3.1 已就绪
│   ├── LDM_Part1_lm.html
│   └── assets/
├── fyx_part3/                         # ✅ 第 2 棒（付钰茜）12 页版已就绪（保留原目录名防断链）
│   └── LDM_Part3_fyx.html
└── qqr_part2/                         # ⏳ 第 3 棒（邱千柔）在此目录（或 qqr_part3/）新建 HTML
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
