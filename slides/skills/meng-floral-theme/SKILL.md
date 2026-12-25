---
name: meng-floral-theme
description: >-
  Applies MenG's Canva Multicolor Playful Rainbow Organic Floral Wellness theme
  to single-file 16:9 HTML presentation decks (新建或换肤迁移手绘花卉粉彩风 HTML 幻灯片).
  Bundles 19 authentic transparent Canva botanical stickers, offline unified
  hand-printed fonts (Jua + ZCOOL KuaiLe + Mali + LXGW Marker Gothic with
  per-deck CJK auto-subsetting), light/dark semantic tokens, elastic card hover
  delights, ambient sticker micro-animations, and silky 60fps cross-glide page
  transitions. Always pair with `meng-html-slides` for presentation narrative,
  projection typography floor, and final audit rules. Do NOT use for personal
  vertical-scroll experiment explainers (`meng-explainer-html`) or non-floral
  corporate/monochrome decks.
---

# Canva 手绘花卉粉彩风 HTML 幻灯片主题套件（`meng-floral-theme`）

沉淀自 Canva 模板 `DAHen63H_fg`（*Multicolor Playful Rainbow Organic Floral Wellness Presentation*）向课程演示 HTML 的全套迁移，并经多轮独立视觉审计与空白实测打磨。提供 **100% 离线自包含** 的 19 张原版透明贴图、全中英文统一手绘圆润字体自动子集化工具、浅/深双主题 CSS、弹性卡片悬停微交互及丝滑 60fps 植物微风切页引擎。

## 依赖与边界

- **前置协作 skill**：必须联动 `meng-html-slides`（负责 16:9 投影字号底线 `≥16.5px`、零空心盒、`meng-style-polish` 措辞红线、`#N` Hash 壳层契约及 `audit_deck.py` 静态与渲染审计）。
- **原地改版保护红线**：给已有 HTML 换肤前，**必须先将原稿备份至会话 `scratch/backup/`**，再原地增量修改，严禁覆盖未备份原稿或破坏同目录其他 HTML 共享的 `assets/`。
- **内置资源与参考**：
  - 完整浅/深双主题与动效 CSS：[references/floral-theme-kit.css](./references/floral-theme-kit.css)
  - 外壳 DOM、4 套即用植物背景场景、19 张贴图清单、组件模板与完整切页/快捷键 JS 引擎：[references/shell-and-transition-guide.md](./references/shell-and-transition-guide.md)
  - 离线安装、按页自动子集化中文字体、缺字检查与 DOM 探针脚本：[scripts/install_floral_kit.py](./scripts/install_floral_kit.py)

---

## 一、五步标准工作流

### 第 1 步：定好视觉色板与完整外壳结构
1. 在 `<head>` 中引入离线字体表：
   ```html
   <link rel="stylesheet" href="./assets/fonts/floral_fonts.css">
   ```
2. 引入 [references/floral-theme-kit.css](./references/floral-theme-kit.css) 的双主题变量与组件样式：
   - **浅色默认（`<html lang="zh-CN" data-theme="light">`）**：奶油底 `#FAEFE0`、软白卡 `#FCFBF9`、深炭墨字 `#474242`，六大语义粉彩色槽精确取自 Canva 原版（天蓝 `#A0CED9`、薄荷 `#CDEAC0`、丁香粉 `#EDD8DE`、杏桃 `#FFC580`、鹅黄 `#FDEBAC`、珊瑚橘 `#FC9982`），正文字色自动加深以保证教室投影对比度。
   - **深色模式（`T` 键）**：暖棕炭底 `#241F1C` + **不透明**深色卡片底色（严禁使用半透明 `rgba(...)` 导致背景贴图透字），背景贴图自动压暗至 `opacity: 0.38`。
   - 顶栏 `.ch-pill` 自动按 5 色粉彩轮换高亮（亦可用 `data-tone="amber|sky|mint|lilac|coral"` 指定）；内页顶栏波浪线自动 3 色轮换（亦可用 `data-zigzag="mint|peach|lilac"` 指定），适配任意章数与页数。
3. 直接复用 [references/shell-and-transition-guide.md](./references/shell-and-transition-guide.md) §2 的完整外壳 DOM（含顶栏、4 套即用 `#floral-backdrop` 植物背景场景、`#transition-veil`、页脚与备注/总览/灯箱弹层）。

### 第 2 步：铺设贴图、微动效与弹性悬停交互
- **背景氛围贴图（每章 5–6 枚）**：直接套用 §2 内置的 4 套 `.fb-scene`（封面 + 3 套内页章节氛围），在四角与边缘铺设透明贴图并分配错峰微动效（叶枝/花茎 `.anim-sway`、雏菊/水彩花 `.anim-breath`、星芒 `.anim-twinkle`、点阵/山丘/郁金香 `.anim-float`、5 瓣小花 `.anim-wiggle`），浅色透明度 `0.56–0.95`，避免淡到看不见。
- **前景贴纸全覆盖（每页至少 2–5 枚）**：
  - 封面（P01）：白底暖金光晕椭圆 `.floral-hero-card` + 彩虹拼色英文（`.rb-1`..`.rb-6`）+ `zigzag_peach.png` + 带顶部圆形花朵徽章 `.toc-medallion` 的粉彩目录卡（3 章节用 `.grid-3`，4 章节用 `.grid-4`）；
  - 全部内页：每个 `.s-kicker` 左侧挂载 24px 旋转小花 `.sh-flower.anim-wiggle`；`.s-head::before` 从 `left: 184px` 起绘制虚线，`.s-head::after` 用透明底叠放分章波浪线（`zigzag_mint / peach / lilac`），绝不在深色或背景贴图上挖出不透明矩形补丁；
  - 重点概念卡、符号卡、总结条与末页总结卡挂载 `.card-sticker` 或 `.has-medallion`，**做到全套页面均无“光秃秃”的页面**。
- **弹性悬停复用**：小/中型概念卡、符号卡、着色要点条与总结卡加 `.card-lift`（悬停 `translateY(-4.5px) scale(1.012)`，同步触发角贴/徽章花朵旋转放大）；含滑块、Canvas 或可点 SVG 的大容器仅做温和 `-2px` 抬升防控件晃动；`.math-box`、`.k-badge`、`.chart-frame` 与表格行配轻悬停反馈。

### 第 3 步：安装离线贴图并按本稿汉字自动子集化字体
写完或改完 HTML 后，用含 `fontTools` + `brotli` 的 Python 环境运行安装脚本（`pip install fonttools brotli`）（支持改稿后反复幂等重跑）：

```powershell
python slides/skills/meng-floral-theme/scripts/install_floral_kit.py install --html "slides/<your_dir>/<your_deck>.html" --prune-unused
```

脚本会自动完成：
1. 剔除 HTML/CSS 注释后解析真实引用（含外链本地 `.css`），仅复制实际用到的 Canva 透明 PNG 至 `<deck_dir>/assets/floral/`（加 `--prune-unused` 自动避免孤儿文件警告）；
2. 复制 `jua_regular.woff2`、`mali_500/600/700.woff2`、`lxgw_sym_subset.woff2` 至 `<deck_dir>/assets/fonts/`；
3. 扫描目标 HTML 全部汉字，离线子集化生成轻量 `zcool_kuaile_subset.woff2`（**自动排除偏细变形的 `从` `U+4ECE`**）与 `lxgw_marker_gothic_subset.woff2`（单 400 字重），写出 `floral_fonts.css`，并额外核查全部可见非 ASCII 符号（如 `ᵀ`、`ₖ`、`↺`）在 5 套离线字体中的覆盖率，缺字时立刻报警。

### 第 4 步：接入完整外壳控制器与丝滑 60fps 切页引擎
直接复制 [references/shell-and-transition-guide.md](./references/shell-and-transition-guide.md) §4 的完整 `<script>`：
- 仅用纯 GPU `transform: translate3d(...) scale(...)` + `opacity` 重叠过渡（退场 `400ms`、进场 `500ms cubic-bezier(0.16, 1, 0.3, 1)`），页内元素仅做 `7px` 无透明度闪烁的轻惯性落位 `.just-entered`；
- 叠加 4 朵边角弧线飘花与按章色调自动匹配的柔和光雾；Canvas 动画接入 `window.onSlideEnter` 回调并延后至下一帧重绘；
- `go(idx, { instant: true })` 通过临时挂载 `.no-trans` + 强制同步重排（`void stage.offsetHeight`）保证在正常动效模式下 **0ms 零残影瞬切**。

### 第 5 步：三关自动化与独立子代理视觉终验（强制）
1. **标准体检**：调用 `meng-html-slides` 的 `audit_deck.py --render` 验证 16:9 零溢出、字号底线、零空心盒、零孤儿资产与零 CDN。
2. **主题专项探针**：用含 Playwright 的 Python 环境运行本 skill 探针脚本（`pip install playwright && playwright install chromium`），采集全部浅色页、封面/中间内页/末页深色图、`170ms / 730ms` 切页帧与 `instant_jump_check.png`，并自动校验深色切换断言、`Microsoft YaHei / Consolas` 全元素泄漏（含 `code/strong/em/sub/sup`）、全页断图、贴纸压字与瞬切残影：
   ```powershell
   python slides/skills/meng-floral-theme/scripts/install_floral_kit.py probe --html "slides/<your_dir>/<your_deck>.html" --out "tmp_floral_audit"
   ```
3. **独立只读子代理逐页看图复核**：派发独立只读审校子代理（禁用写工具）打开 `floral_probe_report.json` 及全部渲染 PNG，重点核查字体统一、异形字/伪粗体、贴图压字、1–2 字孤行折行、深色透字、顶栏波浪线底色干净度与切页残影；检出任何缺陷必须返修并复验直至子代理签发 `[PASS]`。

---

## 二、已踩坑硬防线（禁止复发）

| 踩坑点 | 根因 | 必守做法 |
|---|---|---|
| 中文正文/SVG/Canvas 退回微软雅黑 | 只给标题设了主题字体，正文与 SVG/Canvas 沿用系统默认 | `--font-sans` 绑定 `"Mali", "LXGW Marker Gothic", "LXGW Sym"`；加 `svg, svg text, svg tspan { font-family: var(--font-sans); }`；Canvas 使用 `400 19px "Jua","ZCOOL KuaiLe","LXGW Marker Gothic"` |
| `ZCOOL KuaiLe` 中 `从` 字变形、中文引号/`·`/`①` 错乱 | `Jua` 抢占引号与 `·`，`ZCOOL KuaiLe` 的 `U+4ECE` 笔画极细 | 由 `install_floral_kit.py` 自动写死：`Jua/Mali` 限 `U+0020-007E`，`ZCOOL KuaiLe` 排除 `U+4ECE` 与 `·/①②③/→`，自动回退到 `LXGW Marker Gothic` |
| 特殊符号或 Unicode 上下标（`↺`、`ᵀ`、`ₖ`、`ₜ`）退回细灰系统符 | 这些扩展 Unicode 码位不在手绘圆润字体 cmap 内 | 按钮图标改用 `stroke="currentColor"` 的 14px 内联圆润 SVG；数学上下标一律用 HTML `<sup>`/`<sub>` 或 KaTeX，并留意 `install` 报出的 `sym_miss` 警告 |
| SVG/胶囊箭头伪粗体发糊 | 对仅 400 字重的 `LXGW Marker Gothic` 设 `font-weight="800"` 或 `700` | SVG 粗标题与流程胶囊改用 `font-family="var(--font-display)" font-weight="400"`；行内 `<code>` 与交互词元按钮统一走主题字体，禁止 `Consolas` 混入 UI |
| 顶栏波浪线 `.s-head::after` 在背景贴图上挖出实心矩形补丁 | 旧写法用 `background-color: var(--paper-bg)` 遮盖整行虚线，挡住了背景色块与深色底纹 | 改用 `.s-head::before` 从 `left: 184px` 起画虚线，`.s-head::after` 保持 `background-color: transparent` |
| `goSlide(n, { instant: true })` 正常动效下重影 | 未禁用 `.slide` 的 `0.42s` opacity 过渡，前页仍在淡出 | 在 `instant` 分支给 `#stage` 和 `#floral-backdrop` 临时加 `.no-trans`，触发 `void stage.offsetHeight` 后再移除 |
| 贴纸压字、悬停不转、交互后消失或高卡空心肚 | 贴纸塞进 `.c-body` / 动态 `id` 内；或给拉伸的 `.flex-grow` 徽章卡加 `justify-content: space-between` | `.card-sticker` 必须是 `.card` 直接子节点且与动态文案平级；矮卡加 `.has-stamp`，宽列表高卡仅给 `.c-title` 加 `padding-right:34px`；高徽章卡用自然流 + `gap:10px` 禁止 `space-between` 拉空中间 |
| 切页生硬卡顿或闪白 | 整页 `filter: blur()` + `rotate()` + 卡片 `opacity: 0` 延迟弹入 | 严禁整页 blur/rotate 与卡片二次淡入；采用纯 GPU 重叠滑入 + 无透明闪烁 `softSettle` |
