# Shell HTML, Botanical Scenes, Sticker Inventory & Silky Transition Engine

本参考文件提供可直接复制复用的完整外壳 DOM（含顶栏、4 套即用分章植物背景场景、切页遮罩、页脚与备注/总览/放大弹窗）、19 张原版 Canva 贴图清单、核心组件写法与完整切页/快捷键 JS 控制器。完整 CSS 见同目录 [floral-theme-kit.css](./floral-theme-kit.css)。

---

## 1. 19 张原版透明 Canva 贴图清单（`./assets/floral/`）

| 文件名 | 视觉元素 | 典型用途 | 推荐微动效类 |
|---|---|---|---|
| `leaf_mint.png` | 嫩绿手绘叶枝 | 封面左上角 / 章节 1 左上角 | `.anim-sway` |
| `daisy_rainbow.png` | 彩虹条纹雏菊 | 封面左下与右下 / 末章左下 / 封底交棒按钮旁 | `.anim-breath` / `.anim-spin` |
| `sparkles_peach.png` | 杏桃手绘星芒群 | 封面右上 / 各章节右上或右下角 | `.anim-twinkle` |
| `tulips_pastel.png` | 粉彩郁金香花丛 | 封面底边 / 末章底边（居中贴底） | `.anim-float` |
| `hill_mint_squiggle.png` | 薄荷肌理山丘+手绘波纹 | 章节 1 左下角 | `.anim-float` |
| `flower_watercolor.png` | 水彩暖橘大花 | 章节 2 左上角 | `.anim-breath` |
| `flower_tall_botanical.png` | 高枝条纹花卉（橙/蓝/绿） | 章节 2 左下角 | `.anim-sway` |
| `botanical_coral.png` | 珊瑚红花卉叶枝 | 章节 3–4 右下角 | `.anim-sway` |
| `cloud_scallop_peach.png` | 杏桃扇贝云朵 | 章节 2 底部中央淡装饰 | `.anim-float` |
| `dots_mint.png` | 薄荷散点群 | 封面右下 / 章节 3 左上 | `.anim-float` |
| `dots_sky.png` | 天蓝散点群 | 章节 2 右上 | `.anim-float` |
| `dots_orange.png` | 暖橙散点群 | 章节 1 右下 | `.anim-float` |
| `flower_peach.png` | 杏桃 5 瓣小花 | 顶栏品牌标 / 页脚页码胶囊 / 目录与卡片角贴 / 切页花瓣 | `.anim-wiggle` / `.anim-spin` |
| `flower_mint.png` | 薄荷 5 瓣小花 | 绿系眉标 / 目录徽章 / 绿卡角贴 / 切页花瓣 | `.anim-wiggle` |
| `flower_lilac.png` | 丁香粉 5 瓣小花 | 紫粉系眉标 / 目录徽章 / 紫粉卡角贴 / 切页花瓣 | `.anim-wiggle` |
| `flower_sky.png` | 天蓝 5 瓣小花 | 天蓝系眉标 / 目录徽章 / 蓝卡角贴 / 切页花瓣 | `.anim-wiggle` |
| `zigzag_peach.png` | 杏桃手绘波浪线 | 封面主标题下方 + 内页波浪底纹（`data-zigzag="peach"`） | CSS `background-image` |
| `zigzag_mint.png` | 薄荷手绘波浪线 | 内页波浪底纹（`data-zigzag="mint"`） | CSS `background-image` |
| `zigzag_lilac.png` | 丁香粉手绘波浪线 | 内页波浪底纹（`data-zigzag="lilac"`） | CSS `background-image` |

---

## 2. 完整外壳 DOM（可直接复制复用）

> 顶栏 `.ch-pill` 会自动按 `5n+1..5` 循环 5 种粉彩高亮，也可用 `data-tone="amber|sky|mint|lilac|coral"` 手动指定；`#floral-backdrop` 内置 4 套开箱即用的植物背景场景（Scene 1 封面 + 3 套内页章节氛围），任意章数与起始页码均可直接生效。

```html
<div class="deck-shell">
  <header class="topbar">
    <div class="tb-left">
      <div class="tb-brand">
        <img class="tb-flower" src="./assets/floral/flower_peach.png" alt="">
        <span>你的演示标题</span>
      </div>
      <nav class="tb-chapters" id="chapter-nav">
        <!-- data-goto 填该章起始页 1-based 页码；可选 data-tone="amber|sky|mint|lilac|coral" -->
        <button class="ch-pill active" data-goto="1" data-tone="amber">概览</button>
        <button class="ch-pill" data-goto="2" data-tone="sky">一、核心机制</button>
        <button class="ch-pill" data-goto="3" data-tone="mint">二、结构拆解</button>
        <button class="ch-pill" data-goto="4" data-tone="lilac">三、对比总结</button>
      </nav>
    </div>
    <div class="tb-right">
      <button class="icon-btn" id="btn-prev" title="上一页 (←)">←</button>
      <div class="page-ind" id="page-ind">1 / 4</div>
      <button class="icon-btn" id="btn-next" title="下一页 (→)">→</button>
      <button class="icon-btn" id="btn-grid" title="全页总览 (G)">总览 G</button>
      <button class="icon-btn" id="btn-notes" title="演讲备注 (N)">备注 N</button>
      <button class="icon-btn" id="btn-theme" title="深浅主题 (T)">深色 T</button>
    </div>
  </header>
  <div class="progress-track"><div class="progress-fill" id="progress-fill"></div></div>

  <div class="frame-outer">
    <div class="paper-sheet">
      <!-- 分章视差植物氛围背景：data-scene 可填具体章节页码，未精确匹配时 JS 自动按章序轮换内页场景 -->
      <div class="floral-backdrop" id="floral-backdrop" aria-hidden="true">
        <!-- Scene 1 · 封面（复刻 Canva 原版四角植物布局） -->
        <div class="fb-scene active" data-scene="1">
          <div class="org-blob" style="width:370px;height:330px;right:-90px;top:-42px;background:var(--blob-peach);"></div>
          <div class="org-blob" style="width:320px;height:270px;left:-105px;bottom:-85px;background:var(--blob-butter);animation-delay:-5s;"></div>
          <img class="stk anim-sway" src="./assets/floral/leaf_mint.png" alt="" style="top:-14px;left:-16px;width:242px;opacity:0.90;">
          <img class="stk anim-twinkle" src="./assets/floral/sparkles_peach.png" alt="" style="top:20px;right:44px;width:132px;opacity:0.95;">
          <img class="stk anim-breath" src="./assets/floral/daisy_rainbow.png" alt="" style="bottom:-68px;left:-62px;width:276px;opacity:0.95;">
          <img class="stk anim-breath" src="./assets/floral/daisy_rainbow.png" alt="" style="bottom:8px;right:-36px;width:176px;opacity:0.92;animation-delay:-3s;">
          <img class="stk anim-float" src="./assets/floral/dots_mint.png" alt="" style="bottom:10px;right:132px;width:122px;opacity:0.86;">
          <img class="stk anim-float" src="./assets/floral/tulips_pastel.png" alt="" style="bottom:-4px;left:50%;margin-left:-275px;width:550px;opacity:0.56;animation-duration:8.5s;">
        </div>

        <!-- Scene 2 · 内页氛围 A（薄荷山丘 + 嫩绿叶枝 + 暖橙散点） -->
        <div class="fb-scene" data-scene="inner-1">
          <div class="org-blob" style="width:340px;height:300px;left:-120px;top:-65px;background:var(--blob-mint);"></div>
          <div class="org-blob" style="width:300px;height:260px;right:-110px;bottom:-80px;background:var(--blob-sky);animation-delay:-4s;"></div>
          <img class="stk anim-sway" src="./assets/floral/leaf_mint.png" alt="" style="top:-20px;left:-24px;width:190px;opacity:0.68;">
          <img class="stk anim-float" src="./assets/floral/hill_mint_squiggle.png" alt="" style="bottom:-24px;left:-18px;width:236px;opacity:0.74;">
          <img class="stk anim-twinkle" src="./assets/floral/sparkles_peach.png" alt="" style="top:16px;right:24px;width:104px;opacity:0.78;">
          <img class="stk anim-float" src="./assets/floral/dots_orange.png" alt="" style="bottom:8px;right:16px;width:118px;opacity:0.74;">
          <img class="stk anim-wiggle" src="./assets/floral/flower_sky.png" alt="" style="bottom:112px;right:-10px;width:48px;opacity:0.76;">
        </div>

        <!-- Scene 3 · 内页氛围 B（水彩暖橘花 + 高枝条纹花 + 杏桃扇贝云） -->
        <div class="fb-scene" data-scene="inner-2">
          <div class="org-blob" style="width:330px;height:290px;right:-115px;top:-55px;background:var(--blob-butter);"></div>
          <div class="org-blob" style="width:320px;height:270px;left:-115px;bottom:-80px;background:var(--blob-lilac);animation-delay:-6s;"></div>
          <img class="stk anim-breath" src="./assets/floral/flower_watercolor.png" alt="" style="top:-22px;left:-26px;width:188px;opacity:0.68;">
          <img class="stk anim-sway" src="./assets/floral/flower_tall_botanical.png" alt="" style="bottom:-14px;left:-12px;width:146px;opacity:0.74;">
          <img class="stk anim-float" src="./assets/floral/dots_sky.png" alt="" style="top:14px;right:16px;width:120px;opacity:0.74;">
          <img class="stk anim-float" src="./assets/floral/cloud_scallop_peach.png" alt="" style="bottom:-16px;left:50%;margin-left:-128px;width:256px;opacity:0.56;">
          <img class="stk anim-wiggle" src="./assets/floral/flower_mint.png" alt="" style="bottom:20px;right:18px;width:54px;opacity:0.78;">
        </div>

        <!-- Scene 4 · 内页氛围 C / 总结末章（珊瑚花卉 + 彩虹雏菊 + 底部郁金香） -->
        <div class="fb-scene" data-scene="inner-3">
          <div class="org-blob" style="width:340px;height:290px;left:-115px;top:-55px;background:var(--blob-lilac);"></div>
          <div class="org-blob" style="width:320px;height:280px;right:-110px;bottom:-75px;background:var(--blob-peach);animation-delay:-3s;"></div>
          <img class="stk anim-float" src="./assets/floral/dots_mint.png" alt="" style="top:12px;left:16px;width:116px;opacity:0.74;">
          <img class="stk anim-twinkle" src="./assets/floral/sparkles_peach.png" alt="" style="top:14px;right:24px;width:106px;opacity:0.80;">
          <img class="stk anim-breath" src="./assets/floral/daisy_rainbow.png" alt="" style="bottom:-54px;left:-52px;width:210px;opacity:0.80;">
          <img class="stk anim-sway" src="./assets/floral/botanical_coral.png" alt="" style="bottom:-10px;right:-12px;width:176px;opacity:0.78;">
          <img class="stk anim-float" src="./assets/floral/tulips_pastel.png" alt="" style="bottom:-8px;left:50%;margin-left:-210px;width:420px;opacity:0.46;animation-duration:9s;">
        </div>
      </div>

      <!-- 丝滑微风花瓣切页覆盖层 -->
      <div class="transition-veil" id="transition-veil" aria-hidden="true">
        <div class="tv-mist"></div>
        <img class="tv-petal" src="./assets/floral/flower_peach.png" alt="" style="top:8%;left:32%;--d:0ms;width:28px;height:28px;">
        <img class="tv-petal" src="./assets/floral/flower_mint.png" alt="" style="top:82%;left:42%;--d:50ms;width:26px;height:26px;">
        <img class="tv-petal" src="./assets/floral/flower_lilac.png" alt="" style="top:14%;left:64%;--d:90ms;width:30px;height:30px;">
        <img class="tv-petal" src="./assets/floral/flower_sky.png" alt="" style="top:78%;left:70%;--d:125ms;width:26px;height:26px;">
      </div>

      <main class="stage" id="stage">
        <!-- 每页 <section class="slide" data-slide="1" data-chapter="1" data-title="页标题" data-notes="演讲备注"> -->
      </main>

      <!-- 底部柔和圆点线 + 小花页码胶囊 -->
      <div class="floral-footer" aria-hidden="true">
        <div class="ff-dots"></div>
        <div class="ff-page-pill">
          <img src="./assets/floral/flower_peach.png" alt="">
          <span id="sg-page-num">1</span>
        </div>
        <div class="ff-dots"></div>
      </div>
    </div>
  </div>
</div>

<!-- 演讲备注抽屉 (N 键) -->
<aside class="notes-drawer" id="notes-drawer" aria-label="演讲备注">
  <div class="notes-head">
    <span id="notes-title">演讲备注</span>
    <button class="icon-btn" id="btn-notes-close">关闭</button>
  </div>
  <div class="notes-body" id="notes-body"></div>
</aside>

<!-- 全页总览弹层 (G 键) -->
<div class="overview-modal" id="overview-modal" role="dialog" aria-label="全页总览">
  <div style="max-width:1460px;margin:0 auto;display:flex;justify-content:space-between;align-items:center;">
    <div style="font-family:var(--font-display);font-size:24px;color:#faefe0;">全页总览（点击直达，按 Esc 关闭）</div>
    <button class="icon-btn" id="btn-grid-close">关闭 Esc</button>
  </div>
  <div class="ov-grid" id="ov-grid"></div>
</div>

<!-- 图表放大灯箱 -->
<div class="lightbox" id="lightbox" role="dialog" aria-label="图表放大查看">
  <div class="lb-box">
    <img id="lb-img" src="" alt="">
    <div class="lb-cap" id="lb-cap"></div>
  </div>
</div>
```

---

## 3. 核心视觉组件模板

### A. 封面光晕椭圆 + 彩虹拼色英文 + 粉彩花朵徽章目录卡（支持 `.grid-3` 或 `.grid-4`）
```html
<div class="floral-hero-card">
  <div style="display:flex;gap:10px;flex-wrap:wrap;justify-content:center;">
    <span class="k-badge kb-amber">课程 / 汇报眉标</span>
    <span class="k-badge kb-teal">主题副标</span>
    <span class="k-badge kb-purple">主讲：李萌</span>
  </div>
  <h1 class="floral-cover-h1">
    <span class="rb-word"><span class="rb-1">F</span><span class="rb-2">l</span><span class="rb-3">o</span><span class="rb-4">r</span><span class="rb-5">a</span><span class="rb-1">l</span></span>
    <span>中文主标题</span>
  </h1>
  <img class="floral-zigzag-hero" src="./assets/floral/zigzag_peach.png" alt="">
  <div class="floral-cover-h2">清晰直白的副标题</div>
  <p class="floral-cover-sub">一句总览说明</p>
</div>

<!-- 3 个章节用 .grid-3，4 个章节用 .grid-4；粉彩类可选 toc-peach / toc-mint / toc-lilac / toc-sky -->
<div class="grid-3" style="gap:16px;">
  <div class="sg-toc-card toc-peach" onclick="goSlide(2)">
    <div class="toc-medallion"><img src="./assets/floral/flower_peach.png" alt=""></div>
    <div class="sg-toc-num"><span>01</span><span class="k-badge kb-amber">N 页</span></div>
    <div class="sg-toc-box">板块标题</div>
    <div class="sg-toc-desc">2–3 行简介（避免末尾 1–2 字孤行）</div>
  </div>
</div>
```

### B. 内页标题小花 + 卡片右上角贴纸 + 徽章总结卡（防压字 + 防空心盒硬写法）
```html
<!-- 内页眉标小花：section 可选 data-zigzag="mint|peach|lilac" 指定波浪线颜色（省略则自动三色轮换） -->
<div class="s-head">
  <div>
    <div class="s-kicker">
      <img class="sh-flower anim-wiggle" src="./assets/floral/flower_sky.png" alt="">
      <span class="k-badge kb-blue">一、章节 · 1/3</span>
    </div>
    <h2 class="s-title">干净直白的内页标题</h2>
  </div>
</div>

<!-- 矮卡/要点条：.has-stamp 已内置 padding-right:44px!important，无需手写重复 padding-right；
     贴纸必须是 .card 的直接子节点且与动态文案节点平级！ -->
<div class="card card-tint-blue card-lift has-stamp" style="padding-top:10px;padding-bottom:10px;">
  <img class="card-sticker" src="./assets/floral/flower_mint.png" alt="">
  <div class="c-body" id="dynamic-desc">动态更新文案只改本节点 innerHTML，不会冲掉同级贴纸。</div>
</div>

<!-- 宽列表高卡：避免整卡缩窄导致下方列表孤字折行，仅给标题加 padding-right:34px -->
<div class="card card-good card-lift">
  <img class="card-sticker" src="./assets/floral/flower_mint.png" alt="">
  <div class="c-title" style="padding-right:34px;">卡片标题</div>
  <ul class="c-list good"><li>下方长列表享有完整行宽，不触发孤字折行。</li></ul>
</div>

<!-- 总结/收束徽章卡（复用 P01 顶部花朵徽章）
     注意：不要在拉伸很高的 .flex-grow 稀疏卡片上写 justify-content:space-between，
     否则中间会出现大块空白“空心肚”；改用自然流 + gap:10px 并在下方紧接要点/结论条！ -->
<div class="card card-blue card-lift has-medallion" style="gap:10px;">
  <div class="toc-medallion" style="border-color:var(--p1-bd);"><img src="./assets/floral/flower_sky.png" alt=""></div>
  <div class="c-title">总结维度标题</div>
  <ul class="c-list"><li>核心机制与关键数字</li><li>直接可落地的结论</li></ul>
  <div class="card card-tint-blue" style="padding:8px 12px;margin-top:auto;">
    <div class="c-body" style="font-size:17px;"><strong>一句话带走：</strong>具体结论</div>
  </div>
</div>
```

### C. 自适应圆润重置图标（替代缺字 `↺`）与数学上下标规范
- 不要在文本里写 `↺` 或 Unicode 上下标字符（如 `ᵀ`、`ₖ`、`ₜ`），它们不在手绘圆润字体内，会回退成异形系统字体；一律改用内联圆润 SVG 图标和 HTML `<sup>`/`<sub>`（或 KaTeX）。

```html
<button class="seg-btn" id="btn-reset">
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/>
  </svg>
  <span>归零</span>
</button>
```

---

## 4. 完整外壳控制器与丝滑 60fps 双帧 `requestAnimationFrame` 切页引擎（JS）

> 直接粘贴到 `</body>` 前即可开箱运行：支持任意页数/章数、`#N` Hash 定位、`←/→/Space/T/G/N/F/Esc` 快捷键、全页总览、演讲备注、灯箱放大、丝滑微风花瓣切页，以及用 `.no-trans` + 同步重排保证 `goSlide(n, { instant: true })` 在正常动效模式下 **0ms 零残影瞬切**。

```html
<script>
(() => {
  const stage = document.getElementById('stage');
  const slides = Array.from(document.querySelectorAll('section.slide'));
  const total = slides.length;
  const chPills = Array.from(document.querySelectorAll('#chapter-nav .ch-pill'));
  const pageInd = document.getElementById('page-ind');
  const sgPageNum = document.getElementById('sg-page-num');
  const progressFill = document.getElementById('progress-fill');
  const floralBackdrop = document.getElementById('floral-backdrop');
  const transitionVeil = document.getElementById('transition-veil');
  const btnTheme = document.getElementById('btn-theme');
  const btnNotes = document.getElementById('btn-notes');
  const btnGrid = document.getElementById('btn-grid');
  const notesDrawer = document.getElementById('notes-drawer');
  const notesTitle = document.getElementById('notes-title');
  const notesBody = document.getElementById('notes-body');
  const ovModal = document.getElementById('overview-modal');
  const ovGrid = document.getElementById('ov-grid');
  const lightbox = document.getElementById('lightbox');
  const lbImg = document.getElementById('lb-img');
  const lbCap = document.getElementById('lb-cap');

  const prefersReduced = () => window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const VEIL_TONES = {
    amber: ['rgba(255,197,128,0.24)', 'rgba(253,235,172,0.16)'],
    sky:   ['rgba(160,206,217,0.26)', 'rgba(205,234,192,0.14)'],
    mint:  ['rgba(205,234,192,0.26)', 'rgba(160,206,217,0.14)'],
    lilac: ['rgba(237,216,222,0.30)', 'rgba(205,234,192,0.14)'],
    coral: ['rgba(255,192,159,0.26)', 'rgba(253,235,172,0.16)']
  };
  const VEIL_CYCLE = [VEIL_TONES.amber, VEIL_TONES.sky, VEIL_TONES.mint, VEIL_TONES.lilac, VEIL_TONES.coral];

  let curIdx = 0;
  let initialized = false;
  let veilTimer = null;
  let settleTimer = null;
  const exitTimers = new Map();

  // Build Overview Grid automatically from slide data-title attributes
  if (ovGrid) {
    ovGrid.innerHTML = slides.map((s, i) => {
      const title = s.dataset.title || `第 ${i + 1} 页`;
      return `<div class="ov-item" data-idx="${i}"><div class="ov-num">P${String(i + 1).padStart(2, '0')}</div><div class="ov-t">${title}</div></div>`;
    }).join('');
    ovGrid.addEventListener('click', (e) => {
      const item = e.target.closest('.ov-item');
      if (!item) return;
      toggleOverview(false);
      go(Number(item.dataset.idx));
    });
  }

  function resolveChapterIndex(slideEl) {
    const chVal = String(slideEl.dataset.chapter || '1');
    let idx = chPills.findIndex(p => String(p.dataset.goto) === chVal);
    if (idx >= 0) return idx;
    const sNum = Number(slideEl.dataset.slide || (slides.indexOf(slideEl) + 1));
    for (let i = chPills.length - 1; i >= 0; i--) {
      if (Number(chPills[i].dataset.goto || 1) <= sNum) return i;
    }
    return 0;
  }

  function getVeilTint(chIdx) {
    const pill = chPills[chIdx];
    const tone = pill && pill.dataset.tone;
    if (tone && VEIL_TONES[tone]) return VEIL_TONES[tone];
    return VEIL_CYCLE[chIdx % VEIL_CYCLE.length];
  }

  function syncFloralBackdrop(activeCh, chIdx, slideIdx) {
    if (!floralBackdrop) return;
    const scenes = Array.from(floralBackdrop.querySelectorAll('.fb-scene'));
    if (!scenes.length) return;
    const exactIdx = scenes.findIndex(sc => String(sc.dataset.scene) === String(activeCh));
    let pickIdx;
    if (exactIdx >= 0) {
      pickIdx = exactIdx;
    } else if (slideIdx === 0 || scenes.length === 1) {
      pickIdx = 0;
    } else {
      // Reserve scene 0 for cover, cycle scenes 1..N-1 across inner chapters
      const innerCount = scenes.length - 1;
      pickIdx = 1 + (Math.max(0, chIdx - 1) % innerCount);
    }
    scenes.forEach((sc, i) => sc.classList.toggle('active', i === pickIdx));
  }

  function triggerFloralBreeze(isNext, chIdx) {
    if (!transitionVeil || !floralBackdrop || prefersReduced()) return;
    const [c1, c2] = getVeilTint(chIdx);
    transitionVeil.style.setProperty('--veil-c1', c1);
    transitionVeil.style.setProperty('--veil-c2', c2);
    transitionVeil.classList.remove('sweep-next', 'sweep-prev');
    floralBackdrop.classList.remove('nudge-next', 'nudge-prev');
    requestAnimationFrame(() => {
      transitionVeil.classList.add(isNext ? 'sweep-next' : 'sweep-prev');
      floralBackdrop.classList.add(isNext ? 'nudge-next' : 'nudge-prev');
    });
    if (veilTimer) clearTimeout(veilTimer);
    veilTimer = setTimeout(() => {
      transitionVeil.classList.remove('sweep-next', 'sweep-prev');
      floralBackdrop.classList.remove('nudge-next', 'nudge-prev');
    }, 780);
  }

  function go(idx, opts) {
    if (!total) return;
    const target = Math.max(0, Math.min(total - 1, Number(idx) || 0));
    const prev = curIdx;
    const instant = !!(opts && opts.instant) || !initialized || prefersReduced();
    const targetEl = slides[target];
    const activeCh = targetEl.dataset.chapter || String(target + 1);
    const chIdx = resolveChapterIndex(targetEl);

    if (target !== prev) {
      const isNext = target > prev;
      if (!instant) {
        const outSlide = slides[prev];
        const inSlide = targetEl;
        if (exitTimers.has(outSlide)) clearTimeout(exitTimers.get(outSlide));
        if (exitTimers.has(inSlide)) { clearTimeout(exitTimers.get(inSlide)); exitTimers.delete(inSlide); }

        outSlide.classList.remove('active', 'just-entered', 'prep-left', 'prep-right', 'exit-left', 'exit-right');
        outSlide.classList.add(isNext ? 'exit-left' : 'exit-right');
        exitTimers.set(outSlide, setTimeout(() => {
          outSlide.classList.remove('exit-left', 'exit-right');
          exitTimers.delete(outSlide);
        }, 440));

        inSlide.classList.remove('exit-left', 'exit-right', 'just-entered', 'prep-left', 'prep-right', 'active');
        inSlide.classList.add(isNext ? 'prep-right' : 'prep-left');
        requestAnimationFrame(() => {
          requestAnimationFrame(() => {
            inSlide.classList.remove('prep-right', 'prep-left');
            inSlide.classList.add('active', 'just-entered');
          });
        });
        if (settleTimer) clearTimeout(settleTimer);
        settleTimer = setTimeout(() => inSlide.classList.remove('just-entered'), 600);
        syncFloralBackdrop(activeCh, chIdx, target);
        triggerFloralBreeze(isNext, chIdx);
      } else {
        if (stage) stage.classList.add('no-trans');
        if (floralBackdrop) floralBackdrop.classList.add('no-trans');
        slides.forEach((s, i) => {
          if (exitTimers.has(s)) { clearTimeout(exitTimers.get(s)); exitTimers.delete(s); }
          s.classList.remove('exit-left', 'exit-right', 'prep-left', 'prep-right', 'just-entered');
          s.classList.toggle('active', i === target);
        });
        syncFloralBackdrop(activeCh, chIdx, target);
        if (stage) void stage.offsetHeight;
        if (stage) stage.classList.remove('no-trans');
        if (floralBackdrop) floralBackdrop.classList.remove('no-trans');
      }
    } else {
      if (instant && stage) stage.classList.add('no-trans');
      slides.forEach((s, i) => s.classList.toggle('active', i === target));
      syncFloralBackdrop(activeCh, chIdx, target);
      if (instant && stage) { void stage.offsetHeight; stage.classList.remove('no-trans'); }
    }

    curIdx = target;
    initialized = true;

    // Sync topbar, progress, footer, overview highlight, notes & URL hash
    if (pageInd) pageInd.textContent = `${target + 1} / ${total}`;
    if (sgPageNum) sgPageNum.textContent = String(target + 1);
    if (progressFill) progressFill.style.width = `${((target + 1) / total) * 100}%`;
    chPills.forEach((p, i) => p.classList.toggle('active', i === chIdx));
    if (ovGrid) {
      ovGrid.querySelectorAll('.ov-item').forEach((it, i) => it.classList.toggle('cur', i === target));
    }
    if (notesTitle) notesTitle.textContent = `P${String(target + 1).padStart(2, '0')} · ${targetEl.dataset.title || '演讲备注'}`;
    if (notesBody) notesBody.textContent = targetEl.dataset.notes || '本页暂无额外备注。';

    const wantHash = `#${target + 1}`;
    if (location.hash !== wantHash) {
      try { history.replaceState(null, '', wantHash); } catch (_) {}
    }

    // Optional hook for per-slide interactive Canvas redraws (deferred to next paint frame)
    if (typeof window.onSlideEnter === 'function') {
      requestAnimationFrame(() => window.onSlideEnter(target + 1, targetEl));
    }
  }

  function goSlide(n, opts) { go(Number(n) - 1, opts); }

  function toggleTheme(force) {
    const html = document.documentElement;
    const next = force || (html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark');
    html.setAttribute('data-theme', next);
    if (btnTheme) btnTheme.textContent = next === 'dark' ? '浅色 T' : '深色 T';
    if (typeof window.onThemeChange === 'function') window.onThemeChange(next);
  }

  function toggleNotes(force) {
    if (!notesDrawer) return;
    const open = typeof force === 'boolean' ? force : !notesDrawer.classList.contains('open');
    notesDrawer.classList.toggle('open', open);
    if (btnNotes) btnNotes.classList.toggle('on', open);
  }

  function toggleOverview(force) {
    if (!ovModal) return;
    const open = typeof force === 'boolean' ? force : !ovModal.classList.contains('open');
    ovModal.classList.toggle('open', open);
    if (btnGrid) btnGrid.classList.toggle('on', open);
  }

  function openLightbox(src, cap) {
    if (!lightbox || !lbImg) return;
    lbImg.src = src;
    if (lbCap) lbCap.textContent = cap || '';
    lightbox.classList.add('open');
  }

  function closeLightbox() {
    if (lightbox) lightbox.classList.remove('open');
  }

  // Bind controls
  const btnPrev = document.getElementById('btn-prev');
  const btnNext = document.getElementById('btn-next');
  const btnNotesClose = document.getElementById('btn-notes-close');
  const btnGridClose = document.getElementById('btn-grid-close');
  if (btnPrev) btnPrev.addEventListener('click', () => go(curIdx - 1));
  if (btnNext) btnNext.addEventListener('click', () => go(curIdx + 1));
  if (btnTheme) btnTheme.addEventListener('click', () => toggleTheme());
  if (btnNotes) btnNotes.addEventListener('click', () => toggleNotes());
  if (btnNotesClose) btnNotesClose.addEventListener('click', () => toggleNotes(false));
  if (btnGrid) btnGrid.addEventListener('click', () => toggleOverview());
  if (btnGridClose) btnGridClose.addEventListener('click', () => toggleOverview(false));
  if (lightbox) lightbox.addEventListener('click', closeLightbox);
  chPills.forEach(p => p.addEventListener('click', () => goSlide(Number(p.dataset.goto || 1))));

  document.querySelectorAll('.chart-frame img').forEach(im => {
    im.parentElement.addEventListener('click', () => openLightbox(im.src, im.alt || ''));
  });

  document.addEventListener('keydown', (e) => {
    if (e.target && /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    if (e.key === 'Escape') { closeLightbox(); toggleOverview(false); toggleNotes(false); return; }
    if (e.key === 'ArrowRight' || e.key === 'PageDown' || e.key === ' ') { e.preventDefault(); go(curIdx + 1); }
    else if (e.key === 'ArrowLeft' || e.key === 'PageUp') { e.preventDefault(); go(curIdx - 1); }
    else if (e.key === 'Home') { go(0); }
    else if (e.key === 'End') { go(total - 1); }
    else if (e.key === 't' || e.key === 'T') { toggleTheme(); }
    else if (e.key === 'g' || e.key === 'G') { toggleOverview(); }
    else if (e.key === 'n' || e.key === 'N') { toggleNotes(); }
    else if (e.key === 'f' || e.key === 'F') {
      if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
      else document.exitFullscreen?.().catch(() => {});
    }
  });

  function syncFromHash(instant) {
    const m = location.hash.match(/^#(\d+)$/);
    const n = m ? Number(m[1]) : 1;
    goSlide(n, { instant });
  }
  window.addEventListener('hashchange', () => syncFromHash(true));

  window.go = go;
  window.goSlide = goSlide;
  window.toggleTheme = toggleTheme;
  window.openLightbox = openLightbox;

  syncFromHash(true);
})();
</script>
```
