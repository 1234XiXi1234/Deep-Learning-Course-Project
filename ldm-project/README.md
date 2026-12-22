

## 一、数据下载（Releases）

打开本仓库的 **Releases** 页面，按需下载以下资产：

| Release 资产         | 约大小     | 内容                                                               |
| ------------------ | ------- | ---------------------------------------------------------------- |
| `ldm-project.zip`  | 3.43 GB | **代码包）**：`ldm-project/` 代码 +  划分文件与元信息                           |
| `celebahq_128.zip` | 0.82 GB | 仅 30,000 张 128×128 PNG（压缩包顶层即 `celebahq_128/`），适合已克隆仓库、只需图片数据的情况 |


也可以直接用浏览器在 Releases 页面点击资产下载。

> 只做 128×128 训练时，`celebahq_128.zip` 就足够；`raw_celebahq`（1024×1024 原始数据）只在想重新生成其他分辨率、或重新运行下载脚本时才需要。


## 二、下载后如何放置

### 方式 A（推荐）：直接使用完整包

把 `ldm-project.zip` 解压到仓库根目录后，目录结构如下：

```text
diffusion/                          # 仓库根目录
└── ldm-project/
    ├── dataset.py                  # 统一数据加载器
    ├── prepare_data.py             # 数据下载/预处理/划分脚本
    └── data/
        ├── celebahq_128/           # 30,000 张 128×128 RGB PNG
        │   ├── imgHQ00000.png
        │   ├── imgHQ00001.png
        │   └── ...
        ├── raw_celebahq/data/      # 原始 1024×1024 parquet（6 个分片，约 2.76 GB）
        ├── filenames.txt           # 全部 30,000 个文件名（按编号顺序）
        ├── train_split.txt         # 训练集 27,000 个文件名
        ├── val_split.txt           # 验证集 3,000 个文件名
        ├── data_meta.json          # 数据来源、预处理、划分哈希等元信息
        └── preview_grid.png        # 64 张验证集样本预览图
```

### 方式 B：仓库代码 + 单独图片包

1. 克隆/下载本仓库；
2. 下载 `celebahq_128.zip`，解压到 `ldm-project/data/` 目录，使图片位于：

```text
ldm-project/data/celebahq_128/imgHQ00000.png ... imgHQ29999.png
```

仓库中已有的 `train_split.txt`、`val_split.txt`、`data_meta.json` 等文件与图片同级即可。`raw_celebahq/` 可选，不下载不影响 128×128 训练。

---

## 三、`ldm-project/` 内文件说明

| 文件                                  | 作用                                                                                                                    |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `ldm-project/dataset.py`            | 全组统一数据加载器。提供 `CelebAHQ128` 数据集类与 `build_dataloader()`，严格把像素归一化到 **[-1, 1]**，输出 `torch.float32`、形状 `[3, 128, 128]`。    |
| `ldm-project/prepare_data.py`       | 可复现的数据准备脚本：从 Hugging Face 下载原始 parquet（支持断点续传）、中心裁剪并缩放到 128×128、按固定种子划分 27k/3k、校验并写出 `data_meta.json`。已有数据包时**无需运行**。 |
| `ldm-project/data/train_split.txt`  | 固定的训练集划分，共 **27,000** 行，每行一个图片文件名。                                                                                    |
| `ldm-project/data/val_split.txt`    | 固定的验证集划分，共 **3,000** 行，与训练集零重叠。                                                                                       |
| `ldm-project/data/filenames.txt`    | 全部 **30,000** 个文件名（`imgHQ00000.png` ~ `imgHQ29999.png`）。                                                              |
| `ldm-project/data/data_meta.json`   | 元信息：图像数量/尺寸/格式、来源、预处理、划分数量与 SHA256、许可等。                                                                               |
| `ldm-project/data/preview_grid.png` | 8×8 样本预览图，可快速确认数据是否正常。                                                                                                |

> 仓库（Git）中**不包含** `data/celebahq_128/` 与 `data/raw_celebahq/` 两个大目录，它们只存在于 Release 压缩包中；解压后才会出现。

---

## 四、数据规格（全组统一约定）

- **数据来源**：Hugging Face [`bitmind/celeb-a-hq`](https://huggingface.co/datasets/bitmind/celeb-a-hq)（30,000 张 1024×1024，CelebA-HQ 全量镜像）；上游为 [`tkarras/progressive_growing_of_gans`](https://github.com/tkarras/progressive_growing_of_gans) 发布的 CelebA-HQ。
- **图像数量**：30,000 张。
- **分辨率 / 格式**：128×128 RGB PNG，命名 `imgHQ00000.png` ~ `imgHQ29999.png`。
- **预处理**：RGB → 中心裁剪为正方形 → LANCZOS 缩放到 128×128。
- **划分**：训练集 27,000 / 验证集 3,000，随机种子 `seed=42`。**为保证全组结果可比，请直接使用 `train_split.txt` / `val_split.txt`，不要自行重新划分。**
- **像素归一化**：`dataset.py` 输出严格位于 **[-1, 1]**，公式为 `x = uint8 / 127.5 - 1.0`（0→-1，255→+1）。**不要再使用 [0, 1] 或不额外归一化。**
- **许可**：CelebA-HQ 为 **CC BY-NC 4.0**，仅限非商业学术用途；引用请注明 Karras et al., *Progressive Growing of GANs for Improved Quality, Stability, and Variation* (ICLR 2018)。

划分文件校验值（与 `data_meta.json` 一致）：

| 文件 | 行数 | SHA256 |
|---|---|---|
| `train_split.txt` | 27,000 | `a08eef08530015ef72d7e7703734d12c4d2aaa8cc41004e35de2bcfabb55d5d8` |
| `val_split.txt` | 3,000 | `b22286ef0516ee7f62c1bcf2038ddc23fe285f46ecbb8110f09f97884bf3647a` |

![样本预览](ldm-project/data/preview_grid.png)


