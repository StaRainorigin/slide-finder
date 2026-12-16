# SlideFinder

上传课堂照片，检索原始课件和 PDF 物理页码。系统使用冻结的 ImageNet ResNet-18、PP-OCRv4 和 BM25，可单独查看各路排名或用 RRF 融合。

## 目录结构

```text
slide-finder/
├── data/
│   ├── pdfs/                # 按课程建一级子目录，课程名与 configs/split.json 一致
│   ├── photos/
│   │   ├── val/             # 验证集课堂实拍照片（10～15 张）
│   │   └── test/            # 测试集课堂实拍照片（30～50 张）
│   └── manifest.example.csv # 实拍标注表模板（复制为 data/manifest.csv 使用）
├── notebooks/               # 参考 Notebook（如队友已有原型）
├── src/                     # 核心工程代码（PDF 索引 / 视觉训练 / 融合检索 / 评测 / Web Demo）
└── outputs/                 # 渲染缓存、向量索引、模型权重、评测报表与案例图（已加入 .gitignore）
```

## 安装与运行

在仓库根目录运行以下命令。已有 `outputs/index` 和 `outputs/visual` 时，安装后可直接启动 Demo。

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
python -m slide_finder.pdf_index
python -m slide_finder.train_visual
python -m slide_finder.evaluate --synthetic-val
python -m slide_finder.app --port 7860
```

打开 `http://127.0.0.1:7860`，上传照片后可点选投影屏幕的四角。页面会显示 16:9 校正预览。检索结果展示排名、课程名、文件名、物理页码和对应的原始得分。对比页一次返回五个模式的前三名。

所有 CLI 接受 `--pdf-dir` 和 `--out-dir`。建库需要读取 PDF，其余命令读取已写入输出目录的索引、渲染页和缓存。首次训练会下载 ImageNet 预训练权重，训练与 Demo 自动择用 MPS、CUDA 或 CPU。Demo 直接读取本地保存的权重。

```sh
python -m slide_finder.retriever path/to/photo.jpg --mode hybrid_rrf --top-k 3
python -m slide_finder.evaluate --synthetic-val --split test --count 96
python -m slide_finder.evaluate --manifest data/manifest.csv
pytest
```

真实照片标注可复制 `data/manifest.example.csv`。填写照片路径、PDF 在底库中的相对路径、从 1 开始的物理页码、课程所属 split 和备注。检索报告写到 `outputs/eval/report.md`，同目录包含逐张结果 JSON 和高清案例拼图。

## 三组视觉实验

- `exp01_direct` 使用预训练 ResNet-18 的 2×3 空间池化特征。
- `exp02_plain` 使用轻微亮度、对比度和缩放裁剪训练残差投影头。
- `exp03_classroom` 在相同增强基础上加入透视、墙面边缘、投影偏色、反光、模糊和噪声。

两个训练组共用训练页、投影头初始权重、种子、batch 顺序和训练步数。训练日志在 `outputs/visual/training.json`，每个 epoch 的合成验证 Top-1/Top-3 曲线在同目录的 `val_curves.png`。全部课程页面均进入检索候选库。加 `--global-pool` 可在 `outputs/visual_global` 生成全局池化对照。合成离线评测使用独立种子及更强的退化参数，报告注明数据来源。
