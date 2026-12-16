# SlideFinder

基于对比学习、场景感知数据增强与多模态融合（视觉 + OCR）的课堂课件图像检索系统（深度学习期末工程应用项目）。

## 目录结构

```text
slide-finder/
├── data/
│   ├── pdfs/                # 原始 PDF 课件放这里（支持平铺或按课程建子文件夹，已加入 .gitignore）
│   ├── photos/
│   │   ├── val/             # 验证集课堂实拍照片（10～15 张）
│   │   └── test/            # 测试集课堂实拍照片（30～50 张）
│   └── manifest.example.csv # 实拍标注表模板（复制为 data/manifest.csv 使用）
├── notebooks/               # 参考 Notebook（如队友已有原型）
├── src/                     # 核心工程代码（PDF 索引 / 视觉训练 / 融合检索 / 评测 / Web Demo）
└── outputs/                 # 渲染缓存、向量索引、模型权重、评测报表与案例图（已加入 .gitignore）
```

## 快速开始（数据准备）

1. 将课程 PDF 课件直接放入 `data/pdfs/`（建议 5～10 份，尽量覆盖不同课程/版式）。
2. 将课堂实拍照片按用途放入 `data/photos/val/` 或 `data/photos/test/`。
3. 复制 `data/manifest.example.csv` 为 `data/manifest.csv`，按「相对照片路径、PDF 文件名（含相对子路径）、1-based 物理页码」填写标注。
