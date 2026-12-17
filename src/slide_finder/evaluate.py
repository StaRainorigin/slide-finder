import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import binomtest

from .augmentations import classroom
from .ocr_engine import open_rgb
from .pdf_index import add_paths
from .retriever import HYBRID_VISUAL, MODES, VISUAL_MODES, Retriever


COMPARISONS = (("exp02_plain", "exp03_classroom"), ("dinov2_direct", "dinov2_classroom"),
               ("ocr_only", "hybrid_rrf"), ("dinov2_classroom", "hybrid_rrf"))


def paired_change(before, after):
    recovered = sum(not old and new for old, new in zip(before, after))
    regressed = sum(old and not new for old, new in zip(before, after))
    discordant = recovered + regressed
    p_value = binomtest(recovered, discordant, 0.5).pvalue if discordant else 1.0
    return dict(recovered=recovered, regressed=regressed, p_value=p_value)


def manifest_cases(manifest, slides, split=None):
    exact = {(unicodedata.normalize("NFC", slide["pdf_relpath"]), slide["page_num"]): slide
             for slide in slides}
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            file_name = unicodedata.normalize("NFC", row["pdf_file"].strip())
            number = int(row["page_num"])
            if split is not None and row["split"] != split:
                continue
            truth = exact.get((file_name, number))
            if truth is None and "/" not in file_name:
                candidates = [slide for (name, page), slide in exact.items()
                              if Path(name).name == file_name and page == number]
                if len(candidates) == 1:
                    truth = candidates[0]
            if truth is None:
                raise ValueError(f"标注引用了不存在或不唯一的 PDF 页：{file_name} 第 {number} 页")
            if row["split"] != truth["split"]:
                raise ValueError(f"标注 split 与底库不一致：{file_name} 第 {number} 页")
            photo = Path(row["photo_path"])
            if not photo.is_absolute() and not photo.exists():
                photo = manifest.parent / photo
            yield str(photo), open_rgb(photo), truth


def synthetic_cases(retriever, split, count, seed):
    candidates = [slide for slide in retriever.slides if slide["split"] == split]
    if not candidates:
        raise ValueError(f"底库没有 {split} 数据")
    chosen = np.random.default_rng(seed).choice(len(candidates), min(count, len(candidates)), replace=False)
    for index in chosen:
        truth = candidates[index]
        image = open_rgb(retriever.root / truth["image_path"])
        query = classroom(image, np.random.default_rng([seed, int(index)]), difficulty=1.30)
        yield f"synthetic-{truth['slide_id']}", query, truth


def collage(path, query, truth, results):
    width, height = 540, 350
    image = Image.new("RGB", (width * 3, height * (len(MODES) + 1)), "#ecf1f6")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=23)

    def tile(picture, caption, col, row, color):
        x, y = col * width, row * height
        draw.rounded_rectangle((x + 10, y + 10, x + width - 10, y + height - 10),
                               radius=14, fill="#ffffff")
        picture.thumbnail((width - 38, height - 64), Image.Resampling.LANCZOS)
        image.paste(picture, (x + (width - picture.width) // 2, y + 18 + (height - 64 - picture.height) // 2))
        draw.text((x + 22, y + height - 38), caption, fill=color, font=font)

    tile(query.copy(), "Query", 0, 0, "#1a365d")
    tile(open_rgb(truth["image_path"]), f"Ground truth | PDF p. {truth['page_num']}", 1, 0, "#176647")
    for row, mode in enumerate(MODES, 1):
        for col, result in enumerate(results[mode]):
            hit = result["slide_id"] == truth["slide_id"]
            label = f"{mode} | #{col + 1} | PDF p. {result['page_num']}"
            tile(open_rgb(result["image_path"]), label, col, row, "#176647" if hit else "#842e36")
    image.save(path)


def evaluate(retriever, cases, title, settings, destination, max_cases=4):
    start = perf_counter()
    destination.mkdir(parents=True, exist_ok=True)
    hit = {mode: {k: [] for k in (1, 3)} for mode in MODES}
    examples = {}
    records = []
    for name, query, truth in cases:
        results, ocr = retriever.search_many(query, top_k=3)
        for mode in MODES:
            for k in (1, 3):
                hit[mode][k].append(any(r["slide_id"] == truth["slide_id"] for r in results[mode][:k]))
        pattern = tuple(hit[mode][1][-1] for mode in MODES)
        if pattern not in examples:
            examples[pattern] = (query, dict(truth, image_path=retriever.root / truth["image_path"]), results)
        records.append(dict(query=name, split=truth["split"], truth=truth["slide_id"],
                            ocr_seconds=ocr.seconds, hybrid_score=results["hybrid_rrf"][0]["score_label"],
                            **{mode: [row["slide_id"] for row in results[mode]] for mode in MODES}))
        if len(records) % 16 == 0:
            print(f"已评测 {len(records)} 张查询图", flush=True)

    total = len(records)
    if not total:
        raise ValueError("评测没有输入样本")
    lines = [f"# SlideFinder · {title}", "", settings, "",
             f"融合视觉支路为 `{retriever.hybrid_visual}`。", "",
             f"检索候选库共 {len(retriever.slides)} 页。查询共 {total} 张。",
             "", "| 模式 | Top-1 | Top-3 |", "| --- | ---: | ---: |"]
    metrics, paired = {}, []
    for mode in MODES:
        metrics[mode] = {f"top{k}": sum(hit[mode][k]) for k in (1, 3)}
        cells = [f"{sum(hit[mode][k])}/{total} ({sum(hit[mode][k]) / total:.2%})" for k in (1, 3)]
        lines.append(f"| {mode} | {' | '.join(cells)} |")
    lines.extend(["", "## 配对比较", "", "| 变化 | 指标 | 错转对 | 对转错 | McNemar 精确双侧 p |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for before, after in COMPARISONS:
        for k in (1, 3):
            result = paired_change(hit[before][k], hit[after][k])
            paired.append(dict(before=before, after=after, k=k, **result))
            lines.append(f"| {before} → {after} | Top-{k} | {result['recovered']} | "
                         f"{result['regressed']} | {result['p_value']:.6g} |")
    fallbacks = sum(record["hybrid_score"] == "余弦相似度" for record in records)
    lines.extend(["", f"OCR 无索引命中时，融合检索使用视觉排名，共 {fallbacks}/{total} 张。",
                  "", "## 案例拼图", ""])
    patterns = sorted(examples, key=lambda pattern: (not (pattern[-1] and not pattern[2]),
                                                       not (pattern[2] and not pattern[1]),
                                                       not all(pattern), pattern))
    for number, pattern in enumerate(patterns[:max_cases], 1):
        name = f"case_{number:02d}.png"
        collage(destination / name, *examples[pattern])
        lines.append(f"- [案例 {number}]({name})")
    seconds = round(perf_counter() - start, 2)
    lines.extend(["", f"评测耗时 {seconds} 秒。"])
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (destination / "results.json").write_text(json.dumps(
        dict(title=title, settings=settings, total=total, metrics=metrics, paired=paired,
             hybrid_visual=retriever.hybrid_visual,
             fallbacks=fallbacks, seconds=seconds, records=records),
        ensure_ascii=False, indent=2,
    ), encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description="评测七种检索模式")
    add_paths(parser)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--synthetic-val", action="store_true")
    source.add_argument("--synthetic-split", choices=("val", "test"))
    parser.add_argument("--split", choices=("val", "test"))
    parser.add_argument("--count", type=int, default=96)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--hybrid-visual", choices=VISUAL_MODES, default=HYBRID_VISUAL)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count 至少为 1")
    if args.synthetic_split and args.split:
        parser.error("使用 --synthetic-split 时无需再传 --split")
    retriever = Retriever(args.out_dir, hybrid_visual=args.hybrid_visual)
    destination = retriever.root / "eval_v2"
    if args.synthetic_val or args.synthetic_split:
        split = args.synthetic_split or args.split or "val"
        seed = args.seed if args.seed is not None else {"val": 314159, "test": 271828}[split]
        cases = synthetic_cases(retriever, split, args.count, seed)
        title = f"合成 {split} 评测"
        settings = f"查询来自 {split} 课程，种子 {seed}，模拟透视、投影偏色、模糊与环境边。"
        destination /= split
    else:
        cases = manifest_cases(args.manifest, retriever.slides, args.split)
        title = "真实课堂实拍评测"
        settings = f"标注表 {args.manifest.name}。"
        destination /= f"{args.manifest.stem}-{args.split or 'all'}"
    evaluate(retriever, cases, title, settings, destination)


if __name__ == "__main__":
    main()
