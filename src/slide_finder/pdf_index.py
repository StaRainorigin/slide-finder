import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter
import unicodedata

import numpy as np
import pymupdf as fitz


TOKEN_PATTERN = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+")


def add_paths(parser):
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/pdfs"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))


def tokenize(text):
    tokens = []
    for segment in TOKEN_PATTERN.findall(unicodedata.normalize("NFKC", text).lower()):
        if segment[0].isascii():
            tokens.append(segment)
        else:
            tokens.extend(segment)
            tokens.extend(segment[i:i + 2] for i in range(len(segment) - 1))
    return tokens


def load_slides(out_dir):
    path = Path(out_dir) / "index" / "slides.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class BM25:
    def __init__(self, lengths, postings):
        self.lengths = np.asarray(lengths, dtype=np.float64)
        self.postings = postings
        self.normalizer = 1.2 * (0.25 + 0.75 * self.lengths / max(self.lengths.mean(), 1))

    def score(self, tokens):
        scores = np.zeros(len(self.lengths))
        matches = defaultdict(list)
        for token in dict.fromkeys(tokens):
            if token not in self.postings:
                continue
            indices, counts = np.asarray(self.postings[token]).T
            idf = np.log1p((len(scores) - len(indices) + 0.5) / (len(indices) + 0.5))
            scores[indices] += idf * counts * 2.2 / (counts + self.normalizer[indices])
            for index in indices:
                matches[index].append(token)
        return scores, matches

    @classmethod
    def load(cls, out_dir):
        path = Path(out_dir) / "index" / "bm25.json"
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def build_index(pdf_dir, out_dir, split_path, long_edge=640):
    start = perf_counter()
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    courses = {course: split for split, names in splits.items() for course in names}
    if len(courses) != sum(map(len, splits.values())):
        raise ValueError("同一门课程出现在多个 split 中")
    sources = sorted(p for p in pdf_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
    if not sources:
        raise ValueError(f"找不到 PDF 文件：{pdf_dir}")
    for path in sources:
        course = unicodedata.normalize("NFC", path.relative_to(pdf_dir).parts[0])
        if course not in courses:
            raise ValueError(f"课程未配置 split：{course}（{path}）")

    index_dir = out_dir / "index"
    (index_dir / "pages").mkdir(parents=True, exist_ok=True)
    slides, lengths = [], []
    postings = defaultdict(list)
    for source in sources:
        relpath = source.relative_to(pdf_dir).as_posix()
        course = unicodedata.normalize("NFC", Path(relpath).parts[0])
        pdf_id = hashlib.sha256(relpath.encode()).hexdigest()[:20]
        page_terms, margin_terms = [], Counter()
        with fitz.open(source) as pdf:
            for number, page in enumerate(pdf, 1):
                slide_id = f"{pdf_id}-{number:04d}"
                image_path = f"index/pages/{slide_id}.jpg"
                scale = long_edge / max(page.rect.width, page.rect.height)
                pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csRGB)
                pixmap.save(out_dir / image_path, jpg_quality=88)
                text = page.get_text(sort=True)
                page_terms.append(Counter(tokenize(text)))
                margin = page.rect.height * 0.09
                margin_text = " ".join(word[4] for word in page.get_text("words")
                                       if word[3] <= margin or word[1] >= page.rect.height - margin)
                margin_terms.update(set(tokenize(margin_text)))
                slides.append(dict(slide_id=slide_id, course=course, pdf_relpath=relpath,
                                   page_num=number, split=courses[course], image_path=image_path, text=text))
        repeated = {term for term, count in margin_terms.items()
                    if count > 0.6 * len(page_terms) and len(page_terms) > 1}
        for terms in page_terms:
            for term in repeated:
                terms.pop(term, None)
            for term, count in terms.items():
                postings[term].append([len(lengths), count])
            lengths.append(terms.total())

    if not slides:
        raise ValueError(f"PDF 文件没有可索引的页面：{pdf_dir}")
    with (index_dir / "slides.jsonl").open("w", encoding="utf-8") as file:
        for slide in slides:
            file.write(json.dumps(slide, ensure_ascii=False) + "\n")
    (index_dir / "bm25.json").write_text(
        json.dumps(dict(lengths=lengths, postings=postings), separators=(",", ":")),
        encoding="utf-8",
    )
    summary = dict(pdfs=len(sources), pages=len(slides), splits=Counter(s["split"] for s in slides),
                   seconds=round(perf_counter() - start, 2))
    (index_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description="渲染 PDF 并构建 BM25 索引")
    add_paths(parser)
    parser.add_argument("--split-config", type=Path,
                        default=Path("configs/split.json"))
    parser.add_argument("--long-edge", type=int, default=640)
    args = parser.parse_args()
    print(json.dumps(build_index(args.pdf_dir, args.out_dir, args.split_config, args.long_edge)))


if __name__ == "__main__":
    main()
