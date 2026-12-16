import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .ocr_engine import open_rgb, recognize
from .pdf_index import BM25, add_paths, load_slides
from .perspective import rectify
from .visual_model import VISUAL_MODES, FrozenResNet, ResidualProjectionHead, image_tensor, select_device


MODES = (*VISUAL_MODES, "ocr_only", "hybrid_rrf")


def ranks(scores):
    order = np.argsort(-scores, kind="stable")
    result = np.empty_like(order)
    result[order] = np.arange(1, len(order) + 1)
    return result


def reciprocal_rank_fusion(visual_rank, ocr_rank, k=60):
    return 1 / (k + visual_rank) + 1 / (k + ocr_rank)


class Retriever:
    def __init__(self, out_dir="outputs"):
        self.root = Path(out_dir).resolve()
        self.slides = load_slides(self.root)
        self.bm25 = BM25.load(self.root)
        visual = self.root / "visual"
        report = json.loads((visual / "training.json").read_text(encoding="utf-8"))
        if report["gallery_slide_ids"] != [slide["slide_id"] for slide in self.slides]:
            raise ValueError("视觉缓存与 PDF 索引的页面顺序不一致，请重新训练并生成缓存")
        self.device = select_device()
        checkpoint = torch.load(visual / "backbone.pt", map_location="cpu", weights_only=True)
        self.encoder = FrozenResNet(pretrained=False, global_pool=checkpoint["global_pool"])
        self.encoder.load_state_dict(checkpoint["state"])
        self.encoder.to(self.device).eval()
        self.heads = {}
        for mode in VISUAL_MODES[1:]:
            head = ResidualProjectionHead(self.encoder.feature_dim)
            head.load_state_dict(torch.load(visual / f"{mode}.pt", map_location="cpu", weights_only=True))
            self.heads[mode] = head.to(self.device).eval()
        self.gallery = {mode: np.load(visual / f"{mode}.npy") for mode in VISUAL_MODES}
        if any(data.shape != (len(self.slides), self.encoder.feature_dim) for data in self.gallery.values()):
            raise ValueError("视觉缓存维度与索引不一致")

    def search(self, image, mode, top_k=5, quad_points=None):
        return self.search_many(image, (mode,), top_k, quad_points)[0][mode]

    @torch.inference_mode()
    def search_many(self, image, modes=MODES, top_k=5, quad_points=None):
        if top_k < 1 or not set(modes) <= set(MODES):
            raise ValueError("检索模式无效，或 Top-K 小于 1")
        image = open_rgb(image)
        if quad_points is not None:
            image = rectify(image, quad_points)
        visual_modes = set(modes).intersection(VISUAL_MODES)
        if "hybrid_rrf" in modes:
            visual_modes.add("exp03_classroom")
        ocr = None
        ocr_scores, ocr_rank, matches = None, None, {}
        effective_terms = set()
        if "ocr_only" in modes or "hybrid_rrf" in modes:
            ocr = recognize(image)
            ocr_scores, matches = self.bm25.score(ocr.tokens)
            ocr_rank = ranks(ocr_scores)
            effective_terms = set(ocr.tokens).intersection(self.bm25.postings)
        visual_scores, visual_ranks = {}, {}
        if visual_modes:
            raw = self.encoder(image_tensor(image).unsqueeze(0).to(self.device))
            for mode in visual_modes:
                head = self.heads.get(mode)
                embedding = head(raw) if head is not None else F.normalize(raw, dim=1)
                visual_scores[mode] = self.gallery[mode] @ embedding[0].cpu().numpy()
                visual_ranks[mode] = ranks(visual_scores[mode])

        results = {}
        for mode in modes:
            vis_rank, text_rank = None, None
            if mode == "ocr_only":
                scores, label = ocr_scores, "BM25 得分"
                text_rank = ocr_rank
            elif mode == "hybrid_rrf":
                vis_rank = visual_ranks["exp03_classroom"]
                text_rank = ocr_rank if effective_terms else None
                if len(effective_terms) >= 2:
                    scores = reciprocal_rank_fusion(vis_rank, ocr_rank)
                    label = "RRF 融合分"
                else:
                    scores, label = visual_scores["exp03_classroom"], "余弦相似度"
            else:
                scores, label = visual_scores[mode], "余弦相似度"
                vis_rank = visual_ranks[mode]
            order = np.argsort(-scores, kind="stable")[:top_k]
            results[mode] = [
                self._result(index, rank, scores, label, vis_rank, text_rank,
                             matches if text_rank is not None else {})
                for rank, index in enumerate(order, 1)
            ]
        return results, ocr

    def _result(self, index, rank, scores, label, vis_rank, text_rank, matches):
        slide = self.slides[index]
        fields = ("slide_id", "course", "pdf_relpath", "page_num", "split")
        return dict(
            **{field: slide[field] for field in fields},
            rank=rank, image_path=str(self.root / slide["image_path"]),
            score=float(scores[index]), score_label=label,
            visual_rank=int(vis_rank[index]) if vis_rank is not None else None,
            ocr_rank=int(text_rank[index]) if text_rank is not None else None,
            matched_tokens=matches.get(index, []),
        )


def main():
    parser = argparse.ArgumentParser(description="在课件底库检索单张照片")
    add_paths(parser)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--mode", choices=MODES, default="hybrid_rrf")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--quad", type=float, nargs=8, metavar="COORD")
    args = parser.parse_args()
    points = list(zip(args.quad[::2], args.quad[1::2])) if args.quad else None
    results, ocr = Retriever(args.out_dir).search_many(args.photo, (args.mode,), args.top_k, points)
    print(json.dumps(dict(ocr_text=ocr.text if ocr else None, ocr_seconds=ocr.seconds if ocr else None,
                          results=results[args.mode]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
