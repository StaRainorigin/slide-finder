import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .ocr_engine import open_rgb, recognize
from .pdf_index import BM25, add_paths, load_slides
from .perspective import rectify
from .visual_model import (DINO_MODES, RESNET_MODES, VISUAL_MODES, FrozenDINOv2, FrozenResNet,
                           ResidualProjectionHead, image_tensor, select_device)


MODES = (*VISUAL_MODES, "ocr_only", "hybrid_rrf")
HYBRID_VISUAL = "dinov2_classroom"


def ranks(scores):
    order = np.argsort(-scores, kind="stable")
    result = np.empty_like(order)
    result[order] = np.arange(1, len(order) + 1)
    return result


def ocr_weight(matched_terms, best_score, second_score):
    if best_score <= 0:
        return 0.0
    # Saturate once the leader has several matches, enough BM25 evidence, and a clear lead.
    support = min(matched_terms / 3, 1) * min(best_score / 12, 1)
    margin = min((best_score - second_score) / best_score / 0.25, 1)
    return support * (0.68 + 0.29 * margin)


def reciprocal_rank_fusion(visual_rank, ocr_rank, weight, k=4):
    return (1 - weight) / (k + visual_rank) + weight / (k + ocr_rank)


class Retriever:
    def __init__(self, out_dir="outputs", *, hybrid_visual=HYBRID_VISUAL):
        if hybrid_visual not in VISUAL_MODES:
            raise ValueError(f"无效的融合视觉模式：{hybrid_visual}")
        self.hybrid_visual = hybrid_visual
        self.root = Path(out_dir).resolve()
        self.slides = load_slides(self.root)
        self.bm25 = BM25.load(self.root)
        self.device = select_device()
        self.encoders, self.heads, self.gallery = {}, {}, {}
        slide_ids = [slide["slide_id"] for slide in self.slides]
        for backbone, encoder_class, modes in (("resnet18", FrozenResNet, RESNET_MODES),
                                                ("dinov2", FrozenDINOv2, DINO_MODES)):
            visual = self.root / "visual_v2" / backbone
            report = json.loads((visual / "training.json").read_text(encoding="utf-8"))
            if report["gallery_slide_ids"] != slide_ids:
                raise ValueError(f"{backbone} 缓存与 PDF 索引的页面顺序不一致，请重新生成缓存")
            encoder = encoder_class(pretrained=False)
            encoder.load_state_dict(torch.load(visual / "backbone.pt", map_location="cpu", weights_only=True))
            self.encoders[modes] = encoder.to(self.device).eval()
            for mode in modes:
                data = np.load(visual / f"{mode}.npy")
                if data.shape != (len(slide_ids), encoder.feature_dim):
                    raise ValueError(f"{mode} 缓存维度与索引不一致")
                self.gallery[mode] = data
            for mode in modes[1:]:
                head = ResidualProjectionHead(encoder.feature_dim)
                head.load_state_dict(torch.load(visual / f"{mode}.pt", map_location="cpu", weights_only=True))
                self.heads[mode] = head.to(self.device).eval()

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
            visual_modes.add(self.hybrid_visual)
        ocr = None
        ocr_scores, ocr_rank, matches = None, None, {}
        if "ocr_only" in modes or "hybrid_rrf" in modes:
            ocr = recognize(image)
            ocr_scores, matches = self.bm25.score(ocr.tokens)
            ocr_rank = ranks(ocr_scores)
        visual_scores, visual_ranks = {}, {}
        for group, encoder in self.encoders.items():
            requested = visual_modes.intersection(group)
            if not requested:
                continue
            raw = encoder(image_tensor(image, encoder.image_size).unsqueeze(0).to(self.device))
            for mode in requested:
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
                vis_rank = visual_ranks[self.hybrid_visual]
                best = int(ocr_scores.argmax())
                sorted_scores = np.sort(ocr_scores)[::-1]
                weight = ocr_weight(len(matches.get(best, [])), sorted_scores[0],
                                    sorted_scores[1] if len(sorted_scores) > 1 else 0)
                if weight > 0:
                    text_rank = ocr_rank
                    # Equal BM25 scores share a rank. Pages without matches get no OCR credit.
                    fusion_rank = np.where(ocr_scores > 0,
                                           np.searchsorted(-sorted_scores, -ocr_scores) + 1, np.inf)
                    scores = reciprocal_rank_fusion(vis_rank, fusion_rank, weight)
                    label = "自适应 RRF 融合分"
                else:
                    scores, label = visual_scores[self.hybrid_visual], "余弦相似度"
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
    parser.add_argument("--hybrid-visual", choices=VISUAL_MODES, default=HYBRID_VISUAL)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--quad", type=float, nargs=8, metavar="COORD")
    args = parser.parse_args()
    points = list(zip(args.quad[::2], args.quad[1::2])) if args.quad else None
    results, ocr = Retriever(args.out_dir, hybrid_visual=args.hybrid_visual).search_many(
        args.photo, (args.mode,), args.top_k, points)
    print(json.dumps(dict(ocr_text=ocr.text if ocr else None, ocr_seconds=ocr.seconds if ocr else None,
                          results=results[args.mode]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
