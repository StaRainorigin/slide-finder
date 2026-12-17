import json

import numpy as np
from PIL import Image
import pymupdf as fitz
import pytest
import torch
from torch.nn import functional as F

from slide_finder import retriever as retrieval
from slide_finder.evaluate import paired_change
from slide_finder.ocr_engine import OCRResult
from slide_finder.pdf_index import BM25, build_index, load_slides, tokenize
from slide_finder.perspective import rectify
from slide_finder.retriever import MODES, Retriever, ocr_weight, ranks, reciprocal_rank_fusion
from slide_finder.visual_model import (DINO_MODES, RESNET_MODES, FrozenDINOv2, FrozenResNet, ResidualProjectionHead,
                                       contrastive_loss, image_tensor)


@pytest.fixture(scope="module", autouse=True)
def torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def indexed(tmp_path):
    pdf_dir, out_dir = tmp_path / "pdfs", tmp_path / "outputs"
    folder = pdf_dir / "数值分析I"
    folder.mkdir(parents=True)
    with fitz.open() as document:
        for word in ("eigenvector", "interpolation", "factorization"):
            page = document.new_page(width=400, height=225)
            page.insert_text((20, 13), "CourseTemplate")
            page.insert_text((24, 130), word, fontsize=25)
        document.save(folder / "chapter.pdf")
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"train": ["数值分析I"], "val": [], "test": []}), encoding="utf-8")
    stats = build_index(pdf_dir, out_dir, split_path)
    return pdf_dir, out_dir, stats


def test_physical_page_numbers_and_bm25(indexed):
    pdf_dir, out_dir, stats = indexed
    slides = load_slides(out_dir)
    assert stats["pages"] == 3
    assert [slide["page_num"] for slide in slides] == [1, 2, 3]
    with fitz.open(pdf_dir / slides[1]["pdf_relpath"]) as document:
        assert slides[1]["text"] == document[slides[1]["page_num"] - 1].get_text(sort=True)
    index = BM25.load(out_dir)
    assert "coursetemplate" not in index.postings
    scores, matches = index.score(tokenize("Interpolation"))
    assert scores.argmax() == 1
    assert matches[1] == ["interpolation"]
    assert tokenize("矩阵 A12") == ["矩", "阵", "矩阵", "a12"]


def test_backbone_and_batchnorm_remain_frozen():
    torch.manual_seed(19)
    model = FrozenResNet(pretrained=False)
    head = ResidualProjectionHead()
    optimizer = torch.optim.SGD(head.parameters(), lr=0.1)
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    head_before = head.project[-1].weight.detach().clone()
    model.train()
    assert model.training and not model.backbone.training
    assert all(not module.training for module in model.backbone.modules())
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    clean = model(torch.rand(4, 3, 96, 128))
    degraded = model(torch.rand(4, 3, 96, 128))
    assert clean.shape == (4, 3072)
    contrastive_loss(head(clean), head(degraded), ["a", "b", "c", "d"]).backward()
    optimizer.step()
    assert not torch.equal(head_before, head.project[-1].weight)
    assert all(torch.equal(before[name], tensor) for name, tensor in model.state_dict().items())


def test_contrastive_one_pair_per_slide():
    features = F.normalize(torch.eye(3), dim=1)
    expected = np.log1p(2 * np.exp(-1 / 0.07))
    assert contrastive_loss(features, features, ["a", "b", "c"]).item() == pytest.approx(expected, abs=1e-7)
    with pytest.raises(ValueError, match="恰好一对"):
        contrastive_loss(features, features, ["a", "a", "c"])


def test_dinov2_backbone_remains_frozen():
    model = FrozenDINOv2(pretrained=False).train()
    assert model.training and all(not module.training for module in model.backbone.modules())
    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    width, height = model.image_size
    features = model(torch.rand(2, 3, height, width, requires_grad=True))
    assert features.shape == (2, 7 * 384)
    assert not features.requires_grad
    torch.testing.assert_close(features.reshape(2, 7, 384).norm(dim=2), torch.full((2, 7), 384 ** 0.5))


def test_perspective_quad_in_arbitrary_order():
    pixels = np.zeros((100, 130, 3), dtype=np.uint8)
    points = [(15, 20), (97, 12), (117, 83), (24, 91)]
    colors = [(255, 10, 0), (10, 255, 0), (0, 10, 255), (255, 255, 0)]
    for (x, y), color in zip(points, colors):
        pixels[y - 2:y + 3, x - 2:x + 3] = color
    result = np.asarray(rectify(Image.fromarray(pixels), [points[i] for i in (2, 0, 3, 1)]))
    assert result.shape == (540, 960, 3)
    assert [tuple(result[y, x]) for y, x in [(0, 0), (0, -1), (-1, -1), (-1, 0)]] == colors
    with pytest.raises(ValueError, match="凸四边形"):
        rectify(Image.fromarray(pixels), [points[0]] * 4)


def test_rrf_exact_full_rank_formula():
    visual = ranks(np.array([0.8, 0.9, 0.1, 0.4]))
    ocr = ranks(np.array([12, 1, 0, 5]))
    assert list(visual) == [2, 1, 4, 3]
    assert list(ocr) == [1, 3, 4, 2]
    combined = reciprocal_rank_fusion(visual, ocr, 0.8)
    assert combined[1] == pytest.approx(0.2 / 5 + 0.8 / 7)
    assert np.argmax(combined) == 0


def test_adaptive_ocr_weight():
    assert ocr_weight(0, 0, 0) == 0
    weak = ocr_weight(1, 2, 1)
    tied = ocr_weight(4, 30, 30)
    strong = ocr_weight(4, 30, 12)
    assert 0 < weak < 0.1 < tied < strong < 1
    visual_rank = np.array([1, 2])
    ocr_rank = np.array([2, 1])
    assert reciprocal_rank_fusion(visual_rank, ocr_rank, weak).argmax() == 0
    assert reciprocal_rank_fusion(visual_rank, ocr_rank, strong).argmax() == 1


def test_end_to_end_gallery_and_empty_ocr_fallback(indexed, monkeypatch):
    _, out_dir, _ = indexed
    slides = load_slides(out_dir)
    monkeypatch.setattr(retrieval, "select_device", lambda: torch.device("cpu"))
    torch.manual_seed(22)
    with torch.no_grad():
        for backbone, encoder_class, modes in (("resnet18", FrozenResNet, RESNET_MODES),
                                                ("dinov2", FrozenDINOv2, DINO_MODES)):
            encoder = encoder_class(pretrained=False).eval()
            head = ResidualProjectionHead(encoder.feature_dim).eval()
            visual = out_dir / "visual_v2" / backbone
            visual.mkdir(parents=True)
            torch.save(encoder.state_dict(), visual / "backbone.pt")
            (visual / "training.json").write_text(json.dumps({"gallery_slide_ids": [s["slide_id"] for s in slides]}),
                                                  encoding="utf-8")
            data = torch.stack([image_tensor(retrieval.open_rgb(out_dir / s["image_path"]), encoder.image_size)
                                for s in slides])
            raw = encoder(data)
            np.save(visual / f"{modes[0]}.npy", F.normalize(raw, dim=1).numpy())
            for mode in modes[1:]:
                torch.save(head.state_dict(), visual / f"{mode}.pt")
                np.save(visual / f"{mode}.npy", head(raw).numpy())
    engine = Retriever(out_dir)
    image = out_dir / slides[1]["image_path"]
    monkeypatch.setattr(retrieval, "recognize", lambda _: OCRResult("interpolation eigenvector",
                       ["interpolation", "eigenvector"], 0.01))
    results, ocr = engine.search_many(image)
    assert tuple(results) == MODES and ocr.text.startswith("interpolation")
    assert results["exp03_classroom"][0]["page_num"] == 2
    assert results["dinov2_classroom"][0]["page_num"] == 2
    assert results["hybrid_rrf"][0]["page_num"] == 2
    assert results["hybrid_rrf"][0]["score_label"] == "自适应 RRF 融合分"
    assert results["ocr_only"][0]["matched_tokens"]
    for tokens in ([], ["not-in-gallery", "also-absent"]):
        monkeypatch.setattr(retrieval, "recognize", lambda _, words=tokens: OCRResult("", words, 0.01))
        fallback = engine.search(image, "hybrid_rrf")
        assert fallback == results["dinov2_classroom"]
        assert all(row["score_label"] == "余弦相似度" for row in fallback)


def test_mcnemar_two_sided():
    change = paired_change([False, True, False, False, True], [True, False, True, True, True])
    assert change == {"recovered": 3, "regressed": 1, "p_value": 0.625}
    assert paired_change([True], [True])["p_value"] == 1.0
