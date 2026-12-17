import argparse
from html import escape
from pathlib import Path

import gradio as gr
from PIL import ImageDraw

from .ocr_engine import open_rgb
from .pdf_index import add_paths
from .perspective import order_quad, rectify
from .retriever import HYBRID_VISUAL, MODES, VISUAL_MODES, Retriever


LABELS = dict(exp01_direct="ResNet 直出", exp02_plain="ResNet 普通增强", exp03_classroom="ResNet 课堂增强",
              dinov2_direct="DINOv2 直出", dinov2_classroom="DINOv2 课堂增强",
              ocr_only="OCR 文本", hybrid_rrf="视觉 + OCR")
CSS = """
.gradio-container {max-width: 1550px !important; margin: 0 auto !important;}
#title h1 {font-size: clamp(1.8rem, 3.5vw, 2.7rem); letter-spacing: -.045em; margin: 0;}
#title p {margin: .25rem 0 1rem; color: var(--body-text-color-subdued);}
.result-list {margin: 0; padding: 0; list-style: none; font-size: .92rem;}
.result-list li {padding: .7rem 0; border-bottom: 1px solid var(--border-color-primary);}
.result-list small {display: block; overflow-wrap: anywhere; line-height: 1.45;}
"""


def gallery_rows(results):
    return [(row["image_path"], f"第 {row['rank']} 名 · 第 {row['page_num']} 页") for row in results]


def result_details(results):
    items = []
    for row in results:
        file = escape(Path(row["pdf_relpath"]).name)
        course = escape(row["course"])
        values = f"{row['score_label']} {row['score']:.4f}"
        if row["visual_rank"] is not None:
            values += f" · 视觉第 {row['visual_rank']} 名"
        if row["ocr_rank"] is not None:
            values += f" · OCR 第 {row['ocr_rank']} 名"
        tokens = "、".join(row["matched_tokens"])
        keywords = f"<small>命中词 {escape(tokens)}</small>" if tokens else ""
        items.append(f"<li><strong>#{row['rank']} · 第 {row['page_num']} 页 · {course}</strong>"
                     f"<small>{file}</small><small>{values}</small>{keywords}</li>")
    return '<ol class="result-list">' + "".join(items) + "</ol>"


def build_app(retriever):
    def reset(image):
        original = open_rgb(image) if image is not None else None
        return original, [], None, "在照片上点选投影屏幕的 4 个角，可按任意顺序。"

    def clear(original):
        return original, [], None, "当前使用原图。可重新点选 4 个角。"

    def pick(original, points, event: gr.SelectData):
        if original is None or len(points) == 4:
            return (gr.skip(),) * 4
        points = [*points, tuple(event.index)]
        marked = original.copy()
        draw = ImageDraw.Draw(marked)
        radius = max(5, round(min(original.size) / 95))
        corrected = None
        status = f"已选择 {len(points)}/4 个角点。"
        if len(points) == 4:
            try:
                corrected = rectify(original, points)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            outline = [tuple(point) for point in order_quad(points)]
            draw.line([*outline, outline[0]], fill="#34d399", width=max(2, radius // 3))
            status = "已校正为 16:9，检索将使用校正图。"
        for x, y in points:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                         fill="#34d399", outline="#10283f", width=max(2, radius // 3))
        return marked, points, corrected, status

    def query_image(original, corrected):
        if original is None:
            raise gr.Error("请先上传课堂照片。")
        return corrected if corrected is not None else original

    def search(original, corrected, mode, count):
        results, ocr = retriever.search_many(query_image(original, corrected), (mode,), int(count))
        rows = results[mode]
        return gallery_rows(rows), result_details(rows), ocr.text if ocr is not None else ""

    def compare(original, corrected):
        results, ocr = retriever.search_many(query_image(original, corrected), top_k=3)
        return [value for mode in MODES for value in (gallery_rows(results[mode]), result_details(results[mode]))] + [ocr.text]

    with gr.Blocks(title="SlideFinder · 课堂课件检索") as app:
        original = gr.State()
        points = gr.State([])
        gr.Markdown("# SlideFinder\n上传课堂照片，定位原始课件与 PDF 页码。", elem_id="title")
        with gr.Row():
            with gr.Column(scale=4, min_width=320):
                photo = gr.Image(type="pil", format="png", sources=["upload"],
                                 label="课堂照片 · 点选屏幕四角", height=340)
                status = gr.Markdown("在照片上点选投影屏幕的 4 个角，可按任意顺序。")
                remove = gr.Button("清除角点 / 使用原图", size="sm")
                corrected = gr.Image(type="pil", format="png", label="透视校正预览",
                                     interactive=False, height=240)
                mode = gr.Dropdown([(LABELS[name], name) for name in MODES],
                                   value="hybrid_rrf", label="检索模式")
                count = gr.Slider(1, 10, value=3, step=1, label="Top-K")
            with gr.Column(scale=8, min_width=360):
                with gr.Tab("Top-K 检索结果"):
                    run = gr.Button("检索课件", variant="primary")
                    gallery = gr.Gallery(label="课件预览", columns=3, object_fit="contain", height=310)
                    details = gr.HTML()
                    recognized = gr.Textbox(label="OCR 识别文本", interactive=False, lines=4)
                with gr.Tab("多模式同屏对比"):
                    compare_button = gr.Button("对比七种模式", variant="primary")
                    outputs = []
                    with gr.Row():
                        for key in MODES:
                            with gr.Column(min_width=145):
                                gr.Markdown(f"### {LABELS[key]}")
                                outputs.append(gr.Gallery(label="Top-3", show_label=False, columns=1,
                                                          object_fit="contain", height=355))
                                outputs.append(gr.HTML())
                    comparison_ocr = gr.Textbox(label="OCR 识别文本", interactive=False, lines=4)
        photo.upload(reset, photo, [original, points, corrected, status])
        photo.clear(reset, photo, [original, points, corrected, status])
        photo.select(pick, [original, points], [photo, points, corrected, status])
        remove.click(clear, original, [photo, points, corrected, status])
        run.click(search, [original, corrected, mode, count], [gallery, details, recognized])
        compare_button.click(compare, [original, corrected], [*outputs, comparison_ocr])
    return app


def main():
    parser = argparse.ArgumentParser(description="启动 SlideFinder Gradio 演示")
    add_paths(parser)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--hybrid-visual", choices=VISUAL_MODES, default=HYBRID_VISUAL)
    args = parser.parse_args()
    retriever = Retriever(args.out_dir, hybrid_visual=args.hybrid_visual)
    build_app(retriever).launch(server_name="127.0.0.1", server_port=args.port, css=CSS,
                                theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
                                allowed_paths=[str(retriever.root / "index" / "pages")])


if __name__ == "__main__":
    main()
