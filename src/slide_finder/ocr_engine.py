from dataclasses import dataclass
from functools import cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

from .pdf_index import tokenize


@dataclass
class OCRResult:
    text: str
    tokens: list[str]
    seconds: float


@cache
def get_engine():
    return RapidOCR(intra_op_num_threads=4, inter_op_num_threads=1)


def open_rgb(image):
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            return ImageOps.exif_transpose(source).convert("RGB")
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    return ImageOps.exif_transpose(image).convert("RGB")


def recognize(image):
    start = perf_counter()
    pixels = cv2.cvtColor(np.asarray(open_rgb(image)), cv2.COLOR_RGB2BGR)
    lines, _ = get_engine()(pixels)
    text = "\n".join(line[1] for line in (lines or []))
    return OCRResult(text=text, tokens=tokenize(text), seconds=perf_counter() - start)
