import cv2
import numpy as np
from PIL import Image


def plain(image, rng):
    width, height = image.size
    fraction = rng.uniform(0.92, 1)
    crop_width, crop_height = int(width * fraction), int(height * fraction)
    left, top = rng.integers(0, width - crop_width + 1), rng.integers(0, height - crop_height + 1)
    crop = image.crop((left, top, left + crop_width, top + crop_height))
    pixels = np.asarray(crop.resize(image.size, Image.Resampling.BILINEAR), dtype=np.float32)
    pixels = (pixels - 127.5) * rng.uniform(0.90, 1.10) + 127.5 + rng.uniform(-12, 12)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def classroom(image, rng, *, difficulty=1.0):
    pixels = np.asarray(plain(image, rng), dtype=np.float32)
    height, width = pixels.shape[:2]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :, None]
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]

    # 投影偏色、黑位抬升和局部反光
    temperature = rng.uniform(-0.20, 0.20) * difficulty
    pixels *= np.array([1 + temperature, rng.uniform(0.90, 1.08), 1 - temperature])
    washout = rng.uniform(0.06, 0.30) * difficulty
    pixels = pixels * (1 - washout) + rng.uniform(130, 240) * washout
    spot_x, spot_y = rng.uniform(0.1, 0.9, 2)
    radius = rng.uniform(0.10, 0.30)
    pixels += rng.uniform(4, 66) * difficulty * np.exp(
        -((x - spot_x) ** 2 + (y - spot_y) ** 2) / (2 * radius ** 2)
    )
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)

    # 将投影区域贴到有渐变的低饱和墙面上
    source = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    inset = rng.uniform(0.025, 0.16, (4, 2)) * difficulty
    signs = np.float32([[1, 1], [-1, 1], [-1, -1], [1, -1]])
    target = np.float32(source + signs * inset * [width - 1, height - 1])
    matrix = cv2.getPerspectiveTransform(source, target)
    projected = cv2.warpPerspective(pixels, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(target).astype(np.int32), 255, lineType=cv2.LINE_AA)
    opacity = mask[:, :, None].astype(np.float32) / 255
    wall_color = rng.uniform(38, 210) + rng.uniform(-10, 10, 3)
    wall = wall_color + rng.uniform(-35, 35) * (x - 0.5) + rng.uniform(-40, 40) * (y - 0.5)
    frame = projected * opacity + wall * (1 - opacity)

    # 镜头抖动、传感器噪点和压缩
    if rng.random() < 0.5:
        sigma = rng.uniform(0.4, 1.7) * (width / 450) * difficulty
        frame = cv2.GaussianBlur(frame, (0, 0), sigma)
    else:
        size = 3 if width < 400 else 5
        kernel = np.eye(size, dtype=np.float32) if rng.random() < 0.5 else np.fliplr(np.eye(size, dtype=np.float32))
        frame = cv2.filter2D(frame, -1, kernel / size)
    frame += rng.normal(0, rng.uniform(0.5, 4) * difficulty, (height, width, 1))
    frame = np.clip(frame, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(53, 92))])
    if not ok:
        raise ValueError("增强图片 JPEG 编码失败")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))
