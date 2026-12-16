import cv2
import numpy as np
from PIL import Image


def order_quad(points):
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("请选择 4 个有效角点")
    hull = cv2.convexHull(points).reshape(-1, 2)
    if len(hull) != 4 or cv2.contourArea(hull) < 4:
        raise ValueError("4 个角点必须围成一个凸四边形")
    if cv2.contourArea(hull, oriented=True) < 0:
        hull = hull[::-1]
    return np.roll(hull, -int(np.argmin(hull.sum(axis=1))), axis=0)


def rectify(image, points, size=(960, 540)):
    width, height = size
    source = order_quad(points)
    pixels = np.asarray(image)
    height_in, width_in = pixels.shape[:2]
    if np.any(source < 0) or np.any(source >= [width_in, height_in]):
        raise ValueError("角点必须位于图片内")
    target = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(source, target)
    return Image.fromarray(cv2.warpPerspective(pixels, matrix, size))
