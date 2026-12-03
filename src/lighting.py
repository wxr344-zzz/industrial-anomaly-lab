"""Exposure correction for centered MVTec bottles on a uniform white backdrop."""
from statistics import median
from PIL import Image, ImageEnhance
import numpy as np


def corner_levels(image):
    gray = image.convert("L")
    w, h = gray.size
    dx, dy = max(1, w // 10), max(1, h // 10)
    return [float(np.median(np.asarray(gray.crop((x, y, x + dx, y + dy)))))
            for x in (0, w - dx) for y in (0, h - dy)]


def background_level(image):
    return median(corner_levels(image))


def correct_exposure(image, reference):
    levels = corner_levels(image)
    observed = median(levels)
    gain = 1.0
    if max(levels) - min(levels) > 20 or observed < 0.60 * reference:
        reason = "背景不均匀或过暗，保留输入"
    elif observed >= 0.95 * reference:
        reason = "背景已接近参考亮度，保留输入"
    else:
        gain = min(reference / observed, 1.5)
        reason = "依据四角背景亮度补偿欠曝光"
    corrected = ImageEnhance.Brightness(image).enhance(gain) if gain != 1 else image
    return corrected, {"gain": gain, "background": observed, "reference": reference, "reason": reason}

