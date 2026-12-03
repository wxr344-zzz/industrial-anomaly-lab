"""Geometry and region decisions shared by offline evaluation and review."""
import cv2
import numpy as np
from PIL import Image, ImageDraw


def bottle_center(image):
    gray = np.asarray(image.convert("L").resize((224, 224), Image.Resampling.BILINEAR))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    (x, y), radius = cv2.minEnclosingCircle(contour)
    fill = cv2.contourArea(contour) / max(1.0, np.pi * radius**2)
    if not (65 <= radius <= 115 and fill >= 0.65 and 70 < x < 154 and 70 < y < 154):
        return None
    return (x, y)


def warp(image, matrix, mask=False):
    flags = cv2.INTER_NEAREST if mask else cv2.INTER_LINEAR
    border = 0 if mask else (255, 255, 255)
    arr = cv2.warpAffine(np.asarray(image), matrix, image.size, flags=flags, borderValue=border)
    return Image.fromarray(arr)


def shift_matrix(image, center, target):
    dx, dy = np.subtract(target, center) * np.asarray(image.size) / 224
    return np.array([[1, 0, dx], [0, 1, dy]], dtype=float)


def regions(image, heat, cutoff):
    active = np.asarray(heat > cutoff, dtype=np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(active, connectivity=8)
    boxes = [list(map(int, row)) for row in stats[1:count]]
    result = image.resize(heat.shape[::-1]).copy()
    pen = ImageDraw.Draw(result)
    for x, y, w, h, area in boxes:
        pen.rectangle((x, y, x + w - 1, y + h - 1), outline="#00f2d3", width=2)
    return result, boxes, float(active.mean())


def triage(score, low, high):
    if score <= low:
        return "OK"
    return "REVIEW" if score <= high else "HIGH"


def jitter_matrix(image, dx224, dy224, angle):
    w, h = image.size
    mat = cv2.getRotationMatrix2D(((w-1)/2, (h-1)/2), float(angle), 1.0)
    mat[:, 2] += [dx224*w/224, dy224*h/224]
    return mat
