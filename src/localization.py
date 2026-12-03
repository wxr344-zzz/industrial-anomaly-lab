"""Review overlays on the common metric grid used by the resolution study."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def review_overlay(image, mask_image, heat):
    grid = (224, 224)
    field = np.asarray(Image.fromarray(heat).resize(grid, Image.Resampling.BILINEAR))
    mask = mask_image.convert("L").resize(grid, Image.Resampling.NEAREST)
    binary = np.asarray(mask) > 0
    outline = binary & ~(np.asarray(mask.filter(ImageFilter.MinFilter(3))) > 0)
    pixels = np.array(image.convert("RGB").resize(grid, Image.Resampling.BILINEAR))
    pixels[outline] = (40, 238, 150)
    y, x = np.unravel_index(field.argmax(), field.shape)
    marked = Image.fromarray(pixels)
    draw = ImageDraw.Draw(marked)
    draw.ellipse((x-4, y-4, x+4, y+4), outline="black", width=3)
    draw.ellipse((x-4, y-4, x+4, y+4), outline="#ffe657", width=1)
    return marked, bool(binary[y, x])

