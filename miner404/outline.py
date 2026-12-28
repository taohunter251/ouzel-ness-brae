from __future__ import annotations

import io

import numpy as np
from PIL import Image

SIDE, FAR, LEAST, MOST, SAME = 384, 40.0, 300, 0.9, 0.80


def mask(image: bytes) -> np.ndarray | None:
    picture = Image.open(io.BytesIO(image)).convert("RGBA")
    flat = Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")
    pixels = np.asarray(flat.resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    inside = ((pixels - np.median(border, axis=0)) ** 2).sum(axis=2) > FAR ** 2
    if inside.sum() < LEAST or inside.mean() > MOST:
        return None
    rows, columns = np.where(inside)
    crop = inside[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    height, width = crop.shape
    scale = 256 / max(height, width)
    width, height = max(1, round(scale * width)), max(1, round(scale * height))
    square = Image.new("L", (256, 256))
    square.paste(Image.fromarray(crop.astype("uint8") * 255).resize((width, height), Image.Resampling.BILINEAR), ((256 - width) // 2, (256 - height) // 2))
    return np.array(square) > 127


def overlap(photo: bytes, front: bytes) -> float | None:
    one, other = mask(photo), mask(front)
    return None if one is None or other is None else float((one & other).sum() / (one | other).sum())


def off(photo: bytes, front: bytes) -> bool:
    try:
        shared = overlap(photo, front)
    except Exception:
        return True
    return shared is None or shared < SAME
