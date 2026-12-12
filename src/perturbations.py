"""Synthetic degradations of Section 4.4. Input: RGB PIL image."""
import io
import numpy as np
from PIL import Image


def gaussian_noise(img, sigma, seed=0):
    x = np.asarray(img, dtype=np.float32)
    x += np.random.default_rng(seed).normal(0, sigma * 255, x.shape)
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


def rescale(img, factor):
    size = (round(img.width * factor), round(img.height * factor))
    return img.resize(size, Image.BICUBIC)


def jpeg(img, qf):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(round(100 * qf)))
    buf.seek(0)
    return Image.open(buf).convert("RGB")
