"""Stage 1 Spatial, Color, and Bounding Box Normalization utilities."""

from __future__ import annotations

import base64
import io
from typing import Any
import numpy as np
from PIL import Image


IMAGE_SIZE = 32


def preprocess_rgb_array(rgb_uint8: np.ndarray) -> dict[str, Any]:
    """Convert (H, W, 3) uint8 RGB image to standardized model tensors.

    Produces:
      - unit_chw: [0.0, 1.0] RGB tensor (3, 32, 32)
      - model_chw: zero-centered [-1.0, 1.0] tensor (3, 32, 32) for stable gradient descent
      - model_batch: (1, 3, 32, 32) ready for forward pass
    """
    if rgb_uint8.shape[:2] != (IMAGE_SIZE, IMAGE_SIZE):
        pil_img = Image.fromarray(rgb_uint8.astype(np.uint8), mode="RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
        )
        rgb_uint8 = np.asarray(pil_img, dtype=np.uint8)

    unit_hwc = rgb_uint8.astype(np.float64) / 255.0
    unit_chw = unit_hwc.transpose(2, 0, 1)
    model_chw = (unit_chw * 2.0) - 1.0

    return {
        "rgb_uint8": rgb_uint8,
        "unit_chw": unit_chw,
        "model_chw": model_chw,
        "model_batch": model_chw[None, ...],
    }


def preprocess_pil_image(img: Image.Image) -> dict[str, Any]:
    """Resize arbitrary PIL image to 32x32 RGB and normalize channels."""
    rgb_img = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    return preprocess_rgb_array(rgb_arr)


def normalize_bbox(x1: float, y1: float, x2: float, y2: float, width: float, height: float) -> list[float]:
    """Convert pixel bounding box [x1, y1, x2, y2] into normalized [cx, cy, w, h] in [0.0, 1.0]."""
    w_px = max(1.0, float(width))
    h_px = max(1.0, float(height))
    cx = np.clip(((x1 + x2) * 0.5) / w_px, 0.0, 1.0)
    cy = np.clip(((y1 + y2) * 0.5) / h_px, 0.0, 1.0)
    bw = np.clip((x2 - x1) / w_px, 0.02, 1.0)
    bh = np.clip((y2 - y1) / h_px, 0.02, 1.0)
    return [float(cx), float(cy), float(bw), float(bh)]


def encode_rgb_to_base64(rgb_uint8: np.ndarray, upscale: int | None = None) -> str:
    """Encode an (H, W, 3) uint8 RGB array as a PNG data URL."""
    img = Image.fromarray(rgb_uint8.astype(np.uint8), mode="RGB")
    if upscale is not None and upscale > rgb_uint8.shape[0]:
        img = img.resize((upscale, upscale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def decode_base64_image(data_url_or_b64: str) -> Image.Image:
    """Decode base64 string or data URL into a PIL Image."""
    if "," in data_url_or_b64:
        _, payload = data_url_or_b64.split(",", 1)
    else:
        payload = data_url_or_b64
    raw_bytes = base64.b64decode(payload)
    return Image.open(io.BytesIO(raw_bytes))
