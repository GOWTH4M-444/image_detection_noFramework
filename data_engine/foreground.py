"""Pure-math foreground contrast bounding-box estimator and color/scene attribute extractor."""

from __future__ import annotations

import numpy as np

from .preprocessing import normalize_bbox


REAL_COLOR_CENTROIDS: dict[str, tuple[float, float, float]] = {
    "red": (205.0, 52.0, 52.0),
    "blue": (52.0, 115.0, 215.0),
    "green": (54.0, 165.0, 74.0),
    "yellow": (228.0, 198.0, 54.0),
    "orange": (224.0, 122.0, 44.0),
    "purple": (148.0, 76.0, 192.0),
    "brown": (132.0, 86.0, 54.0),
    "white": (232.0, 232.0, 235.0),
    "gray": (136.0, 138.0, 144.0),
    "black": (36.0, 38.0, 44.0),
}


def _box_smooth_3x3(mat: np.ndarray) -> np.ndarray:
    padded = np.pad(mat, ((1, 1), (1, 1)), mode="edge")
    acc = np.zeros_like(mat, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            acc += padded[dy : dy + mat.shape[0], dx : dx + mat.shape[1]]
    return acc / 9.0


def classify_rgb_color(rgb: np.ndarray) -> str:
    """Map an (3,) RGB color in [0, 255] to the nearest semantic color name."""
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    max_c = max(r, g, b, 1.0)
    min_c = min(r, g, b)
    chroma = max_c - min_c
    rel_sat = chroma / max_c

    if lum > 152.0 and rel_sat < 0.28:
        return "white"
    if lum > 178.0 and rel_sat < 0.38:
        return "white"
    if chroma < 24.0:
        if lum > 155.0:
            return "white"
        if lum < 64.0:
            return "black"
        return "gray"

    best_name = "gray"
    best_dist = float("inf")
    for name, ref in REAL_COLOR_CENTROIDS.items():
        if name in ("white", "gray", "black"):
            continue
        dr = r - ref[0]
        dg = g - ref[1]
        db = b - ref[2]
        dist = 2.0 * dr * dr + 4.0 * dg * dg + 3.0 * db * db
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _estimate_border_gradient(arr: np.ndarray) -> np.ndarray:
    """Estimate smooth background gradient across the image from outer 2-pixel edges."""
    h, w, c = arr.shape
    top = np.median(arr[:2, :, :], axis=0)          # (W, 3)
    bot = np.median(arr[-2:, :, :], axis=0)         # (W, 3)
    left = np.median(arr[:, :2, :], axis=1)         # (H, 3)
    right = np.median(arr[:, -2:, :], axis=1)       # (H, 3)

    ty = np.linspace(0.0, 1.0, h)[:, None, None]
    tx = np.linspace(0.0, 1.0, w)[None, :, None]

    vert = (1.0 - ty) * top[None, :, :] + ty * bot[None, :, :]
    horiz = (1.0 - tx) * left[:, None, :] + tx * right[:, None, :]
    return 0.5 * (vert + horiz)


def estimate_foreground_bbox_and_attrs(rgb_uint8: np.ndarray) -> dict:
    """Estimate foreground object bounding box [cx, cy, w, h] and attributes in pure NumPy."""
    arr = rgb_uint8.astype(np.float64)
    h, w, _ = arr.shape

    bg_field = _estimate_border_gradient(arr)
    color_diff = np.linalg.norm(arr - bg_field, axis=-1)
    c_scale = max(float(np.percentile(color_diff, 96)), 20.0)
    color_norm = np.clip(color_diff / c_scale, 0.0, 1.5)

    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    g_pad = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    gx = g_pad[1:-1, 2:] - g_pad[1:-1, :-2]
    gy = g_pad[2:, 1:-1] - g_pad[:-2, 1:-1]
    edge = np.sqrt(gx * gx + gy * gy)
    e_scale = max(float(np.percentile(edge, 96)), 12.0)
    edge_norm = np.clip(edge / e_scale, 0.0, 1.5)

    yy, xx = np.mgrid[0:h, 0:w]
    dist2 = ((xx - (w - 1) * 0.5) / (w * 0.5)) ** 2 + ((yy - (h - 1) * 0.5) / (h * 0.5)) ** 2
    center_prior = np.clip(1.0 - 0.32 * dist2, 0.40, 1.0)

    saliency = _box_smooth_3x3((0.72 * color_norm + 0.28 * edge_norm) * center_prior)
    s_max = float(np.max(saliency))
    if s_max < 1e-6:
        bbox = [0.5, 0.5, 0.6, 0.6]
        fg_mask = np.ones((h, w), dtype=bool)
    else:
        thresh = max(0.42 * s_max, float(np.percentile(saliency, 74)))
        fg_mask = saliency >= thresh
        if int(np.sum(fg_mask)) < 16:
            fg_mask = saliency >= float(np.percentile(saliency, 78))

        ys, xs = np.where(fg_mask)
        x1 = float(max(0, int(np.percentile(xs, 3))))
        y1 = float(max(0, int(np.percentile(ys, 3))))
        x2 = float(min(w, int(np.percentile(xs, 97)) + 1))
        y2 = float(min(h, int(np.percentile(ys, 97)) + 1))
        bbox = normalize_bbox(x1, y1, x2, y2, w, h)
        bbox[2] = float(np.clip(bbox[2], 0.18, 0.90))
        bbox[3] = float(np.clip(bbox[3], 0.18, 0.90))

    # Dominant foreground color using strongest salient pixels
    if np.any(fg_mask):
        sal_fg = saliency[fg_mask]
        core_thresh = float(np.percentile(sal_fg, 35))
        core_mask = fg_mask & (saliency >= core_thresh)
        fg_rgb = np.median(arr[core_mask], axis=0)
    else:
        fg_rgb = np.median(arr.reshape(-1, 3), axis=0)

    fg_color = classify_rgb_color(fg_rgb)

    border_med = np.median(bg_field, axis=(0, 1))
    bg_lum = 0.299 * border_med[0] + 0.587 * border_med[1] + 0.114 * border_med[2]
    if bg_lum < 85.0:
        bg_tone = "dark"
    elif bg_lum > 180.0:
        bg_tone = "bright"
    elif border_med[1] > border_med[0] + 18 and border_med[1] > border_med[2] + 18:
        bg_tone = "green"
    elif border_med[2] > border_med[0] + 20 and border_med[2] > border_med[1] + 10:
        bg_tone = "blue"
    else:
        bg_tone = "soft"

    cx, cy, bw, bh = bbox
    area = bw * bh
    size_word = "small" if area < 0.18 else ("medium" if area < 0.38 else "large")
    v_pos = "upper" if cy < 0.42 else ("lower" if cy > 0.58 else "middle")
    h_pos = "left" if cx < 0.42 else ("right" if cx > 0.58 else "center")

    return {
        "bbox": bbox,
        "color": fg_color,
        "size": size_word,
        "v_pos": v_pos,
        "h_pos": h_pos,
        "bg_tone": bg_tone,
    }


def build_grounded_caption(class_name: str, attrs: dict) -> str:
    """Create a grounded natural-language caption from class label and extracted attributes."""
    cls_clean = class_name.strip().lower().replace("_", " ")
    return (
        f"a {attrs['size']} {attrs['color']} {cls_clean} "
        f"in the {attrs['v_pos']} {attrs['h_pos']} against a {attrs['bg_tone']} backdrop"
    )


def describe_cam_region(rgb_uint8: np.ndarray, cam_64: np.ndarray, bbox: list[float], class_name: str) -> dict:
    """Describe color, size, position, and backdrop of a 224x224 photo inside its CAM mask."""
    from PIL import Image

    arr = rgb_uint8.astype(np.float64)
    h, w, _ = arr.shape
    cam_full = np.asarray(
        Image.fromarray((np.clip(cam_64, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize(
            (w, h), Image.Resampling.BILINEAR
        ),
        dtype=np.float64,
    ) / 255.0

    fg_mask = cam_full >= 0.45
    if int(np.sum(fg_mask)) < 40:
        cx, cy, bw, bh = bbox
        x1 = max(0, int((cx - bw * 0.4) * w))
        x2 = min(w, int((cx + bw * 0.4) * w))
        y1 = max(0, int((cy - bh * 0.4) * h))
        y2 = min(h, int((cy + bh * 0.4) * h))
        fg_mask = np.zeros((h, w), dtype=bool)
        fg_mask[y1:y2, x1:x2] = True

    fg_pixels = arr[fg_mask] if np.any(fg_mask) else arr.reshape(-1, 3)
    # Use upper-mid luminance pixels inside foreground to avoid dark shadow/eye bias
    fg_lum = 0.299 * fg_pixels[:, 0] + 0.587 * fg_pixels[:, 1] + 0.114 * fg_pixels[:, 2]
    bright_part = fg_pixels[fg_lum >= float(np.percentile(fg_lum, 35))]
    fg_rgb = np.median(bright_part if bright_part.size > 0 else fg_pixels, axis=0)
    fg_color = classify_rgb_color(fg_rgb)

    bg_mask = cam_full < 0.25
    bg_pixels = arr[bg_mask] if np.any(bg_mask) else arr[:8, :, :].reshape(-1, 3)
    bg_med = np.median(bg_pixels, axis=0)
    bg_lum = 0.299 * bg_med[0] + 0.587 * bg_med[1] + 0.114 * bg_med[2]
    if bg_lum < 85.0:
        bg_tone = "dark"
    elif bg_lum > 180.0:
        bg_tone = "bright"
    elif bg_med[1] > bg_med[0] + 18 and bg_med[1] > bg_med[2] + 18:
        bg_tone = "green"
    elif border_is_blue := (bg_med[2] > bg_med[0] + 20 and bg_med[2] > bg_med[1] + 10):
        _ = border_is_blue
        bg_tone = "blue"
    else:
        bg_tone = "soft"

    cx, cy, bw, bh = bbox
    area = bw * bh
    size_word = "small" if area < 0.18 else ("medium" if area < 0.42 else "large")
    v_pos = "upper" if cy < 0.42 else ("lower" if cy > 0.58 else "middle")
    h_pos = "left" if cx < 0.42 else ("right" if cx > 0.58 else "center")

    attrs = {
        "bbox": bbox,
        "color": fg_color,
        "size": size_word,
        "v_pos": v_pos,
        "h_pos": h_pos,
        "bg_tone": bg_tone,
    }
    attrs["caption"] = build_grounded_caption(class_name, attrs)
    return attrs
