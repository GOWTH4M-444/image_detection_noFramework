"""Procedural 32x32 visual scene generator with exact class, bounding box, and caption ground truth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from PIL import Image, ImageDraw

from .preprocessing import IMAGE_SIZE, encode_rgb_to_base64, normalize_bbox, preprocess_rgb_array
from .vocabulary import Vocabulary


SCENE_CLASSES = ["car", "house", "tree", "boat", "plane", "flower"]

COLOR_PALETTE: dict[str, tuple[int, int, int]] = {
    "red": (228, 56, 56),
    "blue": (52, 132, 236),
    "green": (46, 198, 92),
    "yellow": (242, 206, 48),
    "orange": (244, 132, 38),
    "purple": (166, 82, 224),
    "white": (238, 242, 248),
}

BACKDROP_TYPES = ["clear sky", "sunset backdrop", "night sky"]


@dataclass
class SceneSample:
    sample_id: str
    rgb_uint8: np.ndarray        # (32, 32, 3) uint8
    model_chw: np.ndarray        # (3, 32, 32) float64 in [-1, 1]
    class_idx: int
    class_name: str
    bbox: np.ndarray             # (4,) float64 [cx, cy, w, h] in [0, 1]
    caption: str
    color_name: str
    size_name: str
    backdrop_name: str
    is_custom: bool = False

    def to_preview_dict(self) -> dict[str, Any]:
        return {
            "id": self.sample_id,
            "image_data": encode_rgb_to_base64(self.rgb_uint8, upscale=128),
            "class_idx": self.class_idx,
            "class_name": self.class_name,
            "bbox": [float(v) for v in self.bbox],
            "caption": self.caption,
            "color": self.color_name,
            "size": self.size_name,
            "backdrop": self.backdrop_name,
            "is_custom": self.is_custom,
        }


def _jitter_color(base: tuple[int, int, int], rng: np.random.Generator, spread: int = 14) -> tuple[int, int, int]:
    vals = [int(np.clip(c + rng.integers(-spread, spread + 1), 0, 255)) for c in base]
    return (vals[0], vals[1], vals[2])


def _darken(color: tuple[int, int, int], factor: float = 0.68) -> tuple[int, int, int]:
    return (
        int(color[0] * factor),
        int(color[1] * factor),
        int(color[2] * factor),
    )


def _lighten(color: tuple[int, int, int], factor: float = 1.25) -> tuple[int, int, int]:
    return (
        min(255, int(color[0] * factor)),
        min(255, int(color[1] * factor)),
        min(255, int(color[2] * factor)),
    )


def _draw_sky_gradient(img: Image.Image, backdrop: str, rng: np.random.Generator) -> None:
    w, h = img.size
    arr = np.zeros((h, w, 3), dtype=np.float64)
    t = np.linspace(0.0, 1.0, h)[:, None, None]

    if backdrop == "clear sky":
        top = np.array([84.0, 162.0, 240.0]) + rng.integers(-10, 11, size=3)
        bot = np.array([178.0, 222.0, 252.0]) + rng.integers(-10, 11, size=3)
    elif backdrop == "sunset backdrop":
        top = np.array([124.0, 74.0, 162.0]) + rng.integers(-10, 11, size=3)
        bot = np.array([245.0, 146.0, 88.0]) + rng.integers(-10, 11, size=3)
    else:  # night sky
        top = np.array([14.0, 22.0, 52.0]) + rng.integers(-6, 7, size=3)
        bot = np.array([42.0, 58.0, 108.0]) + rng.integers(-6, 7, size=3)

    arr[:] = (1.0 - t) * top + t * bot
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    img.paste(Image.fromarray(arr, mode="RGB"))

    if backdrop == "night sky":
        draw = ImageDraw.Draw(img)
        for _ in range(int(rng.integers(5, 11))):
            sx = int(rng.integers(2, w - 2))
            sy = int(rng.integers(2, int(h * 0.6)))
            draw.point((sx, sy), fill=(245, 244, 210))


def generate_scene_sample(
    sample_id: str,
    class_name: str | None = None,
    color_name: str | None = None,
    backdrop_name: str | None = None,
    size_bucket: str | None = None,
    rng: np.random.Generator | None = None,
) -> SceneSample:
    """Render a 64x64 supersampled scene, downsample to 32x32, and emit exact targets."""
    rng = rng or np.random.default_rng()
    cls_name = class_name or str(rng.choice(SCENE_CLASSES))
    cls_idx = SCENE_CLASSES.index(cls_name)

    if color_name is None:
        if cls_name == "tree":
            color_name = str(rng.choice(["green", "orange", "yellow", "red"]))
        else:
            color_name = str(rng.choice(list(COLOR_PALETTE.keys())))

    backdrop_name = backdrop_name or str(rng.choice(BACKDROP_TYPES))
    size_bucket = size_bucket or str(rng.choice(["small", "medium", "large"]))

    scale_ranges = {
        "small": (0.62, 0.78),
        "medium": (0.86, 1.06),
        "large": (1.14, 1.34),
    }
    s_lo, s_hi = scale_ranges[size_bucket]
    scale = float(rng.uniform(s_lo, s_hi))

    canvas_sz = 64
    img = Image.new("RGB", (canvas_sz, canvas_sz))
    _draw_sky_gradient(img, backdrop_name, rng)
    draw = ImageDraw.Draw(img)

    main_rgb = _jitter_color(COLOR_PALETTE[color_name], rng)
    dark_rgb = _darken(main_rgb, 0.62)
    light_rgb = _lighten(main_rgb, 1.22)
    outline_rgb = (24, 28, 36)

    # Determine bounding dimensions at scale=1.0 on 64x64 canvas
    base_dims = {
        "car": (24.0, 15.0),
        "house": (22.0, 22.0),
        "tree": (18.0, 26.0),
        "boat": (24.0, 20.0),
        "plane": (26.0, 16.0),
        "flower": (18.0, 25.0),
    }
    bw0, bh0 = base_dims[cls_name]
    bw = bw0 * scale
    bh = bh0 * scale

    margin = 4.0
    cx_px = float(rng.uniform(margin + bw * 0.5, canvas_sz - margin - bw * 0.5))
    cy_px = float(rng.uniform(margin + bh * 0.5, canvas_sz - margin - bh * 0.5))

    x1 = cx_px - bw * 0.5
    y1 = cy_px - bh * 0.5
    x2 = cx_px + bw * 0.5
    y2 = cy_px + bh * 0.5

    # Draw ground / water / road contextual surface below object midpoint
    horizon_y = int(np.clip(y2 - bh * 0.25, 18, canvas_sz - 6))
    if cls_name == "car":
        road_col = _jitter_color((68, 72, 82), rng, 8)
        draw.rectangle([0, horizon_y, canvas_sz, canvas_sz], fill=road_col)
        dash_y = int(min(canvas_sz - 3, horizon_y + (canvas_sz - horizon_y) * 0.5))
        for dx in range(2, canvas_sz, 12):
            draw.line([(dx, dash_y), (dx + 6, dash_y)], fill=(235, 210, 95), width=2)
    elif cls_name == "boat":
        water_col = _jitter_color((24, 96, 152), rng, 10)
        draw.rectangle([0, horizon_y, canvas_sz, canvas_sz], fill=water_col)
        for wy in range(horizon_y + 4, canvas_sz - 2, 6):
            wx = int(rng.integers(4, 30))
            draw.line([(wx, wy), (wx + 16, wy)], fill=(120, 185, 232), width=1)
    elif cls_name in ("house", "tree", "flower"):
        grass_col = _jitter_color((64, 134, 60), rng, 8)
        draw.rectangle([0, horizon_y, canvas_sz, canvas_sz], fill=grass_col)
    else:  # plane in sky
        for _ in range(2):
            cl_x = float(rng.uniform(4, canvas_sz - 20))
            cl_y = float(rng.uniform(6, canvas_sz - 12))
            cloud_col = (242, 246, 252) if backdrop_name != "night sky" else (78, 92, 132)
            draw.ellipse([cl_x, cl_y, cl_x + 16, cl_y + 8], fill=cloud_col)

    # Render primary object inside [x1, y1, x2, y2]
    if cls_name == "car":
        wheel_r = max(2.2, bh * 0.20)
        body_top = y1 + bh * 0.36
        body_bot = y2 - wheel_r * 0.8
        cab_x1 = x1 + bw * 0.20
        cab_x2 = x2 - bw * 0.22
        cab_bot = body_top + 2.0

        # Roof cabin + windshield
        draw.polygon(
            [
                (cab_x1 + bw * 0.08, y1),
                (cab_x2 - bw * 0.08, y1),
                (cab_x2, cab_bot),
                (cab_x1, cab_bot),
            ],
            fill=light_rgb,
            outline=outline_rgb,
        )
        draw.rectangle(
            [cab_x1 + 2.5, y1 + 2.0, cab_x2 - 2.5, body_top],
            fill=(170, 222, 248),
        )
        # Main body
        draw.rounded_rectangle(
            [x1, body_top, x2, body_bot],
            radius=max(2, int(bh * 0.15)),
            fill=main_rgb,
            outline=outline_rgb,
        )
        # Wheels
        wl_cx = x1 + bw * 0.24
        wr_cx = x2 - bw * 0.24
        w_cy = y2 - wheel_r
        for wcx in (wl_cx, wr_cx):
            draw.ellipse(
                [wcx - wheel_r, w_cy - wheel_r, wcx + wheel_r, w_cy + wheel_r],
                fill=(28, 30, 34),
                outline=(180, 185, 195),
            )

    elif cls_name == "house":
        roof_bot = y1 + bh * 0.44
        # Chimney
        ch_x1 = x2 - bw * 0.28
        ch_x2 = x2 - bw * 0.14
        draw.rectangle([ch_x1, y1 + 1.0, ch_x2, roof_bot], fill=(150, 74, 62), outline=outline_rgb)
        # Wall
        draw.rectangle([x1 + bw * 0.08, roof_bot, x2 - bw * 0.08, y2], fill=main_rgb, outline=outline_rgb)
        # Roof triangle
        draw.polygon(
            [(cx_px, y1), (x1, roof_bot + 1.0), (x2, roof_bot + 1.0)],
            fill=(164, 58, 48) if color_name != "red" else (88, 62, 54),
            outline=outline_rgb,
        )
        # Door
        door_w = bw * 0.22
        draw.rectangle(
            [cx_px - door_w * 0.5, y2 - bh * 0.30, cx_px + door_w * 0.5, y2],
            fill=(104, 68, 42),
            outline=outline_rgb,
        )
        # Windows
        win_col = (248, 228, 118) if backdrop_name == "night sky" else (168, 218, 246)
        win_sz = max(2.5, bw * 0.16)
        win_y = roof_bot + bh * 0.14
        draw.rectangle([x1 + bw * 0.16, win_y, x1 + bw * 0.16 + win_sz, win_y + win_sz], fill=win_col, outline=outline_rgb)
        draw.rectangle([x2 - bw * 0.16 - win_sz, win_y, x2 - bw * 0.16, win_y + win_sz], fill=win_col, outline=outline_rgb)

    elif cls_name == "tree":
        trunk_w = max(3.0, bw * 0.24)
        trunk_top = y1 + bh * 0.45
        draw.rectangle(
            [cx_px - trunk_w * 0.5, trunk_top, cx_px + trunk_w * 0.5, y2],
            fill=(112, 72, 42),
            outline=outline_rgb,
        )
        canopy_bot = y1 + bh * 0.66
        # Layered foliage crown
        draw.ellipse([x1, y1 + bh * 0.14, x2, canopy_bot], fill=dark_rgb, outline=outline_rgb)
        draw.ellipse(
            [x1 + bw * 0.12, y1, x2 - bw * 0.12, y1 + bh * 0.50],
            fill=main_rgb,
            outline=outline_rgb,
        )
        draw.ellipse(
            [x1 + bw * 0.24, y1 + bh * 0.08, x2 - bw * 0.24, y1 + bh * 0.36],
            fill=light_rgb,
        )

    elif cls_name == "boat":
        hull_top = y2 - bh * 0.36
        # Hull trapezoid
        draw.polygon(
            [
                (x1, hull_top),
                (x2, hull_top),
                (x2 - bw * 0.18, y2),
                (x1 + bw * 0.18, y2),
            ],
            fill=main_rgb,
            outline=outline_rgb,
        )
        # Mast
        draw.line([(cx_px, y1), (cx_px, hull_top)], fill=(86, 56, 36), width=2)
        # Sail
        sail_col = (246, 246, 240) if color_name != "white" else (244, 198, 66)
        draw.polygon(
            [
                (cx_px, y1),
                (x2 - bw * 0.10, hull_top - 2.0),
                (cx_px, hull_top - 2.0),
            ],
            fill=sail_col,
            outline=outline_rgb,
        )
        draw.polygon(
            [
                (cx_px - 1.0, y1 + bh * 0.12),
                (x1 + bw * 0.18, hull_top - 2.0),
                (cx_px - 1.0, hull_top - 2.0),
            ],
            fill=_darken(sail_col, 0.88),
            outline=outline_rgb,
        )

    elif cls_name == "plane":
        fus_y1 = cy_px - bh * 0.18
        fus_y2 = cy_px + bh * 0.18
        # Top and bottom swept wings
        draw.polygon(
            [
                (cx_px - bw * 0.12, fus_y1 + 1.0),
                (cx_px + bw * 0.12, fus_y1 + 1.0),
                (cx_px - bw * 0.02, y1),
                (cx_px - bw * 0.22, y1),
            ],
            fill=dark_rgb,
            outline=outline_rgb,
        )
        draw.polygon(
            [
                (cx_px - bw * 0.12, fus_y2 - 1.0),
                (cx_px + bw * 0.12, fus_y2 - 1.0),
                (cx_px - bw * 0.02, y2),
                (cx_px - bw * 0.22, y2),
            ],
            fill=dark_rgb,
            outline=outline_rgb,
        )
        # Tail fin
        draw.polygon(
            [
                (x1, y1 + bh * 0.15),
                (x1 + bw * 0.18, fus_y1),
                (x1 + bw * 0.04, fus_y1 + bh * 0.10),
            ],
            fill=light_rgb,
            outline=outline_rgb,
        )
        # Main fuselage
        draw.ellipse([x1, fus_y1, x2, fus_y2], fill=main_rgb, outline=outline_rgb)
        # Cockpit window
        draw.ellipse(
            [x2 - bw * 0.28, fus_y1 + 1.5, x2 - bw * 0.10, fus_y2 - 1.5],
            fill=(170, 224, 248),
        )

    elif cls_name == "flower":
        stem_x = cx_px
        head_cy = y1 + bh * 0.34
        # Stem
        draw.line([(stem_x, head_cy), (stem_x, y2)], fill=(48, 168, 64), width=max(2, int(bw * 0.12)))
        # Leaves
        leaf_y = y1 + bh * 0.66
        draw.ellipse([stem_x - bw * 0.38, leaf_y, stem_x, leaf_y + bh * 0.16], fill=(54, 184, 72), outline=outline_rgb)
        draw.ellipse([stem_x, leaf_y - bh * 0.06, stem_x + bw * 0.38, leaf_y + bh * 0.10], fill=(54, 184, 72), outline=outline_rgb)
        # Petals around center
        petal_r = max(2.5, bw * 0.22)
        orbit = bw * 0.24
        for angle_deg in (0, 60, 120, 180, 240, 300):
            rad = np.deg2rad(angle_deg)
            px = stem_x + np.cos(rad) * orbit
            py = head_cy + np.sin(rad) * orbit
            draw.ellipse(
                [px - petal_r, py - petal_r, px + petal_r, py + petal_r],
                fill=main_rgb,
                outline=outline_rgb,
            )
        # Center disk
        cen_r = max(2.5, bw * 0.18)
        center_col = (248, 210, 48) if color_name != "yellow" else (232, 112, 36)
        draw.ellipse(
            [stem_x - cen_r, head_cy - cen_r, stem_x + cen_r, head_cy + cen_r],
            fill=center_col,
            outline=outline_rgb,
        )

    # Downsample 64x64 -> 32x32 with bilinear anti-aliasing + tiny pixel grain
    img_32 = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    arr_32 = np.asarray(img_32, dtype=np.float64)
    noise = rng.normal(0.0, 2.2, size=arr_32.shape)
    rgb_uint8 = np.clip(arr_32 + noise, 0, 255).astype(np.uint8)

    prep = preprocess_rgb_array(rgb_uint8)
    bbox_norm = np.array(normalize_bbox(x1, y1, x2, y2, canvas_sz, canvas_sz), dtype=np.float64)

    cx, cy, w_n, h_n = bbox_norm
    area = float(w_n * h_n)
    if area < 0.075:
        size_word = "small"
    elif area < 0.140:
        size_word = "medium"
    else:
        size_word = "large"

    v_pos = "upper" if cy < 0.41 else ("lower" if cy > 0.59 else "middle")
    h_pos = "left" if cx < 0.41 else ("right" if cx > 0.59 else "center")

    context_map = {
        "car": "on a road",
        "boat": "on calm water",
        "house": "on green grass",
        "tree": "on green grass",
        "flower": "on green grass",
        "plane": f"under a {backdrop_name}" if backdrop_name != "sunset backdrop" else "against a sunset backdrop",
    }
    caption = f"a {size_word} {color_name} {cls_name} in the {v_pos} {h_pos} {context_map[cls_name]}"

    return SceneSample(
        sample_id=sample_id,
        rgb_uint8=prep["rgb_uint8"],
        model_chw=prep["model_chw"],
        class_idx=cls_idx,
        class_name=cls_name,
        bbox=bbox_norm,
        caption=caption,
        color_name=color_name,
        size_name=size_word,
        backdrop_name=backdrop_name,
    )


class SyntheticDataset:
    """Generates balanced train/val datasets plus supports user-added custom samples."""

    def __init__(
        self,
        num_train: int = 360,
        num_val: int = 90,
        max_seq_len: int = 14,
        seed: int = 777,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.rng = np.random.default_rng(seed)
        self.train_samples: list[SceneSample] = []
        self.val_samples: list[SceneSample] = []

        self._populate(num_train, num_val)
        all_captions = [s.caption for s in self.train_samples + self.val_samples]
        self.vocab = Vocabulary.build_from_captions(all_captions)
        self._rebuild_arrays()

    def _populate(self, num_train: int, num_val: int) -> None:
        size_cycle = ["small", "medium", "large"]
        for i in range(num_train):
            cls = SCENE_CLASSES[i % len(SCENE_CLASSES)]
            sb = size_cycle[(i // len(SCENE_CLASSES)) % len(size_cycle)]
            self.train_samples.append(
                generate_scene_sample(
                    f"train_{i:04d}",
                    class_name=cls,
                    size_bucket=sb,
                    rng=self.rng,
                )
            )
        for i in range(num_val):
            cls = SCENE_CLASSES[i % len(SCENE_CLASSES)]
            sb = size_cycle[(i // len(SCENE_CLASSES)) % len(size_cycle)]
            self.val_samples.append(
                generate_scene_sample(
                    f"val_{i:04d}",
                    class_name=cls,
                    size_bucket=sb,
                    rng=self.rng,
                )
            )

    def _rebuild_arrays(self) -> None:
        self.train_images = np.stack([s.model_chw for s in self.train_samples], axis=0)
        self.train_classes = np.array([s.class_idx for s in self.train_samples], dtype=np.int64)
        self.train_boxes = np.stack([s.bbox for s in self.train_samples], axis=0)
        tr_in, tr_tg = zip(
            *[self.vocab.encode_caption(s.caption, self.max_seq_len) for s in self.train_samples]
        )
        self.train_cap_in = np.stack(tr_in, axis=0)
        self.train_cap_tg = np.stack(tr_tg, axis=0)

        self.val_images = np.stack([s.model_chw for s in self.val_samples], axis=0)
        self.val_classes = np.array([s.class_idx for s in self.val_samples], dtype=np.int64)
        self.val_boxes = np.stack([s.bbox for s in self.val_samples], axis=0)
        va_in, va_tg = zip(
            *[self.vocab.encode_caption(s.caption, self.max_seq_len) for s in self.val_samples]
        )
        self.val_cap_in = np.stack(va_in, axis=0)
        self.val_cap_tg = np.stack(va_tg, axis=0)

    def add_custom_sample(
        self,
        rgb_uint8: np.ndarray,
        class_name: str,
        bbox: list[float],
        caption: str,
    ) -> SceneSample:
        if class_name not in SCENE_CLASSES:
            raise ValueError(f"Unknown class '{class_name}'. Expected one of {SCENE_CLASSES}")
        prep = preprocess_rgb_array(rgb_uint8)
        sample = SceneSample(
            sample_id=f"custom_{len(self.train_samples):04d}",
            rgb_uint8=prep["rgb_uint8"],
            model_chw=prep["model_chw"],
            class_idx=SCENE_CLASSES.index(class_name),
            class_name=class_name,
            bbox=np.clip(np.array(bbox, dtype=np.float64), 0.0, 1.0),
            caption=caption.strip().lower(),
            color_name="custom",
            size_name="custom",
            backdrop_name="custom",
            is_custom=True,
        )
        # Keep closed vocabulary dimension aligned with model weights; unseen words map to <UNK>.
        self.train_samples.append(sample)
        self._rebuild_arrays()
        return sample
