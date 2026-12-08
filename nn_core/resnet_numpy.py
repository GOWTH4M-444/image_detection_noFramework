"""Pure-NumPy ResNet18 forward feature extractor & Class Activation Map (CAM) localizer.

Executes all 2D convolutions, BatchNorm, ReLU, MaxPool, residual skip connections,
and Global Average Pooling using pure NumPy array math—zero PyTorch or TensorFlow imports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image

from .math_ops import softmax


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def preprocess_224(pil_img: Image.Image) -> dict[str, Any]:
    """Fix EXIF rotation, resize to 224x224 RGB, and normalize with ImageNet channel stats."""
    from PIL import ImageOps

    rgb_img = ImageOps.exif_transpose(pil_img).convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    rgb_uint8 = np.asarray(rgb_img, dtype=np.uint8)
    unit_chw = (rgb_uint8.astype(np.float32) / 255.0).transpose(2, 0, 1)
    norm_chw = (unit_chw - IMAGENET_MEAN) / IMAGENET_STD
    return {
        "rgb_uint8": rgb_uint8,
        "unit_chw": unit_chw,
        "model_batch": norm_chw[None, ...],
    }


def generate_image_crops(
    pil_img: Image.Image,
    bbox: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Build multi-view crops (full, flip, box crop, box flip, center crop) for robust few-shot learning."""
    rgb = pil_img.convert("RGB")
    w, h = rgb.size
    views: list[dict[str, Any]] = []

    def _add(img_obj: Image.Image, box_norm: list[float], tag: str) -> None:
        views.append({"prep": preprocess_224(img_obj), "bbox": box_norm, "tag": tag})

    base_box = list(bbox) if bbox is not None else [0.5, 0.5, 0.7, 0.7]
    _add(rgb, base_box, "full")

    flip_box = [1.0 - base_box[0], base_box[1], base_box[2], base_box[3]]
    _add(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT), flip_box, "flip")

    # Tight object-focused crop around user bbox (with 15% margin)
    cx, cy, bw, bh = base_box
    pad_w = max(bw * 1.30, 0.35)
    pad_h = max(bh * 1.30, 0.35)
    x1 = max(0, int((cx - pad_w * 0.5) * w))
    y1 = max(0, int((cy - pad_h * 0.5) * h))
    x2 = min(w, int((cx + pad_w * 0.5) * w))
    y2 = min(h, int((cy + pad_h * 0.5) * h))
    if (x2 - x1) >= 16 and (y2 - y1) >= 16:
        crop_img = rgb.crop((x1, y1, x2, y2))
        crop_w_norm = float(np.clip((bw * w) / max(1, x2 - x1), 0.25, 0.92))
        crop_h_norm = float(np.clip((bh * h) / max(1, y2 - y1), 0.25, 0.92))
        _add(crop_img, [0.5, 0.5, crop_w_norm, crop_h_norm], "box_crop")
        _add(
            crop_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
            [0.5, 0.5, crop_w_norm, crop_h_norm],
            "box_crop_flip",
        )

    # 85% center zoom crop
    mx = int(w * 0.075)
    my = int(h * 0.075)
    if (w - 2 * mx) >= 16 and (h - 2 * my) >= 16:
        zoom_img = rgb.crop((mx, my, w - mx, h - my))
        _add(zoom_img, [float(np.clip(cx, 0.15, 0.85)), float(np.clip(cy, 0.15, 0.85)), float(np.clip(bw * 1.15, 0.2, 0.95)), float(np.clip(bh * 1.15, 0.2, 0.95))], "center_zoom")

    return views


def _fold_conv_bn(
    w: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    mean: np.ndarray,
    var: np.ndarray,
    eps: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Algebraically fold BatchNorm into Conv weights & bias: y = scale * (W*x - mean) + beta."""
    scale = (gamma / np.sqrt(var + eps)).astype(np.float32)
    w_folded = w * scale[:, None, None, None]
    b_folded = (beta - mean * scale).astype(np.float32)
    return w_folded, b_folded


def _conv2d_f32(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Explicit pure-NumPy Conv2D via im2col matrix multiplication."""
    n, c_in, h, w_in = x.shape
    c_out, _, kh, kw = w.shape
    out_h = (h + 2 * padding - kh) // stride + 1
    out_w = (w_in + 2 * padding - kw) // stride + 1

    if kh == 1 and kw == 1 and padding == 0:
        x_s = x[:, :, ::stride, ::stride].reshape(n, c_in, out_h * out_w)
        w_2d = w.reshape(c_out, c_in)
        out = np.einsum("oc,ncl->nol", w_2d, x_s, optimize=True) + b[None, :, None]
        return out.reshape(n, c_out, out_h, out_w)

    if padding > 0:
        x_pad = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        x_pad = x

    cols = np.empty((n, c_in, kh, kw, out_h, out_w), dtype=np.float32)
    for ky in range(kh):
        ky_max = ky + stride * out_h
        for kx in range(kw):
            kx_max = kx + stride * out_w
            cols[:, :, ky, kx, :, :] = x_pad[:, :, ky:ky_max:stride, kx:kx_max:stride]

    cols_2d = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n * out_h * out_w, c_in * kh * kw)
    w_col = w.reshape(c_out, -1)
    out_2d = cols_2d @ w_col.T + b[None, :]
    return out_2d.reshape(n, out_h, out_w, c_out).transpose(0, 3, 1, 2)


def _maxpool_3x3_s2_p1(x: np.ndarray) -> np.ndarray:
    n, c, h, w = x.shape
    out_h = (h + 2 - 3) // 2 + 1
    out_w = (w + 2 - 3) // 2 + 1
    x_pad = np.pad(
        x,
        ((0, 0), (0, 0), (1, 1), (1, 1)),
        mode="constant",
        constant_values=-1e9,
    )
    windows = np.empty((n, c, 9, out_h, out_w), dtype=np.float32)
    idx = 0
    for ky in range(3):
        ky_max = ky + 2 * out_h
        for kx in range(3):
            kx_max = kx + 2 * out_w
            windows[:, :, idx, :, :] = x_pad[:, :, ky:ky_max:2, kx:kx_max:2]
            idx += 1
    return np.max(windows, axis=2)


class PureNumpyResNet18:
    """Standalone ResNet18 encoder running entirely in pure NumPy."""

    def __init__(self, weights_path: str | Path, classes_path: str | Path) -> None:
        raw = np.load(weights_path)
        self.categories: list[str] = json.loads(Path(classes_path).read_text(encoding="utf-8"))

        # Stem conv1 + bn1
        self.conv1_raw_w = raw["conv1.weight"].astype(np.float32)
        self.conv1_w, self.conv1_b = _fold_conv_bn(
            raw["conv1.weight"],
            raw["bn1.weight"],
            raw["bn1.bias"],
            raw["bn1.running_mean"],
            raw["bn1.running_var"],
        )

        # Residual stages 1..4 (2 BasicBlocks each)
        self.stages: list[list[dict[str, Any]]] = []
        for layer_idx in range(1, 5):
            blocks = []
            for block_idx in (0, 1):
                prefix = f"layer{layer_idx}.{block_idx}"
                w1, b1 = _fold_conv_bn(
                    raw[f"{prefix}.conv1.weight"],
                    raw[f"{prefix}.bn1.weight"],
                    raw[f"{prefix}.bn1.bias"],
                    raw[f"{prefix}.bn1.running_mean"],
                    raw[f"{prefix}.bn1.running_var"],
                )
                w2, b2 = _fold_conv_bn(
                    raw[f"{prefix}.conv2.weight"],
                    raw[f"{prefix}.bn2.weight"],
                    raw[f"{prefix}.bn2.bias"],
                    raw[f"{prefix}.bn2.running_mean"],
                    raw[f"{prefix}.bn2.running_var"],
                )
                stride1 = 2 if (layer_idx > 1 and block_idx == 0) else 1
                ds = None
                if f"{prefix}.downsample.0.weight" in raw:
                    ds_w, ds_b = _fold_conv_bn(
                        raw[f"{prefix}.downsample.0.weight"],
                        raw[f"{prefix}.downsample.1.weight"],
                        raw[f"{prefix}.downsample.1.bias"],
                        raw[f"{prefix}.downsample.1.running_mean"],
                        raw[f"{prefix}.downsample.1.running_var"],
                    )
                    ds = (ds_w, ds_b, stride1)
                blocks.append(
                    {
                        "w1": w1,
                        "b1": b1,
                        "stride1": stride1,
                        "w2": w2,
                        "b2": b2,
                        "downsample": ds,
                    }
                )
            self.stages.append(blocks)

        self.fc_w = raw["fc.weight"].astype(np.float32)  # (1000, 512)
        self.fc_b = raw["fc.bias"].astype(np.float32)    # (1000,)

    def extract_features(self, batch_224: np.ndarray) -> dict[str, Any]:
        """Forward pass returning stem maps, 7x7 spatial map, 512D embedding, and ImageNet predictions."""
        x = _conv2d_f32(batch_224.astype(np.float32), self.conv1_w, self.conv1_b, stride=2, padding=3)
        x = np.maximum(x, 0.0)
        conv1_maps = x[0]  # (64, 112, 112)

        x = _maxpool_3x3_s2_p1(x)

        stage_outputs: list[np.ndarray] = []
        for blocks in self.stages:
            for blk in blocks:
                identity = x
                out = _conv2d_f32(x, blk["w1"], blk["b1"], stride=blk["stride1"], padding=1)
                out = np.maximum(out, 0.0)
                out = _conv2d_f32(out, blk["w2"], blk["b2"], stride=1, padding=1)
                if blk["downsample"] is not None:
                    ds_w, ds_b, ds_s = blk["downsample"]
                    identity = _conv2d_f32(x, ds_w, ds_b, stride=ds_s, padding=0)
                x = np.maximum(out + identity, 0.0)
            stage_outputs.append(x[0])

        spatial_7x7 = x[0]  # (512, 7, 7)
        embedding_512 = np.mean(spatial_7x7, axis=(1, 2)).astype(np.float64)  # (512,)

        logits = (embedding_512 @ self.fc_w.T + self.fc_b).astype(np.float64)
        probs = softmax(logits, axis=-1)

        return {
            "conv1_maps": conv1_maps,
            "stage_outputs": stage_outputs,
            "spatial_7x7": spatial_7x7,
            "embedding_512": embedding_512,
            "imagenet_logits": logits,
            "imagenet_probs": probs,
        }

    def compute_cam_and_bbox(
        self,
        spatial_7x7: np.ndarray,
        channel_weights: np.ndarray,
    ) -> tuple[np.ndarray, list[float]]:
        """Compute Class Activation Map (CAM) over 7x7 features and tight localization box."""
        cam_7 = np.tensordot(channel_weights.astype(np.float64), spatial_7x7.astype(np.float64), axes=([0], [0]))
        cam_7 = np.maximum(cam_7, 0.0)
        cmax = float(np.max(cam_7))
        if cmax > 1e-12:
            cam_7 = cam_7 / cmax

        # Smooth bilinear upsample 7x7 -> 64x64 for crisp heatmap & box coordinates
        cam_img = Image.fromarray((np.clip(cam_7, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
        cam_64 = np.asarray(cam_img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0

        mask = cam_64 >= 0.42
        if int(np.sum(mask)) < 16:
            mask = cam_64 >= float(np.percentile(cam_64, 78))

        ys, xs = np.where(mask)
        if ys.size == 0:
            bbox = [0.5, 0.5, 0.6, 0.6]
        else:
            x1 = float(np.min(xs)) / 64.0
            y1 = float(np.min(ys)) / 64.0
            x2 = float(np.max(xs) + 1) / 64.0
            y2 = float(np.max(ys) + 1) / 64.0
            cx = float(np.clip((x1 + x2) * 0.5, 0.05, 0.95))
            cy = float(np.clip((y1 + y2) * 0.5, 0.05, 0.95))
            bw = float(np.clip(x2 - x1, 0.16, 0.94))
            bh = float(np.clip(y2 - y1, 0.16, 0.94))
            bbox = [cx, cy, bw, bh]

        return cam_64, bbox

    def generate_spatial_proposals(self, spatial_7x7: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pool overlapping sub-windows directly from (512, 7, 7) features for multi-object scan.

        Returns:
            embeddings: (N_proposals, 512) float64
            spatials:   (N_proposals, 49) float64 localized energy masked to window
            boxes:      (N_proposals, 4) float64 normalized [cx, cy, w, h]
        """
        embs: list[np.ndarray] = []
        spats: list[np.ndarray] = []
        boxes: list[list[float]] = []

        full_energy = np.mean(np.maximum(spatial_7x7, 0.0), axis=0).astype(np.float64)
        e_max = float(np.max(full_energy)) + 1e-12
        full_energy_norm = full_energy / e_max

        # Windows: 3x3 (step 2 -> 9), 4x4 (step 1/3 -> 9), 5x5 (step 2 -> 4), and 7x7 (full)
        grid_specs = [
            (3, [0, 2, 4]),
            (4, [0, 1, 3]),
            (5, [0, 2]),
            (7, [0]),
        ]
        for win, starts in grid_specs:
            for y1 in starts:
                for x1 in starts:
                    y2 = min(7, y1 + win)
                    x2 = min(7, x1 + win)
                    patch = spatial_7x7[:, y1:y2, x1:x2]
                    emb = np.mean(patch, axis=(1, 2)).astype(np.float64)
                    mask = np.zeros((7, 7), dtype=np.float64)
                    mask[y1:y2, x1:x2] = full_energy_norm[y1:y2, x1:x2]
                    sp = mask.reshape(-1)
                    sp_m = float(np.max(sp))
                    if sp_m > 1e-12:
                        sp = sp / sp_m

                    cx = (x1 + x2) / 14.0
                    cy = (y1 + y2) / 14.0
                    bw = (x2 - x1) / 7.0
                    bh = (y2 - y1) / 7.0
                    embs.append(emb)
                    spats.append(sp)
                    boxes.append([cx, cy, bw, bh])

        return (
            np.stack(embs, axis=0),
            np.stack(spats, axis=0),
            np.array(boxes, dtype=np.float64),
        )

    def detect_multi_objects_general(
        self,
        spatial_7x7: np.ndarray,
        score_threshold: float = 0.42,
        max_detections: int = 4,
    ) -> list[dict[str, Any]]:
        """Scan 7x7 spatial proposals across 1,000 ImageNet classes + pure-math NMS."""
        from .math_ops import compute_iou as _compute_iou
        from .math_ops import non_max_suppression

        embs, _, prop_boxes = self.generate_spatial_proposals(spatial_7x7)
        logits = (embs @ self.fc_w.T + self.fc_b).astype(np.float64)
        probs = softmax(logits, axis=-1)

        top_cls = np.argmax(probs, axis=-1)
        top_scores = probs[np.arange(probs.shape[0]), top_cls]

        keep_mask = top_scores >= score_threshold
        if not np.any(keep_mask):
            best_idx = int(np.argmax(top_scores))
            keep_mask[best_idx] = True

        cand_boxes = prop_boxes[keep_mask]
        cand_scores = top_scores[keep_mask]
        cand_cls = top_cls[keep_mask]

        refined_boxes = cand_boxes.copy()
        for idx, (box, c_id) in enumerate(zip(cand_boxes, cand_cls)):
            _, cam_box = self.compute_cam_and_bbox(spatial_7x7, self.fc_w[int(c_id)])
            iou_pair = float(_compute_iou(box, np.array(cam_box))[0])
            if iou_pair >= 0.30:
                refined_boxes[idx] = np.array(
                    [
                        0.35 * box[0] + 0.65 * cam_box[0],
                        0.35 * box[1] + 0.65 * cam_box[1],
                        0.35 * box[2] + 0.65 * cam_box[2],
                        0.35 * box[3] + 0.65 * cam_box[3],
                    ],
                    dtype=np.float64,
                )

        kept_indices = non_max_suppression(
            refined_boxes,
            cand_scores,
            class_ids=cand_cls,
            iou_threshold=0.35,
            cross_class_iou=0.45,
            one_per_class=True,
            max_detections=max_detections,
        )

        detections: list[dict[str, Any]] = []
        for k in kept_indices:
            bx = refined_boxes[k]
            c_idx = int(cand_cls[k])
            detections.append(
                {
                    "class_name": self.categories[c_idx],
                    "confidence": round(float(cand_scores[k]), 4),
                    "bbox": {
                        "cx": round(float(bx[0]), 4),
                        "cy": round(float(bx[1]), 4),
                        "w": round(float(bx[2]), 4),
                        "h": round(float(bx[3]), 4),
                    },
                }
            )
        return detections
