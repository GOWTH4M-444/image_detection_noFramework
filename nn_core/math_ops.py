"""Pure-math numerical primitives for convolutions, activations, losses, and metrics.

All operations use raw NumPy arrays and explicit mathematical formulas—no PyTorch,
TensorFlow, Keras, or automatic differentiation libraries.
"""

from __future__ import annotations

import math
import numpy as np


def he_init(shape: tuple[int, ...], fan_in: int, rng: np.random.Generator) -> np.ndarray:
    """He (Kaiming) normal initialization for ReLU/LeakyReLU layers: std = sqrt(2 / fan_in)."""
    std = math.sqrt(2.0 / max(1, fan_in))
    return (rng.standard_normal(shape) * std).astype(np.float64)


def xavier_init(shape: tuple[int, ...], fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """Xavier (Glorot) normal initialization for Sigmoid/Tanh/Softmax layers."""
    std = math.sqrt(2.0 / max(1, fan_in + fan_out))
    return (rng.standard_normal(shape) * std).astype(np.float64)


def im2col(
    x: np.ndarray,
    kernel_h: int,
    kernel_w: int,
    stride: int = 1,
    padding: int = 0,
) -> tuple[np.ndarray, int, int]:
    """Unfold 4D tensor (B, C, H, W) into 2D column patches for explicit matrix Conv2D.

    Returns:
        cols: shape (B * out_h * out_w, C * kernel_h * kernel_w)
        out_h: output height
        out_w: output width
    """
    b, c, h, w = x.shape
    out_h = (h + 2 * padding - kernel_h) // stride + 1
    out_w = (w + 2 * padding - kernel_w) // stride + 1

    if padding > 0:
        x_padded = np.pad(
            x,
            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
            mode="constant",
            constant_values=0.0,
        )
    else:
        x_padded = x

    # Explicit strided window extraction using array slicing over kernel offsets
    cols = np.empty((b, c, kernel_h, kernel_w, out_h, out_w), dtype=np.float64)
    for ky in range(kernel_h):
        ky_max = ky + stride * out_h
        for kx in range(kernel_w):
            kx_max = kx + stride * out_w
            cols[:, :, ky, kx, :, :] = x_padded[:, :, ky:ky_max:stride, kx:kx_max:stride]

    # Reshape to (B * out_h * out_w, C * kernel_h * kernel_w)
    cols_2d = cols.transpose(0, 4, 5, 1, 2, 3).reshape(b * out_h * out_w, c * kernel_h * kernel_w)
    return cols_2d, out_h, out_w


def col2im(
    cols_2d: np.ndarray,
    x_shape: tuple[int, int, int, int],
    kernel_h: int,
    kernel_w: int,
    stride: int = 1,
    padding: int = 0,
) -> np.ndarray:
    """Fold 2D patch gradients back into 4D image tensor gradients (B, C, H, W)."""
    b, c, h, w = x_shape
    out_h = (h + 2 * padding - kernel_h) // stride + 1
    out_w = (w + 2 * padding - kernel_w) // stride + 1

    cols = cols_2d.reshape(b, out_h, out_w, c, kernel_h, kernel_w).transpose(0, 3, 4, 5, 1, 2)
    h_pad = h + 2 * padding
    w_pad = w + 2 * padding
    dx_padded = np.zeros((b, c, h_pad, w_pad), dtype=np.float64)

    for ky in range(kernel_h):
        ky_max = ky + stride * out_h
        for kx in range(kernel_w):
            kx_max = kx + stride * out_w
            dx_padded[:, :, ky:ky_max:stride, kx:kx_max:stride] += cols[:, :, ky, kx, :, :]

    if padding > 0:
        return dx_padded[:, :, padding:-padding, padding:-padding]
    return dx_padded


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation: 1 / (1 + exp(-z))."""
    z_clipped = np.clip(z, -60.0, 60.0)
    pos_mask = z_clipped >= 0
    out = np.empty_like(z_clipped, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z_clipped[pos_mask]))
    exp_neg = np.exp(z_clipped[~pos_mask])
    out[~pos_mask] = exp_neg / (1.0 + exp_neg)
    return out


def softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax: exp(z - max(z)) / sum(exp(z - max(z)))."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)


def cross_entropy_with_logits(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute mean cross-entropy loss and exact analytical gradient w.r.t. logits.

    Args:
        logits: (N, C) raw scores
        targets: (N,) integer class indices
        mask: optional (N,) float mask (1.0 for active tokens, 0.0 for <PAD>)

    Returns:
        loss: scalar float
        d_logits: (N, C) gradient dL/d_logits
        probs: (N, C) softmax probabilities
    """
    n = logits.shape[0]
    probs = softmax(logits, axis=-1)
    eps = 1e-12
    target_probs = np.clip(probs[np.arange(n), targets], eps, 1.0)
    per_sample_loss = -np.log(target_probs)

    d_logits = probs.copy()
    d_logits[np.arange(n), targets] -= 1.0

    if mask is not None:
        mask_f = mask.astype(np.float64)
        denom = max(float(np.sum(mask_f)), 1.0)
        loss = float(np.sum(per_sample_loss * mask_f) / denom)
        d_logits = (d_logits * mask_f[:, None]) / denom
    else:
        loss = float(np.mean(per_sample_loss))
        d_logits /= float(max(n, 1))

    return loss, d_logits, probs


def smooth_l1_loss(
    preds: np.ndarray,
    targets: np.ndarray,
    beta: float = 0.1,
) -> tuple[float, np.ndarray]:
    """Smooth L1 (Huber) loss for stable bounding box regression.

    L(d) = 0.5 * d^2 / beta       if |d| < beta
         = |d| - 0.5 * beta       otherwise
    Averaged over all elements (B * 4).
    """
    diff = preds - targets
    abs_diff = np.abs(diff)
    quad_mask = abs_diff < beta

    loss_arr = np.where(
        quad_mask,
        0.5 * (diff ** 2) / beta,
        abs_diff - 0.5 * beta,
    )
    total_elems = float(max(preds.size, 1))
    loss = float(np.sum(loss_arr) / total_elems)

    d_preds = np.where(
        quad_mask,
        diff / beta,
        np.sign(diff),
    ) / total_elems

    return loss, d_preds


def compute_iou(pred_boxes: np.ndarray, target_boxes: np.ndarray) -> np.ndarray:
    """Compute Intersection over Union (IoU) for normalized [cx, cy, w, h] boxes.

    Args:
        pred_boxes: (B, 4) or (4,)
        target_boxes: (B, 4) or (4,)

    Returns:
        ious: (B,) array of IoU values in [0.0, 1.0]
    """
    pred = np.atleast_2d(pred_boxes)
    targ = np.atleast_2d(target_boxes)

    px1 = pred[:, 0] - 0.5 * pred[:, 2]
    py1 = pred[:, 1] - 0.5 * pred[:, 3]
    px2 = pred[:, 0] + 0.5 * pred[:, 2]
    py2 = pred[:, 1] + 0.5 * pred[:, 3]

    tx1 = targ[:, 0] - 0.5 * targ[:, 2]
    ty1 = targ[:, 1] - 0.5 * targ[:, 3]
    tx2 = targ[:, 0] + 0.5 * targ[:, 2]
    ty2 = targ[:, 1] + 0.5 * targ[:, 3]

    ix1 = np.maximum(px1, tx1)
    iy1 = np.maximum(py1, ty1)
    ix2 = np.minimum(px2, tx2)
    iy2 = np.minimum(py2, ty2)

    inter_w = np.maximum(0.0, ix2 - ix1)
    inter_h = np.maximum(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h

    p_area = np.maximum(0.0, px2 - px1) * np.maximum(0.0, py2 - py1)
    t_area = np.maximum(0.0, tx2 - tx1) * np.maximum(0.0, ty2 - ty1)
    union_area = np.maximum(p_area + t_area - inter_area, 1e-12)

    return inter_area / union_area


def clip_gradients(grads: list[np.ndarray], max_norm: float = 5.0) -> float:
    """Global L2 norm gradient clipping to keep pure-math BPTT & Conv gradients bounded."""
    sq_sum = 0.0
    for g in grads:
        sq_sum += float(np.sum(g * g))
    total_norm = math.sqrt(sq_sum)
    if total_norm > max_norm and total_norm > 0.0:
        scale = max_norm / total_norm
        for g in grads:
            g *= scale
    return total_norm


def non_max_suppression(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray | None = None,
    iou_threshold: float = 0.35,
    cross_class_iou: float = 0.45,
    max_detections: int = 5,
    same_class_ioa: float = 0.35,
    one_per_class: bool = False,
) -> list[int]:
    """Pure-math greedy NMS with containment (IoA) suppression for clean multi-object boxes."""
    if boxes.shape[0] == 0:
        return []
    areas = np.maximum(1e-6, boxes[:, 2] * boxes[:, 3])
    rank_scores = scores + 0.22 * np.sqrt(np.clip(areas, 0.0, 1.0))
    order = np.argsort(rank_scores)[::-1]
    kept: list[int] = []

    while order.size > 0 and len(kept) < max_detections:
        idx = int(order[0])
        kept.append(idx)
        if order.size == 1:
            break
        rest = order[1:]
        ref = np.repeat(boxes[idx : idx + 1], rest.size, axis=0)
        ious = compute_iou(ref, boxes[rest])

        px1, py1 = boxes[idx, 0] - 0.5 * boxes[idx, 2], boxes[idx, 1] - 0.5 * boxes[idx, 3]
        px2, py2 = boxes[idx, 0] + 0.5 * boxes[idx, 2], boxes[idx, 1] + 0.5 * boxes[idx, 3]
        rx1, ry1 = boxes[rest, 0] - 0.5 * boxes[rest, 2], boxes[rest, 1] - 0.5 * boxes[rest, 3]
        rx2, ry2 = boxes[rest, 0] + 0.5 * boxes[rest, 2], boxes[rest, 1] + 0.5 * boxes[rest, 3]
        inter = np.maximum(0.0, np.minimum(px2, rx2) - np.maximum(px1, rx1)) * np.maximum(
            0.0, np.minimum(py2, ry2) - np.maximum(py1, ry1)
        )
        ioas = inter / np.minimum(areas[idx], areas[rest])

        if class_ids is not None:
            same_cls = class_ids[rest] == class_ids[idx]
            if one_per_class:
                keep_mask = np.where(
                    same_cls,
                    False,
                    (ious <= cross_class_iou) & (ioas <= 0.55),
                )
            else:
                keep_mask = np.where(
                    same_cls,
                    (ious <= iou_threshold) & (ioas <= same_class_ioa),
                    (ious <= cross_class_iou) & (ioas <= 0.55),
                )
        else:
            keep_mask = (ious <= iou_threshold) & (ioas <= same_class_ioa)
        order = rest[keep_mask]

    return kept
