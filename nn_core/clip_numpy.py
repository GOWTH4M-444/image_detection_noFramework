"""Pure-NumPy CLIP ViT-B/32 Vision + Text + BPE Tokenizer + Patch Localization engine.

Implements Vision Transformer (12 blocks, 7x7 patches), Text Transformer (12 blocks,
causal self-attention), QuickGELU, LayerNorm, and pure-Python CLIP BPE tokenization
without importing PyTorch, TensorFlow, or HuggingFace Transformers.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
from pathlib import Path
import re
from typing import Any
import numpy as np
from PIL import Image, ImageOps

from .math_ops import compute_iou, non_max_suppression, softmax


CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)[:, None, None]
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)[:, None, None]

DEFAULT_CLIP_LABELS = [
    "bird", "dog", "cat", "horse", "cow", "sheep", "deer", "bear", "lion", "tiger",
    "elephant", "giraffe", "zebra", "monkey", "rabbit", "squirrel", "frog", "turtle",
    "fish", "butterfly", "duck", "owl", "eagle", "parrot", "swan", "penguin",
    "car", "truck", "bus", "motorcycle", "bicycle", "airplane", "helicopter", "boat", "train",
    "person", "man", "woman", "child", "face",
    "house", "building", "bridge", "street", "mountain", "beach", "ocean", "forest", "sky", "sunset",
    "tree", "flower", "rose", "grass", "plant", "fruit", "apple", "banana", "orange", "pizza",
    "coffee cup", "bottle", "glass", "plate", "cake", "bread",
    "laptop", "phone", "keyboard", "monitor", "camera", "watch", "clock", "book",
    "chair", "table", "bed", "sofa", "lamp", "shoe", "hat", "backpack", "glasses", "guitar",
]


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _get_pairs(word: tuple[str, ...]) -> set[tuple[str, str]]:
    return {(word[i], word[i + 1]) for i in range(len(word) - 1)}


class PurePythonCLIPTokenizer:
    """CLIP BPE tokenizer implemented using only Python stdlib."""

    def __init__(self, vocab_path: str | Path, merges_path: str | Path) -> None:
        self.encoder: dict[str, int] = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
        self.byte_encoder = _bytes_to_unicode()
        merges_lines = Path(merges_path).read_text(encoding="utf-8").splitlines()
        merges_lines = merges_lines[1 : 49152 - 256 - 2 + 1]
        merges = [tuple(line.split()) for line in merges_lines if line.strip()]
        self.bpe_ranks = {pair: i for i, pair in enumerate(merges)}
        self.start_id = self.encoder["<|startoftext|>"]
        self.end_id = self.encoder["<|endoftext|>"]
        self.pattern = re.compile(
            r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[A-Za-z]+|[0-9]|[^\sA-Za-z0-9]+",
            re.IGNORECASE,
        )

    @lru_cache(maxsize=8192)
    def _bpe(self, token: str) -> tuple[str, ...]:
        if len(token) <= 1:
            return (token + "</w>",)
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = _get_pairs(word)
        if not pairs:
            return (token + "</w>",)

        while True:
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 10**9))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word: list[str] = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = _get_pairs(word)
        return word

    def encode(self, text: str, context_length: int = 77) -> tuple[np.ndarray, int]:
        clean = " ".join(text.strip().lower().split())
        tokens: list[int] = [self.start_id]
        for match in self.pattern.findall(clean):
            utf8_bytes = "".join(self.byte_encoder[b] for b in match.encode("utf-8"))
            for bpe_tok in self._bpe(utf8_bytes):
                if bpe_tok in self.encoder:
                    tokens.append(self.encoder[bpe_tok])

        tokens = tokens[: context_length - 1]
        eos_pos = len(tokens)
        tokens.append(self.end_id)
        arr = np.zeros((context_length,), dtype=np.int64)
        arr[: len(tokens)] = tokens
        return arr, eos_pos


def preprocess_clip_224(pil_img: Image.Image, preserve_aspect: bool = False) -> dict[str, Any]:
    """Fix EXIF orientation, prepare 224x224 RGB image, and apply CLIP channel normalization."""
    transposed = ImageOps.exif_transpose(pil_img).convert("RGB")
    if preserve_aspect:
        # Pad with median edge tone so no aspect distortion or edge cropping occurs
        edge_arr = np.asarray(transposed.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.uint8)
        bg_med = tuple(int(v) for v in np.median(edge_arr.reshape(-1, 3), axis=0))
        rgb_img = ImageOps.pad(transposed, (224, 224), method=Image.Resampling.BILINEAR, color=bg_med)
    else:
        rgb_img = transposed.resize((224, 224), Image.Resampling.BILINEAR)

    rgb_uint8 = np.asarray(rgb_img, dtype=np.uint8)
    unit_chw = (rgb_uint8.astype(np.float32) / 255.0).transpose(2, 0, 1)
    norm_chw = (unit_chw - CLIP_MEAN) / CLIP_STD
    return {
        "rgb_uint8": rgb_uint8,
        "unit_chw": unit_chw,
        "model_batch": norm_chw[None, ...],
    }


def generate_clip_crops(
    pil_img: Image.Image,
    bbox: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Generate 5 multi-scale views for robust pure-math custom learning."""
    rgb = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = rgb.size
    views: list[dict[str, Any]] = []

    def _add(img_obj: Image.Image, box_norm: list[float], tag: str) -> None:
        views.append({"prep": preprocess_clip_224(img_obj), "bbox": box_norm, "tag": tag})

    base_box = list(bbox) if bbox is not None else [0.5, 0.5, 0.7, 0.7]
    _add(rgb, base_box, "full")

    flip_box = [1.0 - base_box[0], base_box[1], base_box[2], base_box[3]]
    _add(rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT), flip_box, "flip")

    cx, cy, bw, bh = base_box
    pad_w = max(bw * 1.30, 0.35)
    pad_h = max(bh * 1.30, 0.35)
    x1 = max(0, int((cx - pad_w * 0.5) * w))
    y1 = max(0, int((cy - pad_h * 0.5) * h))
    x2 = min(w, int((cx + pad_w * 0.5) * w))
    y2 = min(h, int((cy + pad_h * 0.5) * h))
    if (x2 - x1) >= 16 and (y2 - y1) >= 16:
        crop_img = rgb.crop((x1, y1, x2, y2))
        crop_w = float(np.clip((bw * w) / max(1, x2 - x1), 0.25, 0.92))
        crop_h = float(np.clip((bh * h) / max(1, y2 - y1), 0.25, 0.92))
        _add(crop_img, [0.5, 0.5, crop_w, crop_h], "box_crop")
        _add(
            crop_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT),
            [0.5, 0.5, crop_w, crop_h],
            "box_crop_flip",
        )

    mx = int(w * 0.075)
    my = int(h * 0.075)
    if (w - 2 * mx) >= 16 and (h - 2 * my) >= 16:
        zoom_img = rgb.crop((mx, my, w - mx, h - my))
        _add(
            zoom_img,
            [
                float(np.clip(cx, 0.15, 0.85)),
                float(np.clip(cy, 0.15, 0.85)),
                float(np.clip(bw * 1.15, 0.2, 0.95)),
                float(np.clip(bh * 1.15, 0.2, 0.95)),
            ],
            "center_zoom",
        )

    return views


def _layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def _quick_gelu(x: np.ndarray) -> np.ndarray:
    z = np.clip(1.702 * x, -50.0, 50.0)
    return x * (1.0 / (1.0 + np.exp(-z)))


class PureNumpyCLIP:
    """Standalone OpenAI CLIP ViT-B/32 Vision + Text encoder in pure NumPy."""

    def __init__(self, clip_dir: str | Path) -> None:
        cdir = Path(clip_dir)
        self.tokenizer = PurePythonCLIPTokenizer(cdir / "vocab.json", cdir / "merges.txt")
        raw = np.load(cdir / "clip_vit_b32.npz")
        self.w = {k: raw[k].astype(np.float32) for k in raw.files}

        self.logit_scale = float(np.exp(float(self.w["logit_scale"])))
        self.patch_w_col = self.w["vision_model.embeddings.patch_embedding.weight"].reshape(768, -1)  # (768, 3072)
        self.vision_proj = self.w["visual_projection.weight"]   # (512, 768)
        self.text_proj = self.w["text_projection.weight"]       # (512, 512)

        self._text_cache: dict[str, np.ndarray] = {}
        self.default_labels = list(DEFAULT_CLIP_LABELS)
        self._cache_file = cdir / "default_labels_cache.npz"
        if self._cache_file.exists():
            cached = np.load(self._cache_file)
            for k in cached.files:
                self._text_cache[k] = cached[k].astype(np.float64)

    def _attention_block(
        self,
        x: np.ndarray,
        prefix: str,
        num_heads: int,
        causal_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        seq_len, dim = x.shape
        head_dim = dim // num_heads

        # Pre-norm
        xn = _layer_norm(x, self.w[f"{prefix}.layer_norm1.weight"], self.w[f"{prefix}.layer_norm1.bias"])

        q = xn @ self.w[f"{prefix}.self_attn.q_proj.weight"].T + self.w[f"{prefix}.self_attn.q_proj.bias"]
        k = xn @ self.w[f"{prefix}.self_attn.k_proj.weight"].T + self.w[f"{prefix}.self_attn.k_proj.bias"]
        v = xn @ self.w[f"{prefix}.self_attn.v_proj.weight"].T + self.w[f"{prefix}.self_attn.v_proj.bias"]

        q = q.reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)
        k = k.reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)
        v = v.reshape(seq_len, num_heads, head_dim).transpose(1, 0, 2)

        scores = (q @ k.transpose(0, 2, 1)) / math.sqrt(head_dim)
        if causal_mask is not None:
            scores = scores + causal_mask[None, :, :]
        attn = softmax(scores, axis=-1)
        ctx = (attn @ v).transpose(1, 0, 2).reshape(seq_len, dim)
        proj = ctx @ self.w[f"{prefix}.self_attn.out_proj.weight"].T + self.w[f"{prefix}.self_attn.out_proj.bias"]
        x = x + proj

        # MLP
        xn2 = _layer_norm(x, self.w[f"{prefix}.layer_norm2.weight"], self.w[f"{prefix}.layer_norm2.bias"])
        h = _quick_gelu(xn2 @ self.w[f"{prefix}.mlp.fc1.weight"].T + self.w[f"{prefix}.mlp.fc1.bias"])
        mlp_out = h @ self.w[f"{prefix}.mlp.fc2.weight"].T + self.w[f"{prefix}.mlp.fc2.bias"]
        return x + mlp_out

    def encode_image(self, batch_224: np.ndarray) -> dict[str, Any]:
        """Encode (1, 3, 224, 224) image into 512D embedding, 7x7x512 patch features, and layer maps."""
        img = batch_224[0].astype(np.float32)  # (3, 224, 224)
        # Non-overlapping 32x32 patch projection -> (49, 768)
        patches = (
            img.reshape(3, 7, 32, 7, 32)
            .transpose(1, 3, 0, 2, 4)
            .reshape(49, 3 * 32 * 32)
        )
        patch_embeds = patches @ self.patch_w_col.T  # (49, 768)
        patch_maps_12 = patch_embeds.reshape(7, 7, 768).transpose(2, 0, 1)[:12]

        cls_tok = self.w["vision_model.embeddings.class_embedding"][None, :]
        x = np.concatenate([cls_tok, patch_embeds], axis=0)
        x = x + self.w["vision_model.embeddings.position_embedding.weight"]

        x = _layer_norm(
            x,
            self.w["vision_model.pre_layrnorm.weight"],
            self.w["vision_model.pre_layrnorm.bias"],
        )

        stage_maps: list[np.ndarray] = []
        for idx in range(12):
            x = self._attention_block(x, f"vision_model.encoder.layers.{idx}", num_heads=12)
            if idx in (2, 5, 8, 11):
                stage_maps.append(x[1:].reshape(7, 7, 768).transpose(2, 0, 1))

        # Project [CLS] token and all 49 spatial tokens into 512D CLIP multimodal space
        x_post = _layer_norm(
            x,
            self.w["vision_model.post_layernorm.weight"],
            self.w["vision_model.post_layernorm.bias"],
        )
        projected = (x_post @ self.vision_proj.T).astype(np.float64)  # (50, 512)
        cls_512 = projected[0]
        cls_512 = cls_512 / (float(np.linalg.norm(cls_512)) + 1e-12)

        patch_7x7_512 = projected[1:].reshape(7, 7, 512).transpose(2, 0, 1)  # (512, 7, 7)

        return {
            "embedding_512": cls_512,
            "spatial_7x7": patch_7x7_512,
            "patch_maps_12": patch_maps_12,
            "stage_outputs": stage_maps,
        }

    def encode_text(self, text: str) -> np.ndarray:
        """Encode any natural-language label or prompt into a normalized 512D CLIP vector."""
        key = text.strip().lower()
        if key in self._text_cache:
            return self._text_cache[key]

        ids_full, eos_pos = self.tokenizer.encode(key, context_length=77)
        # Truncate to eos_pos + 1: causal mask ensures tokens > eos_pos never affect x[eos_pos]
        seq_len = eos_pos + 1
        ids = ids_full[:seq_len]
        x = self.w["text_model.embeddings.token_embedding.weight"][ids]
        x = x + self.w["text_model.embeddings.position_embedding.weight"][:seq_len]

        causal = np.triu(np.full((seq_len, seq_len), -1e4, dtype=np.float32), k=1)
        for idx in range(12):
            x = self._attention_block(
                x, f"text_model.encoder.layers.{idx}", num_heads=8, causal_mask=causal
            )

        x = _layer_norm(
            x,
            self.w["text_model.final_layer_norm.weight"],
            self.w["text_model.final_layer_norm.bias"],
        )
        feat = (x[eos_pos] @ self.text_proj.T).astype(np.float64)
        feat = feat / (float(np.linalg.norm(feat)) + 1e-12)
        self._text_cache[key] = feat
        return feat

    def warm_and_save_default_cache(self) -> None:
        self.encode_labels(self.default_labels)
        if not self._cache_file.exists():
            np.savez(self._cache_file, **{k: v.astype(np.float32) for k, v in self._text_cache.items()})

    def encode_labels(self, labels: list[str]) -> np.ndarray:
        """Encode labels using prompt averaging ('a photo of a {label}') for zero-shot accuracy."""
        vecs = []
        for lbl in labels:
            clean = lbl.strip()
            v1 = self.encode_text(f"a photo of a {clean}")
            v2 = self.encode_text(f"a close-up photo of a {clean}")
            v = v1 + v2
            vecs.append(v / (float(np.linalg.norm(v)) + 1e-12))
        return np.stack(vecs, axis=0)

    def zero_shot_classify(
        self,
        embedding_512: np.ndarray,
        labels: list[str] | None = None,
    ) -> tuple[list[str], np.ndarray, np.ndarray]:
        lbls = labels if labels else self.default_labels
        txt_mat = self.encode_labels(lbls)  # (L, 512)
        raw_cos = txt_mat @ embedding_512
        logits = raw_cos * min(self.logit_scale, 100.0)
        probs = softmax(logits, axis=-1)
        return lbls, probs, txt_mat

    def compute_text_cam_and_bbox(
        self,
        spatial_7x7_512: np.ndarray,
        text_vec_512: np.ndarray,
    ) -> tuple[np.ndarray, list[float]]:
        """Localize where a text concept appears across the 7x7 spatial patch tokens."""
        norms = np.linalg.norm(spatial_7x7_512, axis=0, keepdims=True) + 1e-12
        patches_norm = spatial_7x7_512 / norms
        sim_7 = np.tensordot(text_vec_512, patches_norm, axes=([0], [0]))  # (7, 7)

        # Contrast relative to minimum patch similarity so foreground pops cleanly
        smin = float(np.min(sim_7))
        smax = float(np.max(sim_7))
        rel = (sim_7 - smin) / max(smax - smin, 1e-8)
        rel = np.power(np.clip(rel, 0.0, 1.0), 1.4)

        cam_img = Image.fromarray((rel * 255.0).astype(np.uint8), mode="L")
        cam_64 = np.asarray(cam_img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float64) / 255.0

        mask = cam_64 >= 0.44
        if int(np.sum(mask)) < 16:
            mask = cam_64 >= float(np.percentile(cam_64, 75))

        ys, xs = np.where(mask)
        if ys.size == 0:
            bbox = [0.5, 0.5, 0.6, 0.6]
        else:
            x1 = float(np.min(xs)) / 64.0
            y1 = float(np.min(ys)) / 64.0
            x2 = float(np.max(xs) + 1) / 64.0
            y2 = float(np.max(ys) + 1) / 64.0
            bbox = [
                float(np.clip((x1 + x2) * 0.5, 0.05, 0.95)),
                float(np.clip((y1 + y2) * 0.5, 0.05, 0.95)),
                float(np.clip(x2 - x1, 0.16, 0.94)),
                float(np.clip(y2 - y1, 0.16, 0.94)),
            ]
        return cam_64, bbox

    def generate_spatial_proposals(self, spatial_7x7_512: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pool overlapping sub-regions from (512, 7, 7) CLIP patch embeddings."""
        embs, spats, boxes = [], [], []
        energy = np.linalg.norm(spatial_7x7_512, axis=0)
        emax = float(np.max(energy)) + 1e-12
        energy_norm = energy / emax

        grid_specs = [(3, [0, 2, 4]), (4, [0, 1, 3]), (5, [0, 2]), (7, [0])]
        for win, starts in grid_specs:
            for y1 in starts:
                for x1 in starts:
                    y2 = min(7, y1 + win)
                    x2 = min(7, x1 + win)
                    patch = spatial_7x7_512[:, y1:y2, x1:x2]
                    emb = np.mean(patch, axis=(1, 2))
                    emb = emb / (float(np.linalg.norm(emb)) + 1e-12)

                    mask = np.zeros((7, 7), dtype=np.float64)
                    mask[y1:y2, x1:x2] = energy_norm[y1:y2, x1:x2]
                    sp = mask.reshape(-1)
                    spm = float(np.max(sp))
                    if spm > 1e-12:
                        sp = sp / spm

                    embs.append(emb)
                    spats.append(sp)
                    boxes.append([(x1 + x2) / 14.0, (y1 + y2) / 14.0, (x2 - x1) / 7.0, (y2 - y1) / 7.0])

        return np.stack(embs, axis=0), np.stack(spats, axis=0), np.array(boxes, dtype=np.float64)

    def detect_multi_objects_zero_shot(
        self,
        spatial_7x7_512: np.ndarray,
        labels: list[str] | None = None,
        score_threshold: float = 0.34,
        max_detections: int = 4,
    ) -> list[dict[str, Any]]:
        """Open-vocabulary multi-object detection across 7x7 CLIP patches + pure-math NMS."""
        lbls = labels if labels else self.default_labels
        txt_mat = self.encode_labels(lbls)
        embs, _, prop_boxes = self.generate_spatial_proposals(spatial_7x7_512)
        logits = (embs @ txt_mat.T) * min(self.logit_scale, 100.0)
        probs = softmax(logits, axis=-1)

        top_cls = np.argmax(probs, axis=-1)
        top_scores = probs[np.arange(probs.shape[0]), top_cls]

        keep = top_scores >= score_threshold
        if not np.any(keep):
            keep[int(np.argmax(top_scores))] = True

        cand_boxes = prop_boxes[keep]
        cand_scores = top_scores[keep]
        cand_cls = top_cls[keep]

        refined = cand_boxes.copy()
        for idx, (box, c_id) in enumerate(zip(cand_boxes, cand_cls)):
            _, cam_box = self.compute_text_cam_and_bbox(spatial_7x7_512, txt_mat[int(c_id)])
            if float(compute_iou(box, np.array(cam_box))[0]) >= 0.30:
                refined[idx] = np.array(
                    [
                        0.35 * box[0] + 0.65 * cam_box[0],
                        0.35 * box[1] + 0.65 * cam_box[1],
                        0.35 * box[2] + 0.65 * cam_box[2],
                        0.35 * box[3] + 0.65 * cam_box[3],
                    ],
                    dtype=np.float64,
                )

        kept = non_max_suppression(
            refined,
            cand_scores,
            class_ids=cand_cls,
            iou_threshold=0.35,
            cross_class_iou=0.45,
            one_per_class=True,
            max_detections=max_detections,
        )
        return [
            {
                "class_name": lbls[int(cand_cls[k])],
                "confidence": round(float(cand_scores[k]), 4),
                "bbox": {
                    "cx": round(float(refined[k, 0]), 4),
                    "cy": round(float(refined[k, 1]), 4),
                    "w": round(float(refined[k, 2]), 4),
                    "h": round(float(refined[k, 3]), 4),
                },
            }
            for k in kept
        ]
