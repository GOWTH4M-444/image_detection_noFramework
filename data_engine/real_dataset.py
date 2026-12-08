"""Real-photo dataset loader (CIFAR-10) + dynamic custom uploaded image detection manager."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image

from .foreground import build_grounded_caption, estimate_foreground_bbox_and_attrs
from .preprocessing import encode_rgb_to_base64, preprocess_rgb_array
from .synthetic import SyntheticDataset
from .vocabulary import Vocabulary


CIFAR10_CLASSES = [
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "boat",
    "truck",
]


@dataclass
class DetectionSample:
    sample_id: str
    rgb_uint8: np.ndarray        # (32, 32, 3) uint8
    model_chw: np.ndarray        # (3, 32, 32) float64 in [-1, 1]
    class_idx: int
    class_name: str
    bbox: np.ndarray             # (4,) [cx, cy, w, h]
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


def _load_cifar_parquet_split(
    parquet_path: Path,
    per_class_limit: int,
    prefix: str,
) -> list[DetectionSample]:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    img_col = table["img"].to_pylist()
    lbl_col = table["label"].to_pylist()

    counts = [0] * len(CIFAR10_CLASSES)
    samples: list[DetectionSample] = []

    for idx, (img_dict, lbl) in enumerate(zip(img_col, lbl_col)):
        lbl_int = int(lbl)
        if counts[lbl_int] >= per_class_limit:
            if all(c >= per_class_limit for c in counts):
                break
            continue

        pil_img = Image.open(BytesIO(img_dict["bytes"])).convert("RGB")
        rgb_uint8 = np.asarray(pil_img, dtype=np.uint8)
        prep = preprocess_rgb_array(rgb_uint8)
        cls_name = CIFAR10_CLASSES[lbl_int]
        attrs = estimate_foreground_bbox_and_attrs(prep["rgb_uint8"])
        caption = build_grounded_caption(cls_name, attrs)

        samples.append(
            DetectionSample(
                sample_id=f"{prefix}_{idx:05d}",
                rgb_uint8=prep["rgb_uint8"],
                model_chw=prep["model_chw"],
                class_idx=lbl_int,
                class_name=cls_name,
                bbox=np.array(attrs["bbox"], dtype=np.float64),
                caption=caption,
                color_name=attrs["color"],
                size_name=attrs["size"],
                backdrop_name=f"{attrs['bg_tone']} backdrop",
                is_custom=False,
            )
        )
        counts[lbl_int] += 1

    return samples


class CustomVisionDataset:
    """Manages real-photo dataset + dynamically added custom uploaded classes and samples."""

    def __init__(
        self,
        cache_dir: str | Path = "data_cache/cifar10",
        train_per_class: int = 500,
        val_per_class: int = 80,
        max_seq_len: int = 16,
        allow_synthetic_fallback: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.max_seq_len = max_seq_len
        self.classes: list[str] = list(CIFAR10_CLASSES)
        self.train_samples: list[DetectionSample] = []
        self.val_samples: list[DetectionSample] = []

        train_pq = self.cache_dir / "train-00000-of-00001.parquet"
        val_pq = self.cache_dir / "test-00000-of-00001.parquet"
        fast_cache = self.cache_dir / f"prepared_{train_per_class}_{val_per_class}.npz"
        fast_meta = self.cache_dir / f"prepared_{train_per_class}_{val_per_class}.json"

        if fast_cache.exists() and fast_meta.exists():
            self._load_fast_cache(fast_cache, fast_meta)
        elif train_pq.exists() and val_pq.exists():
            self.train_samples = _load_cifar_parquet_split(train_pq, train_per_class, "real_tr")
            self.val_samples = _load_cifar_parquet_split(val_pq, val_per_class, "real_va")
            self._save_fast_cache(fast_cache, fast_meta)
        elif allow_synthetic_fallback:
            syn = SyntheticDataset(num_train=300, num_val=60, max_seq_len=max_seq_len)
            from .synthetic import SCENE_CLASSES

            self.classes = list(SCENE_CLASSES)
            self.train_samples = [
                DetectionSample(
                    sample_id=s.sample_id,
                    rgb_uint8=s.rgb_uint8,
                    model_chw=s.model_chw,
                    class_idx=s.class_idx,
                    class_name=s.class_name,
                    bbox=s.bbox,
                    caption=s.caption,
                    color_name=s.color_name,
                    size_name=s.size_name,
                    backdrop_name=s.backdrop_name,
                    is_custom=s.is_custom,
                )
                for s in syn.train_samples
            ]
            self.val_samples = [
                DetectionSample(
                    sample_id=s.sample_id,
                    rgb_uint8=s.rgb_uint8,
                    model_chw=s.model_chw,
                    class_idx=s.class_idx,
                    class_name=s.class_name,
                    bbox=s.bbox,
                    caption=s.caption,
                    color_name=s.color_name,
                    size_name=s.size_name,
                    backdrop_name=s.backdrop_name,
                    is_custom=s.is_custom,
                )
                for s in syn.val_samples
            ]
        else:
            raise FileNotFoundError(f"CIFAR-10 parquet dataset not found in {self.cache_dir}")

        all_captions = [s.caption for s in self.train_samples + self.val_samples]
        self.vocab = Vocabulary.build_from_captions(all_captions)
        self._rebuild_arrays()

    def _save_fast_cache(self, npz_path: Path, meta_path: Path) -> None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            tr_rgb=np.stack([s.rgb_uint8 for s in self.train_samples], axis=0),
            tr_cls=np.array([s.class_idx for s in self.train_samples], dtype=np.int64),
            tr_box=np.stack([s.bbox for s in self.train_samples], axis=0),
            va_rgb=np.stack([s.rgb_uint8 for s in self.val_samples], axis=0),
            va_cls=np.array([s.class_idx for s in self.val_samples], dtype=np.int64),
            va_box=np.stack([s.bbox for s in self.val_samples], axis=0),
        )
        meta = {
            "classes": self.classes,
            "train_meta": [
                {
                    "id": s.sample_id,
                    "caption": s.caption,
                    "color": s.color_name,
                    "size": s.size_name,
                    "bg": s.backdrop_name,
                }
                for s in self.train_samples
            ],
            "val_meta": [
                {
                    "id": s.sample_id,
                    "caption": s.caption,
                    "color": s.color_name,
                    "size": s.size_name,
                    "bg": s.backdrop_name,
                }
                for s in self.val_samples
            ],
        }
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

    def _load_fast_cache(self, npz_path: Path, meta_path: Path) -> None:
        arrs = np.load(npz_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes = list(meta["classes"])

        def unpack(rgb_arr: np.ndarray, cls_arr: np.ndarray, box_arr: np.ndarray, m_list: list[dict]) -> list[DetectionSample]:
            out: list[DetectionSample] = []
            for rgb, c_idx, box, m in zip(rgb_arr, cls_arr, box_arr, m_list):
                prep = preprocess_rgb_array(rgb)
                c_int = int(c_idx)
                out.append(
                    DetectionSample(
                        sample_id=m["id"],
                        rgb_uint8=prep["rgb_uint8"],
                        model_chw=prep["model_chw"],
                        class_idx=c_int,
                        class_name=self.classes[c_int],
                        bbox=box.astype(np.float64),
                        caption=m["caption"],
                        color_name=m["color"],
                        size_name=m["size"],
                        backdrop_name=m["bg"],
                    )
                )
            return out

        self.train_samples = unpack(arrs["tr_rgb"], arrs["tr_cls"], arrs["tr_box"], meta["train_meta"])
        self.val_samples = unpack(arrs["va_rgb"], arrs["va_cls"], arrs["va_box"], meta["val_meta"])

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

    def custom_samples(self) -> list[DetectionSample]:
        return [s for s in self.train_samples if s.is_custom]

    def add_custom_sample(
        self,
        rgb_uint8: np.ndarray,
        class_name: str,
        bbox: list[float] | None = None,
        caption: str | None = None,
    ) -> dict[str, Any]:
        """Add any custom uploaded image & auto-expand classes/vocabulary if new."""
        clean_cls = class_name.strip().lower().replace(" ", "_")
        if not clean_cls:
            raise ValueError("Class name cannot be empty.")

        class_added = False
        if clean_cls not in self.classes:
            self.classes.append(clean_cls)
            class_added = True
        cls_idx = self.classes.index(clean_cls)

        prep = preprocess_rgb_array(rgb_uint8)
        attrs = estimate_foreground_bbox_and_attrs(prep["rgb_uint8"])
        final_box = np.clip(np.array(bbox if bbox is not None else attrs["bbox"], dtype=np.float64), 0.0, 1.0)
        final_caption = (caption or "").strip().lower() or build_grounded_caption(clean_cls, attrs)

        vocab_grew = self.vocab.add_words_from_caption(final_caption)

        sample = DetectionSample(
            sample_id=f"custom_{len(self.train_samples):05d}",
            rgb_uint8=prep["rgb_uint8"],
            model_chw=prep["model_chw"],
            class_idx=cls_idx,
            class_name=clean_cls,
            bbox=final_box,
            caption=final_caption,
            color_name=attrs["color"],
            size_name=attrs["size"],
            backdrop_name=f"{attrs['bg_tone']} backdrop",
            is_custom=True,
        )
        self.train_samples.append(sample)
        self._rebuild_arrays()
        return {
            "sample": sample,
            "class_added": class_added,
            "vocab_grew": vocab_grew,
            "num_classes": len(self.classes),
            "vocab_size": len(self.vocab),
        }

    def remove_custom_sample(self, sample_id: str) -> bool:
        before = len(self.train_samples)
        self.train_samples = [
            s for s in self.train_samples if not (s.is_custom and s.sample_id == sample_id)
        ]
        if len(self.train_samples) != before:
            self._rebuild_arrays()
            return True
        return False
