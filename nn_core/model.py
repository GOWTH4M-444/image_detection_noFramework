"""Multi-task pure-math CNN + Localization + Recurrent Captioning network with OOD & dynamic class support."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from .layers import (
    Conv2D,
    Dense,
    Flatten,
    LeakyReLU,
    MaxPool2D,
    ParamRef,
    RecurrentCaptionHead,
)
from .math_ops import (
    clip_gradients,
    compute_iou,
    cross_entropy_with_logits,
    sigmoid,
    smooth_l1_loss,
    softmax,
)


class MultiTaskVisionModel:
    """Pure-math Stage 2 + Stage 3 + Stage 4 vision-understanding architecture.

    Stage 2 Backbone:
        Input (3x32x32)
        -> Conv1(3->16, 3x3) -> LeakyReLU -> MaxPool(2x2)   [16x16]
        -> Conv2(16->32, 3x3) -> LeakyReLU -> MaxPool(2x2) [8x8]
        -> Conv3(32->48, 3x3) -> LeakyReLU -> MaxPool(2x2) [4x4]
        -> Conv4(48->64, 3x3) -> LeakyReLU                 [4x4]
        -> Flatten (1024) -> Dense(1024->128) -> LeakyReLU [128-dim Visual Fingerprint]

    Stage 3 Output Heads:
        Head 1 (Classification): Dense(128->64) -> LeakyReLU -> Dense(64->C) -> Softmax
        Head 2 (Localization):   Dense(128->64) -> LeakyReLU -> Dense(64->4) -> Sigmoid
        Head 3 (Explanation):    RecurrentCaptionHead(128 -> hidden 64 -> V)
    """

    def __init__(
        self,
        num_classes: int,
        vocab_size: int,
        fp_dim: int = 128,
        rnn_hidden_dim: int = 64,
        leaky_alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.num_classes = num_classes
        self.vocab_size = vocab_size
        self.fp_dim = fp_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.leaky_alpha = leaky_alpha
        self.seed = seed

        rng = np.random.default_rng(seed)

        # Stage 2: Shared Visual Backbone
        self.conv1 = Conv2D("conv1", 3, 16, kernel_size=3, stride=1, padding=1, rng=rng)
        self.act1 = LeakyReLU("act1", alpha=leaky_alpha)
        self.pool1 = MaxPool2D("pool1", pool_size=2)

        self.conv2 = Conv2D("conv2", 16, 32, kernel_size=3, stride=1, padding=1, rng=rng)
        self.act2 = LeakyReLU("act2", alpha=leaky_alpha)
        self.pool2 = MaxPool2D("pool2", pool_size=2)

        self.conv3 = Conv2D("conv3", 32, 48, kernel_size=3, stride=1, padding=1, rng=rng)
        self.act3 = LeakyReLU("act3", alpha=leaky_alpha)
        self.pool3 = MaxPool2D("pool3", pool_size=2)

        self.conv4 = Conv2D("conv4", 48, 64, kernel_size=3, stride=1, padding=1, rng=rng)
        self.act4 = LeakyReLU("act4", alpha=leaky_alpha)

        self.flatten = Flatten("flatten")
        self.fp_fc = Dense("fp_fc", 64 * 4 * 4, fp_dim, init_type="he", rng=rng)
        self.fp_act = LeakyReLU("fp_act", alpha=leaky_alpha)

        # Stage 3 Head 1: Image Type Classification
        self.cls_fc1 = Dense("cls_fc1", fp_dim, 64, init_type="he", rng=rng)
        self.cls_act1 = LeakyReLU("cls_act1", alpha=leaky_alpha)
        self.cls_out = Dense("cls_out", 64, num_classes, init_type="xavier", rng=rng)

        # Stage 3 Head 2: Object Localization (Bounding Box [cx, cy, w, h])
        self.box_fc1 = Dense("box_fc1", fp_dim, 64, init_type="he", rng=rng)
        self.box_act1 = LeakyReLU("box_act1", alpha=leaky_alpha)
        self.box_out = Dense("box_out", 64, 4, init_type="xavier", rng=rng)

        # Stage 3 Head 3: Sequence Generation (Recurrent Description)
        self.cap_rnn = RecurrentCaptionHead(
            "cap_rnn",
            fp_dim=fp_dim,
            vocab_size=vocab_size,
            hidden_dim=rnn_hidden_dim,
            rng=rng,
        )

        # OOD / Familiarity calibration in Visual Fingerprint space
        self.class_centroids: np.ndarray | None = None
        self.ood_cos_threshold: float = 0.55

        self._backbone_layers = [
            self.conv1,
            self.act1,
            self.pool1,
            self.conv2,
            self.act2,
            self.pool2,
            self.conv3,
            self.act3,
            self.pool3,
            self.conv4,
            self.act4,
            self.flatten,
            self.fp_fc,
            self.fp_act,
        ]
        self._param_layers = [
            self.conv1,
            self.conv2,
            self.conv3,
            self.conv4,
            self.fp_fc,
            self.cls_fc1,
            self.cls_out,
            self.box_fc1,
            self.box_out,
            self.cap_rnn,
        ]

    def expand_classes_and_vocab(self, new_num_classes: int, new_vocab_size: int) -> None:
        """Dynamically add new object classes and words without discarding learned knowledge."""
        rng = np.random.default_rng(self.seed + new_num_classes * 31 + new_vocab_size)
        if new_num_classes > self.num_classes:
            self.cls_out.expand_outputs(new_num_classes, rng=rng)
            self.num_classes = new_num_classes
        if new_vocab_size > self.vocab_size:
            self.cap_rnn.expand_vocab(new_vocab_size, rng=rng)
            self.vocab_size = new_vocab_size

    def parameters(self) -> list[ParamRef]:
        refs: list[ParamRef] = []
        for layer in self._param_layers:
            refs.extend(layer.parameters())
        return refs

    def parameter_count(self) -> int:
        return sum(int(p.value.size) for p in self.parameters())

    def zero_grad(self) -> None:
        for layer in self._param_layers:
            layer.zero_grad()

    def forward_backbone(self, images: np.ndarray) -> np.ndarray:
        x = images
        for layer in self._backbone_layers:
            x = layer.forward(x)
        return x

    def backward_backbone(self, d_fp: np.ndarray) -> np.ndarray:
        grad = d_fp
        for layer in reversed(self._backbone_layers):
            grad = layer.backward(grad)
        return grad

    def forward_heads_eval(self, visual_fp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cls_h = self.cls_act1.forward(self.cls_fc1.forward(visual_fp))
        cls_logits = self.cls_out.forward(cls_h)

        box_h = self.box_act1.forward(self.box_fc1.forward(visual_fp))
        box_logits = self.box_out.forward(box_h)
        box_preds = sigmoid(box_logits)
        return cls_logits, box_preds

    def forward_train(
        self,
        images: np.ndarray,
        cap_input_ids: np.ndarray,
    ) -> dict[str, np.ndarray]:
        visual_fp = self.forward_backbone(images)
        cls_logits, box_preds = self.forward_heads_eval(visual_fp)
        cap_logits = self.cap_rnn.forward_teacher_forced(visual_fp, cap_input_ids)
        return {
            "visual_fp": visual_fp,
            "cls_logits": cls_logits,
            "box_preds": box_preds,
            "cap_logits": cap_logits,
        }

    def compute_loss(
        self,
        outputs: dict[str, np.ndarray],
        target_classes: np.ndarray,
        target_boxes: np.ndarray,
        cap_target_ids: np.ndarray,
        pad_id: int,
        cls_weight: float = 1.0,
        box_weight: float = 5.0,
        cap_weight: float = 1.0,
    ) -> dict[str, Any]:
        """Compute individual and balanced total losses without modifying weights."""
        cls_logits = outputs["cls_logits"]
        box_preds = outputs["box_preds"]
        cap_logits = outputs["cap_logits"]

        cls_loss, d_cls_logits, cls_probs = cross_entropy_with_logits(
            cls_logits, target_classes
        )
        box_loss, d_box_preds = smooth_l1_loss(box_preds, target_boxes, beta=0.08)

        b, seq_len, vocab_sz = cap_logits.shape
        cap_logits_flat = cap_logits.reshape(b * seq_len, vocab_sz)
        cap_targets_flat = cap_target_ids.reshape(b * seq_len)
        cap_mask_flat = (cap_targets_flat != pad_id).astype(np.float64)

        cap_loss, d_cap_flat, cap_probs_flat = cross_entropy_with_logits(
            cap_logits_flat,
            cap_targets_flat,
            mask=cap_mask_flat,
        )
        d_cap_logits = d_cap_flat.reshape(b, seq_len, vocab_sz)

        total_loss = (
            cls_weight * cls_loss + box_weight * box_loss + cap_weight * cap_loss
        )

        pred_classes = np.argmax(cls_probs, axis=-1)
        cls_acc = float(np.mean(pred_classes == target_classes))
        mean_iou = float(np.mean(compute_iou(box_preds, target_boxes)))

        active_mask = cap_targets_flat != pad_id
        if np.any(active_mask):
            cap_preds_flat = np.argmax(cap_probs_flat, axis=-1)
            tok_acc = float(
                np.mean(cap_preds_flat[active_mask] == cap_targets_flat[active_mask])
            )
        else:
            tok_acc = 1.0

        return {
            "total_loss": float(total_loss),
            "cls_loss": float(cls_loss),
            "box_loss": float(box_loss),
            "cap_loss": float(cap_loss),
            "cls_acc": cls_acc,
            "mean_iou": mean_iou,
            "tok_acc": tok_acc,
            "d_cls_logits": d_cls_logits * cls_weight,
            "d_box_preds": d_box_preds * box_weight,
            "d_cap_logits": d_cap_logits * cap_weight,
        }

    def backward(
        self,
        outputs: dict[str, np.ndarray],
        loss_info: dict[str, Any],
        max_grad_norm: float | None = 5.0,
    ) -> float:
        """Stage 4: Backpropagate weighted errors from all 3 heads through the backbone."""
        self.zero_grad()

        d_cls_h = self.cls_out.backward(loss_info["d_cls_logits"])
        d_fp_cls = self.cls_fc1.backward(self.cls_act1.backward(d_cls_h))

        box_preds = outputs["box_preds"]
        d_box_logits = loss_info["d_box_preds"] * box_preds * (1.0 - box_preds)
        d_box_h = self.box_out.backward(d_box_logits)
        d_fp_box = self.box_fc1.backward(self.box_act1.backward(d_box_h))

        d_fp_cap = self.cap_rnn.backward(loss_info["d_cap_logits"])

        d_fp = d_fp_cls + d_fp_box + d_fp_cap
        self.backward_backbone(d_fp)

        if max_grad_norm is not None:
            return clip_gradients(
                [p.grad for p in self.parameters()],
                max_norm=max_grad_norm,
            )
        return float(
            np.sqrt(sum(float(np.sum(p.grad * p.grad)) for p in self.parameters()))
        )

    def calibrate_ood(self, images: np.ndarray, classes: np.ndarray, batch_size: int = 64) -> None:
        """Compute L2-normalized class fingerprint centroids for Out-of-Distribution detection."""
        fps: list[np.ndarray] = []
        for start in range(0, images.shape[0], batch_size):
            fps.append(self.forward_backbone(images[start : start + batch_size]))
        all_fp = np.concatenate(fps, axis=0)
        norms = np.linalg.norm(all_fp, axis=1, keepdims=True) + 1e-12
        norm_fp = all_fp / norms

        centroids = np.zeros((self.num_classes, self.fp_dim), dtype=np.float64)
        for c in range(self.num_classes):
            mask = classes == c
            if np.any(mask):
                mean_vec = np.mean(norm_fp[mask], axis=0)
                c_norm = np.linalg.norm(mean_vec) + 1e-12
                centroids[c] = mean_vec / c_norm

        self.class_centroids = centroids
        # Calibrate cosine threshold at the 8th percentile of matching-class similarity
        match_sims = np.sum(norm_fp * centroids[classes], axis=1)
        if match_sims.size > 0:
            self.ood_cos_threshold = float(np.clip(np.percentile(match_sims, 8), 0.40, 0.78))

    def predict(
        self,
        image_4d: np.ndarray,
        start_id: int,
        end_id: int,
        max_len: int = 16,
    ) -> dict[str, Any]:
        """Run full inference + OOD uncertainty estimation + class saliency attribution."""
        visual_fp = self.forward_backbone(image_4d)
        cls_logits, box_preds = self.forward_heads_eval(visual_fp)
        cls_probs = softmax(cls_logits, axis=-1)[0]
        pred_cls_idx = int(np.argmax(cls_probs))
        top_prob = float(cls_probs[pred_cls_idx])

        # Entropy-based uncertainty
        entropy = float(-np.sum(cls_probs * np.log(np.clip(cls_probs, 1e-12, 1.0))))
        max_entropy = math.log(max(2, self.num_classes))
        norm_entropy = entropy / max_entropy

        # Feature-space cosine similarity to trained class centroids
        cosine_sim = 1.0
        if self.class_centroids is not None and self.class_centroids.shape[0] == self.num_classes:
            fp_vec = visual_fp[0]
            fp_unit = fp_vec / (float(np.linalg.norm(fp_vec)) + 1e-12)
            sims = self.class_centroids @ fp_unit
            cosine_sim = float(np.max(sims))

        is_unfamiliar = bool(
            (top_prob < 0.48)
            or (norm_entropy > 0.68)
            or (self.class_centroids is not None and cosine_sim < self.ood_cos_threshold)
        )

        caption_steps = self.cap_rnn.generate(
            visual_fp,
            start_id=start_id,
            end_id=end_id,
            max_len=max_len,
        )

        # Compute gradient saliency map |d(logit_pred) / d(image)| via pure backprop
        d_cls_logits = np.zeros_like(cls_logits)
        d_cls_logits[0, pred_cls_idx] = 1.0
        d_cls_h = self.cls_out.backward(d_cls_logits)
        d_fp = self.cls_fc1.backward(self.cls_act1.backward(d_cls_h))
        d_image = self.backward_backbone(d_fp)
        self.zero_grad()

        sal_raw = np.max(np.abs(d_image[0]), axis=0)
        sal_max = float(np.max(sal_raw))
        saliency = (sal_raw / sal_max) if sal_max > 1e-12 else sal_raw

        return {
            "pred_class_idx": pred_cls_idx,
            "class_probs": cls_probs,
            "bbox": box_preds[0],
            "caption_steps": caption_steps,
            "visual_fingerprint": visual_fp[0],
            "saliency": saliency,
            "cosine_similarity": round(cosine_sim, 4),
            "cos_threshold": round(self.ood_cos_threshold, 4),
            "normalized_entropy": round(norm_entropy, 4),
            "is_unfamiliar": is_unfamiliar,
            "intermediates": {
                "conv1": self.conv1.last_output[0] if self.conv1.last_output is not None else None,
                "act1": self.act1.last_output[0] if self.act1.last_output is not None else None,
                "pool1": self.pool1.last_output[0] if self.pool1.last_output is not None else None,
                "conv2": self.conv2.last_output[0] if self.conv2.last_output is not None else None,
                "pool2": self.pool2.last_output[0] if self.pool2.last_output is not None else None,
                "conv3": self.conv3.last_output[0] if self.conv3.last_output is not None else None,
                "pool3": self.pool3.last_output[0] if self.pool3.last_output is not None else None,
                "conv4": self.conv4.last_output[0] if self.conv4.last_output is not None else None,
            },
        }

    def layer_diagnostics(self) -> list[dict[str, Any]]:
        """Summarize weights, bias thresholds, and norms across every layer."""
        stats: list[dict[str, Any]] = []
        for layer in self._param_layers:
            entry: dict[str, Any] = {"layer": layer.name, "params": []}
            for pref in layer.parameters():
                arr = pref.value
                grad = pref.grad
                entry["params"].append(
                    {
                        "name": pref.param_name,
                        "shape": list(arr.shape),
                        "count": int(arr.size),
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr)),
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr)),
                        "grad_norm": float(np.linalg.norm(grad)),
                    }
                )
            stats.append(entry)
        return stats

    def numerical_gradient_check(
        self,
        images: np.ndarray,
        target_classes: np.ndarray,
        target_boxes: np.ndarray,
        cap_input_ids: np.ndarray,
        cap_target_ids: np.ndarray,
        pad_id: int,
        eps: float = 1e-5,
        cls_weight: float = 1.0,
        box_weight: float = 5.0,
        cap_weight: float = 1.0,
        seed: int = 123,
    ) -> list[dict[str, Any]]:
        """Stage 5 Numerical Slope Verification across all layer types."""
        rng = np.random.default_rng(seed)

        outputs = self.forward_train(images, cap_input_ids)
        loss_info = self.compute_loss(
            outputs,
            target_classes,
            target_boxes,
            cap_target_ids,
            pad_id,
            cls_weight=cls_weight,
            box_weight=box_weight,
            cap_weight=cap_weight,
        )
        self.backward(outputs, loss_info, max_grad_norm=None)

        probes: list[tuple[ParamRef, tuple[int, ...], float]] = []
        for pref in self.parameters():
            flat_idx = int(rng.integers(0, pref.value.size))
            multi_idx = tuple(int(x) for x in np.unravel_index(flat_idx, pref.value.shape))
            ana_val = float(pref.grad[multi_idx])
            probes.append((pref, multi_idx, ana_val))

        def eval_loss() -> float:
            out = self.forward_train(images, cap_input_ids)
            res = self.compute_loss(
                out,
                target_classes,
                target_boxes,
                cap_target_ids,
                pad_id,
                cls_weight=cls_weight,
                box_weight=box_weight,
                cap_weight=cap_weight,
            )
            return float(res["total_loss"])

        results: list[dict[str, Any]] = []
        for pref, multi_idx, ana_grad in probes:
            orig = float(pref.value[multi_idx])

            pref.value[multi_idx] = orig + eps
            loss_plus = eval_loss()

            pref.value[multi_idx] = orig - eps
            loss_minus = eval_loss()

            pref.value[multi_idx] = orig

            num_grad = (loss_plus - loss_minus) / (2.0 * eps)
            denom = max(1e-8, abs(ana_grad) + abs(num_grad))
            rel_error = abs(ana_grad - num_grad) / denom
            abs_error = abs(ana_grad - num_grad)

            results.append(
                {
                    "layer": pref.layer_name,
                    "param": pref.param_name,
                    "index": list(multi_idx),
                    "analytical": ana_grad,
                    "numerical": num_grad,
                    "abs_error": abs_error,
                    "rel_error": rel_error,
                    "passed": bool(rel_error < 1e-4 or abs_error < 1e-6),
                }
            )

        self.zero_grad()
        return results

    def save(self, directory: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        arrays: dict[str, np.ndarray] = {}
        for pref in self.parameters():
            key = f"{pref.layer_name}__{pref.param_name}"
            arrays[key] = pref.value
        if self.class_centroids is not None:
            arrays["__class_centroids__"] = self.class_centroids

        np.savez(out_dir / "weights.npz", **arrays)

        meta = {
            "num_classes": self.num_classes,
            "vocab_size": self.vocab_size,
            "fp_dim": self.fp_dim,
            "rnn_hidden_dim": self.rnn_hidden_dim,
            "leaky_alpha": self.leaky_alpha,
            "seed": self.seed,
            "ood_cos_threshold": self.ood_cos_threshold,
            **(extra_meta or {}),
        }
        (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def load_weights(self, weights_path: str | Path, meta_path: str | Path | None = None) -> None:
        if meta_path is not None and Path(meta_path).exists():
            meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
            self.ood_cos_threshold = float(meta.get("ood_cos_threshold", self.ood_cos_threshold))
            self.expand_classes_and_vocab(
                int(meta.get("num_classes", self.num_classes)),
                int(meta.get("vocab_size", self.vocab_size)),
            )

        data = np.load(weights_path)
        for pref in self.parameters():
            key = f"{pref.layer_name}__{pref.param_name}"
            if key not in data:
                raise KeyError(f"Missing parameter {key} in {weights_path}")
            if data[key].shape != pref.value.shape:
                raise ValueError(
                    f"Shape mismatch for {key}: expected {pref.value.shape}, got {data[key].shape}"
                )
            pref.value[...] = data[key]

        if "__class_centroids__" in data:
            self.class_centroids = data["__class_centroids__"].copy()
