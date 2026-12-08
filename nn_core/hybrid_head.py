"""Pure-math trainable multi-task heads operating on 512D + 7x7 spatial features.

Implements explicit forward/backward propagation, gradient descent, weights, threshold biases,
Cosine Prototype matching, Stage 5 Numerical Slope Verification (eps=1e-5), and BPTT captions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable
import numpy as np

from .layers import Dense, LeakyReLU, ParamRef, RecurrentCaptionHead
from .math_ops import (
    clip_gradients,
    compute_iou,
    cross_entropy_with_logits,
    sigmoid,
    smooth_l1_loss,
    softmax,
)
from .optimizers import Adam, SGDMomentum, SGD, compute_annealed_lr


def spatial_7x7_summary(spatial_7x7: np.ndarray) -> np.ndarray:
    """Compress (512, 7, 7) spatial feature map into normalized 49D energy grid."""
    energy = np.mean(np.maximum(spatial_7x7, 0.0), axis=0).reshape(-1).astype(np.float64)
    emax = float(np.max(energy))
    return (energy / emax) if emax > 1e-12 else energy


class PureMathHybridDetector:
    """Trainable Stage 3 Multi-Task Head + Metric Prototype Classifier in pure math.

    Architecture:
      - Semantic input: L2-normalized 512D feature vector -> Dense(512->128) + LeakyReLU -> 128D fp
      - Head 1 (Classification): Dense(128->64) + LeakyReLU + Dense(64->C) -> Softmax
      - Head 2 (Localization):   [128D fp, 49D spatial] -> Dense(177->64) + LeakyReLU + Dense(64->4) -> Sigmoid
      - Head 3 (Explanation):    RecurrentCaptionHead(128 -> hidden 64 -> V)
    """

    def __init__(
        self,
        num_classes: int,
        vocab_size: int,
        embed_dim: int = 512,
        fp_dim: int = 128,
        spatial_dim: int = 49,
        rnn_hidden_dim: int = 64,
        leaky_alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.num_classes = num_classes
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.fp_dim = fp_dim
        self.spatial_dim = spatial_dim
        self.rnn_hidden_dim = rnn_hidden_dim
        self.leaky_alpha = leaky_alpha
        self.seed = seed

        rng = np.random.default_rng(seed)

        # Projection to compact 128D Visual Fingerprint
        self.fp_fc = Dense("fp_fc", embed_dim, fp_dim, init_type="he", rng=rng)
        self.fp_act = LeakyReLU("fp_act", alpha=leaky_alpha)

        # Head 1: Classification
        self.cls_fc1 = Dense("cls_fc1", fp_dim, 64, init_type="he", rng=rng)
        self.cls_act1 = LeakyReLU("cls_act1", alpha=leaky_alpha)
        self.cls_out = Dense("cls_out", 64, max(1, num_classes), init_type="xavier", rng=rng)

        # Head 2: Bounding Box Localization
        self.box_fc1 = Dense("box_fc1", fp_dim + spatial_dim, 64, init_type="he", rng=rng)
        self.box_act1 = LeakyReLU("box_act1", alpha=leaky_alpha)
        self.box_out = Dense("box_out", 64, 4, init_type="xavier", rng=rng)

        # Head 3: Recurrent Explanation
        self.cap_rnn = RecurrentCaptionHead(
            "cap_rnn",
            fp_dim=fp_dim,
            vocab_size=max(4, vocab_size),
            hidden_dim=rnn_hidden_dim,
            rng=rng,
        )

        # Metric Prototype memory in raw L2-normalized 512D embedding space
        self.proto_centroids: np.ndarray | None = None
        self.ood_cos_threshold: float = 0.60

        self._param_layers = [
            self.fp_fc,
            self.cls_fc1,
            self.cls_out,
            self.box_fc1,
            self.box_out,
            self.cap_rnn,
        ]
        self._cache_spatial: np.ndarray | None = None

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

    def expand_classes_and_vocab(self, new_num_classes: int, new_vocab_size: int) -> None:
        rng = np.random.default_rng(self.seed + new_num_classes * 17 + new_vocab_size)
        if new_num_classes > self.num_classes:
            self.cls_out.expand_outputs(new_num_classes, rng=rng)
            self.num_classes = new_num_classes
        if new_vocab_size > self.vocab_size:
            self.cap_rnn.expand_vocab(new_vocab_size, rng=rng)
            self.vocab_size = new_vocab_size

    @staticmethod
    def normalize_embeddings(emb: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(emb, axis=-1, keepdims=True) + 1e-12
        return (emb / norms).astype(np.float64)

    def forward_train(
        self,
        embeddings: np.ndarray,
        spatials: np.ndarray,
        cap_input_ids: np.ndarray,
    ) -> dict[str, np.ndarray]:
        emb_norm = self.normalize_embeddings(embeddings)
        visual_fp = self.fp_act.forward(self.fp_fc.forward(emb_norm))

        cls_h = self.cls_act1.forward(self.cls_fc1.forward(visual_fp))
        cls_logits = self.cls_out.forward(cls_h)

        self._cache_spatial = spatials
        box_in = np.concatenate([visual_fp, spatials], axis=1)
        box_h = self.box_act1.forward(self.box_fc1.forward(box_in))
        box_preds = sigmoid(self.box_out.forward(box_h))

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
        cls_weight: float = 1.5,
        box_weight: float = 6.0,
        cap_weight: float = 1.0,
    ) -> dict[str, Any]:
        cls_loss, d_cls_logits, cls_probs = cross_entropy_with_logits(
            outputs["cls_logits"], target_classes
        )
        box_loss, d_box_preds = smooth_l1_loss(outputs["box_preds"], target_boxes, beta=0.08)

        b, seq_len, vocab_sz = outputs["cap_logits"].shape
        cap_logits_flat = outputs["cap_logits"].reshape(b * seq_len, vocab_sz)
        cap_targets_flat = cap_target_ids.reshape(b * seq_len)
        cap_mask_flat = (cap_targets_flat != pad_id).astype(np.float64)
        cap_loss, d_cap_flat, cap_probs_flat = cross_entropy_with_logits(
            cap_logits_flat, cap_targets_flat, mask=cap_mask_flat
        )
        d_cap_logits = d_cap_flat.reshape(b, seq_len, vocab_sz)

        total_loss = cls_weight * cls_loss + box_weight * box_loss + cap_weight * cap_loss
        cls_acc = float(np.mean(np.argmax(cls_probs, axis=-1) == target_classes))
        mean_iou = float(np.mean(compute_iou(outputs["box_preds"], target_boxes)))

        active = cap_targets_flat != pad_id
        tok_acc = (
            float(np.mean(np.argmax(cap_probs_flat, axis=-1)[active] == cap_targets_flat[active]))
            if np.any(active)
            else 1.0
        )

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
        self.zero_grad()

        d_cls_h = self.cls_out.backward(loss_info["d_cls_logits"])
        d_fp_cls = self.cls_fc1.backward(self.cls_act1.backward(d_cls_h))

        box_preds = outputs["box_preds"]
        d_box_logits = loss_info["d_box_preds"] * box_preds * (1.0 - box_preds)
        d_box_h = self.box_out.backward(d_box_logits)
        d_box_in = self.box_fc1.backward(self.box_act1.backward(d_box_h))
        d_fp_box = d_box_in[:, : self.fp_dim]

        d_fp_cap = self.cap_rnn.backward(loss_info["d_cap_logits"])

        d_fp = d_fp_cls + d_fp_box + d_fp_cap
        self.fp_fc.backward(self.fp_act.backward(d_fp))

        if max_grad_norm is not None:
            return clip_gradients([p.grad for p in self.parameters()], max_norm=max_grad_norm)
        return float(np.sqrt(sum(float(np.sum(p.grad * p.grad)) for p in self.parameters())))

    def calibrate_prototypes(self, embeddings: np.ndarray, classes: np.ndarray) -> None:
        emb_norm = self.normalize_embeddings(embeddings)
        centroids = np.zeros((self.num_classes, self.embed_dim), dtype=np.float64)
        for c in range(self.num_classes):
            mask = classes == c
            if np.any(mask):
                mean_v = np.mean(emb_norm[mask], axis=0)
                centroids[c] = mean_v / (float(np.linalg.norm(mean_v)) + 1e-12)
        self.proto_centroids = centroids
        sims = np.sum(emb_norm * centroids[classes], axis=1)
        if sims.size > 0:
            self.ood_cos_threshold = float(np.clip(np.percentile(sims, 5) - 0.08, 0.45, 0.78))

    def predict(
        self,
        embedding: np.ndarray,
        spatial: np.ndarray,
        start_id: int,
        end_id: int,
        max_len: int = 16,
    ) -> dict[str, Any]:
        emb_2d = np.atleast_2d(embedding)
        sp_2d = np.atleast_2d(spatial)
        emb_norm = self.normalize_embeddings(emb_2d)
        visual_fp = self.fp_act.forward(self.fp_fc.forward(emb_norm))

        cls_h = self.cls_act1.forward(self.cls_fc1.forward(visual_fp))
        cls_logits = self.cls_out.forward(cls_h)
        mlp_probs = softmax(cls_logits, axis=-1)[0]

        # Fuse trained pure-math MLP probabilities with Cosine Prototype similarity
        cosine_sim = 1.0
        if self.proto_centroids is not None and self.proto_centroids.shape[0] == self.num_classes:
            sims = (self.proto_centroids @ emb_norm[0]).astype(np.float64)
            cosine_sim = float(np.max(sims))
            proto_probs = softmax(sims[None, :] * 12.0, axis=-1)[0]
            fused_probs = 0.65 * mlp_probs + 0.35 * proto_probs
        else:
            fused_probs = mlp_probs

        box_in = np.concatenate([visual_fp, sp_2d], axis=1)
        box_h = self.box_act1.forward(self.box_fc1.forward(box_in))
        box_pred = sigmoid(self.box_out.forward(box_h))[0]

        pred_cls_idx = int(np.argmax(fused_probs))
        top_prob = float(fused_probs[pred_cls_idx])

        entropy = float(-np.sum(fused_probs * np.log(np.clip(fused_probs, 1e-12, 1.0))))
        max_ent = math.log(max(2, self.num_classes))
        norm_entropy = entropy / max_ent

        is_unfamiliar = bool(
            (self.num_classes >= 2 and top_prob < 0.45)
            or (self.num_classes >= 2 and norm_entropy > 0.72)
            or (self.proto_centroids is not None and cosine_sim < self.ood_cos_threshold)
        )

        caption_steps = self.cap_rnn.generate(
            visual_fp, start_id=start_id, end_id=end_id, max_len=max_len
        )

        # Backprop winning class gradient to 512D embedding channels for CAM weighting!
        d_cls_logits = np.zeros_like(cls_logits)
        d_cls_logits[0, pred_cls_idx] = 1.0
        d_cls_h = self.cls_out.backward(d_cls_logits)
        d_fp = self.cls_fc1.backward(self.cls_act1.backward(d_cls_h))
        d_emb = self.fp_fc.backward(self.fp_act.backward(d_fp))[0]
        self.zero_grad()

        return {
            "pred_class_idx": pred_cls_idx,
            "class_probs": fused_probs,
            "mlp_probs": mlp_probs,
            "bbox": box_pred,
            "caption_steps": caption_steps,
            "visual_fingerprint": visual_fp[0],
            "channel_saliency_weights": np.maximum(d_emb, 0.0),
            "cosine_similarity": round(cosine_sim, 4),
            "cos_threshold": round(self.ood_cos_threshold, 4),
            "normalized_entropy": round(norm_entropy, 4),
            "is_unfamiliar": is_unfamiliar,
        }

    def layer_diagnostics(self) -> list[dict[str, Any]]:
        stats: list[dict[str, Any]] = []
        for layer in self._param_layers:
            entry: dict[str, Any] = {"layer": layer.name, "params": []}
            for pref in layer.parameters():
                arr = pref.value
                entry["params"].append(
                    {
                        "name": pref.param_name,
                        "shape": list(arr.shape),
                        "count": int(arr.size),
                        "mean": float(np.mean(arr)),
                        "std": float(np.std(arr)),
                        "min": float(np.min(arr)),
                        "max": float(np.max(arr)),
                        "grad_norm": float(np.linalg.norm(pref.grad)),
                    }
                )
            stats.append(entry)
        return stats

    def numerical_gradient_check(
        self,
        embeddings: np.ndarray,
        spatials: np.ndarray,
        target_classes: np.ndarray,
        target_boxes: np.ndarray,
        cap_input_ids: np.ndarray,
        cap_target_ids: np.ndarray,
        pad_id: int,
        eps: float = 1e-5,
        seed: int = 123,
    ) -> list[dict[str, Any]]:
        """Stage 5 Numerical Slope Verification (eps=1e-5) across every trainable tensor."""
        rng = np.random.default_rng(seed)
        outputs = self.forward_train(embeddings, spatials, cap_input_ids)
        loss_info = self.compute_loss(
            outputs, target_classes, target_boxes, cap_target_ids, pad_id
        )
        self.backward(outputs, loss_info, max_grad_norm=None)

        probes = []
        for pref in self.parameters():
            flat_idx = int(rng.integers(0, pref.value.size))
            multi_idx = tuple(int(x) for x in np.unravel_index(flat_idx, pref.value.shape))
            probes.append((pref, multi_idx, float(pref.grad[multi_idx])))

        def eval_loss() -> float:
            out = self.forward_train(embeddings, spatials, cap_input_ids)
            return float(
                self.compute_loss(out, target_classes, target_boxes, cap_target_ids, pad_id)[
                    "total_loss"
                ]
            )

        results: list[dict[str, Any]] = []
        for pref, multi_idx, ana_grad in probes:
            orig = float(pref.value[multi_idx])
            pref.value[multi_idx] = orig + eps
            l_plus = eval_loss()
            pref.value[multi_idx] = orig - eps
            l_minus = eval_loss()
            pref.value[multi_idx] = orig

            num_grad = (l_plus - l_minus) / (2.0 * eps)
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

    def train_on_custom_features(
        self,
        embeddings: np.ndarray,
        spatials: np.ndarray,
        target_classes: np.ndarray,
        target_boxes: np.ndarray,
        cap_in: np.ndarray,
        cap_tg: np.ndarray,
        pad_id: int,
        epochs: int = 50,
        batch_size: int = 16,
        base_lr: float = 0.005,
        optimizer_name: str = "adam",
        anneal_schedule: str = "cosine",
        on_epoch: Callable[[dict[str, Any]], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Train pure-math heads rapidly over extracted ResNet18 features."""
        n = embeddings.shape[0]
        if n == 0:
            return []

        norm_name = optimizer_name.strip().lower()
        if norm_name == "sgd":
            opt = SGD(lr=base_lr, weight_decay=1e-4)
        elif norm_name in ("momentum", "sgd_momentum"):
            opt = SGDMomentum(lr=base_lr, momentum=0.9, weight_decay=1e-4)
        else:
            opt = Adam(lr=base_lr, weight_decay=1e-4)

        rng = np.random.default_rng(self.seed + n)
        history: list[dict[str, Any]] = []

        for ep in range(epochs):
            if should_stop and should_stop():
                break
            cur_lr = compute_annealed_lr(base_lr, ep, epochs, schedule=anneal_schedule)
            opt.lr = cur_lr
            perm = rng.permutation(n)

            b_losses, b_accs, b_ious, b_toks = [], [], [], []
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                outs = self.forward_train(embeddings[idx], spatials[idx], cap_in[idx])
                info = self.compute_loss(
                    outs, target_classes[idx], target_boxes[idx], cap_tg[idx], pad_id
                )
                self.backward(outs, info, max_grad_norm=5.0)
                opt.step(self.parameters())
                b_losses.append(info["total_loss"])
                b_accs.append(info["cls_acc"])
                b_ious.append(info["mean_iou"])
                b_toks.append(info["tok_acc"])

            rec = {
                "epoch": ep + 1,
                "total_epochs": epochs,
                "lr": float(cur_lr),
                "train_loss": float(np.mean(b_losses)),
                "train_acc": float(np.mean(b_accs)),
                "train_iou": float(np.mean(b_ious)),
                "train_tok_acc": float(np.mean(b_toks)),
            }
            history.append(rec)
            if on_epoch:
                on_epoch(rec)

        self.calibrate_prototypes(embeddings, target_classes)
        return history

    def detect_multi_objects(
        self,
        prop_embeddings: np.ndarray,
        prop_spatials: np.ndarray,
        prop_boxes: np.ndarray,
        classes: list[str],
        score_threshold: float = 0.44,
        max_detections: int = 5,
    ) -> list[dict[str, Any]]:
        """Score 7x7 spatial proposals with pure-math MLP + Prototypes and apply NMS."""
        from .math_ops import non_max_suppression

        if prop_embeddings.shape[0] == 0 or len(classes) == 0:
            return []

        emb_norm = self.normalize_embeddings(prop_embeddings)
        visual_fp = self.fp_act.forward(self.fp_fc.forward(emb_norm))
        cls_h = self.cls_act1.forward(self.cls_fc1.forward(visual_fp))
        mlp_probs = softmax(self.cls_out.forward(cls_h), axis=-1)

        if self.proto_centroids is not None and self.proto_centroids.shape[0] == self.num_classes:
            sims_mat = (emb_norm @ self.proto_centroids.T).astype(np.float64)
            proto_probs = softmax(sims_mat * 12.0, axis=-1)
            fused = 0.65 * mlp_probs + 0.35 * proto_probs
            max_sims = np.max(sims_mat, axis=-1)
        else:
            fused = mlp_probs
            max_sims = np.ones((prop_embeddings.shape[0],), dtype=np.float64)

        box_in = np.concatenate([visual_fp, prop_spatials], axis=1)
        box_h = self.box_act1.forward(self.box_fc1.forward(box_in))
        head_boxes = sigmoid(self.box_out.forward(box_h))

        top_cls = np.argmax(fused, axis=-1)
        top_scores = fused[np.arange(fused.shape[0]), top_cls]

        eff_thresh = score_threshold if self.num_classes >= 2 else 0.35
        keep_mask = top_scores >= eff_thresh
        if not np.any(keep_mask):
            keep_mask[int(np.argmax(top_scores))] = True

        cand_boxes = 0.65 * prop_boxes[keep_mask] + 0.35 * head_boxes[keep_mask]
        cand_scores = top_scores[keep_mask]
        cand_cls = top_cls[keep_mask]
        cand_sims = max_sims[keep_mask]

        kept = non_max_suppression(
            cand_boxes,
            cand_scores,
            class_ids=cand_cls,
            iou_threshold=0.35,
            cross_class_iou=0.45,
            one_per_class=True,
            max_detections=max_detections,
        )

        detections: list[dict[str, Any]] = []
        for k in kept:
            bx = cand_boxes[k]
            c_idx = int(cand_cls[k])
            detections.append(
                {
                    "class_name": classes[c_idx],
                    "confidence": round(float(cand_scores[k]), 4),
                    "cosine_similarity": round(float(cand_sims[k]), 4),
                    "bbox": {
                        "cx": round(float(bx[0]), 4),
                        "cy": round(float(bx[1]), 4),
                        "w": round(float(bx[2]), 4),
                        "h": round(float(bx[3]), 4),
                    },
                }
            )
        return detections

    def evaluate_metrics(
        self,
        embeddings: np.ndarray,
        spatials: np.ndarray,
        target_classes: np.ndarray,
        target_boxes: np.ndarray,
        classes: list[str],
    ) -> dict[str, Any]:
        """Compute accuracy, mean IoU, per-class accuracy, and confusion matrix."""
        c_count = len(classes)
        if embeddings.shape[0] == 0 or c_count == 0:
            return {"accuracy": 0.0, "mean_iou": 0.0, "confusion_matrix": [], "per_class": []}

        emb_norm = self.normalize_embeddings(embeddings)
        visual_fp = self.fp_act.forward(self.fp_fc.forward(emb_norm))
        cls_h = self.cls_act1.forward(self.cls_fc1.forward(visual_fp))
        mlp_probs = softmax(self.cls_out.forward(cls_h), axis=-1)
        if self.proto_centroids is not None and self.proto_centroids.shape[0] == self.num_classes:
            sims_mat = (emb_norm @ self.proto_centroids.T).astype(np.float64)
            fused = 0.65 * mlp_probs + 0.35 * softmax(sims_mat * 12.0, axis=-1)
        else:
            fused = mlp_probs

        box_in = np.concatenate([visual_fp, spatials], axis=1)
        box_h = self.box_act1.forward(self.box_fc1.forward(box_in))
        pred_boxes = sigmoid(self.box_out.forward(box_h))

        pred_cls = np.argmax(fused, axis=-1)
        acc = float(np.mean(pred_cls == target_classes))
        mean_iou = float(np.mean(compute_iou(pred_boxes, target_boxes)))

        cm = np.zeros((c_count, c_count), dtype=np.int64)
        for t, p in zip(target_classes, pred_cls):
            cm[int(t), int(p)] += 1

        per_class = []
        for idx, name in enumerate(classes):
            total_c = int(np.sum(cm[idx, :]))
            correct_c = int(cm[idx, idx])
            per_class.append(
                {
                    "class_name": name,
                    "support": total_c,
                    "correct": correct_c,
                    "accuracy": round(correct_c / float(max(1, total_c)), 4),
                }
            )

        return {
            "accuracy": round(acc, 4),
            "mean_iou": round(mean_iou, 4),
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
        }

    def save(self, directory: str | Path, extra_meta: dict[str, Any] | None = None) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays = {f"{p.layer_name}__{p.param_name}": p.value for p in self.parameters()}
        if self.proto_centroids is not None:
            arrays["__proto_centroids__"] = self.proto_centroids
        np.savez(out_dir / "custom_head_weights.npz", **arrays)
        meta = {
            "num_classes": self.num_classes,
            "vocab_size": self.vocab_size,
            "embed_dim": self.embed_dim,
            "fp_dim": self.fp_dim,
            "spatial_dim": self.spatial_dim,
            "rnn_hidden_dim": self.rnn_hidden_dim,
            "leaky_alpha": self.leaky_alpha,
            "seed": self.seed,
            "ood_cos_threshold": self.ood_cos_threshold,
            **(extra_meta or {}),
        }
        (out_dir / "custom_head_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> tuple["PureMathHybridDetector", dict[str, Any]]:
        in_dir = Path(directory)
        meta = json.loads((in_dir / "custom_head_meta.json").read_text(encoding="utf-8"))
        model = cls(
            num_classes=int(meta["num_classes"]),
            vocab_size=int(meta["vocab_size"]),
            embed_dim=int(meta.get("embed_dim", 512)),
            fp_dim=int(meta.get("fp_dim", 128)),
            spatial_dim=int(meta.get("spatial_dim", 49)),
            rnn_hidden_dim=int(meta.get("rnn_hidden_dim", 64)),
            leaky_alpha=float(meta.get("leaky_alpha", 0.05)),
            seed=int(meta.get("seed", 42)),
        )
        model.ood_cos_threshold = float(meta.get("ood_cos_threshold", 0.60))
        weights = np.load(in_dir / "custom_head_weights.npz")
        for pref in model.parameters():
            key = f"{pref.layer_name}__{pref.param_name}"
            if key in weights and weights[key].shape == pref.value.shape:
                pref.value[...] = weights[key]
        if "__proto_centroids__" in weights:
            model.proto_centroids = weights["__proto_centroids__"].copy()
        return model, meta
