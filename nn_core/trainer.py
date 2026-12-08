"""Stage 5 training curriculum, single-sample memorization, augmentation, and custom fine-tuning."""

from __future__ import annotations

import time
from typing import Any, Callable
import numpy as np

from .model import MultiTaskVisionModel
from .optimizers import Adam, Optimizer, SGDMomentum, SGD, compute_annealed_lr


def _dataset_classes(dataset: Any) -> list[str]:
    if hasattr(dataset, "classes"):
        return list(dataset.classes)
    from data_engine.synthetic import SCENE_CLASSES

    return list(SCENE_CLASSES)


def build_optimizer(name: str, lr: float, weight_decay: float = 1e-4) -> Optimizer:
    norm = name.strip().lower()
    if norm == "sgd":
        return SGD(lr=lr, weight_decay=weight_decay)
    if norm in ("momentum", "sgd_momentum"):
        return SGDMomentum(lr=lr, momentum=0.9, weight_decay=weight_decay)
    if norm == "adam":
        return Adam(lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{name}'. Expected sgd, momentum, or adam.")


def augment_minibatch(
    imgs: np.ndarray,
    boxes: np.ndarray,
    cap_in: np.ndarray,
    cap_tg: np.ndarray,
    left_id: int | None,
    right_id: int | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-math horizontal flip & subtle brightness/contrast jitter for generalization."""
    out_imgs = imgs.copy()
    out_boxes = boxes.copy()
    out_cin = cap_in.copy()
    out_ctg = cap_tg.copy()

    b = out_imgs.shape[0]
    flip_mask = rng.random(b) < 0.5
    if np.any(flip_mask):
        out_imgs[flip_mask] = out_imgs[flip_mask, :, :, ::-1]
        out_boxes[flip_mask, 0] = 1.0 - out_boxes[flip_mask, 0]
        if left_id is not None and right_id is not None:
            for arr in (out_cin, out_ctg):
                sub = arr[flip_mask]
                is_left = sub == left_id
                is_right = sub == right_id
                sub[is_left] = right_id
                sub[is_right] = left_id
                arr[flip_mask] = sub

    # Mild brightness scaling in [-1, 1]
    scales = rng.uniform(0.92, 1.08, size=(b, 1, 1, 1))
    shifts = rng.uniform(-0.06, 0.06, size=(b, 1, 1, 1))
    out_imgs = np.clip(out_imgs * scales + shifts, -1.0, 1.0)
    return out_imgs, out_boxes, out_cin, out_ctg


def evaluate_split(
    model: MultiTaskVisionModel,
    dataset: Any,
    split: str = "val",
    cls_weight: float = 1.0,
    box_weight: float = 5.0,
    cap_weight: float = 1.0,
    batch_size: int = 128,
) -> dict[str, float]:
    if split == "train":
        imgs, cls_y, box_y, cap_in, cap_tg = (
            dataset.train_images,
            dataset.train_classes,
            dataset.train_boxes,
            dataset.train_cap_in,
            dataset.train_cap_tg,
        )
    else:
        imgs, cls_y, box_y, cap_in, cap_tg = (
            dataset.val_images,
            dataset.val_classes,
            dataset.val_boxes,
            dataset.val_cap_in,
            dataset.val_cap_tg,
        )

    n = imgs.shape[0]
    if n == 0:
        return {"total_loss": 0.0, "cls_loss": 0.0, "box_loss": 0.0, "cap_loss": 0.0, "cls_acc": 0.0, "mean_iou": 0.0, "tok_acc": 0.0}

    totals = {"total_loss": 0.0, "cls_loss": 0.0, "box_loss": 0.0, "cap_loss": 0.0, "cls_acc": 0.0, "mean_iou": 0.0, "tok_acc": 0.0}
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        w = float(end - start) / float(n)
        outputs = model.forward_train(imgs[start:end], cap_in[start:end])
        info = model.compute_loss(
            outputs,
            cls_y[start:end],
            box_y[start:end],
            cap_tg[start:end],
            pad_id=dataset.vocab.pad_id,
            cls_weight=cls_weight,
            box_weight=box_weight,
            cap_weight=cap_weight,
        )
        for k in totals:
            totals[k] += info[k] * w
    return totals


def run_single_sample_overfit(
    model: MultiTaskVisionModel,
    dataset: Any,
    sample_idx: int = 0,
    steps: int = 120,
    lr: float = 0.008,
    optimizer_name: str = "adam",
    box_weight: float = 5.0,
) -> dict[str, Any]:
    """Stage 5 Single-Sample Memorization Test on 1 image."""
    classes = _dataset_classes(dataset)
    sample = dataset.train_samples[sample_idx]
    img = dataset.train_images[sample_idx : sample_idx + 1]
    cls_y = dataset.train_classes[sample_idx : sample_idx + 1]
    box_y = dataset.train_boxes[sample_idx : sample_idx + 1]
    cap_in = dataset.train_cap_in[sample_idx : sample_idx + 1]
    cap_tg = dataset.train_cap_tg[sample_idx : sample_idx + 1]

    opt = build_optimizer(optimizer_name, lr, weight_decay=0.0)
    history: list[dict[str, float]] = []

    for step in range(steps):
        outputs = model.forward_train(img, cap_in)
        loss_info = model.compute_loss(
            outputs,
            cls_y,
            box_y,
            cap_tg,
            pad_id=dataset.vocab.pad_id,
            cls_weight=1.0,
            box_weight=box_weight,
            cap_weight=1.0,
        )
        model.backward(outputs, loss_info, max_grad_norm=5.0)
        opt.step(model.parameters())

        if step == 0 or (step + 1) % 10 == 0 or step == steps - 1:
            history.append(
                {
                    "step": float(step + 1),
                    "total_loss": loss_info["total_loss"],
                    "cls_loss": loss_info["cls_loss"],
                    "box_loss": loss_info["box_loss"],
                    "cap_loss": loss_info["cap_loss"],
                    "iou": loss_info["mean_iou"],
                    "tok_acc": loss_info["tok_acc"],
                }
            )

    pred = model.predict(
        img,
        start_id=dataset.vocab.start_id,
        end_id=dataset.vocab.end_id,
        max_len=dataset.max_seq_len,
    )
    pred_tokens = [s["predicted_id"] for s in pred["caption_steps"]]
    pred_caption = dataset.vocab.decode_ids(pred_tokens)
    pred_class = classes[pred["pred_class_idx"]]

    return {
        "sample": sample.to_preview_dict(),
        "history": history,
        "initial_loss": history[0]["total_loss"],
        "final_loss": history[-1]["total_loss"],
        "predicted_class": pred_class,
        "predicted_bbox": [float(v) for v in pred["bbox"]],
        "predicted_caption": pred_caption,
        "final_iou": history[-1]["iou"],
        "caption_exact_match": pred_caption == sample.caption,
        "class_match": pred_class == sample.class_name,
    }


def train_minibatch_curriculum(
    model: MultiTaskVisionModel,
    dataset: Any,
    epochs: int = 30,
    batch_size: int = 32,
    base_lr: float = 0.0035,
    optimizer_name: str = "adam",
    anneal_schedule: str = "cosine",
    box_weight: float = 6.0,
    preview_val_idx: int = 0,
    seed: int = 99,
    augment: bool = True,
    weight_decay: float = 1e-4,
    custom_oversample: int = 12,
    on_epoch: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Stage 5 Mini-Batch Generalization with Augmentation, LR Annealing, and OOD Calibration."""
    classes = _dataset_classes(dataset)
    model.expand_classes_and_vocab(len(classes), len(dataset.vocab))

    rng = np.random.default_rng(seed)
    opt = build_optimizer(optimizer_name, base_lr, weight_decay=weight_decay)
    n_train = dataset.train_images.shape[0]
    history: list[dict[str, Any]] = []

    left_id = dataset.vocab.token_to_id.get("left")
    right_id = dataset.vocab.token_to_id.get("right")

    custom_indices = np.array(
        [i for i, s in enumerate(dataset.train_samples) if getattr(s, "is_custom", False)],
        dtype=np.int64,
    )
    base_indices = np.arange(n_train, dtype=np.int64)

    preview_sample = dataset.val_samples[preview_val_idx]
    preview_img = dataset.val_images[preview_val_idx : preview_val_idx + 1]

    for epoch in range(epochs):
        if should_stop and should_stop():
            break

        t0 = time.perf_counter()
        cur_lr = compute_annealed_lr(
            base_lr=base_lr,
            epoch=epoch,
            total_epochs=epochs,
            schedule=anneal_schedule,
        )
        opt.lr = cur_lr

        if custom_indices.size > 0 and custom_oversample > 1:
            repeated = np.repeat(custom_indices, custom_oversample)
            epoch_pool = np.concatenate([base_indices, repeated])
        else:
            epoch_pool = base_indices

        perm = epoch_pool[rng.permutation(epoch_pool.shape[0])]
        batch_losses: list[float] = []
        batch_cls_losses: list[float] = []
        batch_box_losses: list[float] = []
        batch_cap_losses: list[float] = []
        batch_accs: list[float] = []
        batch_ious: list[float] = []
        batch_tok_accs: list[float] = []
        last_grad_norm = 0.0

        for start in range(0, perm.shape[0], batch_size):
            if should_stop and should_stop():
                break
            idx = perm[start : start + batch_size]
            b_imgs = dataset.train_images[idx]
            b_cls = dataset.train_classes[idx]
            b_box = dataset.train_boxes[idx]
            b_cin = dataset.train_cap_in[idx]
            b_ctg = dataset.train_cap_tg[idx]

            if augment:
                b_imgs, b_box, b_cin, b_ctg = augment_minibatch(
                    b_imgs, b_box, b_cin, b_ctg, left_id, right_id, rng
                )

            outputs = model.forward_train(b_imgs, b_cin)
            loss_info = model.compute_loss(
                outputs,
                b_cls,
                b_box,
                b_ctg,
                pad_id=dataset.vocab.pad_id,
                cls_weight=1.0,
                box_weight=box_weight,
                cap_weight=1.0,
            )
            last_grad_norm = model.backward(outputs, loss_info, max_grad_norm=5.0)
            opt.step(model.parameters())

            batch_losses.append(loss_info["total_loss"])
            batch_cls_losses.append(loss_info["cls_loss"])
            batch_box_losses.append(loss_info["box_loss"])
            batch_cap_losses.append(loss_info["cap_loss"])
            batch_accs.append(loss_info["cls_acc"])
            batch_ious.append(loss_info["mean_iou"])
            batch_tok_accs.append(loss_info["tok_acc"])

        val_metrics = evaluate_split(
            model, dataset, split="val", cls_weight=1.0, box_weight=box_weight, cap_weight=1.0
        )
        pred = model.predict(
            preview_img,
            start_id=dataset.vocab.start_id,
            end_id=dataset.vocab.end_id,
            max_len=dataset.max_seq_len,
        )
        preview_caption = dataset.vocab.decode_ids(
            [s["predicted_id"] for s in pred["caption_steps"]]
        )

        record = {
            "epoch": epoch + 1,
            "total_epochs": epochs,
            "lr": float(cur_lr),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "grad_norm": float(last_grad_norm),
            "train_loss": float(np.mean(batch_losses)) if batch_losses else 0.0,
            "train_cls_loss": float(np.mean(batch_cls_losses)) if batch_cls_losses else 0.0,
            "train_box_loss": float(np.mean(batch_box_losses)) if batch_box_losses else 0.0,
            "train_cap_loss": float(np.mean(batch_cap_losses)) if batch_cap_losses else 0.0,
            "train_acc": float(np.mean(batch_accs)) if batch_accs else 0.0,
            "train_iou": float(np.mean(batch_ious)) if batch_ious else 0.0,
            "train_tok_acc": float(np.mean(batch_tok_accs)) if batch_tok_accs else 0.0,
            "val_loss": val_metrics["total_loss"],
            "val_acc": val_metrics["cls_acc"],
            "val_iou": val_metrics["mean_iou"],
            "val_tok_acc": val_metrics["tok_acc"],
            "preview": {
                "target_class": preview_sample.class_name,
                "target_bbox": [float(v) for v in preview_sample.bbox],
                "target_caption": preview_sample.caption,
                "pred_class": classes[pred["pred_class_idx"]],
                "pred_bbox": [float(v) for v in pred["bbox"]],
                "pred_caption": preview_caption,
            },
        }
        history.append(record)
        if on_epoch:
            on_epoch(record)

    # Calibrate fingerprint centroids for OOD unfamiliar-image detection
    model.calibrate_ood(dataset.train_images, dataset.train_classes)
    return history


def train_custom_adapter(
    model: MultiTaskVisionModel,
    dataset: Any,
    epochs: int = 12,
    batch_size: int = 16,
    base_lr: float = 0.0025,
    box_weight: float = 6.0,
    seed: int = 2026,
    on_epoch: Callable[[dict[str, Any]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> list[dict[str, Any]]:
    """Fast continual fine-tuning focused on user-uploaded custom images + experience replay."""
    classes = _dataset_classes(dataset)
    model.expand_classes_and_vocab(len(classes), len(dataset.vocab))

    custom_indices = np.array(
        [i for i, s in enumerate(dataset.train_samples) if getattr(s, "is_custom", False)],
        dtype=np.int64,
    )
    if custom_indices.size == 0:
        return train_minibatch_curriculum(
            model,
            dataset,
            epochs=epochs,
            batch_size=batch_size,
            base_lr=base_lr,
            box_weight=box_weight,
            seed=seed,
            on_epoch=on_epoch,
            should_stop=should_stop,
        )

    rng = np.random.default_rng(seed)
    opt = Adam(lr=base_lr, weight_decay=1e-4)
    left_id = dataset.vocab.token_to_id.get("left")
    right_id = dataset.vocab.token_to_id.get("right")

    regular_indices = np.array(
        [i for i, s in enumerate(dataset.train_samples) if not getattr(s, "is_custom", False)],
        dtype=np.int64,
    )

    # Preview on the latest custom uploaded image!
    prev_idx = int(custom_indices[-1])
    prev_sample = dataset.train_samples[prev_idx]
    prev_img = dataset.train_images[prev_idx : prev_idx + 1]

    history: list[dict[str, Any]] = []
    for epoch in range(epochs):
        if should_stop and should_stop():
            break
        t0 = time.perf_counter()
        cur_lr = compute_annealed_lr(base_lr, epoch, epochs, schedule="cosine")
        opt.lr = cur_lr

        # Balance ~50% custom uploaded images (augmented) + ~50% replay from base dataset
        c_rep = max(8, min(64, int(160 / max(1, custom_indices.size))))
        custom_pool = np.repeat(custom_indices, c_rep)
        replay_n = min(regular_indices.shape[0], custom_pool.shape[0])
        replay_pool = (
            rng.choice(regular_indices, size=replay_n, replace=False)
            if replay_n > 0
            else np.array([], dtype=np.int64)
        )
        epoch_pool = np.concatenate([custom_pool, replay_pool])
        perm = epoch_pool[rng.permutation(epoch_pool.shape[0])]

        b_losses, b_accs, b_ious, b_toks = [], [], [], []
        last_grad = 0.0
        for start in range(0, perm.shape[0], batch_size):
            if should_stop and should_stop():
                break
            idx = perm[start : start + batch_size]
            b_imgs, b_box, b_cin, b_ctg = augment_minibatch(
                dataset.train_images[idx],
                dataset.train_boxes[idx],
                dataset.train_cap_in[idx],
                dataset.train_cap_tg[idx],
                left_id,
                right_id,
                rng,
            )
            b_cls = dataset.train_classes[idx]

            outputs = model.forward_train(b_imgs, b_cin)
            loss_info = model.compute_loss(
                outputs,
                b_cls,
                b_box,
                b_ctg,
                pad_id=dataset.vocab.pad_id,
                cls_weight=1.0,
                box_weight=box_weight,
                cap_weight=1.0,
            )
            last_grad = model.backward(outputs, loss_info, max_grad_norm=5.0)
            opt.step(model.parameters())

            b_losses.append(loss_info["total_loss"])
            b_accs.append(loss_info["cls_acc"])
            b_ious.append(loss_info["mean_iou"])
            b_toks.append(loss_info["tok_acc"])

        val_metrics = evaluate_split(model, dataset, split="val", box_weight=box_weight)
        pred = model.predict(
            prev_img,
            start_id=dataset.vocab.start_id,
            end_id=dataset.vocab.end_id,
            max_len=dataset.max_seq_len,
        )
        preview_caption = dataset.vocab.decode_ids(
            [s["predicted_id"] for s in pred["caption_steps"]]
        )

        rec = {
            "epoch": epoch + 1,
            "total_epochs": epochs,
            "lr": float(cur_lr),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "grad_norm": float(last_grad),
            "train_loss": float(np.mean(b_losses)) if b_losses else 0.0,
            "train_acc": float(np.mean(b_accs)) if b_accs else 0.0,
            "train_iou": float(np.mean(b_ious)) if b_ious else 0.0,
            "train_tok_acc": float(np.mean(b_toks)) if b_toks else 0.0,
            "val_loss": val_metrics["total_loss"],
            "val_acc": val_metrics["cls_acc"],
            "val_iou": val_metrics["mean_iou"],
            "val_tok_acc": val_metrics["tok_acc"],
            "preview": {
                "image_data": prev_sample.to_preview_dict()["image_data"],
                "target_class": prev_sample.class_name,
                "target_bbox": [float(v) for v in prev_sample.bbox],
                "target_caption": prev_sample.caption,
                "pred_class": classes[pred["pred_class_idx"]],
                "pred_bbox": [float(v) for v in pred["bbox"]],
                "pred_caption": preview_caption,
            },
        }
        history.append(rec)
        if on_epoch:
            on_epoch(rec)

    model.calibrate_ood(dataset.train_images, dataset.train_classes)
    return history
