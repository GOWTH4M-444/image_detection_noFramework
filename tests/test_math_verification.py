"""Stage 5 mathematical verification tests (pure math, numerical gradient check, dynamic expansion)."""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_engine import SCENE_CLASSES, SyntheticDataset, Vocabulary, normalize_bbox
from data_engine.foreground import estimate_foreground_bbox_and_attrs
from nn_core import MultiTaskVisionModel
from nn_core.trainer import evaluate_split, run_single_sample_overfit, train_minibatch_curriculum


def test_stage1_standardization_and_vocab() -> None:
    vocab = Vocabulary.build_from_captions(["a red car on a road"])
    inp, tgt = vocab.encode_caption("a red car on a road", max_len=10)
    assert inp[0] == vocab.start_id
    assert tgt[-1] == vocab.pad_id
    assert vocab.end_id in tgt
    one_hot = vocab.to_one_hot(inp)
    assert one_hot.shape == (10, len(vocab))
    assert np.allclose(np.sum(one_hot, axis=1), 1.0)

    box = normalize_bbox(16, 16, 48, 48, 64, 64)
    assert np.allclose(box, [0.5, 0.5, 0.5, 0.5])


def test_foreground_contrast_bbox_estimator() -> None:
    img = np.full((32, 32, 3), 25, dtype=np.uint8)
    img[8:22, 10:24] = np.array([235, 235, 240], dtype=np.uint8)
    attrs = estimate_foreground_bbox_and_attrs(img)
    cx, cy, w, h = attrs["bbox"]
    assert 0.35 < cx < 0.65
    assert 0.30 < cy < 0.65
    assert w > 0.25 and h > 0.25
    assert attrs["color"] == "white"


def test_stage5_numerical_gradient_check() -> None:
    """Verify analytical backpropagation matches finite differences (eps=1e-5) across all layers."""
    dataset = SyntheticDataset(num_train=12, num_val=6, seed=101)
    model = MultiTaskVisionModel(
        num_classes=len(SCENE_CLASSES),
        vocab_size=len(dataset.vocab),
        seed=42,
    )
    results = model.numerical_gradient_check(
        images=dataset.train_images[:2],
        target_classes=dataset.train_classes[:2],
        target_boxes=dataset.train_boxes[:2],
        cap_input_ids=dataset.train_cap_in[:2],
        cap_target_ids=dataset.train_cap_tg[:2],
        pad_id=dataset.vocab.pad_id,
        eps=1e-5,
        seed=321,
    )
    assert len(results) >= 18
    for item in results:
        assert item["passed"], (
            f"Gradient check failed at {item['layer']}.{item['param']}{item['index']}: "
            f"ana={item['analytical']}, num={item['numerical']}, rel={item['rel_error']}"
        )


def test_stage5_single_sample_memorization() -> None:
    """Verify network can overfit 1 image: near-zero loss, exact class, high IoU, exact caption."""
    dataset = SyntheticDataset(num_train=12, num_val=6, seed=202)
    model = MultiTaskVisionModel(
        num_classes=len(SCENE_CLASSES),
        vocab_size=len(dataset.vocab),
        seed=17,
    )
    res = run_single_sample_overfit(
        model,
        dataset,
        sample_idx=0,
        steps=120,
        lr=0.003,
        optimizer_name="adam",
    )
    assert res["final_loss"] < 0.08
    assert res["class_match"] is True
    assert res["final_iou"] > 0.85
    assert res["caption_exact_match"] is True


def test_stage5_minibatch_generalization_and_expansion() -> None:
    """Verify mini-batch training improves validation metrics and supports dynamic class expansion."""
    dataset = SyntheticDataset(num_train=180, num_val=36, seed=777)
    model = MultiTaskVisionModel(
        num_classes=len(SCENE_CLASSES),
        vocab_size=len(dataset.vocab),
        seed=42,
    )
    before = evaluate_split(model, dataset, split="val")
    history = train_minibatch_curriculum(
        model,
        dataset,
        epochs=10,
        batch_size=24,
        base_lr=0.003,
        optimizer_name="adam",
        anneal_schedule="cosine",
        box_weight=6.0,
        augment=False,
    )
    after = history[-1]
    assert after["val_loss"] < before["total_loss"]
    assert after["val_acc"] > 0.70
    assert model.class_centroids is not None

    # Dynamic expansion preserves existing weights while growing class & vocab dimensions
    old_w = model.cls_out.W.copy()
    model.expand_classes_and_vocab(len(SCENE_CLASSES) + 2, len(dataset.vocab) + 3)
    assert model.cls_out.W.shape[1] == len(SCENE_CLASSES) + 2
    assert np.allclose(model.cls_out.W[:, : len(SCENE_CLASSES)], old_w)
    assert model.cap_rnn.vocab_size == len(dataset.vocab) + 3


def test_saliency_and_pure_math_isolation(tmp_path: Path) -> None:
    """Verify saliency attribution, save/load roundtrip, and zero torch/tf imports."""
    import sys as _sys

    assert "torch" not in _sys.modules
    assert "tensorflow" not in _sys.modules

    dataset = SyntheticDataset(num_train=12, num_val=6, seed=303)
    model = MultiTaskVisionModel(
        num_classes=len(SCENE_CLASSES),
        vocab_size=len(dataset.vocab),
        seed=7,
    )
    model.calibrate_ood(dataset.train_images, dataset.train_classes)
    img = dataset.val_images[0:1]
    pred1 = model.predict(img, dataset.vocab.start_id, dataset.vocab.end_id, dataset.max_seq_len)
    assert pred1["saliency"].shape == (32, 32)
    assert float(np.min(pred1["saliency"])) >= 0.0
    assert float(np.max(pred1["saliency"])) <= 1.0 + 1e-9

    ckpt_dir = tmp_path / "ckpt"
    model.save(ckpt_dir)
    model2 = MultiTaskVisionModel(
        num_classes=len(SCENE_CLASSES),
        vocab_size=len(dataset.vocab),
        seed=999,
    )
    model2.load_weights(ckpt_dir / "weights.npz", meta_path=ckpt_dir / "model_meta.json")
    pred2 = model2.predict(img, dataset.vocab.start_id, dataset.vocab.end_id, dataset.max_seq_len)
    assert np.allclose(pred1["class_probs"], pred2["class_probs"])
    assert np.allclose(pred1["bbox"], pred2["bbox"])


def test_hybrid_head_gradient_check_and_custom_training() -> None:
    """Verify pure-math HybridHead numerical gradients (eps=1e-5) and fast custom training."""
    from nn_core.hybrid_head import PureMathHybridDetector

    vocab = Vocabulary.build_from_captions(
        ["a small white bird in the center", "a large red mug on the left"]
    )
    model = PureMathHybridDetector(num_classes=2, vocab_size=len(vocab), seed=99)

    rng = np.random.default_rng(123)
    embs = rng.standard_normal((2, 512)).astype(np.float64)
    spats = rng.uniform(0.0, 1.0, size=(2, 49)).astype(np.float64)
    clss = np.array([0, 1], dtype=np.int64)
    boxes = np.array([[0.5, 0.5, 0.4, 0.4], [0.3, 0.5, 0.5, 0.4]], dtype=np.float64)
    c1_in, c1_tg = vocab.encode_caption("a small white bird in the center", 10)
    c2_in, c2_tg = vocab.encode_caption("a large red mug on the left", 10)
    cap_in = np.stack([c1_in, c2_in], axis=0)
    cap_tg = np.stack([c1_tg, c2_tg], axis=0)

    checks = model.numerical_gradient_check(
        embs, spats, clss, boxes, cap_in, cap_tg, pad_id=vocab.pad_id, eps=1e-5
    )
    assert len(checks) >= 12
    for c in checks:
        assert c["passed"], f"Failed at {c['layer']}.{c['param']}: {c}"

    hist = model.train_on_custom_features(
        embs, spats, clss, boxes, cap_in, cap_tg, pad_id=vocab.pad_id, epochs=40, base_lr=0.008
    )
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    assert hist[-1]["train_acc"] == 1.0
    assert hist[-1]["train_iou"] > 0.85


def test_nms_confusion_matrix_and_hybrid_save_load(tmp_path: Path) -> None:
    """Verify pure-math NMS, evaluation confusion matrix, and HybridHead save/load roundtrip."""
    from nn_core.hybrid_head import PureMathHybridDetector
    from nn_core.math_ops import non_max_suppression

    boxes = np.array(
        [
            [0.3, 0.5, 0.3, 0.3],
            [0.32, 0.52, 0.3, 0.3],  # heavy overlap with box 0
            [0.75, 0.5, 0.3, 0.3],   # separate object
        ],
        dtype=np.float64,
    )
    scores = np.array([0.95, 0.80, 0.88], dtype=np.float64)
    cls_ids = np.array([0, 0, 1], dtype=np.int64)
    kept = non_max_suppression(boxes, scores, class_ids=cls_ids, iou_threshold=0.45)
    assert kept == [0, 2]

    vocab = Vocabulary.build_from_captions(["a cat", "a mug"])
    model = PureMathHybridDetector(num_classes=2, vocab_size=len(vocab), seed=55)
    rng = np.random.default_rng(7)
    embs = rng.standard_normal((4, 512)).astype(np.float64)
    spats = rng.uniform(0.0, 1.0, size=(4, 49)).astype(np.float64)
    clss = np.array([0, 0, 1, 1], dtype=np.int64)
    tboxes = np.array([[0.5, 0.5, 0.4, 0.4]] * 4, dtype=np.float64)
    c_in, c_tg = zip(*[vocab.encode_caption(c, 8) for c in ["a cat", "a cat", "a mug", "a mug"]])
    model.train_on_custom_features(
        embs, spats, clss, tboxes, np.stack(c_in), np.stack(c_tg), vocab.pad_id, epochs=25, base_lr=0.01
    )

    ev = model.evaluate_metrics(embs, spats, clss, tboxes, ["cat", "mug"])
    assert ev["accuracy"] == 1.0
    assert ev["confusion_matrix"] == [[2, 0], [0, 2]]

    save_dir = tmp_path / "hybrid_ckpt"
    model.save(save_dir)
    loaded, _ = PureMathHybridDetector.load(save_dir)
    p1 = model.predict(embs[0], spats[0], vocab.start_id, vocab.end_id, 8)
    p2 = loaded.predict(embs[0], spats[0], vocab.start_id, vocab.end_id, 8)
    assert np.allclose(p1["class_probs"], p2["class_probs"])
    assert np.allclose(p1["bbox"], p2["bbox"])


def test_clip_bpe_tokenizer_and_pure_numpy_clip() -> None:
    """Verify pure-Python CLIP BPE tokenization and PureNumpyCLIP zero-torch execution."""
    import sys as _sys
    from PIL import Image
    from nn_core.clip_numpy import PureNumpyCLIP, preprocess_clip_224

    clip = PureNumpyCLIP("checkpoints/clip")
    ids, eos_pos = clip.tokenizer.encode("a photo of a white bird")
    assert ids[0] == clip.tokenizer.start_id
    assert ids[eos_pos] == clip.tokenizer.end_id
    assert eos_pos == 7

    img = Image.open("static/demo_photos/cat.jpg")
    prep = preprocess_clip_224(img, preserve_aspect=True)
    out = clip.encode_image(prep["model_batch"])
    assert out["embedding_512"].shape == (512,)
    assert out["spatial_7x7"].shape == (512, 7, 7)

    lbls, probs, _ = clip.zero_shot_classify(out["embedding_512"], labels=["bird", "dog", "cat", "car"])
    assert lbls[int(np.argmax(probs))] == "cat"
    assert "torch" not in _sys.modules
    assert "tensorflow" not in _sys.modules
