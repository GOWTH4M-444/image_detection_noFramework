"""Generate real-output animated GIFs and verification charts for README.md."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt

from data_engine import Vocabulary, decode_base64_image, describe_cam_region
from nn_core import (
    PureMathHybridDetector,
    PureNumpyCLIP,
    generate_clip_crops,
    preprocess_clip_224,
    spatial_7x7_summary,
)


ASSETS_DIR = ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeui.ttf" if not bold else "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arial.ttf" if not bold else "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _heatmap_pil(arr_2d: np.ndarray, size: tuple[int, int], palette: str = "saliency") -> Image.Image:
    vmin, vmax = float(np.min(arr_2d)), float(np.max(arr_2d))
    span = vmax - vmin
    norm = np.clip((arr_2d - vmin) / span if span > 1e-12 else np.zeros_like(arr_2d), 0.0, 1.0)
    if palette == "red":
        rgb = np.stack([norm * 255, norm * 48, norm * 48], axis=-1)
    elif palette == "green":
        rgb = np.stack([norm * 48, norm * 255, norm * 64], axis=-1)
    elif palette == "blue":
        rgb = np.stack([norm * 48, norm * 120, norm * 255], axis=-1)
    elif palette == "saliency":
        r = np.clip(norm * 1.6, 0.0, 1.0) * 255
        g = np.clip((norm - 0.35) * 1.55, 0.0, 1.0) * 245
        b = np.clip(0.25 + (1.0 - np.abs(norm - 0.3) * 1.8) * 0.65, 0.08, 1.0) * 210
        rgb = np.stack([r, g, b], axis=-1)
    else:
        r = np.clip((norm - 0.35) * 1.55, 0.0, 1.0) * 255 + 12
        g = np.clip(norm * 1.25, 0.0, 1.0) * 225 + 16
        b = np.clip(0.35 + (1.0 - norm) * 0.5, 0.0, 1.0) * (norm * 255 + 24)
        rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1)
    return Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize(size, Image.Resampling.NEAREST)


def build_live_detection_gif(clip: PureNumpyCLIP) -> dict:
    """GIF 1: Animated real-photo open-vocab & multi-object NMS showcase."""
    # Build 4 showcase inputs: cat, coffee, motorcycle, and cat+coffee composite
    cat_pil = Image.open(ROOT / "static/demo_photos/cat.jpg").convert("RGB")
    cof_pil = Image.open(ROOT / "static/demo_photos/coffee.jpg").convert("RGB")
    moto_pil = Image.open(ROOT / "static/demo_photos/motorcycle.jpg").convert("RGB")
    cam_pil = Image.open(ROOT / "static/demo_photos/photographer.jpg").convert("RGB")

    combo_pil = Image.new("RGB", (224, 224))
    combo_pil.paste(cat_pil.resize((112, 224)), (0, 0))
    combo_pil.paste(cof_pil.resize((112, 224)), (112, 0))

    cases = [
        ("Demo: cat.jpg", cat_pil, None),
        ("Demo: coffee.jpg", cof_pil, None),
        ("Demo: motorcycle.jpg", moto_pil, None),
        ("Demo: photographer.jpg", cam_pil, None),
        ("Multi-Object Composite", combo_pil, ["cat", "coffee cup", "bird", "dog"]),
    ]

    observations = []
    frames: list[Image.Image] = []
    durations: list[int] = []

    W, H = 920, 420
    f_title = _font(22, bold=True)
    f_sub = _font(14, bold=False)
    f_big = _font(30, bold=True)
    f_mono = _font(13, bold=False)
    f_sm = _font(13, bold=True)

    box_colors = [(56, 189, 248), (52, 211, 153), (251, 191, 36), (167, 139, 250)]

    for title, pil_img, lbl_override in cases:
        prep = preprocess_clip_224(pil_img, preserve_aspect=True)
        enc = clip.encode_image(prep["model_batch"])
        lbls, probs, txt_mat = clip.zero_shot_classify(enc["embedding_512"], labels=lbl_override)
        top_idx = int(np.argmax(probs))
        top_name = lbls[top_idx]
        top_prob = float(probs[top_idx])
        cam_64, cam_box = clip.compute_text_cam_and_bbox(enc["spatial_7x7"], txt_mat[top_idx])
        dets = clip.detect_multi_objects_zero_shot(enc["spatial_7x7"], labels=lbls, score_threshold=0.35, max_detections=4)
        attrs = describe_cam_region(prep["rgb_uint8"], cam_64, cam_box, top_name)
        caption = attrs["caption"]

        top4 = probs.argsort()[::-1][:4]
        observations.append(
            {
                "title": title,
                "predicted": top_name,
                "confidence": round(top_prob, 4),
                "bbox": [round(x, 4) for x in cam_box],
                "detections": dets,
                "caption": caption,
                "top4": [(lbls[int(i)], round(float(probs[i]), 4)) for i in top4],
            }
        )

        # Render 3 animation subframes per case: (0) CAM scan, (1) Box + bars, (2) Full explanation
        photo_260 = Image.fromarray(prep["rgb_uint8"]).resize((260, 260), Image.Resampling.BILINEAR)
        cam_overlay = _heatmap_pil(cam_64, (260, 260), "saliency")
        blended = Image.blend(photo_260, cam_overlay, alpha=0.42)

        words = caption.split()
        for phase in (0, 1, 2, 3):
            canvas = Image.new("RGB", (W, H), (11, 15, 25))
            draw = ImageDraw.Draw(canvas)

            # Card container
            draw.rounded_rectangle([18, 16, W - 18, H - 16], radius=18, fill=(18, 25, 41), outline=(42, 56, 86), width=2)
            draw.text((38, 30), "Pure-NumPy CLIP Open-Vocab & Multi-Object NMS Detection", fill=(238, 242, 255), font=f_title)
            draw.text((38, 58), f"Input: {title}  |  224×224 EXIF-Preserved  |  Zero PyTorch/TensorFlow", fill=(148, 163, 184), font=f_sub)

            # Left photo pane
            px0, py0 = 38, 96
            img_show = blended if phase == 0 else photo_260
            canvas.paste(img_show, (px0, py0))
            draw.rectangle([px0, py0, px0 + 260, py0 + 260], outline=(56, 72, 108), width=2)

            if phase >= 1:
                show_dets = dets if dets else [{"class_name": top_name, "confidence": top_prob, "bbox": {"cx": cam_box[0], "cy": cam_box[1], "w": cam_box[2], "h": cam_box[3]}}]
                for d_i, det in enumerate(show_dets):
                    col = box_colors[d_i % len(box_colors)]
                    bx = det["bbox"]
                    x1 = px0 + int(max(2, (bx["cx"] - bx["w"] * 0.5) * 260))
                    y1 = py0 + int(max(2, (bx["cy"] - bx["h"] * 0.5) * 260))
                    x2 = px0 + int(min(258, (bx["cx"] + bx["w"] * 0.5) * 260))
                    y2 = py0 + int(min(258, (bx["cy"] + bx["h"] * 0.5) * 260))
                    draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
                    tag = f"{det['class_name']} {det['confidence']*100:.0f}%"
                    ty = max(py0 + 2, y1 - 20)
                    draw.rectangle([x1, ty, x1 + len(tag) * 8 + 10, ty + 18], fill=(11, 15, 25))
                    draw.text((x1 + 5, ty + 2), tag, fill=col, font=f_sm)

            # Right panel
            rx = 330
            draw.text((rx, 96), "HEAD 1 · PREDICTED CONCEPT", fill=(148, 163, 184), font=f_sm)
            draw.text((rx, 114), f"{top_name.upper()}   {top_prob*100:.1f}%", fill=(56, 189, 248), font=f_big)

            # Probability bars
            bar_y = 162
            prog = 0.45 if phase == 0 else (0.85 if phase == 1 else 1.0)
            for idx_p in top4:
                cname = lbls[int(idx_p)]
                cprob = float(probs[int(idx_p)])
                draw.text((rx, bar_y), f"{cname[:13]:13s}", fill=(226, 232, 240), font=f_mono)
                bx_start, bw_max = rx + 125, 340
                draw.rounded_rectangle([bx_start, bar_y + 3, bx_start + bw_max, bar_y + 15], radius=6, fill=(30, 41, 68))
                fill_w = max(4, int(bw_max * cprob * prog))
                draw.rounded_rectangle([bx_start, bar_y + 3, bx_start + fill_w, bar_y + 15], radius=6, fill=(52, 211, 153) if idx_p == top_idx else (56, 189, 248))
                draw.text((bx_start + bw_max + 12, bar_y), f"{cprob*100:5.1f}%", fill=(148, 163, 184), font=f_mono)
                bar_y += 26

            # Explanation box
            draw.rounded_rectangle([rx, 282, W - 38, 366], radius=12, fill=(24, 34, 56), outline=(52, 68, 102), width=1)
            draw.text((rx + 14, 292), "HEAD 3 · NATURAL-LANGUAGE EXPLANATION", fill=(148, 163, 184), font=f_sm)
            if phase == 0:
                vis_words = "Scanning 7×7 spatial patch similarity..."
            elif phase == 1:
                vis_words = " ".join(words[: max(3, len(words) // 2)]) + " ..."
            else:
                vis_words = caption
            draw.text((rx + 14, 318), vis_words, fill=(248, 250, 252), font=_font(16, bold=True))
            draw.text((rx + 14, 343), f"Box [cx={cam_box[0]:.2f}, cy={cam_box[1]:.2f}, w={cam_box[2]:.2f}, h={cam_box[3]:.2f}]", fill=(56, 189, 248), font=f_mono)

            frames.append(canvas)
            durations.append(480 if phase < 2 else (950 if phase == 2 else 1100))

    frames[0].save(
        ASSETS_DIR / "live_detection_showcase.gif",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return {"cases": observations}


def build_neural_internals_gif(clip: PureNumpyCLIP) -> None:
    """GIF 2: Step-by-step glass-box walkthrough of Stage 1->3 real tensors on cat.jpg."""
    pil_img = Image.open(ROOT / "static/demo_photos/cat.jpg").convert("RGB")
    prep = preprocess_clip_224(pil_img, preserve_aspect=True)
    enc = clip.encode_image(prep["model_batch"])
    lbls, probs, txt_mat = clip.zero_shot_classify(enc["embedding_512"])
    top_idx = int(np.argmax(probs))
    cam_64, cam_box = clip.compute_text_cam_and_bbox(enc["spatial_7x7"], txt_mat[top_idx])

    rgb_r = _heatmap_pil(prep["unit_chw"][0], (145, 145), "red")
    rgb_g = _heatmap_pil(prep["unit_chw"][1], (145, 145), "green")
    rgb_b = _heatmap_pil(prep["unit_chw"][2], (145, 145), "blue")

    patch_w = clip.w["vision_model.embeddings.patch_embedding.weight"]
    patch_maps = enc["patch_maps_12"]
    stage_outs = enc["stage_outputs"]
    fp_vec = enc["embedding_512"][:96]

    f_title = _font(21, bold=True)
    f_sub = _font(14, bold=False)
    f_sm = _font(13, bold=True)
    f_mono = _font(12, bold=False)

    W, H = 920, 420
    frames = []
    stage_names = [
        ("Stage 1: 224×224 RGB Standardization", "EXIF Transpose + Aspect-Preserved Pad + Channel Normalization"),
        ("Stage 2A: 32×32 Patch Convolution → 7×7 Grid", "Learned 32×32 RGB Kernels & Patch Activation Maps"),
        ("Stage 2B: Multi-Layer Transformer Blocks", "Self-Attention & QuickGELU Hierarchy (Blocks 3, 6, 9, 12)"),
        ("Stage 2C & 3: 512D Visual Fingerprint + Text-Aligned CAM", "Cosine Projection + 7×7 Patch Localization Heatmap"),
    ]

    for active_idx, (st_title, st_sub) in enumerate(stage_names):
        for rep in (0, 1):
            canvas = Image.new("RGB", (W, H), (11, 15, 25))
            draw = ImageDraw.Draw(canvas)
            draw.rounded_rectangle([18, 16, W - 18, H - 16], radius=18, fill=(18, 25, 41), outline=(42, 56, 86), width=2)
            draw.text((38, 30), st_title, fill=(238, 242, 255), font=f_title)
            draw.text((38, 58), st_sub, fill=(148, 163, 184), font=f_sub)

            # Top progress stepper
            step_labels = ["1. RGB", "2. Patch Conv", "3. ViT Blocks", "4. CAM & Fingerprint"]
            sx = 38
            for s_i, s_lbl in enumerate(step_labels):
                is_cur = s_i == active_idx
                bg = (22, 78, 114) if is_cur else (26, 36, 58)
                bd = (56, 189, 248) if is_cur else (52, 68, 102)
                draw.rounded_rectangle([sx, 86, sx + 195, 114], radius=9, fill=bg, outline=bd, width=2 if is_cur else 1)
                draw.text((sx + 14, 93), s_lbl, fill=(248, 250, 252) if is_cur else (148, 163, 184), font=f_sm)
                sx += 212

            if active_idx == 0:
                orig = Image.fromarray(prep["rgb_uint8"]).resize((145, 145))
                items = [("Input 224×224", orig), ("Red Channel", rgb_r), ("Green Channel", rgb_g), ("Blue Channel", rgb_b)]
                x_pos = 56
                for lbl, im in items:
                    canvas.paste(im, (x_pos, 145))
                    draw.rectangle([x_pos, 145, x_pos + 145, 290], outline=(56, 189, 248), width=2)
                    draw.text((x_pos + 18, 302), lbl, fill=(226, 232, 240), font=f_sm)
                    x_pos += 205
                draw.text((56, 345), "x_norm = (x / 255.0 - CLIP_MEAN) / CLIP_STD   |   Shape: (1, 3, 224, 224)", fill=(56, 189, 248), font=f_mono)

            elif active_idx == 1:
                x_pos = 48
                for k_i in range(6):
                    k_arr = patch_w[k_i]
                    kmin, kmax = float(np.min(k_arr)), float(np.max(k_arr))
                    knorm = ((k_arr - kmin) / max(kmax - kmin, 1e-12)).transpose(1, 2, 0) * 255
                    k_img = Image.fromarray(knorm.astype(np.uint8)).resize((96, 96), Image.Resampling.NEAREST)
                    m_img = _heatmap_pil(patch_maps[k_i], (96, 96), "cyan_amber")
                    canvas.paste(k_img, (x_pos, 140))
                    canvas.paste(m_img, (x_pos, 252))
                    draw.text((x_pos + 12, 355), f"Filter #{k_i+1}", fill=(226, 232, 240), font=f_mono)
                    x_pos += 140
                draw.text((48, 380), "Top: 32×32 RGB Patch Kernels   |   Bottom: Resulting 7×7 Spatial Feature Maps", fill=(148, 163, 184), font=f_mono)

            elif active_idx == 2:
                x_pos = 52
                for st_i, st_arr in enumerate(stage_outs):
                    draw.rounded_rectangle([x_pos, 136, x_pos + 190, 356], radius=12, fill=(24, 34, 56), outline=(56, 72, 108), width=1)
                    draw.text((x_pos + 18, 146), f"ViT Block {(st_i+1)*3}", fill=(56, 189, 248), font=f_sm)
                    for m_i in range(4):
                        mx = x_pos + 18 + (m_i % 2) * 82
                        my = 175 + (m_i // 2) * 82
                        mp = _heatmap_pil(st_arr[m_i], (74, 74), "cyan_amber")
                        canvas.paste(mp, (mx, my))
                    x_pos += 208
                draw.text((52, 370), "12-Layer Self-Attention (12 Heads, QuickGELU MLP) refining 7×7 spatial tokens", fill=(148, 163, 184), font=f_mono)

            else:
                orig = Image.fromarray(prep["rgb_uint8"]).resize((180, 180))
                cam_im = _heatmap_pil(cam_64, (180, 180), "saliency")
                canvas.paste(orig, (48, 140))
                canvas.paste(cam_im, (246, 140))
                draw.text((78, 328), "224×224 Photo", fill=(226, 232, 240), font=f_sm)
                draw.text((262, 328), "Text-Aligned CAM", fill=(52, 211, 153), font=f_sm)

                # Fingerprint bar spectrum
                draw.rounded_rectangle([455, 140, W - 40, 322], radius=12, fill=(24, 34, 56), outline=(56, 72, 108), width=1)
                draw.text((472, 150), "512D Visual Fingerprint (first 64 dims)", fill=(56, 189, 248), font=f_sm)
                max_abs = max(0.05, float(np.max(np.abs(fp_vec[:64]))))
                bx = 472
                base_y = 248
                for dim_v in fp_vec[:64]:
                    bh = int((abs(dim_v) / max_abs) * 62)
                    if dim_v >= 0:
                        draw.rectangle([bx, base_y - bh, bx + 4, base_y], fill=(56, 189, 248))
                    else:
                        draw.rectangle([bx, base_y, bx + 4, base_y + bh], fill=(167, 139, 250))
                    bx += 6
                draw.text((472, 336), f"Cosine Match('{lbls[top_idx]}'): {probs[top_idx]*100:.1f}%  |  Box: [{cam_box[0]:.2f}, {cam_box[1]:.2f}, {cam_box[2]:.2f}, {cam_box[3]:.2f}]", fill=(52, 211, 153), font=f_mono)

            frames.append(canvas)

    frames[0].save(
        ASSETS_DIR / "neural_internals_flow.gif",
        save_all=True,
        append_images=frames[1:],
        duration=1100,
        loop=0,
        optimize=True,
    )


def build_training_curriculum_gif(clip: PureNumpyCLIP) -> dict:
    """GIF 3: Real custom-class training curve + live box & caption convergence."""
    demos = [
        ("cat", ROOT / "static/demo_photos/cat.jpg", [0.50, 0.50, 0.72, 0.72], "a large brown cat in the middle center"),
        ("coffee", ROOT / "static/demo_photos/coffee.jpg", [0.50, 0.52, 0.65, 0.62], "a medium dark coffee in the middle center"),
        ("motorcycle", ROOT / "static/demo_photos/motorcycle.jpg", [0.50, 0.52, 0.75, 0.60], "a large black motorcycle in the middle center"),
    ]
    classes = [d[0] for d in demos]
    vocab = Vocabulary.build_from_captions([d[3] for d in demos])

    embs, spats, clss, boxes, captions = [], [], [], [], []
    preview_pil = Image.open(demos[0][1]).convert("RGB")
    for c_idx, (cname, path, bx, cap) in enumerate(demos):
        pil = Image.open(path).convert("RGB")
        for crop in generate_clip_crops(pil, bbox=bx):
            out = clip.encode_image(crop["prep"]["model_batch"])
            embs.append(out["embedding_512"])
            spats.append(spatial_7x7_summary(out["spatial_7x7"]))
            clss.append(c_idx)
            boxes.append(crop["bbox"])
            captions.append(cap)

    c_in, c_tg = zip(*[vocab.encode_caption(c, 12) for c in captions])
    embs_arr = np.stack(embs)
    spats_arr = np.stack(spats)
    cls_arr = np.array(clss, dtype=np.int64)
    box_arr = np.stack(boxes)
    cin_arr = np.stack(c_in)
    ctg_arr = np.stack(c_tg)

    model = PureMathHybridDetector(num_classes=len(classes), vocab_size=len(vocab), seed=42)
    grad_checks = model.numerical_gradient_check(
        embs_arr[:2], spats_arr[:2], cls_arr[:2], box_arr[:2], cin_arr[:2], ctg_arr[:2], vocab.pad_id
    )
    snapshots = []

    def on_ep(rec: dict) -> None:
        if rec["epoch"] in (1, 3, 6, 10, 15, 20, 25, 32, 40, 50):
            pred = model.predict(embs_arr[0], spats_arr[0], vocab.start_id, vocab.end_id, 12)
            pred_cap = vocab.decode_ids([s["predicted_id"] for s in pred["caption_steps"]])
            snapshots.append(
                {
                    **rec,
                    "pred_box": [float(v) for v in pred["bbox"]],
                    "pred_cap": pred_cap,
                    "pred_cls": classes[pred["pred_class_idx"]],
                }
            )

    history = model.train_on_custom_features(
        embs_arr, spats_arr, cls_arr, box_arr, cin_arr, ctg_arr,
        pad_id=vocab.pad_id, epochs=50, batch_size=8, base_lr=0.006,
        optimizer_name="adam", anneal_schedule="cosine", on_epoch=on_ep,
    )
    eval_res = model.evaluate_metrics(embs_arr[::5], spats_arr[::5], cls_arr[::5], box_arr[::5], classes)

    # Render GIF frames showing training loss, IoU, LR annealing, and live box snapping
    W, H = 920, 420
    f_title = _font(21, bold=True)
    f_sub = _font(14, bold=False)
    f_sm = _font(13, bold=True)
    f_mono = _font(12, bold=False)

    cat_200 = preview_pil.resize((200, 200), Image.Resampling.BILINEAR)
    frames = []
    for s_idx, snap in enumerate(snapshots):
        canvas = Image.new("RGB", (W, H), (11, 15, 25))
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle([18, 16, W - 18, H - 16], radius=18, fill=(18, 25, 41), outline=(42, 56, 86), width=2)
        draw.text((38, 28), "Stage 4 & 5: Pure-Math Multi-Task Training & LR Annealing", fill=(238, 242, 255), font=f_title)
        draw.text(
            (38, 56),
            f"Epoch {snap['epoch']}/50  |  Adam + Cosine LR: {snap['lr']:.5f}  |  Loss: {snap['train_loss']:.3f}  |  Acc: {snap['train_acc']*100:.0f}%  |  IoU: {snap['train_iou']*100:.1f}%",
            fill=(56, 189, 248),
            font=f_sub,
        )

        # Left chart: Loss + IoU curve up to snap['epoch']
        cx0, cy0, cw, ch = 38, 96, 560, 260
        draw.rounded_rectangle([cx0, cy0, cx0 + cw, cy0 + ch], radius=12, fill=(13, 19, 33), outline=(42, 56, 86), width=1)
        draw.text((cx0 + 14, cy0 + 10), "Loss (Cyan) vs Accuracy (Green) & Box IoU (Purple)", fill=(226, 232, 240), font=f_sm)

        sub_hist = history[: snap["epoch"]]
        max_loss = max(1.0, max(h["train_loss"] for h in history))
        px_l, py_b, pw, ph = cx0 + 28, cy0 + ch - 26, cw - 52, ch - 68

        def _plot(vals, vmax, color):
            if len(vals) < 2:
                return
            pts = []
            for i, v in enumerate(vals):
                x = px_l + int((i / max(1, len(history) - 1)) * pw)
                y = py_b - int((min(v, vmax) / vmax) * ph)
                pts.append((x, y))
            draw.line(pts, fill=color, width=3)

        _plot([h["train_loss"] for h in sub_hist], max_loss, (56, 189, 248))
        _plot([h["train_acc"] for h in sub_hist], 1.05, (52, 211, 153))
        _plot([h["train_iou"] for h in sub_hist], 1.05, (167, 139, 250))

        # Right live preview box & caption
        rx = 626
        canvas.paste(cat_200, (rx + 28, 98))
        # Target dashed-style green box
        tx1 = rx + 28 + int((0.5 - 0.36) * 200)
        ty1 = 98 + int((0.5 - 0.36) * 200)
        tx2 = rx + 28 + int((0.5 + 0.36) * 200)
        ty2 = 98 + int((0.5 + 0.36) * 200)
        draw.rectangle([tx1, ty1, tx2, ty2], outline=(52, 211, 153), width=2)

        pb = snap["pred_box"]
        bx1 = rx + 28 + int(max(1, (pb[0] - pb[2] * 0.5) * 200))
        by1 = 98 + int(max(1, (pb[1] - pb[3] * 0.5) * 200))
        bx2 = rx + 28 + int(min(199, (pb[0] + pb[2] * 0.5) * 200))
        by2 = 98 + int(min(199, (pb[1] + pb[3] * 0.5) * 200))
        draw.rectangle([bx1, by1, bx2, by2], outline=(56, 189, 248), width=3)

        draw.text((rx + 28, 308), f"Pred: {snap['pred_cls']} (GT: cat)", fill=(226, 232, 240), font=f_sm)
        draw.text((rx + 28, 330), f"RNN: {snap['pred_cap'][:36]}", fill=(52, 211, 153), font=f_mono)
        draw.text((38, 372), "Pure-math Adam + Smooth L1 (×6) + Cross-Entropy + BPTT over 5-crop views", fill=(148, 163, 184), font=f_mono)

        frames.append(canvas)

    frames[0].save(
        ASSETS_DIR / "training_curriculum.gif",
        save_all=True,
        append_images=frames[1:],
        duration=[650] * (len(frames) - 1) + [1800],
        loop=0,
        optimize=True,
    )

    return {
        "final_history": history[-1],
        "grad_checks": grad_checks,
        "eval_res": eval_res,
    }


def build_verification_dashboard_png(grad_checks: list[dict], eval_res: dict) -> None:
    """Static high-DPI Matplotlib dark dashboard for Stage 5 gradient proof & metrics."""
    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    fig.patch.set_facecolor("#0b0f19")
    for ax in (ax1, ax2):
        ax.set_facecolor("#121929")

    # Left: Stage 5 Numerical vs Analytical Gradient Relative Error
    labels = [f"{c['layer']}.{c['param']}" for c in grad_checks]
    rel_errs = [max(c["rel_error"], 1e-12) for c in grad_checks]
    y_pos = np.arange(len(labels))
    ax1.barh(y_pos, rel_errs, color="#38bdf8", edgecolor="#0ea5e9", height=0.65)
    ax1.axvline(1e-4, color="#34d399", linestyle="--", linewidth=1.8, label="Pass Threshold (1e-4)")
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.5, color="#e2e8f0")
    ax1.invert_yaxis()
    ax1.set_xlabel("Relative Error |∂_ana - ∂_num| / max(|∂_ana| + |∂_num|)", fontsize=9, color="#cbd5e1")
    ax1.set_title("Stage 5 Numerical Slope Verification (ε = 1e-5)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", alpha=0.2)

    # Right: Confusion Matrix from PureMathHybridDetector evaluation (dark navy theme)
    cm = np.array(eval_res["confusion_matrix"], dtype=np.int64)
    cls_names = ["cat", "coffee", "motorcycle"]
    dark_cmap = LinearSegmentedColormap.from_list("dark_cm", ["#131c31", "#0ea5e9", "#34d399"])
    im = ax2.imshow(cm, cmap=dark_cmap, vmin=0, vmax=max(1, int(np.max(cm))))
    ax2.set_xticks(np.arange(len(cls_names)))
    ax2.set_yticks(np.arange(len(cls_names)))
    ax2.set_xticks(np.arange(-0.5, len(cls_names), 1), minor=True)
    ax2.set_yticks(np.arange(-0.5, len(cls_names), 1), minor=True)
    ax2.grid(which="minor", color="#2a3958", linestyle="-", linewidth=1.2)
    ax2.tick_params(which="minor", bottom=False, left=False)
    ax2.set_xticklabels(cls_names, fontsize=10, color="#f8fafc")
    ax2.set_yticklabels(cls_names, fontsize=10, color="#f8fafc")
    ax2.set_xlabel("Predicted Class", fontsize=10, color="#cbd5e1")
    ax2.set_ylabel("True Class", fontsize=10, color="#cbd5e1")
    ax2.set_title(
        f"Custom Multi-Task Confusion Matrix (Acc: {eval_res['accuracy']*100:.0f}%, IoU: {eval_res['mean_iou']*100:.1f}%)",
        fontsize=11,
        fontweight="bold",
        color="#f8fafc",
    )
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax2.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="#06121e" if cm[i, j] > 0 else "#64748b",
                fontsize=15, fontweight="bold",
            )
    _ = im

    plt.tight_layout(pad=2.0)
    plt.savefig(ASSETS_DIR / "stage5_verification_dashboard.png", facecolor="#0b0f19", dpi=150)
    plt.close(fig)


def main() -> None:
    print("Loading PureNumpyCLIP...")
    clip = PureNumpyCLIP(ROOT / "checkpoints" / "clip")
    clip.warm_and_save_default_cache()

    print("1/3 Building live detection showcase GIF...")
    det_obs = build_live_detection_gif(clip)

    print("2/3 Building neural internals flow GIF...")
    build_neural_internals_gif(clip)

    print("3/3 Running custom training & building curriculum GIF + verification dashboard...")
    train_obs = build_training_curriculum_gif(clip)
    build_verification_dashboard_png(train_obs["grad_checks"], train_obs["eval_res"])

    summary = {
        "detections": det_obs,
        "training_final": train_obs["final_history"],
        "eval_res": train_obs["eval_res"],
        "max_grad_rel_error": max(c["rel_error"] for c in train_obs["grad_checks"]),
        "grad_check_count": len(train_obs["grad_checks"]),
        "all_grad_checks_passed": all(c["passed"] for c in train_obs["grad_checks"]),
    }
    (ASSETS_DIR / "observed_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Generated all real-output assets cleanly in assets/!")


if __name__ == "__main__":
    main()
