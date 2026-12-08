"""FastAPI backend powered by pure-NumPy CLIP ViT-B/32 + pure-math custom multi-task detector."""

from __future__ import annotations

import asyncio
from io import BytesIO
import json
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from data_engine import (
    Vocabulary,
    decode_base64_image,
    describe_cam_region,
    encode_rgb_to_base64,
)
from nn_core import (
    DEFAULT_CLIP_LABELS,
    PureMathHybridDetector,
    PureNumpyCLIP,
    generate_clip_crops,
    preprocess_clip_224,
    spatial_7x7_summary,
)


ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
CLIP_DIR = ROOT_DIR / "checkpoints" / "clip"
PROJECTS_DIR = ROOT_DIR / "checkpoints" / "custom_projects"
DEMO_DIR = STATIC_DIR / "demo_photos"
MAX_SEQ_LEN = 16

BASE_VOCAB_WORDS = [
    "a", "in", "the", "against", "small", "medium", "large",
    "upper", "middle", "lower", "left", "center", "right",
    "backdrop", "dark", "bright", "green", "blue", "soft",
    "red", "yellow", "orange", "purple", "brown", "white",
    "gray", "black",
]


def _safe_project_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return cleaned or "default_project"


def _heatmap_png(arr_2d: np.ndarray, upscale: int = 112, palette: str = "cyan_amber") -> str:
    vmin = float(np.min(arr_2d))
    vmax = float(np.max(arr_2d))
    span = vmax - vmin
    norm = (arr_2d - vmin) / span if span > 1e-12 else np.zeros_like(arr_2d)
    norm = np.clip(norm, 0.0, 1.0)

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

    return encode_rgb_to_base64(rgb.astype(np.uint8), upscale=upscale)


def _rgb_patch_kernel_png(kernel_3hw: np.ndarray, upscale: int = 64) -> str:
    kmin = float(np.min(kernel_3hw))
    kmax = float(np.max(kernel_3hw))
    span = kmax - kmin
    norm = (kernel_3hw - kmin) / span if span > 1e-12 else np.full_like(kernel_3hw, 0.5)
    rgb = (np.clip(norm, 0.0, 1.0).transpose(1, 2, 0) * 255.0).astype(np.uint8)
    return encode_rgb_to_base64(rgb, upscale=upscale)


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.encoder = PureNumpyCLIP(CLIP_DIR)
        # Pre-warm default open-vocabulary text cache once at startup
        self.encoder.warm_and_save_default_cache()

        self.custom_classes: list[str] = []
        self.custom_samples: list[dict[str, Any]] = []
        self.custom_vocab = Vocabulary(BASE_VOCAB_WORDS)
        self.custom_model = PureMathHybridDetector(
            num_classes=1,
            vocab_size=len(self.custom_vocab),
            seed=42,
        )
        self.custom_trained = False
        self.custom_eval: dict[str, Any] | None = None
        self.active_project_name = "active"
        self.history: list[dict[str, Any]] = []
        self.training_active = False
        self.stop_requested = False
        self.train_events: list[dict[str, Any]] = []
        self.train_thread: threading.Thread | None = None
        self.demo_samples = self._load_demo_photos()

        active_dir = PROJECTS_DIR / "active"
        if (active_dir / "samples.json").exists():
            try:
                self.load_project("active")
            except Exception:
                pass

    def _load_demo_photos(self) -> list[dict[str, Any]]:
        demos: list[dict[str, Any]] = []
        if not DEMO_DIR.exists():
            return demos
        for p in sorted(DEMO_DIR.iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            img = Image.open(p).convert("RGB")
            arr = np.asarray(img.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
            demos.append(
                {
                    "id": f"demo_{p.stem}",
                    "name": p.stem,
                    "image_data": encode_rgb_to_base64(arr),
                }
            )
        return demos

    def reset_custom_workspace(self) -> None:
        self.custom_classes = []
        self.custom_samples = []
        self.custom_vocab = Vocabulary(BASE_VOCAB_WORDS)
        self.custom_model = PureMathHybridDetector(
            num_classes=1,
            vocab_size=len(self.custom_vocab),
            seed=42,
        )
        self.custom_trained = False
        self.custom_eval = None
        self.history = []

    def build_custom_training_arrays(self, include_crops: bool = True) -> dict[str, np.ndarray]:
        embs, spats, clss, boxes, captions = [], [], [], [], []
        for s in self.custom_samples:
            c_idx = self.custom_classes.index(s["class_name"])
            views = s["views"] if include_crops else s["views"][:1]
            for v in views:
                embs.append(v["embedding"])
                spats.append(v["spatial_49"])
                clss.append(c_idx)
                boxes.append(v["bbox"])
                cap = s["caption"]
                if "flip" in v["tag"]:
                    cap = (
                        cap.replace(" left ", " __TMP__ ")
                        .replace(" right ", " left ")
                        .replace(" __TMP__ ", " right ")
                    )
                captions.append(cap)

        c_in, c_tg = zip(*[self.custom_vocab.encode_caption(c, MAX_SEQ_LEN) for c in captions])
        return {
            "embeddings": np.stack(embs, axis=0),
            "spatials": np.stack(spats, axis=0),
            "classes": np.array(clss, dtype=np.int64),
            "boxes": np.stack(boxes, axis=0),
            "cap_in": np.stack(c_in, axis=0),
            "cap_tg": np.stack(c_tg, axis=0),
        }

    def save_project(self, project_name: str = "active") -> Path:
        safe = _safe_project_name(project_name)
        proj_dir = PROJECTS_DIR / safe
        proj_dir.mkdir(parents=True, exist_ok=True)

        self.custom_model.save(
            proj_dir,
            extra_meta={
                "classes": self.custom_classes,
                "custom_trained": self.custom_trained,
                "custom_eval": self.custom_eval,
                "encoder_type": "clip_vit_b32",
            },
        )
        self.custom_vocab.save(proj_dir / "custom_vocab.json")

        flat_embs: list[np.ndarray] = []
        flat_spats: list[np.ndarray] = []
        sample_records: list[dict[str, Any]] = []
        for s in self.custom_samples:
            view_meta = []
            for v in s["views"]:
                idx = len(flat_embs)
                flat_embs.append(v["embedding"])
                flat_spats.append(v["spatial_49"])
                view_meta.append({"idx": idx, "tag": v["tag"], "bbox": v["bbox"]})
            sample_records.append(
                {
                    "id": s["id"],
                    "image_data": s["image_data"],
                    "class_name": s["class_name"],
                    "bbox": s["bbox"],
                    "caption": s["caption"],
                    "views": view_meta,
                }
            )

        if flat_embs:
            np.savez(
                proj_dir / "samples.npz",
                embeddings=np.stack(flat_embs, axis=0),
                spatials=np.stack(flat_spats, axis=0),
            )
        else:
            np.savez(
                proj_dir / "samples.npz",
                embeddings=np.zeros((0, 512), dtype=np.float64),
                spatials=np.zeros((0, 49), dtype=np.float64),
            )

        payload = {
            "project_name": safe,
            "encoder_type": "clip_vit_b32",
            "custom_classes": self.custom_classes,
            "custom_trained": self.custom_trained,
            "custom_eval": self.custom_eval,
            "history": self.history[-60:],
            "samples": sample_records,
        }
        (proj_dir / "samples.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return proj_dir

    def load_project(self, project_name: str) -> None:
        safe = _safe_project_name(project_name)
        proj_dir = PROJECTS_DIR / safe
        if not (proj_dir / "samples.json").exists():
            raise FileNotFoundError(f"Project '{safe}' not found.")

        payload = json.loads((proj_dir / "samples.json").read_text(encoding="utf-8"))
        arrs = np.load(proj_dir / "samples.npz")
        embs = arrs["embeddings"]
        spats = arrs["spatials"]

        self.custom_vocab = Vocabulary.load(proj_dir / "custom_vocab.json")
        self.custom_model, _ = PureMathHybridDetector.load(proj_dir)
        self.custom_classes = list(payload.get("custom_classes", []))
        self.custom_trained = bool(payload.get("custom_trained", False))
        self.custom_eval = payload.get("custom_eval")
        self.history = list(payload.get("history", []))
        self.active_project_name = safe

        rebuilt: list[dict[str, Any]] = []
        for s in payload.get("samples", []):
            views = []
            for vm in s["views"]:
                idx = int(vm["idx"])
                views.append(
                    {
                        "tag": vm["tag"],
                        "bbox": vm["bbox"],
                        "embedding": embs[idx].astype(np.float64),
                        "spatial_49": spats[idx].astype(np.float64),
                    }
                )
            rebuilt.append(
                {
                    "id": s["id"],
                    "image_data": s["image_data"],
                    "class_name": s["class_name"],
                    "bbox": s["bbox"],
                    "caption": s["caption"],
                    "views": views,
                }
            )
        self.custom_samples = rebuilt

    def list_projects(self) -> list[dict[str, Any]]:
        if not PROJECTS_DIR.exists():
            return []
        items: list[dict[str, Any]] = []
        for p in sorted(PROJECTS_DIR.iterdir()):
            meta_file = p / "samples.json"
            if p.is_dir() and meta_file.exists():
                try:
                    info = json.loads(meta_file.read_text(encoding="utf-8"))
                    items.append(
                        {
                            "name": p.name,
                            "classes": info.get("custom_classes", []),
                            "sample_count": len(info.get("samples", [])),
                            "trained": bool(info.get("custom_trained", False)),
                        }
                    )
                except Exception:
                    continue
        return items


state = AppState()
app = FastAPI(title="Custom Image Recognition Neural Network · Pure-NumPy CLIP + Pure Math")


@app.middleware("http")
async def disable_static_cache(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class AnalyzeRequest(BaseModel):
    image_base64: str
    mode: str = "auto"  # "auto" | "general" | "custom"
    multi_object: bool = True
    custom_labels: str = ""


class AutoBoxRequest(BaseModel):
    image_base64: str
    class_name: str = ""


class AddCustomRequest(BaseModel):
    image_base64: str
    class_name: str
    bbox: list[float] | None = None
    caption: str | None = None


class CustomTrainRequest(BaseModel):
    epochs: int = Field(default=60, ge=5, le=200)
    batch_size: int = Field(default=16, ge=2, le=64)
    base_lr: float = Field(default=0.005, gt=0.0, le=0.2)
    optimizer: str = "adam"
    anneal_schedule: str = "cosine"
    reset_weights: bool = True


class ProjectRequest(BaseModel):
    name: str = Field(min_length=1, max_length=48)


class OverfitRequest(BaseModel):
    steps: int = Field(default=100, ge=20, le=300)
    lr: float = Field(default=0.005, gt=0.0, le=0.2)
    optimizer: str = "adam"


def _parse_labels(raw: str) -> list[str] | None:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts if len(parts) >= 2 else None


def _compute_nearest_custom_matches(
    query_emb: np.ndarray,
    samples: list[dict[str, Any]],
    top_k: int = 3,
) -> list[dict[str, Any]]:
    if not samples:
        return []
    q_norm = query_emb / (float(np.linalg.norm(query_emb)) + 1e-12)
    scored: list[dict[str, Any]] = []
    for s in samples:
        best_sim = -1.0
        for v in s["views"]:
            if v["tag"] not in ("full", "box_crop"):
                continue
            v_emb = v["embedding"]
            v_norm = v_emb / (float(np.linalg.norm(v_emb)) + 1e-12)
            sim = float(np.dot(q_norm, v_norm))
            if sim > best_sim:
                best_sim = sim
        scored.append(
            {
                "id": s["id"],
                "class_name": s["class_name"],
                "similarity": round(max(0.0, best_sim), 4),
                "image_data": s["image_data"],
            }
        )
    scored.sort(key=lambda x: -x["similarity"])
    return scored[:top_k]


def _run_analysis(
    pil_img: Image.Image,
    mode: str = "auto",
    multi_object: bool = True,
    custom_labels: str = "",
) -> dict[str, Any]:
    prep = preprocess_clip_224(pil_img, preserve_aspect=True)
    with state.lock:
        enc_out = state.encoder.encode_image(prep["model_batch"])
        spatial_7x7 = enc_out["spatial_7x7"]
        emb_512 = enc_out["embedding_512"]
        sp_49 = spatial_7x7_summary(spatial_7x7)

        use_custom = (mode == "custom" and state.custom_trained) or (
            mode == "auto" and state.custom_trained and len(state.custom_classes) >= 1
        )

        nearest_matches: list[dict[str, Any]] = []
        if use_custom:
            classes = list(state.custom_classes)
            pred = state.custom_model.predict(
                emb_512,
                sp_49,
                start_id=state.custom_vocab.start_id,
                end_id=state.custom_vocab.end_id,
                max_len=MAX_SEQ_LEN,
            )
            cls_idx = pred["pred_class_idx"]
            pred_name = classes[cls_idx]
            probs = pred["class_probs"]
            top_indices = np.argsort(probs)[::-1][:6]
            class_probs = [{"name": classes[int(i)], "prob": round(float(probs[i]), 4)} for i in top_indices]
            confidence = float(probs[cls_idx])

            txt_vec = state.encoder.encode_text(f"a photo of a {pred_name.replace('_', ' ')}")
            cam_64, cam_bbox = state.encoder.compute_text_cam_and_bbox(spatial_7x7, txt_vec)
            head_box = [float(v) for v in pred["bbox"]]
            if len(state.custom_samples) >= 4:
                final_box = [round(0.55 * head_box[k] + 0.45 * cam_bbox[k], 4) for k in range(4)]
            else:
                final_box = [round(v, 4) for v in cam_bbox]

            if multi_object:
                p_embs, p_spats, p_boxes = state.encoder.generate_spatial_proposals(spatial_7x7)
                detections = state.custom_model.detect_multi_objects(
                    p_embs, p_spats, p_boxes, classes, score_threshold=0.45, max_detections=5
                )
            else:
                detections = [
                    {
                        "class_name": pred_name,
                        "confidence": round(confidence, 4),
                        "cosine_similarity": pred["cosine_similarity"],
                        "bbox": {
                            "cx": final_box[0],
                            "cy": final_box[1],
                            "w": final_box[2],
                            "h": final_box[3],
                        },
                    }
                ]

            nearest_matches = _compute_nearest_custom_matches(emb_512, state.custom_samples, top_k=3)

            decoded_ids = []
            token_trace = []
            for step_item in pred["caption_steps"]:
                pid = step_item["predicted_id"]
                decoded_ids.append(pid)
                word = state.custom_vocab.id_to_token[pid]
                if word == "<END>":
                    break
                token_trace.append(
                    {
                        "step": step_item["step"],
                        "input_word": state.custom_vocab.id_to_token[step_item["input_id"]],
                        "word": word,
                        "confidence": round(step_item["confidence"], 4),
                        "top_candidates": [
                            {"word": state.custom_vocab.id_to_token[c["id"]], "prob": round(c["prob"], 4)}
                            for c in step_item["top_candidates"]
                        ],
                    }
                )
            explanation = state.custom_vocab.decode_ids(decoded_ids)
            if not explanation:
                explanation = describe_cam_region(prep["rgb_uint8"], cam_64, final_box, pred_name)["caption"]

            is_unfamiliar = pred["is_unfamiliar"]
            cosine_sim = pred["cosine_similarity"]
            cos_thresh = pred["cos_threshold"]
            norm_ent = pred["normalized_entropy"]
            fp_vec = pred["visual_fingerprint"]
            diag = state.custom_model.layer_diagnostics()
            active_mode = "custom"
        else:
            parsed_labels = _parse_labels(custom_labels)
            labels, probs, txt_mat = state.encoder.zero_shot_classify(emb_512, labels=parsed_labels)
            top_indices = np.argsort(probs)[::-1][:6]
            cls_idx = int(top_indices[0])
            pred_name = labels[cls_idx]
            confidence = float(probs[cls_idx])
            class_probs = [
                {"name": labels[int(i)], "prob": round(float(probs[i]), 4)}
                for i in top_indices
            ]
            cam_64, cam_bbox = state.encoder.compute_text_cam_and_bbox(spatial_7x7, txt_mat[cls_idx])
            final_box = [round(v, 4) for v in cam_bbox]

            if multi_object:
                detections = state.encoder.detect_multi_objects_zero_shot(
                    spatial_7x7, labels=labels, score_threshold=0.35, max_detections=4
                )
            else:
                detections = [
                    {
                        "class_name": pred_name,
                        "confidence": round(confidence, 4),
                        "bbox": {
                            "cx": final_box[0],
                            "cy": final_box[1],
                            "w": final_box[2],
                            "h": final_box[3],
                        },
                    }
                ]

            attrs = describe_cam_region(prep["rgb_uint8"], cam_64, final_box, pred_name)
            explanation = attrs["caption"]
            words = explanation.split()
            token_trace = [
                {
                    "step": idx + 1,
                    "input_word": "<START>" if idx == 0 else words[idx - 1],
                    "word": w,
                    "confidence": round(confidence if w == pred_name.split()[0] else 0.96, 4),
                    "top_candidates": [{"word": w, "prob": 0.96}],
                }
                for idx, w in enumerate(words)
            ]
            is_unfamiliar = bool(confidence < 0.22)
            cosine_sim = round(float(np.dot(emb_512, txt_mat[cls_idx])), 4)
            cos_thresh = 0.22
            ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
            norm_ent = round(ent / np.log(max(2, len(probs))), 4)
            fp_vec = emb_512[:128]
            diag = state.custom_model.layer_diagnostics()
            active_mode = "general"

        patch_w = state.encoder.w["vision_model.embeddings.patch_embedding.weight"]
        patch_b = np.zeros((768,), dtype=np.float32)
        patch_maps = enc_out["patch_maps_12"]
        stage_outs = enc_out["stage_outputs"]

    cx, cy, bw, bh = final_box
    unit_chw = prep["unit_chw"]

    conv1_cards = [
        {
            "filter": i + 1,
            "bias_threshold": round(float(patch_b[i]), 4),
            "mean_act": round(float(np.mean(patch_maps[i])), 4),
            "max_act": round(float(np.max(patch_maps[i])), 4),
            "kernel_img": _rgb_patch_kernel_png(patch_w[i], upscale=64),
            "map_img": _heatmap_png(patch_maps[i], upscale=84),
        }
        for i in range(12)
    ]

    stage_cards = [
        {
            "stage": f"Transformer Block {(s_idx + 1) * 3}",
            "shape": f"{st.shape[0]}×{st.shape[1]}×{st.shape[2]}",
            "maps": [
                {"filter": f_i + 1, "map_img": _heatmap_png(st[f_i], upscale=84)}
                for f_i in range(4)
            ],
        }
        for s_idx, st in enumerate(stage_outs)
    ]

    return {
        "active_mode": active_mode,
        "predicted_class": pred_name,
        "confidence": round(confidence, 4),
        "is_unfamiliar": is_unfamiliar,
        "cosine_similarity": cosine_sim,
        "cos_threshold": cos_thresh,
        "normalized_entropy": norm_ent,
        "class_probabilities": class_probs,
        "bbox": {
            "cx": cx,
            "cy": cy,
            "w": bw,
            "h": bh,
            "x1": round(max(0.0, cx - bw * 0.5), 4),
            "y1": round(max(0.0, cy - bh * 0.5), 4),
            "x2": round(min(1.0, cx + bw * 0.5), 4),
            "y2": round(min(1.0, cy + bh * 0.5), 4),
        },
        "detections": detections,
        "nearest_matches": nearest_matches,
        "explanation": explanation,
        "explanation_tokens": token_trace,
        "standardized_preview": encode_rgb_to_base64(prep["rgb_uint8"], upscale=224),
        "saliency_img": _heatmap_png(cam_64, upscale=224, palette="saliency"),
        "math_inspection": {
            "stage1": {
                "resolution": "224x224x3",
                "rgb_channels": [
                    {"name": "Red", "mean": round(float(np.mean(unit_chw[0])), 4), "img": _heatmap_png(unit_chw[0], upscale=112, palette="red")},
                    {"name": "Green", "mean": round(float(np.mean(unit_chw[1])), 4), "img": _heatmap_png(unit_chw[1], upscale=112, palette="green")},
                    {"name": "Blue", "mean": round(float(np.mean(unit_chw[2])), 4), "img": _heatmap_png(unit_chw[2], upscale=112, palette="blue")},
                ],
            },
            "stage2": {
                "conv1": conv1_cards,
                "stages": stage_cards,
                "visual_fingerprint": [round(float(v), 4) for v in fp_vec],
                "fingerprint_active": int(np.sum(fp_vec > 0.0)),
            },
            "layer_diagnostics": diag,
        },
    }


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    with state.lock:
        return {
            "backbone": "Pure-NumPy CLIP ViT-B/32 (224×224 → 512D + 7×7)",
            "trainable_params": state.custom_model.parameter_count(),
            "open_vocab_count": len(state.encoder.default_labels),
            "default_labels": list(state.encoder.default_labels),
            "custom_classes": list(state.custom_classes),
            "custom_trained": state.custom_trained,
            "custom_eval": state.custom_eval,
            "active_project": state.active_project_name,
            "projects": state.list_projects(),
            "training_active": state.training_active,
            "vocab_size": len(state.custom_vocab),
            "custom_samples": [
                {
                    "id": s["id"],
                    "image_data": s["image_data"],
                    "class_name": s["class_name"],
                    "bbox": s["bbox"],
                    "caption": s["caption"],
                    "view_count": len(s["views"]),
                }
                for s in reversed(state.custom_samples)
            ],
            "history": state.history[-80:],
            "layer_diagnostics": state.custom_model.layer_diagnostics(),
        }


@app.get("/api/samples")
def get_samples() -> dict[str, Any]:
    return {"samples": state.demo_samples}


@app.post("/api/analyze")
def analyze_image(req: AnalyzeRequest) -> dict[str, Any]:
    try:
        pil_img = decode_base64_image(req.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc
    return _run_analysis(
        pil_img,
        mode=req.mode,
        multi_object=req.multi_object,
        custom_labels=req.custom_labels,
    )


@app.post("/api/analyze-file")
async def analyze_uploaded_file(
    file: UploadFile = File(...),
    mode: str = "auto",
    multi_object: bool = True,
    custom_labels: str = "",
) -> dict[str, Any]:
    raw = await file.read()
    try:
        pil_img = Image.open(BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode uploaded image: {exc}") from exc
    return _run_analysis(pil_img, mode=mode, multi_object=multi_object, custom_labels=custom_labels)


@app.post("/api/auto-box")
def auto_estimate_box(req: AutoBoxRequest) -> dict[str, Any]:
    try:
        pil_img = decode_base64_image(req.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc
    prep = preprocess_clip_224(pil_img, preserve_aspect=True)
    with state.lock:
        enc_out = state.encoder.encode_image(prep["model_batch"])
        labels, probs, txt_mat = state.encoder.zero_shot_classify(enc_out["embedding_512"])
        top_idx = int(np.argmax(probs))
        top_name = labels[top_idx]
        cam_64, bbox = state.encoder.compute_text_cam_and_bbox(
            enc_out["spatial_7x7"], txt_mat[top_idx]
        )
    target_cls = req.class_name.strip() or top_name
    attrs = describe_cam_region(prep["rgb_uint8"], cam_64, bbox, target_cls)
    return {
        "attrs": attrs,
        "detected_hint": top_name,
        "suggested_caption": attrs["caption"],
        "standardized_preview": encode_rgb_to_base64(prep["rgb_uint8"], upscale=224),
    }


@app.post("/api/dataset/add")
def add_custom_sample(req: AddCustomRequest) -> dict[str, Any]:
    clean_cls = req.class_name.strip().lower().replace(" ", "_")
    if not clean_cls:
        raise HTTPException(status_code=400, detail="Class name cannot be empty.")

    try:
        pil_img = decode_base64_image(req.image_base64)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

    prep_base = preprocess_clip_224(pil_img, preserve_aspect=True)
    with state.lock:
        enc_base = state.encoder.encode_image(prep_base["model_batch"])
        txt_vec = state.encoder.encode_text(f"a photo of a {clean_cls.replace('_', ' ')}")
        cam_64, cam_box = state.encoder.compute_text_cam_and_bbox(enc_base["spatial_7x7"], txt_vec)
        final_box = [float(v) for v in (req.bbox if req.bbox is not None else cam_box)]
        attrs = describe_cam_region(prep_base["rgb_uint8"], cam_64, final_box, clean_cls)
        final_caption = (req.caption or "").strip().lower() or attrs["caption"]

        crops = generate_clip_crops(pil_img, bbox=final_box)
        views: list[dict[str, Any]] = []
        for crop in crops:
            out_c = state.encoder.encode_image(crop["prep"]["model_batch"])
            views.append(
                {
                    "tag": crop["tag"],
                    "bbox": crop["bbox"],
                    "embedding": out_c["embedding_512"],
                    "spatial_49": spatial_7x7_summary(out_c["spatial_7x7"]),
                }
            )

        class_added = False
        if clean_cls not in state.custom_classes:
            state.custom_classes.append(clean_cls)
            class_added = True

        state.custom_vocab.add_words_from_caption(final_caption)
        state.custom_model.expand_classes_and_vocab(
            len(state.custom_classes), len(state.custom_vocab)
        )

        sample = {
            "id": f"cust_{int(time.time() * 1000)}_{len(state.custom_samples)}",
            "image_data": encode_rgb_to_base64(prep_base["rgb_uint8"], upscale=160),
            "class_name": clean_cls,
            "bbox": final_box,
            "caption": final_caption,
            "views": views,
        }
        state.custom_samples.append(sample)
        state.save_project("active")

        return {
            "sample": {
                "id": sample["id"],
                "image_data": sample["image_data"],
                "class_name": clean_cls,
                "bbox": final_box,
                "caption": final_caption,
                "view_count": len(views),
            },
            "class_added": class_added,
            "custom_classes": list(state.custom_classes),
            "custom_count": len(state.custom_samples),
        }


@app.delete("/api/dataset/custom/{sample_id}")
def delete_custom_sample(sample_id: str) -> dict[str, Any]:
    with state.lock:
        before = len(state.custom_samples)
        state.custom_samples = [s for s in state.custom_samples if s["id"] != sample_id]
        if len(state.custom_samples) == before:
            raise HTTPException(status_code=404, detail="Custom sample not found.")
        remaining_classes = []
        for s in state.custom_samples:
            if s["class_name"] not in remaining_classes:
                remaining_classes.append(s["class_name"])
        state.custom_classes = remaining_classes
        if len(state.custom_samples) == 0:
            state.custom_trained = False
            state.custom_eval = None
        state.save_project("active")
    return {"removed": True, "custom_count": len(state.custom_samples)}


@app.get("/api/projects")
def list_projects() -> dict[str, Any]:
    with state.lock:
        return {"projects": state.list_projects(), "active": state.active_project_name}


@app.post("/api/projects/save")
def save_named_project(req: ProjectRequest) -> dict[str, Any]:
    with state.lock:
        proj_dir = state.save_project(req.name)
        state.active_project_name = proj_dir.name
        return {"saved": True, "name": proj_dir.name, "projects": state.list_projects()}


@app.post("/api/projects/load")
def load_named_project(req: ProjectRequest) -> dict[str, Any]:
    with state.lock:
        if state.training_active:
            raise HTTPException(status_code=409, detail="Stop training before switching projects.")
        try:
            state.load_project(req.name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        state.save_project("active")
        return {"loaded": True, "name": state.active_project_name}


@app.post("/api/projects/clear")
def clear_custom_workspace() -> dict[str, Any]:
    with state.lock:
        if state.training_active:
            raise HTTPException(status_code=409, detail="Stop training before clearing workspace.")
        state.reset_custom_workspace()
        active_dir = PROJECTS_DIR / "active"
        if active_dir.exists():
            shutil.rmtree(active_dir, ignore_errors=True)
        return {"cleared": True}


@app.post("/api/train/custom")
def start_custom_training(req: CustomTrainRequest) -> dict[str, Any]:
    with state.lock:
        if state.training_active:
            raise HTTPException(status_code=409, detail="Training already in progress.")
        if len(state.custom_samples) == 0:
            raise HTTPException(status_code=400, detail="Upload and label at least one custom image first.")

        if req.reset_weights:
            state.custom_model = PureMathHybridDetector(
                num_classes=max(1, len(state.custom_classes)),
                vocab_size=len(state.custom_vocab),
                seed=int(time.time()) % 10000,
            )
        else:
            state.custom_model.expand_classes_and_vocab(
                len(state.custom_classes), len(state.custom_vocab)
            )

        train_arrays = state.build_custom_training_arrays(include_crops=True)
        eval_arrays = state.build_custom_training_arrays(include_crops=False)
        classes_snapshot = list(state.custom_classes)
        state.history = []
        state.training_active = True
        state.stop_requested = False
        state.train_events = []

    def worker() -> None:
        try:
            def on_epoch(rec: dict[str, Any]) -> None:
                with state.lock:
                    state.history.append(rec)
                    state.train_events.append({"type": "epoch", "data": rec})

            state.custom_model.train_on_custom_features(
                embeddings=train_arrays["embeddings"],
                spatials=train_arrays["spatials"],
                target_classes=train_arrays["classes"],
                target_boxes=train_arrays["boxes"],
                cap_in=train_arrays["cap_in"],
                cap_tg=train_arrays["cap_tg"],
                pad_id=state.custom_vocab.pad_id,
                epochs=req.epochs,
                batch_size=min(req.batch_size, train_arrays["embeddings"].shape[0]),
                base_lr=req.base_lr,
                optimizer_name=req.optimizer,
                anneal_schedule=req.anneal_schedule,
                on_epoch=on_epoch,
                should_stop=lambda: state.stop_requested,
            )
            eval_res = state.custom_model.evaluate_metrics(
                eval_arrays["embeddings"],
                eval_arrays["spatials"],
                eval_arrays["classes"],
                eval_arrays["boxes"],
                classes_snapshot,
            )
            with state.lock:
                state.custom_trained = True
                state.custom_eval = eval_res
                state.save_project("active")
                state.train_events.append(
                    {"type": "done", "data": {"stopped": state.stop_requested, "eval": eval_res}}
                )
        except Exception as exc:
            with state.lock:
                state.train_events.append({"type": "error", "data": {"message": str(exc)}})
        finally:
            with state.lock:
                state.training_active = False

    state.train_thread = threading.Thread(target=worker, daemon=True)
    state.train_thread.start()
    return {"started": True}


@app.post("/api/train/stop")
def stop_training() -> dict[str, Any]:
    with state.lock:
        state.stop_requested = True
    return {"stop_requested": True}


@app.get("/api/train/stream")
async def stream_training() -> StreamingResponse:
    async def event_generator():
        cursor = 0
        while True:
            with state.lock:
                events = state.train_events[cursor:]
                cursor += len(events)
                active = state.training_active
            for ev in events:
                yield f"data: {json.dumps(ev)}\n\n"
                if ev["type"] in ("done", "error"):
                    return
            if not active and cursor >= len(state.train_events):
                yield f"data: {json.dumps({'type': 'done', 'data': {'stopped': False}})}\n\n"
                return
            await asyncio.sleep(0.08)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/verify/grad-check")
def run_grad_check() -> dict[str, Any]:
    with state.lock:
        if len(state.custom_samples) >= 1:
            arrays = state.build_custom_training_arrays(include_crops=True)
            embs = arrays["embeddings"][:2]
            spats = arrays["spatials"][:2]
            clss = arrays["classes"][:2]
            boxes = arrays["boxes"][:2]
            c_in = arrays["cap_in"][:2]
            c_tg = arrays["cap_tg"][:2]
            model_ref = state.custom_model
            pad_id = state.custom_vocab.pad_id
        else:
            rng = np.random.default_rng(77)
            embs = rng.standard_normal((2, 512)).astype(np.float64)
            spats = rng.uniform(0.0, 1.0, size=(2, 49)).astype(np.float64)
            clss = np.array([0, 1], dtype=np.int64)
            boxes = np.array([[0.5, 0.5, 0.4, 0.4], [0.4, 0.6, 0.5, 0.3]], dtype=np.float64)
            c_in1, c_tg1 = state.custom_vocab.encode_caption("a small white bird in the middle center", MAX_SEQ_LEN)
            c_in2, c_tg2 = state.custom_vocab.encode_caption("a large red car in the lower left", MAX_SEQ_LEN)
            c_in = np.stack([c_in1, c_in2], axis=0)
            c_tg = np.stack([c_tg1, c_tg2], axis=0)
            model_ref = PureMathHybridDetector(num_classes=2, vocab_size=len(state.custom_vocab), seed=42)
            pad_id = state.custom_vocab.pad_id

        results = model_ref.numerical_gradient_check(
            embs, spats, clss, boxes, c_in, c_tg, pad_id=pad_id, eps=1e-5
        )
    return {
        "eps": 1e-5,
        "all_passed": all(r["passed"] for r in results),
        "max_rel_error": max(r["rel_error"] for r in results) if results else 0.0,
        "checks": results,
    }


@app.post("/api/verify/overfit-single")
def run_overfit_single(req: OverfitRequest) -> dict[str, Any]:
    with state.lock:
        if len(state.custom_samples) >= 1:
            s = state.custom_samples[0]
            emb = s["views"][0]["embedding"][None, :]
            spat = s["views"][0]["spatial_49"][None, :]
            cls_name = s["class_name"]
            box = np.array([s["bbox"]], dtype=np.float64)
            cap = s["caption"]
            preview_img = s["image_data"]
        elif len(state.demo_samples) >= 1:
            demo = state.demo_samples[0]
            pil_img = decode_base64_image(demo["image_data"])
            prep = preprocess_clip_224(pil_img, preserve_aspect=True)
            enc_out = state.encoder.encode_image(prep["model_batch"])
            emb = enc_out["embedding_512"][None, :]
            spat = spatial_7x7_summary(enc_out["spatial_7x7"])[None, :]
            cls_name = demo["name"]
            txt_vec = state.encoder.encode_text(f"a photo of a {cls_name}")
            cam_64, cam_box = state.encoder.compute_text_cam_and_bbox(enc_out["spatial_7x7"], txt_vec)
            box = np.array([cam_box], dtype=np.float64)
            cap = describe_cam_region(prep["rgb_uint8"], cam_64, cam_box, cls_name)["caption"]
            preview_img = demo["image_data"]
        else:
            raise HTTPException(status_code=400, detail="No demo or custom sample available.")

        vocab = Vocabulary.build_from_captions([cap])
        c_in, c_tg = vocab.encode_caption(cap, MAX_SEQ_LEN)
        temp_model = PureMathHybridDetector(num_classes=2, vocab_size=len(vocab), seed=17)
        hist = temp_model.train_on_custom_features(
            embeddings=emb,
            spatials=spat,
            target_classes=np.array([0], dtype=np.int64),
            target_boxes=box,
            cap_in=c_in[None, :],
            cap_tg=c_tg[None, :],
            pad_id=vocab.pad_id,
            epochs=req.steps,
            batch_size=1,
            base_lr=req.lr,
            optimizer_name=req.optimizer,
            anneal_schedule="linear",
        )
        pred = temp_model.predict(emb[0], spat[0], vocab.start_id, vocab.end_id, MAX_SEQ_LEN)
        pred_cap = vocab.decode_ids([st["predicted_id"] for st in pred["caption_steps"]])

    return {
        "sample": {
            "image_data": preview_img,
            "class_name": cls_name,
            "caption": cap,
        },
        "history": [{"step": h["epoch"], "total_loss": h["train_loss"]} for h in hist[:: max(1, len(hist) // 15)]],
        "initial_loss": hist[0]["train_loss"],
        "final_loss": hist[-1]["train_loss"],
        "final_iou": hist[-1]["train_iou"],
        "predicted_class": cls_name if pred["pred_class_idx"] == 0 else "other",
        "class_match": pred["pred_class_idx"] == 0,
        "predicted_caption": pred_cap,
        "caption_exact_match": pred_cap == cap,
    }
