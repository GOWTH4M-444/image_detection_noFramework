"""End-to-end API tests for pure-NumPy CLIP open-vocab vision, multi-object NMS, and custom training."""

import base64
from io import BytesIO
from pathlib import Path
import re
import shutil
import sys
import time
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import PROJECTS_DIR, app
from data_engine import decode_base64_image


client = TestClient(app)


def test_frontend_ids_and_state() -> None:
    html = Path("static/index.html").read_text(encoding="utf-8")
    js = Path("static/app.js").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([^"]+)"', html))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', js))
    assert not (js_ids - html_ids)

    res_html = client.get("/")
    assert res_html.status_code == 200
    assert "Custom Image Recognition AI" in res_html.text

    res_state = client.get("/api/state")
    assert res_state.status_code == 200
    data = res_state.json()
    assert data["open_vocab_count"] >= 80
    assert data["trainable_params"] > 0
    assert "torch" not in sys.modules
    assert "tensorflow" not in sys.modules


def test_open_vocab_and_custom_prompts_detection() -> None:
    samples = client.get("/api/samples").json()["samples"]
    by_name = {s["name"]: s for s in samples}

    # Test open-vocab default classification on cat + custom prompt labels on coffee
    res_cat = client.post(
        "/api/analyze",
        json={"image_base64": by_name["cat"]["image_data"], "mode": "general", "multi_object": True},
    )
    assert res_cat.status_code == 200
    out_cat = res_cat.json()
    assert out_cat["active_mode"] == "general"
    assert out_cat["predicted_class"] == "cat"
    assert out_cat["confidence"] > 0.6

    res_cof = client.post(
        "/api/analyze",
        json={
            "image_base64": by_name["coffee"]["image_data"],
            "mode": "general",
            "custom_labels": "bird, dog, coffee cup, airplane",
        },
    )
    assert res_cof.status_code == 200
    assert res_cof.json()["predicted_class"] == "coffee cup"

    # Composite multi-object check (cat left + coffee right)
    cat_img = decode_base64_image(by_name["cat"]["image_data"]).resize((112, 224))
    cof_img = decode_base64_image(by_name["coffee"]["image_data"]).resize((112, 224))
    combo = Image.new("RGB", (224, 224))
    combo.paste(cat_img, (0, 0))
    combo.paste(cof_img, (112, 0))
    buf = BytesIO()
    combo.save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    res_combo = client.post(
        "/api/analyze",
        json={"image_base64": b64, "mode": "general", "multi_object": True},
    )
    assert res_combo.status_code == 200
    assert len(res_combo.json()["detections"]) >= 1


def test_custom_multicrop_train_nearest_and_project_persistence() -> None:
    by_name = {s["name"]: s for s in client.get("/api/samples").json()["samples"]}
    cat_img = by_name["cat"]["image_data"]
    coffee_img = by_name["coffee"]["image_data"]

    client.post("/api/projects/clear")

    r1 = client.post(
        "/api/dataset/add",
        json={"image_base64": cat_img, "class_name": "my_pet", "bbox": [0.5, 0.5, 0.6, 0.6]},
    )
    assert r1.status_code == 200
    assert r1.json()["sample"]["view_count"] >= 4

    r2 = client.post(
        "/api/dataset/add",
        json={"image_base64": coffee_img, "class_name": "my_drink", "bbox": [0.5, 0.5, 0.5, 0.5]},
    )
    assert r2.status_code == 200

    res_tr = client.post(
        "/api/train/custom",
        json={"epochs": 25, "batch_size": 4, "base_lr": 0.008, "optimizer": "adam"},
    )
    assert res_tr.status_code == 200

    for _ in range(40):
        st = client.get("/api/state").json()
        if not st["training_active"] and st["custom_trained"]:
            break
        time.sleep(0.1)

    st = client.get("/api/state").json()
    assert st["custom_trained"] is True
    assert st["custom_eval"]["accuracy"] == 1.0
    assert st["custom_eval"]["confusion_matrix"] == [[1, 0], [0, 1]]

    res_save = client.post("/api/projects/save", json={"name": "pytest_temp_proj"})
    assert res_save.status_code == 200
    client.post("/api/projects/clear")
    assert client.get("/api/state").json()["custom_trained"] is False

    res_load = client.post("/api/projects/load", json={"name": "pytest_temp_proj"})
    assert res_load.status_code == 200
    assert client.get("/api/state").json()["custom_trained"] is True

    pred_cat = client.post(
        "/api/analyze",
        json={"image_base64": cat_img, "mode": "custom", "multi_object": True},
    ).json()
    assert pred_cat["active_mode"] == "custom"
    assert pred_cat["predicted_class"] == "my_pet"
    assert len(pred_cat["nearest_matches"]) >= 1

    client.post("/api/projects/clear")
    temp_dir = PROJECTS_DIR / "pytest_temp_proj"
    if temp_dir.exists():
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_verify_grad_check_and_overfit_endpoints() -> None:
    res_gc = client.post("/api/verify/grad-check")
    assert res_gc.status_code == 200
    assert res_gc.json()["all_passed"] is True

    res_ov = client.post(
        "/api/verify/overfit-single",
        json={"steps": 80, "lr": 0.006, "optimizer": "adam"},
    )
    assert res_ov.status_code == 200
    ov = res_ov.json()
    assert ov["final_loss"] < 0.2
    assert ov["class_match"] is True
