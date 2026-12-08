<div align="center">

<img src="assets/hero_banner.svg" alt="Pure-Math Vision & Custom Object Detection AI Banner" width="100%" />

<p>
  <img src="https://img.shields.io/badge/Runtime%20PyTorch%2FTF-ZERO%20Frameworks-34d399?style=for-the-badge" alt="Zero Runtime ML Frameworks" />
  <img src="https://img.shields.io/badge/Backbone-Pure--NumPy%20CLIP%20ViT--B%2F32-38bdf8?style=for-the-badge" alt="Pure-NumPy CLIP" />
  <img src="https://img.shields.io/badge/Custom%20Head-110%2C244%20Trainable%20Params-a78bfa?style=for-the-badge" alt="110244 Params" />
  <img src="https://img.shields.io/badge/Grad%20Check-18%2F18%20Pass%20(max%204.01e--8)-fbbf24?style=for-the-badge" alt="Gradient Check" />
  <img src="https://img.shields.io/badge/Deploy-Render%20Blueprint%20Ready-46e3b7?style=for-the-badge" alt="Render Ready" />
</p>

<h3>
  Open-Vocabulary Recognition &nbsp;·&nbsp; Custom Multi-Crop Few-Shot Training &nbsp;·&nbsp; Glass-Box Calculus Verification
</h3>

<p>
  <strong>Upload any photo, run live webcam inference, sketch on canvas, prompt custom classes in plain text, or teach brand-new object categories from a handful of photos—executed end-to-end in pure NumPy &amp; Python with explicit forward/backward propagation and verified finite-difference gradients.</strong>
</p>

</div>

---

## Why This Project Exists

Small closed-set CNNs trained from scratch on synthetic `32×32` icons fail on real photography—misclassifying everyday uploads like a bird into a tiny fixed label list such as `Car`.

This application solves that with a **glass-box, zero-framework dual-engine architecture**:

1. **Zero-Shot Open-Vocabulary Engine (`nn_core/clip_numpy.py`):** A full **12-layer CLIP ViT-B/32 Vision Transformer**, **12-layer Causal Text Transformer**, and **pure-Python Byte-Pair Encoding (BPE) tokenizer** reimplemented completely in NumPy (`84` built-in real-world classes + any custom comma-separated user prompt), paired with EXIF-aware aspect-preserving `224×224` preprocessing, `7×7` text-aligned spatial Class Activation Maps (CAM), and IoA/IoU **Non-Maximum Suppression (NMS)**.
2. **Trainable Custom Multi-Task Neural Network (`nn_core/hybrid_head.py`):** Users can upload photos of custom concepts, auto-augment each sample into **5 deterministic crops** (`full`, `center`, `upper-left`, `upper-right`, `lower-center`), and train **`PureMathHybridDetector`** (`110,244` trainable parameters) live via **FastAPI + SSE** with:
   - **Head 1 (Classification + Prototype Fusion + OOD Guard):** He-initialized MLP fused (`0.65 / 0.35`) with L2-normalized class prototype cosine centroids and entropy thresholding.
   - **Head 2 (Bounding-Box Localization):** Sigmoid `[cx, cy, w, h]` regression combining the `128D` Visual Fingerprint with `7×7` spatial patch energy under Smooth L1 loss (`×6` weight).
   - **Head 3 (Natural-Language Explanation):** **`RecurrentCaptionHead`** using explicit Backpropagation Through Time (**BPTT**) (`<START> → size → color → class → region → <END>`).
   - **Stage 5 Mathematical Proof:** Runtime finite-difference numerical slope check ($\epsilon = 10^{-5}$) across every trainable weight and bias tensor.

---

## Observed Results & Animated Visual Artifacts

Every animation and chart below was rendered directly from live model execution on repository assets via [`scripts/generate_readme_assets.py`](scripts/generate_readme_assets.py) (exact raw metrics logged in [`assets/observed_metrics.json`](assets/observed_metrics.json)).

### 1. Live Open-Vocabulary & Multi-Object NMS Output Showcase

<p align="center">
  <img src="assets/live_detection_showcase.gif" alt="Live Pure-NumPy CLIP Open-Vocab and Multi-Object NMS Detection Showcase" width="95%" />
</p>

<details open>
<summary><strong>Observed Inference Output Table (from <code>assets/observed_metrics.json</code>)</strong></summary>

| Test Image / Case | Head 1 Prediction | Confidence | Top-1 CAM Box `[cx, cy, w, h]` | Multi-Object NMS Detections | Head 3 Explanation |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `static/demo_photos/cat.jpg` | **`cat`** | `92.25%` | `[0.5000, 0.5000, 0.9400, 0.9400]` | `cat` (`53.55%`) @ `[0.7857, 0.5000, 0.4286, 0.4286]` | *"a large brown cat in the middle center against a soft backdrop"* |
| `static/demo_photos/coffee.jpg` | **`coffee cup`** | `97.80%` | `[0.4531, 0.5000, 0.9062, 0.9400]` | `coffee cup` (`89.25%`) @ `[0.5000, 0.7857, 0.4286, 0.4286]` | *"a large brown coffee cup in the middle center against a soft backdrop"* |
| `static/demo_photos/motorcycle.jpg` | **`motorcycle`** | `97.93%` | `[0.5000, 0.5000, 0.9400, 0.9400]` | `motorcycle` (`43.92%`) @ `[0.7857, 0.2143, 0.4286, 0.4286]` | *"a large white motorcycle in the middle center against a soft backdrop"* |
| `static/demo_photos/photographer.jpg` | **`camera`** | `76.00%` | `[0.5000, 0.5000, 0.9400, 0.9400]` | `man` (`17.21%`) @ `[0.7857, 0.2143, 0.4286, 0.4286]` | *"a large white camera in the middle center against a soft backdrop"* |
| **Multi-Object Composite (`cat + coffee`)** | **`coffee cup`** | `74.46%` | `[0.5000, 0.5000, 0.9400, 0.9400]` | **`cat` (`94.63%`)** + **`coffee cup` (`56.60%`)** | *"a large orange coffee cup in the middle center against a soft backdrop"* |

</details>

---

### 2. Glass-Box Tensor Flow: Stage 1 → Stage 2 → Stage 3

Inspect every intermediate tensor generated during a forward pass on `cat.jpg`: `224×224` standardized RGB planes, learned `32×32` patch filters forming `7×7` activation grids, Transformer hidden state hierarchies across blocks 3/6/9/12, and the L2-normalized `512D` visual fingerprint aligned to text embeddings.

<p align="center">
  <img src="assets/neural_internals_flow.gif" alt="Stage 1 to 3 Pure-NumPy CLIP Tensor Internals Flow" width="95%" />
</p>

---

### 3. Custom Few-Shot Multi-Task Training & Stage 5 Calculus Verification

Training `PureMathHybridDetector` from scratch on **5-crop CLIP embeddings** of custom classes (`cat`, `coffee`, `motorcycle`) for `50` epochs using pure-math **Adam** + **Cosine Annealing** (`0.006 → 0.0003`):

<p align="center">
  <img src="assets/training_curriculum.gif" alt="50-Epoch Pure-Math Training Curriculum and Bounding Box Convergence" width="95%" />
</p>

<br />

<p align="center">
  <img src="assets/stage5_verification_dashboard.png" alt="Stage 5 Numerical Slope Verification and Confusion Matrix" width="98%" />
</p>

| Benchmark / Verification Check | Observed Value | Scope & Notes |
| :--- | :---: | :--- |
| **Epoch 50 Total Multi-Task Loss** | **`0.0392`** (`0.039151`) | Cross-Entropy + Smooth L1 (`×6.0`) + RNN BPTT |
| **Epoch 50 Train Accuracy / Token Acc** | **`100.0%` / `100.0%`** | `1.0` classification & `1.0` token prediction over 5-crop views |
| **Epoch 50 Train Box Mean IoU** | **`90.2%`** (`0.9020`) | Sigmoid `[cx, cy, w, h]` regression convergence |
| **Evaluated Accuracy & Confusion Matrix** | **`100.0%`** (`[[1,0,0],[0,1,0],[0,0,1]]`) | `Mean IoU: 88.46%` across `cat`, `coffee`, `motorcycle` |
| **Stage 5 Numerical Slope Check ($\epsilon = 10^{-5}$)** | **`18 / 18` Tensors PASSED** | Max relative error **`4.01 × 10⁻⁸`** (`threshold < 1e-4`) |
| **Automated Test Suite (`pytest`)** | **`13 / 13` Passed** | Pure-math layers, BPTT, NMS, BPE tokenizer, & all FastAPI endpoints |
| **Cold Load / Single-Frame Inference (CPU)** | **`0.94s` load · `0.743s` encode** | `0.001s` cached 84-class classify; `565.9 MB` live process RSS |

---

## System Architecture & Calculus Pipeline

<p align="center">
  <img src="assets/architecture_animated.svg" alt="Animated Pure-Math System Architecture Diagram" width="100%" />
</p>

```mermaid
flowchart LR
    subgraph IN["1. Input & Aspect-Safe Normalization"]
        A["Image Upload / Webcam / Sketch"] --> B["EXIF Transpose + 224x224 Pad"]
        B --> C["5-Crop Augment (Custom Mode)"]
    end

    subgraph CLIP["2. Pure-NumPy CLIP ViT-B/32 (Zero Torch)"]
        B --> D["32x32 Patch Conv -> 7x7 Grid"]
        D --> E["12 Vision Blocks (768d, 12 Heads)"]
        E --> F["512D Visual Embedding + 7x7 Spatial"]
        T["Custom Prompt / 84 Labels"] --> BPE["Pure-Python BPE Tokenizer (49,408 Vocab)"]
        BPE --> TXT["12 Causal Text Blocks -> 512D Text"]
    end

    subgraph HEADS["3. Multi-Task Heads & NMS"]
        F & TXT --> H1["Head 1: Cosine Zero-Shot / Pure-Math MLP + Prototypes"]
        F & TXT --> H2["Head 2: 7x7 Text CAM + Sigmoid Box + IoA/IoU NMS"]
        F --> FP["512D -> 128D Visual Fingerprint"] --> H3["Head 3: RecurrentCaptionHead (BPTT)"]
    end

    subgraph PROOF["4. Calculus Proof & Live UI"]
        H1 & H2 & H3 --> LOSS["Multi-Task Loss + Adam/SGD Cosine LR"]
        LOSS --> GRAD["Stage 5 Finite-Diff Check (eps=1e-5, 18 Tensors)"]
        H1 & H2 & H3 --> UI["FastAPI + Vanilla JS Studio + SSE Stream"]
    end
```

<details>
<summary><strong>Core Mathematical Building Blocks Implemented From Scratch</strong></summary>

- **Convolution & Spatial Pooling (`nn_core/math_ops.py`):** Explicit `im2col` / `col2im`, numerical stability Softmax/LogSoftmax, Smooth L1 Huber regression, IoU / IoA **Non-Maximum Suppression**, and global L2 gradient clipping.
- **Vision & Text Transformers (`nn_core/clip_numpy.py`):** Exact LayerNorm, QuickGELU ($x \cdot \sigma(1.702 x)$), multi-head scaled dot-product self-attention, causal attention masks for text tokens, and `7×7` grid cosine projection for zero-shot patch heatmaps.
- **Custom Multi-Task Backprop (`nn_core/hybrid_head.py`):** Explicit Jacobian flow from Sigmoid bounding boxes (`d_box * p * (1 - p)`), cross-entropy softmax (`probs - one_hot`), and sequential RNN hidden-state accumulation (`RecurrentCaptionHead.backward`) down into the shared `128D` Visual Fingerprint projection.
- **Optimizers & Annealing (`nn_core/optimizers.py`):** `SGD`, `SGDMomentum`, and `Adam` ($\hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$ with decoupled weight decay on `W` tensors) + Cosine & Step learning-rate schedules.

</details>

---

## Tech Stack

| Layer | Technologies Used | Purpose |
| :--- | :--- | :--- |
| **Deep Learning Core** | **NumPy (`2.5.1`)**, Python stdlib (`math`, `json`, `re`) | Pure-NumPy CLIP ViT-B/32, BPE tokenizer, explicit forward/backward layers, BPTT RNN, Adam/SGD, Stage 5 finite-difference gradient checker |
| **Image Processing** | **Pillow (`12.3.0`)** | EXIF orientation correction, aspect-ratio padding (`224×224`), `5-crop` augmentation, CAM colormap overlays, base64 I/O |
| **Backend API** | **FastAPI (`0.141.1`)**, **Uvicorn (`0.52.0`)**, **Pydantic (`2.13.4`)**, `python-multipart` | REST inference endpoints, custom project persistence (`checkpoints/custom_projects/`), live Server-Sent Events (`/api/train/stream`) |
| **Frontend Studio** | **Vanilla HTML5 · CSS3 · ES6+ JavaScript · SVG** | Dark glassmorphic UI, multi-box SVG overlays, interactive drawing canvas, 3 FPS live webcam stream, progressive tensor inspector |
| **Verification & Visuals** | **pytest**, **Matplotlib** (asset generation script only) | Automated math & API test suite (`13` tests) and reproducible benchmark/README asset pipeline |
| **Cloud Deployment** | **Render** (`render.yaml` Blueprint + `scripts/setup_clip.py`) | Zero-framework production hosting with automatic weight verification/fetching and `/api/state` health checks |

---

## Project Structure

```text
├── app.py                              # FastAPI server, inference routing, SSE training loop & API
├── render.yaml                         # Render Blueprint (Infrastructure-as-Code)
├── requirements.txt                    # Zero-torch/zero-TF runtime dependencies
├── nn_core/
│   ├── clip_numpy.py                   # Pure-NumPy CLIP ViT-B/32 Vision + Text + BPE + 7x7 CAM
│   ├── hybrid_head.py                  # Trainable 3-head custom detector + BPTT + Stage 5 check
│   ├── layers.py                       # Pure-math Conv2D (im2col/col2im), Linear, ReLU, MaxPool, RNN
│   ├── math_ops.py                     # Softmax, Smooth L1, IoU, Non-Maximum Suppression, grad clip
│   └── optimizers.py                   # SGD, Momentum, Adam + LR annealing schedules
├── data_engine/
│   ├── real_dataset.py                 # 5-crop CLIP augmentation, nearest-neighbor match & region text
│   ├── preprocessing.py                # EXIF-safe image decoding, encoding & crop utilities
│   └── vocabulary.py                   # Caption word-level vocabulary encoder/decoder
├── static/
│   ├── index.html                      # Single-page studio interface (Detect / Teach / Inspect / Verify)
│   ├── styles.css                      # Glassmorphic dark UI theme
│   ├── app.js                          # Live webcam loop, canvas drawer, SVG boxes & SSE subscriber
│   └── demo_photos/                    # Built-in sample images (cat, coffee, motorcycle, photographer)
├── scripts/
│   ├── setup_clip.py                   # Render/local bootstrapper to verify or download CLIP NPZ weights
│   ├── export_clip_npz.py              # Offline utility to export OpenAI ViT-B-32.pt -> clip_vit_b32.npz
│   └── generate_readme_assets.py       # Reproduces all GIFs, charts & observed_metrics.json in assets/
├── tests/
│   ├── test_math_verification.py       # Unit tests for gradients, BPTT, NMS, BPE, & zero-torch CLIP
│   └── test_api.py                     # Integration tests for all FastAPI routes & project persistence
└── assets/                             # Animated SVGs, GIFs, verification dashboard & raw metrics JSON
```

---

## Running Locally

### 1. Install Dependencies (Zero PyTorch / Zero TensorFlow)

```bash
pip install -r requirements.txt
```

### 2. Verify Pure-Math & API Tests

```bash
python -m pytest -v tests/
```

### 3. Launch the Live Web Studio

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser.

*(Optional)* Regenerate all README animations and benchmark metrics from scratch:

```bash
python scripts/generate_readme_assets.py
```

---

## Deploying to Render

### Important Notes Before Pushing to GitHub & Render

1. **CLIP Weights (`clip_vit_b32.npz` — `303.25 MB`):** GitHub rejects standard pushes containing files over `100 MB`.
   - **Recommended:** Keep `checkpoints/clip/clip_vit_b32.npz` ignored in `.gitignore`, upload `clip_vit_b32.npz` once as a GitHub Release asset (or S3/R2/Hugging Face file URL), and set **`CLIP_WEIGHTS_URL`** in Render's Environment Variables. During build, [`scripts/setup_clip.py`](scripts/setup_clip.py) automatically streams it directly to disk and builds `default_labels_cache.npz`.
   - **Alternative:** Track `checkpoints/clip/clip_vit_b32.npz` using **Git LFS** (after removing it from `.gitignore`).
2. **Memory & Worker Concurrency Sizing:** Measured live FastAPI + `PureNumpyCLIP` memory working set is **`~566 MB`** (`565.9 MB` RSS).
   - Render `free` and `starter` tiers are capped at **`512 MB` RAM**, which risks OOM crashes under image uploads.
   - Use **`1c-2g` (`standard`, `1 vCPU · 2 GB RAM`)** with **`WEB_CONCURRENCY=1`** so Uvicorn runs a single worker with ample headroom.

---

### Option A: One-Click Blueprint Deployment (`render.yaml`)

This repository already ships [`render.yaml`](render.yaml) at the root:

```yaml
services:
  - type: web
    name: pure-math-vision-ai
    runtime: python
    plan: 1c-2g
    healthCheckPath: /api/state
    buildCommand: pip install --upgrade pip && pip install -r requirements.txt && python scripts/setup_clip.py --warm-cache
    startCommand: uvicorn app:app --host 0.0.0.0 --port $PORT
    envVars:
      - key: PYTHON_VERSION
        value: 3.12.8
      - key: WEB_CONCURRENCY
        value: "1"
      - key: CLIP_WEIGHTS_URL
        sync: false
```

1. Push the repository to GitHub/GitLab.
2. In the **Render Dashboard**, click **New + → Blueprint** and select your repository.
3. When prompted for `CLIP_WEIGHTS_URL`, paste the direct download URL to `clip_vit_b32.npz` (skip if using Git LFS).
4. Click **Apply** — Render builds, verifies `checkpoints/clip/`, warms the 84-class cache, starts Uvicorn on `$PORT`, and marks the service live after `GET /api/state` returns `200 OK`.

---

### Option B: Manual Render Web Service Commands (Copy & Paste)

If creating a Web Service manually in the Render Dashboard (**New + → Web Service**):

| Render Field | Exact Value / Command |
| :--- | :--- |
| **Environment / Runtime** | `Python 3` |
| **Instance Type** | `Standard (1c-2g · 2 GB RAM)` *(recommended for `~566 MB` CLIP footprint)* |
| **Build Command** | `pip install --upgrade pip && pip install -r requirements.txt && python scripts/setup_clip.py --warm-cache` |
| **Start Command** | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
| **Health Check Path** | `/api/state` |

Add these **Environment Variables** in Render's **Environment** tab:

```env
PYTHON_VERSION=3.12.8
WEB_CONCURRENCY=1
CLIP_WEIGHTS_URL=https://github.com/GOWTH4M-444/image_detection_noFramework/releases/download/v1.0.0/clip_vit_b32.npz
```

*(Optional Persistent Disk)* If you attach a Render Persistent Disk at `/var/data` to preserve custom trained projects or cached CLIP weights across deploys, also set:

```env
CLIP_PERSIST_DIR=/var/data/clip
```

---

## Core API Endpoints

| Method & Route | Description |
| :--- | :--- |
| `GET /` | Serves the single-page Web Studio |
| `GET /api/state` | Returns active backbone info, `110,244` trainable params, 84 open-vocab labels, custom classes, and saved projects (Render health check) |
| `POST /api/analyze` | Base64 JSON image analysis (`general` open-vocab / custom prompts OR `custom` trained model + multi-object NMS) |
| `POST /api/analyze-file` | Multipart file upload inference endpoint (`UploadFile`) |
| `POST /api/dataset/add` | Adds a labeled photo + runs automatic **5-crop** CLIP feature extraction |
| `POST /api/train/custom` | Trains `PureMathHybridDetector` in background (`epochs`, `batch_size`, `lr`, `optimizer`, `anneal`) |
| `GET /api/train/stream` | Server-Sent Events (SSE) live training epoch stream + final Confusion Matrix evaluation |
| `POST /api/verify/grad-check` | Runs live Stage 5 numerical vs analytical slope check ($\epsilon = 10^{-5}$) |
| `POST /api/projects/save` / `load` | Persists and reloads named custom detector checkpoints |
