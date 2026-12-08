(() => {
  const BOX_COLORS = ["#38bdf8", "#34d399", "#fbbf24", "#a78bfa", "#f472b6"];

  const state = {
    customClasses: [],
    customTrained: false,
    detectMode: "auto",
    samples: [],
    activeInputMode: "upload",
    activeImageData: null,
    activeSampleId: null,
    lastAnalysis: null,
    customTrainHistory: [],
    eventSource: null,
    brushColor: "#e43838",
    isDrawing: false,
    typeTimer: null,
    annotatorImageData: null,
    pendingFiles: [],
    isBoxing: false,
    boxStart: null,
    webcamStream: null,
    liveTimer: null,
    liveBusy: false,
  };

  const PALETTE = [
    "#e43838",
    "#3484ec",
    "#2ec65c",
    "#f2ce30",
    "#f48426",
    "#a652e0",
    "#eef2f8",
    "#1c1e24",
  ];

  // -------------------- Navigation & Tabs --------------------
  function switchView(viewName) {
    document.querySelectorAll(".nav-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view").forEach((sec) => {
      sec.classList.toggle("active", sec.id === `view-${viewName}`);
    });
    if (viewName !== "analyze") {
      stopLiveCameraLoop();
    }
  }

  document.querySelectorAll(".nav-pill").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });

  document.getElementById("open-math-btn").addEventListener("click", () => switchView("inspect"));
  document.getElementById("back-to-analyze-btn").addEventListener("click", () => switchView("analyze"));

  function openCustomStudioWithActiveImage(suggestedClass = "") {
    if (state.activeImageData) {
      loadImageIntoAnnotator(state.activeImageData, suggestedClass);
    }
    switchView("custom");
  }

  document.getElementById("send-to-custom-btn").addEventListener("click", () => openCustomStudioWithActiveImage(""));
  document.getElementById("teach-from-result-btn").addEventListener("click", () => openCustomStudioWithActiveImage(""));

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.inputTab;
      state.activeInputMode = tab;
      document.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".input-pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${tab}`));
      if (tab === "draw") {
        syncDrawAsActiveInput();
      }
      if (tab !== "camera") {
        stopLiveCameraLoop();
      }
    });
  });

  document.querySelectorAll(".mode-opt").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.disabled) return;
      state.detectMode = btn.dataset.detectMode;
      document.querySelectorAll(".mode-opt").forEach((b) => b.classList.toggle("active", b === btn));
      if (state.activeImageData) analyzeCurrentImage();
    });
  });

  document.getElementById("toggle-multi-object").addEventListener("change", () => {
    if (state.activeImageData && state.lastAnalysis) analyzeCurrentImage();
  });

  document.querySelectorAll(".pipe-node").forEach((node) => {
    node.addEventListener("click", () => {
      const st = node.dataset.stage;
      document.querySelectorAll(".pipe-node").forEach((n) => n.classList.toggle("active", n === node));
      document.querySelectorAll(".stage-panel").forEach((p) => p.classList.toggle("active", p.id === `stage-panel-${st}`));
    });
  });

  // -------------------- State & Projects --------------------
  async function loadSystemState() {
    const res = await fetch("/api/state");
    const data = await res.json();
    state.customClasses = data.custom_classes || [];
    state.customTrained = Boolean(data.custom_trained);

    const badge = document.getElementById("model-status-badge");
    const paramBadge = document.getElementById("param-count-badge");
    const customPill = document.getElementById("custom-count-pill");
    const customModeBtn = document.getElementById("custom-mode-btn");

    paramBadge.textContent = `${data.trainable_params.toLocaleString()} pure-math head params`;

    if (state.customTrained && state.customClasses.length > 0) {
      badge.textContent = `Custom (${state.customClasses.length} classes) + Open-Vocab`;
      customModeBtn.disabled = false;
    } else {
      badge.textContent = `Open-Vocab (${data.open_vocab_count || 84} Classes) Ready`;
      customModeBtn.disabled = true;
      if (state.detectMode === "custom") {
        state.detectMode = "auto";
        document.querySelectorAll(".mode-opt").forEach((b) =>
          b.classList.toggle("active", b.dataset.detectMode === "auto")
        );
      }
    }

    const customCount = (data.custom_samples || []).length;
    customPill.textContent = String(customCount);
    customPill.classList.toggle("hidden", customCount === 0);

    renderQuickClassPills();
    renderCustomQueue(data.custom_samples || []);
    renderProjectsDropdown(data.projects || [], data.active_project);
    renderCustomEval(data.custom_eval, state.customClasses);
    renderLayerDiagnostics(data.layer_diagnostics);
  }

  function renderProjectsDropdown(projects, activeName) {
    const sel = document.getElementById("saved-projects-select");
    sel.innerHTML = "";
    if (!projects || projects.length === 0) {
      sel.innerHTML = `<option value="">(no saved projects)</option>`;
      return;
    }
    projects.forEach((p) => {
      const opt = document.createElement("option");
      opt.value = p.name;
      opt.textContent = `${p.name} (${p.sample_count} imgs)`;
      if (p.name === activeName) opt.selected = true;
      sel.appendChild(opt);
    });
  }

  function renderCustomEval(evalObj, classes) {
    const box = document.getElementById("custom-eval-box");
    if (!evalObj || !evalObj.confusion_matrix || evalObj.confusion_matrix.length === 0) {
      box.classList.add("hidden");
      return;
    }
    box.classList.remove("hidden");
    document.getElementById("custom-eval-summary").textContent =
      `Acc: ${(evalObj.accuracy * 100).toFixed(1)}% · Mean IoU: ${(evalObj.mean_iou * 100).toFixed(1)}%`;

    const cm = evalObj.confusion_matrix;
    const headers = classes.map((c) => `<th>${c.replace(/_/g, " ")}</th>`).join("");
    const rows = cm
      .map((row, rIdx) => {
        const cells = row
          .map((val, cIdx) => {
            const cls = rIdx === cIdx && val > 0 ? "cm-diag" : val > 0 && rIdx !== cIdx ? "cm-err" : "";
            return `<td class="${cls}">${val}</td>`;
          })
          .join("");
        return `<tr><th>${classes[rIdx].replace(/_/g, " ")}</th>${cells}</tr>`;
      })
      .join("");

    document.getElementById("confusion-matrix-wrap").innerHTML = `
      <table class="data-table cm-table">
        <thead><tr><th>True \\ Pred</th>${headers}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `;
  }

  document.getElementById("save-project-btn").addEventListener("click", async () => {
    const name = document.getElementById("project-name-input").value.trim() || "my_detector";
    const res = await fetch("/api/projects/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    if (res.ok) {
      await loadSystemState();
      document.getElementById("custom-add-feedback").textContent = `Saved project '${name}' to disk.`;
    }
  });

  document.getElementById("load-project-btn").addEventListener("click", async () => {
    const name = document.getElementById("saved-projects-select").value;
    if (!name) return;
    const res = await fetch("/api/projects/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    });
    if (res.ok) {
      await loadSystemState();
      document.getElementById("custom-add-feedback").textContent = `Loaded project '${name}'.`;
    }
  });

  document.getElementById("clear-project-btn").addEventListener("click", async () => {
    const res = await fetch("/api/projects/clear", { method: "POST" });
    if (res.ok) {
      document.getElementById("custom-train-progress").classList.add("hidden");
      await loadSystemState();
      document.getElementById("custom-add-feedback").textContent = `Cleared active custom workspace.`;
    }
  });

  // -------------------- Demo Samples --------------------
  async function loadSamples() {
    const res = await fetch("/api/samples");
    const data = await res.json();
    state.samples = data.samples || [];
    renderSampleGrid();
    if (!state.activeImageData && state.samples.length > 0) {
      selectSample(state.samples[0]);
    }
  }

  function renderSampleGrid() {
    const grid = document.getElementById("sample-grid");
    grid.innerHTML = "";
    state.samples.forEach((s) => {
      const btn = document.createElement("button");
      btn.className = "sample-tile" + (state.activeSampleId === s.id ? " selected" : "");
      btn.innerHTML = `<img src="${s.image_data}" alt="${s.name}" /><span>${s.name}</span>`;
      btn.addEventListener("click", () => selectSample(s));
      grid.appendChild(btn);
    });
  }

  function setActiveInput(imageDataUrl, label, meta, sampleObj = null) {
    state.activeImageData = imageDataUrl;
    state.activeSampleId = sampleObj ? sampleObj.id : null;
    document.getElementById("active-preview-img").src = imageDataUrl;
    document.getElementById("active-input-label").textContent = label;
    document.getElementById("active-input-meta").textContent = meta;
    if (!state.annotatorImageData) {
      loadImageIntoAnnotator(imageDataUrl, "");
    }
    renderSampleGrid();
  }

  function selectSample(sample) {
    setActiveInput(sample.image_data, sample.name, "Real 224×224 demo photo", sample);
  }

  // -------------------- Single & Batch Upload --------------------
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");

  function readFileAsDataUrl(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = (e) => resolve(e.target.result);
      reader.onerror = reject;
      reader.readAsDataURL(file);
    });
  }

  async function handleUploadedFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;

    const batchStrip = document.getElementById("batch-results-strip");
    const batchGrid = document.getElementById("batch-grid");

    if (files.length === 1) {
      batchStrip.classList.add("hidden");
      const url = await readFileAsDataUrl(files[0]);
      setActiveInput(url, files[0].name, "Custom uploaded image · 224×224 RGB", null);
      await analyzeCurrentImage();
      return;
    }

    // Batch test multiple uploaded photos
    batchStrip.classList.remove("hidden");
    batchGrid.innerHTML = "";
    const summaryEl = document.getElementById("batch-summary-text");
    summaryEl.textContent = `Testing ${files.length} photos...`;

    let done = 0;
    for (const file of files) {
      const url = await readFileAsDataUrl(file);
      const data = await runAnalyzePayload(url);
      done += 1;
      summaryEl.textContent = `${done} / ${files.length} analyzed`;

      if (done === 1) {
        setActiveInput(url, file.name, `Batch image 1/${files.length}`, null);
        state.lastAnalysis = data;
        renderSimpleResult(data);
        renderMathInspection(data);
      }

      const card = document.createElement("button");
      card.className = "batch-card";
      card.innerHTML = `
        <img src="${data.standardized_preview}" alt="${file.name}" />
        <span title="${file.name}">${data.predicted_class.replace(/_/g, " ")} (${(data.confidence * 100).toFixed(0)}%)</span>
      `;
      card.addEventListener("click", () => {
        setActiveInput(url, file.name, "Batch test photo", null);
        state.lastAnalysis = data;
        renderSimpleResult(data);
        renderMathInspection(data);
      });
      batchGrid.appendChild(card);
    }
  }

  fileInput.addEventListener("change", (e) => handleUploadedFiles(e.target.files));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length > 0) {
      handleUploadedFiles(e.dataTransfer.files);
    }
  });

  // -------------------- Live Camera Mode --------------------
  const videoEl = document.getElementById("webcam-video");
  const captureCanvas = document.getElementById("webcam-capture-canvas");
  const startCamBtn = document.getElementById("start-camera-btn");
  const capCamBtn = document.getElementById("capture-camera-btn");
  const liveToggle = document.getElementById("live-camera-toggle");

  function stopLiveCameraLoop() {
    if (state.liveTimer) {
      clearInterval(state.liveTimer);
      state.liveTimer = null;
    }
    liveToggle.checked = false;
  }

  startCamBtn.addEventListener("click", async () => {
    if (state.webcamStream) {
      stopLiveCameraLoop();
      state.webcamStream.getTracks().forEach((t) => t.stop());
      state.webcamStream = null;
      videoEl.srcObject = null;
      document.getElementById("camera-placeholder").classList.remove("hidden");
      startCamBtn.textContent = "Start Camera";
      capCamBtn.disabled = true;
      liveToggle.disabled = true;
      document.getElementById("camera-status").textContent = "Camera stopped.";
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
      state.webcamStream = stream;
      videoEl.srcObject = stream;
      document.getElementById("camera-placeholder").classList.add("hidden");
      startCamBtn.textContent = "Stop Camera";
      capCamBtn.disabled = false;
      liveToggle.disabled = false;
      document.getElementById("camera-status").textContent = "Camera active — capture or enable Live Auto.";
    } catch (err) {
      document.getElementById("camera-status").textContent = `Camera unavailable: ${err.message}`;
    }
  });

  function grabWebcamFrame() {
    const cctx = captureCanvas.getContext("2d");
    cctx.drawImage(videoEl, 0, 0, captureCanvas.width, captureCanvas.height);
    return captureCanvas.toDataURL("image/jpeg", 0.9);
  }

  capCamBtn.addEventListener("click", async () => {
    if (!state.webcamStream) return;
    const url = grabWebcamFrame();
    setActiveInput(url, "Camera Frame", "Captured 224×224 frame", null);
    await analyzeCurrentImage();
  });

  liveToggle.addEventListener("change", (e) => {
    if (!e.target.checked) {
      stopLiveCameraLoop();
      return;
    }
    state.liveTimer = setInterval(async () => {
      if (!state.webcamStream || state.liveBusy) return;
      state.liveBusy = true;
      try {
        const url = grabWebcamFrame();
        setActiveInput(url, "Live Camera", "Streaming ~3 FPS pure-NumPy inference", null);
        const data = await runAnalyzePayload(url);
        state.lastAnalysis = data;
        renderSimpleResult(data, true);
      } catch (_) {
        // skip transient frame error
      } finally {
        state.liveBusy = false;
      }
    }, 320);
  });

  // -------------------- Interactive Sketch Canvas --------------------
  const canvas = document.getElementById("draw-canvas");
  const ctx = canvas.getContext("2d");

  function fillCanvasBackdrop(type) {
    const w = canvas.width;
    const h = canvas.height;
    if (type === "sky") {
      const g = ctx.createLinearGradient(0, 0, 0, h);
      g.addColorStop(0, "#101836");
      g.addColorStop(1, "#2a3b6c");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    } else if (type === "road") {
      const g = ctx.createLinearGradient(0, 0, 0, h * 0.6);
      g.addColorStop(0, "#54a2f0");
      g.addColorStop(1, "#b2defc");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h * 0.6);
      ctx.fillStyle = "#444852";
      ctx.fillRect(0, h * 0.6, w, h * 0.4);
    } else if (type === "water") {
      const g = ctx.createLinearGradient(0, 0, 0, h * 0.6);
      g.addColorStop(0, "#64b2f4");
      g.addColorStop(1, "#b6e0fc");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h * 0.6);
      ctx.fillStyle = "#186098";
      ctx.fillRect(0, h * 0.6, w, h * 0.4);
    } else {
      const g = ctx.createLinearGradient(0, 0, 0, h * 0.62);
      g.addColorStop(0, "#5aa6f2");
      g.addColorStop(1, "#b4defc");
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h * 0.62);
      ctx.fillStyle = "#40863c";
      ctx.fillRect(0, h * 0.62, w, h * 0.38);
    }
    if (state.activeInputMode === "draw") syncDrawAsActiveInput();
  }

  function syncDrawAsActiveInput() {
    const url = canvas.toDataURL("image/png");
    setActiveInput(url, "Custom Sketch", "Interactive 256×256 pad → 224×224 RGB", null);
  }

  const swatchesEl = document.getElementById("color-swatches");
  PALETTE.forEach((col, i) => {
    const btn = document.createElement("button");
    btn.className = "swatch" + (i === 0 ? " active" : "");
    btn.style.background = col;
    btn.addEventListener("click", () => {
      state.brushColor = col;
      document.querySelectorAll(".swatch").forEach((s) => s.classList.toggle("active", s === btn));
    });
    swatchesEl.appendChild(btn);
  });

  document.querySelectorAll(".preset-btns button").forEach((b) => {
    b.addEventListener("click", () => fillCanvasBackdrop(b.dataset.bg));
  });
  document.getElementById("clear-canvas-btn").addEventListener("click", () => fillCanvasBackdrop("grass"));

  function canvasCoords(ev) {
    const rect = canvas.getBoundingClientRect();
    const clientX = ev.touches ? ev.touches[0].clientX : ev.clientX;
    const clientY = ev.touches ? ev.touches[0].clientY : ev.clientY;
    return {
      x: ((clientX - rect.left) / rect.width) * canvas.width,
      y: ((clientY - rect.top) / rect.height) * canvas.height,
    };
  }

  function paintStroke(ev) {
    if (!state.isDrawing) return;
    const { x, y } = canvasCoords(ev);
    const radius = Number(document.getElementById("brush-size").value) * 0.7;
    ctx.fillStyle = state.brushColor;
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fill();
  }

  canvas.addEventListener("mousedown", (e) => {
    state.isDrawing = true;
    paintStroke(e);
  });
  window.addEventListener("mouseup", () => {
    if (state.isDrawing) {
      state.isDrawing = false;
      syncDrawAsActiveInput();
    }
  });
  canvas.addEventListener("mousemove", paintStroke);
  canvas.addEventListener("touchstart", (e) => {
    e.preventDefault();
    state.isDrawing = true;
    paintStroke(e);
  });
  canvas.addEventListener("touchend", () => {
    if (state.isDrawing) {
      state.isDrawing = false;
      syncDrawAsActiveInput();
    }
  });
  canvas.addEventListener("touchmove", (e) => {
    e.preventDefault();
    paintStroke(e);
  });

  fillCanvasBackdrop("grass");

  // -------------------- Analyze Image --------------------
  const analyzeBtn = document.getElementById("analyze-btn");

  document.getElementById("custom-labels-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && state.activeImageData) {
      analyzeCurrentImage();
    }
  });

  async function runAnalyzePayload(imageData) {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image_base64: imageData,
        mode: state.detectMode,
        multi_object: document.getElementById("toggle-multi-object").checked,
        custom_labels: document.getElementById("custom-labels-input").value.trim(),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Detection failed");
    return data;
  }

  async function analyzeCurrentImage() {
    if (!state.activeImageData) return;
    analyzeBtn.disabled = true;
    analyzeBtn.querySelector("span").textContent = "Detecting...";

    try {
      const data = await runAnalyzePayload(state.activeImageData);
      state.lastAnalysis = data;
      renderSimpleResult(data);
      renderMathInspection(data);
    } catch (err) {
      alert(err.message);
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.querySelector("span").textContent = "Detect & Explain";
    }
  }

  analyzeBtn.addEventListener("click", analyzeCurrentImage);

  function setSvgBox(rectEl, boxNorm) {
    if (!rectEl || !boxNorm) return;
    const [cx, cy, w, h] = boxNorm;
    const x1 = Math.max(0, (cx - w * 0.5) * 100);
    const y1 = Math.max(0, (cy - h * 0.5) * 100);
    rectEl.setAttribute("x", x1.toFixed(2));
    rectEl.setAttribute("y", y1.toFixed(2));
    rectEl.setAttribute("width", Math.max(2, w * 100).toFixed(2));
    rectEl.setAttribute("height", Math.max(2, h * 100).toFixed(2));
  }

  function renderMultiBoxes(detections, fallbackBox, fallbackName, fallbackConf) {
    const group = document.getElementById("multi-boxes-group");
    const strip = document.getElementById("detections-strip");
    group.innerHTML = "";
    strip.innerHTML = "";

    const items =
      detections && detections.length > 0
        ? detections
        : [{ class_name: fallbackName, confidence: fallbackConf, bbox: fallbackBox }];

    items.forEach((det, idx) => {
      const color = BOX_COLORS[idx % BOX_COLORS.length];
      const bx = det.bbox;
      const x1 = Math.max(1, (bx.cx - bx.w * 0.5) * 100);
      const y1 = Math.max(1, (bx.cy - bx.h * 0.5) * 100);
      const w = Math.min(98 - x1, Math.max(4, bx.w * 100));
      const h = Math.min(98 - y1, Math.max(4, bx.h * 100));

      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", x1.toFixed(2));
      rect.setAttribute("y", y1.toFixed(2));
      rect.setAttribute("width", w.toFixed(2));
      rect.setAttribute("height", h.toFixed(2));
      rect.setAttribute("rx", "2");
      rect.setAttribute("fill", "none");
      rect.setAttribute("stroke", color);
      rect.setAttribute("stroke-width", idx === 0 ? "2.2" : "1.8");
      group.appendChild(rect);

      const labelY = y1 > 10 ? y1 - 2 : y1 + 8;
      const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
      txt.setAttribute("x", (x1 + 1.5).toFixed(2));
      txt.setAttribute("y", labelY.toFixed(2));
      txt.setAttribute("fill", color);
      txt.setAttribute("font-size", "5.5");
      txt.setAttribute("font-weight", "700");
      txt.setAttribute("paint-order", "stroke");
      txt.setAttribute("stroke", "#0b0f19");
      txt.setAttribute("stroke-width", "1.4");
      txt.textContent = `${det.class_name.replace(/_/g, " ")} ${(det.confidence * 100).toFixed(0)}%`;
      group.appendChild(txt);

      const pill = document.createElement("span");
      pill.className = "det-pill";
      pill.innerHTML = `<i class="det-swatch" style="background:${color}"></i>${det.class_name.replace(/_/g, " ")} ${(det.confidence * 100).toFixed(0)}%`;
      strip.appendChild(pill);
    });

    strip.classList.toggle("hidden", items.length <= 1);
  }

  function renderSimpleResult(data, instantText = false) {
    document.getElementById("result-empty").classList.add("hidden");
    document.getElementById("result-content").classList.remove("hidden");
    document.getElementById("inspect-ready-dot").classList.add("visible");

    const modeBadge = document.getElementById("res-mode-badge");
    modeBadge.textContent = data.active_mode === "custom" ? "My Custom Detector" : "CLIP Open-Vocab Vision";
    modeBadge.classList.toggle("badge-muted", data.active_mode !== "custom");

    document.getElementById("res-image").src = data.standardized_preview;
    document.getElementById("res-saliency").src = data.saliency_img;

    renderMultiBoxes(data.detections, data.bbox, data.predicted_class, data.confidence);
    document.getElementById("bbox-readout").textContent =
      `cx:${data.bbox.cx.toFixed(2)} cy:${data.bbox.cy.toFixed(2)} w:${data.bbox.w.toFixed(2)} h:${data.bbox.h.toFixed(2)}`;

    const oodBanner = document.getElementById("ood-banner");
    const oodText = document.getElementById("ood-detail-text");
    document.getElementById("sim-readout").textContent =
      `Similarity: ${(data.cosine_similarity * 100).toFixed(0)}%`;

    if (data.is_unfamiliar) {
      oodBanner.classList.remove("hidden");
      oodText.textContent =
        `Closest guess is "${data.predicted_class}" (${(data.confidence * 100).toFixed(0)}%). Teach this photo to build a custom detector for it!`;
    } else {
      oodBanner.classList.add("hidden");
    }

    document.getElementById("res-class").textContent = data.predicted_class.replace(/_/g, " ");
    document.getElementById("res-confidence").textContent = `${(data.confidence * 100).toFixed(1)}%`;

    const barsEl = document.getElementById("prob-bars");
    barsEl.innerHTML = "";
    data.class_probabilities.forEach((p) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span class="prob-name">${p.name.replace(/_/g, " ")}</span>
        <div class="prob-track"><div class="prob-fill" style="width:${(p.prob * 100).toFixed(1)}%"></div></div>
        <span>${(p.prob * 100).toFixed(0)}%</span>
      `;
      barsEl.appendChild(row);
    });

    // Nearest Matches (Custom mode proof)
    const nearestBox = document.getElementById("nearest-matches-box");
    const nearestGrid = document.getElementById("nearest-matches-grid");
    if (data.nearest_matches && data.nearest_matches.length > 0) {
      nearestBox.classList.remove("hidden");
      nearestGrid.innerHTML = data.nearest_matches
        .map(
          (m) => `
        <div class="nearest-card">
          <img src="${m.image_data}" alt="${m.class_name}" />
          <span>${m.class_name.replace(/_/g, " ")} ${(m.similarity * 100).toFixed(0)}%</span>
        </div>`
        )
        .join("");
    } else {
      nearestBox.classList.add("hidden");
    }

    if (state.typeTimer) clearInterval(state.typeTimer);
    const expEl = document.getElementById("res-explanation");
    const chipsEl = document.getElementById("res-token-chips");
    chipsEl.innerHTML = "";
    const words = data.explanation_tokens.map((t) => t.word);
    if (words.length === 0 || instantText) {
      expEl.textContent = data.explanation || "";
      data.explanation_tokens.forEach((tok) => {
        const chip = document.createElement("span");
        chip.className = "tok-chip";
        chip.innerHTML = `${tok.word}<span>${(tok.confidence * 100).toFixed(0)}%</span>`;
        chipsEl.appendChild(chip);
      });
    } else {
      expEl.textContent = "";
      let idx = 0;
      state.typeTimer = setInterval(() => {
        if (idx >= words.length) {
          clearInterval(state.typeTimer);
          return;
        }
        const tok = data.explanation_tokens[idx];
        expEl.textContent = (expEl.textContent ? expEl.textContent + " " : "") + tok.word;
        const chip = document.createElement("span");
        chip.className = "tok-chip";
        chip.innerHTML = `${tok.word}<span>${(tok.confidence * 100).toFixed(0)}%</span>`;
        chipsEl.appendChild(chip);
        idx += 1;
      }, 60);
    }
  }

  document.getElementById("toggle-saliency").addEventListener("change", (e) => {
    document.getElementById("res-saliency").classList.toggle("hidden", !e.target.checked);
  });

  // -------------------- View 2: Custom Upload Detection Studio --------------------
  function renderQuickClassPills() {
    const container = document.getElementById("custom-class-pills");
    const curVal = document.getElementById("custom-class-input").value.trim().toLowerCase();
    container.innerHTML = "";
    state.customClasses.forEach((cls) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-cls-pill" + (cls === curVal ? " active" : "");
      btn.textContent = cls.replace(/_/g, " ");
      btn.addEventListener("click", () => {
        document.getElementById("custom-class-input").value = cls;
        renderQuickClassPills();
        autoDescribeAnnotator();
      });
      container.appendChild(btn);
    });
  }

  async function loadImageIntoAnnotator(dataUrl, presetClass = "") {
    state.annotatorImageData = dataUrl;
    document.getElementById("annotator-img").src = dataUrl;
    if (presetClass) {
      document.getElementById("custom-class-input").value = presetClass;
      renderQuickClassPills();
    }
    await autoFitAnnotatorBox();
  }

  async function autoFitAnnotatorBox() {
    if (!state.annotatorImageData) return;
    const clsName = document.getElementById("custom-class-input").value.trim();
    try {
      const res = await fetch("/api/auto-box", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_base64: state.annotatorImageData, class_name: clsName }),
      });
      if (!res.ok) return;
      const data = await res.json();
      const [cx, cy, w, h] = data.attrs.bbox;
      setAnnotatorInputs(cx, cy, w, h);
      if (!clsName && data.detected_hint) {
        document.getElementById("custom-class-input").placeholder = `Suggested: ${data.detected_hint}`;
      }
      document.getElementById("custom-caption-input").value = data.suggested_caption;
    } catch (_) {}
  }

  async function autoDescribeAnnotator() {
    if (!state.annotatorImageData) return;
    const clsName = document.getElementById("custom-class-input").value.trim() || "object";
    const res = await fetch("/api/auto-box", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64: state.annotatorImageData, class_name: clsName }),
    });
    if (res.ok) {
      const data = await res.json();
      document.getElementById("custom-caption-input").value = data.suggested_caption;
    }
  }

  function setAnnotatorInputs(cx, cy, w, h) {
    document.getElementById("custom-cx").value = cx.toFixed(2);
    document.getElementById("custom-cy").value = cy.toFixed(2);
    document.getElementById("custom-w").value = w.toFixed(2);
    document.getElementById("custom-h").value = h.toFixed(2);
    setSvgBox(document.getElementById("annotator-rect"), [cx, cy, w, h]);
  }

  ["custom-cx", "custom-cy", "custom-w", "custom-h"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => {
      setSvgBox(document.getElementById("annotator-rect"), [
        Number(document.getElementById("custom-cx").value),
        Number(document.getElementById("custom-cy").value),
        Number(document.getElementById("custom-w").value),
        Number(document.getElementById("custom-h").value),
      ]);
    });
  });

  const annWrap = document.getElementById("annotator-wrap");

  function relCoords(ev) {
    const rect = annWrap.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width)),
      y: Math.max(0, Math.min(1, (ev.clientY - rect.top) / rect.height)),
    };
  }

  annWrap.addEventListener("pointerdown", (e) => {
    state.isBoxing = true;
    state.boxStart = relCoords(e);
    annWrap.setPointerCapture(e.pointerId);
  });
  annWrap.addEventListener("pointermove", (e) => {
    if (!state.isBoxing || !state.boxStart) return;
    const cur = relCoords(e);
    const x1 = Math.min(state.boxStart.x, cur.x);
    const y1 = Math.min(state.boxStart.y, cur.y);
    const x2 = Math.max(state.boxStart.x, cur.x);
    const y2 = Math.max(state.boxStart.y, cur.y);
    setAnnotatorInputs(
      Math.min(0.95, Math.max(0.05, (x1 + x2) * 0.5)),
      Math.min(0.95, Math.max(0.05, (y1 + y2) * 0.5)),
      Math.max(0.08, x2 - x1),
      Math.max(0.08, y2 - y1)
    );
  });
  annWrap.addEventListener("pointerup", () => {
    state.isBoxing = false;
    state.boxStart = null;
  });

  document.getElementById("auto-fit-box-btn").addEventListener("click", autoFitAnnotatorBox);
  document.getElementById("suggest-caption-btn").addEventListener("click", autoDescribeAnnotator);
  document.getElementById("use-detect-img-btn").addEventListener("click", () => {
    if (state.activeImageData) loadImageIntoAnnotator(state.activeImageData);
  });

  document.getElementById("custom-files-input").addEventListener("change", (e) => {
    const files = Array.from(e.target.files || []);
    if (files.length === 0) return;
    state.pendingFiles = files.slice(1);
    const reader = new FileReader();
    reader.onload = (ev) => {
      loadImageIntoAnnotator(ev.target.result);
      if (state.pendingFiles.length > 0) {
        document.getElementById("custom-add-feedback").textContent =
          `${state.pendingFiles.length} more photo(s) queued — click "+ Add to Custom Dataset" to step through them.`;
      }
    };
    reader.readAsDataURL(files[0]);
  });

  document.getElementById("add-custom-sample-btn").addEventListener("click", async () => {
    if (!state.annotatorImageData) {
      alert("Upload or pick an image first.");
      return;
    }
    const clsName = document.getElementById("custom-class-input").value.trim();
    if (!clsName) {
      alert("Please enter a custom class name (for example: white_bird, mug, watch).");
      return;
    }

    const payload = {
      image_base64: state.annotatorImageData,
      class_name: clsName,
      bbox: [
        Number(document.getElementById("custom-cx").value),
        Number(document.getElementById("custom-cy").value),
        Number(document.getElementById("custom-w").value),
        Number(document.getElementById("custom-h").value),
      ],
      caption: document.getElementById("custom-caption-input").value.trim(),
    };

    const res = await fetch("/api/dataset/add", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      alert(data.detail || "Could not add custom sample");
      return;
    }

    document.getElementById("custom-add-feedback").textContent =
      `Added '${data.sample.class_name}' (${data.sample.view_count} crops extracted, ${data.custom_count} total photos). ` +
      `${state.pendingFiles.length > 0 ? `Loading next (${state.pendingFiles.length} left)...` : "Click 'Train Custom Detector' when ready!"}`;

    await loadSystemState();

    if (state.pendingFiles.length > 0) {
      const nextFile = state.pendingFiles.shift();
      const reader = new FileReader();
      reader.onload = (ev) => loadImageIntoAnnotator(ev.target.result, clsName);
      reader.readAsDataURL(nextFile);
    }
  });

  function renderCustomQueue(customSamples) {
    const grid = document.getElementById("custom-queue-grid");
    if (!customSamples || customSamples.length === 0) {
      grid.innerHTML = `<div class="muted small center-cell">No custom images added yet. Upload photos on the left to build your detector.</div>`;
      return;
    }
    grid.innerHTML = "";
    customSamples.forEach((s) => {
      const [cx, cy, w, h] = s.bbox;
      const x1 = Math.max(0, (cx - w * 0.5) * 100);
      const y1 = Math.max(0, (cy - h * 0.5) * 100);
      const card = document.createElement("div");
      card.className = "custom-item-card";
      card.innerHTML = `
        <div class="custom-item-thumb">
          <img src="${s.image_data}" alt="${s.class_name}" />
          <svg viewBox="0 0 100 100" preserveAspectRatio="none">
            <rect class="bbox-pred" x="${x1.toFixed(1)}" y="${y1.toFixed(1)}" width="${(w * 100).toFixed(1)}" height="${(h * 100).toFixed(1)}" />
          </svg>
          <span class="custom-views-badge">${s.view_count || 5}×</span>
          <button class="custom-item-del" title="Remove">×</button>
        </div>
        <div class="custom-item-label" title="${s.caption}">${s.class_name.replace(/_/g, " ")}</div>
      `;
      card.querySelector(".custom-item-del").addEventListener("click", async () => {
        await fetch(`/api/dataset/custom/${s.id}`, { method: "DELETE" });
        await loadSystemState();
      });
      grid.appendChild(card);
    });
  }

  document.getElementById("train-custom-btn").addEventListener("click", async () => {
    const btn = document.getElementById("train-custom-btn");
    btn.disabled = true;
    btn.textContent = "Training Pure-Math Head...";
    state.customTrainHistory = [];
    document.getElementById("custom-train-progress").classList.remove("hidden");

    try {
      const res = await fetch("/api/train/custom", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          epochs: Number(document.getElementById("custom-epochs").value),
          batch_size: 16,
          base_lr: Number(document.getElementById("custom-lr").value),
          optimizer: document.getElementById("custom-opt-select").value,
          anneal_schedule: "cosine",
          reset_weights: true,
        }),
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Could not start custom training");
      }

      if (state.eventSource) state.eventSource.close();
      const es = new EventSource("/api/train/stream");
      state.eventSource = es;

      es.onmessage = async (ev) => {
        const msg = JSON.parse(ev.data);
        if (msg.type === "epoch") {
          const r = msg.data;
          state.customTrainHistory.push(r.train_loss);
          document.getElementById("custom-train-status").textContent = `Epoch ${r.epoch}/${r.total_epochs}`;
          document.getElementById("custom-train-metrics").textContent =
            `Loss: ${r.train_loss.toFixed(3)} · Acc: ${(r.train_acc * 100).toFixed(0)}% · IoU: ${(r.train_iou * 100).toFixed(0)}%`;
          renderSimpleSvgLine("custom-loss-chart", state.customTrainHistory, "#34d399", 360, 100);
        } else if (msg.type === "done" || msg.type === "error") {
          es.close();
          state.eventSource = null;
          btn.disabled = false;
          btn.textContent = "Train Custom Detector";
          await loadSystemState();
          if (msg.type === "error") {
            alert(msg.data.message);
          } else {
            document.getElementById("custom-train-status").textContent =
              "Custom Pure-Math Detector Trained & Auto-Saved!";
            state.detectMode = "custom";
            document.querySelectorAll(".mode-opt").forEach((b) =>
              b.classList.toggle("active", b.dataset.detectMode === "custom")
            );
          }
        }
      };
    } catch (err) {
      alert(err.message);
      btn.disabled = false;
      btn.textContent = "Train Custom Detector";
    }
  });

  // -------------------- View 3: Glass-Box Math Inspection --------------------
  function renderMathInspection(data) {
    document.getElementById("inspect-empty").classList.add("hidden");
    document.getElementById("inspect-content").classList.remove("hidden");

    const { stage1, stage2, layer_diagnostics } = data.math_inspection;

    document.getElementById("rgb-channels-grid").innerHTML = stage1.rgb_channels
      .map(
        (c) => `
      <div class="rgb-tile">
        <strong>${c.name} Channel (224×224)</strong>
        <img src="${c.img}" alt="${c.name} channel" />
        <div class="muted small">Mean: ${c.mean.toFixed(3)}</div>
      </div>`
      )
      .join("");

    document.getElementById("conv1-grid").innerHTML = stage2.conv1
      .map(
        (f) => `
      <div class="filter-card">
        <strong>Patch Filter #${f.filter}</strong>
        <div class="muted small">32×32 Kernel → 7×7 Map</div>
        <div class="filter-imgs">
          <div><img src="${f.kernel_img}" alt="Kernel" /><div class="muted small">32×32 Patch</div></div>
          <div><img src="${f.map_img}" alt="Conv Map" /><div class="muted small">7×7 Map</div></div>
        </div>
        <div class="muted small">Mean: ${f.mean_act} · Max: ${f.max_act}</div>
      </div>`
      )
      .join("");

    document.getElementById("stages-grid").innerHTML = (stage2.stages || [])
      .map(
        (st) => `
      <div class="stage-subbox">
        <h4>${st.stage} (${st.shape})</h4>
        <div class="mini-map-grid">
          ${st.maps
            .map(
              (m) => `
            <div class="mini-map-card">
              <img src="${m.map_img}" alt="${st.stage} F${m.filter}" />
              <div class="muted small">Ch ${m.filter}</div>
            </div>`
            )
            .join("")}
        </div>
      </div>`
      )
      .join("");

    const fp = stage2.visual_fingerprint;
    const maxAbs = Math.max(0.25, ...fp.map((v) => Math.abs(v)));
    document.getElementById("fp-active-badge").textContent = `${stage2.fingerprint_active} / ${fp.length} positive`;
    document.getElementById("fp-spectrum").innerHTML = fp
      .map((v) => {
        const pct = Math.max(3, Math.round((Math.abs(v) / maxAbs) * 100));
        return `<div class="fp-bar ${v <= 0 ? "neg" : ""}" style="height:${pct}%" title="dim: ${v}"></div>`;
      })
      .join("");

    document.getElementById("insp-std-img").src = data.standardized_preview;
    document.getElementById("insp-sal-img").src = data.saliency_img;

    document.getElementById("rnn-trace-body").innerHTML = data.explanation_tokens
      .map(
        (t) => `
      <tr>
        <td>${t.step}</td>
        <td><code>${t.input_word}</code></td>
        <td><strong>${t.word}</strong></td>
        <td>${(t.confidence * 100).toFixed(1)}%</td>
        <td class="muted">${t.top_candidates.map((c) => `${c.word} (${(c.prob * 100).toFixed(0)}%)`).join(", ")}</td>
      </tr>`
      )
      .join("");

    renderLayerDiagnostics(layer_diagnostics);
  }

  function renderLayerDiagnostics(diagnostics) {
    const tbody = document.getElementById("layer-stats-body");
    if (!diagnostics) return;
    const rows = [];
    diagnostics.forEach((layer) => {
      layer.params.forEach((p) => {
        rows.push(`
          <tr>
            <td><strong>${layer.layer}</strong></td>
            <td><code>${p.name}</code></td>
            <td><code>[${p.shape.join("×")}]</code></td>
            <td>${p.count.toLocaleString()}</td>
            <td>${p.mean.toFixed(4)}</td>
            <td>${p.std.toFixed(4)}</td>
            <td>${p.min.toFixed(3)} / ${p.max.toFixed(3)}</td>
          </tr>
        `);
      });
    });
    tbody.innerHTML = rows.join("");
  }

  // -------------------- View 4: Stage 5 Calculus Verification --------------------
  document.getElementById("run-grad-check-btn").addEventListener("click", async (e) => {
    const btn = e.target;
    btn.disabled = true;
    btn.textContent = "Verifying Calculus...";
    try {
      const res = await fetch("/api/verify/grad-check", { method: "POST" });
      const data = await res.json();
      const summary = document.getElementById("grad-check-summary");
      summary.classList.remove("hidden");
      summary.textContent = data.all_passed
        ? `ALL ${data.checks.length} LAYER GRADIENTS VERIFIED (max rel error: ${data.max_rel_error.toExponential(2)})`
        : `Gradient mismatch detected (max rel error: ${data.max_rel_error.toExponential(2)})`;

      document.getElementById("grad-check-body").innerHTML = data.checks
        .map(
          (c) => `
        <tr>
          <td><code>${c.layer}.${c.param}[${c.index.join(",")}]</code></td>
          <td>${c.analytical.toExponential(4)}</td>
          <td>${c.numerical.toExponential(4)}</td>
          <td>${c.rel_error.toExponential(2)}</td>
          <td class="${c.passed ? "pass-pill" : "fail-pill"}">${c.passed ? "PASS" : "FAIL"}</td>
        </tr>`
        )
        .join("");
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Gradient Check";
    }
  });

  document.getElementById("run-overfit-btn").addEventListener("click", async (e) => {
    const btn = e.target;
    btn.disabled = true;
    btn.textContent = "Memorizing...";
    try {
      const res = await fetch("/api/verify/overfit-single", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ steps: 100, lr: 0.005, optimizer: "adam" }),
      });
      const data = await res.json();
      document.getElementById("overfit-result").classList.remove("hidden");
      document.getElementById("overfit-img").src = data.sample.image_data;
      document.getElementById("overfit-loss-span").textContent = `${data.initial_loss.toFixed(2)} → ${data.final_loss.toFixed(4)}`;
      document.getElementById("overfit-iou-span").textContent = `${(data.final_iou * 100).toFixed(1)}%`;
      document.getElementById("overfit-cls-span").textContent = `${data.predicted_class} (${data.class_match ? "EXACT" : "MISS"})`;
      document.getElementById("overfit-gt-cap").textContent = data.sample.caption;
      document.getElementById("overfit-pred-cap").textContent = data.predicted_caption;

      renderSimpleSvgLine("overfit-chart", data.history.map((h) => h.total_loss), "#38bdf8", 360, 110);
    } finally {
      btn.disabled = false;
      btn.textContent = "Memorize 1 Photo";
    }
  });

  function renderSimpleSvgLine(svgId, values, color, width, height) {
    const svg = document.getElementById(svgId);
    if (!values || values.length < 2) {
      svg.innerHTML = "";
      return;
    }
    const pad = 12;
    const vmax = Math.max(0.1, ...values);
    const pts = values
      .map((v, i) => {
        const x = pad + (i / (values.length - 1)) * (width - 2 * pad);
        const y = height - pad - (v / vmax) * (height - 2 * pad);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");
    svg.innerHTML = `<polyline fill="none" stroke="${color}" stroke-width="2.5" stroke-linejoin="round" points="${pts}" />`;
  }

  // Boot
  (async () => {
    await loadSystemState();
    await loadSamples();
  })();
})();
