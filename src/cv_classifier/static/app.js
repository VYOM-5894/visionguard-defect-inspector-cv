const VIEW_META = {
  inspect: ["Surface Inspection", "Upload images or test samples with QA confidence gating, Grad-CAM & FAISS"],
  benchmark: ["Batch QA & ONNX", "Run multi-image batch inspections and inspect ONNX CPU speedups"],
  model: ["Model Card", "MobileNetV3-Small architecture, validation/test accuracy, and edge specs"],
  glossary: ["Glossary", "Plain-English reference for Computer Vision and ONNX terms"],
};

let lastSample = "pit";

function switchTab(target) {
  const meta = VIEW_META[target];
  if (!meta) return;
  document.getElementById("view-title").textContent = meta[0];
  document.getElementById("view-subtitle").textContent = meta[1];
  document.querySelectorAll(".nav-tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === target));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));
}

function getGate() { return Number(document.getElementById("gate-slider").value); }

function renderInspection(data) {
  document.getElementById("orig-img").src = data.original_image;
  document.getElementById("cam-img").src = data.gradcam_overlay;
  document.getElementById("conf-val").textContent = `${(data.confidence * 100).toFixed(1)}%`;
  document.getElementById("qa-val").textContent = data.qa_status;
  document.getElementById("engine-pill").textContent = `Engine: ${data.engine} · ${data.latency_ms}ms`;

  const badge = document.getElementById("pred-badge");
  badge.textContent = data.predicted_class;
  badge.className = `decision-badge ${data.predicted_class === "clean" ? "clean" : "defect"}`;

  document.getElementById("probs-list").innerHTML = Object.entries(data.probabilities)
    .map(([cls, prob]) => `
      <li class="reason-item">
        <div class="reason-top"><span>${cls}</span><span>${(prob * 100).toFixed(1)}%</span></div>
        <div class="reason-bar-bg"><div class="reason-bar-fill" style="width:${Math.max(prob * 100, 2).toFixed(1)}%"></div></div>
      </li>`).join("");

  document.getElementById("sim-list").innerHTML = (data.similar_inspections || [])
    .map((m) => `<div class="kv-row"><span>Ref #${m.ref_id} (${m.class_name})</span><strong>${(m.similarity * 100).toFixed(1)}% sim</strong></div>`).join("");
}

async function inspectSample(name) {
  lastSample = name;
  document.querySelectorAll(".preset-btn[data-sample]").forEach((b) => b.classList.toggle("active", b.dataset.sample === name));
  const res = await fetch(`/inspect-sample/${name}?min_confidence=${getGate().toFixed(2)}`, { method: "POST" });
  if (res.ok) renderInspection(await res.json());
}

async function inspectFile(file) {
  const errEl = document.getElementById("inspect-error");
  errEl.hidden = true;
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch(`/inspect?min_confidence=${getGate().toFixed(2)}`, { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) { errEl.textContent = data.detail || "Inspection failed"; errEl.hidden = false; return; }
  renderInspection(data);
}

async function runBatchFiles(fileList) {
  const fd = new FormData();
  for (const f of fileList) fd.append("files", f);
  const res = await fetch(`/batch-inspect?min_confidence=${getGate().toFixed(2)}`, { method: "POST", body: fd });
  if (res.ok) document.getElementById("batch-pre").textContent = JSON.stringify(await res.json(), null, 2);
}

async function loadMeta() {
  try {
    const res = await fetch("/model-info");
    if (!res.ok) throw new Error();
    const m = await res.json();
    document.getElementById("health-pill").classList.add("online");
    document.getElementById("health-text").textContent = `v3.0 · Acc ${(m.test_accuracy * 100).toFixed(1)}%`;

    const ob = m.onnx_benchmark || {};
    document.getElementById("b-pt-ms").textContent = ob.pytorch_fp32_ms ?? "—";
    document.getElementById("b-fp32-ms").textContent = ob.onnx_fp32_ms ?? "—";
    document.getElementById("b-int8-ms").textContent = ob.onnx_int8_ms ?? "—";
    document.getElementById("b-size").textContent = ob.int8_size_kb ?? "—";
    document.getElementById("cm-pre").textContent = (m.confusion_matrix || []).map((r) => JSON.stringify(r)).join("\n");
    document.getElementById("onnx-kv").innerHTML = [
      ["FP32 Max Abs Diff", ob.fp32_max_abs_diff],
      ["INT8 Top-1 Parity", ob.int8_top1_parity],
      ["FP32 Size (KB)", ob.fp32_size_kb],
      ["INT8 Size (KB)", ob.int8_size_kb],
    ].map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v ?? "—"}</strong></div>`).join("");

    document.getElementById("mc-kv").innerHTML = [
      ["Validation Accuracy", `${(m.val_accuracy * 100).toFixed(2)}%`],
      ["Untouched Test Accuracy", `${(m.test_accuracy * 100).toFixed(2)}%`],
      ["Image Resolution", `${m.image_size}×${m.image_size}`],
      ["FAISS Index Vectors", m.index_size],
    ].map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`).join("");
  } catch { document.getElementById("health-text").textContent = "Offline"; }
}

document.querySelectorAll(".nav-tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
document.addEventListener("keydown", (e) => {
  const map = { 1: "inspect", 2: "benchmark", 3: "model", 4: "glossary" };
  if (map[e.key]) switchTab(map[e.key]);
});
document.querySelectorAll(".preset-btn[data-sample]").forEach((b) => b.addEventListener("click", () => inspectSample(b.dataset.sample)));
document.getElementById("gate-slider").addEventListener("input", () => {
  document.getElementById("gate-readout").textContent = `${Math.round(getGate() * 100)}%`;
});
document.getElementById("gate-slider").addEventListener("change", () => inspectSample(lastSample));
document.getElementById("file-input").addEventListener("change", (e) => { if (e.target.files?.[0]) inspectFile(e.target.files[0]); });
document.getElementById("batch-files").addEventListener("change", (e) => { if (e.target.files?.length) runBatchFiles(e.target.files); });
document.getElementById("batch-sample-btn").addEventListener("click", async () => {
  const classes = ["clean", "scratch", "crack", "pit"];
  const files = await Promise.all(classes.map(async (c) => {
    const r = await fetch(`/samples/${c}`);
    return new File([await r.blob()], `${c}.png`, { type: "image/png" });
  }));
  runBatchFiles(files);
});
const dz = document.getElementById("dropzone");
dz.addEventListener("dragover", (e) => e.preventDefault());
dz.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer?.files?.[0]) inspectFile(e.dataTransfer.files[0]); });

loadMeta();
inspectSample("pit");
