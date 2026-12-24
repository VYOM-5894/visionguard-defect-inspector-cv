# VisionGuard v3.0 — Visual Defect & Similarity Inspector

> **CPU-optimized Computer Vision inspection platform** using MobileNetV3-Small transfer learning, Grad-CAM visual heatmaps, FAISS similarity search, and ONNX Runtime INT8 acceleration.

---

## Why Use VisionGuard? (Benefits & Real-World Use)
- **Fast Automated Quality Control**: Classifies surface inspection images (`clean`, `scratch`, `crack`, `pit`) in milliseconds on an ordinary CPU laptop—no GPU required.
- **Visual Proof With Grad-CAM**: Draws a heatmap overlay showing the *exact pixels* the neural network focused on, helping engineers verify real defects vs. lighting artifacts.
- **Historical Case Matching (FAISS)**: Finds the top-3 visually closest past inspections using 576-dim L2-normalized CNN embeddings.
- **Edge-Ready Speed & Confidence Gating**: Exports PyTorch to ONNX FP32/INT8 (cutting CPU latency and shrinking model size) and flags low-confidence parts for human review (`UNCERTAIN_REVIEW`).

## Tech Stack
`Python 3.12` · `uv` · `PyTorch (CPU)` · `torchvision (MobileNetV3-Small)` · `ONNX` · `ONNX Runtime (INT8)` · `FAISS` · `Grad-CAM` · `FastAPI` · `Docker`

---

## Local PC Startup Guide

### Prerequisites
- Install [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

### 1. Clone & Install CPU Dependencies
```bash
git clone https://github.com/VYOM-5894/visionguard-defect-inspector-cv.git
cd visionguard-defect-inspector-cv
uv sync
```

### 2. Train & Export ONNX Model
*(Generates sample defect images, fine-tunes MobileNetV3-Small in ~20s on CPU, builds the FAISS index, and benchmarks ONNX FP32/INT8.)*
```bash
uv run python -m cv_classifier.train
uv run python -m cv_classifier.export_onnx
```

### 3. Launch the Web App
```bash
uv run uvicorn cv_classifier.api:app --reload
```
Open **`http://127.0.0.1:8000`** in your browser to test the sample patches, upload your own images, adjust the **QA Confidence Gate**, or run a **Batch QA Sweep**.

### 4. Run Lesson Scripts & Tests
```bash
uv run python -m cv_classifier.lesson1_transfer
uv run python -m cv_classifier.lesson2_finetune
uv run ruff check src tests && uv run pytest -v
```

### Docker Option
```bash
docker build -t visionguard-api:v3 .
docker run --rm -p 8000:8000 visionguard-api:v3
```
