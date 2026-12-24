"""VisionGuard v3.0 FastAPI service: ONNX Runtime, Grad-CAM, FAISS & Batch QA."""

import io
import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import onnxruntime as ort
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from cv_classifier.dataset import DEFECT_CLASSES, build_transforms
from cv_classifier.gradcam import GradCAMGenerator, image_to_base64_png, overlay_heatmap
from cv_classifier.model import VisionGuardNet
from cv_classifier.similarity import VisualSimilarityIndex

DEFAULT_ARTIFACT_DIR = Path(os.getenv("VISIONGUARD_ARTIFACT_DIR", "artifacts"))
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _qa_status(pred_class: str, confidence: float, min_conf: float) -> str:
    if confidence < min_conf:
        return "UNCERTAIN_REVIEW"
    return "PASS" if pred_class == "clean" else "DEFECT_REJECT"


def create_app(artifact_dir: Path | None = None) -> FastAPI:
    """Create VisionGuard v3.0 FastAPI app loading artifacts from `artifact_dir`."""
    art_dir = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
    app = FastAPI(title="VisionGuard Defect Inspector", version="3.0.0")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    stats = {"requests": 0, "total_ms": 0.0}

    @app.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @lru_cache(maxsize=1)
    def get_state() -> dict[str, Any]:
        ckpt_path = art_dir / "visionguard.pt"
        if not ckpt_path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Artifacts missing in '{art_dir}'. Run cv_classifier.train first.",
            )
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        classes = list(ckpt.get("classes", DEFECT_CLASSES))
        image_size = int(ckpt["image_size"])

        net = VisionGuardNet(num_classes=len(classes), pretrained=False, freeze_backbone=False)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()

        onnx_path = art_dir / "visionguard_int8.onnx"
        if not onnx_path.exists():
            onnx_path = art_dir / "visionguard.onnx"
        ort_session = (
            ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            if onnx_path.exists()
            else None
        )

        sim_index = VisualSimilarityIndex(dim=net.embedding_dim)
        idx_path = art_dir / "defect_index.faiss"
        meta_idx_path = art_dir / "index_meta.json"
        if idx_path.exists() and meta_idx_path.exists():
            sim_index.index = faiss.read_index(str(idx_path))
            sim_index.metadata = json.loads(meta_idx_path.read_text(encoding="utf-8"))

        meta_path = art_dir / "metadata.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        return {
            "net": net,
            "ort_session": ort_session,
            "classes": classes,
            "image_size": image_size,
            "transform": build_transforms(image_size=image_size, train=False),
            "sim_index": sim_index,
            "metadata": metadata,
        }

    def _inspect_pil_image(img: Image.Image, min_conf: float = 0.70) -> dict[str, Any]:
        t0 = time.perf_counter()
        state = get_state()
        rgb = img.convert("RGB")
        tensor = state["transform"](rgb).unsqueeze(0)

        if state["ort_session"] is not None:
            logits = state["ort_session"].run(None, {"image": tensor.numpy()})[0]
            engine = "onnxruntime"
        else:
            with torch.no_grad():
                logits = state["net"](tensor).numpy()
            engine = "pytorch"

        probs = _softmax(logits)[0]
        pred_idx = int(np.argmax(probs))
        pred_class = state["classes"][pred_idx]
        conf = round(float(probs[pred_idx]), 4)

        cam = GradCAMGenerator(state["net"])
        try:
            heatmap, _, _ = cam.compute_heatmap(tensor, target_class=pred_idx)
        finally:
            cam.close()

        resized_orig = rgb.resize((state["image_size"], state["image_size"]))
        overlay = overlay_heatmap(resized_orig, heatmap)

        with torch.no_grad():
            emb = state["net"].extract_embeddings(tensor).cpu().numpy()[0]
        similar = [
            {"ref_id": m.ref_id, "class_name": m.class_name, "similarity": m.similarity}
            for m in state["sim_index"].search(emb, top_k=3)
        ]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        stats["requests"] += 1
        stats["total_ms"] += latency_ms
        return {
            "predicted_class": pred_class,
            "confidence": conf,
            "qa_status": _qa_status(pred_class, conf, min_conf),
            "min_confidence_gate": min_conf,
            "probabilities": {
                c: round(float(p), 4) for c, p in zip(state["classes"], probs, strict=True)
            },
            "engine": engine,
            "latency_ms": latency_ms,
            "original_image": image_to_base64_png(resized_orig),
            "gradcam_overlay": image_to_base64_png(overlay),
            "similar_inspections": similar,
        }

    @app.get("/health")
    def health() -> dict[str, Any]:
        state = get_state()
        return {"status": "ok", "version": "3.0.0", "classes": state["classes"]}

    @app.get("/ready")
    def ready() -> dict[str, Any]:
        state = get_state()
        dummy = np.zeros((1, 3, state["image_size"], state["image_size"]), dtype=np.float32)
        if state["ort_session"] is not None:
            _ = state["ort_session"].run(None, {"image": dummy})
        return {"ready": True, "engine": "onnx" if state["ort_session"] else "pytorch"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        avg_ms = round(stats["total_ms"] / stats["requests"], 2) if stats["requests"] else 0.0
        return (
            f"visionguard_requests_total {stats['requests']}\n"
            f"visionguard_avg_latency_ms {avg_ms}\n"
        )

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        return {"api_version": "3.0.0", **get_state()["metadata"]}

    @app.get("/samples/{class_name}")
    def get_sample(class_name: str) -> FileResponse:
        sample_path = art_dir / "samples" / f"{class_name}.png"
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="Sample not found")
        return FileResponse(sample_path)

    @app.post("/inspect")
    async def inspect_image(
        file: UploadFile = File(...),
        min_confidence: float = Query(default=0.70, ge=0.30, le=0.99),
    ) -> dict[str, Any]:
        raw = await file.read()
        try:
            img = Image.open(io.BytesIO(raw))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc
        return _inspect_pil_image(img, min_conf=min_confidence)

    @app.post("/inspect-sample/{class_name}")
    def inspect_sample(
        class_name: str,
        min_confidence: float = Query(default=0.70, ge=0.30, le=0.99),
    ) -> dict[str, Any]:
        sample_path = art_dir / "samples" / f"{class_name}.png"
        if not sample_path.exists():
            raise HTTPException(status_code=404, detail="Sample not found")
        with Image.open(sample_path) as img:
            return _inspect_pil_image(img, min_conf=min_confidence)

    @app.post("/batch-inspect")
    async def batch_inspect(
        files: list[UploadFile] = File(...),
        min_confidence: float = Query(default=0.70, ge=0.30, le=0.99),
    ) -> dict[str, Any]:
        """Inspect multiple uploaded images and return QA pass/reject summary."""
        rows: list[dict[str, Any]] = []
        counts = {"PASS": 0, "DEFECT_REJECT": 0, "UNCERTAIN_REVIEW": 0}
        for up in files:
            raw = await up.read()
            try:
                img = Image.open(io.BytesIO(raw))
            except Exception as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid image '{up.filename}': {exc}"
                ) from exc
            res = _inspect_pil_image(img, min_conf=min_confidence)
            counts[res["qa_status"]] += 1
            rows.append(
                {
                    "filename": up.filename or "image.png",
                    "predicted_class": res["predicted_class"],
                    "confidence": res["confidence"],
                    "qa_status": res["qa_status"],
                    "latency_ms": res["latency_ms"],
                }
            )
        avg_lat = round(sum(r["latency_ms"] for r in rows) / max(len(rows), 1), 2)
        return {
            "summary": {
                "total": len(rows),
                "counts": counts,
                "avg_latency_ms": avg_lat,
                "min_confidence_gate": min_confidence,
            },
            "rows": rows,
        }

    return app


app = create_app()
