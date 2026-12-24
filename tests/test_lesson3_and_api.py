"""End-to-end tests for Project 2 Lesson 3: training, ONNX INT8 export, and FastAPI UI."""

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from cv_classifier.api import create_app
from cv_classifier.config import CVConfig
from cv_classifier.dataset import DEFECT_CLASSES, generate_surface_patch
from cv_classifier.export_onnx import export_and_benchmark
from cv_classifier.train import train_and_export


def test_train_export_onnx_and_api_end_to_end(tmp_path: Path) -> None:
    cfg = CVConfig(
        seed=42,
        n_per_class=10,
        image_size=128,
        batch_size=8,
        stage1_epochs=1,
        stage2_epochs=1,
        unfreeze_blocks=1,
        artifact_dir=tmp_path,
    )
    meta = train_and_export(cfg, pretrained=False)
    assert (tmp_path / "visionguard.pt").exists()
    assert meta["index_size"] > 0

    bench = export_and_benchmark(tmp_path)
    assert (tmp_path / "visionguard.onnx").exists()
    assert (tmp_path / "visionguard_int8.onnx").exists()
    assert bench["fp32_max_abs_diff"] < 1e-3

    client = TestClient(create_app(artifact_dir=tmp_path))
    assert client.get("/").status_code == 200
    assert client.get("/ready").json()["ready"] is True
    assert client.get("/model-info").status_code == 200

    img = generate_surface_patch("crack", image_size=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    resp = client.post("/inspect", files={"file": ("crack.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_class"] in DEFECT_CLASSES
    assert body["gradcam_overlay"].startswith("data:image/png;base64,")
    assert len(body["similar_inspections"]) == 3

    sample_resp = client.post("/inspect-sample/pit")
    assert sample_resp.status_code == 200
    assert isinstance(Image.new("RGB", (8, 8)), Image.Image)
