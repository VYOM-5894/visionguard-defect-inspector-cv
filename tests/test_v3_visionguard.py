"""Tests for VisionGuard v3.0 batch inspection and QA confidence gating."""

import io
from pathlib import Path

from fastapi.testclient import TestClient

from cv_classifier.api import create_app
from cv_classifier.config import CVConfig
from cv_classifier.dataset import generate_surface_patch
from cv_classifier.train import train_and_export


def test_v3_batch_inspect_and_confidence_gate(tmp_path: Path) -> None:
    cfg = CVConfig(
        seed=42, n_per_class=8, image_size=128, batch_size=8,
        stage1_epochs=1, stage2_epochs=1, unfreeze_blocks=1, artifact_dir=tmp_path,
    )
    train_and_export(cfg, pretrained=False)
    client = TestClient(create_app(artifact_dir=tmp_path))

    assert "3.0" in client.get("/").text
    assert client.get("/health").json()["version"] == "3.0.0"

    files = []
    for cls in ("clean", "crack"):
        buf = io.BytesIO()
        generate_surface_patch(cls, image_size=128).save(buf, format="PNG")
        files.append(("files", (f"{cls}.png", buf.getvalue(), "image/png")))

    batch = client.post("/batch-inspect?min_confidence=0.99", files=files)
    assert batch.status_code == 200
    body = batch.json()
    assert body["summary"]["total"] == 2
    assert len(body["rows"]) == 2
    assert body["rows"][0]["qa_status"] in {"PASS", "DEFECT_REJECT", "UNCERTAIN_REVIEW"}
