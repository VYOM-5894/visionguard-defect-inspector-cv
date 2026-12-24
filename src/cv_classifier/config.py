"""Typed YAML configuration for VisionGuard training and ONNX export."""

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class CVConfig(BaseModel):
    """Validated training and export parameters."""

    seed: int = 42
    n_per_class: int = Field(default=60, ge=8)
    image_size: int = Field(default=128, ge=64)
    batch_size: int = Field(default=24, ge=4)
    stage1_epochs: int = Field(default=4, ge=1)
    stage2_epochs: int = Field(default=4, ge=1)
    unfreeze_blocks: int = Field(default=2, ge=1)
    artifact_dir: Path = Path("artifacts")


def load_config(path: Path | str = Path("configs/train_config.yaml")) -> CVConfig:
    """Load VisionGuard YAML configuration."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return CVConfig.model_validate(raw)
