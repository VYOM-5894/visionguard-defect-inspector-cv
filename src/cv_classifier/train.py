"""Production training, test audit, FAISS index build, and checkpoint export."""

import copy
import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from cv_classifier.config import CVConfig, load_config
from cv_classifier.dataset import (
    DEFECT_CLASSES,
    SurfaceDefectDataset,
    build_transforms,
    create_synthetic_dataset,
    split_samples,
)
from cv_classifier.lesson1_transfer import extract_dataset_embeddings
from cv_classifier.lesson2_finetune import evaluate_model, train_one_epoch
from cv_classifier.model import VisionGuardNet
from cv_classifier.similarity import VisualSimilarityIndex


def train_and_export(config: CVConfig, pretrained: bool = True) -> dict[str, Any]:
    """Train two-stage VisionGuard model, audit test split, and save artifacts."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    samples = create_synthetic_dataset(
        n_per_class=config.n_per_class,
        image_size=config.image_size,
        seed=config.seed,
    )
    train_s, val_s, test_s = split_samples(samples, seed=config.seed)

    train_tf = build_transforms(config.image_size, train=True)
    eval_tf = build_transforms(config.image_size, train=False)

    train_loader = DataLoader(
        SurfaceDefectDataset(train_s, train_tf), batch_size=config.batch_size, shuffle=True
    )
    train_eval_loader = DataLoader(
        SurfaceDefectDataset(train_s, eval_tf), batch_size=config.batch_size, shuffle=False
    )
    val_loader = DataLoader(
        SurfaceDefectDataset(val_s, eval_tf), batch_size=config.batch_size, shuffle=False
    )
    test_loader = DataLoader(
        SurfaceDefectDataset(test_s, eval_tf), batch_size=config.batch_size, shuffle=False
    )

    net = VisionGuardNet(
        num_classes=len(DEFECT_CLASSES), pretrained=pretrained, freeze_backbone=True
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    head_opt = torch.optim.AdamW(
        [p for p in net.classifier.parameters() if p.requires_grad], lr=2e-3, weight_decay=1e-4
    )
    for _ in range(config.stage1_epochs):
        train_one_epoch(net, train_loader, criterion, head_opt, keep_bn_eval=True)

    net.unfreeze_top_blocks(n_blocks=config.unfreeze_blocks)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in net.features.parameters() if p.requires_grad], "lr": 1e-4},
            {"params": [p for p in net.classifier.parameters() if p.requires_grad], "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    best_acc = -1.0
    best_state = copy.deepcopy(net.state_dict())
    for _ in range(config.stage2_epochs):
        train_one_epoch(net, train_loader, criterion, opt, keep_bn_eval=True)
        _, val_acc, _, _ = evaluate_model(net, val_loader, criterion)
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_state)
    _, test_acc, y_true, y_pred = evaluate_model(net, test_loader, criterion)
    cm = confusion_matrix(y_true, y_pred).tolist()

    out_dir = Path(config.artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Save 1 representative test sample per class for UI presets
    for cls_name in DEFECT_CLASSES:
        match = next((s for s in test_s if s.class_name == cls_name), test_s[0])
        match.image.save(samples_dir / f"{cls_name}.png")

    ckpt_path = out_dir / "visionguard.pt"
    torch.save(
        {
            "state_dict": net.state_dict(),
            "image_size": config.image_size,
            "classes": DEFECT_CLASSES,
        },
        ckpt_path,
    )

    train_embeds, train_labels = extract_dataset_embeddings(net, train_eval_loader)
    sim_index = VisualSimilarityIndex(dim=net.embedding_dim)
    sim_index.add_batch(train_embeds, [DEFECT_CLASSES[i] for i in train_labels])
    faiss.write_index(sim_index.index, str(out_dir / "defect_index.faiss"))
    (out_dir / "index_meta.json").write_text(
        json.dumps(sim_index.metadata, indent=2), encoding="utf-8"
    )

    metadata: dict[str, Any] = {
        "model_version": "1.0.0",
        "backbone": "mobilenet_v3_small",
        "classes": DEFECT_CLASSES,
        "image_size": config.image_size,
        "val_accuracy": round(best_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "confusion_matrix": cm,
        "index_size": sim_index.index.ntotal,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    cfg = load_config()
    meta = train_and_export(cfg, pretrained=True)
    print("=== VisionGuard Training Complete ===")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
