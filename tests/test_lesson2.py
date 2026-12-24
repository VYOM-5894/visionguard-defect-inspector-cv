"""Unit tests for Project 2 Lesson 2: fine-tuning, Grad-CAM, and FAISS similarity."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cv_classifier.dataset import (
    DEFECT_CLASSES,
    SurfaceDefectDataset,
    build_transforms,
    create_synthetic_dataset,
)
from cv_classifier.gradcam import GradCAMGenerator, image_to_base64_png, overlay_heatmap
from cv_classifier.lesson2_finetune import train_one_epoch
from cv_classifier.model import VisionGuardNet
from cv_classifier.similarity import VisualSimilarityIndex


def test_unfreeze_top_blocks_and_training_step() -> None:
    net = VisionGuardNet(num_classes=len(DEFECT_CLASSES), pretrained=False, freeze_backbone=True)
    net.unfreeze_top_blocks(n_blocks=3)

    # Early stem block stays frozen; final block becomes trainable
    assert all(not p.requires_grad for p in net.features[0].parameters())
    assert any(p.requires_grad for p in net.features[-1].parameters())

    samples = create_synthetic_dataset(n_per_class=4, image_size=128, seed=42)
    ds = SurfaceDefectDataset(samples, transform=build_transforms(image_size=128, train=False))
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3)
    loss = train_one_epoch(net, loader, criterion, optimizer)
    assert loss > 0.0


def test_gradcam_heatmap_and_overlay() -> None:
    samples = create_synthetic_dataset(n_per_class=2, image_size=128, seed=7)
    img = samples[1].image
    tensor = build_transforms(image_size=128, train=False)(img).unsqueeze(0)

    net = VisionGuardNet(num_classes=len(DEFECT_CLASSES), pretrained=False, freeze_backbone=True)
    cam = GradCAMGenerator(net)
    try:
        heatmap, pred_idx, pred_prob = cam.compute_heatmap(tensor)
    finally:
        cam.close()

    assert heatmap.shape == (128, 128)
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0
    assert 0 <= pred_idx < len(DEFECT_CLASSES)
    assert 0.0 <= pred_prob <= 1.0

    blended = overlay_heatmap(img, heatmap)
    assert blended.size == (128, 128)
    assert image_to_base64_png(blended).startswith("data:image/png;base64,")


def test_faiss_visual_similarity_search() -> None:
    rng = np.random.default_rng(42)
    embeddings = rng.normal(size=(10, 576)).astype(np.float32)
    labels = [DEFECT_CLASSES[i % len(DEFECT_CLASSES)] for i in range(10)]

    index = VisualSimilarityIndex(dim=576)
    index.add_batch(embeddings, labels)

    # Querying with item 3's exact vector should return ref_id=3 first with similarity ~1.0
    matches = index.search(embeddings[3], top_k=3)
    assert len(matches) == 3
    assert matches[0].ref_id == 3
    assert matches[0].similarity > 0.99
    assert matches[0].similarity >= matches[1].similarity >= matches[2].similarity
