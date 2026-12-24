"""Unit tests for Project 2 Lesson 1: dataset splits, transforms, and MobileNetV3."""

import torch
from torch.utils.data import DataLoader

from cv_classifier.dataset import (
    DEFECT_CLASSES,
    SurfaceDefectDataset,
    build_transforms,
    create_synthetic_dataset,
    split_samples,
)
from cv_classifier.model import VisionGuardNet


def test_dataset_generation_and_stratified_split() -> None:
    samples = create_synthetic_dataset(n_per_class=20, image_size=128, seed=42)
    assert len(samples) == 20 * len(DEFECT_CLASSES)

    train_s, val_s, test_s = split_samples(samples, seed=42)
    assert len(train_s) + len(val_s) + len(test_s) == len(samples)
    assert len({id(s) for s in train_s}.intersection({id(s) for s in val_s})) == 0
    assert len({id(s) for s in train_s}.intersection({id(s) for s in test_s})) == 0


def test_transforms_and_mobilenet_forward_shapes() -> None:
    samples = create_synthetic_dataset(n_per_class=6, image_size=128, seed=42)
    ds = SurfaceDefectDataset(samples, transform=build_transforms(image_size=128, train=True))
    loader = DataLoader(ds, batch_size=8, shuffle=False)

    images, labels = next(iter(loader))
    assert images.shape == (8, 3, 128, 128)
    assert labels.shape == (8,)

    net = VisionGuardNet(num_classes=len(DEFECT_CLASSES), pretrained=False, freeze_backbone=True)
    net.eval()
    with torch.no_grad():
        embeddings = net.extract_embeddings(images)
        logits = net(images)

    assert embeddings.shape == (8, 576)
    assert logits.shape == (8, len(DEFECT_CLASSES))
    # Verify backbone weights are frozen when freeze_backbone=True
    assert all(not p.requires_grad for p in net.features.parameters())
    assert any(p.requires_grad for p in net.classifier.parameters())
