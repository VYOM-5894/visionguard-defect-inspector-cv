"""Lesson 1: Image tensors, normalization, DataLoaders & frozen transfer learning."""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader

from cv_classifier.dataset import (
    DEFECT_CLASSES,
    SurfaceDefectDataset,
    build_transforms,
    create_synthetic_dataset,
    split_samples,
)
from cv_classifier.model import VisionGuardNet


def extract_dataset_embeddings(
    net: VisionGuardNet,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frozen MobileNetV3 embeddings and integer labels on CPU."""
    net.eval()
    all_embeds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    with torch.no_grad():
        for images, labels in loader:
            embeds = net.extract_embeddings(images).cpu().numpy()
            all_embeds.append(embeds)
            all_labels.append(labels.numpy())
    return np.vstack(all_embeds), np.concatenate(all_labels)


def extract_raw_pixel_features(
    samples: list, thumb_size: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample raw RGB images into flat pixel vectors for a naive baseline."""
    rows: list[np.ndarray] = []
    labels: list[int] = []
    for item in samples:
        small = item.image.resize((thumb_size, thumb_size))
        rows.append(np.asarray(small, dtype=np.float32).reshape(-1) / 255.0)
        labels.append(item.label)
    return np.vstack(rows), np.asarray(labels)


def main() -> None:
    """Run Lesson 1: inspect tensor shapes and compare raw pixels vs. transfer learning."""
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    samples = create_synthetic_dataset(n_per_class=60, image_size=128, seed=seed)
    train_s, val_s, test_s = split_samples(samples, seed=seed)

    raw_img = train_s[0].image
    eval_tf = build_transforms(image_size=128, train=False)
    sample_tensor = eval_tf(raw_img)

    print("=== Lesson 1: How Images Become PyTorch Tensors ===")
    print(f"Classes ({len(DEFECT_CLASSES)}): {DEFECT_CLASSES}")
    print(f"Split Sizes -> Train: {len(train_s)} | Val: {len(val_s)} | Test: {len(test_s)}")
    print(f"Raw PIL Image -> size={raw_img.size}, mode={raw_img.mode}")
    print(
        f"Normalized Tensor -> shape={tuple(sample_tensor.shape)} (C, H, W), "
        f"dtype={sample_tensor.dtype}, min={sample_tensor.min():.2f}, max={sample_tensor.max():.2f}"
    )

    # 1. Naive Baseline: raw flattened RGB pixels
    X_train_px, y_train_px = extract_raw_pixel_features(train_s)
    X_val_px, y_val_px = extract_raw_pixel_features(val_s)
    px_clf = LogisticRegression(max_iter=1000, random_state=seed)
    px_clf.fit(X_train_px, y_train_px)
    px_acc = accuracy_score(y_val_px, px_clf.predict(X_val_px))

    # 2. Frozen MobileNetV3-Small Transfer Learning (feature extraction on CPU)
    train_ds = SurfaceDefectDataset(train_s, transform=eval_tf)
    val_ds = SurfaceDefectDataset(val_s, transform=eval_tf)
    train_loader = DataLoader(train_ds, batch_size=24, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=24, shuffle=False)

    net = VisionGuardNet(num_classes=len(DEFECT_CLASSES), pretrained=True, freeze_backbone=True)
    X_train_emb, y_train_emb = extract_dataset_embeddings(net, train_loader)
    X_val_emb, y_val_emb = extract_dataset_embeddings(net, val_loader)

    tl_clf = LogisticRegression(max_iter=1000, random_state=seed)
    tl_clf.fit(X_train_emb, y_train_emb)
    tl_acc = accuracy_score(y_val_emb, tl_clf.predict(X_val_emb))

    print("\n=== Validation Accuracy: Raw Pixels vs. Frozen Transfer Learning ===")
    print(f"Naive 16x16 Raw Pixels + LogisticRegression:         {px_acc:.2%}")
    print(f"Frozen MobileNetV3-Small (576-dim) + Linear Head:    {tl_acc:.2%}")


if __name__ == "__main__":
    main()
