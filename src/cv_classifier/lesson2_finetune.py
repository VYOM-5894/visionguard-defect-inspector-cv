"""Lesson 2: Top-block fine-tuning, confusion matrix, Grad-CAM & FAISS visual search."""

import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader

from cv_classifier.dataset import (
    DEFECT_CLASSES,
    SurfaceDefectDataset,
    build_transforms,
    create_synthetic_dataset,
    split_samples,
)
from cv_classifier.gradcam import GradCAMGenerator, overlay_heatmap
from cv_classifier.lesson1_transfer import extract_dataset_embeddings
from cv_classifier.model import VisionGuardNet
from cv_classifier.similarity import VisualSimilarityIndex


def freeze_batchnorm_stats(net: VisionGuardNet) -> None:
    """Keep BatchNorm running mean/variance fixed during small-dataset fine-tuning."""
    for module in net.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def train_one_epoch(
    net: VisionGuardNet,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    keep_bn_eval: bool = False,
) -> float:
    """Run one CPU training epoch over `loader` and return mean cross-entropy loss."""
    net.train()
    if keep_bn_eval:
        freeze_batchnorm_stats(net)
    running_loss = 0.0
    total = 0
    for images, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = net(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += float(loss.item()) * images.size(0)
        total += images.size(0)
    return running_loss / max(total, 1)


def evaluate_model(
    net: VisionGuardNet,
    loader: DataLoader,
    criterion: nn.Module,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate validation loss, accuracy, true labels, and predicted labels."""
    net.eval()
    total_loss = 0.0
    total = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for images, labels in loader:
            logits = net(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * images.size(0)
            total += images.size(0)
            preds = torch.argmax(logits, dim=1)
            y_true.extend(labels.tolist())
            y_pred.extend(preds.tolist())
    acc = float(accuracy_score(y_true, y_pred))
    return total_loss / max(total, 1), acc, np.asarray(y_true), np.asarray(y_pred)


def main() -> None:
    """Run Lesson 2: fine-tune top MobileNetV3 blocks, inspect Grad-CAM & FAISS search."""
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)

    samples = create_synthetic_dataset(n_per_class=60, image_size=128, seed=seed)
    train_s, val_s, _ = split_samples(samples, seed=seed)

    train_tf = build_transforms(image_size=128, train=True)
    eval_tf = build_transforms(image_size=128, train=False)

    train_loader = DataLoader(SurfaceDefectDataset(train_s, train_tf), batch_size=24, shuffle=True)
    train_eval_loader = DataLoader(
        SurfaceDefectDataset(train_s, eval_tf), batch_size=24, shuffle=False
    )
    val_loader = DataLoader(SurfaceDefectDataset(val_s, eval_tf), batch_size=24, shuffle=False)

    net = VisionGuardNet(num_classes=len(DEFECT_CLASSES), pretrained=True, freeze_backbone=True)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    print("=== Lesson 2: Two-Stage Fine-Tuning on CPU ===")
    # Stage 1: Warm up classifier head with frozen backbone to protect pretrained features
    head_optimizer = torch.optim.AdamW(
        [p for p in net.classifier.parameters() if p.requires_grad],
        lr=2e-3,
        weight_decay=1e-4,
    )
    for epoch in range(1, 5):
        train_loss = train_one_epoch(
            net, train_loader, criterion, head_optimizer, keep_bn_eval=True
        )
        val_loss, val_acc, _, _ = evaluate_model(net, val_loader, criterion)
        print(
            f"[Stage 1 - Head Warmup] Epoch {epoch}/4 | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.2%}"
        )

    # Stage 2: Unfreeze last 2 blocks with differential LR & frozen BatchNorm stats
    net.unfreeze_top_blocks(n_blocks=2)
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in net.parameters())
    print(f"Stage 2 Trainable Parameters: {trainable_params:,} / {total_params:,}")

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for p in net.features.parameters() if p.requires_grad],
                "lr": 1e-4,
            },
            {
                "params": [p for p in net.classifier.parameters() if p.requires_grad],
                "lr": 5e-4,
            },
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5)

    best_acc = -1.0
    best_weights = copy.deepcopy(net.state_dict())

    for epoch in range(1, 5):
        train_loss = train_one_epoch(net, train_loader, criterion, optimizer, keep_bn_eval=True)
        val_loss, val_acc, _, _ = evaluate_model(net, val_loader, criterion)
        scheduler.step(val_loss)
        print(
            f"[Stage 2 - Fine-Tune]   Epoch {epoch}/4 | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc:.2%}"
        )
        if val_acc >= best_acc:
            best_acc = val_acc
            best_weights = copy.deepcopy(net.state_dict())

    net.load_state_dict(best_weights)
    _, final_acc, y_true, y_pred = evaluate_model(net, val_loader, criterion)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n=== Best Fine-Tuned Validation Accuracy: {final_acc:.2%} ===")
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=DEFECT_CLASSES, zero_division=0))

    # Grad-CAM on a defect validation sample (prefer non-clean sample)
    defect_sample = next((s for s in val_s if s.class_name != "clean"), val_s[0])
    inp_tensor = eval_tf(defect_sample.image).unsqueeze(0)
    cam_gen = GradCAMGenerator(net)
    try:
        heatmap, pred_idx, pred_prob = cam_gen.compute_heatmap(inp_tensor)
    finally:
        cam_gen.close()

    overlay = overlay_heatmap(defect_sample.image, heatmap)
    peak_y, peak_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    print("=== Grad-CAM Visual Explanation ===")
    print(
        f"True: {defect_sample.class_name} | Pred: {DEFECT_CLASSES[pred_idx]} "
        f"({pred_prob:.1%}) | Peak Focus Pixel: (x={peak_x}, y={peak_y}) | "
        f"Overlay Size: {overlay.size}"
    )

    # FAISS Visual Similarity Search over training embeddings
    train_embeds, train_labels = extract_dataset_embeddings(net, train_eval_loader)
    sim_index = VisualSimilarityIndex(dim=net.embedding_dim)
    sim_index.add_batch(train_embeds, [DEFECT_CLASSES[i] for i in train_labels])

    with torch.no_grad():
        query_emb = net.extract_embeddings(inp_tensor).cpu().numpy()[0]
    neighbors = sim_index.search(query_emb, top_k=3)
    print("\n=== Top-3 Visually Similar Reference Inspections (FAISS) ===")
    for match in neighbors:
        print(
            f"  ref#{match.ref_id:<3} | class={match.class_name:<8} | "
            f"cosine_similarity={match.similarity:.4f}"
        )


if __name__ == "__main__":
    main()
