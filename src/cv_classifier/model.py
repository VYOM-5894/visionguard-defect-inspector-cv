"""CPU-friendly MobileNetV3-Small transfer learning model with embedding extraction."""

import torch
import torch.nn as nn
from torchvision import models


class VisionGuardNet(nn.Module):
    """MobileNetV3-Small classifier exposing penultimate embeddings for FAISS search."""

    def __init__(self, num_classes: int = 4, pretrained: bool = True, freeze_backbone: bool = True):
        super().__init__()
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = models.mobilenet_v3_small(weights=weights)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        # MobileNetV3-Small pooled feature dimension is 576
        self.embedding_dim = 576
        self.classifier = backbone.classifier
        in_features = self.classifier[3].in_features
        self.classifier[3] = nn.Linear(in_features, num_classes)

        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

    def unfreeze_top_blocks(self, n_blocks: int = 3) -> None:
        """Keep early edge detectors frozen while fine-tuning the last `n_blocks` stages."""
        for param in self.features.parameters():
            param.requires_grad = False
        total_blocks = len(self.features)
        for block in self.features[max(total_blocks - n_blocks, 0) :]:
            for param in block.parameters():
                param.requires_grad = True

    def extract_embeddings(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized 576-dim penultimate backbone embeddings."""
        feat = self.features(x)
        pooled = self.avgpool(feat)
        flat = torch.flatten(pooled, 1)
        return nn.functional.normalize(flat, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run full forward pass returning class logits."""
        feat = self.features(x)
        pooled = self.avgpool(feat)
        flat = torch.flatten(pooled, 1)
        return self.classifier(flat)
