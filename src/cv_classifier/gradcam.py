"""Grad-CAM visual saliency explainability for MobileNetV3-Small."""

import base64
import io

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cv_classifier.model import VisionGuardNet

matplotlib.use("Agg")


class GradCAMGenerator:
    """Compute gradient-weighted class activation heatmaps from the last conv block."""

    def __init__(self, net: VisionGuardNet) -> None:
        self.net = net
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        target_layer = self.net.features[-1]

        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: object, _inp: object, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(
        self, _module: object, _grad_in: object, grad_out: tuple[torch.Tensor, ...]
    ) -> None:
        self._gradients = grad_out[0].detach()

    def close(self) -> None:
        """Remove registered PyTorch hooks to avoid memory leaks."""
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def compute_heatmap(
        self,
        image_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Compute normalized [0, 1] Grad-CAM heatmap matching input spatial resolution.

        Args:
            image_tensor: Preprocessed tensor of shape (1, C, H, W).
            target_class: Optional class index to explain; defaults to top predicted class.

        Returns:
            Tuple of (heatmap_hw, predicted_class_idx, predicted_probability).
        """
        was_training = self.net.training
        self.net.eval()
        self.net.zero_grad(set_to_none=True)

        inp = image_tensor.clone().detach().requires_grad_(True)
        logits = self.net(inp)
        probs = F.softmax(logits, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        pred_prob = float(probs[0, pred_idx].item())

        class_to_explain = pred_idx if target_class is None else target_class
        score = logits[0, class_to_explain]
        score.backward()

        assert self._activations is not None and self._gradients is not None
        # Global-average-pool gradients over spatial dimensions (H', W') -> channel weights
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        _, _, h, w = image_tensor.shape
        cam_resized = F.interpolate(cam, size=(h, w), mode="bilinear", align_corners=False)
        heatmap = cam_resized[0, 0].cpu().numpy()

        max_val = float(heatmap.max())
        min_val = float(heatmap.min())
        if max_val - min_val > 1e-8:
            heatmap = (heatmap - min_val) / (max_val - min_val)
        else:
            heatmap = np.zeros_like(heatmap, dtype=np.float32)

        if was_training:
            self.net.train()
        return heatmap.astype(np.float32), pred_idx, pred_prob


def overlay_heatmap(
    original_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> Image.Image:
    """Blend a [0, 1] Grad-CAM heatmap over the original RGB image."""
    base = original_image.convert("RGB").resize((heatmap.shape[1], heatmap.shape[0]))
    base_arr = np.asarray(base, dtype=np.float32) / 255.0

    cmap = matplotlib.colormaps["inferno"]
    colored = cmap(np.clip(heatmap, 0.0, 1.0))[:, :, :3].astype(np.float32)
    blended = np.clip((1.0 - alpha) * base_arr + alpha * colored, 0.0, 1.0)
    return Image.fromarray((blended * 255.0).astype(np.uint8), mode="RGB")


def image_to_base64_png(image: Image.Image) -> str:
    """Encode a PIL image as a base64 PNG data URI string."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"
