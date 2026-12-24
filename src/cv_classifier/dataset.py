"""Synthetic surface-defect dataset, transforms, and PyTorch DataLoader helpers."""

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

DEFECT_CLASSES: list[str] = ["clean", "scratch", "crack", "pit"]
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(DEFECT_CLASSES)}

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class ImageSample:
    """In-memory RGB image paired with its integer class index."""

    image: Image.Image
    label: int
    class_name: str


def generate_surface_patch(
    class_name: str,
    image_size: int = 128,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    """Render a realistic 128x128 RGB surface patch with deterministic defect patterns."""
    if class_name not in CLASS_TO_IDX:
        raise ValueError(f"Unknown defect class: {class_name}")
    gen = rng or np.random.default_rng(42)

    # Brushed metallic base texture
    base_val = int(gen.integers(125, 165))
    texture = gen.normal(loc=base_val, scale=7.0, size=(image_size, image_size, 3))
    # Subtle horizontal brushed grain
    row_shift = gen.normal(loc=0.0, scale=4.0, size=(image_size, 1, 1))
    arr = np.clip(texture + row_shift, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    if class_name == "scratch":
        num_lines = int(gen.integers(1, 3))
        for _ in range(num_lines):
            x0, y0 = int(gen.integers(8, image_size // 2)), int(gen.integers(8, image_size - 8))
            x1 = int(gen.integers(image_size // 2, image_size - 8))
            y1 = int(np.clip(y0 + int(gen.integers(-28, 29)), 4, image_size - 4))
            shade = int(gen.integers(210, 245))
            draw.line([(x0, y0), (x1, y1)], fill=(shade, shade, shade - 5), width=2)

    elif class_name == "crack":
        x = int(gen.integers(12, image_size // 3))
        y = int(gen.integers(16, image_size - 16))
        points = [(x, y)]
        for _ in range(6):
            x = min(image_size - 6, x + int(gen.integers(10, 20)))
            y = int(np.clip(y + int(gen.integers(-14, 15)), 6, image_size - 6))
            points.append((x, y))
        draw.line(points, fill=(32, 30, 35), width=3)
        # Small secondary branch
        mid = points[len(points) // 2]
        draw.line(
            [mid, (min(image_size - 6, mid[0] + 18), min(image_size - 6, mid[1] + 20))],
            fill=(45, 42, 48),
            width=2,
        )

    elif class_name == "pit":
        num_pits = int(gen.integers(3, 7))
        for _ in range(num_pits):
            cx = int(gen.integers(16, image_size - 16))
            cy = int(gen.integers(16, image_size - 16))
            r = int(gen.integers(4, 9))
            dark = int(gen.integers(28, 60))
            draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], fill=(dark, dark - 4, dark - 6))

    return img


def create_synthetic_dataset(
    n_per_class: int = 60,
    image_size: int = 128,
    seed: int = 42,
) -> list[ImageSample]:
    """Generate a balanced multi-class dataset of surface inspection patches."""
    rng = np.random.default_rng(seed)
    samples: list[ImageSample] = []
    for class_name in DEFECT_CLASSES:
        label = CLASS_TO_IDX[class_name]
        for _ in range(n_per_class):
            patch = generate_surface_patch(class_name, image_size=image_size, rng=rng)
            samples.append(ImageSample(image=patch, label=label, class_name=class_name))
    return samples


def split_samples(
    samples: list[ImageSample],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[list[ImageSample], list[ImageSample], list[ImageSample]]:
    """Split samples into stratified train / validation / test lists."""
    indices = np.arange(len(samples))
    labels = [s.label for s in samples]

    holdout = val_size + test_size
    train_idx, temp_idx = train_test_split(
        indices, test_size=holdout, stratify=labels, random_state=seed
    )
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=test_size / holdout, stratify=temp_labels, random_state=seed
    )

    return (
        [samples[i] for i in train_idx],
        [samples[i] for i in val_idx],
        [samples[i] for i in test_idx],
    )


def build_transforms(image_size: int = 128, train: bool = True) -> transforms.Compose:
    """Create PyTorch image preprocessing transforms with ImageNet normalization."""
    ops: list[object] = [transforms.Resize((image_size, image_size))]
    if train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
            ]
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class SurfaceDefectDataset(Dataset):
    """PyTorch Dataset wrapping surface inspection images and transforms."""

    def __init__(
        self,
        samples: list[ImageSample],
        transform: transforms.Compose | None = None,
    ) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        sample = self.samples[idx]
        if self.transform is not None:
            tensor = self.transform(sample.image)
        else:
            tensor = transforms.ToTensor()(sample.image)
        return tensor, sample.label
