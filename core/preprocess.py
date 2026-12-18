from __future__ import annotations

from typing import Iterable, List

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms import InterpolationMode

OPENAI_CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
OPENAI_CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def build_anyattack_image_transform() -> T.Compose:
    return T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
    ])


def normalize_for_clip(image_pixels: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(OPENAI_CLIP_MEAN, dtype=image_pixels.dtype, device=image_pixels.device).view(1, -1, 1, 1)
    std = torch.tensor(OPENAI_CLIP_STD, dtype=image_pixels.dtype, device=image_pixels.device).view(1, -1, 1, 1)
    return (image_pixels - mean) / std


def preprocess_pil_image(image: Image.Image, image_transform: T.Compose | None = None) -> torch.Tensor:
    transform = image_transform or build_anyattack_image_transform()
    return transform(image.convert("RGB"))


def preprocess_pil_batch(images: Iterable[Image.Image], image_transform: T.Compose | None = None) -> torch.Tensor:
    transform = image_transform or build_anyattack_image_transform()
    return torch.stack([transform(image.convert("RGB")) for image in images], dim=0)
