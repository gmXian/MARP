from __future__ import annotations

import torchvision.transforms as T
from torchvision.transforms import InterpolationMode


def build_eval_image_transform() -> T.Compose:
    """Deterministic CLIP-compatible preprocessing for validation/evaluation.

    Normalization is intentionally not included here. CLIPBackbone.encode_image
    applies OpenAI CLIP normalization internally.
    """
    return T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
    ])


def build_weak_train_image_transform() -> T.Compose:
    """Weak view augmentation for t=(x,T): keep T fixed and lightly perturb x."""
    return T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.RandomResizedCrop(
            224,
            scale=(0.95, 1.0),
            ratio=(0.98, 1.02),
            interpolation=InterpolationMode.BICUBIC,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
    ])


def build_medium_train_image_transform() -> T.Compose:
    """Default augmentation for MARP.

    The policy is deliberately weaker than generic image classification
    augmentation to avoid semantic drift between the target image x and the
    fixed query set T.
    """
    return T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.RandomResizedCrop(
            224,
            scale=(0.88, 1.0),
            ratio=(0.90, 1.10),
            interpolation=InterpolationMode.BICUBIC,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([
            T.ColorJitter(
                brightness=0.05,
                contrast=0.05,
                saturation=0.05,
                hue=0.02,
            )
        ], p=0.3),
        T.ToTensor(),
    ])


def build_anyattack_style_train_image_transform() -> T.Compose:
    """AnyAttack-style geometric augmentation, slightly weakened for MARP tasks."""
    return T.Compose([
        T.Resize(256, interpolation=InterpolationMode.BICUBIC),
        T.RandomResizedCrop(
            224,
            scale=(0.85, 1.0),
            ratio=(0.90, 1.10),
            interpolation=InterpolationMode.BICUBIC,
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(
            degrees=10,
            interpolation=InterpolationMode.BICUBIC,
            fill=0,
        ),
        T.ToTensor(),
    ])


def build_train_image_transform(policy: str) -> T.Compose:
    policy = str(policy).lower()
    if policy == "none":
        return build_eval_image_transform()
    if policy == "weak":
        return build_weak_train_image_transform()
    if policy == "medium":
        return build_medium_train_image_transform()
    if policy == "anyattack":
        return build_anyattack_style_train_image_transform()
    raise ValueError(f"Unsupported augmentation policy: {policy}")
