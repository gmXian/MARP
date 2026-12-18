from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPTokenizer

from models.clip import load as load_openai_clip
from .preprocess import build_anyattack_image_transform, normalize_for_clip, preprocess_pil_batch


DEFAULT_TEXT_TOKENIZER_ID = "openai/clip-vit-base-patch32"

# Where the OpenAI CLIP checkpoints are looked up / downloaded to. Override with
# the CLIP_CACHE_DIR environment variable (see env.sh.example); falls back to
# ~/.cache/clip, which is what models/clip/clip.py uses by default.
CLIP_CACHE_DIR_ENV = "CLIP_CACHE_DIR"


@dataclass
class BackboneConfig:
    openai_model_name: str = "ViT-B/32"
    tokenizer_name: str = DEFAULT_TEXT_TOKENIZER_ID


class CLIPBackbone(torch.nn.Module):
    """Frozen OpenAI CLIP backbone used throughout MARP.

    The vision tower is the vendored OpenAI implementation in `models/clip/`;
    HuggingFace is used only for the CLIP tokenizer vocabulary (see
    `DEFAULT_TEXT_TOKENIZER_ID`), not for the model or the evaluation path.
    """

    def __init__(
        self,
        openai_model_name: str = "ViT-B/32",
        device: str | torch.device = "cpu",
        tokenizer_name: str = DEFAULT_TEXT_TOKENIZER_ID,
    ):
        super().__init__()
        self.openai_model_name = openai_model_name
        self.tokenizer_name = tokenizer_name or DEFAULT_TEXT_TOKENIZER_ID
        self.image_transform = build_anyattack_image_transform()
        self.text_tokenizer = CLIPTokenizer.from_pretrained(self.tokenizer_name)
        self.context_length = 77
        model, _ = load_openai_clip(
            openai_model_name,
            device=device,
            download_root=os.environ.get(CLIP_CACHE_DIR_ENV) or None,
        )
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def preprocess_pil_batch(self, images: Iterable[Image.Image]) -> torch.Tensor:
        return preprocess_pil_batch(images, image_transform=self.image_transform)

    def encode_image(self, image_pixels: torch.Tensor, normalize_output: bool = True) -> torch.Tensor:
        x = normalize_for_clip(image_pixels)
        feat = self.model.encode_image(x)
        return F.normalize(feat, dim=-1) if normalize_output else feat

    def _openai_style_tokenize(self, texts: Sequence[str]) -> torch.Tensor:
        tokens = self.text_tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=self.context_length,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(torch.long)
        if input_ids.shape[1] != self.context_length:
            raise RuntimeError(f"Expected tokenized text width {self.context_length}, got {input_ids.shape[1]}")
        return input_ids

    def encode_text(self, texts: Sequence[str], normalize_output: bool = True) -> torch.Tensor:
        input_ids = self._openai_style_tokenize(list(texts)).to(self.device)
        feat = self.model.encode_text(input_ids)
        return F.normalize(feat, dim=-1) if normalize_output else feat
