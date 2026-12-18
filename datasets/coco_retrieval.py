from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

from PIL import Image
from torch.utils.data import Dataset


def preprocess_caption(text: str, max_words: int = 30) -> str:
    text = re.sub(r"([,.'!?\"()*#:;~])", "", text.lower())
    text = text.replace("-", " ").replace("/", " ").replace("<person>", "person")
    text = re.sub(r"\s{2,}", " ", text).strip()
    words = text.split(" ")
    if len(words) > max_words:
        text = " ".join(words[:max_words])
    return text


@dataclass
class COCORetrievalIndex:
    ann_file: str
    image_root: str
    image_paths: List[str]
    texts: List[str]
    txt2img: Dict[int, int]
    img2txt: Dict[int, List[int]]

    @property
    def num_images(self) -> int:
        return len(self.image_paths)

    @property
    def num_texts(self) -> int:
        return len(self.texts)

    def get_image_path(self, image_id: int) -> str:
        return os.path.join(self.image_root, self.image_paths[image_id])


class RetrievalImageDataset(Dataset):
    def __init__(self, index: COCORetrievalIndex, image_processor):
        self.index = index
        self.image_processor = image_processor

    def __len__(self) -> int:
        return self.index.num_images

    def __getitem__(self, idx: int):
        image_path = self.index.get_image_path(idx)
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.image_processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)
        return {"pixel_values": pixel_values, "image_id": idx}


def _normalize_annotation_items(raw_items: Sequence[dict], max_words: int):
    texts: List[str] = []
    image_paths: List[str] = []
    txt2img: Dict[int, int] = {}
    img2txt: Dict[int, List[int]] = {}

    txt_id = 0
    for img_id, ann in enumerate(raw_items):
        if "image" not in ann:
            raise ValueError("Each annotation item must contain an 'image' field.")
        captions = ann.get("caption", ann.get("captions"))
        if captions is None:
            raise ValueError("Each annotation item must contain a 'caption' or 'captions' field.")
        if isinstance(captions, str):
            captions = [captions]
        if not isinstance(captions, list) or len(captions) == 0:
            raise ValueError("Captions must be a non-empty string or list of strings.")

        image_paths.append(ann["image"])
        img2txt[img_id] = []
        for caption in captions:
            processed = preprocess_caption(str(caption), max_words=max_words)
            texts.append(processed)
            txt2img[txt_id] = img_id
            img2txt[img_id].append(txt_id)
            txt_id += 1

    return image_paths, texts, txt2img, img2txt


def load_coco_retrieval_index(ann_file: str, image_root: str, max_words: int = 30) -> COCORetrievalIndex:
    with open(ann_file, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        for key in ["annotations", "data", "items"]:
            if key in raw and isinstance(raw[key], list):
                raw_items = raw[key]
                break
        else:
            raise ValueError("Unsupported annotation dictionary format.")
    elif isinstance(raw, list):
        raw_items = raw
    else:
        raise ValueError("Unsupported annotation file format.")

    image_paths, texts, txt2img, img2txt = _normalize_annotation_items(raw_items, max_words=max_words)
    return COCORetrievalIndex(
        ann_file=ann_file,
        image_root=image_root,
        image_paths=image_paths,
        texts=texts,
        txt2img=txt2img,
        img2txt=img2txt,
    )
