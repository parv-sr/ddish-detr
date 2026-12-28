"""COCO detection records for the Hugging Face RT-DETRv2 image processor."""

import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from src.data.augment import orient
from src.data.image_cache import DecodedImageCache


class CocoDataset(Dataset):
    def __init__(self, folder: str | Path, processor, augment: bool = False,
                 cache_ram: bool = False, colour=None) -> None:
        self.folder = Path(folder)
        self.processor = processor
        self.augment = augment
        self.colour = colour

        coco = json.loads(
            (self.folder / "_annotations.coco.json").read_text(encoding="utf-8")
        )

        self.images = coco["images"]
        self.cache = (DecodedImageCache(self.folder / item["file_name"] for item in self.images)
                      if cache_ram else None)
        self.by_image = defaultdict(list)

        for ann in coco["annotations"]:
            self.by_image[ann["image_id"]].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        item = self.images[index]
        path = self.folder / item["file_name"]

        if self.cache is not None:
            image = self.cache.image(index)
        else:
            with Image.open(path) as file:
                image = file.convert("RGB")

        annotations = self.by_image[item["id"]]

        if self.augment:
            k = random.randrange(4)
            flip = bool(random.randrange(2))
            image, annotations = orient(image, annotations, k, flip)
            if self.colour is not None:
                from src.data.colour import colour_jitter
                image = colour_jitter(image, self.colour)

        encoded = self.processor(
            images=image,
            annotations={"image_id": item["id"], "annotations": annotations},
            return_tensors="pt",
        )

        return {
            "pixel_values": encoded["pixel_values"].squeeze(0),
            "labels": encoded["labels"][0],
        }


def collate_coco(batch: list[dict]) -> dict:
    import torch

    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": [item["labels"] for item in batch],
    }
