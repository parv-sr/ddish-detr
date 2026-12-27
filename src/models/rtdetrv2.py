"""Peking University COCO-pretrained RT-DETRv2-R18 (small)."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data.records import SIGNAL_NAMES


MODEL_ID = "PekingU/rtdetr_v2_r18vd"


def load_pretrained(class_names: tuple[str, ...] = SIGNAL_NAMES,
                    pretrained: str = MODEL_ID):
    from transformers import RTDetrV2ForObjectDetection, RTDetrImageProcessor

    processor = RTDetrImageProcessor.from_pretrained(pretrained)
    model = RTDetrV2ForObjectDetection.from_pretrained(
        pretrained,
        id2label={i: name for i, name in enumerate(class_names)},
        label2id={name: i for i, name in enumerate(class_names)},
        ignore_mismatched_sizes=True,
    )

    if model.config.num_labels != len(class_names):
        raise RuntimeError("RT-DETRv2 classification head did not adapt to requested classes")

    return processor, model


def load_finetuned(weights: str | Path, class_names: tuple[str, ...] = SIGNAL_NAMES):
    from transformers import RTDetrV2ForObjectDetection, RTDetrImageProcessor

    path = Path(weights).resolve()
    if not (path / "config.json").is_file():
        raise FileNotFoundError(path / "config.json")

    processor = RTDetrImageProcessor.from_pretrained(str(path))
    model = RTDetrV2ForObjectDetection.from_pretrained(str(path))

    if (model.config.num_labels != len(class_names)
            or model.config.id2label != dict(enumerate(class_names))):
        raise ValueError("RT-DETRv2 checkpoint class mapping does not match the dataset")

    return processor, model


@torch.inference_mode()
def predict(model, processor, path: str | Path, device: torch.device,
            conf: float = 0.001) -> tuple:
    with Image.open(path) as file:
        image = file.convert("RGB")

    inputs = processor(images=image, return_tensors="pt")
    inputs = {name: value.to(device) for name, value in inputs.items()}

    model.eval()
    outputs = model(**inputs)
    result = processor.post_process_object_detection(
        outputs,
        threshold=conf,
        target_sizes=torch.tensor([[image.height, image.width]], device=device),
    )[0]

    boxes = result["boxes"].detach().cpu().numpy().astype(np.float32)
    scores = result["scores"].detach().cpu().numpy().astype(np.float32)
    classes = result["labels"].detach().cpu().numpy().astype(np.int64)

    return boxes.reshape(-1, 4), scores.reshape(-1), classes.reshape(-1)
