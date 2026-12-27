"""Official Roboflow RF-DETR Small, without architectural changes."""

import json
from pathlib import Path

import numpy as np

from src.data.records import SIGNAL_NAMES
from src.run_metadata import find_run_info


CHECKPOINT = "rf-detr-small.pth"


def load_model(weights: str | Path | None = None,
               class_names: tuple[str, ...] = SIGNAL_NAMES, **model_kwargs):
    from rfdetr import RFDETRSmall

    if weights is None:
        return RFDETRSmall(**model_kwargs)

    path = Path(weights).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    # RF-DETR <=1.10 best-total files may omit model configuration.
    # Use the bound training metadata so a 256px model is never evaluated at 512px.
    info = find_run_info(path.parent)
    if info.is_file():
        config = json.loads(info.read_text(encoding="utf-8"))["config"]
        size = config.get("performance", {}).get("imgsz")
        if size is not None:
            if "resolution" in model_kwargs and model_kwargs["resolution"] != size:
                raise ValueError("Requested RF-DETR resolution differs from checkpoint protocol")
            model_kwargs["resolution"] = size
    model = RFDETRSmall(pretrain_weights=str(path), num_classes=len(class_names), **model_kwargs)
    if model_kwargs.get("resolution") is not None and model.model_config.resolution != model_kwargs["resolution"]:
        raise RuntimeError("RF-DETR checkpoint resolution was not restored")
    return model


def predict(model, path: str | Path, conf: float = 0.001) -> tuple:
    detections = model.predict(str(path), threshold=conf, include_source_image=False)

    boxes = np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(detections.confidence, dtype=np.float32).reshape(-1)
    classes = np.asarray(detections.class_id, dtype=np.int64).reshape(-1)

    # The RF-DETR focal classifier has one additional no-object slot after
    # the contiguous foreground IDs. Do not pass it to our foreground evaluator.
    num_classes = int(model.model_config.num_classes)
    if np.any((classes < 0) | (classes > num_classes)):
        raise ValueError("Unexpected RF-DETR class ID")
    keep = classes < num_classes
    return boxes[keep], scores[keep], classes[keep]
