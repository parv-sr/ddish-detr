"""Official Roboflow RF-DETR Small, without architectural changes."""

from pathlib import Path

import numpy as np


CHECKPOINT = "rf-detr-small.pth"


def load_model(weights: str | Path | None = None):
    from rfdetr import RFDETRSmall

    if weights is None:
        return RFDETRSmall()

    path = Path(weights).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    return RFDETRSmall(pretrain_weights=str(path), num_classes=3)


def predict(model, path: str | Path, conf: float = 0.001) -> tuple:
    detections = model.predict(str(path), threshold=conf, include_source_image=False)

    boxes = np.asarray(detections.xyxy, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(detections.confidence, dtype=np.float32).reshape(-1)
    classes = np.asarray(detections.class_id, dtype=np.int64).reshape(-1)

    return boxes, scores, classes
