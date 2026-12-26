"""Eight orientation-preserving transforms used by the YOLO11 baseline."""

from PIL import Image


def orient(image: Image.Image, annotations: list[dict], k: int, flip: bool):
    width, height = image.size
    if width != height:
        raise ValueError("Quarter-turn augmentation requires square patches")

    boxes = [dict(ann, bbox=list(ann["bbox"])) for ann in annotations]

    if flip:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        for ann in boxes:
            x, y, w, h = ann["bbox"]
            ann["bbox"] = [width - x - w, y, w, h]

    for _ in range(k % 4):
        image = image.transpose(Image.Transpose.ROTATE_90)
        for ann in boxes:
            x, y, w, h = ann["bbox"]
            ann["bbox"] = [y, width - x - w, h, w]

    for ann in boxes:
        ann["area"] = ann["bbox"][2] * ann["bbox"][3]

    return image, boxes
