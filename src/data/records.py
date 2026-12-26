"""Read the original D-DISH CVAT COCO annotations without changing data/raw."""

import json
from collections import defaultdict
from pathlib import Path


SIGNAL_CLASS_IDS = {
    "fusion(Her2+Chr17)": 0,
    "pink(Chr17)": 1,
    "black(Her2)": 2,
}

SIGNAL_NAMES = ("Fusion", "Chr17 (pink)", "HER2 (black)")


def load_records(raw_root: str | Path = "data/raw") -> list[dict]:
    raw_root = Path(raw_root).resolve()

    if not raw_root.is_dir():
        raise FileNotFoundError(f"Missing raw dataset: {raw_root}")

    records = []

    for slide in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        annotation_path = slide / "initial_annotations" / "instances_default.json"

        if not annotation_path.is_file():
            raise FileNotFoundError(annotation_path)

        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
        names = {category["id"]: category["name"] for category in coco["categories"]}
        by_image = defaultdict(list)

        for ann in coco["annotations"]:
            if ann["category_id"] not in names:
                raise ValueError(f"Unknown category in {annotation_path}: {ann['category_id']}")

            name = names[ann["category_id"]]

            if name in SIGNAL_CLASS_IDS:
                by_image[ann["image_id"]].append({
                    "category_id": SIGNAL_CLASS_IDS[name],
                    "bbox": [float(x) for x in ann["bbox"]],
                })

        for image in coco["images"]:
            filename = Path(image["file_name"]).name
            image_path = slide / "patches" / filename

            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            if "_y" not in filename:
                raise ValueError(f"Cannot infer source group: {filename}")

            width = int(image["width"])
            height = int(image["height"])

            for ann in by_image[image["id"]]:
                x, y, w, h = ann["bbox"]
                if (w <= 0 or h <= 0 or x < 0 or y < 0
                        or x + w > width + 0.01 or y + h > height + 0.01):
                    raise ValueError(f"Invalid box in {image_path}: {ann['bbox']}")

            records.append({
                "path": image_path,
                "relative_path": image_path.relative_to(raw_root).as_posix(),
                "slide": slide.name,
                "group": filename.split("_y", 1)[0],
                "width": width,
                "height": height,
                "annotations": by_image[image["id"]],
            })

    if not records:
        raise ValueError(f"No annotated images in {raw_root}")

    paths = [record["relative_path"] for record in records]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate image paths in raw dataset")

    return records
