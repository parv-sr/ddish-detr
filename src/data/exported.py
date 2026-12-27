"""Load an explicitly selected COCO export split for shared evaluation."""

import json
from collections import defaultdict
from pathlib import Path


def read_exported(data_dir: str | Path, split: str,
                  expected_records: list[dict] | None = None) -> tuple[dict, list[dict]]:
    if split not in ("train", "valid", "test"):
        raise ValueError(f"Unknown split: {split}")
    root = Path(data_dir).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if split not in manifest:
        raise ValueError(f"Export has no {split} split")
    folder = root / split
    coco = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
    classes = manifest["classes"]
    if [(c["id"], c["name"]) for c in coco["categories"]] != list(enumerate(classes)):
        raise ValueError("Exported class mapping does not match manifest")

    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["category_id"] not in range(len(classes)):
            raise ValueError("Unexpected COCO class ID")
        by_image[ann["image_id"]].append({
            "category_id": ann["category_id"], "bbox": ann["bbox"],
        })

    names = manifest[split]["images"]
    if len(names) != len(coco["images"]) or not names:
        raise ValueError("Exported image count does not match manifest")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate source image names")
    records = []
    seen_ids = set()
    for item, relative in zip(coco["images"], names, strict=True):
        if item["id"] in seen_ids:
            raise ValueError("Duplicate COCO image ID")
        seen_ids.add(item["id"])
        source = Path(relative)
        expected_name = f"{source.parts[0]}__{source.name}"
        if item["file_name"] != expected_name:
            raise ValueError("Exported image membership/order does not match manifest")
        path = folder / expected_name
        if not path.is_file():
            raise FileNotFoundError(path)
        record = {
            "path": path, "relative_path": relative,
            "width": item["width"], "height": item["height"],
            "annotations": by_image[item["id"]],
        }
        records.append(record)
    if set(by_image) - seen_ids:
        raise ValueError("Orphan COCO annotation")
    counts = [0] * len(classes)
    for record in records:
        for ann in record["annotations"]:
            counts[ann["category_id"]] += 1
    if counts != manifest[split]["objects_per_class"]:
        raise ValueError("Exported annotation counts do not match manifest")
    if expected_records is not None:
        for actual, expected in zip(records, expected_records, strict=True):
            for key in ("relative_path", "width", "height", "annotations"):
                if actual[key] != expected[key]:
                    raise ValueError(f"Changed exported record: {actual['relative_path']}")
    return manifest, records
