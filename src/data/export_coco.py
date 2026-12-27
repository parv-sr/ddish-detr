"""Export a COCO detection dataset in a separate generated directory."""

import hashlib
import json
import shutil
from pathlib import Path

from src.data.records import SIGNAL_NAMES, load_records
from src.data.splits import split_random


def _annotation_hashes(raw_root: Path) -> dict[str, str]:
    hashes = {}

    for slide in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        path = slide / "initial_annotations" / "instances_default.json"
        hashes[slide.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    return hashes


def _manifest(raw_root: Path, train: list[dict], valid: list[dict]) -> dict:
    def describe(records):
        counts = [0, 0, 0]

        for record in records:
            for ann in record["annotations"]:
                counts[ann["category_id"]] += 1

        return {
            "images": [record["relative_path"] for record in records],
            "objects_per_class": counts,
        }

    return {
        "seed": 42,
        "split": "random",
        "raw_annotations_sha256": _annotation_hashes(raw_root),
        "classes": list(SIGNAL_NAMES),
        "train": describe(train),
        "valid": describe(valid),
    }


def _export_split(records: list[dict], directory: Path,
                  class_names: tuple[str, ...] = SIGNAL_NAMES) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    images = []
    annotations = []
    annotation_id = 1

    for image_id, record in enumerate(records, start=1):
        filename = f"{record['slide']}__{record['path'].name}"
        shutil.copy2(record["path"], directory / filename)

        images.append({
            "id": image_id,
            "file_name": filename,
            "width": record["width"],
            "height": record["height"],
        })

        for ann in record["annotations"]:
            x, y, w, h = ann["bbox"]

            annotations.append({
                "id": annotation_id,
                "image_id": image_id,
                "category_id": ann["category_id"],
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
            })
            annotation_id += 1

    coco = {
        "info": {"description": "D-DISH gene signals, detection only"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": i, "name": name, "supercategory": "signal"}
            for i, name in enumerate(class_names)
        ],
    }

    (directory / "_annotations.coco.json").write_text(
        json.dumps(coco, indent=2), encoding="utf-8"
    )


def prepare_dataset(raw_root: str | Path = "data/raw",
                    output_dir: str | Path = "data/processed/experiment_01") -> dict:
    raw_root = Path(raw_root).resolve()
    output_dir = Path(output_dir).resolve()

    records = load_records(raw_root)
    if len(records) != 900:
        raise ValueError(f"Experiment 01 requires exactly 900 patches, found {len(records)}")

    train, valid = split_random(records, seed=42)
    if (len(train), len(valid)) != (720, 180):
        raise RuntimeError("Unexpected split sizes")

    manifest = _manifest(raw_root, train, valid)
    manifest_path = output_dir / "manifest.json"

    if output_dir.exists() and any(output_dir.iterdir()):
        if not manifest_path.is_file():
            raise FileExistsError(f"Existing dataset has no manifest: {output_dir}")

        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous != manifest:
            raise ValueError("Raw annotations or validation membership changed; use a new output directory")

        for split, records_in_split in (("train", train), ("valid", valid)):
            folder = output_dir / split
            if not (folder / "_annotations.coco.json").is_file():
                raise FileNotFoundError(f"Missing generated annotations in {folder}")
            if len(list(folder.iterdir())) != len(records_in_split) + 1:
                raise ValueError(f"Incomplete generated image set: {folder}")

        return manifest

    output_dir.mkdir(parents=True, exist_ok=True)

    _export_split(train, output_dir / "train")
    _export_split(valid, output_dir / "valid")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest
