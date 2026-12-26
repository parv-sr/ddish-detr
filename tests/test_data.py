import json
import random

import pytest

from src.data.export_coco import prepare_dataset
from src.data.records import load_records
from src.data.splits import split_random


def make_raw_dataset(root):
    categories = [
        {"id": 7, "name": "fusion(Her2+Chr17)"},
        {"id": 4, "name": "pink(Chr17)"},
        {"id": 11, "name": "black(Her2)"},
        {"id": 22, "name": "Nucleus"},
    ]

    for slide_number in range(3):
        slide = root / f"slide-{slide_number}"
        patches = slide / "patches"
        labels = slide / "initial_annotations"
        patches.mkdir(parents=True)
        labels.mkdir()

        images = []
        annotations = []

        for i in range(300):
            name = f"field{i % 4}_y{i:03d}.png"
            (patches / name).write_bytes(b"synthetic-image")
            image_id = i + 1
            images.append({"id": image_id, "file_name": name, "width": 16, "height": 16})
            annotations.append({
                "id": image_id,
                "image_id": image_id,
                "category_id": categories[i % 4]["id"],
                "bbox": [2, 3, 4, 5],
            })

        (labels / "instances_default.json").write_text(json.dumps({
            "images": images, "annotations": annotations, "categories": categories
        }), encoding="utf-8")


def test_split_matches_original_yolo_algorithm(tmp_path):
    root = tmp_path / "raw"
    make_raw_dataset(root)
    records = load_records(root)

    train, valid = split_random(records, seed=42)
    original = sorted(records, key=lambda item: str(item["path"]))
    random.Random(42).shuffle(original)

    assert len(records) == 900
    assert len(train) == 720
    assert len(valid) == 180
    assert [r["path"] for r in valid] == [r["path"] for r in original[:180]]
    assert {r["path"] for r in train}.isdisjoint(r["path"] for r in valid)


def test_export_does_not_modify_raw_and_checks_manifest(tmp_path):
    root = tmp_path / "raw"
    target = tmp_path / "processed"
    make_raw_dataset(root)
    before = sorted((p.relative_to(root).as_posix(), p.read_bytes())
                    for p in root.rglob("*") if p.is_file())

    manifest = prepare_dataset(root, target)
    assert len(manifest["train"]["images"]) == 720
    assert len(manifest["valid"]["images"]) == 180
    assert manifest["classes"] == ["Fusion", "Chr17 (pink)", "HER2 (black)"]

    valid_coco = json.loads((target / "valid" / "_annotations.coco.json").read_text())
    assert [c["id"] for c in valid_coco["categories"]] == [0, 1, 2]
    assert len(valid_coco["images"]) == 180
    assert all(ann["category_id"] in (0, 1, 2) for ann in valid_coco["annotations"])
    assert prepare_dataset(root, target) == manifest

    after = sorted((p.relative_to(root).as_posix(), p.read_bytes())
                   for p in root.rglob("*") if p.is_file())
    assert after == before

    labels = root / "slide-0" / "initial_annotations" / "instances_default.json"
    labels.write_text(labels.read_text() + " ", encoding="utf-8")

    with pytest.raises(ValueError, match="changed"):
        prepare_dataset(root, target)


def test_missing_annotations_fail_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_records(tmp_path / "raw")
