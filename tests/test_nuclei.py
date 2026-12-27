import json
from pathlib import Path

import pytest
import yaml
from PIL import Image

from src.data.augment import orient
from src.data.exported import read_exported
from src.data.nuclei import CLASS_NAMES, SOURCE_NAMES, load_nuclei, prepare_nuclei, split_loso


def fixture(root: Path):
    for subject in ("A", "B", "C"):
        images = root / subject / "images"
        labels = root / subject / "labels"
        images.mkdir(parents=True)
        labels.mkdir()
        (images.parent / "data.yaml").write_text(yaml.safe_dump({
            "nc": 6, "names": list(SOURCE_NAMES), "path": "/stale/colab",
        }))
        for field in range(3):
            for nucleus, rows in enumerate((
                "5 .5 .5 .5 .5\n4 .25 .25 .1 .1\n3 .5 .5 .1 .1\n0 .1 .1 .2 .2\n",
                "",
                "1 .5 .5 .2 .2\n2 .5 .5 .1 .1\n",
            )):
                stem = f"{subject}_{field}_r0_c1__nucleus_{nucleus:04d}"
                Image.new("RGB", (20, 12)).save(images / f"{stem}.png")
                (labels / f"{stem}.txt").write_text(rows)


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file()}


def test_four_classes_negatives_portable_split_and_export(tmp_path):
    raw = tmp_path / "raw"
    fixture(raw)
    before = snapshot(raw)
    records, hashes = load_nuclei(raw)
    assert len(records) == 27
    assert set(hashes) == {"A", "B", "C"}
    assert records[0]["annotations"][0] == {"category_id": 0, "bbox": [5, 3, 10, 6]}
    assert [a["category_id"] for a in records[0]["annotations"]] == [0, 1, 2, 3]
    assert records[1]["original_empty"] and not records[1]["annotations"]
    assert not records[2]["original_empty"] and not records[2]["annotations"]
    for held_out in hashes:
        splits = split_loso(records, held_out)
        assert {r["slide"] for r in splits["test"]} == {held_out}
        assert held_out not in {r["slide"] for r in splits["train"] + splits["valid"]}
        groups = lambda rs: {(r["slide"], r["group"]) for r in rs}
        assert groups(splits["train"]).isdisjoint(groups(splits["valid"]))
        all_names = [r["relative_path"] for rs in splits.values() for r in rs]
        assert len(set(all_names)) == len(all_names) == len(records)
    target = tmp_path / "out"
    manifest = prepare_nuclei(raw, target, "A")
    assert manifest["classes"] == list(CLASS_NAMES)
    assert manifest["test"]["objects_per_class"] == [3] * 4
    assert manifest["test"]["original_empty_images"] == 3
    assert manifest["test"]["empty_images"] == 6
    assert manifest["test"]["omitted_annotations"] == {"1": 3, "2": 3}
    assert prepare_nuclei(raw, target, "A") == manifest
    assert snapshot(raw) == before
    other = tmp_path / "elsewhere"
    fixture(other)
    assert prepare_nuclei(other, tmp_path / "other_export", "A") == manifest
    m, test = read_exported(target, "test")
    assert m == manifest and len(test) == 9
    assert sum(not r["annotations"] for r in test) == 6


def test_invalid_and_changed_data_fail(tmp_path):
    raw = tmp_path / "raw"
    fixture(raw)
    target = tmp_path / "out"
    prepare_nuclei(raw, target, "A")
    label = next((raw / "A" / "labels").glob("*.txt"))
    label.write_text(label.read_text() + "\n")
    with pytest.raises(ValueError, match="changed"):
        prepare_nuclei(raw, target, "A")
    label.write_text("5 nan .5 .2 .2")
    with pytest.raises(ValueError, match="invalid normalized"):
        load_nuclei(raw)
    label.unlink()
    with pytest.raises(ValueError, match="Missing/orphan"):
        load_nuclei(raw)


def test_clip_and_export_tampering(tmp_path):
    raw = tmp_path / "raw"
    fixture(raw)
    label = sorted((raw / "A" / "labels").glob("*.txt"))[0]
    label.write_text("5 0 .5 .4 .5")
    records, _ = load_nuclei(raw)
    assert records[0]["clipped"] == 1
    assert records[0]["annotations"][0]["bbox"] == [0, 3, 4, 6]
    target = tmp_path / "out"
    prepare_nuclei(raw, target, "A")
    path = target / "test" / "_annotations.coco.json"
    coco = json.loads(path.read_text())
    coco["annotations"][0]["bbox"][0] = 1
    path.write_text(json.dumps(coco))
    with pytest.raises(ValueError, match="Changed exported record"):
        prepare_nuclei(raw, target, "A")


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("k", range(4))
def test_rectangular_augmentation_matches_pixels(k, flip):
    image = Image.new("RGB", (13, 7))
    for x in range(2, 6):
        for y in range(1, 4):
            image.putpixel((x, y), (255, 255, 255))
    original = [{"bbox": [2, 1, 4, 3], "category_id": 0}]
    result, boxes = orient(image, original, k, flip)
    x, y, w, h = boxes[0]["bbox"]
    assert result.getbbox() == (x, y, x + w, y + h)
    assert boxes[0]["area"] == 12
    assert result.size == ((7, 13) if k % 2 else (13, 7))
    assert original[0]["bbox"] == [2, 1, 4, 3]
    _, empty = orient(image, [], k, flip)
    assert empty == []
