"""Train-only pooled square size, identical centres and subject split."""
import copy
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path
from statistics import median

from experiments.experiment_05_reverse_site.data import CLASS_NAMES, load_partition, print_audit
from src.data.export_coco import _export_split
from src.data.exported import read_exported


def training_side(records):
    sides = [math.sqrt(a["bbox"][2] * a["bbox"][3])
             for r in records for a in r["annotations"]]
    if not sides or not all(math.isfinite(s) and s > 0 for s in sides):
        raise ValueError("Invalid or empty training geometry")
    return float(median(sides))


def standard_box(box, side, width, height):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    # Shrink symmetrically near patch boundaries; never move a centre.
    half = min(side / 2, cx, width - cx, cy, height - cy)
    if not math.isfinite(half) or half <= 0:
        raise ValueError("Invalid centre or square size")
    return [cx - half, cy - half, 2 * half, 2 * half]


def standardize(splits, manifest):
    side = training_side(splits["train"])
    result = {}
    shrunk = {}
    for split, records in splits.items():
        result[split] = []
        shrunk[split] = 0
        for record in records:
            annotations = []
            for ann in record["annotations"]:
                box = standard_box(ann["bbox"], side, record["width"], record["height"])
                shrunk[split] += int(box[2] < side)
                annotations.append({**ann, "bbox": box})
            result[split].append({**record, "annotations": annotations})
    derived = copy.deepcopy(manifest)
    derived["parent_dataset"] = manifest["dataset"]
    derived["dataset"] = "ddish_reverse_site_standard_square_v1"
    derived["geometry"] = {"method": "pooled_training_median_sqrt_area",
                           "side_px": side, "edge_policy": "symmetric_square_shrink",
                           "edge_shrunk_by_split": shrunk}
    return result, derived


def prepare(raw_root, output_dir, reference_manifest=None):
    # Reference manifest, if supplied, refers to original canonical protocol.
    originals, parent = load_partition(raw_root, reference_manifest)
    splits, manifest = standardize(originals, parent)
    print_audit(manifest)
    print("Standard geometry:", manifest["geometry"], flush=True)
    output_dir = Path(output_dir)
    if output_dir.exists():
        old = json.loads((output_dir / "manifest.json").read_text())
        if old != manifest:
            raise ValueError("Standardized dataset changed; choose fresh data root")
        for split, records in splits.items():
            _, exported = read_exported(output_dir, split, records)
            for actual, source in zip(exported, records, strict=True):
                if hashlib.sha256(actual["path"].read_bytes()).digest() != hashlib.sha256(source["path"].read_bytes()).digest():
                    raise ValueError("Exported image changed")
        return manifest
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".standard-boxes-", dir=output_dir.parent))
    try:
        for split, records in splits.items():
            _export_split(records, tmp / split, CLASS_NAMES)
            read = tmp / split / "_annotations.coco.json"
            # COCO exporter recomputes area from the standardized dimensions.
            if not read.is_file():
                raise RuntimeError("Missing COCO export")
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2))
        for split, records in splits.items():
            read_exported(tmp, split, records)
        tmp.rename(output_dir)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return manifest
