"""Export signal-only COCO from the shared, mask-preserving source audit."""
import json
import shutil
import tempfile
from pathlib import Path

from src.data.export_coco import _export_split
from src.data.exported import read_exported
from .data import CLASS_NAMES, load_partition, print_audit


def prepare(raw_root, output_dir, reference_manifest=None):
    splits, manifest = load_partition(raw_root, reference_manifest)
    print_audit(manifest)
    output_dir = Path(output_dir)
    if output_dir.exists():
        old = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        if old != manifest:
            raise ValueError("Prepared dataset changed; choose a new --data-root")
        for split, records in splits.items():
            _, exported = read_exported(output_dir, split, records)
            import hashlib
            for actual, source in zip(exported, records, strict=True):
                if hashlib.sha256(actual["path"].read_bytes()).digest() != hashlib.sha256(source["path"].read_bytes()).digest():
                    raise ValueError(f"Exported image changed: {actual['path']}")
        return manifest
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".full-patches-", dir=output_dir.parent))
    try:
        for split, records in splits.items():
            _export_split(records, tmp / split, CLASS_NAMES)
        (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp.rename(output_dir)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return manifest
