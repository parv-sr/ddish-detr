"""Experiment zero: evaluate existing full-patch RT-DETR on all original splits."""
import argparse
import json
from pathlib import Path
from src.data.exported import read_exported
from src.evaluation.evaluate import _predictions
from src.run_metadata import find_run_info
from .diagnostics_core import diagnose, CLASS_NAMES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/experiment_04_full_patches/6888_HBCH"))
    p.add_argument("--weights", type=Path, default=Path("runs/experiment_04_full_patches/6888_HBCH/rtdetrv2_s/best"))
    p.add_argument("--output-root", type=Path, default=Path("runs/full_patch_diagnostics/rtdetrv2_s"))
    p.add_argument("--splits", nargs="+", choices=("train","valid","test"), default=["train","valid","test"])
    p.add_argument("--visualize", type=int, default=12)
    args = p.parse_args()
    saved = json.loads(find_run_info(args.weights.resolve().parent).read_text(encoding="utf-8"))
    if saved["model"] != "rtdetrv2_s":
        raise ValueError("Expected RT-DETR checkpoint")
    predict = _predictions("rtdetrv2_s", args.weights.resolve(), CLASS_NAMES)
    for split in args.splits:
        manifest, records = read_exported(args.data_dir, split)
        if saved["manifest"] != manifest or manifest["classes"] != list(CLASS_NAMES):
            raise ValueError("Checkpoint provenance mismatch")
        print("SPLIT:", split, flush=True)
        report = diagnose(records, lambda path: predict(path, .001), args.output_root / split, args.visualize)
        report.update(model="rtdetrv2_s", eval_split=split, dataset=manifest["dataset"],
                      source_sha256_by_subject=manifest["source_sha256_by_subject"])
        (args.output_root/split/"metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
