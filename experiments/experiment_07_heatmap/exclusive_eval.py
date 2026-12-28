"""Evaluate Experiment 06 checkpoint with at most one class per query (no NMS)."""
import argparse
import json
from pathlib import Path

from src.data.exported import read_exported
from src.run_metadata import find_run_info
from experiments.experiment_04_full_patches.diagnostics_core import diagnose


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=Path("runs/experiment_06_point_p2/reverse/p2_point_colour"))
    p.add_argument("--data-dir", type=Path, default=Path("data/processed/experiment_05_reverse_site/503776_SNG"))
    p.add_argument("--visualize", type=int, default=12)
    a = p.parse_args()
    saved = json.loads(find_run_info(a.run).read_text())
    if saved["model"] != "rtdetrv2_variant" or not saved["config"]["variant"]["point"]:
        raise ValueError("Expected point variant checkpoint")
    import torch
    from src.models.point_rtdetr import load_variant, predict_variant
    device = torch.device("cuda")
    best = a.run / "best"
    processor, model = load_variant(best, device)
    if not model.point:
        raise ValueError("Expected point checkpoint")
    for split in ("valid", "test"):
        manifest, records = read_exported(a.data_dir, split)
        if manifest != saved["manifest"]:
            raise ValueError("Checkpoint provenance mismatch")
        output = a.run / "diagnostics_exclusive" / split
        report = diagnose(records, lambda path: predict_variant(model, processor, path, device, True),
                          output, a.visualize, point=True)
        report.update(model="rtdetrv2_variant", eval_split=split, dataset=manifest["dataset"],
                      source_sha256_by_subject=manifest["source_sha256_by_subject"],
                      variant=saved["config"]["variant"], colour=saved["config"].get("colour"),
                      weights=str(best), seed=42, exclusive_query=True)
        (output / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
