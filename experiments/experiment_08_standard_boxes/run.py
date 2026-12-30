"""RT-DETRv2 standardized boxes, HBCH train/validation, SNG test."""
import argparse
import json
import math
from pathlib import Path

import yaml

from experiments.experiment_05_reverse_site.data import CLASS_NAMES
from src.run_metadata import find_run_info
from src.training.acceleration import OPTIONS, performance_options
from .prepare import prepare


NAME = "rtdetrv2_standardized_boxes_hbch_to_sng"
CONFIG = Path(__file__).parents[1] / "experiment_02_large_dataset/configs/rtdetrv2_s.yaml"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root", "--raw-root", type=Path, default=Path("data/full_patch_data"))
    p.add_argument("--data-root", type=Path, default=Path("data/processed") / NAME)
    p.add_argument("--run-root", type=Path, default=Path("runs") / NAME)
    p.add_argument("--reference-manifest", type=Path)
    p.add_argument("--model", choices=("rtdetrv2_s",), default="rtdetrv2_s")
    p.add_argument("--imgsz", type=int, choices=(256,), default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--log-every", type=int, default=0)
    for opt in OPTIONS:
        # Standard baseline performance settings are defaults for this experiment.
        p.add_argument("--"+opt.replace("_", "-"), action=argparse.BooleanOptionalAction, default=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--smoke-only", action="store_true")
    mode.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)
    if min(a.batch_size, a.epochs) < 1 or a.workers < 0 or a.log_every < 0 or not math.isfinite(a.lr) or a.lr <= 0:
        p.error("Invalid training settings")
    data, run = a.data_root.resolve(), a.run_root.resolve()
    manifest = prepare(a.dataset_root.resolve(), data, a.reference_manifest)
    if a.prepare_only:
        return
    config = yaml.safe_load(CONFIG.read_text())
    config.update(class_names=list(CLASS_NAMES), batch_size=a.batch_size, workers=a.workers,
                  epochs=a.epochs, lr=a.lr, performance=performance_options(a),
                  evaluation={"minimum_ap_conf": .001, "fixed_prf1_conf": .25, "max_det": 300})
    from src.training.common import check_cuda, set_seed, save_run_info
    from src.training.rtdetrv2 import train
    check_cuda()
    set_seed(42)
    if a.smoke_only:
        train(data, run, config, smoke_only=True, log_every=a.log_every)
        return
    info = find_run_info(run)
    if a.resume:
        if not info.is_file():
            raise FileNotFoundError(info)
        saved = json.loads(info.read_text())
        if saved["model"] != a.model or saved["config"] != config or saved["manifest"] != manifest:
            raise ValueError("Run configuration or dataset changed")
        if (run / "metrics.json").is_file():
            print("Already complete:", run / "metrics.json", flush=True)
            return
        if not (run / "last.pt").is_file():
            raise FileNotFoundError(run / "last.pt")
    elif info.exists() or (run.exists() and any(run.iterdir())):
        raise FileExistsError("Run exists; use --resume or --run-root")
    save_run_info(run, a.model, config, manifest, resume=a.resume)
    weights = train(data, run, config, resume=a.resume, log_every=a.log_every)
    from .diagnostics import evaluate_both
    evaluate_both(a.dataset_root.resolve(), data, weights, run, manifest)
    print("Metrics:", run / "metrics.json", flush=True)


if __name__ == "__main__":
    main()
