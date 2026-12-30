"""RT-DETRv2 standard-square annotation geometry experiment."""

import argparse
import json
import math
from pathlib import Path

import yaml

from experiments.experiment_05_reverse_site.data import CLASS_NAMES
from .prepare import prepare

from src.run_metadata import find_run_info
from src.training.acceleration import OPTIONS, performance_options


FOLD_NAMES = ("503776_SNG",)
MODELS = ("rtdetrv2_s",)
CONFIG_DIR = Path(__file__).parents[1] / "experiment_02_large_dataset" / "configs"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--reference-manifest", type=Path)
    parser.add_argument("--dataset-root", "--raw-root", dest="raw_root", type=Path,
                        default=Path("data/full_patch_data"))
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/experiment_08_standard_boxes"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/experiment_08_standard_boxes"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--log-every", type=int, default=0,
                        help="Optional batch debug logs; 0 prints only epoch summaries")
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--fixed-conf", type=float, default=0.25)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--imgsz", type=int, choices=(256,), default=256)
    parser.add_argument("--grad-accum-steps", type=int, help="RF-DETR gradient accumulation steps")
    for option in OPTIONS:
        parser.add_argument("--" + option.replace("_", "-"), action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=0,
                        help="Timed optimizer steps after warmup; no run artifacts")
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    args = parser.parse_args(argv)
    args.folds = FOLD_NAMES
    if (args.conf, args.fixed_conf, args.max_det) != (.001, .25, 300):
        parser.error("This experiment fixes evaluation at .001/.25/300 for baseline comparability")
    if args.seed != 42:
        parser.error("This baseline fixes seed 42")
    if args.benchmark_steps < 0 or args.warmup_steps < 0:
        parser.error("Benchmark step counts cannot be negative")
    try:
        options = performance_options(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.model == "rfdetr_small":
        unsupported = set(options) - {"imgsz", "fused_adamw", "tf32", "cudnn_benchmark"}
        if unsupported or args.benchmark_steps:
            parser.error("RF-DETR does not support these RT-DETR flags: "
                         + ", ".join(sorted(unsupported | ({"benchmark_steps"} if args.benchmark_steps else set()))))
        if args.grad_accum_steps is not None and args.grad_accum_steps < 1:
            parser.error("grad-accum-steps must be positive")
    elif args.grad_accum_steps is not None:
        parser.error("grad-accum-steps is RF-DETR only")
    if args.benchmark_steps and (len(args.folds) != 1 or args.prepare_only or args.smoke_only):
        parser.error("Benchmark cannot be combined with preparation or smoke mode")
    if args.resume and (args.prepare_only or args.smoke_only or args.benchmark_steps):
        parser.error("--resume cannot be combined with preparation or smoke mode")
    if args.prepare_only and args.smoke_only:
        parser.error("Choose --prepare-only or --smoke-only, not both")
    if args.smoke_only and args.model == "rfdetr_small":
        parser.error("Use --epochs 1 --skip-eval with RF-DETR for a native smoke run")
    if not 0 < args.conf <= args.fixed_conf <= 1 or args.max_det < 1:
        parser.error("Invalid confidence thresholds or max-det")
    for key in ("raw_root", "data_root", "run_root"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    return args


def config_for(args):
    config = yaml.safe_load((CONFIG_DIR / f"{args.model}.yaml").read_text())
    for key in ("epochs", "batch_size", "workers", "lr"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config["class_names"] = list(CLASS_NAMES)
    options = performance_options(args)
    if args.model == "rfdetr_small" and (options or args.grad_accum_steps is not None):
        options["grad_accum_steps"] = args.grad_accum_steps or 1
        options["seed"] = args.seed
    if options:
        config["performance"] = options
    config["evaluation"] = {"minimum_ap_conf": args.conf, "fixed_prf1_conf": args.fixed_conf,
                            "max_det": args.max_det}
    if (config["epochs"] < 1 or config["batch_size"] < 1
            or not math.isfinite(config["lr"]) or config["lr"] <= 0
            or config["workers"] < 0 or args.log_every < 0):
        raise ValueError("Invalid training configuration")
    return config


def check_protocol(run_info, config, args, manifest=None):
    saved = json.loads(run_info.read_text(encoding="utf-8"))
    old = saved["manifest"]
    if (saved["model"] != args.model or saved["config"] != config
            or old["seed"] != args.seed
            or old.get("split") != "fixed_subject_cross_site"
            or (manifest is not None and old != manifest)):
        raise ValueError(f"Run protocol changed: {run_info}; use a fresh run root")
    return saved


def process_fold(fold, args, config):
    data_dir = args.data_root / fold
    manifest = prepare(args.raw_root, data_dir, args.reference_manifest)
    print(f"\n{'=' * 70}\nHELD-OUT FOLD: {fold}\n{'=' * 70}", flush=True)
    print("Class order:", manifest["classes"], flush=True)
    for name in ("train", "valid", "test"):
        split = manifest[name]
        print(f"{name}: {len(split['images'])} images; "
              f"subjects={split['subjects']}; objects={split['objects_per_class']}; "
              f"empty={split['empty_images']}; clipped={split['clipped_boxes']}", flush=True)
    if args.prepare_only:
        print("Prepared COCO dataset:", data_dir)
        return

    from src.training.common import save_run_info, set_seed

    run_dir = args.run_root / fold / args.model
    if args.smoke_only or args.benchmark_steps:
        from src.training.rtdetrv2 import train

        set_seed(args.seed)
        train(data_dir, run_dir, config, smoke_only=args.smoke_only, log_every=args.log_every,
              benchmark_steps=args.benchmark_steps, warmup_steps=args.warmup_steps)
        return

    rtdetr = args.model == "rtdetrv2_s"
    best = run_dir / ("best" if rtdetr else "checkpoint_best_total.pth")
    last = run_dir / ("last.pt" if rtdetr else "last.ckpt")
    history = run_dir / "history.csv"
    metrics = run_dir / "metrics.json"
    info = find_run_info(run_dir)
    exists = info.is_file()
    if exists:
        if not args.resume:
            raise FileExistsError(f"{run_dir} already has metadata; use --resume")
        check_protocol(info, config, args, manifest)
        if metrics.is_file():
            if not (best.exists() and last.is_file() and history.is_file()):
                raise RuntimeError(f"Completed fold is missing artifacts: {run_dir}")
            print(f"Already evaluated: {metrics}", flush=True)
            return

    native_dir = run_dir.parent / ".native" / run_dir.name
    has_checkpoint = last.is_file() or (not rtdetr and (native_dir / "last.ckpt").is_file())
    if has_checkpoint and not exists:
        raise RuntimeError(f"Checkpoint without provenance: {run_dir}")
    if exists and not has_checkpoint and (
        (run_dir.exists() and any(run_dir.iterdir()))
        or (not rtdetr and native_dir.exists())
    ):
        raise RuntimeError(f"Partial run has no resumable checkpoint: {run_dir}")
    save_run_info(run_dir, args.model, config, manifest, resume=exists)
    set_seed(args.seed)
    if rtdetr:
        from src.training.rtdetrv2 import train

        weights = train(data_dir, run_dir, config, resume=has_checkpoint,
                        log_every=args.log_every)
    else:
        from src.training.rfdetr import train

        weights = train(data_dir, run_dir, config, resume=has_checkpoint)
    print("Best checkpoint:", weights, flush=True)

    if not args.skip_eval:
        from .diagnostics import evaluate_both

        evaluate_both(args.raw_root, data_dir, weights, run_dir, manifest)
    print("Fold finished:", run_dir, flush=True)


def main(argv=None):
    args = parse_args(argv)
    config = config_for(args)
    if not args.prepare_only:
        from src.training.common import check_cuda

        check_cuda()
    if not (args.prepare_only or args.smoke_only or args.benchmark_steps):
        # Do not silently mix protocols across separately launched folds.
        for fold in FOLD_NAMES:
            info = find_run_info(args.run_root / fold / args.model)
            if info.is_file():
                check_protocol(info, config, args)
    for fold in args.folds:
        process_fold(fold, args, config)


if __name__ == "__main__":
    main()
