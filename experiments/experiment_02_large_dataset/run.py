"""Experiment 02: four-class, subject-held-out nucleus crop baselines."""

import argparse
from pathlib import Path

import yaml

from src.data.nuclei import CLASS_NAMES, prepare_nuclei


MODELS = ("rtdetrv2_s", "rfdetr_small")
CONFIG_DIR = Path(__file__).parent / "configs"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--held-out", required=True, help="Subject directory reserved for test")
    parser.add_argument("--raw-root", type=Path, default=Path("data/YOLO_TRAIN_DATA"))
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/experiment_02"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/experiment_02_large_dataset"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.resume and (args.prepare_only or args.smoke_only):
        raise ValueError("--resume cannot be combined with preparation or smoke mode")
    if args.prepare_only and args.smoke_only:
        raise ValueError("Choose --prepare-only or --smoke-only, not both")
    if args.smoke_only and args.model == "rfdetr_small":
        raise ValueError("Use --epochs 1 with RF-DETR for its native smoke run")
    if Path(args.held_out).name != args.held_out or args.held_out in ("", ".", ".."):
        raise ValueError("held-out must be a subject directory name")
    config = yaml.safe_load((CONFIG_DIR / f"{args.model}.yaml").read_text())
    for key in ("epochs", "batch_size", "workers", "lr"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    config["class_names"] = list(CLASS_NAMES)
    if (config["epochs"] < 1 or config["batch_size"] < 1 or config["lr"] <= 0
            or config["workers"] < 0 or args.log_every < 1):
        raise ValueError("Invalid training configuration")
    if not 0 < args.val_fraction < 1:
        raise ValueError("val-fraction must be between 0 and 1")
    if not args.prepare_only:
        from src.training.common import check_cuda, set_seed

        check_cuda()
        set_seed(args.seed)

    data_dir = args.data_root / args.held_out
    manifest = prepare_nuclei(args.raw_root, data_dir, args.held_out,
                              args.seed, args.val_fraction)
    print("Class order:", manifest["classes"], flush=True)
    for name in ("train", "valid", "test"):
        split = manifest[name]
        print(f"{name}: {len(split['images'])} images; "
              f"subjects={split['subjects']}; objects={split['objects_per_class']}; "
              f"empty={split['empty_images']}; clipped={split['clipped_boxes']}", flush=True)
    if args.prepare_only:
        print("Prepared COCO dataset:", data_dir)
        return

    run_dir = args.run_root / args.held_out / args.model
    if args.smoke_only:
        from src.training.rtdetrv2 import train

        train(data_dir, run_dir, config, smoke_only=True, log_every=args.log_every)
        return

    from src.training.common import save_run_info

    save_run_info(run_dir, args.model, config, manifest, args.resume)
    if args.model == "rtdetrv2_s":
        from src.training.rtdetrv2 import train

        weights = train(data_dir, run_dir, config, resume=args.resume, log_every=args.log_every)
    else:
        from src.training.rfdetr import train

        weights = train(data_dir, run_dir, config, resume=args.resume)
    print("Best checkpoint:", weights, flush=True)

    if not args.skip_eval:
        from src.evaluation.evaluate import evaluate

        # Validation loss/native mAP selects the checkpoint. Only the independent
        # held-out subject receives a final baseline metrics.json.
        evaluate(args.model, weights, args.raw_root, run_dir,
                 data_dir=data_dir, eval_split="test")
    print("Experiment finished:", run_dir, flush=True)


if __name__ == "__main__":
    main()
