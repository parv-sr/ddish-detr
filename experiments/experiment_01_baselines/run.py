"""Experiment 01: untouched COCO-pretrained RT-DETRv2-S and RF-DETR Small."""

import argparse
import json
from pathlib import Path

import yaml

from src.data.export_coco import prepare_dataset


MODELS = ("rtdetrv2_s", "rfdetr_small")
CONFIG_DIR = Path(__file__).parent / "configs"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/experiment_01"))
    parser.add_argument("--run-root", type=Path, default=Path("runs/experiment_01_baselines"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--log-every", type=int, default=30,
                        help="Report RT-DETRv2 losses and CUDA memory every N batches")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.resume and (args.prepare_only or args.smoke_only):
        raise ValueError("--resume cannot be combined with --prepare-only or --smoke-only")

    if args.smoke_only and args.model == "rfdetr_small":
        raise ValueError("Use --epochs 1 with RF-DETR for its native training smoke run")

    config_path = CONFIG_DIR / f"{args.model}.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    for arg, key in (("epochs", "epochs"), ("batch_size", "batch_size"),
                     ("workers", "workers"), ("lr", "lr")):
        value = getattr(args, arg)
        if value is not None:
            config[key] = value

    if config["epochs"] < 1 or config["batch_size"] < 1 or config["lr"] <= 0:
        raise ValueError("epochs, batch size and learning rate must be positive")
    if config["workers"] < 0:
        raise ValueError("workers cannot be negative")
    if args.log_every < 1:
        raise ValueError("--log-every must be >= 1")

    if not args.prepare_only:
        from src.training.common import check_cuda, set_seed

        check_cuda()
        set_seed(42)

    manifest = prepare_dataset(args.raw_root, args.data_dir)
    print("Train:", len(manifest["train"]["images"]),
          "| Validation:", len(manifest["valid"]["images"]))
    print("Objects by class:", manifest["valid"]["objects_per_class"])

    if args.prepare_only:
        print("Prepared COCO dataset:", args.data_dir)
        return

    if args.smoke_only:
        from src.training.rtdetrv2 import train

        train(args.data_dir, args.run_root / args.model, config,
              smoke_only=True, log_every=args.log_every)
        return

    from src.training.common import save_run_info

    run_dir = args.run_root / args.model
    save_run_info(run_dir, args.model, config, manifest, args.resume)

    if args.model == "rfdetr_small":
        from src.training.rfdetr import train
    else:
        from src.training.rtdetrv2 import train

    if args.model == "rtdetrv2_s":
        weights = train(args.data_dir, run_dir, config, resume=args.resume,
                        log_every=args.log_every)
    else:
        weights = train(args.data_dir, run_dir, config, resume=args.resume)
    print("Best checkpoint:", weights)

    if not args.skip_eval:
        from src.evaluation.evaluate import evaluate

        evaluate(args.model, weights, args.raw_root, run_dir / "evaluation_best")

    print("Experiment finished:", run_dir)


if __name__ == "__main__":
    main()
