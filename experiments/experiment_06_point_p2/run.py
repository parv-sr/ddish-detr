"""Independent P2, point-regression and colour ablation on existing exports."""
import argparse
import json
from pathlib import Path

from src.data.exported import read_exported
from src.run_metadata import find_run_info
from src.training.acceleration import OPTIONS, performance_options
from experiments.experiment_04_full_patches.diagnostics_core import diagnose


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", choices=("forward", "reverse"), default="reverse")
    p.add_argument("--p2", action="store_true")
    p.add_argument("--point-regression", action="store_true")
    p.add_argument("--colour-augment", action="store_true")
    p.add_argument("--brightness", nargs=2, type=float, default=[-5., 5.])
    p.add_argument("--saturation", nargs=2, type=float, default=[-10., 10.])
    p.add_argument("--hue-degrees", nargs=2, type=float, default=[-10., 5.])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--imgsz", type=int, choices=[256], default=256)
    p.add_argument("--log-every", type=int, default=0)
    p.add_argument("--smoke-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--visualize", type=int, default=12)
    p.add_argument("--run-root", type=Path, default=Path("runs/experiment_06_point_p2"))
    for opt in OPTIONS:
        p.add_argument("--"+opt.replace("_","-"), action="store_true")
    a = p.parse_args(argv)
    if min(a.batch_size, a.epochs, a.patience) < 1 or a.workers < 0 or a.lr <= 0 or a.visualize < 0:
        p.error("Invalid training settings")
    if sum((a.smoke_only, a.resume, a.eval_only)) > 1:
        p.error("Choose one mode")
    for lo, hi in (a.brightness, a.saturation, a.hue_degrees):
        if not -100 <= lo <= hi <= 100:
            p.error("Invalid colour range")
    if a.protocol == "reverse":
        data = Path("data/processed/experiment_05_reverse_site/503776_SNG")
        from experiments.experiment_05_reverse_site.prepare import prepare
    else:
        data = Path("data/processed/experiment_04_full_patches/6888_HBCH")
        from experiments.experiment_04_full_patches.prepare import prepare
    manifest = prepare(Path("data/full_patch_data").resolve(), data.resolve(), None)
    for split in ("train", "valid", "test"):
        _, records = read_exported(data, split)
        print(split, manifest[split]["subjects"], len(records), flush=True)
    name = ("p2" if a.p2 else "p3") + ("_point" if a.point_regression else "_box") + ("_colour" if a.colour_augment else "_geometry")
    run = a.run_root / a.protocol / name
    config = {"class_names": manifest["classes"], "pretrained": "PekingU/rtdetr_v2_r18vd",
              "epochs": a.epochs, "batch_size": a.batch_size, "workers": a.workers,
              "lr": a.lr, "patience": a.patience, "min_delta": .001,
              "performance": performance_options(a),
              "variant": {"p2": a.p2, "point": a.point_regression}}
    if a.colour_augment:
        config["colour"] = {"brightness": a.brightness, "saturation": a.saturation, "hue_degrees": a.hue_degrees}
    from src.training.common import check_cuda, save_run_info, set_seed
    from src.training.rtdetrv2 import train
    check_cuda()
    set_seed(42)
    if a.smoke_only:
        train(data, run, config, smoke_only=True, log_every=a.log_every)
        return
    info = find_run_info(run)
    if info.exists():
        saved = json.loads(info.read_text())
        if saved["config"] != config or saved["manifest"] != manifest:
            raise ValueError("Run settings changed; use a new --run-root")
        if not (a.resume or a.eval_only):
            raise FileExistsError("Run exists; use --resume or --eval-only")
    elif a.resume or a.eval_only:
        raise FileNotFoundError(info)
    else:
        save_run_info(run, "rtdetrv2_variant", config, manifest, resume=False)
    best = run / "best"
    if not a.eval_only:
        best = train(data, run, config, resume=a.resume, log_every=a.log_every)
    import torch
    from src.models.point_rtdetr import load_variant, predict_variant
    device = torch.device("cuda")
    processor, model = load_variant(best, device)
    for split in ("valid", "test"):
        _, records = read_exported(data, split)
        output = run / "diagnostics" / split
        report = diagnose(records, lambda path: predict_variant(model, processor, path, device),
                          output, a.visualize, point=a.point_regression)
        report.update(model="rtdetrv2_variant", eval_split=split, dataset=manifest["dataset"],
                      source_sha256_by_subject=manifest["source_sha256_by_subject"],
                      variant=config["variant"], colour=config.get("colour"),
                      weights=str(best), seed=42)
        (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print("Finished:", run, flush=True)


if __name__ == "__main__":
    main()
