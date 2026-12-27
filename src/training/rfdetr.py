"""Run RF-DETR's official fine-tuning procedure on our generated COCO data."""

import json
import shutil
from pathlib import Path

from src.models.rfdetr import load_model
from src.training.rfdetr_options import model_options, train_options


def train(data_dir: Path, run_dir: Path, config: dict, resume: bool = False) -> Path:
    options = config.get("performance", {})
    if options:
        from src.training.acceleration import configure_cuda
        configure_cuda(options)
    last = run_dir / "last.ckpt"

    # Never expose the held-out subject to the native training/eval loop.
    # Native RF-DETR versions may require a test directory; use the internal
    # validation set for that native report, not our independent test.
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    native_dir = data_dir
    native_output = run_dir
    minimal = bool(manifest.get("dataset"))
    if minimal:
        # Native RF-DETR creates periodic checkpoints and ancillary reports.
        # Keep them in a separate resumable workspace, not the baseline folder.
        native_output = run_dir.parent / ".native" / run_dir.name
        published = [run_dir / name for name in
                     ("last.ckpt", "checkpoint_best_total.pth", "history.csv")]
        if resume and not native_output.exists() and all(p.is_file() for p in published):
            return published[1]
        native_output.mkdir(parents=True, exist_ok=True)
        last = native_output / "last.ckpt"
        native_dir = native_output / "native_data"
        native_dir.mkdir(parents=True, exist_ok=True)
        for name, source in (("train", "train"), ("valid", "valid"), ("test", "valid")):
            link = native_dir / name
            target = (data_dir / source).resolve()
            if link.is_symlink():
                if link.resolve() != target:
                    raise ValueError(f"Native dataset link changed: {link}")
            elif link.exists():
                raise FileExistsError(link)
            else:
                link.symlink_to(target, target_is_directory=True)

    if resume and not last.is_file():
        raise FileNotFoundError(f"No resumable RF-DETR checkpoint: {last}")

    model = load_model(**model_options(options))
    if options:
        print(f"RF-DETR resolution={model.model_config.resolution} | "
              f"effective batch={int(config['batch_size']) * options.get('grad_accum_steps', 1)} | "
              f"performance={options}", flush=True)

    kwargs = {
        "dataset_dir": str(native_dir.resolve()),
        "output_dir": str(native_output.resolve()),
        "epochs": int(config["epochs"]),
        "batch_size": int(config["batch_size"]),
        "lr": float(config["lr"]),
        "num_workers": int(config["workers"]),
        "early_stopping": True,
        "early_stopping_patience": int(config["patience"]),
        "early_stopping_min_delta": float(config["min_delta"]),
        "skip_best_epochs": 1 if int(config["epochs"]) > 1 else 0,
        "eval_max_dets": 300,
        "tensorboard": False,
        "wandb": False,
    }

    kwargs.update(train_options(options, config))
    if resume:
        kwargs["resume"] = str(last.resolve())

    model.train(**kwargs)

    best = native_output / "checkpoint_best_total.pth"
    if not best.is_file():
        raise FileNotFoundError(
            f"RF-DETR finished but did not write a best checkpoint: {best}"
        )

    if minimal:
        history = native_output / "metrics.csv"
        if not history.is_file() or not last.is_file():
            raise FileNotFoundError("RF-DETR did not produce its native metrics.csv or last.ckpt")
        for source, name in ((last, "last.ckpt"), (best, "checkpoint_best_total.pth"),
                             (history, "history.csv")):
            target = run_dir / name
            tmp = target.with_name(f".{name}.tmp")
            shutil.copy2(source, tmp)
            tmp.replace(target)
        # A failed/interrupted run leaves its native workspace intact for resume.
        # A completed run needs only its two checkpoints and history.
        shutil.rmtree(native_output)
        best = run_dir / "checkpoint_best_total.pth"

    return best
