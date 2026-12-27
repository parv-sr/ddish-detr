"""Run RF-DETR's official fine-tuning procedure on our generated COCO data."""

import json
from pathlib import Path

from src.models.rfdetr import load_model


def train(data_dir: Path, run_dir: Path, config: dict, resume: bool = False) -> Path:
    model = load_model()
    last = run_dir / "last.ckpt"

    # Never expose the held-out subject to the native training/eval loop.
    # Native RF-DETR versions may require a test directory; use the internal
    # validation set for that native report, not our independent test.
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    native_dir = data_dir
    if manifest.get("dataset"):
        native_dir = run_dir / "native_data"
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

    kwargs = {
        "dataset_dir": str(native_dir.resolve()),
        "output_dir": str(run_dir.resolve()),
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

    if resume:
        kwargs["resume"] = str(last.resolve())

    model.train(**kwargs)

    best = run_dir / "checkpoint_best_total.pth"
    if not best.is_file():
        raise FileNotFoundError(
            f"RF-DETR finished but did not write a best checkpoint: {best}"
        )

    return best
