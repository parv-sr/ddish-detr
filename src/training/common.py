"""Shared reproducibility and CUDA checks for the baseline runs."""

import json
import random
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

from src.run_metadata import find_run_info, run_info_path


def check_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Refusing to start a full detector training run on CPU. "
            "Check the CUDA-enabled PyTorch installation."
        )

    print("CUDA:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA runtime:", torch.version.cuda)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_run_info(run_dir: Path, model: str, config: dict,
                  manifest: dict, resume: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    legacy = not manifest.get("dataset")
    path = (find_run_info(run_dir) if resume and not legacy
            else run_info_path(run_dir, legacy=legacy))

    packages = {}
    for name in ("numpy", "pillow", "pyyaml", "torch", "torchvision",
                 "transformers", "rfdetr"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue

    git = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )

    info = {
        "python": sys.version,
        "packages": packages,
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "model": model,
        "config": config,
        "manifest": manifest,
        "seed": manifest["seed"],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
    }

    if resume:
        if not path.is_file():
            raise FileNotFoundError(f"Cannot resume without {path}")

        old = json.loads(path.read_text(encoding="utf-8"))
        if {k: old[k] for k in ("model", "config", "manifest", "seed")} != {
            k: info[k] for k in ("model", "config", "manifest", "seed")
        }:
            raise ValueError("Run configuration or dataset changed since the checkpoint")
        return

    if path.exists() or any(run_dir.iterdir()):
        raise FileExistsError(
            f"Run directory is not empty: {run_dir}. Use --resume or --run-root."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
