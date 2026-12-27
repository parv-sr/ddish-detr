"""Keep provenance sidecars outside Experiment 02's minimal artifact directory."""

from pathlib import Path


def run_info_path(run_dir: Path, *, legacy: bool = False) -> Path:
    if legacy:
        return run_dir / "run.json"
    return run_dir.parent / ".metadata" / f"{run_dir.name}.json"


def find_run_info(run_dir: Path) -> Path:
    path = run_info_path(run_dir)
    return path if path.is_file() else run_info_path(run_dir, legacy=True)
