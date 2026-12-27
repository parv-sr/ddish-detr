"""Opt-in post-training validation diagnostics, isolated from baseline artifacts."""

import argparse
from pathlib import Path

from experiments.experiment_03_diagnostics.evaluate import evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("rtdetrv2_s", "rfdetr_small"), required=True)
    parser.add_argument("--held-out", required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data/processed/experiment_02"))
    parser.add_argument("--baseline-root", type=Path,
                        default=Path("runs/experiment_02_large_dataset"))
    parser.add_argument("--output-root", type=Path, default=Path("runs/experiment_03_diagnostics"))
    parser.add_argument("--visualize", type=int, default=30)
    parser.add_argument("--fixed-conf", type=float, default=.25)
    args = parser.parse_args(argv)
    if Path(args.held_out).name != args.held_out or args.held_out in ("", ".", ".."):
        raise ValueError("held-out must be a subject directory name")
    baseline = args.baseline_root / args.held_out / args.model
    weights = baseline / ("best" if args.model == "rtdetrv2_s" else "checkpoint_best_total.pth")
    output = args.output_root / args.held_out / args.model
    baseline_root, output_root = args.baseline_root.resolve(), args.output_root.resolve()
    if (baseline_root == output_root or baseline_root in output_root.parents
            or output_root in baseline_root.parents):
        raise ValueError("Diagnostics must use a separate output root")
    result = evaluate(args.model, weights, output, fixed_conf=args.fixed_conf,
                      data_dir=args.data_root / args.held_out, visualize=args.visualize)
    # An index at the dedicated runs root directs readers to each report guide.
    output_root.mkdir(parents=True, exist_ok=True)
    guides = sorted(output_root.glob("*/*/README.md"))
    lines = ["# Experiment 03 diagnostic reports", "", "Validation-only reports:"]
    for guide in guides:
        relative = guide.relative_to(output_root).as_posix()
        lines.append(f"- [{guide.parent.parent.name} / {guide.parent.name}]({relative})")
    (output_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
