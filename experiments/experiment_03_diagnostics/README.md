# Experiment 03 — Post-training diagnostics

This is a separate, opt-in experiment. Do not run it as part of Experiment 02.
It loads the completed baseline checkpoint and its exact exported split.
The confidence sweep uses internal validation only.

~~~bash
uv run --no-sync python -m experiments.experiment_03_diagnostics.run \
    --model rtdetrv2_s --held-out 50217_SK --visualize 30
~~~

Outputs are isolated under runs/experiment_03_diagnostics/<subject>/<model>/:
metrics.json, signals.csv, predictions.jsonl, confidence_sweep.csv/json,
precision_recall.csv/png, precision/recall/F1 confidence PNGs, and
side-by-side prediction images. Inference runs once. No baseline artifacts
are modified. Matplotlib is required for plots.

After selecting a threshold on validation, a separate explicit call to
src.evaluation.evaluate with --eval-split test --fixed-conf VALUE and an
output directory outside the baseline can measure the chosen threshold.
Do not tune using the held-out test subject.
