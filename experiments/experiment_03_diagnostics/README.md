# Experiment 03 — Extended validation diagnostics

Standalone evaluator; baseline training/evaluation modules are unchanged.
One inference pass over internal validation using the saved checkpoint and
processor. Never tunes on held-out test data.

~~~bash
uv run --no-sync python -m experiments.experiment_03_diagnostics.run \
    --model rtdetrv2_s --held-out 50217_SK \
    --baseline-root runs/experiment_02_rtdetrv2_256_accel_bs32 \
    --output-root runs/experiment_03_rtdetrv2_256_bs32 \
    --fixed-conf .25 --visualize 100
~~~

Use a fresh output root under runs/. Each report contains README.md with a
file-by-file interpretation guide, and the root README links to its reports.
The extended artifacts include raw predictions, confidence/PR curves,
FP/FN attribution, targeted galleries, class-aware NMS replay and count
errors. Thresholds and NMS are diagnostic only; baseline metrics are unchanged.
Matplotlib is required.
