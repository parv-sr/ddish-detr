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


## Extended error analysis

For the accelerated 256px run, specify its baseline root and a fresh diagnostic
root, e.g. --baseline-root runs/experiment_02_rtdetrv2_256_accel_bs32
--output-root runs/experiment_03_rtdetrv2_256_bs32 --visualize 100.

In addition to raw predictions, the runner writes:
- prediction_errors.csv: confidence-ranked TP, duplicate, class error, localization,
  class+localization, background and missed-GT rows at the fixed threshold.
- image_errors.csv, error_breakdown.csv/json (JSON: error_summary.json),
  class_confusion.csv (high-IoU wrong-class FPs only), error_breakdown.png.
- image_counts.csv, count_summary.csv, count_comparison.png: per-crop class
  counts, MAE, RMSE, bias, exact count fraction, over/under-count frequencies.
- best_validation_thresholds.json: macro and per-class F1 optima on a
  .01-step confidence grid (including .001 and fixed confidence).
- nms_sweep.csv/json/png: class-aware NMS at .3/.5/.7/.9 versus no NMS,
  replaying cached predictions at the same AP floor and fixed confidence.
- galleries/: up to 40 examples per targeted category, three panels (GT,
  class-colored predictions, error-colored predictions + missed GT).
  Categories include duplicates, Fusion FP, empty-crop FP, class confusion,
  localization, overcount, FN, clean examples and highest FP counts.
  Filenames refer to the 1-based validation image index.

Error types are heuristics, not verified biological causes. At IoU >= .5,
a same-class unmatched GT takes priority, then already-matched GT (duplicate),
then wrong class. Weak IoU >= .1 is a localization-related error; otherwise
background. Gallery examples are ranked for diagnosis, not representative
prevalence estimates. Native baseline stays NMS-free. The NMS replay is
limited to predictions retained by the original score floor/max_det cap.
No inference on the held-out subject is used to choose thresholds or NMS.
