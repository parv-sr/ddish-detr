# RT-DETRv2 standardized boxes — HBCH to SNG

Same reverse-site split and native baseline architecture, losses, seed and augmentations. Only GT box geometry changes: pooled median square-root area from training boxes; same centre and class, symmetric edge shrink.

Run: `uv run --no-sync python -m experiments.experiment_08_standard_boxes.run`

Use `--smoke-only` first if desired; `--resume` for interrupted training. Defaults match the previous RT-DETRv2 baseline (256px, batch 32, 4 workers, all six acceleration flags, 200 epochs, patience 30, lr 1e-4).

Output: `runs/rtdetrv2_standardized_boxes_hbch_to_sng/`. One metrics.json contains train/valid/test, each with original and standardized GT metrics (same predictions). Exactly five seed-42 randomly sampled test overlays against original GT. No signal-counting MAE/bias, prediction dumps, per-split metrics or per-image count files. Detection TP/FP/FN remain for precision and recall. Checkpoints and training history retained for resume. Existing experiments unchanged.
