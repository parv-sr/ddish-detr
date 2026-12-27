# Experiment 02 — Large nucleus-crop dataset

The original 900-patch experiment is historical. All new baselines use
the five-subject YOLO-format dataset at data/YOLO_TRAIN_DATA. There are no
nucleus segmentation targets.

| Original YOLO ID | New detector ID | Class |
| --- | --- | --- |
| 5 | 0 | HER2 (black) |
| 4 | 1 | Chr17 (pink) |
| 3 | 2 | Fusion |
| 0 | 3 | HER2_cluster3 |
| 1, 2 | omitted | HER2_cluster6 / HER2_cluster12 |

All original images, including the 5,523 empty-label crops, are retained.
Images containing only omitted classes become background examples. Omitted
objects are not ignore regions. Source files are never modified. Bounding
boxes are converted from normalized center/width/height to pixel-space COCO
xywh, clipped at boundaries, and clipping is counted in the manifest.

## Splits and reproducibility

Each run holds out one subject exclusively for final testing. Within each
remaining subject, 10% of source-field groups (filename prefix before
__nucleus_) are reserved for validation using sorted group names and one shared Python
random.Random(seed) per partition, matching YOLO Experiment 10 (seed 42).
The fraction is of groups, not individual images. No source field is shared by train and validation.
The grouping assumption should be verified with the dataset owner.

The manifest records image membership, per-class counts, empty labels,
omitted labels, source content fingerprints and class mapping. Reuse the
manifest's relative image paths for the YOLO experiments. Do not select
hyperparameters or confidence thresholds on the test subject.

The native resolutions remain 640 (RT-DETRv2) and 512 (RF-DETR Small),
and the Experiment 01 training hyperparameters are retained. A resolution
change would be a separate ablation. Rectangular crops now support all
eight orientation transforms with boxes updated for each rotation.
RT-DETRv2 uses its original processor resize; RF-DETR uses native
augmentation. No architecture change or added NMS.

## Run from the repository root

Prepare all five folds without a GPU:

~~~bash
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --prepare-only
~~~

One real optimizer-step smoke test (requires CUDA and pretrained weights):

~~~bash
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --folds 50217_SK --smoke-only
~~~

Train all five folds sequentially:

~~~bash
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s
~~~

The default is up to 200 epochs, batch size 4 for RT-DETRv2 (2 for RF-DETR),
patience 30, LR 0.0001, workers 0. Override these explicitly if needed. Use --resume with the
identical configuration to resume an interrupted run (explicitly pass
--batch-size 2 for RT-DETRv2 runs already started at batch size 2). Validation is used
for checkpoint selection; the only final metrics.json reports the held-out
test subject with confidence 0.25, IoU 0.50, AP score floor 0.001,
maximum 300 predictions and no NMS.

RT-DETRv2 logs one row per completed epoch by default: losses, learning rate,
peak allocated GPU memory, epoch time, elapsed time, fold ETA and best/stale
status. ETA uses the last five epoch durations and assumes the maximum epoch
budget; early stopping can shorten it. Batch debug logs are opt-in via
--log-every N.

Each completed RT-DETRv2 run contains only best/ (one model checkpoint
plus its processor/config), last.pt, history.csv and metrics.json.
RF-DETR publishes checkpoint_best_total.pth, last.ckpt, history.csv
(the native metrics.csv), and metrics.json. Its native scratch workspace
is retained only for interrupted runs and removed after successful publication.
Run provenance is stored separately in the fold's .metadata/ directory.
Per-class AP50-95 is reported as ap50_95 (map50_95 is retained as a compatible
alias); macro map50_95 averages evaluable classes.

Data: data/processed/experiment_02/50217_SK/
Runs: runs/experiment_02_large_dataset/50217_SK/rtdetrv2_s/

Use --folds 502452_SJ to run a particular fold, or --folds with several
subject IDs. --held-out is a backward-compatible single-fold alias.
--dataset-root overrides the input path (alias: --raw-root).
With --resume, completed folds are skipped, interrupted folds resume their
own checkpoint and untouched folds start independently. Changing the
protocol requires a fresh --run-root and, for split changes, --data-root.
After all five held-out reports exist, summary_rtdetrv2_s.json is written
at the run root with equal-fold mean and sample standard deviation (plus
per-class statistics); no extra per-fold files are created.

For RF-DETR use --model rfdetr_small in its separate dependency environment.
Its native test directory aliases internal validation; only the shared
evaluator reports independent held-out performance.

## Optional accelerated RT-DETRv2 configuration

See [acceleration and benchmarking](../../docs/rtdetr_acceleration.md) for the opt-in 256px protocol, CUDA flags and RAM caching. Default native resolution is unchanged. Accelerated runs require a fresh run root.

## Post-training diagnostics

Not part of baseline runs. See [Experiment 03](../experiment_03_diagnostics/README.md)
for the optional validation confidence sweep and visualization workflow.

## Validation

~~~bash
uv run --no-sync python -m pytest -q
~~~

Synthetic tests exercise conversion, negative samples, source integrity,
group leakage, rectangular augmentations, manifest-aware evaluation and
diagnostic outputs. Actual CUDA training and model-library integration
require a server smoke test before launching a full run.
