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
remaining subject, 20% of source-field groups (filename prefix before
__nucleus_) are reserved for validation using sorted group names, Python
random.Random(seed).shuffle and seed 42. The fraction is of groups, not
individual images. No source field is shared by train and validation.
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

Prepare the first fold without a GPU:

~~~bash
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --held-out 50217_SK --prepare-only
~~~

One real optimizer-step smoke test (requires CUDA and pretrained weights):

~~~bash
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --held-out 50217_SK --smoke-only
~~~

Train the baseline:

~~~bash
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --held-out 50217_SK
~~~

The default is up to 200 epochs, batch size 2, patience 30, LR 0.0001,
workers 0. Override these explicitly if needed. Use --resume with the
identical configuration to resume an interrupted run. Validation is used
for checkpoint selection; the only final metrics.json reports the held-out
test subject with confidence 0.25, IoU 0.50, AP score floor 0.001,
maximum 300 predictions and no NMS.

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

Repeat for 502452_SJ, 502459_SJ, 6291_SJ and 6888_SJ for LOSO CV. For
RF-DETR use --model rfdetr_small in its separate dependency environment.
Its native test directory aliases internal validation; only the shared
evaluator reports independent held-out performance.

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
