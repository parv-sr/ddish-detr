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
identical configuration to resume a run. The runner evaluates both
internal validation and held-out test with confidence 0.25, IoU 0.50,
AP score floor 0.001, maximum 300 predictions and no NMS.

Data: data/processed/experiment_02/50217_SK/
Runs: runs/experiment_02_large_dataset/50217_SK/rtdetrv2_s/

Repeat for 502452_SJ, 502459_SJ, 6291_SJ and 6888_SJ for LOSO CV. For
RF-DETR use --model rfdetr_small in its separate dependency environment.
Its native test directory aliases internal validation; only the shared
evaluator reports independent held-out performance.

## Confidence sweep and visual inspection (after baseline)

Install matplotlib in the existing model environment if not installed;
avoid replacing CUDA PyTorch. Run on internal validation:

~~~bash
uv run --no-sync python -m src.evaluation.evaluate \
    --model rtdetrv2_s \
    --weights runs/experiment_02_large_dataset/50217_SK/rtdetrv2_s/best \
    --data-dir data/processed/experiment_02/50217_SK \
    --eval-split valid \
    --diagnostics --visualize 30 \
    --output-dir runs/experiment_02_large_dataset/50217_SK/rtdetrv2_s/diagnostics_valid
~~~

Outputs: metrics.json, signals.csv, predictions.jsonl, confidence_sweep.csv
and JSON, precision_recall.csv and PNG, precision/recall/F1 confidence plots,
and deterministic side-by-side ground truth and prediction images at the
chosen fixed confidence. Inference runs once. Curves group tied scores.
Threshold selection is validation-only; diagnostics are blocked on test.
After selecting a threshold, evaluate test with --fixed-conf VALUE,
--eval-split test and a fresh --output-dir. AP remains independent of the
fixed operating threshold (subject to score floor and max detections).

## Validation

~~~bash
uv run --no-sync python -m pytest -q
~~~

Synthetic tests exercise conversion, negative samples, source integrity,
group leakage, rectangular augmentations, manifest-aware evaluation and
diagnostic outputs. Actual CUDA training and model-library integration
require a server smoke test before launching a full run.
