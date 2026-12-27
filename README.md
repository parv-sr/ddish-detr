# D-DISH Detection Transformers

Detection-only Transformer baselines for **dual in situ hybridization (D-DISH) breast-cancer microscopy**, developed alongside [ddish-yolo11](https://github.com/parv-sr/ddish-yolo11). The current objective is to compare pretrained DETR detectors and YOLO11 variants on the same subject-held-out nucleus-crop dataset, with a reproducible evaluation protocol.

## Project status

| Experiment | Dataset and purpose | Status |
| --- | --- | --- |
| [01 — Original baselines](experiments/experiment_01_baselines/README.md) | 900 patches, three classes, random 720/180 split | Historical; retained for reproducibility |
| [02 — Large dataset](experiments/experiment_02_large_dataset/README.md) | 15,579 nucleus crops, four classes, five subject-held-out folds | Current baseline protocol; GPU runs pending |
| [03 — Diagnostics](experiments/experiment_03_diagnostics/README.md) | Confidence sweeps, PR curves and visual error analysis | Separate opt-in workflow, deferred until baselines finish |

No nucleus segmentation targets exist in the new dataset. Self-supervised learning and architecture/resolution ablations are deferred. Do not compare results from Experiment 01 directly with Experiment 02: the dataset, label space and split protocol differ.

## Dataset

Place the original YOLO-format dataset at data/YOLO_TRAIN_DATA:

~~~text
data/YOLO_TRAIN_DATA/
├── 50217_SK/
│   ├── images/
│   ├── labels/
│   └── data.yaml
├── 502452_SJ/
├── 502459_SJ/
├── 6291_SJ/
└── 6888_SJ/
~~~

Each of the five subject folders has the same structure. Images are RGB nucleus crops of variable dimensions and aspect ratios, not fixed 256 × 256 patches. Label rows are normalized YOLO bounding boxes (class, center x, center y, width, height). The five original YAMLs define six source IDs.

| Subject | Crops | Originally empty labels | Black | Pink | Fusion | Cluster3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50217_SK | 3446 | 1542 | 3031 | 2559 | 593 | 194 |
| 502452_SJ | 2425 | 962 | 3731 | 3950 | 773 | 46 |
| 502459_SJ | 3947 | 1755 | 4454 | 4160 | 873 | 6 |
| 6291_SJ | 2939 | 482 | 6462 | 3520 | 891 | 34 |
| 6888_SJ | 2822 | 782 | 6048 | 3882 | 878 | 40 |
| **Total** | **15579** | **5523** | **23726** | **18071** | **4008** | **320** |

The source has 46,145 annotations; Experiment 02 retains 46,125 using the following mapping:

| Source ID | Detector ID | Class |
| ---: | ---: | --- |
| 5 | 0 | HER2 (black) |
| 4 | 1 | Chr17 (pink) |
| 3 | 2 | Fusion |
| 0 | 3 | HER2_cluster3 |
| 1 | — | HER2_cluster6 (omit 20 annotations) |
| 2 | — | HER2_cluster12 (omit; no annotations present) |

All images and original empty-label examples are retained. Omitted objects are treated as background, not ignored regions; crops with only omitted annotations become empty for this task. The loader validates source mapping and image-label correspondence, converts boxes to pixel-space COCO xywh and records boundary clipping. It never modifies source files. Generated COCO datasets, source data and model outputs are Git-ignored.

## Five-fold protocol

Experiment 02 runs **all five leave-one-subject-out (LOSO) folds sequentially** by default. In each fold:

1. Reserve the designated subject for final testing.
2. From the other four subjects, reserve approximately 10% of source-field groups within each subject for internal validation; train on the rest.
3. Initialize independently from the official COCO-pretrained checkpoint; use internal validation for best-checkpoint selection.
4. Evaluate the best checkpoint on the held-out subject once using the shared detector evaluator.

The source-field group is the filename prefix before __nucleus_. The grouping assumption should be confirmed with the dataset owner. Sorted group names, a single Python RNG per partition and seed 42 match the current YOLO Experiment 10 partitioning algorithm. The 10% is a fraction of groups, not images. Matching splits alone do not make the existing six-class YOLO results directly comparable to these four-class results; the four-class YOLO experiment must use the same task definition and split membership.

Each generated fold has train, valid and test COCO directories plus manifest.json with relative image membership, source fingerprints, class mapping and counts. All folds share the same protocol. Neither checkpoint selection nor threshold tuning may use the held-out test subject.

## Models and defaults

| Model argument | Official COCO checkpoint | Implementation | Input size | Best checkpoint criterion |
| --- | --- | --- | --- | --- |
| rtdetrv2_s | [PekingU/rtdetr_v2_r18vd](https://huggingface.co/PekingU/rtdetr_v2_r18vd) | Hugging Face Transformers | 640 × 640 | Internal validation loss |
| rfdetr_small | [rf-detr-small.pth](https://github.com/roboflow/rf-detr) | Official RF-DETR package | 512 × 512 | Native validation mAP |

The four-class detection heads are adapted to the target label space. No architectural changes are made. RT-DETRv2 uses the pretrained image processor, training-only color-preserving flips/quarter-turn rotations (including rectangular images), AdamW with weight decay 1e-4, cosine annealing and FP16 AMP. RF-DETR uses its native training procedure and augmentation. Native input sizes are retained from Experiment 01; changing resolution or preprocessing is a separate controlled experiment.

Both model configurations specify up to 200 epochs, learning rate 1e-4, workers 0, early stopping patience 30 and min_delta 0.001. RT-DETRv2 defaults to batch size 4 in Experiment 02; RF-DETR remains at batch size 2. See the model YAMLs in experiments/experiment_02_large_dataset/configs. These are DETR-specific defaults, not the YOLO hyperparameters.

## Installation and environment

Python 3.11, uv and CUDA-enabled PyTorch are required for training. For a fresh environment, install one model extra at a time:

~~~bash
uv sync --extra rtdetr
# Or in a separate environment:
uv sync --extra rfdetr
~~~

The extras conflict intentionally. On an existing GPU environment, avoid an unnecessary sync that could replace the working CUDA build. Verify the selected stack:

~~~bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available()); assert torch.cuda.is_available()"
uv run --no-sync python -m pytest -q
~~~

For RT-DETRv2, confirm transformers, scipy and safetensors are installed. The diagnostics and associated tests also require matplotlib. Install missing packages into the existing environment rather than replacing its CUDA PyTorch unnecessarily. Record the resolved dependencies, CUDA runtime, GPU and checkpoint identities for reproducibility.

## Run Experiment 02

From the repository root on the RTX 3060 server:

~~~bash
cd /home/parv/parv/ddish-detr
git switch main
git pull --ff-only origin main

# Confirm all five fold exports and class counts (CPU-only).
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --prepare-only

# One real GPU optimizer step, no training checkpoints.
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --folds 50217_SK --smoke-only

# Full five-fold baseline; use tmux for long SSH sessions.
set -o pipefail
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s 2>&1 | tee experiment_02_rtdetrv2_s.log
~~~

Resume the same protocol after interruption:

~~~bash
set -o pipefail
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --resume 2>&1 | tee -a experiment_02_rtdetrv2_s.log
~~~

The runner skips completed folds, resumes interrupted folds from their own checkpoint and initializes untouched folds independently. If an existing RT-DETRv2 run started with batch size 2, resume with --batch-size 2; use a fresh run root for a new batch-size-4 study. If outputs exist without a resumable checkpoint, inspect the partial run or use a fresh run root. Do not resume from a partial temporary file.

Use --folds SUBJECT [SUBJECT ...] for a subset, --dataset-root to override the source location, --data-root to override the COCO export root, or --run-root to override results. Other options include --epochs, --batch-size, --workers, --lr, --seed, --val-fraction, --log-every, --conf, --fixed-conf, --max-det and --skip-eval. Changing protocol settings requires a fresh run root; changing split settings requires a fresh data root as well. Earlier 20% validation exports are incompatible with the current 10% shared-RNG protocol. Use --model rfdetr_small with its own environment for the other detector; its native smoke run uses --epochs 1 --folds SUBJECT and a separate run root.

RT-DETRv2 prints one aligned row per completed epoch by default, with train/validation/best loss, learning rate, peak allocated GPU memory, epoch and cumulative training time, and estimated time remaining to the maximum epoch in the current fold (early stopping may finish earlier). Timing includes checkpoint writes. The same values are recorded in history.csv. Use --log-every N only for optional batch-level debugging.

## Optional RT-DETRv2 acceleration

See [accelerated training](docs/rtdetr_acceleration.md) for opt-in 256px input, fused AdamW, channels-last tensors, cuDNN benchmarking, TF32, supported SDPA and RAM image caching. A checkpoint-free benchmark measures training throughput before launching a new five-fold protocol. The native 640px defaults are unchanged; use a fresh run root and identical settings across folds.

## Evaluation and outputs

The shared evaluator uses confidence-ranked, class-wise greedy matching at IoU 0.50 for fixed-threshold precision, recall and F1 (confidence 0.25). AP uses 101-point interpolation at confidence floor 0.001 and IoU thresholds 0.50:0.05:0.95. At most 300 predictions per crop are retained; no DETR NMS is applied. Undefined AP for classes absent from a held-out fold is reported as null, and macro metrics average evaluable classes.

~~~text
runs/experiment_02_large_dataset/
├── 50217_SK/
│   ├── .metadata/rtdetrv2_s.json
│   └── rtdetrv2_s/
│       ├── best/
│       ├── last.pt
│       ├── history.csv
│       └── metrics.json
├── 502452_SJ/
├── 502459_SJ/
├── 6291_SJ/
├── 6888_SJ/
└── summary_rtdetrv2_s.json
~~~

Each model/fold output directory has two checkpoints, epoch history and one final held-out metrics JSON. The RT-DETRv2 best checkpoint is a Hugging Face model/processor directory; last.pt includes optimizer, scheduler and scaler states. RF-DETR publishes checkpoint_best_total.pth, last.ckpt and its native metrics history as history.csv; native scratch files are removed after successful publication. Provenance is kept in a sibling .metadata directory.

The JSON contains per-class ground-truth and TP/FP/FN counts, precision, recall, F1, AP50 and AP50-95 (map50_95 is a compatibility alias per class), plus macro metrics. A model-level summary JSON is produced only after all five fold reports exist, with equal-fold mean and sample standard deviation and per-class aggregates. No extra baseline CSV, confidence plots, prediction images or prediction dumps are produced.

## Experiment 03 — Deferred diagnostics

After completing baseline training, explicitly run [Experiment 03](experiments/experiment_03_diagnostics/README.md) for validation-only threshold sweeps, PR and confidence plots, raw predictions and visual comparisons. It loads existing checkpoints and writes to a separate run root. It is never called by Experiment 02. No threshold selection on held-out subjects.

## Historical experiment and verification

The original [Experiment 01](experiments/experiment_01_baselines/README.md) uses data/raw/<slide>/patches and initial_annotations/instances_default.json, three classes and the original random seed-42 split. Its training and evaluation commands remain available only for reproducibility.

The synthetic test suite and GitHub Actions cover source conversion, negative samples, rectangular augmentation, split parity, evaluator metrics, minimal output artifacts and five-fold aggregation. Real CUDA execution, RF-DETR native output integration and actual dataset preparation must be checked on the training server before launching full runs. If checkpoint writes fail, check df -h . and df -i . and filesystem quotas.

## References

- [RT-DETRv2 paper](https://arxiv.org/abs/2407.17140)
- [RF-DETR](https://github.com/roboflow/rf-detr) and [training reference](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/)
- [D-DISH YOLO11 comparison code](https://github.com/parv-sr/ddish-yolo11)
