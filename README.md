# D-DISH Detection Transformers

Reproducible detection-only Transformer baselines for **D-DISH breast-cancer microscopy**. We fine-tune official COCO-pretrained **RT-DETRv2-R18** (PekingU) and **RF-DETR Small** (Roboflow) to localize three gene-signal categories. No model architecture changes are made in Experiment 01.

## Current workflow: Experiment 02 (15,579 nucleus crops)

All new experiments use the subject-organized YOLO dataset at
`data/YOLO_TRAIN_DATA/<subject>/{images,labels,data.yaml}`.
Do not modify or commit source images/labels. The legacy 900-patch
Experiment 01 instructions below remain solely for historical reproducibility.

See [Experiment 02](experiments/experiment_02_large_dataset/README.md) for
four-class mapping, deterministic subject-held-out splits, server commands,
and the minimal baseline artifact layout. Optional confidence diagnostics live in
[Experiment 03](experiments/experiment_03_diagnostics/README.md), not baseline runs.

## Models

| Baseline | Pretraining | Training implementation | Native resolution |
| --- | --- | --- | --- |
| RT-DETRv2-S | [PekingU/rtdetr_v2_r18vd](https://huggingface.co/PekingU/rtdetr_v2_r18vd) | Hugging Face Transformers | 640 × 640 |
| RF-DETR Small | [rf-detr-small.pth](https://github.com/roboflow/rf-detr) | Official RF-DETR package | 512 × 512 |

Both checkpoints are COCO-pretrained. The detector classification head is adapted to Fusion, Chr17 (pink), and HER2 (black), indexed **0, 1, 2**. Nuclei and sparse cluster/exclude annotations are not used for Experiment 01.

## Dataset

Put the original dataset under the unchanged CVAT/COCO structure:

~~~text
data/raw/
├── 503610SL-SNG/
│   ├── patches/
│   └── initial_annotations/instances_default.json
├── 503674SL-SNG/
│   ├── patches/
│   └── initial_annotations/instances_default.json
└── 503763SL-SNG/
    ├── patches/
    └── initial_annotations/instances_default.json
~~~

Images and annotations are never modified under data/raw. Dataset preparation makes a separate COCO export in data/processed/experiment_01 with train and valid directories plus a source-annotation manifest. It reproduces the **same random 720/180 split, seed 42**, as ddish-yolo11 (not a grouped independent-slide validation). Reused exports are checked against the original annotation hashes and validation membership.

## Installation

Python **3.11**, uv, and a working CUDA-enabled PyTorch installation are required for training. Install **one model stack at a time**:

~~~bash
uv sync --extra rtdetr
# Or, in a separate virtual environment:
uv sync --extra rfdetr
~~~

Verify CUDA before launching:

~~~bash
uv run --no-sync python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
~~~

If CUDA is False, replace the CPU PyTorch build with a CUDA wheel compatible with your NVIDIA driver using the [official PyTorch selector](https://pytorch.org/get-started/locally/), then keep using uv run --no-sync to avoid changing it. RT-DETRv2 and RF-DETR have different dependencies; use separate uv environments or reinstall the selected extra when switching. Resolve and commit an uv.lock for the platform used for the study; do not treat a floating resolver result as a permanent software specification.

## Experiment 01

Run from the repository root. Dataset preparation is automatic:

~~~bash
uv run --no-sync python -m experiments.experiment_01_baselines.run --model rtdetrv2_s
uv run --no-sync python -m experiments.experiment_01_baselines.run --model rfdetr_small
~~~

Options: --prepare-only exports data without a GPU; --smoke-only performs one RT-DETRv2 optimizer step without writing run checkpoints; --epochs 1 is the RF-DETR native smoke run. --batch-size 1 reduces GPU memory demand. --skip-eval skips final shared evaluation. RT-DETRv2 prints batch/average losses and CUDA memory every 30 batches; use --log-every 10 for more detail. Each epoch summary is printed before checkpoint writes.

Resume an interrupted run **with the same configuration**:

~~~bash
uv run --no-sync python -m experiments.experiment_01_baselines.run --model rtdetrv2_s --resume
uv run --no-sync python -m experiments.experiment_01_baselines.run --model rfdetr_small --resume
~~~

RT-DETRv2 writes last.pt, history.csv, and best/; RF-DETR writes last.ckpt and checkpoint_best_total.pth, along with its own training logs. Runs and all generated datasets are Git-ignored. The runner refuses CPU training and reusing a nonempty run directory without --resume.

If torch.save fails, check disk space and inodes with `df -h .` and `df -i .`. An incomplete first epoch has no valid last.pt: use a fresh --run-root once the storage issue is fixed; do not resume from a partial .tmp file.

## Evaluation

A common Python evaluator reports per-class and macro precision, recall, F1, AP50 and AP50–95, with the same greedy IoU matching and 101-point AP interpolation as the ddish-yolo11 repository. P/R/F1 use confidence 0.25; AP retains detections from confidence 0.001; IoU thresholds are 0.50–0.95; top 300 predictions per patch are retained. DETR predictions are **not passed through NMS**.

To re-evaluate a saved checkpoint:

~~~bash
uv run --no-sync python -m src.evaluation.evaluate --model rtdetrv2_s --weights runs/experiment_01_baselines/rtdetrv2_s/best --output-dir runs/experiment_01_baselines/rtdetrv2_s/evaluation_best
uv run --no-sync python -m src.evaluation.evaluate --model rfdetr_small --weights runs/experiment_01_baselines/rfdetr_small/checkpoint_best_total.pth --output-dir runs/experiment_01_baselines/rfdetr_small/evaluation_best
~~~

Results are saved to metrics.json and signals.csv. **Caveat:** these are detection-only models, while the YOLO11l reference was jointly trained with nucleus segmentation. Input resolutions, native augmentation and best-checkpoint selection differ; they must be documented when interpreting architectural comparisons. The patch-random split may also share source fields between training and validation, so results are not independent-slide generalization estimates.

## Reproducibility

The repository provides per-model YAML configurations, the data manifest, run.json, model checkpoints, and unit tests:

~~~bash
uv run --no-sync python -m pytest -q
~~~

The training runs require a real CUDA machine and the original 900 images; lightweight tests use synthetic fixtures. Preserve the resolved dependency lock, checkpoint identities, CUDA/PyTorch versions, and run configuration with published results.

## References

- [RT-DETRv2](https://arxiv.org/abs/2407.17140), [pretrained weights](https://huggingface.co/PekingU/rtdetr_v2_r18vd)
- [RF-DETR](https://github.com/roboflow/rf-detr), [training reference](https://rfdetr.roboflow.com/latest/learn/train/training-parameters/)
- [D-DISH YOLO11 comparison code](https://github.com/parv-sr/ddish-yolo11)
