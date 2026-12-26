# Experiment 01 — Pretrained baselines

Fine-tune RF-DETR Small (512px) and RT-DETRv2-R18 (640px) on the original 900 D-DISH patches. Random 720/180 split, seed 42, three signal classes. No nucleus segmentation or architecture changes.

Run from the repository root:

~~~bash
uv run --no-sync python -m experiments.experiment_01_baselines.run --model rtdetrv2_s
uv run --no-sync python -m experiments.experiment_01_baselines.run --model rfdetr_small
~~~

Both use up to 200 epochs, batch size 2, and patience 30. RT-DETRv2 chooses the lowest validation loss; RF-DETR uses its native validation mAP for checkpoint selection. The shared evaluator reports YOLO-compatible detection metrics. See the root README for setup and resume commands.
