# RF-DETR Small: aligned single-fold protocol

Use the native RF-DETR 1.9/1.10 trainer. Same dataset, subject split, seed,
256px square size, four classes, 200 epochs, LR 1e-4, weight decay 1e-4,
cosine schedule, patience 30/min_delta .001, and final shared evaluator
as RT-DETR. Native EMA validation mAP selects the checkpoint; native
augmentation, layer-wise LR decay and grouped queries remain intact.
The ViT patch/window block is 16 x 2 = 32; 256 is legal. Fixed resolution
disables multiscale. Fused AdamW, FP16, TF32, cuDNN benchmark and pinned
memory/persistent workers use native settings. Do not pass RT-DETR-only
cache, SDPA or channels-last flags. Gradient accumulation explicitly
controls effective batch; e.g. microbatch 4 x 8 = 32. Effective batch does
not establish identical optimizer dynamics.

Use a separate RF-DETR environment. Verify CUDA and package versions:
~~~bash
uv run --no-sync python -c "import torch, importlib.metadata as m; from rfdetr import RFDETRSmall; from rfdetr.training import RFDETRModelModule; print(m.version('rfdetr'),torch.__version__,torch.cuda.is_available()); assert torch.cuda.is_available()"
~~~

Native smoke run (one epoch, separate output; no held-out evaluation):
~~~bash
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rfdetr_small --folds 50217_SK --imgsz 256 \
    --batch-size 4 --grad-accum-steps 8 --workers 4 \
    --fused-adamw --tf32 --cudnn-benchmark \
    --epochs 1 --skip-eval --run-root runs/rfdetr_smoke_256
~~~

Full run:
~~~bash
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rfdetr_small --folds 50217_SK --imgsz 256 \
    --batch-size 4 --grad-accum-steps 8 --workers 4 \
    --fused-adamw --tf32 --cudnn-benchmark \
    --run-root runs/experiment_02_rfdetr_small_256
~~~

The runner isolates native workspace and publishes best, last, native CSV
renamed history.csv, and the same shared held-out metrics.json. The CSV
has native RF-DETR columns, including losses and validation AP, not
identical RT-DETR loss columns. Native periodic archives are disabled
by putting the interval beyond the epoch budget, while last.ckpt updates
each epoch. Resume using identical settings and --resume. Evaluation
restores resolution using the saved protocol. The extra no-object output
slot is excluded from the foreground metrics. No threshold tuning/NMS.
