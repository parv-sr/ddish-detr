# RT-DETRv2 accelerated protocol (Experiment 02)

Opt-in only. Keep the 640px baseline and its run root unchanged. All flags
that change training or data loading are included in per-fold provenance.
An accelerated study requires a new run root; resume with the same flags.
The COCO exports and five subject partitions are unchanged.

## Options

| Flag | Behaviour |
| --- | --- |
| --imgsz 256 | Set square processor resize; saved with best checkpoint. Reject incompatible fixed anchors/eval size or insufficient feature tokens. |
| --fused-adamw | PyTorch fused optimizer; fails if unsupported. |
| --channels-last | Channels-last model and input tensors; contiguous best-weight serialization. |
| --cudnn-benchmark | cuDNN convolution algorithm tuning. |
| --tf32 | High FP32 matmul precision and cuDNN TF32. |
| --sdpa | Explicit SDPA self-attention if supported by installed RT-DETRv2, with eager retained for its convolution-only ResNet backbone. Does not replace deformable attention. |
| --cache-ram | Cache native decoded RGB bytes per training/validation dataset; preserve random augmentation and original processor semantics. |
| --benchmark-steps N | Single-fold timed training steps after warmup; no checkpoints, history, evaluation or run metadata. |
| --warmup-steps N | Warmup optimizer steps before timed benchmark (default 10). |

Caching uses immutable native-resolution pixel buffers inherited copy-on-write
by Linux forked workers. It avoids repeated PNG decoding but does not cache
resized FP32 tensors, remove preprocessing, or share caches across folds.
The existing pinned-memory and nonblocking tensor copies are preserved.
FP16 AMP, model loss, matching, augmentation and evaluation are unchanged.

The source checkpoint uses strides 8/16/32 with dynamic anchors; a 256px
input supplies 1,344 locations for 300 object queries. Runtime validation
and accuracy checks are still required. Smaller inputs may change tiny-signal
accuracy; do not assume equal convergence or performance.

## RTX 3060: smoke and throughput

Stop any other training process before benchmarking. From the repository root:

~~~bash
# Check the installed model support. SDPA is optional; omit it consistently
# if False, or if the actual SDPA smoke test fails.
uv run --no-sync python -c "from transformers import RTDetrV2ForObjectDetection as M; print('SDPA supported:', getattr(M, '_supports_sdpa', False))"

ACCEL=(--imgsz 256 --fused-adamw --channels-last --cudnn-benchmark --tf32 --cache-ram)
# Append only if supported:
# ACCEL+=(--sdpa)

uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --folds 50217_SK --batch-size 16 --workers 4 \
    "${ACCEL[@]}" --smoke-only

# Optional reference at the current 640px protocol:
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --folds 50217_SK --batch-size 16 --workers 4 \
    --benchmark-steps 100 --warmup-steps 10

# Accelerated comparison:
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --folds 50217_SK --batch-size 16 --workers 4 \
    "${ACCEL[@]}" --benchmark-steps 100 --warmup-steps 10
~~~

Benchmark output includes images/s, ms/step, peak allocated GPU memory
and loss. It measures training only, excludes cache construction, initial
warmup, validation and checkpoint writes, and does not claim a convergence
speedup. Smoke mode runs both a training step and validation forward pass.
The benchmark starts from pretrained weights each time.

## Full experiment

~~~bash
set -o pipefail
uv run --no-sync python -m experiments.experiment_02_large_dataset.run \
    --model rtdetrv2_s --batch-size 16 --workers 4 "${ACCEL[@]}" \
    --run-root runs/experiment_02_rtdetrv2_256_accel \
    2>&1 | tee experiment_02_rtdetrv2_256_accel.log
~~~

Run all five folds by default. Add --resume with identical settings after
an interruption. Use a separate run root if any protocol flags change.
Inspect the first fold's epoch timings and validation loss before committing
further GPU time. A throughput gain alone does not establish accuracy parity.

If acceleration is insufficient, profile the new pipeline before attempting
torch.compile, CUDA-stream prefetching, custom deformable-attention kernels
or a GPU Hungarian matcher. These are intentionally not implemented here.
