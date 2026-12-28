"""Fine-tune COCO-pretrained RT-DETRv2 with Hugging Face's detection loss."""

import csv
import math
import sys
from itertools import islice
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.coco import CocoDataset, collate_coco
from src.data.records import SIGNAL_NAMES
from src.models.rtdetrv2 import MODEL_ID, load_pretrained
from src.training.acceleration import configure_cuda, contiguous_state_dict
from src.training.epoch_log import (
    HISTORY_FIELDS, epoch_header, epoch_line, estimate, load_history,
)


def _loader(folder: Path, processor, batch_size: int, workers: int, augment: bool,
            cache_ram: bool = False, colour=None):
    if cache_ram and workers and sys.platform != "linux":
        raise RuntimeError("Shared RAM cache with workers requires Linux; use --workers 0")
    dataset = CocoDataset(folder, processor, augment=augment, cache_ram=cache_ram, colour=colour)
    if dataset.cache is not None:
        print(f"RAM cache {folder.name}: {len(dataset)} decoded crops, "
              f"{dataset.cache.nbytes / 2**20:.1f} MiB", flush=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=augment,
        num_workers=workers,
        collate_fn=collate_coco,
        pin_memory=True,
        persistent_workers=workers > 0,
        multiprocessing_context="fork" if cache_ram and workers else None,
    )


def _epoch(model, loader, optimizer, scaler, device, log_every: int = 0,
           channels_last: bool = False) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    images_seen = 0
    started = time.perf_counter()

    for batch_number, batch in enumerate(loader, start=1):
        pixels = batch["pixel_values"].to(
            device, non_blocking=True,
            memory_format=torch.channels_last if channels_last else torch.preserve_format,
        )
        labels = [
            {name: value.to(device) if isinstance(value, torch.Tensor) else value
             for name, value in item.items()}
            for item in batch["labels"]
        ]

        with torch.set_grad_enabled(training):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                result = model(pixel_values=pixels, labels=labels)
                loss = result.loss

            # One scalar synchronization, rather than a second .item() after backward.
            batch_loss = loss.detach().float().item()
            if not math.isfinite(batch_loss):
                raise RuntimeError("Non-finite RT-DETRv2 loss")

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()

        total += batch_loss * pixels.shape[0]
        images_seen += pixels.shape[0]

        if log_every and (batch_number == 1 or batch_number % log_every == 0
                          or batch_number == len(loader)):
            stage = "train" if training else "valid"
            seconds = time.perf_counter() - started
            allocated = torch.cuda.memory_allocated(device) / 2**30
            reserved = torch.cuda.memory_reserved(device) / 2**30

            print(
                f"  {stage} {batch_number:3d}/{len(loader)} | "
                f"batch loss {batch_loss:.4f} | avg loss {total / images_seen:.4f} | "
                f"{seconds:.1f}s | CUDA {allocated:.2f}/{reserved:.2f} GiB (alloc/reserved)",
                flush=True,
            )

    if not images_seen:
        raise RuntimeError("Empty RT-DETR loader")
    return total / images_seen


def _save_last(path: Path, model, optimizer, scheduler, scaler, epoch: int,
               best_val: float, bad_epochs: int) -> None:
    tmp = path.with_suffix(".tmp")
    free_gib = shutil.disk_usage(path.parent).free / 2**30

    try:
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_val": best_val,
            "bad_epochs": bad_epochs,
        }, tmp)
        tmp.replace(path)
    except (OSError, RuntimeError) as error:
        free_gib = shutil.disk_usage(path.parent).free / 2**30
        if tmp.exists():
            tmp.unlink()

        raise RuntimeError(
            f"Cannot save {path}: {error}. Free disk space: {free_gib:.2f} GiB. "
            "Check 'df -h .', 'df -i .', filesystem quota, and write permissions."
        ) from error


def train(data_dir: Path, run_dir: Path, config: dict,
          resume: bool = False, smoke_only: bool = False,
          log_every: int = 0, benchmark_steps: int = 0,
          warmup_steps: int = 10) -> Path | None:
    if log_every < 0:
        raise ValueError("log_every must be nonnegative")

    if benchmark_steps < 0 or warmup_steps < 0 or (benchmark_steps and (resume or smoke_only)):
        raise ValueError("Invalid benchmark configuration")
    options = config.get("performance", {})
    channels_last = options.get("channels_last", False)
    cache_ram = options.get("cache_ram", False)
    configure_cuda(options)
    device = torch.device("cuda")
    variant = config.get("variant")
    if variant is not None:
        from src.models.point_rtdetr import build_variant
        processor, model = build_variant(
            config.get("class_names", SIGNAL_NAMES), config.get("pretrained", MODEL_ID),
            imgsz=options.get("imgsz", 256), sdpa=options.get("sdpa", False), **variant,
        )
    else:
        processor, model = load_pretrained(
            tuple(config.get("class_names", SIGNAL_NAMES)), config.get("pretrained", MODEL_ID),
            imgsz=options.get("imgsz"), sdpa=options.get("sdpa", False),
        )
    model.to(device)
    if channels_last:
        model.to(memory_format=torch.channels_last)
    print(f"RT-DETRv2 processor size={processor.size} | "
          f"attention={getattr(model.config, '_attn_implementation', None)} | "
          f"performance={options}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["lr"]), weight_decay=1e-4,
        **({"fused": True} if options.get("fused_adamw") else {}),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config["epochs"]), eta_min=float(config["lr"]) * 0.1
    )
    scaler = torch.amp.GradScaler("cuda")

    train_loader = _loader(data_dir / "train", processor, int(config["batch_size"]),
                           int(config["workers"]), augment=True, cache_ram=cache_ram, colour=config.get("colour"))
    valid_loader = _loader(data_dir / "valid", processor, int(config["batch_size"]),
                           int(config["workers"]), augment=False, cache_ram=cache_ram)

    if smoke_only:
        torch.cuda.reset_peak_memory_stats(device)
        batch = next(iter(train_loader))
        loss = _epoch(model, [batch], optimizer, scaler, device, channels_last=channels_last)
        print(f"RT-DETRv2 optimizer smoke step passed | batch={len(batch['pixel_values'])} | loss={loss:.4f}")
        with torch.no_grad():
            val = _epoch(model, [next(iter(valid_loader))], None, scaler, device,
                         channels_last=channels_last)
        print(f"Validation smoke loss={val:.4f} | CUDA peak allocated="
              f"{torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)
        return None

    if benchmark_steps:
        batch_size = int(config["batch_size"])
        if warmup_steps + benchmark_steps > len(train_loader.dataset) // batch_size:
            raise ValueError("Benchmark needs enough full training batches")
        iterator = iter(train_loader)
        if warmup_steps:
            _epoch(model, islice(iterator, warmup_steps), optimizer, scaler, device,
                   channels_last=channels_last)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        loss = _epoch(model, islice(iterator, benchmark_steps), optimizer, scaler, device,
                      channels_last=channels_last)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        images = benchmark_steps * batch_size
        print(f"BENCHMARK | steps={benchmark_steps} | images={images} | "
              f"time={seconds:.2f}s | {images / seconds:.2f} images/s | "
              f"{seconds / benchmark_steps * 1000:.1f} ms/step | "
              f"peak allocated={torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB | "
              f"loss={loss:.4f}", flush=True)
        return None

    last = run_dir / "last.pt"
    history = run_dir / "history.csv"
    best = run_dir / "best"
    start_epoch = 1
    best_val = float("inf")
    bad_epochs = 0
    durations = []

    if resume:
        if not last.is_file():
            raise FileNotFoundError(last)

        checkpoint = torch.load(last, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val = float(checkpoint["best_val"])
        bad_epochs = int(checkpoint["bad_epochs"])

        if not history.is_file():
            raise FileNotFoundError(f"Missing training history: {history}")

        durations = load_history(history, start_epoch - 1)

    if resume and bad_epochs >= int(config["patience"]):
        if not (best / "config.json").is_file():
            raise FileNotFoundError(f"Missing RT-DETRv2 best checkpoint: {best}")
        print("Training already early-stopped; reusing best checkpoint.", flush=True)
        return best

    epochs = int(config["epochs"])
    patience = int(config["patience"])
    print(f"RT-DETRv2 | batch={config['batch_size']} | epochs={epochs} | "
          "ETA to maximum epochs in this fold (early stopping may finish sooner)", flush=True)
    print(epoch_header(), flush=True)
    print("-" * len(epoch_header()), flush=True)

    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        train_loss = _epoch(model, train_loader, optimizer, scaler, device, log_every,
                            channels_last=channels_last)

        with torch.no_grad():
            val_loss = _epoch(model, valid_loader, None, scaler, device, log_every,
                              channels_last=channels_last)

        rate = scheduler.get_last_lr()[0]
        scheduler.step()

        improved = val_loss < best_val - float(config["min_delta"])
        if improved:
            best_val = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1

        peak_gib = torch.cuda.max_memory_allocated(device) / 2**30

        if improved:
            # Safetensors requires contiguous tensors, including channels-last weights.
            model.save_pretrained(
                str(best), safe_serialization=True,
                **({"state_dict": contiguous_state_dict(model)} if channels_last else {}),
            )
            processor.save_pretrained(str(best))

        _save_last(last, model, optimizer, scheduler, scaler,
                   epoch, best_val, bad_epochs)

        elapsed = time.perf_counter() - started
        durations.append(elapsed)
        cumulative = sum(durations)
        eta = estimate(durations, 0 if bad_epochs >= patience else epochs - epoch)
        with history.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
            if file.tell() == 0:
                writer.writeheader()

            writer.writerow({
                "epoch": epoch,
                "train_total": train_loss,
                "val_total": val_loss,
                "lr": rate,
                "seconds": round(elapsed, 1),
                "peak_allocated_gib": round(peak_gib, 3),
                "elapsed_seconds": round(cumulative, 1),
                "eta_seconds": round(eta, 1),
            })

        print(epoch_line(epoch, epochs, train_loss, val_loss, best_val, rate,
                         peak_gib, elapsed, cumulative, eta, improved,
                         bad_epochs, patience), flush=True)

        if bad_epochs >= int(config["patience"]):
            print("Validation loss early stopping.")
            break

    if not (best / "config.json").is_file():
        raise FileNotFoundError(f"Missing RT-DETRv2 best checkpoint: {best}")

    return best
