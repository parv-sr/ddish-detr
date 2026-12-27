"""Fine-tune COCO-pretrained RT-DETRv2 with Hugging Face's detection loss."""

import csv
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.coco import CocoDataset, collate_coco
from src.data.records import SIGNAL_NAMES
from src.models.rtdetrv2 import MODEL_ID, load_pretrained
from src.training.epoch_log import (
    HISTORY_FIELDS, epoch_header, epoch_line, estimate, load_history,
)


def _loader(folder: Path, processor, batch_size: int, workers: int, augment: bool):
    return DataLoader(
        CocoDataset(folder, processor, augment=augment),
        batch_size=batch_size,
        shuffle=augment,
        num_workers=workers,
        collate_fn=collate_coco,
        pin_memory=True,
        persistent_workers=workers > 0,
    )


def _epoch(model, loader, optimizer, scaler, device, log_every: int = 0) -> float:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    images_seen = 0
    started = time.perf_counter()

    for batch_number, batch in enumerate(loader, start=1):
        pixels = batch["pixel_values"].to(device, non_blocking=True)
        labels = [
            {name: value.to(device) if isinstance(value, torch.Tensor) else value
             for name, value in item.items()}
            for item in batch["labels"]
        ]

        with torch.set_grad_enabled(training):
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                result = model(pixel_values=pixels, labels=labels)
                loss = result.loss

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite RT-DETRv2 loss")

            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimizer)
                scaler.update()

        batch_loss = loss.detach().float().item()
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
          log_every: int = 0) -> Path | None:
    if log_every < 0:
        raise ValueError("log_every must be nonnegative")

    device = torch.device("cuda")
    processor, model = load_pretrained(
        tuple(config.get("class_names", SIGNAL_NAMES)), config.get("pretrained", MODEL_ID)
    )
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["lr"]), weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config["epochs"]), eta_min=float(config["lr"]) * 0.1
    )
    scaler = torch.amp.GradScaler("cuda")

    train_loader = _loader(data_dir / "train", processor, int(config["batch_size"]),
                           int(config["workers"]), augment=True)
    valid_loader = _loader(data_dir / "valid", processor, int(config["batch_size"]),
                           int(config["workers"]), augment=False)

    if smoke_only:
        batch = next(iter(train_loader))
        loss = _epoch(model, [batch], optimizer, scaler, device)
        print(f"RT-DETRv2 optimizer smoke step passed | batch={len(batch['pixel_values'])} | loss={loss:.4f}")
        print("CUDA peak allocated:", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB")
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
        train_loss = _epoch(model, train_loader, optimizer, scaler, device, log_every)

        with torch.no_grad():
            val_loss = _epoch(model, valid_loader, None, scaler, device, log_every)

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
            model.save_pretrained(str(best), safe_serialization=True)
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
