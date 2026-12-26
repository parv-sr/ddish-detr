"""Fine-tune COCO-pretrained RT-DETRv2 with Hugging Face's detection loss."""

import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.coco import CocoDataset, collate_coco
from src.models.rtdetrv2 import MODEL_ID, load_pretrained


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


def _epoch(model, loader, optimizer, scaler, device, log_every: int = 30) -> float:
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

        total += loss.detach().float().item() * pixels.shape[0]
        images_seen += pixels.shape[0]

        if batch_number == 1 or batch_number % log_every == 0 or batch_number == len(loader):
            stage = "train" if training else "valid"
            print(f"  {stage} {batch_number}/{len(loader)} | "
                  f"{time.perf_counter() - started:.1f}s", flush=True)

    return total / images_seen


def _save_last(path: Path, model, optimizer, scheduler, scaler, epoch: int,
               best_val: float, bad_epochs: int) -> None:
    tmp = path.with_suffix(".tmp")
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


def train(data_dir: Path, run_dir: Path, config: dict,
          resume: bool = False, smoke_only: bool = False) -> Path | None:
    device = torch.device("cuda")
    processor, model = load_pretrained()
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
        _epoch(model, [batch], optimizer, scaler, device, log_every=1)
        print("RT-DETRv2 full forward/backward/optimizer smoke step passed.")
        print("CUDA peak allocated:", round(torch.cuda.max_memory_allocated() / 2**30, 2), "GiB")
        return None

    last = run_dir / "last.pt"
    history = run_dir / "history.csv"
    best = run_dir / "best"
    start_epoch = 1
    best_val = float("inf")
    bad_epochs = 0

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

    fields = ["epoch", "train_total", "val_total", "lr", "seconds"]

    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        started = time.perf_counter()
        train_loss = _epoch(model, train_loader, optimizer, scaler, device)

        with torch.no_grad():
            val_loss = _epoch(model, valid_loader, None, scaler, device)

        rate = scheduler.get_last_lr()[0]
        scheduler.step()

        improved = val_loss < best_val - float(config["min_delta"])
        if improved:
            best_val = val_loss
            bad_epochs = 0
            model.save_pretrained(str(best), safe_serialization=True)
            processor.save_pretrained(str(best))
        else:
            bad_epochs += 1

        with history.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if file.tell() == 0:
                writer.writeheader()

            writer.writerow({
                "epoch": epoch,
                "train_total": train_loss,
                "val_total": val_loss,
                "lr": rate,
                "seconds": round(time.perf_counter() - started, 1),
            })

        _save_last(last, model, optimizer, scheduler, scaler,
                   epoch, best_val, bad_epochs)

        print(f"Epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"best {best_val:.4f} | stale {bad_epochs}", flush=True)

        if bad_epochs >= int(config["patience"]):
            print("Validation loss early stopping.")
            break

    if not (best / "config.json").is_file():
        raise FileNotFoundError(f"Missing RT-DETRv2 best checkpoint: {best}")

    return best
