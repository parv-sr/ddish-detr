"""Plain-text epoch reporting, usable in terminals and redirected log files."""

import csv
from pathlib import Path
from statistics import mean


HISTORY_FIELDS = (
    "epoch", "train_total", "val_total", "lr", "seconds",
    "peak_allocated_gib", "elapsed_seconds", "eta_seconds",
)


def duration(seconds: float) -> str:
    hours, remainder = divmod(max(0, round(seconds)), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def estimate(durations: list[float], remaining: int) -> float:
    """Estimate maximum-epoch ETA from the last five completed epochs."""
    return mean(durations[-5:]) * max(0, remaining) if durations else 0.


def epoch_header() -> str:
    return (
        f"{'Epoch':>9} | {'Train loss':>10} | {'Val loss':>10} | "
        f"{'Best val':>10} | {'LR':>9} | {'Peak alloc':>10} | "
        f"{'Epoch time':>10} | {'Elapsed':>10} | {'Fold ETA*':>10} | Status"
    )


def epoch_line(epoch, epochs, train_loss, val_loss, best_val, lr, peak_gib,
               seconds, elapsed, eta, improved, bad_epochs, patience):
    status = "NEW BEST" if improved else f"stale {bad_epochs}/{patience}"
    if bad_epochs >= patience:
        status += " / EARLY STOP"
    return (
        f"{epoch:4d}/{epochs:<4d} | {train_loss:10.4f} | {val_loss:10.4f} | "
        f"{best_val:10.4f} | {lr:9.2e} | {peak_gib:6.2f} GiB | "
        f"{duration(seconds):>10} | {duration(elapsed):>10} | "
        f"{duration(eta):>10} | {status}"
    )


def load_history(path: Path, completed_epoch: int) -> list[float]:
    """Read durations and upgrade older CSV headers without losing epoch rows."""
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        rows = list(reader)
    if fields is None or not set(HISTORY_FIELDS[:5]).issubset(fields):
        raise ValueError(f"Invalid training history: {path}")
    if [int(row["epoch"]) for row in rows] != list(range(1, completed_epoch + 1)):
        raise ValueError(f"History and last checkpoint disagree: {path}")
    durations = [float(row["seconds"]) for row in rows]
    if tuple(fields) != HISTORY_FIELDS:
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows({key: row.get(key, "") for key in HISTORY_FIELDS}
                             for row in rows)
        tmp.replace(path)
    return durations
