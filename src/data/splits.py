"""Reproduce the YOLO11 random patch split exactly."""

import random


def split_random(records: list[dict], seed: int = 42, val_fraction: float = 0.2):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")

    shuffled = sorted(records, key=lambda record: str(record["path"]))
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    n_val = round(len(shuffled) * val_fraction)

    if not 1 <= n_val < len(shuffled):
        raise ValueError("Invalid validation set size")

    validation = shuffled[:n_val]
    training = shuffled[n_val:]

    return training, validation
