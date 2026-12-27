import csv

import pytest

from experiments.experiment_02_large_dataset.run import config_for, parse_args
from src.training.epoch_log import (
    HISTORY_FIELDS, duration, epoch_header, epoch_line, estimate, load_history,
)


def test_defaults_and_batch_override():
    args = parse_args(["--model", "rtdetrv2_s"])
    assert args.log_every == 0
    assert config_for(args)["batch_size"] == 4
    args = parse_args(["--model", "rtdetrv2_s", "--batch-size", "2"])
    assert config_for(args)["batch_size"] == 2
    assert config_for(parse_args(["--model", "rfdetr_small"]))["batch_size"] == 2


def test_epoch_format_and_eta():
    assert duration(3661) == "01:01:01"
    assert estimate([1000, 10, 20, 30, 40, 50], 2) == 60
    assert estimate([10], 0) == 0
    line = epoch_line(1, 200, 1.25, 2.5, 2.5, 1e-4, 5.5,
                      60, 60, 11940, True, 0, 30)
    assert "Train loss" in epoch_header()
    assert "Fold ETA" in epoch_header()
    assert "1.2500" in line and "2.5000" in line
    assert "5.50 GiB" in line and "NEW BEST" in line
    assert "03:19:00" in line


def test_resume_legacy_history(tmp_path):
    path = tmp_path / "history.csv"
    path.write_text("epoch,train_total,val_total,lr,seconds\n1,1,2,0.0001,42\n")
    assert load_history(path, 1) == [42.]
    with path.open() as file:
        reader = csv.DictReader(file)
        assert tuple(reader.fieldnames) == HISTORY_FIELDS
        row = next(reader)
    assert row["train_total"] == "1"
    assert row["peak_allocated_gib"] == ""
    with pytest.raises(ValueError, match="disagree"):
        load_history(path, 2)
