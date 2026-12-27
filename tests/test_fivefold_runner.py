import json
import random
from types import SimpleNamespace

import pytest

from experiments.experiment_02_large_dataset import run
from src.data.nuclei import CLASS_NAMES, FOLD_NAMES, split_loso
from src.run_metadata import run_info_path


def test_default_folds_and_cli(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    for fold in FOLD_NAMES:
        (root / fold).mkdir(parents=True)
    calls = []
    monkeypatch.setattr(run, "process_fold", lambda fold, args, cfg: calls.append(fold))
    args = ["--model", "rtdetrv2_s", "--dataset-root", str(root), "--prepare-only"]
    run.main(args)
    assert calls == list(FOLD_NAMES)
    calls.clear()
    run.main(args + ["--folds", FOLD_NAMES[1], FOLD_NAMES[3]])
    assert calls == [FOLD_NAMES[1], FOLD_NAMES[3]]
    calls.clear()
    run.main(args + ["--held-out", FOLD_NAMES[0]])
    assert calls == [FOLD_NAMES[0]]
    with pytest.raises(SystemExit):
        run.parse_args(args + ["--folds", FOLD_NAMES[0], FOLD_NAMES[0]])
    with pytest.raises(SystemExit):
        run.parse_args(args + ["--folds", FOLD_NAMES[0], "--held-out", FOLD_NAMES[1]])


def test_partition_matches_yolo_shared_rng():
    records = [
        {"slide": subject, "group": f"tile{group:02d}",
         "relative_path": f"{subject}/images/tile{group:02d}__nucleus_{crop}.png"}
        for subject in FOLD_NAMES for group in range(17) for crop in range(2)
    ]
    for held_out in FOLD_NAMES:
        rng = random.Random(42)
        expected = set()
        for subject in FOLD_NAMES:
            if subject == held_out:
                continue
            keys = sorted({r["group"] for r in records if r["slide"] == subject})
            rng.shuffle(keys)
            expected.update((subject, k) for k in keys[:round(.1 * len(keys))])
        result = split_loso(records, held_out)
        assert {(r["slide"], r["group"]) for r in result["valid"]} == expected
        assert {r["slide"] for r in result["test"]} == {held_out}
        assert len({r["relative_path"] for items in result.values() for r in items}) == len(records)


def test_summary_requires_all_folds_and_uses_sample_sd(tmp_path):
    args = SimpleNamespace(run_root=tmp_path, model="rtdetrv2_s", seed=42, val_fraction=.1)
    config = {"evaluation": {"minimum_ap_conf": .001, "fixed_prf1_conf": .25, "max_det": 300}}
    for i, fold in enumerate(FOLD_NAMES):
        folder = tmp_path / fold / args.model
        folder.mkdir(parents=True)
        manifest = {"held_out_subject": fold, "seed": 42,
                    "val_fraction_groups_per_training_subject": .1,
                    "split_algorithm": "yolo_fivefold_shared_rng_v1",
                    "source_sha256_by_subject": {"A": "hash"}}
        info = run_info_path(folder)
        info.parent.mkdir()
        info.write_text(json.dumps({"model": args.model, "config": config, "manifest": manifest}))
        row = dict.fromkeys(run.METRICS, i / 10)
        (folder / "metrics.json").write_text(json.dumps({
            "model": args.model, "held_out_subject": fold, "eval_split": "test",
            "classes": list(CLASS_NAMES), **config["evaluation"],
            "source_sha256_by_subject": manifest["source_sha256_by_subject"],
            "signal_detection": {"macro": row, "classes": [
                {"class": name, "gt": 1, **row} for name in CLASS_NAMES]},
        }))
        if i < 4:
            run.write_summary(args, config)
            assert not (tmp_path / "summary_rtdetrv2_s.json").exists()
    run.write_summary(args, config)
    result = json.loads((tmp_path / "summary_rtdetrv2_s.json").read_text())
    assert result["folds"] == list(FOLD_NAMES)
    stats = result["macro_over_evaluable_classes"]["f1"]
    assert stats["mean"] == pytest.approx(.2)
    assert stats["std"] == pytest.approx(.158113883)
    assert result["per_class"][CLASS_NAMES[0]]["ap50"] == stats
    with pytest.raises(ValueError, match="protocol changed"):
        run.write_summary(args, {**config, "epochs": 99})
