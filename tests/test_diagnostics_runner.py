import pytest

from experiments.experiment_03_diagnostics import run


def test_diagnostics_are_separate_and_validation_only(tmp_path, monkeypatch):
    calls = []

    def fake_evaluate(*args, **kwargs):
        calls.append((args, kwargs))
        return {}

    monkeypatch.setattr(run, "evaluate", fake_evaluate)
    baseline, output = tmp_path / "baseline", tmp_path / "diagnostics"
    args = ["--model", "rtdetrv2_s", "--held-out", "A",
            "--baseline-root", str(baseline)]
    run.main(args + ["--output-root", str(output)])
    positional, kwargs = calls[0]
    assert positional[1] == baseline / "A" / "rtdetrv2_s" / "best"
    assert positional[2] == output / "A" / "rtdetrv2_s"
    assert kwargs["data_dir"].name == "A"
    assert (output / "README.md").is_file()
    with pytest.raises(ValueError, match="separate"):
        run.main(args + ["--output-root", str(baseline / "diagnostics")])
