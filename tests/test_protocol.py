import pytest
import yaml

from experiments.experiment_01_baselines.run import CONFIG_DIR, MODELS, main, parse_args


def test_each_baseline_has_an_immutable_default_configuration():
    for name in MODELS:
        config = yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text())
        assert config["model"] == name
        assert config["epochs"] == 200
        assert config["batch_size"] == 2
        assert config["patience"] == 30
        assert config["workers"] == 0


def test_runner_rejects_conflicting_actions_before_gpu_setup():
    with pytest.raises(ValueError, match="resume"):
        main(["--model", "rtdetrv2_s", "--resume", "--prepare-only"])

    with pytest.raises(ValueError, match="smoke"):
        main(["--model", "rfdetr_small", "--smoke-only"])

    args = parse_args(["--model", "rtdetrv2_s", "--batch-size", "1",
                       "--log-every", "10"])
    assert args.batch_size == 1
    assert args.log_every == 10

    with pytest.raises(ValueError, match="log-every"):
        main(["--model", "rtdetrv2_s", "--log-every", "0"])
