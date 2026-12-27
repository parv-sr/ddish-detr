import json
from types import SimpleNamespace

import pytest
from PIL import Image

from experiments.experiment_02_large_dataset import run
from src.data.image_cache import DecodedImageCache
from src.training.acceleration import attention_kwargs, configure_resolution, validate_size


def test_acceleration_cli_and_legacy_protocol(tmp_path):
    args = run.parse_args(["--model", "rtdetrv2_s"])
    old = run.config_for(args)
    assert "performance" not in old
    flags = ["--imgsz", "256", "--fused-adamw", "--channels-last",
             "--cudnn-benchmark", "--tf32", "--sdpa", "--cache-ram"]
    accelerated = run.parse_args(["--model", "rtdetrv2_s", *flags])
    config = run.config_for(accelerated)
    assert config["performance"] == {
        "imgsz": 256, "fused_adamw": True, "channels_last": True,
        "cudnn_benchmark": True, "tf32": True, "sdpa": True, "cache_ram": True,
    }
    assert {k: v for k, v in config.items() if k != "performance"} == old
    info = tmp_path / "run.json"
    info.write_text(json.dumps({
        "model": args.model, "config": old,
        "manifest": {"seed": 42, "val_fraction_groups_per_training_subject": .1,
                     "split_algorithm": "yolo_fivefold_shared_rng_v1"},
    }))
    run.check_protocol(info, old, args)
    with pytest.raises(ValueError, match="protocol changed"):
        run.check_protocol(info, config, accelerated)
    for cli in (["--model", "rtdetrv2_s", "--imgsz", "250"],
                ["--model", "rfdetr_small", "--channels-last"],
                ["--model", "rtdetrv2_s", "--benchmark-steps", "100"],
                ["--model", "rtdetrv2_s", "--folds", "50217_SK",
                 "--benchmark-steps", "100", "--resume"]):
        with pytest.raises(SystemExit):
            run.parse_args(cli)


def test_benchmark_mode_dispatch(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    for fold in run.FOLD_NAMES:
        (root / fold).mkdir(parents=True)
    args = run.parse_args(["--model", "rtdetrv2_s", "--folds", "50217_SK",
                           "--benchmark-steps", "100", "--warmup-steps", "15",
                           "--dataset-root", str(root)])
    assert args.benchmark_steps == 100 and args.warmup_steps == 15
    assert args.folds == ("50217_SK",)


def test_resolution_guards():
    processor = SimpleNamespace(do_resize=True, size={"height": 640, "width": 640})
    config = SimpleNamespace(anchor_image_size=None, eval_size=None,
                             feat_strides=[8, 16, 32], num_queries=300)
    configure_resolution(processor, config, None)
    assert processor.size == {"height": 640, "width": 640}
    configure_resolution(processor, config, 256)
    assert processor.size == {"height": 256, "width": 256}
    assert sum((256 // s) ** 2 for s in config.feat_strides) == 1344
    for size in (0, 96, 250):
        with pytest.raises(ValueError, match="imgsz"):
            validate_size(size)
    config.num_queries = 1500
    with pytest.raises(ValueError, match="fewer spatial tokens"):
        configure_resolution(processor, config, 256)
    config.num_queries = 300
    config.anchor_image_size = [640, 640]
    with pytest.raises(ValueError, match="dynamic anchors"):
        configure_resolution(processor, config, 256)


def test_sdpa_feature_detection():
    assert attention_kwargs(SimpleNamespace(), False) == {}
    assert attention_kwargs(SimpleNamespace(_supports_sdpa=True), True) == {
        "attn_implementation": {"": "sdpa", "backbone_config": "eager"},
    }
    with pytest.raises(RuntimeError, match="does not support SDPA"):
        attention_kwargs(SimpleNamespace(_supports_sdpa=False), True)


def test_decoded_cache_preserves_pixels_and_is_immutable(tmp_path):
    paths = [tmp_path / "a.png", tmp_path / "b.png"]
    Image.new("RGB", (11, 17), (13, 24, 35)).save(paths[0])
    Image.new("L", (7, 5), 137).save(paths[1])
    cache = DecodedImageCache(paths)
    assert len(cache) == 2
    assert cache.nbytes == (11 * 17 + 7 * 5) * 3
    for i, path in enumerate(paths):
        with Image.open(path) as img:
            assert cache.image(i).tobytes() == img.convert("RGB").tobytes()
    cache.image(0).putpixel((0, 0), (0, 0, 0))
    assert cache.image(0).getpixel((0, 0)) == (13, 24, 35)
    paths[0].unlink()
    assert cache.image(0).size == (11, 17)
