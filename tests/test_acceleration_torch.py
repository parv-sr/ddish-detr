"""Real CPU tensor/processor tests; no pretrained downloads or GPU required."""

import json
import random
from types import SimpleNamespace

import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchvision")

from transformers import RTDetrImageProcessor  # noqa: E402

from src.data.coco import CocoDataset, collate_coco  # noqa: E402
from src.training.acceleration import configure_resolution, contiguous_state_dict  # noqa: E402


def make_folder(path):
    path.mkdir()
    images = []
    for index in range(2):
        name = f"{index}.png"
        image = Image.new("RGB", (17, 11), (13, 24, 35))
        image.putpixel((3, 2), (180, 20, 60))
        image.save(path / name)
        images.append({"id": index, "file_name": name, "width": 17, "height": 11})
    (path / "_annotations.coco.json").write_text(json.dumps({
        "images": images,
        "annotations": [{"id": 1, "image_id": 0, "category_id": 3,
                         "bbox": [2, 1, 5, 4], "area": 20, "iscrowd": 0}],
        "categories": [{"id": i, "name": str(i)} for i in range(4)],
    }))


def test_processor_roundtrip_and_cached_augmentation(tmp_path, monkeypatch):
    folder = tmp_path / "data"
    make_folder(folder)
    processor = RTDetrImageProcessor()
    configure_resolution(processor, SimpleNamespace(
        anchor_image_size=None, eval_size=None, feat_strides=[8, 16, 32],
        num_queries=300), 256)
    processor.save_pretrained(tmp_path / "processor")
    restored = RTDetrImageProcessor.from_pretrained(tmp_path / "processor")
    assert dict(restored.size) == {"height": 256, "width": 256}
    cached = CocoDataset(folder, restored, augment=True, cache_ram=True)
    original = CocoDataset(folder, restored, augment=True)
    for k in range(4):
        for flip in (False, True):
            for i in range(2):
                monkeypatch.setattr(random, "randrange", lambda n: k if n == 4 else int(flip))
                a, b = cached[i], original[i]
                assert a["pixel_values"].shape == (3, 256, 256)
                torch.testing.assert_close(a["pixel_values"], b["pixel_values"], rtol=0, atol=0)
                for key, value in a["labels"].items():
                    torch.testing.assert_close(value, b["labels"][key], rtol=0, atol=0)
                assert a["labels"]["class_labels"].numel() == (1 if i == 0 else 0)
    batch = collate_coco([cached[0], cached[1]])
    assert batch["pixel_values"].shape == (2, 3, 256, 256)
    assert batch["pixel_values"].to(memory_format=torch.channels_last).is_contiguous(
        memory_format=torch.channels_last)


def test_channels_last_serialization():
    model = torch.nn.Conv2d(3, 8, 3).to(memory_format=torch.channels_last)
    assert model.weight.is_contiguous(memory_format=torch.channels_last)
    assert not model.weight.is_contiguous()
    state = contiguous_state_dict(model)
    assert state["weight"].is_contiguous()
    torch.testing.assert_close(state["weight"], model.weight)
    assert model.weight.is_contiguous(memory_format=torch.channels_last)


def test_sdpa_nested_resnet_checkpoint_load(tmp_path):
    """Exercise actual model construction and checkpoint loading."""
    from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection

    from src.models.rtdetrv2 import load_pretrained

    if not getattr(RTDetrV2ForObjectDetection, "_supports_sdpa", False):
        pytest.skip("Installed Transformers has no RT-DETRv2 SDPA backend")
    classes = ("Black", "Pink", "Fusion", "Cluster3")
    config = RTDetrV2Config(
        backbone_config={
            "model_type": "rt_detr_resnet",
            "num_channels": 3, "embedding_size": 64,
            "hidden_sizes": [64, 128, 256, 512],
            "depths": [2, 2, 2, 2], "layer_type": "basic",
            "out_indices": [2, 3, 4],
        },
        encoder_in_channels=[128, 256, 512],
        # Match the R18 checkpoint: tied-weight patterns need a second head.
        decoder_layers=3,
        id2label=dict(enumerate(classes)),
        label2id={name: i for i, name in enumerate(classes)},
    )
    config._attn_implementation = "eager"
    original = RTDetrV2ForObjectDetection(config)
    checkpoint = tmp_path / "checkpoint"
    original.save_pretrained(checkpoint)
    RTDetrImageProcessor().save_pretrained(checkpoint)
    del original

    processor, model = load_pretrained(classes, str(checkpoint), imgsz=256, sdpa=True)
    assert dict(processor.size) == {"height": 256, "width": 256}
    assert model.config._attn_implementation == "sdpa"
    assert model.config.backbone_config._attn_implementation == "eager"
    assert model.model.backbone.model.config._attn_implementation == "eager"
