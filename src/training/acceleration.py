"""Opt-in RT-DETRv2 training acceleration; no changes to legacy defaults."""

OPTIONS = ("fused_adamw", "channels_last", "cudnn_benchmark", "tf32", "sdpa", "cache_ram")


def performance_options(args):
    """Omit default settings for compatibility with existing baseline metadata."""
    result = {key: True for key in OPTIONS if getattr(args, key, False)}
    size = getattr(args, "imgsz", None)
    if size is not None:
        validate_size(size)
        result["imgsz"] = size
    return result


def validate_size(size):
    if not isinstance(size, int) or size < 128 or size % 32:
        raise ValueError("imgsz must be >=128 and divisible by 32")


def configure_resolution(processor, config, size):
    """Use dynamic feature-map anchors; refuse a fixed-size incompatible config."""
    if size is None:
        return
    validate_size(size)
    if getattr(config, "anchor_image_size", None) is not None or getattr(
            config, "eval_size", None) is not None:
        raise ValueError("Resolution override requires dynamic anchors and evaluation size")
    strides = config.feat_strides
    if any(size % stride for stride in strides):
        raise ValueError("Input size must be divisible by every feature stride")
    if sum((size // stride) ** 2 for stride in strides) < config.num_queries:
        raise ValueError("Input resolution supplies fewer spatial tokens than object queries")
    if not processor.do_resize:
        raise ValueError("Expected a resizing RT-DETR image processor")
    processor.size = {"height": size, "width": size}


def attention_kwargs(model_class, requested):
    if not requested:
        return {}
    if not getattr(model_class, "_supports_sdpa", False):
        raise RuntimeError("Installed Transformers RT-DETRv2 does not support SDPA; "
                           "omit --sdpa or use a compatible version")
    # Do not propagate SDPA to the convolution-only ResNet backbone.
    return {"attn_implementation": {"": "sdpa", "backbone_config": "eager"}}


def configure_cuda(options):
    import torch

    if options.get("cudnn_benchmark"):
        torch.backends.cudnn.benchmark = True
    if options.get("tf32"):
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True


def contiguous_state_dict(model):
    """Serialize channels-last model weights without changing live parameters."""
    return {key: value.contiguous() for key, value in model.state_dict().items()}
