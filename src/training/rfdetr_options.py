"""RF-DETR 1.9/1.10 native accelerated training settings."""

def model_options(options):
    """RF-DETR Small uses 16px patches and two attention windows."""
    if not options:
        return {}
    result = {}
    if "imgsz" in options:
        size = options["imgsz"]
        if not isinstance(size, int) or size < 128 or size % 32:
            raise ValueError("RF-DETR Small resolution must be >=128 and divisible by 32")
        result["resolution"] = size
    if options.get("fused_adamw"):
        result["fused_optimizer"] = True
    return result


def train_options(options, config):
    if not options:
        return {}
    result = {
        "grad_accum_steps": options.get("grad_accum_steps", 1),
        "seed": options.get("seed", 42),
        "lr_encoder": float(config["lr"]),
        "lr_scheduler": "cosine",
        "lr_scheduler_kwargs": {"min_factor": .1},
        "warmup_epochs": 0.,
        "weight_decay": 1e-4,
        "amp_dtype": "fp16",
        "pin_memory": True,
        "persistent_workers": int(config["workers"]) > 0,
        "compute_val_loss": True,
        "class_names": list(config["class_names"]),
        "early_stopping_use_ema": True,
        "run_test": False,
        "progress_bar": "tqdm",
        "checkpoint_interval": int(config["epochs"]) + 1,
        "skip_best_epochs": 0,
    }
    if "imgsz" in options:
        result.update(resolution=options["imgsz"], multi_scale=False,
                      expanded_scales=False, square_resize_div_64=True)
    return result
