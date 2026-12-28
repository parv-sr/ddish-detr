"""Conservative RGB brightness, saturation and hue augmentation."""
import random

import numpy as np
from PIL import Image, ImageEnhance


def colour_jitter(image, settings, rng=random):
    b = rng.uniform(*settings["brightness"])
    s = rng.uniform(*settings["saturation"])
    h = rng.uniform(*settings["hue_degrees"])
    image = ImageEnhance.Brightness(image).enhance(1 + b / 100)
    image = ImageEnhance.Color(image).enhance(1 + s / 100)
    if h:
        hsv = np.array(image.convert("HSV"), copy=True)
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + round(h * 256 / 360)) % 256).astype(np.uint8)
        image = Image.fromarray(hsv, mode="HSV").convert("RGB")
    return image
