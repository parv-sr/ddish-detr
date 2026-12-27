"""Immutable decoded RGB cache, shared by Linux forked DataLoader workers."""

from pathlib import Path

from PIL import Image


class DecodedImageCache:
    """Cache native-size RGB bytes, not randomized transforms or FP32 tensors.

    A fresh PIL image is reconstructed on each access. On Linux the immutable
    pixel buffers are inherited copy-on-write by forked worker processes.
    Cache is scoped to a fold's dataset and released with its loaders.
    """

    def __init__(self, paths):
        self.entries = []
        self.nbytes = 0
        for path in paths:
            with Image.open(Path(path)) as source:
                image = source.convert("RGB")
            pixels = image.tobytes()
            self.entries.append((image.size, pixels))
            self.nbytes += len(pixels)
        self.entries = tuple(self.entries)

    def __len__(self):
        return len(self.entries)

    def image(self, index):
        size, pixels = self.entries[index]
        return Image.frombytes("RGB", size, pixels)
