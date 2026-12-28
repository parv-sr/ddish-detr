import unittest

import numpy as np
from PIL import Image

from src.data.colour import colour_jitter
from experiments.experiment_04_full_patches.diagnostics_core import arrays


class VariantTests(unittest.TestCase):
    def test_point_array(self):
        p, s, c = arrays([[2., 3.], [4., 5.]], [.1, .9], [0, 1], point=True)
        np.testing.assert_array_equal(p, [[4., 5.], [2., 3.]])
        np.testing.assert_array_equal(c, [1, 0])

    def test_colour_identity(self):
        im = Image.new("RGB", (4, 4), (70, 120, 200))
        result = colour_jitter(im, {k: [0, 0] for k in ("brightness", "saturation", "hue_degrees")})
        np.testing.assert_array_equal(np.asarray(result), np.asarray(im))

    def test_point_loss(self):
        try:
            import torch
            import scipy  # noqa: F401
        except ImportError:
            self.skipTest("RT-DETR optional torch/scipy dependency missing")
        from src.models.point_rtdetr import point_set_loss
        logits = torch.tensor([[[3., -3., -3.], [-3., -3., -3.]]], requires_grad=True)
        points = torch.tensor([[[.5,.5], [.1,.1]]], requires_grad=True)
        labels = [{"class_labels": torch.tensor([0]), "boxes": torch.tensor([[.5,.5,.1,.1]])}]
        loss = point_set_loss(logits, points, labels)
        labels[0]["boxes"][:, 2:] = .8
        self.assertTrue(torch.allclose(loss, point_set_loss(logits, points, labels)))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
