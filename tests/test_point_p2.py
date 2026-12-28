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

    def test_dense_heatmap(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional torch dependency missing")
        from src.models.centre_heatmap import CentreHeatmap, centre_targets, heatmap_loss
        labels = [{"boxes": torch.tensor([[.25, .5, .1, .2], [.25, .5, .2, .1]])},
                  {"boxes": torch.empty((0, 4))}]
        target = centre_targets(labels, 32, 32, torch.device("cpu"))
        self.assertEqual(target[0, 0, 16, 8].item(), 1.)
        self.assertEqual(target.eq(1).sum().item(), 1)
        self.assertEqual(target[1].sum().item(), 0.)
        head = CentreHeatmap(16, 4)
        feature = torch.randn(2, 16, 8, 8, requires_grad=True)
        logits = head(feature)
        self.assertEqual(logits.shape, target.shape)
        loss = heatmap_loss(logits, target)
        loss.backward()
        self.assertTrue(torch.isfinite(feature.grad).all())
        self.assertGreater(feature.grad.abs().sum().item(), 0.)

    def test_exclusive_query(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Optional torch dependency missing")
        from src.models.point_rtdetr import select_point_predictions
        logits = torch.tensor([[4., 3., 5.], [-2., 2., -3.]])
        points = torch.tensor([[.1, .2], [.3, .4]])
        old_points, _, _ = select_point_predictions(logits, points, False, 3)
        self.assertEqual(old_points.unique(dim=0).shape[0], 1)
        new_points, _, labels = select_point_predictions(logits, points, True, 3)
        self.assertEqual(new_points.unique(dim=0).shape[0], 2)
        self.assertEqual(labels.tolist(), [2, 1])
