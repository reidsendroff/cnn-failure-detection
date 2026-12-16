import unittest
import numpy as np
import torch
from src.data import adapt, pixels, noise_field


class Inputs(unittest.TestCase):
    def test_images(self):
        raw = np.random.default_rng(3).integers(0, 256, (2, 32, 32, 3), dtype=np.uint8)
        x = pixels(raw)
        self.assertEqual(adapt(x).shape, (2, 3, 32, 32))
        self.assertTrue(
            torch.equal(adapt(x, True), torch.tensor(raw).permute(0, 3, 1, 2).float())
        )
        np.testing.assert_array_equal(adapt(x).permute(0, 2, 3, 1), x * 2 - 1)
        eps = noise_field([0, 7])
        np.testing.assert_array_equal(eps, noise_field([7, 0])[::-1])
        np.testing.assert_array_equal(pixels(raw, eps, 0), x)
        y = pixels(raw, eps, 10)
        self.assertEqual((y.min(), y.max()), (0, 1))
        with self.assertRaises(ValueError):
            pixels(x)
