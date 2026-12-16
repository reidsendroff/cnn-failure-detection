"""Offline training checks using small generated fixtures independent of test data."""

import io
import unittest

import numpy as np
import torch
from torch import nn

from src.model import myCNN
from src.train import batches, epoch, split_ids


class TrainingChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        torch.manual_seed(123)

    def test_split_stable_and_disjoint(self):
        ids = split_ids()
        self.assertEqual(list(map(len, ids)), [40_000, 5_000, 2_500, 2_500])
        np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(50_000))
        torch.manual_seed(90)
        expected = torch.randperm(50_000, generator=torch.Generator().manual_seed(89))
        np.testing.assert_array_equal(np.concatenate(split_ids()), expected.numpy())

    def test_batch_order_range_and_tail(self):
        x = torch.tensor([0, 255, 127], dtype=torch.uint8)[:, None, None, None]
        x = x.expand(-1, 3, 32, 32)
        loader = list(batches(x, torch.arange(3), torch.tensor([1, 0, 2]), 2, "cpu"))
        images, labels = loader[0]
        self.assertEqual(images.shape, (2, 3, 32, 32))
        self.assertEqual(images.dtype, torch.float32)
        self.assertEqual(labels.tolist(), [1, 0])
        self.assertEqual(images[:, 0, 0, 0].tolist(), [1.0, -1.0])
        self.assertEqual(len(loader[-1][0]), 1)

    def test_step_and_roundtrip(self):
        model = myCNN(10)
        x, y = torch.rand(5, 3, 32, 32), torch.arange(5)
        before = model.convolution[0].weight.detach().clone()
        loss, _ = epoch(model, [(x, y)], torch.optim.Adam(model.parameters()))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertFalse(torch.equal(before, model.convolution[0].weight))
        model.eval()
        with torch.inference_mode():
            z = model(x)
            self.assertEqual(z.shape, (5, 10))
            torch.testing.assert_close(z.softmax(dim=1).sum(1), torch.ones(5))
            with self.assertRaises(ValueError):
                model(torch.rand(2, 3, 64, 64))
        saved = io.BytesIO()
        torch.save(model.state_dict(), saved)
        saved.seek(0)
        replica = myCNN().eval()
        replica.load_state_dict(torch.load(saved, weights_only=True), strict=True)
        with torch.inference_mode():
            torch.testing.assert_close(z, replica(x), rtol=0, atol=0)

    def test_epoch_uses_sample_weighting(self):
        logits = torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.0, 9.0]])
        y = torch.zeros(3, dtype=torch.long)
        loss, acc = epoch(nn.Identity(), [(logits[:2], y[:2]), (logits[2:], y[2:])])
        self.assertAlmostEqual(loss, nn.CrossEntropyLoss()(logits, y).item(), places=5)
        self.assertEqual(acc, 2 / 3)
        with self.assertRaises(ValueError):
            epoch(nn.Identity(), [])
