"""Hand-calculated fixtures for the error-ranking and calibration analysis."""

import unittest

import numpy as np

from src.scores import evaluate, probabilities, reliability


class TestScores(unittest.TestCase):
    def test_uniform_distribution(self):
        z = np.zeros((2, 10), dtype=np.float32)
        a, m = evaluate(z, np.array([0, 9]))
        p = probabilities(z)
        self.assertEqual(p.dtype, np.float64)
        np.testing.assert_allclose(p.sum(axis=1), 1.0)
        np.testing.assert_array_equal(a["prob"], p)
        np.testing.assert_allclose(a["entropy"], np.log(10))
        np.testing.assert_allclose(a["msp"], 0.9)
        np.testing.assert_allclose(a["energy"], -np.log(10))
        self.assertAlmostEqual(m["nll"], np.log(10))
        self.assertAlmostEqual(m["brier"], 0.9)
        self.assertAlmostEqual(m["ece"], 0.4)
        self.assertEqual(m["accuracy"], 0.5)

    def test_extreme_logits(self):
        z = np.zeros((2, 10))
        z[:, 0] = 10000
        a, m = evaluate(z, [0, 1])
        self.assertAlmostEqual(m["nll"], 5000)
        np.testing.assert_allclose(a["entropy"], 0.0)
        np.testing.assert_allclose(a["msp"], 0.0)
        np.testing.assert_allclose(a["energy"], -10000.0)

    def test_common_logit_offset(self):
        z = np.arange(20).reshape(2, 10)
        a, _ = evaluate(z, [8, 9])
        b, _ = evaluate(z + 7, [9, 8])
        for key in ("prob", "pred", "msp", "entropy"):
            np.testing.assert_allclose(a[key], b[key])
        np.testing.assert_allclose(a["energy"] - 7, b["energy"])
        np.testing.assert_array_equal(a["error"], ~b["error"])

    def test_perfect_reversed_and_tied_ranking(self):
        for first, second, auc, ap, fpr in [
            (10, 0, 1.0, 1.0, 0.0),
            (0, 10, 0.0, 0.5, 1.0),
            (4, 4, 0.5, 0.5, 1.0),
        ]:
            z = np.zeros((2, 10))
            z[:, 0] = [first, second]
            a, m = evaluate(z, [0, 1])
            np.testing.assert_array_equal(a["error"], [False, True])
            self.assertEqual(m["prevalence"], 0.5)
            self.assertEqual(m["ranking_status"], "ok")
            for name in ("msp", "entropy", "energy"):
                self.assertEqual(m[name + "_auroc"], auc)
                self.assertEqual(m[name + "_ap"], ap)
                self.assertEqual(m[name + "_fpr95"], fpr)

    def test_first_point_at_95_percent_recall(self):
        z = np.zeros((21, 10))
        z[:, 0] = np.arange(21)
        labels = np.ones(21, dtype=int)
        labels[19] = 0
        _, m = evaluate(z, labels)
        self.assertAlmostEqual(m["energy_auroc"], 0.95)
        self.assertEqual(m["energy_fpr95"], 0.0)
        self.assertAlmostEqual(m["energy_ap"], (19 + 20 / 21) / 20)

    def test_single_class_groups(self):
        for label, reason in [(0, "all_correct"), (7, "all_incorrect")]:
            _, m = evaluate(np.zeros((2, 10)), [label, label])
            self.assertEqual(m["ranking_status"], reason)
            for name in ("msp", "entropy", "energy"):
                for key in ("auroc", "ap", "fpr95"):
                    self.assertIsNone(m[name + "_" + key])

    def test_bin_edges_and_empty_bins(self):
        counts, confidence, accuracy = reliability(
            [0, 1 / 15, 14 / 15, 1], [0, 1, 0, 1]
        )
        np.testing.assert_array_equal(counts[[0, 1, 14]], [1, 1, 2])
        self.assertTrue(np.isnan(accuracy[2:14]).all())
        self.assertAlmostEqual(confidence[-1], 29 / 30)
        self.assertEqual(accuracy[-1], 0.5)

    def test_invalid_inputs(self):
        for z, y in [
            (np.zeros((0, 10)), []),
            (np.zeros((1, 3)), [1]),
            (np.full((1, 10), np.nan), [1]),
            (np.zeros((1, 10)), [10]),
            (np.zeros((1, 10)), [0.25]),
            (np.zeros((1, 10)), [[0]]),
        ]:
            with self.assertRaises(ValueError):
                evaluate(z, y)
