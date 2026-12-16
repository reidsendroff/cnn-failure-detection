"""Synthetic fixtures for the monitor. Run from the project root with unittest discovery."""

import io
import unittest

import numpy as np

from src.stream import fit_monitor, replay, stream_order, summarize, window_scores


def binary(p):
    """Put mass on just the first two CIFAR classes for hand calculations."""
    p = np.asarray(p)
    return np.column_stack((p, 1 - p, np.zeros((len(p), 8))))


class TestStream(unittest.TestCase):
    def test_paired_id_order(self):
        ids = stream_order()
        self.assertEqual(ids.shape, (10, 1000))
        np.testing.assert_array_equal(
            ids.ravel(), np.random.default_rng(7801).permutation(10_000)
        )
        np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(10_000))

    def test_prespecified_ranks_and_strict_cutoff(self):
        ref = binary(np.full(2500, 0.5))
        for w, alpha, rank in [(50, 0.05, 49), (25, 0.05, 96), (50, 0.1, 46)]:
            cal = binary(np.repeat(0.5 + np.arange(1, 2500 // w + 1) / 256, w))
            monitor = fit_monitor(ref, cal, w=w, alpha=alpha)
            self.assertEqual(monitor["rank"], rank)
            np.testing.assert_array_equal(monitor["thresholds"], [rank / 256, 1])
            pair = cal[(rank - 1) * w : (rank + 1) * w]
            _, flags = replay(pair, monitor)
            np.testing.assert_array_equal(flags, [[False, False], [True, False]])

    def test_exact_ks_with_ties(self):
        rng = np.random.default_rng(7)
        ref = rng.multinomial(8, np.full(10, 0.1), size=97) / 8
        monitor = fit_monitor(ref, np.tile(ref[:50], (20, 1)))
        for _ in range(8):
            p = rng.multinomial(8, np.full(10, 0.1), size=50) / 8
            expected = max(
                np.max(abs((ref <= t).mean(axis=0) - (p <= t).mean(axis=0)))
                for t in np.unique(np.vstack([ref, p]))
            )
            self.assertAlmostEqual(window_scores(p, monitor)[1], expected)

    def test_no_change_and_confidence_preserving_shift(self):
        ref = binary(np.ones(2500))
        monitor = fit_monitor(ref, ref.copy())
        unchanged = ref[:1000]
        shifted = np.vstack([unchanged[:500], binary(np.zeros(500))])
        clean_scores, clean_flags = replay(unchanged, monitor)
        scores, flags = replay(shifted, monitor)
        self.assertFalse(clean_flags.any())
        np.testing.assert_array_equal(scores[:10], clean_scores[:10])
        self.assertFalse(flags[:, 0].any())
        self.assertTrue(flags[10:, 1].all())
        self.assertEqual(summarize(flags[:, 1], 50)["delay"], 50)

    def test_early_alarms_do_not_end_monitoring(self):
        for w in (25, 50):
            flags = np.zeros(1000 // w, dtype=bool)
            flags[:2] = True
            self.assertEqual(
                summarize(flags, w),
                {
                    "early": 2,
                    "delay": None,
                    "hit50": False,
                    "hit250": False,
                    "hit500": False,
                },
            )
            for delay in (w, 50, 250, 250 + w, 500):
                trial = flags.copy()
                trial[(500 + delay) // w - 1] = True
                result = summarize(trial, w)
                self.assertEqual(result["delay"], delay)
                self.assertEqual(result["early"], 2)
                for horizon in (50, 250, 500):
                    self.assertEqual(result[f"hit{horizon}"], delay <= horizon)

    def test_saved_monitor_roundtrip(self):
        x = np.random.default_rng(15).dirichlet(np.ones(10), size=4500)
        monitor = fit_monitor(x[:1000], x[1000:3500])
        saved = io.BytesIO()
        np.savez(saved, **monitor)
        saved.seek(0)
        with np.load(saved, allow_pickle=False) as archive:
            restored = dict(archive)
        for a, b in zip(replay(x[3500:], monitor), replay(x[3500:], restored)):
            np.testing.assert_array_equal(a, b)

    def test_bad_inputs_raise(self):
        p = binary(np.ones(2500))
        monitor = fit_monitor(p, p.copy())
        with self.assertRaisesRegex(ValueError, "Too few"):
            fit_monitor(p, p[:100])
        with self.assertRaises(ValueError):
            fit_monitor(p, p[:-1])
        with self.assertRaises(ValueError):
            replay(p[:999], monitor)
        with self.assertRaises(ValueError):
            window_scores(p[:25], monitor)
        with self.assertRaises(ValueError):
            window_scores(np.zeros((50, 10)), monitor)
        with self.assertRaises(ValueError):
            summarize(np.zeros(19, dtype=bool), 50)


if __name__ == "__main__":
    unittest.main()
