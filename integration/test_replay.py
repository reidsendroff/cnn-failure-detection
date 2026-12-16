"""Integration checks on the supplied stream and evidence. No live download."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np
import torch

from src.data import noise_field, pixels
from src.inference import SAMPLE, ROOT, RESULTS, digest, load_model, predict
from src.scores import probabilities
from src.stream import stream_order, replay
from src.experiment import aggregate


class EndToEnd(unittest.TestCase):
    def test_packaged_stream_matches_saved_run(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        sample = np.load(SAMPLE / "first_stream.npz")
        ids = stream_order()[0]
        np.testing.assert_array_equal(sample["ids"], ids)
        monitor = dict(np.load(SAMPLE / "monitor.npz"))
        ckpt = ROOT / "checkpoints" / "seed89.pt"
        self.assertEqual(
            digest(ckpt),
            json.loads((RESULTS / "run.json").read_text())["models"]["seed89"],
        )
        model = load_model(ckpt)
        x = sample["images"]
        clean = predict(model, pixels(x))
        shifted = predict(model, pixels(x[500:], noise_field(ids[500:]), 0.05))
        with (RESULTS / "windows.csv").open(encoding="utf-8") as f:
            saved = [
                r
                for r in csv.DictReader(f)
                if r["model"] == "seed89"
                and r["w"] == "50"
                and r["alpha"] == "0.05"
                and r["stream"] == "0"
            ]
        for condition, z, used in [
            ("clean", clean, ids),
            ("noise_0.05", shifted, ids[500:]),
        ]:
            evidence = np.load(RESULTS / "evidence" / f"seed89_{condition}.npz")
            np.testing.assert_allclose(
                z, evidence["logits"][used], rtol=1e-4, atol=1e-4
            )
            np.testing.assert_array_equal(z.argmax(1), evidence["pred"][used])
            p = probabilities(np.concatenate([clean[:500], z[-500:]]))
            scores, flags = replay(p, monitor)
            for i, method in enumerate(["mean", "ks"]):
                rows = [
                    r
                    for r in saved
                    if r["method"] == method and r["condition"] == condition
                ]
                np.testing.assert_array_equal(
                    flags[:, i], [bool(int(r["flag"])) for r in rows]
                )
                np.testing.assert_allclose(
                    scores[:, i], [float(r["score"]) for r in rows], atol=0.00041
                )

    def test_all_misses_are_censored(self):
        rows = [
            dict(
                model="m",
                condition=c,
                method="ks",
                w=50,
                alpha=0.05,
                stream=i,
                hit50=0,
                hit250=0,
                hit500=0,
                delay=None,
                flags=0,
                early=0,
                loss_pp=-1.0,
            )
            for c in ("clean", "change")
            for i in range(10)
        ]
        change = aggregate(rows)[1]
        self.assertEqual(change["misses"], 10)
        self.assertIsNone(change["median_delay"])
        self.assertEqual(change["neither"], 10)
        self.assertEqual(change["loss_pp"], -1.0)
