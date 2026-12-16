"""Offline quick path. Always rerun the CNN on the first 1,000-ID stream."""

import argparse
import csv
import time
import json
import numpy as np
import torch

from .data import pixels, noise_field
from .inference import ROOT, RESULTS, SAMPLE, digest, load_model, predict, adapter_hash
from .scores import probabilities
from .stream import replay, summarize, stream_order


def run(device="auto"):
    """Select CUDA when available. Explicit CUDA requests never silently fall back."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable in this interpreter. Use your CUDA PyTorch environment."
        )
    if device not in ("cpu", "cuda"):
        raise ValueError("Expected auto, cpu or cuda")
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    out = RESULTS / "live"
    out.mkdir(exist_ok=True)
    info = json.loads((RESULTS / "run.json").read_text())
    path = ROOT / "checkpoints" / "seed89.pt"
    if digest(path) != info["models"]["seed89"]:
        raise ValueError(
            "Checkpoint changed. Rebuild reference and calibration with src.experiment."
        )
    for name in ("first_stream.npz", "monitor.npz"):
        if digest(SAMPLE / name) != info["sample_sha256"][name]:
            raise ValueError(f"Unexpected sample file {name}")
    with (RESULTS / "metrics.csv").open(encoding="utf-8") as f:
        original = next(r for r in csv.DictReader(f) if r["model"] == "seed89")
        if original["adapter"] != adapter_hash(False):
            raise ValueError("Wrong checkpoint input convention")
    monitor = dict(np.load(SAMPLE / "monitor.npz"))
    data = np.load(SAMPLE / "first_stream.npz")
    ids = data["ids"]
    if not np.array_equal(ids, stream_order()[0]):
        raise ValueError("Stream order changed")
    cnn = load_model(path, device)
    actual = next(cnn.parameters()).device
    hardware = torch.cuda.get_device_name(actual) if actual.type == "cuda" else "CPU"
    print(f"Live inference on {actual} | {hardware} | PyTorch {torch.__version__}")
    start = time.perf_counter()
    x = data["images"]
    clean = probabilities(predict(cnn, pixels(x)))
    shifted = probabilities(predict(cnn, pixels(x[500:], noise_field(ids[500:]), 0.05)))
    views = {"clean": clean, "noise_0.05": np.vstack((clean[:500], shifted))}
    w = int(monitor["w"])
    rows = []
    elapsed = time.perf_counter() - start
    print("Stream 0 | 500 clean, 500 paired suffix IDs")
    for name, p in views.items():
        scores, flags = replay(p, monitor)
        for i, method in enumerate(("mean", "ks")):
            summary = summarize(flags[:, i], w)
            print(
                f"{name:>10}  {method:4}   early flags {summary['early']}   "
                f"first suffix alert (images) {summary['delay'] or 'miss'}"
            )
            for j, value in enumerate(scores[:, i], 1):
                rows.append(
                    dict(
                        condition=name,
                        method=method,
                        end=j * w,
                        score=value,
                        threshold=monitor["thresholds"][i],
                        flag=int(flags[j - 1, i]),
                    )
                )
    with (out / "windows.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    y = data["labels"][500:]
    a = (clean[500:].argmax(1) == y).mean()
    b = (shifted.argmax(1) == y).mean()
    print(
        f"Reveal 500 labels | clean {a:.2%}, shifted {b:.2%}, loss {100*(a-b):.2f} pp"
    )
    np.savez_compressed(
        out / "probabilities.npz", ids=ids, clean=clean, shifted=shifted
    )
    record = dict(
        device=str(actual),
        hardware=hardware,
        torch=torch.__version__,
        cuda_build=torch.version.cuda,
        input_and_inference_seconds=elapsed,
        clean_correct=int(round(a * 500)),
        shifted_correct=int(round(b * 500)),
        evaluated_suffix=500,
    )
    (out / "device.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    from visualization.plots import trace, pair

    trace(rows, out / "trace.png")
    pair(out / "pair.png")
    print("Live charts and rows saved in results/live")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    run(parser.parse_args().device)
