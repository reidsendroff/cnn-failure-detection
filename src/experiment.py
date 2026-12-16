"""Run from the project root with python -m src.experiment [--official]."""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from .data import (
    CACHE,
    C_HASH,
    CLEAN_HASH,
    LEVELS,
    FAMILIES,
    pixels,
    noise_field,
    corrupted,
)
from .inference import ROOT, RESULTS, SAMPLE, predict, load_model, digest, adapter_hash
from .scores import evaluate, probabilities
from .stream import fit_monitor, replay, stream_order, summarize
from .train import split_ids, seed_run

SETTINGS = [(50, 0.05), (25, 0.05), (50, 0.10)]
METHODS = ("mean", "ks")
EVIDENCE = RESULTS / "evidence"
MODELS = {f"seed{i}": f"seed{i}.pt" for i in (89, 90, 91)}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def accuracy_interval(delta):
    """Resample matched IDs together, never stack two views as independent."""
    rng = np.random.default_rng(7802)
    means = [rng.choice(delta, size=len(delta)).mean() for _ in range(2000)]
    return np.percentile(means, [2.5, 97.5]) * 100


def calibrate(model, train_data, name):
    ref, cal = split_ids()[2:]
    r = predict(model, pixels(train_data[ref]))
    c = predict(model, pixels(train_data[cal]))
    path = SAMPLE if name == "seed89" else EVIDENCE / name
    path.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path / "calibration_logits.npz", reference=r, calibration=c)
    monitors = [
        fit_monitor(probabilities(r), probabilities(c), w, a) for w, a in SETTINGS
    ]
    if name == "seed89":
        np.savez_compressed(SAMPLE / "monitor.npz", **monitors[0])
    return monitors


def log_windows(table, key, clean, changed, monitors):
    """Construct streams from probabilities alone. Scoring errors happens later."""
    pending = []
    for m in monitors:
        w = m["w"]
        for stream, ids in enumerate(stream_order()):
            p = np.vstack((clean[ids[:500]], changed[ids[500:]]))
            scores, flags = replay(p, m)
            for col, method in enumerate(METHODS):
                spec = dict(**key, method=method, w=w, alpha=m["alpha"], stream=stream)
                for j, (score, flag) in enumerate(
                    zip(scores[:, col], flags[:, col]), 1
                ):
                    table.append(
                        dict(
                            **spec,
                            end=j * w,
                            score=score,
                            threshold=m["thresholds"][col],
                            flag=int(flag),
                        )
                    )
                pending.append((spec, flags[:, col], ids[500:]))
    return pending


def finish_streams(rows, pending, delta):
    for spec, flags, suffix in pending:
        summary = summarize(flags, spec["w"])
        for h in (50, 250, 500):
            summary[f"hit{h}"] = int(summary[f"hit{h}"])
        rows.append(
            dict(
                **spec,
                **summary,
                flags=int(flags.sum()),
                loss_pp=100 * delta[suffix].mean(),
            )
        )


def aggregate(rows):
    """Compare every suffix to its matched all-clean replay, indexed by stream."""
    groups = {}
    for r in rows:
        key = tuple(r[x] for x in ("model", "method", "w", "alpha", "condition"))
        groups.setdefault(key, {})[r["stream"]] = r
    out = []
    for (model, method, w, alpha, condition), group in groups.items():
        control = groups[model, method, w, alpha, "clean"]
        assert set(group) == set(control) == set(range(10))
        delays = [r["delay"] for r in group.values() if r["delay"] is not None]
        cells = {"changed_only": 0, "clean_only": 0, "both": 0, "neither": 0}
        for i, r in group.items():
            cells[
                ("neither", "changed_only", "clean_only", "both")[
                    r["hit250"] + 2 * control[i]["hit250"]
                ]
            ] += 1
        hits = {
            f"hit{h}": sum(r[f"hit{h}"] for r in group.values()) for h in (50, 250, 500)
        }
        out.append(
            dict(
                model=model,
                condition=condition,
                method=method,
                w=w,
                alpha=alpha,
                **hits,
                misses=10 - len(delays),
                median_delay=np.median(delays) if delays else None,
                **cells,
                early_flags=sum(r["early"] for r in group.values()),
                control_flags=sum(r["flags"] for r in control.values()),
                control_windows=10000 // w,
                control_streams=sum(r["flags"] > 0 for r in control.values()),
                loss_pp=np.mean([r["loss_pp"] for r in group.values()]),
            )
        )
    return out


def conditions(test, labels, cache, official):
    yield "clean", "clean", 0, pixels(test)
    field = noise_field(range(len(test)))
    for sigma in LEVELS:
        yield f"noise_{sigma:g}", "noise", sigma, pixels(test, field, sigma)
    if official:
        for fam in FAMILIES:
            for s in range(1, 6):
                yield f"{fam}_{s}", fam, s, pixels(
                    corrupted(cache / "CIFAR-10-C", fam, s, labels)
                )


def experiment(cache, device, official=False):
    started = time.perf_counter()
    seed_run(89)
    for folder in (SAMPLE, EVIDENCE):
        folder.mkdir(exist_ok=True, parents=True)
    train = CIFAR10(cache, train=True)
    models, monitors, hashes = {}, {}, {}
    for name, filename in MODELS.items():
        path = ROOT / "checkpoints" / filename
        models[name] = load_model(path, device)
        hashes[name] = digest(path)
        if name.startswith("seed"):
            monitors[name] = calibrate(models[name], train.data, name)
    del train
    test = CIFAR10(cache, train=False)
    y = np.array(test.targets)
    first = stream_order()[0]
    suffix = stream_order()[:, 500:].ravel()
    np.savez_compressed(
        SAMPLE / "first_stream.npz",
        images=test.data[first],
        ids=first,
        labels=y[first],
        classes=np.array(test.classes),
    )
    metrics, windows, streams = [], [], []
    clean_probs, clean_errors = {}, {}
    for cond, family, level, x in conditions(test.data, y, cache, official):
        for name, model in models.items():
            if family in FAMILIES and name != "seed89":
                continue
            raw = False
            z = predict(model, x, raw)
            key = dict(model=name, condition=cond)
            p = probabilities(z)
            if cond == "clean":
                clean_probs[name] = p
            pending = log_windows(
                windows, key, clean_probs[name], p, monitors.get(name, [])
            )
            arrays, stats = evaluate(z, y)
            if cond == "clean":
                clean_errors[name] = arrays["error"]
            delta = arrays["error"].astype(int) - clean_errors[name].astype(int)
            finish_streams(streams, pending, delta)
            lo, hi = (
                accuracy_interval(delta[suffix])
                if (name, cond) == ("seed89", "noise_0.05")
                else (None, None)
            )
            metrics.append(
                dict(
                    **key,
                    family=family,
                    severity=level,
                    **stats,
                    full_loss_pp=100 * delta.mean(),
                    suffix_loss_pp=100 * delta[suffix].mean(),
                    ci_low=lo,
                    ci_high=hi,
                    sha256=hashes[name],
                    adapter=adapter_hash(raw),
                )
            )
            np.savez_compressed(
                EVIDENCE / f"{name}_{cond}.npz",
                logits=z,
                labels=y,
                ids=np.arange(len(y)),
                **{k: v for k, v in arrays.items() if k != "prob"},
            )
            print(name, cond, f"accuracy={stats['accuracy']:.2%}", flush=True)
            if (name, cond) == ("seed89", "noise_0.05"):
                errors = np.flatnonzero(arrays["error"])
                if len(errors):
                    i = errors[arrays["msp"][errors].argmin()]
                    np.savez_compressed(
                        SAMPLE / "case.npz",
                        id=i,
                        clean=test.data[i],
                        shifted=x[i],
                        label=y[i],
                        pred=arrays["pred"][i],
                        confidence=p[i].max(),
                    )
    for file, rows in [
        ("metrics", metrics),
        ("windows", windows),
        ("streams", streams),
        ("summary", aggregate(streams)),
    ]:
        write_csv(RESULTS / f"{file}.csv", rows)
    ledger = dict(
        device=str(device),
        hardware=(
            torch.cuda.get_device_name() if device == "cuda" else platform.processor()
        ),
        runtime_seconds=time.perf_counter() - started,
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        models=hashes,
        official=official,
        settings=SETTINGS,
        stream_seed=7801,
        bootstrap_seed=7802,
        noise_seed=7810,
        data_md5=[CLEAN_HASH] + ([C_HASH] if official else []),
        command="python -m src.experiment --device "
        + device
        + (" --official" if official else ""),
        sample_sha256={p.name: digest(p) for p in SAMPLE.glob("*.npz")},
    )
    (RESULTS / "run.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=CACHE)
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--official", action="store_true")
    a = parser.parse_args()
    experiment(a.data, a.device, a.official)
