"""Seeded CIFAR-10 training. From reference/ run python -m src.train --help."""

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision import __version__ as vision_version
from torchvision.datasets import CIFAR10

from .model import myCNN

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 89


def split_ids() -> tuple[np.ndarray, ...]:
    """Fixed, disjoint fit, validation, reference and threshold-calibration IDs."""
    g = torch.Generator().manual_seed(SPLIT_SEED)
    order = torch.randperm(50_000, generator=g).numpy()
    return tuple(np.split(order, [40_000, 45_000, 47_500]))


def seed_run(seed: int) -> None:
    """Make each fit independent of previous work in this process."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(min(torch.get_num_threads(), 4))


def batches(images, labels, ids, size, device):
    """Index the CPU uint8 data and transfer only the current minibatch."""
    for index in ids.split(size):
        x = images.index_select(0, index).to(device, dtype=torch.float32)
        y = labels.index_select(0, index).to(device)
        yield (x / 255.0 - 0.5) / 0.5, y


def epoch(model, loader, optimizer=None) -> tuple[float, float]:
    """Compute sample-weighted cross-entropy and accuracy. Omit optimizer for validation."""
    train = optimizer is not None
    model.train(train)
    loss_fn = nn.CrossEntropyLoss()
    count = 0
    total_loss = total_correct = 0
    with torch.inference_mode(not train):
        for x, y in loader:
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            if train:
                loss.backward()
                optimizer.step()
            total_loss = total_loss + loss.detach().double() * len(y)
            total_correct = total_correct + (logits.argmax(1) == y).sum()
            count += len(y)
    if not count:
        raise ValueError("Empty epoch")
    if not torch.isfinite(total_loss):
        raise FloatingPointError("Non-finite cross-entropy")
    return total_loss.item() / count, total_correct.item() / count


def smoke(images, labels, device):
    """Prove optimization works by memorizing 16 training images with a disposable CNN."""
    seed_run(89)
    model = myCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    ids = torch.from_numpy(split_ids()[0][:16])
    batch = list(batches(images, labels, ids, len(ids), device))
    initial, _ = epoch(model, batch)
    before = model.convolution[0].weight.detach().clone()
    for step in range(1, 151):
        epoch(model, batch, optimizer)
        if step == 1 and torch.equal(before, model.convolution[0].weight):
            raise RuntimeError("First optimizer step left conv weights unchanged")
        loss, accuracy = epoch(model, batch)
        if loss < initial and accuracy == 1:
            return dict(
                images=len(ids),
                steps=step,
                initial_loss=initial,
                final_loss=loss,
                accuracy=accuracy,
                device=str(device),
            )
    raise RuntimeError("Failed to memorize the fixed 16-image training subset")


def fit(images, labels, seed, device, args, logs, weights):
    """Train one model, selecting the checkpoint solely on held-out validation data."""
    start = time.perf_counter()
    seed_run(seed)
    fit_ids, val_ids = map(torch.from_numpy, split_ids()[:2])
    shuffle = torch.Generator().manual_seed(seed)
    model = myCNN().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.decay
    )
    best = (-1.0, -float("inf"))
    checkpoint = weights / f"seed{seed}.pt"
    with (logs / f"history{seed}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"]
        )
        for number in range(1, args.epochs + 1):
            order = fit_ids[torch.randperm(len(fit_ids), generator=shuffle)]
            train = epoch(
                model, batches(images, labels, order, args.batch, device), optimizer
            )
            val = epoch(model, batches(images, labels, val_ids, args.batch, device))
            writer.writerow([number, *train, *val])
            f.flush()
            print(
                f"seed={seed} epoch={number} train={train[0]:.4f}/{train[1]:.2%} "
                f"validation={val[0]:.4f}/{val[1]:.2%}",
                flush=True,
            )
            if (val[1], -val[0]) > best:
                best, selected = (val[1], -val[0]), number
                torch.save(
                    {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    checkpoint,
                )

    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    check = epoch(model, batches(images, labels, val_ids, args.batch, device))
    if check != (-best[1], best[0]):
        raise RuntimeError("Reloaded checkpoint failed deterministic validation")
    run = dict(
        seed=seed,
        split_seed=SPLIT_SEED,
        epochs=args.epochs,
        batch=args.batch,
        optimizer="Adam",
        lr=args.lr,
        weight_decay=args.decay,
        preprocessing="(x.float()/255 - 0.5)/0.5; native RGB 32x32",
        best_epoch=selected,
        val_loss=check[0],
        val_accuracy=check[1],
        seconds=time.perf_counter() - start,
        deterministic_algorithms=True,
        python=platform.python_version(),
        os=platform.system(),
        torch=torch.__version__,
        torchvision=vision_version,
        numpy=np.__version__,
        cuda=torch.version.cuda,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        split_sha256=hashlib.sha256((logs / "split.npz").read_bytes()).hexdigest(),
        command=f"python -m src.train --seeds {seed} --device {device} --epochs {args.epochs} "
        f"--lr {args.lr} --decay {args.decay} --batch {args.batch}",
    )
    (logs / f"run{seed}.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(
        f"Verified {checkpoint.name} epoch {selected} in {run['seconds']:.1f}s",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path.home() / ".cache/e89-78")
    parser.add_argument("--seeds", type=int, nargs="+", default=[89, 90, 91])
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--decay", type=float, default=0.003)
    parser.add_argument(
        "--smoke", action="store_true", help="Only memorize a tiny subset"
    )
    parser.add_argument(
        "--download", action="store_true", help="Fetch CIFAR-10 with torchvision"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 1:
        parser.error("Epoch count and batch size must be positive")
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dataset = CIFAR10(args.data, train=True, download=args.download)
    images = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor(dataset.targets, dtype=torch.long)
    logs, weights = ROOT / "results/training", ROOT / "checkpoints"
    logs.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        result = smoke(images, labels, device)
        print(result)
        (logs / "smoke.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return
    np.savez_compressed(
        logs / "split.npz",
        **dict(zip(["train", "validation", "reference", "calibration"], split_ids())),
    )
    for seed in args.seeds:
        fit(images, labels, seed, device, args, logs, weights)


if __name__ == "__main__":
    main()
