"""Preserve the original image ID until after a paired comparison."""

from pathlib import Path
import hashlib
import shutil
import tarfile
import urllib.request

import numpy as np
import torch

CACHE = Path.home() / ".cache" / "e89-78"
CLEAN_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
CLEAN_HASH = "c58f30108f718f92721af3b95e74349a"
C_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
C_HASH = "56bf5dcef84df0e2308c6dcbcbbd8499"
FAMILIES = ("gaussian_noise", "motion_blur", "brightness", "fog", "jpeg_compression")
LEVELS = (0.025, 0.05, 0.10)
NOISE_SEED = 7810


def download(root, name, url, md5):
    """Validate official bytes. A failed transfer never replaces a good file."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    file = root / name
    if not file.exists():
        tmp = file.with_suffix(".partial")
        with urllib.request.urlopen(url, timeout=180) as source, tmp.open("wb") as out:
            shutil.copyfileobj(source, out, 1024**2)
        verify(tmp, md5)
        tmp.replace(file)
    else:
        verify(file, md5)
    return file


def verify(path, md5):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if digest != md5:
        raise ValueError(f"Bad archive checksum for {path}: {digest}")


def fetch(root=CACHE, official=False):
    from torchvision.datasets import CIFAR10

    root = Path(root)
    download(root, "cifar-10-python.tar.gz", CLEAN_URL, CLEAN_HASH)
    CIFAR10(root, train=True, download=True)
    if official:
        archive = download(root, "CIFAR-10-C.tar", C_URL, C_HASH)
        folder = root / "CIFAR-10-C"
        folder.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            for key in (*FAMILIES, "labels"):
                target = folder / f"{key}.npy"
                member = tar.getmember(f"CIFAR-10-C/{target.name}")
                if not member.isfile():
                    raise ValueError(member.name)
                tmp = target.with_suffix(".part")
                with tar.extractfile(member) as source, tmp.open("wb") as out:
                    shutil.copyfileobj(source, out)
                tmp.replace(target)
    print("Verified CIFAR-10", "and five official corruptions" if official else "")


def noise_field(ids):
    """A reproducible N,H,W,C standard normal array independent of row order."""
    return np.stack(
        [
            np.random.default_rng([NOISE_SEED, int(i)]).standard_normal(
                (32, 32, 3), dtype=np.float32
            )
            for i in ids
        ]
    )


def pixels(images, field=None, sigma=0.0):
    """Native uint8 NHWC -> clipped [0,1] float32, before any model adapter."""
    if images.dtype != np.uint8 or images.shape[1:] != (32, 32, 3):
        raise ValueError("Expected uint8 CIFAR images in NHWC order")
    x = images.astype(np.float32) / 255
    if sigma:
        if field is None or field.shape != x.shape or sigma < 0:
            raise ValueError("Noise field must match images and sigma must be positive")
        x = np.clip(x + sigma * field, 0, 1)
    return x


def adapt(x, raw=False):
    """Native pixels for epoch 20, normalized for the other checkpoints."""
    t = torch.from_numpy(x).permute(0, 3, 1, 2)
    return t * 255 if raw else (t - 0.5) / 0.5


def corrupted(folder, family, severity, clean_labels):
    if family not in FAMILIES or severity not in range(1, 6):
        raise ValueError("Invalid benchmark block")
    block = slice(10000 * (severity - 1), 10000 * severity)
    labels = np.load(folder / "labels.npy", mmap_mode="r")
    if labels.shape == (50000,):
        labels = labels[block]
    if labels.shape != (10000,) or not np.array_equal(clean_labels, labels):
        raise ValueError("CIFAR-10-C / clean ID mismatch")
    images = np.load(folder / f"{family}.npy", mmap_mode="r")
    if images.shape != (50000, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError("Unexpected CIFAR-10-C array")
    return images[block]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--official", action="store_true")
    parser.add_argument("--data", type=Path, default=CACHE)
    args = parser.parse_args()
    fetch(args.data, args.official)
