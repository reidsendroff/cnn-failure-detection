"""Read-only inference on a checkpoint with its original pixel convention."""

import hashlib
from pathlib import Path

import numpy as np
import torch

from .data import adapt
from .model import myCNN

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SAMPLE = ROOT / "sample"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def adapter_hash(raw):
    spec = "RGB32 NHWC uint8/255 + sigma*eps; clip [0,1]; NCHW float32; "
    return hashlib.sha256(
        (spec + ("*255" if raw else "(x-0.5)/0.5")).encode()
    ).hexdigest()


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = myCNN(10)
    model.load_state_dict(state, strict=True)
    if not all(torch.isfinite(x).all() for x in state.values()):
        raise ValueError("Nonfinite checkpoint")
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, pixels, raw=False, batch=128):
    device = next(model.parameters()).device
    model.eval()
    logits = []
    for i in range(0, len(pixels), batch):
        x = adapt(pixels[i : i + batch], raw).to(device)
        logits.append(model(x).cpu().numpy())
    return np.concatenate(logits)
