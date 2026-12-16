"""Per-image uncertainty and offline evaluation. Larger scores flag likely errors."""

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def _logits(logits: np.ndarray) -> torch.Tensor:
    z = np.ascontiguousarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 10 or len(z) == 0:
        raise ValueError("Expected a nonempty (N, 10) matrix of CIFAR-10 logits")
    if not np.isfinite(z).all():
        raise ValueError("Non-finite logits")
    return torch.from_numpy(z)


def probabilities(logits: np.ndarray) -> np.ndarray:
    """Compute a float64 probability vector for each image, without using labels."""
    return _logits(logits).log_softmax(dim=1).exp().numpy()


def reliability(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, ...]:
    """Top-label reliability in 15 equal bins [left, right), with 1 in the last.

    Returns counts, mean confidence, and accuracy. Empty bins have count zero
    and undefined (NaN) means, so plots can omit them.
    """
    conf = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct)
    if conf.ndim != 1 or correct.shape != conf.shape:
        raise ValueError("Confidence and correctness must be matching vectors")
    if not np.all((conf >= 0) & (conf <= 1)) or not np.isin(correct, [0, 1]).all():
        raise ValueError("Expected probabilities and binary correctness indicators")

    edges = np.arange(1, 15) / 15
    bins = np.searchsorted(edges, conf, side="right")
    counts = np.bincount(bins, minlength=15)

    def means(values):
        sums = np.bincount(bins, weights=values, minlength=15)
        return np.divide(sums, counts, out=np.full(15, np.nan), where=counts > 0)

    return counts, means(conf), means(correct)


def evaluate(logits: np.ndarray, labels: np.ndarray) -> tuple[dict, dict]:
    """Score one condition using a fixed temperature of 1, then evaluate errors.

    The Brier score sums squared probability residuals over all ten classes
    before averaging over examples. Entropy and NLL use natural logs. AP uses
    scikit-learn's precision weighted by recall increments. FPR95 takes the
    minimum FPR among observed ROC points reaching at least 95% recall.
    """
    z = _logits(logits)
    log_p = z.log_softmax(dim=1)
    p = log_p.exp()
    pred = z.argmax(dim=1).numpy()
    confidence = p.amax(dim=1).numpy()
    arrays = {
        "prob": p.numpy(),
        "pred": pred,
        "msp": 1.0 - confidence,
        "entropy": -(p * log_p).sum(dim=1).numpy(),
        "energy": -torch.logsumexp(z, dim=1).numpy(),
    }

    y = np.asarray(labels)
    if y.shape != pred.shape or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Expected one integer label per logit row")
    if np.any((y < 0) | (y >= 10)):
        raise ValueError("Class labels must lie in [0, 9]")
    error = pred != y
    arrays["error"] = error
    counts, conf, acc = reliability(confidence, ~error)
    used = counts > 0
    ece = np.average(np.abs(conf[used] - acc[used]), weights=counts[used])
    residual = arrays["prob"].copy()
    residual[np.arange(len(y)), y] -= 1
    status = (
        "all_correct" if not error.any() else "all_incorrect" if error.all() else "ok"
    )
    metrics = {
        "accuracy": float((~error).mean()),
        "prevalence": float(error.mean()),
        "confidence": float(confidence.mean()),
        "mean_entropy": float(arrays["entropy"].mean()),
        "nll": float(-log_p.numpy()[np.arange(len(y)), y].mean()),
        "brier": float(np.square(residual).sum(axis=1).mean()),
        "ece": float(ece),
        "ranking_status": status,
    }
    for name in ("msp", "entropy", "energy"):
        auroc = ap = fpr95 = None
        if status == "ok":
            scores = arrays[name]
            auroc = float(roc_auc_score(error, scores))
            ap = float(average_precision_score(error, scores))
            fpr, tpr, _ = roc_curve(error, scores, drop_intermediate=False)
            fpr95 = float(fpr[tpr >= 0.95].min())
        metrics[f"{name}_auroc"] = auroc
        metrics[f"{name}_ap"] = ap
        metrics[f"{name}_fpr95"] = fpr95
    return arrays, metrics
