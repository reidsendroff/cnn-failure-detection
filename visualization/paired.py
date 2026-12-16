"""Standalone paired result chart. Only uses the adjacent CSV and Matplotlib."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def plot():
    with (HERE / "paired.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, ax = plt.subplots(figsize=(8.2, 2.8), layout="constrained")
    offsets = [0, 0]
    for name, text, color in [
        ("changed_only", "Changed only", "#007564"),
        ("both", "Both", "#315787"),
        ("clean_only", "Clean only", "#B9492A"),
        ("neither", "Neither", "#DBE1E6"),
    ]:
        width = [int(r[name]) for r in rows]
        bars = ax.barh([1, 0], width, left=offsets, label=text, color=color, height=0.6)
        ax.bar_label(
            bars,
            labels=[str(n) if n else "" for n in width],
            label_type="center",
            color="#112940" if name == "neither" else "white",
            fontsize=12,
        )
        offsets = [a + b for a, b in zip(offsets, width)]
    assert offsets == [10, 10]
    ax.set_yticks([1, 0], ["Mean uncertainty", "Max KS"])
    ax.set_xticks([])
    ax.set_xlim(0, 10)
    ax.tick_params(length=0, pad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 0.01), ncol=4, frameon=False)
    ax.set_title(
        "Which replays triggered an alert within 250 images?",
        loc="left",
        weight="bold",
        pad=12,
    )
    fig.savefig(HERE / "paired.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot()
