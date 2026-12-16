"""Matplotlib figures. Run python -m visualization.plots from the project root."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.data import pixels, noise_field
from src.inference import RESULTS, SAMPLE
from src.scores import reliability

INK = "#16314B"
TEAL = "#007564"
FIRE = "#BA441F"
BLUE = "#346FBA"
PALETTE = [TEAL, FIRE, BLUE, "#81489A", "#976519"]
FIG = RESULTS / "figures"

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#BAC8CA",
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "figure.facecolor": "white",
        "legend.frameon": False,
    }
)


def read(file):
    with (RESULTS / file).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def finish(fig, file):
    fig.savefig(file, dpi=220, bbox_inches="tight", pad_inches=0.13)
    plt.close(fig)


def guide(ax):
    ax.grid(axis="y", color="#DEE7E8", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def trace(rows, file):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, layout="constrained")
    for ax, method, title in zip(
        axes,
        ("mean", "ks"),
        ("Absolute change in mean uncertainty", "Largest classwise KS distance"),
    ):
        guide(ax)
        ax.axvspan(500, 1000, color="#FAF1EB")
        ax.axvline(500, ls=":", color=INK)
        for condition, label, color in [
            ("clean", "Clean control", BLUE),
            ("noise_0.05", "Changed stream", FIRE),
        ]:
            sub = [
                r for r in rows if r["method"] == method and r["condition"] == condition
            ]
            x = np.array([int(r["end"]) for r in sub])
            y = np.array([float(r["score"]) for r in sub])
            threshold = float(sub[0]["threshold"])
            ax.plot(x, y, "o-", color=color, ms=4, label=label, lw=1.8)
            hit = np.flatnonzero((x > 500) & (y > threshold))
            if condition != "clean" and hit.size:
                k = hit[0]
                ax.scatter(
                    x[k],
                    y[k],
                    s=140,
                    facecolors="none",
                    edgecolors=INK,
                    zorder=4,
                    lw=1.6,
                )
        ax.axhline(threshold, ls="--", lw=1.5, color=TEAL, label="Clean cutoff")
        ax.set_title(title, fontsize=12)
        ax.set(
            ylabel="Score",
            xlim=(0, 1010),
            ylim=(0, max(ax.get_ylim()[1], threshold) * 1.10),
        )
    axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.19))
    axes[1].set_xlabel(
        "Images received    /    Noise starts after 500    /    Ring marks first changed-stream alert after 500",
        fontsize=10,
    )
    axes[1].set_xticks(range(0, 1001, 100))
    finish(fig, file)


def pair(file):
    data = np.load(SAMPLE / "first_stream.npz")
    i = int(data["ids"][500])
    x = data["images"][500:501]
    y = pixels(x, noise_field([i]), 0.05)[0]
    fig, axes = plt.subplots(1, 2, figsize=(5, 2.65), layout="constrained")
    for ax, image, title in zip(axes, [x[0], y], ["Clean", "Noise σ = 0.05"]):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    fig.supxlabel(
        f"Image 501  ·  ID {i}  ·  {data['classes'][data['labels'][500]]}", fontsize=11
    )
    finish(fig, file)


def mistake(file):
    case = np.load(SAMPLE / "case.npz")
    classes = np.load(SAMPLE / "first_stream.npz")["classes"]
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.9), layout="constrained")
    for ax, image, label in zip(
        axes, ["clean", "shifted"], ["Original", "Noise σ = 0.05"]
    ):
        ax.imshow(case[image], interpolation="nearest")
        ax.set_title(label, fontsize=12)
        ax.set_axis_off()
    fig.supxlabel(
        f"ID {case['id']}  ·  True {classes[case['label']]}  ·  Predicted {classes[case['pred']]} ({case['confidence']:.2%})",
        fontsize=10,
    )
    finish(fig, file)


def performance(metrics, summary):
    fig, ax = plt.subplots(figsize=(7.5, 4.1), layout="constrained")
    guide(ax)
    for index, (model, label) in enumerate(
        zip(["seed89", "seed90", "seed91"], ["Primary CNN", "Seed 90", "Seed 91"])
    ):
        data = [
            r
            for r in metrics
            if r["model"] == model and r["family"] in ("noise", "clean")
        ]
        x = [float(r["severity"]) for r in data]
        ax.plot(
            x,
            [float(r["accuracy"]) for r in data],
            "o-",
            label=label,
            color=PALETTE[index],
            lw=2.3,
        )
    ax.set(xlabel="Gaussian noise σ on [0, 1] RGB", ylabel="Test accuracy", xticks=x)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Accuracy on the same 10,000 images")
    ax.legend(fontsize=10)
    finish(fig, FIG / "severity.png")
    rows = [
        r for r in summary if r["model"] == "seed89" and r["condition"] == "noise_0.05"
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(9.2, 4.1), sharey=True, layout="constrained"
    )
    for ax, method, title in zip(axes, ["mean", "ks"], ["Mean uncertainty", "Max KS"]):
        group = [r for r in rows if r["method"] == method]
        for j, (label, key, color) in enumerate(
            [("Clean", "clean_only", BLUE), ("Changed", "changed_only", FIRE)]
        ):
            values = [int(r[key]) + int(r["both"]) for r in group]
            bars = ax.bar(
                np.arange(3) + 0.36 * (j - 0.5), values, 0.34, label=label, color=color
            )
            ax.bar_label(bars, padding=2)
        ax.set_title(title)
        guide(ax)
        ax.set(ylim=(0, 12.6), yticks=[0, 2, 4, 6, 8, 10])
        ax.set_xticks([0, 1, 2], ["50 / 5%", "25 / 5%", "50 / 10%"])
        ax.set_xlabel("Window size / nominal rate")
        ax.legend(ncol=2, loc="upper left", fontsize=9)
    axes[0].set_ylabel("Streams alerting by 250 images (of 10)")
    finish(fig, FIG / "tradeoff.png")


def diagnostic(metrics):
    rows = [
        r
        for r in metrics
        if r["model"] == "seed89" and r["family"] in ("clean", "noise")
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.8), layout="constrained")
    for ax, key, title in zip(
        axes, ("auroc", "ap"), ("Error AUROC", "Average precision")
    ):
        guide(ax)
        x = [float(r["severity"]) for r in rows]
        for name, color in zip(("msp", "entropy", "energy"), PALETTE):
            ax.plot(
                x,
                [float(r[f"{name}_{key}"]) for r in rows],
                "o-",
                color=color,
                label=name.upper() if name == "msp" else name.title(),
                lw=2,
            )
        if key == "ap":
            ax.plot(
                x,
                [float(r["prevalence"]) for r in rows],
                "--",
                color=INK,
                label="Error rate",
            )
        ax.set_title(title)
        ax.set_xlabel("Gaussian noise σ")
        ax.set_xticks(x)
        ax.legend(fontsize=9, loc="best", ncol=2)
    finish(fig, FIG / "ranking.png")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, cond, title in zip(
        axes, ["clean", "noise_0.05"], ["Clean", "Noise σ = 0.05"]
    ):
        guide(ax)
        arr = np.load(RESULTS / "evidence" / f"seed89_{cond}.npz")
        for error, color, label in [
            (False, TEAL, "Correct"),
            (True, FIRE, "Incorrect"),
        ]:
            conf = 1 - arr["msp"][arr["error"] == error]
            ax.hist(
                conf,
                bins=np.linspace(0.1, 1, 19),
                density=True,
                color=color,
                alpha=0.72,
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel("Top-class probability")
        ax.legend(fontsize=9)
    axes[0].set_ylabel("Density within group")
    finish(fig, FIG / "confidence.png")
    fig, ax = plt.subplots(figsize=(6.8, 4.3), layout="constrained")
    guide(ax)
    ax.plot([0, 1], [0, 1], "--", color=INK, label="Perfect calibration")
    for cond, label, color in [
        ("clean", "Clean", TEAL),
        ("noise_0.05", "Noise σ = 0.05", FIRE),
    ]:
        arr = np.load(RESULTS / "evidence" / f"seed89_{cond}.npz")
        n, c, a = reliability(1 - arr["msp"], ~arr["error"])
        ok = n > 0
        ax.plot(c[ok], a[ok], color=color, label=label, lw=1.5)
        ax.scatter(c[ok], a[ok], s=2 + n[ok] * 0.09, color=color)
    ax.set_title("Larger points represent more predictions", fontsize=13)
    ax.set(
        xlabel="Mean confidence in bin",
        ylabel="Observed accuracy",
        xlim=(0, 1.02),
        ylim=(0, 1.02),
    )
    ax.legend(fontsize=9)
    finish(fig, FIG / "calibration.png")
    history = read("training/history89.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.1, 3.6), layout="constrained")
    for ax, key, title in zip(
        axes, ["loss", "accuracy"], ["Cross-entropy (nats)", "Classification accuracy"]
    ):
        guide(ax)
        for stage, label, color in zip(
            ["train", "val"], ["Training", "Validation"], [TEAL, FIRE]
        ):
            ax.plot(
                [int(r["epoch"]) for r in history],
                [float(r[stage + "_" + key]) for r in history],
                "o-",
                color=color,
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=9)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    finish(fig, FIG / "training.png")


def main():
    FIG.mkdir(exist_ok=True)
    pair(FIG / "pair.png")
    if (SAMPLE / "case.npz").exists():
        mistake(FIG / "mistake.png")
    rows = [
        r
        for r in read("windows.csv")
        if r["model"] == "seed89"
        and r["stream"] == "0"
        and int(r["w"]) == 50
        and float(r["alpha"]) == 0.05
        and r["condition"] in ("clean", "noise_0.05")
    ]
    trace(rows, FIG / "trace.png")
    metrics = read("metrics.csv")
    performance(metrics, read("summary.csv"))
    from .paired import HERE, plot

    subset = [
        r
        for r in read("summary.csv")
        if r["model"] == "seed89"
        and r["condition"] == "noise_0.05"
        and r["w"] == "50"
        and r["alpha"] == "0.05"
    ]
    with (HERE / "paired.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(subset[0]))
        writer.writeheader()
        writer.writerows(subset)
    plot()
    diagnostic(metrics)
    official = sorted(set(r["family"] for r in metrics) - {"clean", "noise"})
    if official:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        guide(ax)
        for fam, color in zip(official, PALETTE):
            rows = [r for r in metrics if r["family"] == fam]
            ax.plot(
                [int(r["severity"]) for r in rows],
                [float(r["accuracy"]) for r in rows],
                "o-",
                label=fam.replace("_", " ").title(),
                color=color,
                lw=2,
            )
        ax.axhline(float(metrics[0]["accuracy"]), ls="--", color=INK, label="Clean")
        ax.set(xlabel="CIFAR-10-C severity", ylabel="Accuracy", xticks=range(1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=9, bbox_to_anchor=(1, 0.8))
        ax.set_title("Five corruptions on the primary CNN")
        finish(fig, FIG / "official.png")
    print("Rebuilt charts in results/figures")


if __name__ == "__main__":
    main()
