# Detecting Model Failure Under Distribution Shift

Reid Sendroff · Harvard Extension School · CSCI E-89 Deep Learning · Project 78

Can a CNN flag likely mistakes before labels arrive? I tested two questions on CIFAR-10. Did the predictions change across a stream of images? Which individual predictions were most likely wrong?

## Detecting a change

Each of ten streams contained 1,000 images. I replayed the same images in the same order, adding Gaussian noise after image 500 in one copy. Every 50 images, two monitors checked the CNN outputs against a clean reference. One tracked average uncertainty. The other used the largest Kolmogorov–Smirnov distance across ten class probabilities.

Within 250 images, both monitors flagged six of ten noisy streams. Mean uncertainty also flagged six clean controls. KS flagged one.

![Paired alerts for the same ten streams](visualization/paired.png)

Both monitors missed a 2.4 percentage point accuracy drop in one stream. In another, both fired while accuracy improved by two points. An alarm gives a reason to investigate. Measuring harm still requires labels.

## Ranking individual errors

For the primary CNN, accuracy across all 10,000 test images fell from 68.16% to 66.44% under Gaussian noise with a standard deviation of 0.05 on a zero-to-one scale. Incorrect predictions were the positive class.

| Score | AUROC | Average precision |
|---|---:|---:|
| 1 − maximum softmax probability | 0.793 | 0.621 |
| Entropy | 0.782 | 0.603 |
| Energy | 0.744 | 0.563 |

The simplest score ranked a randomly chosen error above a randomly chosen correct prediction about 79% of the time. The noisy error rate was 33.56%.

[Training curves](findings/training.png) · [First replay](findings/trace.png) · [Corruptions](findings/official.png) · [Metrics](findings/metrics.csv) · [Monitor results](findings/summary.csv) · [Stream outcomes](findings/stream_outcomes.csv)

## Run the project

Use Python 3.11 in a virtual environment. These commands run the unit tests and rebuild the chart from saved counts.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests
    python -m visualization.paired

To reproduce the experiments, download the data and train the three CNNs. The training split reserves 5,000 images for validation, 2,500 for reference and 2,500 for threshold calibration, leaving 40,000 for training. Seed 89 is the primary run.

    python -m src.data
    python -m src.train --seeds 89 90 91
    python -m src.experiment
    python -m src.demo
    python -m unittest discover -s integration
    python -m visualization.plots

Add --official to both src.data and src.experiment for the five corruption families. Fresh runs write to results/. Saved results are in findings/.

## Sources

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [CIFAR-10-C](https://zenodo.org/records/2535967) by Hendrycks and Dietterich ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) · [Softmax confidence](https://arxiv.org/abs/1610.02136) · [Energy](https://arxiv.org/abs/2010.03759) · [Shift detection](https://arxiv.org/abs/1810.11953)
