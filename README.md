# Detecting Model Failure Under Distribution Shift

Reid Sendroff | Harvard Extension School | CSCI E-89

[Presentation notebook](Presentation.ipynb) · [Results](findings/) · [CNN and experiments](src/)

I trained a CNN on CIFAR-10 and added Gaussian noise (σ = 0.05) to the test images. Accuracy dropped from 68.16% to 66.44%. Of the three scores I tested, 1 − max softmax probability ranked mistakes best (0.793 AUROC, 0.621 average precision).

I also replayed ten image streams with noise starting after image 500. Within the next 250 images, both monitors flagged 6 of 10 noisy streams. On the same clean images, the Kolmogorov–Smirnov monitor flagged one stream and mean uncertainty flagged six.

## Reproduce the notebook

The notebook includes saved outputs. To rerun it, use Python 3.11 and run these commands from the repo root to generate the checkpoints, sample data and plots.

```bash
python -m pip install -r requirements.txt pandas notebook
python -m src.data --official
python -m src.train --seeds 89 90 91
python -m src.experiment --official
python -m visualization.plots
python -m notebook Presentation.ipynb
```

Tests: `python -m unittest discover -s tests`

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [CIFAR-10-C](https://zenodo.org/records/2535967) by Hendrycks and Dietterich ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) · [Softmax confidence](https://arxiv.org/abs/1610.02136) · [Energy](https://arxiv.org/abs/2010.03759) · [Shift detection](https://arxiv.org/abs/1810.11953)
