# Adversarial Attacks and Defenses on the CelebA Dataset

PyTorch code that trains a ResNet-18 to recognize smiles in the face images of CelebA, attacks it
with small changes to the pixels (FGSM and PGD), and measures how much adversarial training helps.
It is the final project of Group 16 for the course Deep Learning at the University of Twente.

[![CI](https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/actions/workflows/ci.yml/badge.svg)](https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/syed-waleed-ahmed/celeba-adversarial-attacks-defenses?sort=semver)](https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/releases/latest)
[![Python 3.12 or newer](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

![Test accuracy against epsilon. Under PGD both models fall from 93% to almost 0% at 4/255. Under
FGSM the baseline falls to 22% at 8/255, while the defended model rises to almost 100%.](docs/accuracy-vs-epsilon.png)

*Epsilon (ε) is the largest change of a pixel, on a scale where 1 is the whole range from black to
white.*

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Setup](#setup)
- [Running the experiments](#running-the-experiments)
- [Reproducibility](#reproducibility)
- [References](#references)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [Security](#security)
- [Authors](#authors)
- [License](#license)

## Results

Accuracy on the test split of CelebA for the attribute `Smiling`:

| ε | FGSM, baseline | FGSM, defended | PGD, baseline | PGD, defended |
|---:|---:|---:|---:|---:|
| 0 (clean) | 93.04% | 92.92% | 93.04% | 92.92% |
| 1/255 | 66.31% | 66.84% | 65.98% | 66.48% |
| 2/255 | 47.04% | 45.30% | 14.02% | 16.52% |
| 4/255 | 25.27% | 75.32% | 0.05% | 0.77% |
| 8/255 | 22.13% | 99.95% | 0.00% | 0.01% |
| 16/255 | 41.08% | 96.76% | 0.00% | 0.00% |

- **The baseline is fragile.** PGD needs a change of 4/255 per pixel to bring it from 93% to 0.05%.
- **Training on FGSM does not make the model robust.** PGD, the stronger attack, still brings it
  to 0.77% at 4/255.
- **The high accuracy under FGSM is misleading.** At 8/255, the epsilon of the training, the
  defended model does better on attacked images than on clean ones. This fits the label leaking
  that Kurakin et al. describe: FGSM uses the correct label to compute its change, and the model
  learns to read the label from that change.

The numbers come from the files in [`results/metrics/`](results/metrics/), and `compare_results`
draws the plot from them.

## How it works

- **Data:** the training, validation and test split of CelebA. Training keeps the epoch with the
  best accuracy on the validation split, and every number above is from the test split.
- **Model:** a ResNet-18 with ImageNet weights and a new last layer for two classes.
- **Attacks:** FGSM takes one step in the direction that raises the loss. PGD takes ten smaller
  steps from a random start and stays within ε. Both are white-box attacks: they know the model
  and its weights. ε is given in pixel space and converted to the normalized space of the model.
- **Defense:** half of every training batch, chosen at random, is replaced by its FGSM version at
  ε = 8/255.

## Project structure

```
.
├── config.py                # All settings, and the names of the result files
├── data/                    # CelebA loader and image normalization
├── models/                  # The classifier, its checkpoints and the random seed
├── attacks/                 # FGSM and PGD
├── training/                # Training loop
├── defenses/                # Adversarial training
├── evaluation/              # Accuracy, metrics files, plots and example images
├── experiments/             # The four scripts to run
├── results/
│   ├── metrics/             # Accuracy of both models, as JSON
│   ├── checkpoints/         # Trained models (not in git)
│   ├── figures/             # Plots (not in git)
│   └── adv_examples/        # Attacked images (not in git)
├── tests/                   # Tests that need neither CelebA nor a GPU
├── requirements.txt         # What the experiments need, except PyTorch
└── requirements-dev.txt     # The same, and the tools for the checks
```

## Setup

Use Python 3.12 or newer; the packages in `requirements.txt` need it. Create and activate a virtual
environment:

```bash
# macOS and Linux
python3 -m venv .venv
source .venv/bin/activate
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

`requirements.txt` does not list PyTorch, because the right build depends on your platform and CUDA
version. Install `torch` and `torchvision` as
[pytorch.org](https://pytorch.org/get-started/locally/) shows, then the rest:

```bash
pip install -r requirements.txt
```

## Running the experiments

Run the scripts from the root of the repository, in this order. The first one downloads CelebA to
`data/celeba/`, and both training scripts fetch the ImageNet weights of ResNet-18.

| Command | What it does | What it saves in `results/` |
|---|---|---|
| `python -m experiments.run_baseline` | Trains the baseline on clean images | `checkpoints/baseline_resnet18_smiling_best.pt` |
| `python -m experiments.run_attack` | Attacks the baseline with FGSM and PGD | Its metrics and plot, and example images in `adv_examples/baseline/` |
| `python -m experiments.run_defense` | Trains the defended model, then attacks it | `checkpoints/defended_fgsm_resnet18_smiling_best.pt`, its metrics and plot |
| `python -m experiments.compare_results` | Compares both models | `figures/compare_baseline_vs_defense_smiling.png` |

`compare_results` reads only the metrics files, so it also works in a fresh clone. The settings are
in [`config.py`](config.py): attribute, image size, batch size, epochs, epsilons, PGD steps, defense
and seed. `run_attack` and `run_defense` overwrite the metrics files behind the table above.

## Reproducibility

`run_baseline`, `run_attack` and `run_defense` set the random seed of `config.py`. PyTorch's
deterministic mode is off, so a rerun on a GPU can still give slightly different numbers. The
results of the baseline were measured before `run_attack` set a seed, so the random start of their
PGD attack cannot be repeated.

## References

- Szegedy et al., *Intriguing Properties of Neural Networks*, ICLR 2014
- Goodfellow et al., *Explaining and Harnessing Adversarial Examples*, ICLR 2015
- Kurakin et al., *Adversarial Machine Learning at Scale*, ICLR 2017
- Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018

## Documentation

| Document | Contents |
|---|---|
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | How to set up, run and check a change, and what fits this project |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed in each release |
| [`CITATION.cff`](CITATION.cff) | How to cite this work |

## Contributing

Reports of problems with reproducing the work are the most useful help.
[CONTRIBUTING.md](CONTRIBUTING.md) says what is welcome, and the
[Code of Conduct](CODE_OF_CONDUCT.md) applies.

## Security

Please report a vulnerability privately, as [SECURITY.md](SECURITY.md) describes.

## Authors

Group 16:

- Rosen Stoev
- Syed Waleed Ahmed
- Alan Nessipbayev
- Matthijs van der Bent

## License

Released under the [MIT License](LICENSE). Copyright is held jointly by the four authors above. The
license covers the code only: CelebA has
[its own terms](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html).
