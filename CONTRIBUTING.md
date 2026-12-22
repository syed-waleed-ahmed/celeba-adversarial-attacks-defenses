# Contributing

This repository is the Deep Learning final project of Group 16: a ResNet-18 classifier for
the CelebA Smiling attribute, attacked with FGSM and PGD and defended with FGSM adversarial
training. The project is finished and maintained on a best-effort basis. The code and the
results in `results/metrics/` stay as they were submitted, and Dependabot keeps the lower
bounds in `requirements.txt` current, so the most useful contributions help others
reproduce the work.

By participating, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## What is welcome

- Reports of problems reproducing the work: an install that fails, a CelebA download that
  fails, a script that stops part-way, or numbers that differ from `results/metrics/`.
- Fixes to the documentation (the README, docstrings and comments).
- Small fixes to the code that keep the results the README reports.

Please do not commit CelebA or anything made from it. `torchvision.datasets.CelebA`
downloads the dataset into `data/celeba/` the first time a script loads it, and
`.gitignore` keeps it out of git, together with the checkpoints, the figures and the
adversarial example images the scripts save under `results/`. CelebA has its own terms,
set by its authors on the [CelebA page](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html):
non-commercial research use only, and no further copying or distribution of any part of
it. The adversarial examples are CelebA images too, so the same applies to them. This
repository's MIT License covers the code only.

## Development setup

Use Python 3.12, as CI does, or newer. Create and activate a virtual environment as the
README's [Setup Instructions](README.md#setup-instructions) describe. `requirements.txt`
leaves PyTorch out, so install `torch` and `torchvision` for your platform and CUDA version
from [pytorch.org](https://pytorch.org/get-started/locally/) first, then the rest:

```bash
pip install -r requirements.txt
```

For the checks alone, the CPU build and three packages are enough; this is what CI installs:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install numpy matplotlib pytest
```

Run the experiments from the repository root, in the README's order:

```bash
python -m experiments.run_baseline     # train the baseline, save its best checkpoint
python -m experiments.run_attack       # FGSM and PGD against the baseline
python -m experiments.run_defense      # FGSM adversarial training, then the same attacks
python -m experiments.compare_results  # baseline vs defended plot
```

`run_attack` loads the checkpoint that `run_baseline` saves to `results/checkpoints/`, and
`compare_results` reads the metrics files that `run_attack` and `run_defense` write to
`results/metrics/`. The first script to load the data downloads CelebA, and both training
scripts fetch ImageNet weights for ResNet-18. The settings (attribute, image size, batch
size, epochs, epsilons, PGD steps and seed) are in [`config.py`](config.py).

## Checks

CI is a smoke test: it trains nothing, does not download CelebA and fetches no pretrained
weights. It installs the CPU build of PyTorch and runs these from the repository root, with
`MPLBACKEND=Agg` so matplotlib needs no display. Run the same before opening a pull
request:

```bash
python -m compileall -q .
python -m pytest -v tests
```

[`tests/test_smoke.py`](tests/test_smoke.py) imports every module, builds ResNet-18 without
pretrained weights, runs FGSM and PGD on a small random batch at each non-zero epsilon in
`config.py`, and checks the output shapes and that every perturbation stays inside the
epsilon ball in pixel space. The workflow is
[`.github/workflows/ci.yml`](.github/workflows/ci.yml).

A change to training, the attacks, the defense or evaluation should also be run with the
affected experiment script. Say in the pull request which scripts you ran, on what
hardware, and whether the numbers in `results/metrics/` changed.

## Conventions

- Scripts run as modules from the repository root (`python -m experiments.run_attack`),
  so their imports resolve from there.
- Experiment settings live in the dataclasses in `config.py`.
- Epsilons are given in pixel space (the [0, 1] scale, such as `8/255`). The attacks work
  on normalized inputs and convert epsilon with the helpers in `attacks/attack_utils.py`.
- The validation split picks the best checkpoint; evaluation uses only the test split.
- The JSON files in `results/metrics/` hold the numbers the README reports. Do not edit
  them by hand: a change that alters them needs the run that produced the new numbers,
  described in the pull request, and the README updated to match.
- Checkpoints are loaded with `torch.load(..., weights_only=True)` in
  `models/model_utils.py`; keep it that way (see [`SECURITY.md`](SECURITY.md)).
- Tests, like the existing ones, need neither CelebA nor pretrained weights, so they run
  in CI on a CPU.
- Contributions are accepted under the MIT License, like the rest of the code (see
  [`LICENSE`](LICENSE)).

## Pull requests

1. Create a branch from `main`.
2. Keep the change focused, and update the README if behaviour changes.
3. Run the checks above, and the affected experiment scripts if the change touches
   training, the attacks, the defense or evaluation.
4. Open a pull request describing the motivation and the change.

## Reporting issues

Use the issue templates. For a bug, include the command you ran, the full traceback or
output, your Python, PyTorch and torchvision versions, and whether you ran on a CPU or a
CUDA GPU. Please do not attach CelebA images or adversarial examples made from them.

Do not report security vulnerabilities as public issues. Follow the
[security policy](SECURITY.md) instead.
