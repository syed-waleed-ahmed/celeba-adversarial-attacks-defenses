# Contributing

This repository is the Deep Learning final project of Group 16: a ResNet-18 classifier for
the CelebA Smiling attribute, attacked with FGSM and PGD and defended with FGSM adversarial
training. The project is finished and maintained on a best-effort basis. The results in
`results/metrics/` stay as they were submitted, and Dependabot keeps the lower bounds in the
requirements files current, so the most useful contributions help others reproduce the work.
The code as submitted is
[release 1.0.0](https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/releases/tag/v1.0.0).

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

Use Python 3.12, as CI does, or newer. Set up a virtual environment, PyTorch and
`requirements.txt` as the README's [Setup](README.md#setup) describes, and run the scripts as in
[Running the experiments](README.md#running-the-experiments). For the checks, install
`requirements-dev.txt`, which includes `requirements.txt`. The CPU build of PyTorch is enough
for them, and it is what CI uses:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

## Checks

Run these from the repository root before opening a pull request:

```bash
ruff check .
ruff format --check .
python -m pytest -v tests
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the same and also
`python -m compileall -q .`. That one takes minutes in a folder that holds a virtual
environment, because it compiles the installed packages too.

The tests train nothing on real data, do not download CelebA and fetch no pretrained weights.
They check that every change of a pixel stays within epsilon, that training keeps the best
epoch, and that the four scripts run one after the other on small random images and write
metrics files with the layout of the published ones.

A change to training, the attacks, the defense or evaluation should also be run with the
affected experiment script. Say in the pull request which scripts you ran, on what
hardware, and whether the numbers in `results/metrics/` changed.

## Conventions

- Scripts run as modules from the repository root (`python -m experiments.run_attack`),
  so their imports resolve from there.
- Experiment settings and the names of the result files live in `config.py`.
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
