# CLAUDE.md

Guidance for AI coding agents working in this repository. The [README](README.md) has the experiment walkthrough.

## What this is

A university Deep Learning project: FGSM and PGD white-box attacks on a ResNet-18 that classifies the CelebA
`Smiling` attribute, and FGSM adversarial training as the defense. PyTorch, run as `python -m experiments.<script>`
from the repository root. There is no package, API or UI.

## Environment

```bash
uv venv --seed --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt torch torchvision --torch-backend auto
```

`--torch-backend auto` picks the CUDA build matching the local NVIDIA driver, or the CPU build when there is none.
`requirements.txt` does not list torch, see the README.

## Commands

Run everything from the repository root, through the venv:

```bash
.venv/Scripts/python -m pytest                          # 36 smoke tests, no dataset or weights needed
.venv/Scripts/python -m pytest tests/test_smoke.py -k zero_eps
.venv/Scripts/python -m experiments.run_baseline        # train, then results/checkpoints/baseline_*.pt
.venv/Scripts/python -m experiments.run_attack          # needs the baseline checkpoint
.venv/Scripts/python -m experiments.run_defense         # adversarial training, then attack evaluation
.venv/Scripts/python -m experiments.compare_results     # plots from the two committed metrics JSON files
```

CI (`.github/workflows/ci.yml`, Ubuntu, CPU torch, `MPLBACKEND=Agg`) runs `python -m compileall -q .` and
`python -m pytest -v tests`, and nothing else. black, isort and flake8 are listed in `requirements.txt` as optional
dev tools, with no config and no CI step.

## Architecture in brief

- `config.py` holds every setting as dataclasses (`DataConfig`, `TrainConfig`, `AttackConfig`, `Paths`), including
  the seed, `eps_list` and the PGD steps. The `experiments/` scripts read from it; there are no CLI flags.
- `experiments/` are the entry points. They chain through files: `run_baseline` writes a checkpoint, `run_attack`
  and `run_defense` read or write checkpoints and write `results/metrics/*.json`, `compare_results` reads both JSONs.
- `attacks/` (FGSM, PGD, shared normalization helpers), `defenses/adversarial_training.py`, `training/`,
  `evaluation/` (accuracy under attack, plots, saved example images), `models/resnet_classifier.py`, `data/`.

## Conventions

- Attacks run in ImageNet-normalized input space while epsilon is given in pixel space: convert with
  `eps_pixel_to_norm` and clamp with `clamp_normalized` (both in `attacks/attack_utils.py`). The tests assert every
  perturbation stays inside the epsilon ball in pixel space.
- Evaluation uses the test split only; the seed lives in `TrainConfig`.
- Workflows pin every action to a full commit SHA with a `# vX.Y.Z` comment, which Dependabot updates, and check
  out with `persist-credentials: false`. Keep both when adding a step.

## Gotchas

- `.gitignore` excludes `results/*` (figures, adversarial examples, checkpoints, logs) except `results/metrics/`.
  Those two JSON files are the source of the README's numbers, and `run_attack` and `run_defense` overwrite them,
  so update the README figures when they change.
- `data/data_loader.py` is what the experiments import; `data/celeba_dataset.py` is a near copy that nothing
  imports (only the import test touches it). Change both or neither.
- `make_loaders` passes `download=True` for the train split only; the dataset lives in `data/celeba/` (gitignored).
  `run_baseline` also fetches ImageNet weights (`pretrained=True`); the tests build the model with
  `pretrained=False`.
- `tests/test_smoke.py` imports every module in the repo, so a new top-level `.py` file that fails to import
  breaks the suite.

## Knowledge graph

`graphify-out/` holds a locally generated graphify knowledge graph of this repository; it is gitignored.

- For architecture questions, read `graphify-out/GRAPH_REPORT.md` (most connected nodes and communities) before
  opening many files. Leave the folder out of searches and edits.
- After changing code, refresh it with `graphify update .` (AST only, no LLM calls).
