---
name: Bug report
about: Report a setup or script failure, or results that differ from the README
title: "[Bug] "
labels: bug
assignees: ""
---

## Description

A clear and concise description of the bug.

## Where it happens

- [ ] Setup (`requirements.txt`, PyTorch or torchvision)
- [ ] CelebA download or loading (`data/`)
- [ ] Baseline training (`python -m experiments.run_baseline`)
- [ ] Attacks on the baseline (`python -m experiments.run_attack`)
- [ ] Adversarial training (`python -m experiments.run_defense`)
- [ ] Comparison plot (`python -m experiments.compare_results`)
- [ ] Tests or CI
- [ ] Documentation

## Steps to reproduce

1. Command run from the repository root (for example: `python -m experiments.run_attack`)
2. ...

If a script fails straight away, check that the step before it finished:
`run_attack` loads the checkpoint `run_baseline` saves to `results/checkpoints/`, and
`compare_results` reads the metrics files `run_attack` and `run_defense` write to
`results/metrics/`.

## Expected behavior

What you expected to happen.

## Actual behavior

What actually happened. Please include:

- The full traceback or the relevant terminal output.
- For results that differ from the README: the numbers you got, and any change you
  made to `config.py`.

Please do not attach CelebA images or adversarial examples made from them: the
dataset's terms do not allow redistributing any part of it.

## Environment

- OS:
- Python version (`python --version`; CI uses 3.12):
- PyTorch and torchvision versions (`python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"`):
- Device (CPU, or the CUDA GPU model):

## Additional context

Anything else that might help.
