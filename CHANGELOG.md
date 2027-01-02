# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.5] - 2027-01-02

The published results are unchanged: no experiment was rerun.

### Changed

- **`requirements.txt` asks for numpy 2.6.0 or newer** (#25). The minimum was 2.5.5.

## [1.0.4] - 2026-12-25

The published results are unchanged: no experiment was rerun.

### Fixed

- **The example images use the PGD settings of `config.py`.** `run_attack` passed them to the evaluation only, so the images always came from 10 steps of 2/255. With the default settings nothing changes.

### Changed

- **`requirements.txt` lists only what the code uses:** gdown, matplotlib and numpy. pandas, scikit-learn, tqdm, rich, Pillow, PyYAML, tensorboard and wandb are gone. The tools for the checks are in the new `requirements-dev.txt`, with ruff in place of black, isort and flake8.
- The method, the epsilon and the clean share of the adversarial training are settings in `config.py` (`DefenseConfig`).
- The plots show the epsilons in units of 1/255 and the accuracy in percent. `run_defense` also prints the training accuracy of each epoch.
- The README shows the results as a table and a plot, and explains why the high accuracy under FGSM is misleading.

## [1.0.3] - 2026-12-23

A reproducibility fix. The published results are unchanged: no experiment was rerun.

### Fixed

- **`experiments/run_attack.py` sets the random seed** (#20). PGD starts from a random point, so without a seed every run attacked the baseline from a different start and could give slightly different numbers. The script now uses the same seed as the two training scripts, from `config.py`. The baseline results in the README were measured before this change, and results on a GPU can still differ slightly, because PyTorch's deterministic mode stays off.
- The README says exactly which scripts set a seed (#19).

### Added

- A test that runs the attack from two different random states and compares the attacked images (#20). The smoke tests now number 37.

## [1.0.2] - 2026-12-22

A maintenance release. The experiments and their results are unchanged.

### Changed

- **The pinned packages move to their current releases** (#17). numpy 2.5.5 and scikit-learn 1.10.0 need **Python 3.12 or newer**, which the README and the contributing guide now say (#18). Dependabot keeps the Python packages current from here on (#16).
- CI runs on Python 3.12, with a time limit for each job (#11, #12).

### Added

- A contributing guide, a code of conduct and issue templates (#13), and the supported versions in `SECURITY.md` (#15).

## [1.0.1] - 2026-12-14

A maintenance release of the Deep Learning final project (University of Twente, Group 16). The experiments and their results are unchanged.

### Security

- **Checkpoints load with `torch.load(weights_only=True)`.** A checkpoint holds only tensors, numbers and strings, so nothing changes for the files this code writes, while a crafted file can no longer run code when it is loaded, whatever torch version is installed (#10).

### Added

- **CI** byte-compiles the repository and runs smoke tests that build the ResNet-18 without pretrained weights and check that FGSM and PGD perturbations stay inside the epsilon ball in pixel space; no dataset or weights are downloaded (#5).
- **MIT License** (#6), and CI, release, Python and license badges in the README (#7). The README matches the code (#4).
- **`SECURITY.md`** describes private vulnerability reporting (#10).

### CI

- Dependabot keeps GitHub Actions current (#8, #9); every action is pinned to a full commit SHA and checkout runs with `persist-credentials: false` (#10).

## [1.0.0] - 2026-11-26

First release: the Deep Learning final project (University of Twente, Group 16), as submitted.

- A ResNet-18, pretrained on ImageNet, classifies the CelebA "Smiling" attribute.
- FGSM and PGD white-box attacks measure how accuracy falls as the perturbation budget (epsilon) grows.
- FGSM adversarial training is evaluated as the defense, against both attacks.
- The test accuracy behind every plot is committed in `results/metrics/`.

Stack: Python, PyTorch, torchvision.

[Unreleased]: https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/compare/v1.0.5...HEAD
[1.0.5]: https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/compare/v1.0.4...v1.0.5
[1.0.4]: https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/compare/v1.0.3...v1.0.4
[1.0.3]: https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/compare/v1.0.2...v1.0.3
[1.0.2]: https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/syed-waleed-ahmed/celeba-adversarial-attacks-defenses/releases/tag/v1.0.0
