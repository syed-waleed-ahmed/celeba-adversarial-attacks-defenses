## What and why

<!-- What does this change, and what problem does it solve? Link the issue, for example "Fixes #123". -->

## How it was tested

<!-- The commands you ran, on what hardware, and whether any number changed. -->

## Checklist

- [ ] `ruff check .`, `ruff format --check .` and `python -m pytest -v tests` pass (the checks CI runs)
- [ ] If the change touches training, the attacks, the defense or evaluation: the affected experiment scripts were run (say which, on what hardware, and whether the numbers changed)
- [ ] The numbers in `results/metrics/` and the README are unchanged, or this pull request describes the run that changed them
- [ ] Epsilons stay in pixel space, and evaluation still uses only the test split
- [ ] New tests need neither CelebA nor pretrained weights
- [ ] Documentation updated (README) if behaviour changed
- [ ] No CelebA files, images made from them, or checkpoints are included
