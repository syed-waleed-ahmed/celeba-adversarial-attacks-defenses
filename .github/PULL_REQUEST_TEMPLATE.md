# Summary

<!-- What does this change do, and why? -->

## Related issues

<!-- e.g. Closes #123 -->

## Type of change

- [ ] Bug fix
- [ ] Reproduction fix (setup, dependencies or dataset loading)
- [ ] Documentation
- [ ] Tests or CI

## Checklist

- [ ] `python -m compileall -q .` and `python -m pytest -v tests` pass (the checks CI runs)
- [ ] If the change touches training, the attacks, the defense or evaluation: the affected experiment scripts were run (say which, on what hardware, and whether the numbers changed)
- [ ] The numbers in `results/metrics/` and the README are unchanged, or this pull request describes the run that changed them
- [ ] Epsilons stay in pixel space, and evaluation still uses only the test split
- [ ] New tests need neither CelebA nor pretrained weights
- [ ] Documentation updated (README) if behaviour changed
- [ ] No CelebA files, images made from them, or checkpoints are included
