"""Runs the scripts from end to end on small random images, in a temporary folder."""

import json
from functools import partial
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18

from attacks import attack
from config import AttackConfig, TrainConfig
from experiments import compare_results, run_attack, run_baseline, run_defense
from models import resnet_classifier

COMMITTED_METRICS = Path(__file__).parents[1] / "results" / "metrics"


@pytest.fixture(autouse=True)
def small_experiment(monkeypatch, tmp_path):
    """Random images instead of CelebA, no pretrained weights, and one epoch."""
    images = TensorDataset(torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 1, 0]))
    loaders = tuple(DataLoader(images, batch_size=2) for _ in range(3))
    for script in (run_baseline, run_attack, run_defense):
        monkeypatch.setattr(script, "make_loaders", lambda cfg: loaders)
        monkeypatch.setattr(script, "TrainConfig", partial(TrainConfig, epochs=1))
    monkeypatch.setattr(resnet_classifier, "resnet18", lambda weights: resnet18())
    monkeypatch.chdir(tmp_path)


def layout(metrics):
    """The metrics with every accuracy left out."""
    return [
        (key, list(value)) if isinstance(value, dict) else key for key, value in metrics.items()
    ]


def test_the_scripts_build_on_each_other_and_write_every_result():
    run_baseline.main()
    run_attack.main()
    run_defense.main()
    compare_results.main()

    written = {path.as_posix() for path in Path("results").rglob("*") if path.is_file()}
    assert written == {
        "results/checkpoints/baseline_resnet18_smiling_best.pt",
        "results/checkpoints/defended_fgsm_resnet18_smiling_best.pt",
        "results/metrics/baseline_attack_smiling.json",
        "results/metrics/defended_fgsm_smiling.json",
        "results/figures/baseline_acc_vs_eps_smiling.png",
        "results/figures/defended_fgsm_acc_vs_eps_smiling.png",
        "results/figures/compare_baseline_vs_defense_smiling.png",
        "results/adv_examples/baseline/clean_eps0.031373.png",
        "results/adv_examples/baseline/fgsm_eps0.031373.png",
        "results/adv_examples/baseline/pgd_eps0.031373.png",
        "results/adv_examples/baseline/delta_fgsm_raw_eps0.031373.png",
        "results/adv_examples/baseline/delta_fgsm_scaled_eps0.031373.png",
        "results/adv_examples/baseline/delta_pgd_raw_eps0.031373.png",
        "results/adv_examples/baseline/delta_pgd_scaled_eps0.031373.png",
    }
    for committed in COMMITTED_METRICS.glob("*.json"):
        new = json.loads((Path("results/metrics") / committed.name).read_text(encoding="utf-8"))
        assert layout(new) == layout(json.loads(committed.read_text(encoding="utf-8")))


def test_run_attack_gives_the_same_images_every_time():
    """PGD starts from a random point, so its results repeat only if run_attack sets the seed."""
    run_baseline.main()

    images = []
    for state_before in (1, 2):
        torch.manual_seed(state_before)
        run_attack.main()
        images.append(Path("results/adv_examples/baseline/pgd_eps0.031373.png").read_bytes())

    assert images[0] == images[1]


def test_run_attack_uses_the_configured_pgd_everywhere(monkeypatch):
    run_baseline.main()
    settings = set()

    def record_settings(model, x_norm, y, eps_pixel, alpha_pixel, steps):
        settings.add((alpha_pixel, steps))
        return x_norm

    monkeypatch.setattr(attack, "pgd_attack", record_settings)
    monkeypatch.setattr(
        run_attack, "AttackConfig", partial(AttackConfig, pgd_alpha=1 / 255, pgd_steps=3)
    )
    run_attack.main()

    assert settings == {(1 / 255, 3)}
