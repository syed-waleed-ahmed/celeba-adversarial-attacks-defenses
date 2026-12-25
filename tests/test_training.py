import pickle
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import AttackConfig, DefenseConfig, TrainConfig
from defenses.adversarial_training import attack_part_of_batch
from models.model_utils import load_checkpoint, save_checkpoint
from training import training_loop

CPU = torch.device("cpu")


def save(path, model, **extra):
    save_checkpoint(path, model, torch.optim.AdamW(model.parameters()), 1, 0.5, extra)


@pytest.mark.parametrize("path", [Path("checkpoint.pt"), Path("new/checkpoint.pt")])
def test_a_checkpoint_restores_the_weights(monkeypatch, tmp_path, path):
    monkeypatch.chdir(tmp_path)
    saved, loaded = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)

    save(path, saved)
    load_checkpoint(path, loaded, CPU)

    assert torch.equal(loaded.weight, saved.weight)


def test_a_checkpoint_cannot_bring_objects_with_it(tmp_path):
    """Unpickling an object can run code, and SECURITY.md promises that a checkpoint cannot."""
    model = torch.nn.Linear(2, 2)
    save(tmp_path / "checkpoint.pt", model, callback=save)

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(tmp_path / "checkpoint.pt", model, CPU)


def test_training_keeps_the_epoch_with_the_best_validation_accuracy(monkeypatch, tmp_path):
    weights = []
    accuracies = iter([0.6, 0.9, 0.9, 0.7])

    def evaluate(model, loader):
        weights.append(model.weight.detach().clone())
        return next(accuracies)

    monkeypatch.setattr(training_loop, "evaluate_accuracy", evaluate)
    model = torch.nn.Linear(2, 2)
    loader = DataLoader(TensorDataset(torch.eye(2), torch.tensor([0, 1])), batch_size=2)
    path = tmp_path / "best.pt"

    training_loop.train(model, loader, loader, TrainConfig(epochs=4, lr=0.1), path, name="Test")
    load_checkpoint(path, model, CPU)

    assert torch.equal(model.weight, weights[1])
    assert not torch.equal(weights[1], weights[2])


@pytest.mark.parametrize(("clean_share", "attacked"), [(0.0, 4), (0.5, 2), (1.0, 0)])
def test_a_share_of_the_batch_stays_clean(model, batch, clean_share, attacked):
    x_norm, y = batch
    defense_cfg = DefenseConfig(clean_share=clean_share)

    mixed = attack_part_of_batch(model, x_norm, y, defense_cfg, AttackConfig())

    changed = (mixed != x_norm).flatten(start_dim=1).any(dim=1)
    assert changed.sum().item() == attacked
