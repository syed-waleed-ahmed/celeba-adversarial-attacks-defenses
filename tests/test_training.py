import pickle

import pytest
import torch

from models.model_utils import load_checkpoint, save_checkpoint


def save(path, model, **extra):
    save_checkpoint(path, model, torch.optim.AdamW(model.parameters()), 1, 0.5, extra)


def test_a_checkpoint_restores_the_weights(tmp_path):
    saved, loaded = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
    path = tmp_path / "new" / "checkpoint.pt"
    save(path, saved)

    load_checkpoint(path, loaded, torch.device("cpu"))

    assert torch.equal(loaded.weight, saved.weight)


def test_a_checkpoint_cannot_bring_objects_with_it(tmp_path):
    """Unpickling an object can run code; SECURITY.md promises that a checkpoint cannot."""
    model = torch.nn.Linear(2, 2)
    path = tmp_path / "checkpoint.pt"
    save(path, model, callback=pytest.raises)

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(path, model, torch.device("cpu"))
