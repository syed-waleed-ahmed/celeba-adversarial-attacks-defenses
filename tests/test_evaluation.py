from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from evaluation.evaluate_model import evaluate_accuracy
from evaluation.metrics import load_metrics, save_metrics
from evaluation.visualization import plot_acc_vs_eps

METRICS = {"model": "test", "fgsm": {0.0: 0.9, 1 / 255: 0.5}, "pgd": {0.0: 0.9, 1 / 255: 0.1}}


class LargerInput(torch.nn.Module):
    """Predicts which of its two inputs is larger."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def forward(self, x):
        return x * self.scale


def test_the_accuracy_counts_images_and_not_batches():
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    y = torch.tensor([0, 1, 0, 1])  # the last one is wrong
    loader = DataLoader(TensorDataset(x, y), batch_size=3)

    assert evaluate_accuracy(LargerInput(), loader) == 0.75
    assert evaluate_accuracy(LargerInput(), loader, lambda model, x, y: -x) == 0.25


def test_metrics_keep_their_epsilons_as_numbers(tmp_path):
    path = tmp_path / "new" / "metrics.json"
    save_metrics(path, METRICS)
    assert load_metrics(path) == METRICS


@pytest.mark.parametrize("path", [Path("plot.png"), Path("new/plot.png")])
def test_a_plot_needs_no_existing_folder(monkeypatch, tmp_path, path):
    monkeypatch.chdir(tmp_path)
    plot_acc_vs_eps({"FGSM": METRICS["fgsm"]}, title="Test", save_path=path)
    assert path.stat().st_size > 0
