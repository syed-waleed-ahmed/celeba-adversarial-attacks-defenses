"""Smoke tests that need neither CelebA nor pretrained weights.

They build the ResNet-18 classifier with pretrained=False (no download), run
FGSM and PGD on a small random batch at the image size from config.py, and
check output shapes and that each perturbation stays inside the epsilon ball
in pixel space.
"""

import importlib
import os
from pathlib import Path

import pytest
import torch

from attacks import attack
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from config import AttackConfig, DataConfig, Paths
from data.normalization import channel_stats, denormalize
from evaluation.evaluate_model import save_metrics_json
from evaluation.visualization import plot_acc_vs_eps
from experiments import run_attack
from models.model_utils import save_checkpoint
from models.resnet_classifier import ResNetAttributeClassifier

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = DataConfig().image_size
ATTACK_CFG = AttackConfig()
BATCH = 4
NUM_CLASSES = 2
TOL = 1e-5  # float round-off from normalizing and denormalizing
NONZERO_EPS = [e for e in ATTACK_CFG.eps_list if e > 0]
CPU = torch.device("cpu")


def _modules():
    """Every module in the repo except tests, as dotted import names."""
    names = []
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT)
        if rel.parts[0] in {"tests"} or any(p.startswith(".") for p in rel.parts):
            continue
        parts = list(rel.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    return names


@pytest.mark.parametrize("name", _modules())
def test_module_imports(name):
    importlib.import_module(name)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = ResNetAttributeClassifier(pretrained=False).to(CPU)
    m.eval()
    return m


@pytest.fixture(scope="module")
def batch():
    """A random batch in [0, 1] pixel space, its normalized form and labels."""
    g = torch.Generator().manual_seed(0)
    x_pix = torch.rand(BATCH, 3, IMAGE_SIZE, IMAGE_SIZE, generator=g)
    mean, std = channel_stats(CPU)
    x_norm = (x_pix - mean) / std
    y = torch.randint(0, NUM_CLASSES, (BATCH,), generator=g)
    return x_pix, x_norm, y


def _check_adversarial(model, x_pix, x_norm, x_adv, eps):
    assert x_adv.shape == x_norm.shape == (BATCH, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert x_adv.dtype == x_norm.dtype
    assert not x_adv.requires_grad

    adv_pix = denormalize(x_adv)
    delta = adv_pix - x_pix
    assert delta.abs().max().item() <= eps + TOL, "perturbation leaves the eps ball"
    assert delta.abs().max().item() > 0, "attack did not perturb the input"
    assert adv_pix.min().item() >= -TOL and adv_pix.max().item() <= 1 + TOL, "pixels left [0, 1]"

    with torch.no_grad():
        logits = model(x_adv)
    assert logits.shape == (BATCH, NUM_CLASSES)
    assert torch.isfinite(logits).all()


def test_classifier_forward(model, batch):
    _, x_norm, _ = batch
    with torch.no_grad():
        logits = model(x_norm)
    assert logits.shape == (BATCH, NUM_CLASSES)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("eps", NONZERO_EPS)
def test_fgsm_stays_within_eps(model, batch, eps):
    x_pix, x_norm, y = batch
    before = x_norm.clone()
    x_adv = fgsm_attack(model, x_norm, y, eps_pixel=eps)
    assert torch.equal(x_norm, before), "FGSM modified its input in place"
    _check_adversarial(model, x_pix, x_norm, x_adv, eps)


@pytest.mark.parametrize("eps", NONZERO_EPS)
def test_pgd_stays_within_eps(model, batch, eps):
    x_pix, x_norm, y = batch
    before = x_norm.clone()
    torch.manual_seed(0)
    x_adv = pgd_attack(
        model,
        x_norm,
        y,
        eps_pixel=eps,
        alpha_pixel=ATTACK_CFG.pgd_alpha,
        steps=ATTACK_CFG.pgd_steps,
    )
    assert torch.equal(x_norm, before), "PGD modified its input in place"
    _check_adversarial(model, x_pix, x_norm, x_adv, eps)


def test_zero_eps_returns_input(model, batch):
    _, x_norm, y = batch
    assert fgsm_attack(model, x_norm, y, eps_pixel=0.0) is x_norm
    assert (
        pgd_attack(
            model,
            x_norm,
            y,
            eps_pixel=0.0,
            alpha_pixel=ATTACK_CFG.pgd_alpha,
            steps=ATTACK_CFG.pgd_steps,
        )
        is x_norm
    )


@pytest.mark.parametrize("method", ["fgsm", "pgd"])
def test_an_attack_leaves_the_gradients_of_the_model_alone(model, batch, method):
    _, x_norm, y = batch
    weight = next(model.parameters())
    weight.grad = torch.ones_like(weight)

    attack.attack_batch(model, x_norm, y, method, 8 / 255, ATTACK_CFG)

    assert torch.equal(weight.grad, torch.ones_like(weight))


def test_an_unknown_attack_is_rejected(model, batch):
    _, x_norm, y = batch
    with pytest.raises(ValueError, match="Unknown attack 'cw'"):
        attack.attack_batch(model, x_norm, y, "cw", 8 / 255, ATTACK_CFG)


def test_run_attack_starts_pgd_from_the_same_point_every_time(monkeypatch, tmp_path, model, batch):
    """PGD starts from a random point, so its results repeat only if run_attack sets a seed."""
    _, x_norm, y = batch
    attacked = []

    def eval_under_attack(model, loader, method, cfg):
        if method == "pgd":
            attacked.append(
                pgd_attack(
                    model, x_norm, y, eps_pixel=8 / 255, alpha_pixel=ATTACK_CFG.pgd_alpha, steps=1
                )
            )
        return {}

    folders = [str(tmp_path / name) for name in ("checkpoints", "metrics", "figures", "examples")]
    monkeypatch.setattr(run_attack, "Paths", lambda: Paths(*folders))
    monkeypatch.setattr(run_attack, "get_device", lambda: CPU)
    monkeypatch.setattr(run_attack, "make_loaders", lambda cfg: (None, None, None))
    monkeypatch.setattr(run_attack, "ResNetAttributeClassifier", lambda pretrained: model)
    monkeypatch.setattr(run_attack, "eval_clean", lambda model, loader: 1.0)
    monkeypatch.setattr(run_attack, "eval_under_attack", eval_under_attack)
    for name in ("load_checkpoint", "plot_acc_vs_eps", "save_adversarial_examples"):
        monkeypatch.setattr(run_attack, name, lambda *args, **kwargs: None)

    for state_before in (1, 2):
        torch.manual_seed(state_before)
        run_attack.main()
    assert torch.equal(*attacked)


def test_run_attack_draws_the_example_images_with_the_configured_pgd(
    monkeypatch, tmp_path, model, batch
):
    _, x_norm, y = batch
    used = {}

    def pgd(model, x, y, eps_pixel, alpha_pixel, steps):
        used.update(alpha_pixel=alpha_pixel, steps=steps)
        return x

    folders = [str(tmp_path / name) for name in ("checkpoints", "metrics", "figures", "examples")]
    monkeypatch.setattr(run_attack, "Paths", lambda: Paths(*folders))
    monkeypatch.setattr(
        run_attack, "AttackConfig", lambda: AttackConfig(pgd_steps=3, pgd_alpha=1 / 255)
    )
    monkeypatch.setattr(run_attack, "get_device", lambda: CPU)
    monkeypatch.setattr(run_attack, "make_loaders", lambda cfg: (None, None, [(x_norm, y)]))
    monkeypatch.setattr(run_attack, "ResNetAttributeClassifier", lambda pretrained: model)
    monkeypatch.setattr(run_attack, "eval_clean", lambda model, loader: 1.0)
    monkeypatch.setattr(run_attack, "eval_under_attack", lambda *args, **kwargs: {})
    monkeypatch.setattr(attack, "pgd_attack", pgd)
    for name in ("load_checkpoint", "plot_acc_vs_eps"):
        monkeypatch.setattr(run_attack, name, lambda *args, **kwargs: None)

    run_attack.main()

    assert used == {"steps": 3, "alpha_pixel": 1 / 255}


def _write_metrics(path, model):
    save_metrics_json(path, {"fgsm": {0.0: 1.0}})


def _write_plot(path, model):
    plot_acc_vs_eps({"FGSM": {0.0: 1.0}}, title="Test", save_path=path)


def _write_checkpoint(path, model):
    save_checkpoint(path, model, torch.optim.AdamW(model.parameters()), epoch=1, best_val_acc=1.0)


@pytest.mark.parametrize("folder", ["", "new"])
@pytest.mark.parametrize("write", [_write_metrics, _write_plot, _write_checkpoint])
def test_output_files_need_no_existing_folder(monkeypatch, tmp_path, model, write, folder):
    monkeypatch.chdir(tmp_path)
    path = os.path.join(folder, "output.png")
    write(path, model)
    assert os.path.getsize(path) > 0
