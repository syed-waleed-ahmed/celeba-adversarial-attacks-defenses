"""Smoke tests that need neither CelebA nor pretrained weights.

They build the ResNet-18 classifier with pretrained=False (no download), run
FGSM and PGD on a small random batch at the image size from config.py, and
check output shapes and that each perturbation stays inside the epsilon ball
in pixel space.
"""
import importlib
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import AttackConfig, DataConfig  # noqa: E402
from attacks.attack_utils import to_device_stats  # noqa: E402
from attacks.fgsm import fgsm_attack  # noqa: E402
from attacks.pgd import pgd_attack  # noqa: E402
from models.resnet_classifier import ResNetAttributeClassifier  # noqa: E402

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
    mean, std = to_device_stats(CPU)
    x_norm = (x_pix - mean) / std
    y = torch.randint(0, NUM_CLASSES, (BATCH,), generator=g)
    return x_pix, x_norm, y


def _to_pixel(x_norm):
    mean, std = to_device_stats(CPU)
    return x_norm * std + mean


def _check_adversarial(model, x_pix, x_norm, x_adv, eps):
    assert x_adv.shape == x_norm.shape == (BATCH, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert x_adv.dtype == x_norm.dtype
    assert not x_adv.requires_grad

    adv_pix = _to_pixel(x_adv)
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
        model, x_norm, y,
        eps_pixel=eps,
        alpha_pixel=ATTACK_CFG.pgd_alpha,
        steps=ATTACK_CFG.pgd_steps,
        random_start=True,
    )
    assert torch.equal(x_norm, before), "PGD modified its input in place"
    _check_adversarial(model, x_pix, x_norm, x_adv, eps)


def test_zero_eps_returns_input(model, batch):
    _, x_norm, y = batch
    assert fgsm_attack(model, x_norm, y, eps_pixel=0.0) is x_norm
    assert pgd_attack(model, x_norm, y, eps_pixel=0.0, alpha_pixel=ATTACK_CFG.pgd_alpha,
                      steps=ATTACK_CFG.pgd_steps) is x_norm
