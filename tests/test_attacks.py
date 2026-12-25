import pytest
import torch

from attacks.attack import attack_batch
from config import AttackConfig
from data.normalization import denormalize

CFG = AttackConfig()
ROUND_OFF = 1e-5  # of normalizing and denormalizing in single precision

both_attacks = pytest.mark.parametrize("method", ["fgsm", "pgd"])


@both_attacks
@pytest.mark.parametrize("eps", [eps for eps in CFG.eps_list if eps > 0])
def test_the_change_of_a_pixel_stays_within_epsilon(model, batch, method, eps):
    x_norm, y = batch
    before = x_norm.clone()

    x_adv = attack_batch(model, x_norm, y, method, eps, CFG)

    assert x_adv.shape == x_norm.shape
    assert not x_adv.requires_grad
    attacked = denormalize(x_adv)
    change = (attacked - denormalize(x_norm)).abs().max().item()
    assert eps / 2 < change <= eps + ROUND_OFF
    assert attacked.min().item() >= -ROUND_OFF
    assert attacked.max().item() <= 1 + ROUND_OFF
    assert torch.equal(x_norm, before), "the attack changed the images it was given"


@both_attacks
def test_an_attack_raises_the_loss(model, batch, method):
    x_norm, y = batch

    def loss(x):
        with torch.no_grad():
            return torch.nn.functional.cross_entropy(model(x), y).item()

    assert loss(attack_batch(model, x_norm, y, method, 1 / 255, CFG)) > loss(x_norm)


@both_attacks
def test_epsilon_zero_returns_the_images_unchanged(model, batch, method):
    x_norm, y = batch
    assert attack_batch(model, x_norm, y, method, 0.0, CFG) is x_norm


@both_attacks
def test_an_attack_leaves_the_gradients_of_the_model_alone(model, batch, method):
    x_norm, y = batch
    weight = next(model.parameters())
    weight.grad = torch.ones_like(weight)

    attack_batch(model, x_norm, y, method, 8 / 255, CFG)

    assert torch.equal(weight.grad, torch.ones_like(weight))


def test_an_unknown_attack_is_rejected(model, batch):
    with pytest.raises(ValueError, match="Unknown attack 'cw'"):
        attack_batch(model, *batch, "cw", 8 / 255, CFG)
