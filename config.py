"""All settings of the experiments. Epsilons and step sizes are on the [0, 1] scale of pixels."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

AttackMethod = Literal["fgsm", "pgd"]


@dataclass
class DataConfig:
    root: str = "data/celeba"
    attribute: str = "Smiling"
    image_size: int = 128
    batch_size: int = 64
    num_workers: int = 4


@dataclass
class TrainConfig:
    epochs: int = 5
    lr: float = 1e-4
    weight_decay: float = 1e-4
    amp: bool = True
    seed: int = 42


@dataclass
class AttackConfig:
    eps_list: list[float] = field(
        default_factory=lambda: [0.0, 1 / 255, 2 / 255, 4 / 255, 8 / 255, 16 / 255]
    )
    pgd_steps: int = 10
    pgd_alpha: float = 2 / 255
    example_eps: float = 8 / 255  # for the example images


@dataclass
class DefenseConfig:
    method: AttackMethod = "fgsm"
    eps: float = 8 / 255
    clean_share: float = 0.5  # of each batch


@dataclass
class Paths:
    """Folders of the results, and the names of the files in them."""

    checkpoints_dir: Path = Path("results/checkpoints")
    metrics_dir: Path = Path("results/metrics")
    figures_dir: Path = Path("results/figures")
    adv_examples_dir: Path = Path("results/adv_examples")

    def checkpoint(self, model: str, attribute: str) -> Path:
        return self.checkpoints_dir / f"{model}_resnet18_{attribute.lower()}_best.pt"

    def metrics(self, run: str, attribute: str) -> Path:
        return self.metrics_dir / f"{run}_{attribute.lower()}.json"

    def figure(self, name: str, attribute: str) -> Path:
        return self.figures_dir / f"{name}_{attribute.lower()}.png"
