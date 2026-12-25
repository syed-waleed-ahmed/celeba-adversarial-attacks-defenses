"""Attacks the baseline model: accuracy at each epsilon, a plot and example images."""

from config import AttackConfig, DataConfig, Paths, TrainConfig
from data.data_loader import make_loaders
from evaluation.evaluate_model import evaluate_robustness
from evaluation.metrics import save_metrics
from evaluation.save_examples import save_adversarial_examples
from evaluation.visualization import plot_acc_vs_eps
from models.model_utils import get_device, load_checkpoint, set_seed
from models.resnet_classifier import ResNetAttributeClassifier


def main() -> None:
    paths = Paths()
    data_cfg = DataConfig()
    attack_cfg = AttackConfig()
    set_seed(TrainConfig().seed)  # PGD starts from a random point

    _, _, test_loader = make_loaders(data_cfg)
    device = get_device()
    model = ResNetAttributeClassifier(pretrained=False).to(device)
    load_checkpoint(paths.checkpoint("baseline", data_cfg.attribute), model, device)

    robustness = evaluate_robustness(model, test_loader, attack_cfg)
    metrics_path = paths.metrics("baseline_attack", data_cfg.attribute)
    save_metrics(metrics_path, {"model": "baseline", "attribute": data_cfg.attribute, **robustness})

    plot_path = paths.figure("baseline_acc_vs_eps", data_cfg.attribute)
    plot_acc_vs_eps(
        {"FGSM": robustness["fgsm"], "PGD": robustness["pgd"]},
        title=f"Baseline Robustness ({data_cfg.attribute})",
        save_path=plot_path,
    )

    for method in ("fgsm", "pgd"):
        save_adversarial_examples(
            model,
            test_loader,
            paths.adv_examples_dir / "baseline",
            method,
            attack_cfg.example_eps,
            attack_cfg,
        )

    print(f"[Attack] Metrics: {metrics_path}")
    print(f"[Attack] Plot: {plot_path}")


if __name__ == "__main__":
    main()
