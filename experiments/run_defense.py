"""Trains the defended model on partly attacked images, then attacks it like the baseline."""

from config import AttackConfig, DataConfig, DefenseConfig, Paths, TrainConfig
from data.data_loader import make_loaders
from defenses.adversarial_training import train_adversarial
from evaluation.evaluate_model import evaluate_robustness
from evaluation.metrics import save_metrics
from evaluation.visualization import plot_acc_vs_eps
from models.model_utils import get_device, load_checkpoint, set_seed
from models.resnet_classifier import ResNetAttributeClassifier


def main() -> None:
    paths = Paths()
    data_cfg = DataConfig()
    train_cfg = TrainConfig()
    attack_cfg = AttackConfig()
    defense_cfg = DefenseConfig()
    set_seed(train_cfg.seed)

    train_loader, val_loader, test_loader = make_loaders(data_cfg)
    device = get_device()
    model = ResNetAttributeClassifier(pretrained=True).to(device)

    model_name = f"defended_{defense_cfg.method}"
    checkpoint_path = paths.checkpoint(model_name, data_cfg.attribute)
    train_adversarial(
        model, train_loader, val_loader, train_cfg, defense_cfg, attack_cfg, checkpoint_path
    )

    load_checkpoint(checkpoint_path, model, device)
    robustness = evaluate_robustness(model, test_loader, attack_cfg)
    metrics_path = paths.metrics(model_name, data_cfg.attribute)
    save_metrics(
        metrics_path,
        {
            "model": model_name,
            "attribute": data_cfg.attribute,
            "train_eps": defense_cfg.eps,
            **robustness,
        },
    )

    plot_path = paths.figure(f"{model_name}_acc_vs_eps", data_cfg.attribute)
    label = f"Defended({defense_cfg.method.upper()})"
    plot_acc_vs_eps(
        {f"{label}-FGSM": robustness["fgsm"], f"{label}-PGD": robustness["pgd"]},
        title=f"Defended Robustness ({data_cfg.attribute})",
        save_path=plot_path,
    )

    print(f"[Defense] Metrics: {metrics_path}")
    print(f"[Defense] Plot: {plot_path}")
    print(f"[Defense] Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
