"""Trains the defended model on FGSM examples, then attacks it like the baseline."""

from config import AttackConfig, DataConfig, Paths, TrainConfig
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
    set_seed(train_cfg.seed)

    train_loader, val_loader, test_loader = make_loaders(data_cfg)

    device = get_device()
    model = ResNetAttributeClassifier(pretrained=True).to(device)

    # Defense training config
    eps_train = 8 / 255
    defense_method = "fgsm"

    model_name = f"defended_{defense_method}"
    checkpoint_path = paths.checkpoint(model_name, data_cfg.attribute)

    train_adversarial(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=train_cfg.epochs,
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        amp=train_cfg.amp,
        save_path=checkpoint_path,
        method=defense_method,
        eps_pixel=eps_train,
        attack_cfg=attack_cfg,
        mix_clean=0.5,
    )

    load_checkpoint(checkpoint_path, model, device)
    robustness = evaluate_robustness(model, test_loader, attack_cfg)
    metrics_path = paths.metrics(model_name, data_cfg.attribute)
    save_metrics(
        metrics_path,
        {
            "model": model_name,
            "attribute": data_cfg.attribute,
            "train_eps": eps_train,
            **robustness,
        },
    )

    plot_path = paths.figure(f"{model_name}_acc_vs_eps", data_cfg.attribute)
    label = f"Defended({defense_method.upper()})"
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
