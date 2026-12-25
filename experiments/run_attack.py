from __future__ import annotations

import os
from pathlib import Path

from config import AttackConfig, DataConfig, Paths, TrainConfig
from data.data_loader import make_loaders
from evaluation.evaluate_model import eval_clean, eval_under_attack, save_metrics_json
from evaluation.save_examples import save_adversarial_examples
from evaluation.visualization import plot_acc_vs_eps
from models.model_utils import ensure_dir, get_device, load_checkpoint, set_seed
from models.resnet_classifier import ResNetAttributeClassifier


def main():
    paths = Paths()
    ensure_dir(paths.metrics_dir)
    ensure_dir(paths.figures_dir)
    ensure_dir(paths.adv_examples_dir)

    data_cfg = DataConfig()
    atk_cfg = AttackConfig()
    # PGD starts from a random point.
    set_seed(TrainConfig().seed)

    _, _, test_loader = make_loaders(data_cfg)

    device = get_device()
    model = ResNetAttributeClassifier(pretrained=False).to(device)

    baseline_ckpt = os.path.join(
        paths.checkpoints_dir, f"baseline_resnet18_{data_cfg.attribute.lower()}_best.pt"
    )
    load_checkpoint(baseline_ckpt, model, device)

    clean_acc = eval_clean(model, test_loader)
    fgsm_curve = eval_under_attack(model, test_loader, "fgsm", atk_cfg)
    pgd_curve = eval_under_attack(model, test_loader, "pgd", atk_cfg)

    metrics_path = os.path.join(
        paths.metrics_dir, f"baseline_attack_{data_cfg.attribute.lower()}.json"
    )
    save_metrics_json(
        metrics_path,
        {
            "model": "baseline",
            "attribute": data_cfg.attribute,
            "clean_test_acc": clean_acc,
            "fgsm": fgsm_curve,
            "pgd": pgd_curve,
            "eps_list": atk_cfg.eps_list,
        },
    )

    plot_path = os.path.join(
        paths.figures_dir, f"baseline_acc_vs_eps_{data_cfg.attribute.lower()}.png"
    )
    plot_acc_vs_eps(
        {"FGSM": fgsm_curve, "PGD": pgd_curve},
        title=f"Baseline Robustness ({data_cfg.attribute})",
        save_path=plot_path,
    )

    # save some example images at a representative epsilon
    eps_show = 8 / 255
    out_dir = Path(paths.adv_examples_dir) / "baseline"
    for method in ("fgsm", "pgd"):
        save_adversarial_examples(model, test_loader, out_dir, method, eps_show, atk_cfg)

    print(f"[Attack] Metrics: {metrics_path}")
    print(f"[Attack] Plot: {plot_path}")


if __name__ == "__main__":
    main()
