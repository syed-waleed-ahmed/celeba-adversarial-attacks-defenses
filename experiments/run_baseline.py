"""Trains the baseline model on clean images and measures its accuracy on the test split."""

from config import DataConfig, Paths, TrainConfig
from data.data_loader import make_loaders
from evaluation.evaluate_model import evaluate_accuracy
from models.model_utils import get_device, load_checkpoint, set_seed
from models.resnet_classifier import ResNetAttributeClassifier
from training.train_baseline import train_baseline


def main() -> None:
    paths = Paths()
    data_cfg = DataConfig()
    train_cfg = TrainConfig()
    set_seed(train_cfg.seed)

    train_loader, val_loader, test_loader = make_loaders(data_cfg)
    device = get_device()
    model = ResNetAttributeClassifier(pretrained=True).to(device)

    checkpoint_path = paths.checkpoint("baseline", data_cfg.attribute)
    train_baseline(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=train_cfg.epochs,
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
        amp=train_cfg.amp,
        save_path=checkpoint_path,
    )

    load_checkpoint(checkpoint_path, model, device)
    test_acc = evaluate_accuracy(model, test_loader)
    print(f"[Baseline] Clean test accuracy: {test_acc:.4f}")
    print(f"[Baseline] Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
