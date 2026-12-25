"""Plots the baseline against the defended model, from the metrics files of both."""

from config import DataConfig, DefenseConfig, Paths
from evaluation.metrics import load_metrics
from evaluation.visualization import plot_acc_vs_eps

# The color stands for the attack. The rings of the defended model leave the dots of the
# baseline visible where both have the same accuracy.
DEFENDED = {"linestyle": "--", "fillstyle": "none", "markersize": 11}
STYLES = {
    "Baseline, FGSM": {"color": "C0"},
    "Defended, FGSM": {"color": "C0", **DEFENDED},
    "Baseline, PGD": {"color": "C1"},
    "Defended, PGD": {"color": "C1", **DEFENDED},
}


def main() -> None:
    paths = Paths()
    attribute = DataConfig().attribute

    baseline = load_metrics(paths.metrics("baseline_attack", attribute))
    defended = load_metrics(paths.metrics(f"defended_{DefenseConfig().method}", attribute))

    plot_path = paths.figure("compare_baseline_vs_defense", attribute)
    plot_acc_vs_eps(
        {
            "Baseline, FGSM": baseline["fgsm"],
            "Defended, FGSM": defended["fgsm"],
            "Baseline, PGD": baseline["pgd"],
            "Defended, PGD": defended["pgd"],
        },
        title=f"Baseline vs Defense ({attribute})",
        save_path=plot_path,
        styles=STYLES,
    )
    print(f"[Compare] Saved: {plot_path}")


if __name__ == "__main__":
    main()
