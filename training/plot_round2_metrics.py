"""Create a presentation-ready chart for the current Round 2 model."""

from pathlib import Path

import matplotlib.pyplot as plt


METRICS = {
    "Precision": 0.807,
    "Recall": 0.740,
    "F1 score": 0.772,
}

OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "test" / "round2_metrics.png"


def main() -> None:
    labels = list(METRICS)
    values = list(METRICS.values())
    colors = ["#2563EB", "#14B8A6", "#7C3AED"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
    bars = ax.bar(labels, values, width=0.58, color=colors)

    ax.set_title("Current Model Performance (Round 2)", fontsize=18, weight="bold", pad=18)
    ax.text(
        0.5,
        1.01,
        "27 held-out ACPDS photos · IoU ≥ 0.5 · confidence threshold 0.40",
        transform=ax.transAxes,
        ha="center",
        fontsize=10.5,
        color="#475569",
    )
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([i / 10 for i in range(11)])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", color="#CBD5E1", linewidth=0.8, alpha=0.65)
    ax.tick_params(axis="both", length=0, labelsize=11)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.025,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=14,
            weight="bold",
            color="#0F172A",
        )

    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
