"""Reproduce percentage-point comparisons using only the saved trial results."""

from pathlib import Path

import pandas as pd
from scipy.stats import t


def differences(rows, arm, reference):
    """Subtract on identical trials, leaving the two outcomes paired."""
    wide = rows.pivot(index="trial", columns="arm", values=["acc", "agree"])
    paired = 100 * (wide.xs(arm, axis=1, level=1) - wide.xs(reference, axis=1, level=1))
    if paired.isna().any().any() or len(paired) < 2:
        raise ValueError("Need complete pairs on at least two trials")
    return paired


def intervals(delta):
    """Pointwise t intervals conditional on the dataset."""
    half_width = t.ppf(0.975, len(delta) - 1) * delta.sem()
    mean = delta.mean()
    return pd.DataFrame(
        {"mean": mean, "lower": mean - half_width, "upper": mean + half_width}
    )


def main():
    root = Path(__file__).resolve().parent
    runs = pd.read_csv(root / "results/runs.csv")
    effects = {}
    for condition, rows in runs.groupby("condition", sort=False):
        for other in ["aug", "aug + label smooth 0.2", "aug + min-entropy 0.5"]:
            delta = differences(rows, "ACT lam=0.5", other)
            if other == "aug":
                effects[condition] = delta
            print(condition, "ACT 0.5 minus", other)
            print(intervals(delta).round(4))
    change = effects["20% label noise"] - effects["clean"]
    if change.isna().any().any():
        raise ValueError("Noise conditions must cover identical trials")
    print("Noisy minus clean, ACT 0.5 relative to aug")
    print(intervals(change).round(4))
    for file in sorted((root / "experiments/dct/results").glob("*.csv")):
        if file.stem == "paired_vs_standard":
            continue
        print(file.stem, "DCT 5 minus dropout 0.5")
        print(
            intervals(differences(pd.read_csv(file), "DCT lam=5", "dropout=0.5")).round(
                4
            )
        )


if __name__ == "__main__":
    main()
