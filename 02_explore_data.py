"""Inspect and visualize the generated delivery dataset."""

import matplotlib.pyplot as plt
import pandas as pd

from project_utils import DATA_PATH, TARGET_COLUMN


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH.name} was not found. Run `python 01_create_data.py` first."
        )

    data = pd.read_csv(DATA_PATH)
    print("\\nFirst five records:")
    print(data.head())
    print(f"\\nDataset shape: {data.shape}")
    print("\\nDataset information:")
    data.info()
    print("\\nMissing values:")
    print(data.isna().sum())
    print("\\nStatistical summary:")
    print(data.describe())
    print("\\nCorrelation with delivery time:")
    print(data.corr(numeric_only=True)[TARGET_COLUMN].sort_values(ascending=False))

    plt.figure(figsize=(9, 5))
    plt.scatter(data["distance_km"], data[TARGET_COLUMN], alpha=0.65)
    plt.xlabel("Distance (km)")
    plt.ylabel("Delivery time (minutes)")
    plt.title("Distance vs. Delivery Time")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
