from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Consistent visual theme for all generated dashboard charts.
sns.set_theme(style="whitegrid", palette="Blues")

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Processed_Engineered_Dataset.xlsx"
STATIC_DIR = BASE_DIR / "static"


def _load_dataset(path: Path) -> pd.DataFrame:
    """Load the engineered dataset from Excel.

    Parameters:
    - path: Absolute path to the source Excel dataset.

    Returns:
    - pd.DataFrame: Loaded dataset for EDA chart generation.

    Raises:
    - FileNotFoundError: If the dataset file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place Processed_Engineered_Dataset.xlsx next to this script."
        )
    return pd.read_excel(path)


def _save_energy_by_hour(df: pd.DataFrame) -> None:
    """Generate and save average energy consumption by hour chart.

    Parameters:
    - df: Dataset containing Hour and Usage_kWh columns.

    Returns:
    - None.
    """
    if "Hour" not in df.columns or "Usage_kWh" not in df.columns:
        raise ValueError("Required columns 'Hour' and 'Usage_kWh' are missing from dataset.")

    hourly = df.groupby("Hour", as_index=False)["Usage_kWh"].mean().sort_values("Hour")

    plt.figure(figsize=(10, 5))
    sns.lineplot(data=hourly, x="Hour", y="Usage_kWh", marker="o", linewidth=2.5, color="#0d6efd")
    plt.title("Energy Consumption by Hour", fontsize=14, weight="bold")
    plt.xlabel("Hour of Day")
    plt.ylabel("Average Usage (kWh)")
    plt.xticks(range(0, 24, 1), rotation=0)
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "energy_by_hour.png", dpi=160)
    plt.close()


def _save_energy_by_loadtype(df: pd.DataFrame) -> None:
    """Generate and save average energy consumption by load type chart.

    Parameters:
    - df: Dataset containing Load_Type and Usage_kWh columns.

    Returns:
    - None.
    """
    if "Load_Type" not in df.columns or "Usage_kWh" not in df.columns:
        raise ValueError("Required columns 'Load_Type' and 'Usage_kWh' are missing from dataset.")

    by_load = df.groupby("Load_Type", as_index=False)["Usage_kWh"].mean().sort_values("Usage_kWh", ascending=False)

    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=by_load, x="Load_Type", y="Usage_kWh", palette="Blues_d", hue="Load_Type", legend=False)
    ax.bar_label(ax.containers[0], fmt="%.2f", padding=3)
    plt.title("Average Energy by Load Type", fontsize=14, weight="bold")
    plt.xlabel("Load Type")
    plt.ylabel("Average Usage (kWh)")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "energy_by_loadtype.png", dpi=160)
    plt.close()


def _save_correlation_heatmap(df: pd.DataFrame) -> None:
    """Generate and save a correlation heatmap for numerical columns.

    Parameters:
    - df: Dataset containing numeric features and target.

    Returns:
    - None.
    """
    numeric_df = df.select_dtypes(include=["number"])
    if numeric_df.empty:
        raise ValueError("No numeric columns found for correlation heatmap.")

    corr = numeric_df.corr(numeric_only=True)

    plt.figure(figsize=(12, 9))
    sns.heatmap(
        corr,
        cmap="Blues",
        annot=False,
        linewidths=0.35,
        linecolor="white",
        square=False,
        cbar_kws={"shrink": 0.85},
    )
    plt.title("Correlation Heatmap", fontsize=14, weight="bold")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()


def generate_all_charts() -> None:
    """Orchestrate generation of all required dashboard PNG assets.

    Parameters:
    - None.

    Returns:
    - None.
    """
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    dataset = _load_dataset(DATASET_PATH)
    _save_energy_by_hour(dataset)
    _save_energy_by_loadtype(dataset)
    _save_correlation_heatmap(dataset)


if __name__ == "__main__":
    generate_all_charts()
    print("Charts generated successfully in static/ directory.")
