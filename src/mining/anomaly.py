import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def run_isolation_forest(df: pd.DataFrame,
                          features: list,
                          contamination: float = 0.03,
                          n_estimators: int = 200,
                          seed: int = 42) -> pd.DataFrame:
    """
    Phát hiện bất thường bằng Isolation Forest.
    Trả về df với cột 'anomaly' (-1=bất thường, 1=bình thường) và 'anomaly_score'.
    """
    df = df.copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[features])

    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=seed
    )
    df["anomaly"] = iso.fit_predict(X_scaled)
    df["anomaly_score"] = iso.decision_function(X_scaled)
    return df


def anomaly_seasonal_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Phân tích tỷ lệ bất thường theo mùa."""
    df = df.copy()
    df["month"] = df.index.month
    df["season"] = df["month"].map(
        lambda m: "Winter" if m in [12, 1, 2] else
                  "Spring" if m in [3, 4, 5] else
                  "Summer" if m in [6, 7, 8] else "Fall"
    )
    season_stats = df.groupby("season").agg(
        total_days=("anomaly", "count"),
        anomaly_days=("anomaly", lambda x: (x == -1).sum()),
    )
    season_stats["anomaly_rate_%"] = (season_stats["anomaly_days"] / season_stats["total_days"] * 100).round(2)
    return season_stats


def plot_anomalies(df: pd.DataFrame, target: str = "Global_active_power", save_path: str = None):
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df.index, df[target], label="Daily consumption", alpha=0.7)
    anomalies = df[df["anomaly"] == -1]
    ax.scatter(anomalies.index, anomalies[target], color="red", zorder=5, label=f"Anomalies (n={len(anomalies)})")
    ax.set_title("Anomaly Detection – Daily Energy Consumption")
    ax.set_xlabel("Date")
    ax.set_ylabel(target)
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_anomaly_score_distribution(df: pd.DataFrame, save_path: str = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["anomaly_score"], bins=40, edgecolor="black")
    ax.axvline(0, color="red", linestyle="--", label="Decision boundary")
    ax.set_title("Isolation Forest – Anomaly Score Distribution")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
