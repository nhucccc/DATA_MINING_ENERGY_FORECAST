import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score


def scale_features(X: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    return scaler.fit_transform(X), scaler


def elbow_method(X_scaled: np.ndarray, k_range: range, seed: int = 42) -> dict:
    """Tính inertia cho từng k, trả về dict {k: inertia}."""
    results = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        km.fit(X_scaled)
        results[k] = km.inertia_
    return results


def evaluate_clustering(X_scaled: np.ndarray, labels: np.ndarray) -> dict:
    """Tính Silhouette score và Davies-Bouldin Index."""
    return {
        "silhouette": silhouette_score(X_scaled, labels),
        "davies_bouldin": davies_bouldin_score(X_scaled, labels),
    }


def run_kmeans(X_scaled: np.ndarray, n_clusters: int = 3, seed: int = 42) -> np.ndarray:
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    return km.fit_predict(X_scaled), km


def profile_clusters(df: pd.DataFrame, features: list, cluster_col: str = "cluster") -> pd.DataFrame:
    """Tính mean của từng feature theo cluster."""
    profile = df.groupby(cluster_col)[features].mean()
    # Đặt tên profile dựa trên Global_active_power
    if "Global_active_power" in features:
        sorted_idx = profile["Global_active_power"].argsort()
        labels_map = {sorted_idx.iloc[0]: "Low-consumption",
                      sorted_idx.iloc[1]: "Stable-consumption",
                      sorted_idx.iloc[2]: "High-consumption"}
        profile["profile_name"] = profile.index.map(labels_map)
    return profile


def plot_elbow(inertia_dict: dict, save_path: str = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(inertia_dict.keys()), list(inertia_dict.values()), marker="o")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia")
    ax.set_title("Elbow Method for Optimal k")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_cluster_profile(profile: pd.DataFrame, save_path: str = None):
    fig, ax = plt.subplots(figsize=(9, 4))
    profile[["Global_active_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].plot(
        kind="bar", ax=ax
    )
    ax.set_title("Cluster Profile – Mean Feature Values")
    ax.set_xlabel("Cluster")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
