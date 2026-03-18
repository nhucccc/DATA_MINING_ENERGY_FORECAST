"""
run_pipeline.py – Chạy toàn bộ pipeline khai phá dữ liệu năng lượng.
Usage:
    python scripts/run_pipeline.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml
import pandas as pd
import numpy as np

from src.data.loader import load_raw_data
from src.data.cleaner import preprocess_time_series
from src.features.builder import build_features
from src.mining.clustering import scale_features, elbow_method, run_kmeans, profile_clusters, plot_elbow, plot_cluster_profile, evaluate_clustering
from src.mining.anomaly import run_isolation_forest, anomaly_seasonal_analysis, plot_anomalies, plot_anomaly_score_distribution
from src.models.forecasting import seasonal_naive_forecast, fit_holtwinters, fit_sarima, plot_forecast, plot_residuals, plot_residuals_by_season
from src.evaluation.metrics import evaluate_forecast, compare_models
from src.evaluation.report import summary_table, plot_full_dashboard
from src.visualization.plots import plot_time_series, plot_hourly_profile, plot_monthly_boxplot, plot_correlation_heatmap

# ── Load config ──────────────────────────────────────────────────────────────
with open("configs/params.yaml", "r") as f:
    cfg = yaml.safe_load(f)

SEED = cfg["seed"]
FIG_DIR = cfg["paths"]["outputs_figures"]
TBL_DIR = cfg["paths"]["outputs_tables"]
MDL_DIR = cfg["paths"]["outputs_models"]
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TBL_DIR, exist_ok=True)
os.makedirs(MDL_DIR, exist_ok=True)

print("=" * 60)
print("STEP 1 – Load & Preprocess")
print("=" * 60)
df_raw = load_raw_data(cfg["paths"]["raw_data"])
df_daily = preprocess_time_series(df_raw, freq=cfg["preprocessing"]["resample_freq"])
df_daily.to_csv(cfg["paths"]["processed_data"])
print(f"  Processed shape: {df_daily.shape}")

# ── EDA plots ────────────────────────────────────────────────────────────────
plot_time_series(df_daily["Global_active_power"],
                 title="Daily Global Active Power",
                 save_path=f"{FIG_DIR}/eda_timeseries.png")
plot_hourly_profile(df_raw.set_index("Timestamp"),
                    save_path=f"{FIG_DIR}/eda_hourly_profile.png")
plot_monthly_boxplot(df_daily,
                     save_path=f"{FIG_DIR}/eda_monthly_boxplot.png")
plot_correlation_heatmap(df_daily,
                          save_path=f"{FIG_DIR}/eda_correlation.png")
print("  EDA figures saved.")

print("\n" + "=" * 60)
print("STEP 2 – Feature Engineering")
print("=" * 60)
df_feat = build_features(df_daily)
print(f"  Features shape: {df_feat.shape}")

print("\n" + "=" * 60)
print("STEP 3 – Clustering")
print("=" * 60)
features = cfg["clustering"]["features"]
X = df_daily[features].dropna()
X_scaled, scaler = scale_features(X)

inertia = elbow_method(X_scaled, range(*cfg["clustering"]["k_range"]), seed=SEED)
plot_elbow(inertia, save_path=f"{FIG_DIR}/clustering_elbow.png")

labels, km_model = run_kmeans(X_scaled, n_clusters=cfg["clustering"]["n_clusters"], seed=SEED)
df_clustered = X.copy()
df_clustered["cluster"] = labels

metrics_clust = evaluate_clustering(X_scaled, labels)
print(f"  Silhouette: {metrics_clust['silhouette']:.4f}")
print(f"  Davies-Bouldin: {metrics_clust['davies_bouldin']:.4f}")

profile = profile_clusters(df_clustered, features)
profile.to_csv(f"{TBL_DIR}/cluster_profile.csv")
plot_cluster_profile(profile, save_path=f"{FIG_DIR}/clustering_profile.png")
print("  Clustering done.")

print("\n" + "=" * 60)
print("STEP 4 – Anomaly Detection")
print("=" * 60)
anom_features = cfg["anomaly"]["features"]
df_anom = run_isolation_forest(
    df_daily, anom_features,
    contamination=cfg["anomaly"]["contamination"],
    n_estimators=cfg["anomaly"]["n_estimators"],
    seed=SEED
)
n_anom = (df_anom["anomaly"] == -1).sum()
print(f"  Anomalies detected: {n_anom} days ({n_anom/len(df_anom)*100:.1f}%)")

season_stats = anomaly_seasonal_analysis(df_anom)
season_stats.to_csv(f"{TBL_DIR}/anomaly_seasonal.csv")
print(season_stats)

plot_anomalies(df_anom, save_path=f"{FIG_DIR}/anomaly_timeseries.png")
plot_anomaly_score_distribution(df_anom, save_path=f"{FIG_DIR}/anomaly_score_dist.png")

print("\n" + "=" * 60)
print("STEP 5 – Forecasting")
print("=" * 60)
target = cfg["forecasting"]["target"]
y = df_daily[target].asfreq("D")
split_date = cfg["forecasting"]["split_date"]
train = y[y.index < split_date]
test = y[y.index >= split_date]
print(f"  Train: {len(train)} days | Test: {len(test)} days")

# Seasonal Naive (dùng chu kỳ năm = 365 ngày)
naive_fc = seasonal_naive_forecast(train, test, period=365)

# Holt-Winters
hw_fit = fit_holtwinters(train, seasonal_periods=cfg["forecasting"]["hw_seasonal_periods"])
hw_fc = hw_fit.forecast(len(test))
hw_fc.index = test.index

# SARIMA
sarima_fit = fit_sarima(train,
                         order=tuple(cfg["forecasting"]["sarima_order"]),
                         seasonal_order=tuple(cfg["forecasting"]["sarima_seasonal_order"]))
sarima_fc = sarima_fit.forecast(len(test))
sarima_fc.index = test.index

# Evaluate
results = [
    evaluate_forecast(test, naive_fc, "Seasonal Naive"),
    evaluate_forecast(test, hw_fc, "Holt-Winters"),
    evaluate_forecast(test, sarima_fc, "SARIMA"),
]
comparison = compare_models(results)
comparison.to_csv(f"{TBL_DIR}/forecast_comparison.csv")
print(comparison.drop(columns="best_rmse"))

# Plots
plot_forecast(train, test,
              {"Seasonal Naive": naive_fc, "Holt-Winters": hw_fc, "SARIMA": sarima_fc},
              save_path=f"{FIG_DIR}/forecast_comparison.png")
plot_residuals(test, hw_fc, model_name="Holt-Winters",
               save_path=f"{FIG_DIR}/forecast_residuals_hw.png")
plot_residuals_by_season(test, hw_fc, model_name="Holt-Winters",
                          save_path=f"{FIG_DIR}/forecast_residuals_season.png")

print("\nPipeline complete. Outputs saved to outputs/")

# ── Final dashboard & summary ────────────────────────────────────────────────
summary_table(results, metrics_clust, season_stats)
plot_full_dashboard(
    train, test,
    {"Seasonal Naive": naive_fc, "Holt-Winters": hw_fc, "SARIMA": sarima_fc},
    df_anom, profile,
    save_path=f"{FIG_DIR}/dashboard.png"
)
print("Dashboard saved to outputs/figures/dashboard.png")
