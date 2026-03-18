"""
report.py – Tổng hợp bảng/biểu đồ kết quả cho báo cáo.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def summary_table(forecast_results: list,
                  cluster_metrics: dict,
                  anomaly_stats: pd.DataFrame) -> str:
    """In bảng tổng hợp kết quả toàn bộ pipeline ra console."""
    lines = []
    lines.append("=" * 55)
    lines.append("FORECAST COMPARISON")
    lines.append("=" * 55)
    df_fc = pd.DataFrame(forecast_results).set_index("Model")
    lines.append(df_fc[["MAE", "RMSE", "sMAPE (%)"]].to_string())

    lines.append("\n" + "=" * 55)
    lines.append("CLUSTERING METRICS")
    lines.append("=" * 55)
    lines.append(f"  Silhouette Score : {cluster_metrics['silhouette']:.4f}  (higher is better, max=1)")
    lines.append(f"  Davies-Bouldin   : {cluster_metrics['davies_bouldin']:.4f}  (lower is better)")

    lines.append("\n" + "=" * 55)
    lines.append("ANOMALY DETECTION – SEASONAL BREAKDOWN")
    lines.append("=" * 55)
    lines.append(anomaly_stats.to_string())

    report = "\n".join(lines)
    print(report)
    return report


def plot_full_dashboard(train: pd.Series,
                        test: pd.Series,
                        forecasts: dict,
                        df_anom: pd.DataFrame,
                        cluster_profile: pd.DataFrame,
                        save_path: str = None):
    """
    Dashboard 2x2:
      [0,0] Forecast comparison
      [0,1] Cluster profile bar
      [1,0] Anomaly timeseries
      [1,1] Residuals by model
    """
    fig = plt.figure(figsize=(16, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig)

    # Forecast
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.plot(train.index[-180:], train.iloc[-180:], color="gray", label="Train")
    ax0.plot(test.index, test, color="black", label="Actual", linewidth=1.5)
    colors = ["steelblue", "darkorange", "green"]
    for (name, fc), c in zip(forecasts.items(), colors):
        ax0.plot(test.index, fc, linestyle="--", color=c, label=name)
    ax0.set_title("Forecast Comparison")
    ax0.legend(fontsize=7)

    # Cluster profile
    ax1 = fig.add_subplot(gs[0, 1])
    cols = [c for c in ["Global_active_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
            if c in cluster_profile.columns]
    cluster_profile[cols].plot(kind="bar", ax=ax1)
    ax1.set_title("Cluster Profile")
    ax1.set_xlabel("Cluster")
    ax1.tick_params(axis="x", rotation=0)

    # Anomaly
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(df_anom.index, df_anom["Global_active_power"], alpha=0.7, label="Daily")
    anom = df_anom[df_anom["anomaly"] == -1]
    ax2.scatter(anom.index, anom["Global_active_power"], color="red", zorder=5,
                label=f"Anomalies (n={len(anom)})")
    ax2.set_title("Anomaly Detection")
    ax2.legend(fontsize=7)

    # Residuals
    ax3 = fig.add_subplot(gs[1, 1])
    for (name, fc), c in zip(forecasts.items(), colors):
        res = (test - fc).dropna()
        ax3.plot(res.index, res, alpha=0.7, label=name, color=c)
    ax3.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax3.set_title("Residuals Comparison")
    ax3.legend(fontsize=7)

    plt.suptitle("Energy Consumption Mining – Results Dashboard", fontsize=13, y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
