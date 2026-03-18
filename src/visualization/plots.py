import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_time_series(series: pd.Series, title: str = "Time Series",
                     ylabel: str = "Value", save_path: str = None):
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(series.index, series.values, linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_missing_values(df: pd.DataFrame, save_path: str = None):
    missing = df.isna().mean().sort_values(ascending=False) * 100
    missing = missing[missing > 0]
    fig, ax = plt.subplots(figsize=(8, 4))
    missing.plot(kind="bar", ax=ax, color="salmon")
    ax.set_title("Missing Values (%)")
    ax.set_ylabel("% Missing")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_hourly_profile(df: pd.DataFrame, target: str = "Global_active_power",
                        save_path: str = None):
    hourly = df[target].groupby(df.index.hour).mean()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(hourly.index, hourly.values, color="steelblue")
    ax.set_title(f"Average {target} by Hour of Day")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Mean kW")
    ax.axvspan(17, 22, alpha=0.15, color="red", label="Peak hours (17–22)")
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_monthly_boxplot(df, target: str = "Global_active_power",
                         save_path: str = None):
    """
    Nhận vào DataFrame hoặc Series (daily hoặc minute-level).
    Tự resample về ngày nếu cần, tránh lỗi dtype object.
    """
    # Nếu là DataFrame, lấy đúng cột target và ép numeric
    if isinstance(df, pd.DataFrame):
        series = pd.to_numeric(df[target], errors="coerce")
    else:
        series = pd.to_numeric(df, errors="coerce")

    # Nếu dữ liệu phút (>5000 điểm), resample về ngày
    if len(series) > 5000:
        series = series.resample("D").mean()

    series = series.dropna()
    months = series.index.month
    data_by_month = [series[months == m].values for m in range(1, 13)]
    labels = ["Jan","Feb","Mar","Apr","May","Jun",
              "Jul","Aug","Sep","Oct","Nov","Dec"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.boxplot(data_by_month, labels=labels)
    ax.set_title(f"{target} Distribution by Month")
    ax.set_xlabel("Month")
    ax.set_ylabel(target)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, save_path: str = None):
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f",
                cmap="coolwarm", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
