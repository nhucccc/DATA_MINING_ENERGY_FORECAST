import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


def seasonal_naive_forecast(train: pd.Series, test: pd.Series, period: int = 365) -> pd.Series:
    """Baseline: lấy giá trị cùng ngày năm trước."""
    forecast = test.copy() * np.nan
    for i, idx in enumerate(test.index):
        past_idx = idx - pd.DateOffset(days=period)
        if past_idx in train.index:
            forecast[idx] = train[past_idx]
        elif past_idx in test.index:
            forecast[idx] = test[past_idx]
    return forecast


def fit_holtwinters(train: pd.Series, seasonal_periods: int = 7) -> object:
    """
    Holt-Winters với seasonal_periods=7 (tuần) cho ổn định hội tụ.
    Chu kỳ tuần phù hợp với hành vi tiêu thụ điện hộ gia đình.
    """
    model = ExponentialSmoothing(
        train,
        trend="add",
        seasonal="add",
        seasonal_periods=seasonal_periods,
        initialization_method="estimated"
    )
    return model.fit(optimized=True, use_brute=True)


def fit_sarima(train: pd.Series,
               order: tuple = (1, 1, 1),
               seasonal_order: tuple = (1, 0, 1, 7)) -> object:
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    return model.fit(disp=False)


def plot_forecast(train: pd.Series, test: pd.Series,
                  forecasts: dict, save_path: str = None):
    """forecasts = {'Model Name': pd.Series}"""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(train.index[-180:], train.iloc[-180:], label="Train (last 180d)", color="gray")
    ax.plot(test.index, test, label="Actual", color="black", linewidth=1.5)
    colors = ["steelblue", "darkorange", "green"]
    for (name, fc), color in zip(forecasts.items(), colors):
        ax.plot(test.index, fc, label=name, color=color, linestyle="--")
    ax.set_title("Daily Energy Consumption – Forecast Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("Global Active Power (kW)")
    ax.legend()
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_residuals(test: pd.Series, forecast: pd.Series,
                   model_name: str = "Model", save_path: str = None):
    residuals = test - forecast
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(residuals.index, residuals)
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_title(f"{model_name} – Residuals over Time")
    axes[0].set_xlabel("Date")

    axes[1].hist(residuals.dropna(), bins=40, edgecolor="black")
    axes[1].set_title(f"{model_name} – Residual Distribution")
    axes[1].set_xlabel("Residual")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_residuals_by_season(test: pd.Series, forecast: pd.Series,
                              model_name: str = "Model", save_path: str = None):
    """Phân tích residual theo mùa."""
    residuals = (test - forecast).dropna()
    df_res = pd.DataFrame({"residual": residuals})
    df_res["month"] = df_res.index.month
    df_res["season"] = df_res["month"].map(
        lambda m: "Winter" if m in [12, 1, 2] else
                  "Spring" if m in [3, 4, 5] else
                  "Summer" if m in [6, 7, 8] else "Fall"
    )
    season_order = ["Winter", "Spring", "Summer", "Fall"]
    fig, ax = plt.subplots(figsize=(8, 5))
    data_ordered = [df_res[df_res["season"] == s]["residual"].values for s in season_order]
    ax.boxplot(data_ordered, labels=season_order)
    ax.axhline(0, color="red", linestyle="--")
    ax.set_title(f"{model_name} – Residuals by Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("Residual")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
