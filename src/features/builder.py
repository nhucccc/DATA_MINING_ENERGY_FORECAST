import pandas as pd
import numpy as np


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm các đặc trưng thời gian từ index DatetimeIndex."""
    df = df.copy()
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    df["season"] = df.index.month.map(
        lambda m: 0 if m in [12, 1, 2] else   # Winter
                  1 if m in [3, 4, 5] else     # Spring
                  2 if m in [6, 7, 8] else 3   # Summer / Fall
    )
    return df


def add_lag_features(df: pd.DataFrame, target: str, lags: list = [1, 7, 14, 30]) -> pd.DataFrame:
    """Thêm lag features cho chuỗi thời gian."""
    df = df.copy()
    for lag in lags:
        df[f"{target}_lag{lag}"] = df[target].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target: str, windows: list = [7, 14, 30]) -> pd.DataFrame:
    """Thêm rolling mean và rolling std."""
    df = df.copy()
    for w in windows:
        df[f"{target}_roll_mean{w}"] = df[target].rolling(w).mean()
        df[f"{target}_roll_std{w}"] = df[target].rolling(w).std()
    return df


def build_features(df: pd.DataFrame, target: str = "Global_active_power") -> pd.DataFrame:
    """Pipeline đầy đủ: time + lag + rolling features."""
    df = add_time_features(df)
    df = add_lag_features(df, target)
    df = add_rolling_features(df, target)
    return df


def discretize_peak_state(df_minute: pd.DataFrame,
                           peak_start: int = 17,
                           peak_end: int = 22) -> pd.DataFrame:
    """
    Rời rạc hoá trạng thái peak/off-peak từ dữ liệu phút.
    Trả về DataFrame ngày với cột 'peak_state' (1=peak, 0=off-peak).
    """
    df = df_minute.copy()
    df["hour"] = df.index.hour
    df["is_peak"] = ((df["hour"] >= peak_start) & (df["hour"] < peak_end)).astype(int)

    # Tính tỷ lệ giờ peak trong ngày
    daily_peak = df.resample("D")["is_peak"].mean()
    daily_peak.name = "peak_ratio"

    # Ngày được coi là peak nếu >50% thời gian trong khung peak có tiêu thụ cao
    daily_power = df.resample("D")["Global_active_power"].mean()

    result = pd.DataFrame({"Global_active_power": daily_power, "peak_ratio": daily_peak})
    result["peak_state"] = (result["peak_ratio"] > 0.5).astype(int)
    return result
