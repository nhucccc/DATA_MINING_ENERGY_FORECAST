import pandas as pd

def preprocess_time_series(df: pd.DataFrame, freq: str = "D") -> pd.DataFrame:
    """
    Preprocess time series data:
    - Sort by time
    - Resample
    - Handle missing values
    """

    df = df.sort_values("Timestamp")
    df = df.set_index("Timestamp")

    df_resampled = df.resample(freq).mean(numeric_only=True)

    df_resampled = df_resampled.interpolate(method="time")

    return df_resampled