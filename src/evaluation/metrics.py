import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric Mean Absolute Percentage Error (%)."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = (np.abs(y_true) + np.abs(y_pred)) > 0
    return float(np.mean(
        2 * np.abs(y_pred[mask] - y_true[mask]) /
        (np.abs(y_true[mask]) + np.abs(y_pred[mask]))
    ) * 100)


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series, model_name: str = "Model") -> dict:
    """Tính MAE, RMSE, sMAPE cho một mô hình dự báo."""
    mask = y_true.notna() & y_pred.notna()
    yt, yp = y_true[mask].values, y_pred[mask].values
    return {
        "Model": model_name,
        "MAE": round(mean_absolute_error(yt, yp), 4),
        "RMSE": round(np.sqrt(mean_squared_error(yt, yp)), 4),
        "sMAPE (%)": round(smape(yt, yp), 2),
    }


def compare_models(results: list) -> pd.DataFrame:
    """
    results: list of dicts từ evaluate_forecast.
    Trả về DataFrame so sánh, highlight model tốt nhất theo RMSE.
    """
    df = pd.DataFrame(results).set_index("Model")
    df["best_rmse"] = df["RMSE"] == df["RMSE"].min()
    return df
