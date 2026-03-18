import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def build_daily_transactions(df_minute: pd.DataFrame,
                              peak_start: int = 17,
                              peak_end: int = 22,
                              high_quantile: float = 0.75) -> pd.DataFrame:
    """
    Rời rạc hoá dữ liệu phút thành transaction theo ngày.
    Mỗi ngày là 1 transaction gồm các item:
      - 'peak_hour'   : tiêu thụ cao trong giờ cao điểm
      - 'off_peak'    : tiêu thụ thấp ngoài giờ cao điểm
      - 'high_sub1/2/3': sub-metering cao (> quantile 75%)
      - 'weekend'     : ngày cuối tuần
    """
    # Chỉ giữ các cột numeric cần thiết, tránh lỗi dtype object
    numeric_cols = ["Global_active_power", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
    df = df_minute[numeric_cols].copy()
    df["hour"] = df.index.hour
    df["date"] = df.index.date

    # Ngưỡng cao cho từng sub-metering
    thresh = {
        "Sub_metering_1": df["Sub_metering_1"].quantile(high_quantile),
        "Sub_metering_2": df["Sub_metering_2"].quantile(high_quantile),
        "Sub_metering_3": df["Sub_metering_3"].quantile(high_quantile),
        "Global_active_power": df["Global_active_power"].quantile(high_quantile),
    }

    records = []
    for date, grp in df.groupby("date"):
        peak_grp = grp[(grp["hour"] >= peak_start) & (grp["hour"] < peak_end)]
        off_grp = grp[(grp["hour"] < peak_start) | (grp["hour"] >= peak_end)]

        items = set()
        if len(peak_grp) > 0 and peak_grp["Global_active_power"].mean() > thresh["Global_active_power"]:
            items.add("peak_high")
        else:
            items.add("peak_low")

        if len(off_grp) > 0 and off_grp["Global_active_power"].mean() > thresh["Global_active_power"]:
            items.add("offpeak_high")
        else:
            items.add("offpeak_low")

        for sub in ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
            if grp[sub].mean() > thresh[sub]:
                items.add(f"high_{sub.lower()}")

        dow = pd.Timestamp(date).dayofweek
        items.add("weekend" if dow >= 5 else "weekday")

        records.append(list(items))

    return records


def encode_transactions(records: list) -> pd.DataFrame:
    te = TransactionEncoder()
    te_array = te.fit_transform(records)
    return pd.DataFrame(te_array, columns=te.columns_)


def run_apriori(df_encoded: pd.DataFrame,
                min_support: float = 0.1,
                min_confidence: float = 0.5,
                min_lift: float = 1.0) -> pd.DataFrame:
    """Chạy Apriori và trả về association rules đã lọc."""
    freq_items = apriori(df_encoded, min_support=min_support, use_colnames=True)
    if freq_items.empty:
        return pd.DataFrame()
    rules = association_rules(freq_items, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] >= min_lift].sort_values("lift", ascending=False)
    return rules
