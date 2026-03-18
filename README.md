# Dự báo nhu cầu năng lượng – UCI Household Power Consumption

Đề tài: Khai phá dữ liệu tiêu thụ điện năng hộ gia đình, bao gồm phân cụm hành vi, phát hiện bất thường, khai phá luật kết hợp và dự báo chuỗi thời gian.

## Dataset

- Nguồn: [UCI Machine Learning Repository – Individual Household Electric Power Consumption](https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption)
- Tải về và đặt tại: `data/raw/household_power_consumption.txt`
- Kích thước: ~2 triệu bản ghi, độ phân giải 1 phút, từ 2006–2010

## Cấu trúc repo

```
DATA_MINING_ENERGY_FORECAST/
├── configs/params.yaml          # Tham số toàn bộ pipeline
├── data/
│   ├── raw/                     # Dữ liệu gốc (không commit nếu lớn)
│   └── processed/               # Dữ liệu sau tiền xử lý
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocess_feature.ipynb
│   ├── 03_mining_clustering.ipynb
│   ├── 04_anomaly_detection.ipynb
│   └── 05_forecasting.ipynb
├── src/
│   ├── data/         loader.py, cleaner.py
│   ├── features/     builder.py
│   ├── mining/       clustering.py, anomaly.py, association.py
│   ├── models/       forecasting.py
│   ├── evaluation/   metrics.py
│   └── visualization/plots.py
├── scripts/
│   └── run_pipeline.py          # Chạy toàn bộ pipeline
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── models/
├── requirements.txt
└── README.md
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy pipeline

```bash
# 1. Cài dependencies
pip install -r requirements.txt

# 2. Cập nhật đường dẫn dữ liệu trong configs/params.yaml nếu cần

# 3. Chạy toàn bộ notebooks tự động (khuyến nghị)
python scripts/run_papermill.py

# Hoặc chạy pipeline Python thuần
python scripts/run_pipeline.py
```

Kết quả (figures, tables) được lưu tại `outputs/`.  
Notebooks đã thực thi được lưu tại `outputs/reports/`.

## Chạy notebooks theo thứ tự

```
01_eda.ipynb → 02_preprocess_feature.ipynb → 03_mining_clustering.ipynb
→ 04_anomaly_detection.ipynb → 05_forecasting.ipynb
```

## Nội dung chính

| Module | Kỹ thuật |
|--------|----------|
| Clustering | KMeans + Elbow + Silhouette/DBI |
| Association Rules | Apriori trên trạng thái peak/off-peak |
| Anomaly Detection | Isolation Forest + phân tích theo mùa |
| Forecasting | Seasonal Naive / Holt-Winters / SARIMA |
| Metrics | MAE, RMSE, sMAPE, Silhouette, Davies-Bouldin |
