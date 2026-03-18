"""
run_papermill.py – Chạy toàn bộ 5 notebooks theo thứ tự pipeline bằng papermill.

Usage:
    python scripts/run_papermill.py

Kết quả notebook đã chạy được lưu tại outputs/reports/
"""
import os
import sys
import time

try:
    import papermill as pm
except ImportError:
    print("Thiếu papermill. Cài bằng: pip install papermill")
    sys.exit(1)

# Đường dẫn
NOTEBOOKS_DIR = "notebooks"
REPORTS_DIR   = "outputs/reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

NOTEBOOKS = [
    "01_eda.ipynb",
    "02_preprocess_feature.ipynb",
    "03_mining_clustering.ipynb",
    "04_anomaly_detection.ipynb",
    "05_forecasting.ipynb",
]

print("=" * 60)
print("PAPERMILL PIPELINE – Energy Demand Forecasting")
print("=" * 60)

total_start = time.time()
errors = []

for nb_name in NOTEBOOKS:
    input_path  = os.path.join(NOTEBOOKS_DIR, nb_name)
    output_path = os.path.join(REPORTS_DIR, nb_name)

    print(f"\n▶ Running {nb_name} ...")
    t0 = time.time()
    try:
        pm.execute_notebook(
            input_path,
            output_path,
            kernel_name="python3",
            cwd=NOTEBOOKS_DIR,   # notebook chạy trong thư mục notebooks/ để path '../' đúng
        )
        elapsed = time.time() - t0
        print(f"  ✓ Done in {elapsed:.1f}s → {output_path}")
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  ✗ FAILED in {elapsed:.1f}s: {e}")
        errors.append(nb_name)

total_elapsed = time.time() - total_start
print("\n" + "=" * 60)
if errors:
    print(f"Pipeline hoàn thành với {len(errors)} lỗi: {errors}")
else:
    print(f"Pipeline hoàn thành thành công! ({total_elapsed:.1f}s)")
print(f"Notebooks đã chạy lưu tại: {REPORTS_DIR}/")
print("=" * 60)
