"""Mô hình mô phỏng, chỉ kích hoạt khi người chạy đặt DEMO_MODE=1.

- Tạo dữ liệu giả trong RAM, không đọc bộ train hoặc nhãn của dự án.
- Đi qua cùng Predictor và phân tầng như pipeline thật.
- Gắn nguồn demo trong API và log, không ghi đè hiện vật ML.
"""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.src.predict import Predictor


def demo_predictor() -> Predictor:
    # Các điểm, nhãn và ngưỡng chỉ dùng minh họa hợp đồng dịch vụ.
    sample = pd.DataFrame({"APP_CREDIT_INCOME_RATIO": [0.5, 1., 2., 4., 6., 9.]})
    model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression())
    model.fit(sample, [0, 0, 0, 1, 1, 1])
    return Predictor(model, 0.35, 0.65, "demo")
