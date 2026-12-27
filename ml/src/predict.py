"""Suy luận cho một hồ sơ Gold.

- Nạp pipeline đã fit và hai ngưỡng OOF, không huấn luyện lại.
- Sắp cột theo mô hình, loại khóa khách hàng và nhãn khỏi đầu vào.
- Phân tầng trên xác suất lớp 1 trước khi làm tròn.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Mapping

import joblib
import pandas as pd


def classify_risk(probability: float, t1: float, t2: float) -> tuple[str, str]:
    if not 0 <= probability <= 1 or not 0 <= t1 < t2 <= 1:
        raise ValueError("Xác suất hoặc ngưỡng rủi ro không hợp lệ.")
    if probability < t1:
        return "LOW_RISK", "AUTO_APPROVE"
    if probability < t2:
        return "MEDIUM_RISK", "MANUAL_REVIEW"
    return "HIGH_RISK", "AUTO_REJECT"


@dataclass(frozen=True)
class Predictor:
    model: object
    t1: float
    t2: float
    source: str = "local"

    @classmethod
    def load(cls, model_source: Path | BinaryIO, thresholds_path: Path,
             *, source: str = "local") -> "Predictor":
        config = json.loads(thresholds_path.read_text(encoding="utf-8-sig"))
        t1, t2 = config["t1"], config["t2"]
        if (type(t1) not in (int, float) or type(t2) not in (int, float)
                or not 0 <= t1 < t2 <= 1):
            raise ValueError("thresholds.json phải thỏa 0 <= t1 < t2 <= 1.")

        model = joblib.load(model_source)
        if not callable(getattr(model, "predict_proba", None)) or list(model.classes_) != [0, 1]:
            raise ValueError("Pipeline phải trả xác suất theo thứ tự lớp [0, 1].")
        columns = list(model.feature_names_in_)
        if not columns or len(columns) != len(set(columns)) or any(
            col.strip().upper() in {"SK_ID_CURR", "TARGET"} for col in columns
        ):
            raise ValueError("Danh sách đặc trưng đầu vào của mô hình không hợp lệ.")
        return cls(model, t1, t2, source)

    def predict(self, features: Mapping) -> dict:
        columns = self.model.feature_names_in_
        # JSONB không giữ thứ tự khóa. Phân biệt cột bị thiếu với giá trị NULL.
        if not set(columns).issubset(features):
            raise ValueError("Hồ sơ Gold thiếu cột mà mô hình yêu cầu.")
        frame = pd.DataFrame([features], columns=columns)
        scores = self.model.predict_proba(frame)
        if scores.shape != (1, 2):
            raise ValueError("Cần đúng hai xác suất cho một hồ sơ.")
        negative, probability = map(float, scores[0])
        if not (0 <= negative <= 1 and abs(negative + probability - 1) <= 1e-5):
            raise ValueError("Phân phối xác suất không hợp lệ.")
        tier, action = classify_risk(probability, self.t1, self.t2)
        return {"probability": probability, "risk_tier": tier, "action": action,
                "model_source": self.source}
