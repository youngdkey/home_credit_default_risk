"""Suy luận, giải thích SHAP cục bộ và mô phỏng What-if cho hồ sơ tín dụng.

- Giữ nguyên hợp đồng Predictor.load / Predictor.predict cho POST /predict.
- Bổ sung tính lại các biến dẫn xuất Gold (theo dbt_home_credit/macros/gold.sql)
  cho mô phỏng What-if và tạo mới hồ sơ khách hàng chưa có trong DB.
- Tính đóng góp SHAP cục bộ nhanh bằng TreeExplainer (0.6 XGBoost + 0.4 LightGBM).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, BinaryIO, Iterable, Mapping, Protocol
from weakref import WeakKeyDictionary

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.pipeline import Pipeline

try:
    import shap
except ImportError:  # pragma: no cover - chỉ xảy ra nếu chạy image tối giản không cài shap
    shap = None


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


# Nhãn tiếng Việt ngắn gọn cho các đặc trưng quan trọng hay xuất hiện trong SHAP / What-if.
FEATURE_LABELS_VI: dict[str, str] = {
    "APP_EXT_SOURCE_MEAN": "Điểm tín dụng ngoài trung bình",
    "APP_EXT_SOURCE_MIN": "Điểm tín dụng ngoài thấp nhất",
    "APP_EXT_SOURCE_MAX": "Điểm tín dụng ngoài cao nhất",
    "EXT_SOURCE_1": "Điểm tín dụng ngoài nguồn 1",
    "EXT_SOURCE_2": "Điểm tín dụng ngoài nguồn 2",
    "EXT_SOURCE_3": "Điểm tín dụng ngoài nguồn 3",
    "APP_CREDIT_TERM": "Tỷ lệ trả góp / Khoản vay (kỳ hạn)",
    "APP_CREDIT_INCOME_RATIO": "Tỷ lệ Khoản vay / Thu nhập năm",
    "APP_ANNUITY_INCOME_RATIO": "Áp lực trả góp / Thu nhập năm",
    "APP_GOODS_CREDIT_RATIO": "Tỷ lệ Giá trị tài sản / Khoản vay",
    "APP_INCOME_PER_PERSON": "Thu nhập bình quân / nhân khẩu",
    "APP_EMPLOYED_BIRTH_RATIO": "Tỷ lệ thâm niên làm việc / tuổi",
    "GOLD_BUR_DEBT_INCOME_RATIO": "Tỷ lệ dư nợ CIC / Thu nhập",
    "AMT_INCOME_TOTAL": "Tổng thu nhập năm",
    "AMT_CREDIT": "Số tiền đề nghị vay",
    "AMT_ANNUITY": "Số tiền trả góp định kỳ",
    "AMT_GOODS_PRICE": "Giá trị hàng hóa / tài sản mua",
    "DAYS_BIRTH": "Tuổi khách hàng (ngày âm)",
    "DAYS_EMPLOYED": "Thâm niên làm việc (ngày âm)",
    "CNT_CHILDREN": "Số con phụ thuộc",
    "CNT_FAM_MEMBERS": "Tổng số nhân khẩu gia đình",
    "CODE_GENDER": "Giới tính",
    "NAME_CONTRACT_TYPE": "Loại hợp đồng vay",
    "NAME_INCOME_TYPE": "Nhóm nguồn thu nhập",
    "NAME_EDUCATION_TYPE": "Trình độ học vấn",
    "NAME_FAMILY_STATUS": "Tình trạng hôn nhân",
    "NAME_HOUSING_TYPE": "Tình trạng nhà ở",
    "OCCUPATION_TYPE": "Nghề nghiệp",
    "ORGANIZATION_TYPE": "Loại hình đơn vị công tác",
    "OWN_CAR_AGE": "Tuổi xe ô tô sở hữu",
    "FLAG_OWN_CAR": "Sở hữu ô tô",
    "REGION_RATING_CLIENT": "Xếp hạng rủi ro khu vực",
    "REGION_RATING_CLIENT_W_CITY": "Xếp hạng khu vực theo thành phố",
    "INS_LATE_PERIOD_RATIO": "Tỷ lệ kỳ trả chậm lịch sử",
    "INS_PAYMENT_RATIO": "Tỷ lệ đã thanh toán / phải trả",
    "INS_DAYS_PAST_DUE_MAX": "Số ngày quá hạn tối đa",
    "INS_UNDERPAID_PERIOD_RATIO": "Tỷ lệ kỳ trả thiếu tiền",
    "PREV_APPROVED_RATIO": "Tỷ lệ đơn vay cũ được duyệt",
    "PREV_REFUSED_RATIO": "Tỷ lệ đơn vay cũ bị từ chối",
    "PREV_CREDIT_APP_RATIO_MEAN": "Tỷ lệ được cấp / xin vay cũ",
    "BUR_ACTIVE_RATIO": "Tỷ lệ khoản vay CIC đang mở",
    "BUR_DAYS_CREDIT_MAX": "Thời điểm mở khoản CIC gần nhất",
    "BUR_DAYS_CREDIT_MEAN": "Tuổi trung bình khoản vay CIC",
    "BUR_OVERDUE_LOAN_COUNT": "Số khoản vay CIC đang quá hạn",
    "BUR_AMT_DEBT_SUM": "Tổng dư nợ CIC hiện tại",
    "CC_UTILIZATION_MEAN": "Tỷ lệ sử dụng hạn mức thẻ TD",
    "CC_DRAWINGS_MEAN": "Mức rút tiền thẻ tín dụng TB",
    "POS_DPD_MAX": "Quá hạn tối đa trả góp POS",
    "BB_WORST_STATUS": "Trạng thái nợ xấu nhất CIC",
    "IS_APP_EMPLOYED_ANOMALY": "Cờ chưa có dữ liệu việc làm (365243)",
    "HAS_BUREAU_HISTORY": "Có lịch sử tín dụng CIC",
    "FLAG_DOCUMENT_3": "Nộp chứng từ loại 3",
}

HISTORY_COUNT_FLAGS: dict[str, tuple[str, ...]] = {
    "HAS_BUREAU_HISTORY": ("BUR_LOAN_COUNT", "BUR_AMT_DEBT_SUM", "BUR_OVERDUE_LOAN_COUNT"),
    "HAS_PREVIOUS_HISTORY": ("PREV_APPLICATION_COUNT", "PREV_APPROVED_RATIO", "PREV_REFUSED_RATIO"),
    "HAS_BUREAU_BALANCE_HISTORY": ("BB_LOAN_COUNT",),
    "HAS_POS_HISTORY": ("POS_CONTRACT_COUNT",),
    "HAS_CREDIT_CARD_HISTORY": ("CC_CONTRACT_COUNT",),
    "HAS_INSTALLMENTS_HISTORY": ("INS_PERIOD_COUNT", "INS_LATE_PERIOD_RATIO"),
}

_EXPLAINER_CACHE: WeakKeyDictionary[VotingClassifier, dict[str, Any]] = WeakKeyDictionary()
_EXPLAINER_LOCK = Lock()


def classify_risk(probability: float, t1: float, t2: float) -> tuple[str, str]:
    if not 0 <= probability <= 1 or not 0 <= t1 < t2 <= 1:
        raise ValueError("Xác suất hoặc ngưỡng rủi ro không hợp lệ.")
    if probability < t1:
        return "LOW_RISK", "AUTO_APPROVE"
    if probability < t2:
        return "MEDIUM_RISK", "MANUAL_REVIEW"
    return "HIGH_RISK", "AUTO_REJECT"


def _clean_scalar(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return int(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        return None if not math.isfinite(fval) else fval
    if isinstance(value, str):
        text = value.strip()
        if not text or text.upper() == "XNA" or text == "Unknown":
            return None
        return text
    return value


def _to_finite_float(value: Any) -> float | None:
    cleaned = _clean_scalar(value)
    if cleaned is None or isinstance(cleaned, str):
        return None
    try:
        num = float(cleaned)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _safe_div(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0.0:
        return None
    val = num / den
    return val if math.isfinite(val) else None


def recompute_application_derived_features(
    base_features: Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Áp dụng giá trị ghi đè (What-if / hồ sơ mới) và tính lại các biến dẫn xuất Gold theo gold.sql."""
    row: dict[str, Any] = {k: _clean_scalar(v) for k, v in base_features.items()}
    if overrides:
        for key, raw_val in overrides.items():
            if key in row or key in FEATURE_LABELS_VI or key in {
                "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
                "DAYS_BIRTH", "DAYS_EMPLOYED", "CNT_FAM_MEMBERS", "CNT_CHILDREN",
                "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "BUR_AMT_DEBT_SUM",
                "INS_LATE_PERIOD_RATIO", "BUR_OVERDUE_LOAN_COUNT",
            }:
                row[key] = _clean_scalar(raw_val)

    # Quy tắc Staging: DAYS_EMPLOYED = 365243 -> NULL + cờ IS_APP_EMPLOYED_ANOMALY = 1
    if overrides and "DAYS_EMPLOYED" in overrides:
        days_emp = _to_finite_float(row.get("DAYS_EMPLOYED"))
        if days_emp is not None and abs(days_emp - 365243.0) < 1e-6:
            row["DAYS_EMPLOYED"] = None
            row["IS_APP_EMPLOYED_ANOMALY"] = 1
        elif days_emp is None:
            if "IS_APP_EMPLOYED_ANOMALY" in row and "IS_APP_EMPLOYED_ANOMALY" not in overrides:
                row["IS_APP_EMPLOYED_ANOMALY"] = 1
        else:
            row["IS_APP_EMPLOYED_ANOMALY"] = 0

    amt_income = _to_finite_float(row.get("AMT_INCOME_TOTAL"))
    amt_credit = _to_finite_float(row.get("AMT_CREDIT"))
    amt_annuity = _to_finite_float(row.get("AMT_ANNUITY"))
    amt_goods = _to_finite_float(row.get("AMT_GOODS_PRICE"))
    cnt_fam = _to_finite_float(row.get("CNT_FAM_MEMBERS"))
    days_birth = _to_finite_float(row.get("DAYS_BIRTH"))
    days_employed = _to_finite_float(row.get("DAYS_EMPLOYED"))
    bur_debt = _to_finite_float(row.get("BUR_AMT_DEBT_SUM"))

    # Đồng bộ bộ 10 chỉ số dẫn xuất trong dbt_home_credit/macros/gold.sql
    if "APP_CREDIT_INCOME_RATIO" in row:
        row["APP_CREDIT_INCOME_RATIO"] = _safe_div(amt_credit, amt_income)
    if "APP_ANNUITY_INCOME_RATIO" in row:
        row["APP_ANNUITY_INCOME_RATIO"] = _safe_div(amt_annuity, amt_income)
    if "APP_CREDIT_TERM" in row:
        row["APP_CREDIT_TERM"] = _safe_div(amt_annuity, amt_credit)
    if "APP_GOODS_CREDIT_RATIO" in row:
        row["APP_GOODS_CREDIT_RATIO"] = _safe_div(amt_goods, amt_credit)
    if "APP_INCOME_PER_PERSON" in row:
        row["APP_INCOME_PER_PERSON"] = _safe_div(amt_income, cnt_fam)
    if "APP_EMPLOYED_BIRTH_RATIO" in row:
        row["APP_EMPLOYED_BIRTH_RATIO"] = _safe_div(days_employed, days_birth)
    if "GOLD_BUR_DEBT_INCOME_RATIO" in row:
        row["GOLD_BUR_DEBT_INCOME_RATIO"] = _safe_div(bur_debt, amt_income)

    ext_keys = ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3")
    if any(k in row for k in ext_keys):
        ext_vals = [v for v in (_to_finite_float(row.get(k)) for k in ext_keys) if v is not None]
        if "APP_EXT_SOURCE_MEAN" in row:
            row["APP_EXT_SOURCE_MEAN"] = float(sum(ext_vals) / len(ext_vals)) if ext_vals else None
        if "APP_EXT_SOURCE_MIN" in row:
            row["APP_EXT_SOURCE_MIN"] = float(min(ext_vals)) if ext_vals else None
        if "APP_EXT_SOURCE_MAX" in row:
            row["APP_EXT_SOURCE_MAX"] = float(max(ext_vals)) if ext_vals else None

    for flag_col, signal_cols in HISTORY_COUNT_FLAGS.items():
        if flag_col in row and any(_to_finite_float(row.get(col)) is not None for col in signal_cols):
            row[flag_col] = 1

    return row


def build_new_applicant_features(
    model_columns: list[str] | tuple[str, ...],
    applicant_input: Mapping[str, Any],
) -> dict[str, Any]:
    """Khởi tạo hồ sơ hoàn toàn mới (New-to-Bank) đủ cột mô hình yêu cầu và tính biến dẫn xuất."""
    base: dict[str, Any] = {col: None for col in model_columns}

    # Mặc định hợp lý cho các cờ nhị phân (0/1) khi khách hàng mới không có khai báo riêng.
    for col in model_columns:
        if col in HISTORY_COUNT_FLAGS or col == "IS_APP_EMPLOYED_ANOMALY":
            base[col] = 0
        elif col.startswith(("FLAG_", "REG_", "LIVE_", "EMERGENCYSTATE_MODE")):
            base[col] = 1 if col == "FLAG_MOBIL" else 0

    if "CNT_CHILDREN" in base and applicant_input.get("CNT_CHILDREN") is None:
        base["CNT_CHILDREN"] = 0
    if "CNT_FAM_MEMBERS" in base and applicant_input.get("CNT_FAM_MEMBERS") is None:
        base["CNT_FAM_MEMBERS"] = 1

    return recompute_application_derived_features(base, applicant_input)


def _extract_member_explainers(model: Any) -> dict[str, Any]:
    """Tạo và cache TreeExplainer + bộ giải mã danh mục cho XGBoost / LightGBM."""
    named = getattr(model, "named_estimators_", None)
    if not named:
        return {"mode": "fallback"}
    if not isinstance(model, VotingClassifier):
        return _build_member_explainers(model, named)

    # Concurrent first requests share one construction. A model reload must
    # never pick up another model's pipelines via a recycled object id.
    with _EXPLAINER_LOCK:
        if model not in _EXPLAINER_CACHE:
            _EXPLAINER_CACHE[model] = _build_member_explainers(model, named)
        return _EXPLAINER_CACHE[model]


def _build_member_explainers(model: Any, named: Mapping[str, Any]) -> dict[str, Any]:
    if shap is None:
        return {"mode": "fallback"}
    raw_weights = getattr(model, "weights", None)
    weight_list = list(raw_weights) if raw_weights is not None else [1.0] * len(named)
    total_w = float(sum(weight_list)) or 1.0
    weights = {name: float(w) / total_w for name, w in zip(named.keys(), weight_list)}

    members: dict[str, dict[str, Any]] = {}
    for name, pipe in named.items():
        if not hasattr(pipe, "steps") or len(pipe.steps) < 2:
            continue
        transformer, estimator = pipe[0], pipe[-1]
        feat_names = [s.split("__", 1)[-1] for s in transformer.get_feature_names_out()]

        cat_decoders: dict[str, dict[float, str]] = {}
        if hasattr(transformer, "named_transformers_") and "categorical" in transformer.named_transformers_:
            cat_pipe = transformer.named_transformers_["categorical"]
            if hasattr(cat_pipe, "named_steps") and "encoder" in cat_pipe.named_steps:
                cat_cols = [s.split("__", 1)[-1] for s in cat_pipe.get_feature_names_out()]
                for col, cats in zip(cat_cols, cat_pipe.named_steps["encoder"].categories_):
                    cat_decoders[col] = {float(i): str(label) for i, label in enumerate(cats)}

        tree = shap.TreeExplainer(
            estimator, feature_perturbation="tree_path_dependent", model_output="raw"
        )
        base_logit = float(np.asarray(tree.expected_value).reshape(-1)[-1])
        members[name] = {
            "pipe": pipe,
            "transformer": transformer,
            "estimator": estimator,
            "tree": tree,
            "feature_names": feat_names,
            "cat_decoders": cat_decoders,
            "base_logit": base_logit,
            "base_prob": _sigmoid(base_logit),
            "weight": weights[name],
        }

    return {"mode": "tree_ensemble" if members else "fallback", "members": members}


def _format_feature_value(raw_val: Any) -> str:
    cleaned = _clean_scalar(raw_val)
    if cleaned is None:
        return "Trống (NaN)"
    if isinstance(cleaned, str):
        return cleaned
    if abs(cleaned) >= 1000:
        return f"{cleaned:,.0f}"
    if float(cleaned).is_integer():
        return str(int(cleaned))
    return f"{cleaned:.4f}".rstrip("0").rstrip(".")


def _binary_probability(scores: np.ndarray) -> float:
    if scores.shape != (1, 2):
        raise ValueError("Cần đúng hai xác suất cho một hồ sơ.")
    return float(scores[0, 1])


def explain_row(
    model: Any,
    features: Mapping[str, Any],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    """Chấm điểm xác suất tổng, từng mô hình thành phần và Top đóng góp SHAP cục bộ."""
    columns = list(model.feature_names_in_)
    if not set(columns).issubset(features):
        missing = sorted(set(columns) - set(features))
        raise ValueError(f"Hồ sơ thiếu {len(missing)} cột mà mô hình yêu cầu (vd: {missing[:3]}).")

    frame = pd.DataFrame([{col: features[col] for col in columns}], columns=columns)
    cache = _extract_member_explainers(model)
    member_probs: dict[str, float] = {}
    if cache["mode"] != "tree_ensemble":
        probability = _binary_probability(model.predict_proba(frame))
        # Fallback gọn nhẹ cho mô hình demo (ví dụ LogisticRegression 1 cột trong DEMO_MODE=1).
        drivers = []
        for col in columns[: min(top_k, len(columns))]:
            val = _clean_scalar(features.get(col))
            drivers.append({
                "feature": col,
                "label": FEATURE_LABELS_VI.get(col, col),
                "display_value": _format_feature_value(val),
                "shap_log_odds": 0.0,
                "impact_pct_pts": round((probability - 0.5) * 100.0 / max(1, len(columns)), 2),
            })
        return {
            "probability": probability,
            "base_probability": 0.5,
            "member_probabilities": member_probs,
            "top_risk_up": [d for d in drivers if d["impact_pct_pts"] >= 0][:top_k],
            "top_risk_down": [d for d in drivers if d["impact_pct_pts"] < 0][:top_k],
        }

    members = cache["members"]
    # Soft voting averages the member probabilities. Reuse the same encoded
    # row for prediction and SHAP only for the exact two-step pipelines.
    voting_params = model.get_params(deep=False) if type(model) is VotingClassifier else {}
    reuse_scores = (
        voting_params.get("voting") == "soft"
        and len(members) == len(voting_params["estimators"])
        and all(type(m["pipe"]) is Pipeline and len(m["pipe"]) == 2 for m in members.values())
    )
    member_scores = []
    weighted_logit_shap: np.ndarray | None = None
    weighted_pct_pts: np.ndarray | None = None
    feat_names_ref: list[str] = []
    base_prob_ens = 0.0

    for name, info in members.items():
        encoded = info["transformer"].transform(frame)
        if reuse_scores:
            scores = info["estimator"].predict_proba(encoded)
            member_scores.append(scores)
        else:
            scores = info["pipe"].predict_proba(frame)
        m_prob = _binary_probability(scores)
        member_probs[name] = m_prob
        base_prob_ens += info["weight"] * info["base_prob"]

        raw_vals = info["tree"].shap_values(encoded)
        if isinstance(raw_vals, list):
            raw_vals = raw_vals[1]
        arr = np.asarray(raw_vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[0, :, 1]
        elif arr.ndim == 2:
            arr = arr[0]

        feat_names_ref = info["feature_names"]
        logit_sum = float(arr.sum())
        delta_prob_pct = (m_prob - info["base_prob"]) * 100.0
        scale = (delta_prob_pct / logit_sum) if abs(logit_sum) > 1e-9 else 0.0
        pct_pts = arr * scale

        weighted_logit_shap = arr * info["weight"] if weighted_logit_shap is None else weighted_logit_shap + arr * info["weight"]
        weighted_pct_pts = pct_pts * info["weight"] if weighted_pct_pts is None else weighted_pct_pts + pct_pts * info["weight"]

    if reuse_scores:
        probability = _binary_probability(
            np.average(member_scores, axis=0, weights=voting_params["weights"])
        )
    else:
        probability = _binary_probability(model.predict_proba(frame))
    assert weighted_logit_shap is not None and weighted_pct_pts is not None
    contributions = []
    for idx, col in enumerate(feat_names_ref):
        contributions.append({
            "feature": col,
            "label": FEATURE_LABELS_VI.get(col, col),
            "display_value": _format_feature_value(features.get(col)),
            "shap_log_odds": round(float(weighted_logit_shap[idx]), 4),
            "impact_pct_pts": round(float(weighted_pct_pts[idx]), 3),
        })

    risk_up = sorted(
        (c for c in contributions if c["shap_log_odds"] > 0),
        key=lambda item: item["shap_log_odds"],
        reverse=True,
    )[:top_k]
    risk_down = sorted(
        (c for c in contributions if c["shap_log_odds"] < 0),
        key=lambda item: item["shap_log_odds"],
    )[:top_k]

    return {
        "probability": probability,
        "base_probability": float(base_prob_ens),
        "member_probabilities": member_probs,
        "top_risk_up": risk_up,
        "top_risk_down": risk_down,
    }


class ProbabilityModel(Protocol):
    @property
    def feature_names_in_(self) -> Iterable[str]: ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class Predictor:
    model: ProbabilityModel
    t1: float
    t2: float
    source: str = "local"

    @classmethod
    def load(cls, model_source: Path | str | BinaryIO, thresholds_path: Path | str,
             *, source: str = "local") -> "Predictor":
        thresholds_file = Path(thresholds_path)
        config = json.loads(thresholds_file.read_text(encoding="utf-8-sig"))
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

    def predict(self, features: Mapping[str, Any]) -> dict[str, Any]:
        columns = list(self.model.feature_names_in_)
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

    def predict_detailed(
        self,
        features: Mapping[str, Any],
        *,
        t1: float | None = None,
        t2: float | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Chấm điểm kèm phân tầng theo cặp ngưỡng tùy chọn, xác suất thành viên và Local SHAP."""
        active_t1 = self.t1 if t1 is None else float(t1)
        active_t2 = self.t2 if t2 is None else float(t2)
        explained = explain_row(self.model, features, top_k=top_k)
        tier, action = classify_risk(explained["probability"], active_t1, active_t2)
        return {
            **explained,
            "risk_tier": tier,
            "action": action,
            "t1": active_t1,
            "t2": active_t2,
            "model_source": self.source,
        }
