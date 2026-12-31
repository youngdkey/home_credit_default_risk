"""FastAPI cho tra cứu, chấm điểm hồ sơ, giải thích SHAP, What-if và giao diện Demo.

- Nạp mô hình và dữ liệu độ nhạy công suất một lần khi khởi động, ưu tiên local rồi đọc R2 vào RAM.
- Tra cứu một hồ sơ tại PostgreSQL cho /predict; /predict/explain và /predict/what-if ưu tiên PostgreSQL
  và tự fallback đọc gold_test.parquet nếu PostgreSQL chưa sẵn sàng (trừ DEMO_MODE=1).
- Chỉ ghi log vào prediction_logs ở POST /predict; các endpoint mô phỏng/giải thích chạy hoàn toàn trên RAM.
"""

import json
import logging
import math
import os
from contextlib import asynccontextmanager, closing
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from api import database as db
from api.schemas import (
    DetailedPredictionResponse,
    ExplainRequest,
    ManualApplicantRequest,
    PredictionRequest,
    PredictionResponse,
    WhatIfRequest,
    WhatIfResponse,
    _check_financial_and_age_consistency,
)
from ml.src.predict import (
    Predictor,
    build_new_applicant_features,
    recompute_application_derived_features,
)
from src.utils.storage import get_r2_client

logger = logging.getLogger("uvicorn.error")

STATIC_DIR = Path(__file__).resolve().parent / "static"
KEY_INPUT_FIELDS = (
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "CNT_FAM_MEMBERS",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "BUR_AMT_DEBT_SUM",
    "INS_LATE_PERIOD_RATIO",
)


def load_predictor() -> Predictor:
    if os.getenv("DEMO_MODE") == "1":
        from api.demo import demo_predictor
        return demo_predictor()
    model = db.ROOT / os.getenv("MODEL_PATH", "models/best_model.joblib")
    thresholds = db.ROOT / os.getenv("THRESHOLDS_PATH", "ml/configs/thresholds.json")
    if not thresholds.is_file():
        raise FileNotFoundError("Thiếu thresholds.json")
    if model.is_file():
        return Predictor.load(model, thresholds)

    # Dùng đúng object của dự án, không ghi thêm tệp vào models/.
    if not all(os.getenv(k) for k in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")):
        raise ValueError("Thiếu cấu hình tải mô hình R2.")
    with closing(get_r2_client()) as client:
        obj = client.get_object(
            Bucket=os.getenv("R2_BUCKET_NAME", "home-credit-data"),
            Key="models/best_model.joblib",
        )
        with closing(obj["Body"]) as body:
            return Predictor.load(BytesIO(body.read()), thresholds, source="r2")


def load_policy_sensitivity() -> dict[str, Any] | None:
    policy_path = db.ROOT / os.getenv("POLICY_SENSITIVITY_PATH", "ml/configs/policy_sensitivity.json")
    if not policy_path.is_file():
        return None
    try:
        return json.loads(policy_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # pragma: no cover - chỉ phòng ngừa file cấu hình hỏng
        logger.warning("Không đọc được policy_sensitivity.json (%s).", type(exc).__name__)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = None
    app.state.predictor = None
    app.state.policy_sensitivity = load_policy_sensitivity()
    try:
        app.state.engine = db.get_engine()
    except (ValueError, SQLAlchemyError, ImportError) as exc:
        logger.error("Kiểm tra DATABASE_URL và driver PostgreSQL (%s).", type(exc).__name__)
    try:
        app.state.predictor = load_predictor()
    except Exception as exc:
        # Lỗi giải tuần tự của thư viện ML có thể chứa dữ liệu nội bộ.
        logger.error("Kiểm tra model, ml.src.preprocess và thresholds.json (%s).",
                     type(exc).__name__)
    try:
        yield
    finally:
        if app.state.engine is not None:
            app.state.engine.dispose()


app = FastAPI(
    title="Home Credit Default Risk" + (" | DEMO" if os.getenv("DEMO_MODE") == "1" else ""),
    description=("**Mô phỏng** trên dữ liệu huấn luyện giả. Không sử dụng để ra quyết định tín dụng."
                 if os.getenv("DEMO_MODE") == "1" else "Tra cứu đặc trưng, phân tầng rủi ro, SHAP và What-if."),
    lifespan=lifespan,
    swagger_ui_parameters={"validatorUrl": None},
)


def resources(request: Request):
    state = request.app.state
    if state.engine is None or state.predictor is None:
        raise HTTPException(503, "Chưa sẵn sàng kết nối PostgreSQL hoặc chạy mô hình.")
    return state.engine, state.predictor


def predictor_only(request: Request) -> Predictor:
    predictor = request.app.state.predictor
    if predictor is None:
        raise HTTPException(503, "Chưa sẵn sàng mô hình suy luận.")
    return predictor


def _is_db_ready(engine) -> bool:
    if engine is None:
        return False
    try:
        with engine.connect() as conn:
            return conn.scalar(select(db.customer_features.c.sk_id_curr).limit(1)) is not None
    except SQLAlchemyError:
        return False


def _get_gold_test_path() -> Path | None:
    if os.getenv("DEMO_MODE") == "1":
        return None
    exports_dir = db.ROOT / os.getenv("EXPORTS_DIR", "data/exports")
    gold_test_path = exports_dir / "gold" / "gold_test.parquet"
    if not gold_test_path.is_file():
        gold_test_path = exports_dir / "gold_test.parquet"
    return gold_test_path if gold_test_path.is_file() else None


def _lookup_from_gold_parquet(customer_id: int) -> dict[str, Any] | None:
    gold_test_path = _get_gold_test_path()
    if gold_test_path is None:
        return None
    stat = gold_test_path.stat()
    row = _read_gold_row(gold_test_path, stat.st_mtime_ns, stat.st_size, customer_id)
    return row.copy() if row is not None else None


@lru_cache(maxsize=32)
def _read_gold_row(
    gold_test_path: Path, modified_ns: int, size: int, customer_id: int
) -> dict[str, Any] | None:
    """Chỉ giữ một số dòng Parquet trong RAM, đổi khóa khi tệp được cập nhật."""
    import pyarrow.parquet as pq

    table = pq.read_table(gold_test_path, filters=[("SK_ID_CURR", "=", int(customer_id))])
    if table.num_rows == 0:
        return None
    row = table.to_pylist()[0]
    row.pop("SK_ID_CURR", None)
    row.pop("TARGET", None)
    return row


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:  # pragma: no cover
        logger.warning("Không đọc được %s (%s).", path.name, type(exc).__name__)
        return None


def _lookup_for_explain_or_whatif(request: Request, customer_id: int) -> dict[str, Any]:
    engine = getattr(request.app.state, "engine", None)
    db_failed = engine is None
    if engine is not None:
        try:
            with engine.connect() as conn:
                features = db.lookup(conn, customer_id)
                if features is not None:
                    return features
                # Nếu bảng rỗng hoàn toàn, cho phép fallback sang gold_test.parquet nếu có.
                if conn.scalar(select(db.customer_features.c.sk_id_curr).limit(1)) is not None:
                    raise HTTPException(404, "Không tìm thấy SK_ID_CURR trong bảng tra cứu.")
                db_failed = True
        except HTTPException:
            raise
        except SQLAlchemyError:
            db_failed = True

    if db_failed:
        fallback = _lookup_from_gold_parquet(customer_id)
        if fallback is not None:
            return fallback
        if engine is not None:
            raise HTTPException(503, "Không thể tra cứu hồ sơ từ PostgreSQL.")
        raise HTTPException(503, "PostgreSQL chưa kết nối và không có nguồn tra cứu cục bộ.")
    raise HTTPException(404, "Không tìm thấy SK_ID_CURR trong bảng tra cứu.")


def _resolve_thresholds(request: Request, predictor: Predictor, max_manual_rate: float | None) -> tuple[float, float]:
    if max_manual_rate is None:
        return predictor.t1, predictor.t2
    policy = getattr(request.app.state, "policy_sensitivity", None) or load_policy_sensitivity()
    if not policy or not policy.get("curve"):
        return predictor.t1, predictor.t2

    target_pct = round(float(max_manual_rate) * 100.0)
    curve = policy["curve"]
    exact = next((p for p in curve if p.get("cap_pct") == target_pct), None)
    chosen = exact or min(curve, key=lambda p: abs(float(p["max_manual_review_cap"]) - float(max_manual_rate)))
    return float(chosen["t1"]), float(chosen["t2"])


def _extract_key_inputs(features: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in KEY_INPUT_FIELDS:
        if key not in features:
            continue
        val = features[key]
        if isinstance(val, (int, float)) and not math.isfinite(float(val)):
            val = None
        out[key] = val
    return out


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(404, "Chưa có giao diện Demo.")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/v2", response_class=HTMLResponse, include_in_schema=False)
def demo_ui_v2():
    index_path = STATIC_DIR / "index_v2.html"
    if not index_path.is_file():
        raise HTTPException(404, "Chưa có giao diện Demo v2.")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/model/overview")
def get_model_overview(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    engine = getattr(request.app.state, "engine", None)
    db_ok = _is_db_ready(engine)
    parquet_ok = _get_gold_test_path() is not None
    lookup_source = "postgres" if db_ok else ("gold_parquet" if parquet_ok else None)

    exports_dir = db.ROOT / os.getenv("EXPORTS_DIR", "data/exports")
    eval_metrics = _load_json_if_exists(exports_dir / "evaluation_metrics.json") or _load_json_if_exists(
        exports_dir / "evaluation" / "evaluation_metrics.json"
    )
    thresholds = _load_json_if_exists(db.ROOT / os.getenv("THRESHOLDS_PATH", "ml/configs/thresholds.json"))

    # Số liệu đối chứng 5-Fold CV từ README.md (khi không có cv_results.csv cục bộ).
    cv_benchmarks = [
        {"name": "Logistic Regression", "stage": "Baseline", "roc_auc": 0.7680, "pr_auc": 0.2524},
        {"name": "Random Forest", "stage": "Weighted", "roc_auc": 0.7628, "pr_auc": 0.2438},
        {"name": "LightGBM", "stage": "Tuned (Optuna)", "roc_auc": 0.7826, "pr_auc": 0.2718, "baseline_roc_auc": 0.7812, "baseline_pr_auc": 0.2711},
        {"name": "XGBoost", "stage": "Tuned (Optuna)", "roc_auc": 0.7841, "pr_auc": 0.2751, "baseline_roc_auc": 0.7832, "baseline_pr_auc": 0.2732},
        {"name": "Ensemble (0,6 XGB + 0,4 LGB)", "stage": "5-Fold CV", "roc_auc": 0.7852, "pr_auc": 0.2763, "highlight": True},
    ]

    return {
        "model_source": predictor.source if predictor else None,
        "db_connected": db_ok,
        "parquet_fallback": parquet_ok,
        "lookup_source": lookup_source,
        "dataset": {
            "total_train": 307511,
            "total_test": 48744,
            "raw_tables": 8,
            "raw_rows_approx": "56,2 triệu",
            "gold_features": 187,
            "pruned_features": 132,
            "default_rate": 0.080729,
            "dev_samples": 246008,
            "holdout_samples": 61503,
        },
        "cv_benchmarks": cv_benchmarks,
        "evaluation_metrics": eval_metrics,
        "thresholds": thresholds,
    }


@app.get("/health")
def health(request: Request):
    engine, _ = resources(request)
    try:
        with engine.connect() as conn:
            conn.execute(select(db.prediction_logs).limit(0))
            sample = conn.scalar(select(db.customer_features.c.features).limit(1))
            if sample is None:
                raise HTTPException(503, "Bảng tra cứu chưa có dữ liệu.")
    except SQLAlchemyError:
        raise HTTPException(503, "Không truy cập được các bảng PostgreSQL.") from None
    predictor = request.app.state.predictor
    if not set(predictor.model.feature_names_in_).issubset(sample):
        raise HTTPException(503, "Đặc trưng không khớp mô hình.")
    return {"status": "ok", "model_source": predictor.source}


@app.get("/policy/sensitivity")
def get_policy_sensitivity(request: Request):
    predictor = getattr(request.app.state, "predictor", None)
    policy = getattr(request.app.state, "policy_sensitivity", None) or load_policy_sensitivity()
    if policy is None:
        raise HTTPException(404, "Chưa có policy_sensitivity.json. Hãy chạy ml/src/evaluate.py.")
    engine = getattr(request.app.state, "engine", None)
    db_ok = _is_db_ready(engine)
    parquet_ok = _get_gold_test_path() is not None
    return {
        **policy,
        "active_thresholds": {
            "t1": predictor.t1 if predictor else policy["baselines"]["unconstrained_3tier"]["t1"],
            "t2": predictor.t2 if predictor else policy["baselines"]["unconstrained_3tier"]["t2"],
        },
        "db_connected": db_ok,
        "parquet_fallback": parquet_ok,
        "lookup_source": "postgres" if db_ok else ("gold_parquet" if parquet_ok else None),
        "model_source": predictor.source if predictor else None,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    engine, predictor = resources(request)
    try:
        with engine.begin() as conn:
            features = db.lookup(conn, payload.SK_ID_CURR)
            if features is None:
                raise HTTPException(404, "Không tìm thấy SK_ID_CURR trong bảng tra cứu.")
            result = PredictionResponse(
                SK_ID_CURR=payload.SK_ID_CURR, **predictor.predict(features)
            )
            db.log_prediction(conn, result.model_dump(), predictor.t1, predictor.t2)
    except HTTPException:
        raise
    except SQLAlchemyError:
        raise HTTPException(503, "Không thể tra cứu hoặc lưu dự đoán.") from None
    except Exception:
        logger.error("Dữ liệu không tương thích mô hình.")
        raise HTTPException(500, "Không thể chấm điểm hồ sơ.") from None
    return result


@app.post("/predict/explain", response_model=DetailedPredictionResponse)
def predict_explain(payload: ExplainRequest, request: Request) -> DetailedPredictionResponse:
    predictor = predictor_only(request)
    t1, t2 = _resolve_thresholds(request, predictor, payload.max_manual_rate)
    features = _lookup_for_explain_or_whatif(request, payload.SK_ID_CURR)
    try:
        detailed = predictor.predict_detailed(features, t1=t1, t2=t2, top_k=5)
        return DetailedPredictionResponse(
            SK_ID_CURR=payload.SK_ID_CURR,
            key_inputs=_extract_key_inputs(features),
            **detailed,
        )
    except Exception as exc:
        logger.error("Lỗi giải thích hồ sơ (%s).", type(exc).__name__)
        raise HTTPException(500, "Không thể giải thích hồ sơ.") from None


@app.post("/predict/what-if", response_model=WhatIfResponse)
def predict_what_if(payload: WhatIfRequest, request: Request) -> WhatIfResponse:
    predictor = predictor_only(request)
    t1, t2 = _resolve_thresholds(request, predictor, payload.max_manual_rate)
    overrides = payload.overrides.model_dump(exclude_none=True)
    base_features = _lookup_for_explain_or_whatif(request, payload.SK_ID_CURR)
    sim_features = recompute_application_derived_features(base_features, overrides)
    try:
        _check_financial_and_age_consistency(
            amt_credit=sim_features.get("AMT_CREDIT"),
            amt_annuity=sim_features.get("AMT_ANNUITY"),
            amt_goods_price=sim_features.get("AMT_GOODS_PRICE"),
            days_birth=sim_features.get("DAYS_BIRTH"),
            days_employed=sim_features.get("DAYS_EMPLOYED"),
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None

    try:
        before_raw = predictor.predict_detailed(base_features, t1=t1, t2=t2, top_k=5)
        after_raw = predictor.predict_detailed(sim_features, t1=t1, t2=t2, top_k=5)

        before = DetailedPredictionResponse(
            SK_ID_CURR=payload.SK_ID_CURR,
            key_inputs=_extract_key_inputs(base_features),
            **before_raw,
        )
        after = DetailedPredictionResponse(
            SK_ID_CURR=payload.SK_ID_CURR,
            key_inputs=_extract_key_inputs(sim_features),
            **after_raw,
        )
        delta_prob = float(after.probability - before.probability)
        return WhatIfResponse(
            SK_ID_CURR=payload.SK_ID_CURR,
            before=before,
            after=after,
            delta_probability=delta_prob,
            delta_pct_pts=round(delta_prob * 100.0, 3),
            tier_changed=(before.risk_tier != after.risk_tier),
            action_changed=(before.action != after.action),
        )
    except Exception as exc:
        logger.error("Lỗi mô phỏng What-if (%s).", type(exc).__name__)
        raise HTTPException(500, "Không thể chạy mô phỏng What-if.") from None


@app.post("/predict/manual", response_model=DetailedPredictionResponse)
def predict_manual(payload: ManualApplicantRequest, request: Request) -> DetailedPredictionResponse:
    predictor = predictor_only(request)
    t1, t2 = _resolve_thresholds(request, predictor, payload.max_manual_rate)
    raw_input = payload.applicant.model_dump()
    if raw_input.get("AMT_GOODS_PRICE") is None:
        raw_input["AMT_GOODS_PRICE"] = raw_input["AMT_CREDIT"]
    try:
        features = build_new_applicant_features(list(predictor.model.feature_names_in_), raw_input)
        detailed = predictor.predict_detailed(features, t1=t1, t2=t2, top_k=5)
        return DetailedPredictionResponse(
            SK_ID_CURR=None,
            key_inputs=_extract_key_inputs(features),
            **detailed,
        )
    except Exception as exc:
        logger.error("Lỗi chấm điểm hồ sơ mới (%s).", type(exc).__name__)
        raise HTTPException(500, "Không thể chấm điểm hồ sơ mới.") from None
