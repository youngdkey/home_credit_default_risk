"""Kiểm thử bổ sung cho cấu hình PostgreSQL, audit log 7 cột, lifespan & lỗi 500.

- Chạy ngoại tuyến 100%: không mở PostgreSQL, không gọi Cloudflare R2.
"""

from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import CheckConstraint
from sqlalchemy.exc import SQLAlchemyError

from api import database as db
from api import main
from ml.src.predict import Predictor

ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS_PATH = ROOT / "ml" / "configs" / "thresholds.json"
MODEL_PATH = ROOT / "models" / "best_model.joblib"
_GOLD_TEST_NESTED = ROOT / "data" / "exports" / "gold" / "gold_test.parquet"
GOLD_TEST_PATH = (
    _GOLD_TEST_NESTED
    if _GOLD_TEST_NESTED.is_file()
    else ROOT / "data" / "exports" / "gold_test.parquet"
)
_ENV_KEYS = (
    "DEMO_MODE", "DATABASE_URL", "DATABASE_HOST_OVERRIDE",
    "MODEL_PATH", "THRESHOLDS_PATH",
    "R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME",
)


def _load_real_thresholds() -> dict:
    return json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8-sig"))


class _FixedProbaModel:
    """Estimator siêu nhẹ cho phép điều khiển chính xác xác suất lớp 1 qua cột 'p'."""

    classes_ = np.array([0, 1])
    feature_names_in_ = np.array(["p", "extra_num"])

    def predict_proba(self, frame):
        p = float(frame["p"].iloc[0])
        return np.array([[1.0 - p, p]], dtype=float)


@pytest.fixture
def api_client_factory(monkeypatch):
    """Dựng TestClient cách ly hoàn toàn .env, chặn mạng R2 và xác minh engine.dispose()."""
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(main, "get_r2_client", lambda: pytest.fail("Unexpected R2 call"))
    cfg = _load_real_thresholds()

    @contextmanager
    def _open(*, source="local", t1=cfg["t1"], t2=cfg["t2"],
              sample=None, predictor=None):
        engine = MagicMock()
        conn_connect = engine.connect.return_value.__enter__.return_value
        conn_begin = engine.begin.return_value.__enter__.return_value
        conn_connect.scalar.return_value = (
            {"p": 0.03, "extra_num": 1.0} if sample is None else sample
        )
        active_predictor = predictor or Predictor(_FixedProbaModel(), t1, t2, source)
        monkeypatch.setattr(main.db, "get_engine", lambda: engine)
        monkeypatch.setattr(main, "load_predictor", lambda: active_predictor)
        with TestClient(main.app) as client:
            yield client, engine, conn_begin, conn_connect
        engine.dispose.assert_called_once()

    return _open


def test_health_returns_200(api_client_factory):
    with api_client_factory() as (client, _, _, _):
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "model_source": "local"
        }


# =============================================================================
# 1. Ngưỡng thật & toàn vẹn kiểm toán prediction_logs (7 cột)
# =============================================================================

def test_real_thresholds_json_contract():
    cfg = _load_real_thresholds()
    t1, t2, gap = cfg["t1"], cfg["t2"], cfg["min_tier_gap"]
    assert type(t1) in (int, float) and type(t2) in (int, float)
    assert 0.0 <= t1 < t2 <= 1.0
    assert (t1, t2) == (0.065, 0.28)
    assert gap > 0 and (t2 - t1) >= gap
    tiers = cfg["tiers"]
    assert set(tiers) == {"LOW_RISK", "MEDIUM_RISK", "HIGH_RISK"}
    assert tiers["LOW_RISK"]["action"] == "AUTO_APPROVE"
    assert tiers["MEDIUM_RISK"]["action"] == "MANUAL_REVIEW"
    assert tiers["HIGH_RISK"]["action"] == "AUTO_REJECT"

@pytest.mark.parametrize("prob,tier,action,source", [
    (0.0309, "LOW_RISK", "AUTO_APPROVE", "local"),
    (0.1429, "MEDIUM_RISK", "MANUAL_REVIEW", "r2"),
    (0.2994, "HIGH_RISK", "AUTO_REJECT", "local"),
])
def test_predict_audit_log_payload_matches_response_and_thresholds(
    api_client_factory, prob, tier, action, source
):
    with api_client_factory(source=source) as (client, _, conn_begin, _):
        conn_begin.scalar.return_value = {"p": prob, "extra_num": 0.0}
        resp = client.post("/predict", json={"SK_ID_CURR": 100005})
        assert resp.status_code == 200
        body = resp.json()

        conn_begin.execute.assert_called_once()
        stmt, logged = conn_begin.execute.call_args.args
        assert stmt.table is db.prediction_logs
        assert logged == {
            "sk_id_curr": body["SK_ID_CURR"],
            "probability": body["probability"],
            "risk_tier": tier,
            "action": action,
            "t1": 0.065,
            "t2": 0.28,
            "model_source": source,
        }


def test_predict_repeat_calls_append_separate_logs(api_client_factory):
    with api_client_factory(source="local") as (client, _, conn_begin, _):
        conn_begin.scalar.return_value = {"p": 0.0309, "extra_num": 1.0}
        first = client.post("/predict", json={"SK_ID_CURR": 100001})
        second = client.post("/predict", json={"SK_ID_CURR": 100001})
        assert first.status_code == 200 and second.status_code == 200
        assert conn_begin.scalar.call_count == 2
        assert conn_begin.execute.call_count == 2
        for call in conn_begin.execute.call_args_list:
            assert call.args[0].table is db.prediction_logs
            assert call.args[1]["sk_id_curr"] == 100001


def test_database_lookup_and_log_prediction_unit():
    conn = MagicMock()
    conn.scalar.return_value = {"AMT_CREDIT": 500000.0}
    found = db.lookup(conn, 100001)
    assert found == {"AMT_CREDIT": 500000.0}
    select_stmt = conn.scalar.call_args.args[0]
    compiled_select = str(select_stmt.compile())
    assert "customer_features_lookup" in compiled_select
    assert "sk_id_curr" in compiled_select

    result = {
        "SK_ID_CURR": 100001,
        "probability": 0.0309,
        "risk_tier": "LOW_RISK",
        "action": "AUTO_APPROVE",
        "model_source": "local",
    }
    db.log_prediction(conn, result, 0.065, 0.28)
    conn.execute.assert_called_once()
    insert_stmt, params = conn.execute.call_args.args
    assert insert_stmt.table is db.prediction_logs
    assert params == {
        "sk_id_curr": 100001,
        "probability": 0.0309,
        "risk_tier": "LOW_RISK",
        "action": "AUTO_APPROVE",
        "t1": 0.065,
        "t2": 0.28,
        "model_source": "local",
    }


# =============================================================================
# 2. Nhánh lỗi 405 / 422 mở rộng / 500 / 503 & lifespan không fallback demo
# =============================================================================

@pytest.mark.parametrize("customer_id", [1, 2**63 - 1])
def test_predict_valid_bigint_boundaries(api_client_factory, customer_id):
    with api_client_factory() as (client, _, conn_begin, _):
        conn_begin.scalar.return_value = {"p": 0.03, "extra_num": 1.0}
        resp = client.post("/predict", json={"SK_ID_CURR": customer_id})
        assert resp.status_code == 200
        assert resp.json()["SK_ID_CURR"] == customer_id


@pytest.mark.parametrize("payload", [
    {"SK_ID_CURR": -1},
    {"SK_ID_CURR": 100001.0},
    {"SK_ID_CURR": 100001.5},
    {"SK_ID_CURR": None},
    {"SK_ID_CURR": "abc"},
])
def test_predict_extra_422_rejections(api_client_factory, payload):
    with api_client_factory() as (client, engine, _, _):
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 422
        engine.begin.assert_not_called()


def test_predict_malformed_json_and_wrong_methods_return_422_405(api_client_factory):
    with api_client_factory() as (client, engine, _, _):
        bad_json = client.post(
            "/predict", content="{invalid-json", headers={"Content-Type": "application/json"}
        )
        assert bad_json.status_code == 422
        assert client.get("/predict").status_code == 405
        assert client.post("/health").status_code == 405
        engine.begin.assert_not_called()


@pytest.mark.parametrize("failure_mode", ["missing_column", "runtime_error"])
def test_predict_returns_500_without_leaking_or_logging(api_client_factory, failure_mode):
    secret = "internal_model_secret_999"
    predictor = None
    if failure_mode == "runtime_error":
        broken = MagicMock()
        broken.source = "local"
        broken.t1, broken.t2 = 0.065, 0.28
        broken.model.feature_names_in_ = np.array(["p", "extra_num"])
        broken.predict.side_effect = RuntimeError(secret)
        predictor = broken

    with api_client_factory(predictor=predictor) as (client, _, conn_begin, _):
        conn_begin.scalar.return_value = (
            {"p": 0.03} if failure_mode == "missing_column" else {"p": 0.03, "extra_num": 1.0}
        )
        resp = client.post("/predict", json={"SK_ID_CURR": 100001})
        assert resp.status_code == 500
        assert resp.json()["detail"] == "Không thể chấm điểm hồ sơ."
        assert secret not in resp.text
        conn_begin.execute.assert_not_called()


def test_returns_503_on_db_errors_and_missing_state(api_client_factory):
    secret_dsn = "postgresql://user:TopSecretPass@localhost/hc"
    with api_client_factory() as (client, engine, conn_begin, conn_connect):
        conn_connect.execute.side_effect = SQLAlchemyError(secret_dsn)
        health_err = client.get("/health")
        assert health_err.status_code == 503
        assert health_err.json()["detail"] == "Không truy cập được các bảng PostgreSQL."
        assert secret_dsn not in health_err.text

        conn_begin.scalar.side_effect = SQLAlchemyError(secret_dsn)
        lookup_err = client.post("/predict", json={"SK_ID_CURR": 100001})
        assert lookup_err.status_code == 503
        assert secret_dsn not in lookup_err.text
        conn_begin.execute.assert_not_called()

        main.app.state.engine = None
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json={"SK_ID_CURR": 100001}).status_code == 503

        # Khôi phục engine để fixture xác minh engine.dispose() khi thoát context.
        main.app.state.engine = engine


@pytest.mark.parametrize("scenario", ["bad_database_url", "missing_thresholds", "missing_model_and_r2"])
def test_lifespan_startup_failures_never_fallback_to_demo(monkeypatch, tmp_path, scenario):
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DEMO_MODE", "0")
    monkeypatch.setattr(main, "get_r2_client", lambda: pytest.fail("Unexpected R2 call"))

    if scenario == "bad_database_url":
        monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
        monkeypatch.setattr(
            main, "load_predictor", lambda: Predictor(_FixedProbaModel(), 0.065, 0.28, "local")
        )
    else:
        engine = MagicMock()
        monkeypatch.setattr(main.db, "get_engine", lambda: engine)
        if scenario == "missing_thresholds":
            monkeypatch.setenv("THRESHOLDS_PATH", str(tmp_path / "missing_thresholds.json"))
        else:
            monkeypatch.setenv("THRESHOLDS_PATH", str(THRESHOLDS_PATH))
            monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing_model.joblib"))

    with TestClient(main.app) as client:
        if scenario != "bad_database_url":
            assert main.app.state.predictor is None
        else:
            assert main.app.state.engine is None
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json={"SK_ID_CURR": 100001}).status_code == 503


# =============================================================================
# 3. Cấu hình api/database.py & Smoke test tùy chọn trên hiện vật cục bộ
# =============================================================================

@pytest.mark.parametrize("bad_url", [
    "",
    "not_a_valid_url::://",
    "sqlite:///:memory:",
    "mysql+pymysql://user:pass@localhost:3306/home_credit",
])
def test_get_engine_rejects_invalid_urls(monkeypatch, bad_url):
    monkeypatch.setenv("DATABASE_URL", bad_url)
    monkeypatch.delenv("DATABASE_HOST_OVERRIDE", raising=False)
    with pytest.raises(ValueError):
        db.get_engine()


def test_get_engine_normalizes_driver_and_hides_parameters(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://hc_app:Secret%401@localhost:5432/home_credit")
    monkeypatch.delenv("DATABASE_HOST_OVERRIDE", raising=False)
    engine = db.get_engine()
    try:
        assert engine.url.drivername == "postgresql+psycopg2"
        assert engine.url.host == "localhost"
        assert engine.hide_parameters is True
    finally:
        engine.dispose()


@pytest.mark.parametrize("host,expected_host", [
    ("localhost", "host.docker.internal"),
    ("127.0.0.1", "host.docker.internal"),
    ("[::1]", "host.docker.internal"),
    ("db.prod.internal", "db.prod.internal"),
])
def test_get_engine_docker_host_override_scope(monkeypatch, host, expected_host):
    monkeypatch.setenv("DATABASE_URL", f"postgresql+psycopg2://hc_app:pass@{host}:5432/hc")
    monkeypatch.setenv("DATABASE_HOST_OVERRIDE", "host.docker.internal")
    engine = db.get_engine()
    try:
        assert engine.url.host == expected_host
    finally:
        engine.dispose()


def test_database_tables_constraints_and_fk():
    logs = db.prediction_logs
    assert {"id", "sk_id_curr", "probability", "risk_tier", "action",
            "t1", "t2", "model_source", "created_at"} == set(logs.columns.keys())
    assert logs.c.id.primary_key and logs.c.id.identity is not None
    assert logs.c.created_at.server_default is not None

    fk_targets = {fk.target_fullname for fk in logs.foreign_keys}
    assert "customer_features_lookup.sk_id_curr" in fk_targets

    checks = [c for c in logs.constraints if isinstance(c, CheckConstraint)]
    assert len(checks) == 3
    sql_texts = " ".join(str(c.sqltext) for c in checks)
    for token in ("probability BETWEEN 0 AND 1", "t1 < t2", "model_source IN",
                  "LOW_RISK", "MEDIUM_RISK", "HIGH_RISK",
                  "AUTO_APPROVE", "MANUAL_REVIEW", "AUTO_REJECT"):
        assert token in sql_texts


@pytest.mark.skipif(
    not (MODEL_PATH.is_file() and THRESHOLDS_PATH.is_file() and GOLD_TEST_PATH.is_file()),
    reason="Cần có sẵn models/best_model.joblib, thresholds.json và gold_test.parquet",
)
def test_predict_real_local_artifacts_three_tiers(monkeypatch):
    import pyarrow.parquet as pq

    sample_ids = [100001, 100005, 100107]
    rows = pq.read_table(
        GOLD_TEST_PATH, filters=[("SK_ID_CURR", "in", sample_ids)]
    ).to_pylist()
    lookup_map = {row.pop("SK_ID_CURR"): row for row in rows}
    assert set(lookup_map) == set(sample_ids)

    predictor = Predictor.load(MODEL_PATH, THRESHOLDS_PATH, source="local")
    engine = MagicMock()
    conn_connect = engine.connect.return_value.__enter__.return_value
    conn_connect.scalar.return_value = lookup_map[100001]
    conn_begin = engine.begin.return_value.__enter__.return_value
    conn_begin.scalar.side_effect = lambda stmt: lookup_map.get(
        stmt.compile().params["sk_id_curr_1"]
    )

    monkeypatch.setenv("DEMO_MODE", "0")
    monkeypatch.setattr(main.db, "get_engine", lambda: engine)
    monkeypatch.setattr(main, "load_predictor", lambda: predictor)

    expected = [
        (100001, "LOW_RISK", "AUTO_APPROVE"),
        (100005, "MEDIUM_RISK", "MANUAL_REVIEW"),
        (100107, "HIGH_RISK", "AUTO_REJECT"),
    ]
    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "ok", "model_source": "local"}
        for customer_id, tier, action in expected:
            resp = client.post("/predict", json={"SK_ID_CURR": customer_id})
            assert resp.status_code == 200
            body = resp.json()
            assert body["SK_ID_CURR"] == customer_id
            assert body["risk_tier"] == tier
            assert body["action"] == action
            assert body["model_source"] == "local"
