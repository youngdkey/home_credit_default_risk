"""Kiểm tra hợp đồng phục vụ bằng dữ liệu giả, không mở DB hay gọi R2.

- Bao phủ biên phân tầng, cột bị thiếu và hợp đồng pipeline của nhóm ML.
- Kiểm tra tuần tự hóa local, R2 giả lập và chế độ demo tách biệt.
- Lỗi ghi log phải hủy giao dịch và không trả kết quả thành công.
"""
from io import BytesIO
from unittest.mock import MagicMock

import joblib
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from api import main
from api.demo import demo_predictor
from ml.src.predict import Predictor, classify_risk


@pytest.mark.parametrize("p,tier,action", [
    (0, "LOW_RISK", "AUTO_APPROVE"),
    (0.2499, "LOW_RISK", "AUTO_APPROVE"),
    (0.25, "MEDIUM_RISK", "MANUAL_REVIEW"),
    (0.7499, "MEDIUM_RISK", "MANUAL_REVIEW"),
    (0.75, "HIGH_RISK", "AUTO_REJECT"),
    (1, "HIGH_RISK", "AUTO_REJECT"),
])
def test_boundaries(p, tier, action):
    assert classify_risk(p, .25, .75) == (tier, action)


@pytest.mark.parametrize("p,a,b", [(float("nan"), 0, 1), (-1, 0, 1), (1.1, 0, 1),
                                   (.1, .5, .5), (.1, .8, .2)])
def test_invalid_distribution(p, a, b):
    with pytest.raises(ValueError):
        classify_risk(p, a, b)


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    model, config = tmp_path / "model.joblib", tmp_path / "thresholds.json"
    joblib.dump(demo_predictor().model, model)
    config.write_text('{"t1":0.25,"t2":0.75}', encoding="utf8")
    monkeypatch.setenv("MODEL_PATH", str(model))
    monkeypatch.setenv("THRESHOLDS_PATH", str(config))
    monkeypatch.setenv("DEMO_MODE", "0")
    return model, config


def test_local_load_and_null(artifacts, monkeypatch):
    monkeypatch.setattr(main, "get_r2_client", lambda: pytest.fail("Unexpected network"))
    pipeline = main.load_predictor()
    assert pipeline.source == "local"
    result = pipeline.predict({"APP_CREDIT_INCOME_RATIO": None, "extra": 0})
    assert 0 <= result["probability"] <= 1
    with pytest.raises(ValueError):
        pipeline.predict({"extra": 0})


@pytest.mark.parametrize("bad", ['{"t1":true,"t2":1}', '{"t1":0.9,"t2":0.2}', '{}'])
def test_bad_thresholds(artifacts, bad):
    model, config = artifacts
    config.write_text(bad, encoding="utf8")
    with pytest.raises((ValueError, KeyError)):
        Predictor.load(model, config)


def test_no_target_or_id(artifacts):
    model, config = artifacts
    for key in ("TARGET", "SK_ID_CURR"):
        estimator = joblib.load(model)
        estimator.steps[0][1].feature_names_in_[0] = key
        joblib.dump(estimator, model)
        with pytest.raises(ValueError):
            Predictor.load(model, config)


def test_r2_when_missing(artifacts, monkeypatch):
    path, _ = artifacts
    monkeypatch.setenv("MODEL_PATH", str(path.with_suffix(".missing")))
    for name in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME"):
        monkeypatch.setenv(name, "fake")
    client = MagicMock()
    body = BytesIO(path.read_bytes())
    client.get_object.return_value = {"Body": body}
    monkeypatch.setattr(main, "get_r2_client", lambda: client)
    assert main.load_predictor().source == "r2"
    client.get_object.assert_called_once_with(Bucket="fake", Key="models/best_model.joblib")
    assert body.closed
    client.close.assert_called_once()


@pytest.fixture
def api(monkeypatch):
    engine = MagicMock()
    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setattr(main.db, "get_engine", lambda: engine)
    monkeypatch.setattr(main, "get_r2_client", lambda: pytest.fail("Unexpected R2"))
    engine.connect.return_value.__enter__.return_value.scalar.return_value = {
        "APP_CREDIT_INCOME_RATIO": 3.0
    }
    with TestClient(main.app) as client:
        yield client, engine
    engine.dispose.assert_called_once()


def test_api_contract(api):
    client, engine = api
    assert client.get("/docs").status_code == 200
    assert client.get("/health").json() == {"status": "ok", "model_source": "demo"}
    conn = engine.begin.return_value.__enter__.return_value
    conn.scalar.return_value = {"APP_CREDIT_INCOME_RATIO": 3.0}
    r = client.post("/predict", json={"SK_ID_CURR": 42})
    assert r.status_code == 200 and r.json()["model_source"] == "demo"
    conn.execute.assert_called_once()


@pytest.mark.parametrize("payload", [{}, {"SK_ID_CURR": 0}, {"SK_ID_CURR": True},
                         {"SK_ID_CURR": 2**63}, {"SK_ID_CURR": "1"},
                         {"SK_ID_CURR": 1, "TARGET": 0}])
def test_early_rejection(api, payload):
    client, engine = api
    assert client.post("/predict", json=payload).status_code == 422
    engine.begin.assert_not_called()


def test_unknown_id(api):
    client, engine = api
    conn = engine.begin.return_value.__enter__.return_value
    conn.scalar.return_value = None
    assert client.post("/predict", json={"SK_ID_CURR": 1}).status_code == 404
    conn.execute.assert_not_called()


def test_failed_insert(api):
    client, engine = api
    txn = engine.begin.return_value
    conn = txn.__enter__.return_value
    conn.scalar.return_value = {"APP_CREDIT_INCOME_RATIO": 1}
    conn.execute.side_effect = SQLAlchemyError("private detail")
    r = client.post("/predict", json={"SK_ID_CURR": 1})
    assert r.status_code == 503 and "private detail" not in r.text
    assert txn.__exit__.call_args.args[0] is SQLAlchemyError


def test_readiness(api):
    client, engine = api
    conn = engine.connect.return_value.__enter__.return_value
    for missing in (None, {"other": 1}):
        conn.scalar.return_value = missing
        assert client.get("/health").status_code == 503
    main.app.state.predictor = None
    assert client.get("/health").status_code == 503
