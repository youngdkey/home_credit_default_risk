"""Kiểm thử tính năng mở rộng: độ nhạy công suất, giải thích SHAP, What-if và hồ sơ mới."""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api import main
from ml.src.predict import (
    Predictor,
    build_new_applicant_features,
    recompute_application_derived_features,
)

ROOT = Path(__file__).resolve().parents[1]


def test_recompute_derived_features_matches_gold_rules():
    base = {
        "AMT_INCOME_TOTAL": 100000.0,
        "AMT_CREDIT": 300000.0,
        "AMT_ANNUITY": 15000.0,
        "AMT_GOODS_PRICE": 300000.0,
        "CNT_FAM_MEMBERS": 2.0,
        "DAYS_BIRTH": -10000.0,
        "DAYS_EMPLOYED": -2000.0,
        "IS_APP_EMPLOYED_ANOMALY": 0,
        "EXT_SOURCE_1": 0.4,
        "EXT_SOURCE_2": None,
        "EXT_SOURCE_3": 0.8,
        "BUR_AMT_DEBT_SUM": 50000.0,
        "APP_CREDIT_INCOME_RATIO": 0.0,
        "APP_ANNUITY_INCOME_RATIO": 0.0,
        "APP_CREDIT_TERM": 0.0,
        "APP_GOODS_CREDIT_RATIO": 0.0,
        "APP_INCOME_PER_PERSON": 0.0,
        "APP_EMPLOYED_BIRTH_RATIO": 0.0,
        "APP_EXT_SOURCE_MEAN": 0.0,
        "APP_EXT_SOURCE_MIN": 0.0,
        "APP_EXT_SOURCE_MAX": 0.0,
        "GOLD_BUR_DEBT_INCOME_RATIO": 0.0,
        "ORGANIZATION_TYPE": "XNA",
        "HAS_BUREAU_HISTORY": 0,
    }
    updated = recompute_application_derived_features(
        base, {"AMT_CREDIT": 200000.0, "DAYS_EMPLOYED": 365243}
    )
    assert updated["ORGANIZATION_TYPE"] is None
    assert updated["DAYS_EMPLOYED"] is None
    assert updated["IS_APP_EMPLOYED_ANOMALY"] == 1
    assert updated["APP_EMPLOYED_BIRTH_RATIO"] is None
    assert updated["APP_CREDIT_INCOME_RATIO"] == pytest.approx(2.0)
    assert updated["APP_CREDIT_TERM"] == pytest.approx(15000.0 / 200000.0)
    assert updated["APP_EXT_SOURCE_MEAN"] == pytest.approx(0.6)
    assert updated["APP_EXT_SOURCE_MIN"] == pytest.approx(0.4)
    assert updated["APP_EXT_SOURCE_MAX"] == pytest.approx(0.8)
    assert updated["GOLD_BUR_DEBT_INCOME_RATIO"] == pytest.approx(0.5)
    assert updated["HAS_BUREAU_HISTORY"] == 1


def test_build_new_applicant_features_sets_cold_start_flags():
    cols = [
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "APP_CREDIT_INCOME_RATIO",
        "HAS_BUREAU_HISTORY",
        "FLAG_MOBIL",
        "FLAG_DOCUMENT_3",
    ]
    row = build_new_applicant_features(
        cols, {"AMT_INCOME_TOTAL": 120000.0, "AMT_CREDIT": 240000.0, "AMT_ANNUITY": 12000.0}
    )
    assert row["HAS_BUREAU_HISTORY"] == 0
    assert row["FLAG_MOBIL"] == 1
    assert row["FLAG_DOCUMENT_3"] == 0
    assert row["APP_CREDIT_INCOME_RATIO"] == pytest.approx(2.0)


@pytest.fixture
def demo_api(monkeypatch):
    engine = MagicMock()
    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setattr(main.db, "get_engine", lambda: engine)
    engine.connect.return_value.__enter__.return_value.scalar.return_value = {
        "APP_CREDIT_INCOME_RATIO": 4.0,
        "AMT_INCOME_TOTAL": 100000.0,
        "AMT_CREDIT": 400000.0,
    }
    with TestClient(main.app) as client:
        yield client, engine


def test_demo_ui_and_policy_sensitivity(demo_api):
    client, _ = demo_api
    ui = client.get("/")
    assert ui.status_code == 200 and "Home Credit · Hỗ trợ Quyết định Tín dụng" in ui.text
    assert 'id="ov-recall"' in ui.text and 'id="tab-assess"' in ui.text
    assert "Tập kiểm tra · 61.503 hồ sơ" in ui.text
    assert "Xem bản v1" not in ui.text
    assert client.get("/v2").status_code == 404

    pol = client.get("/policy/sensitivity")
    assert pol.status_code == 200
    body = pol.json()
    assert len(body["curve"]) >= 20
    assert "unconstrained_3tier" in body["baselines"]


def test_explain_whatif_and_manual_do_not_write_logs(demo_api):
    client, engine = demo_api
    conn = engine.connect.return_value.__enter__.return_value
    conn.scalar.return_value = {
        "APP_CREDIT_INCOME_RATIO": 6.0,
        "AMT_INCOME_TOTAL": 100000.0,
        "AMT_CREDIT": 600000.0,
        "AMT_ANNUITY": 30000.0,
    }

    exp = client.post("/predict/explain", json={"SK_ID_CURR": 100107, "max_manual_rate": 0.25})
    assert exp.status_code == 200
    assert exp.json()["t1"] == pytest.approx(0.075)
    assert exp.json()["t2"] == pytest.approx(0.20)

    wif = client.post(
        "/predict/what-if",
        json={
            "SK_ID_CURR": 100107,
            "overrides": {"AMT_CREDIT": 150000.0},
            "max_manual_rate": 0.25,
        },
    )
    assert wif.status_code == 200
    wdata = wif.json()
    assert wdata["after"]["probability"] < wdata["before"]["probability"]

    # Endpoint mô phỏng không được mở transaction ghi DB ở engine.begin().
    engine.begin.assert_not_called()


def test_manual_new_applicant_works_without_postgres(monkeypatch):
    monkeypatch.setenv("DEMO_MODE", "1")
    monkeypatch.setattr(main.db, "get_engine", lambda: (_ for _ in ()).throw(ValueError("No DB")))
    with TestClient(main.app) as client:
        assert client.get("/policy/sensitivity").json()["db_connected"] is False
        resp = client.post(
            "/predict/manual",
            json={
                "applicant": {
                    "AMT_INCOME_TOTAL": 180000.0,
                    "AMT_CREDIT": 360000.0,
                    "AMT_ANNUITY": 18000.0,
                }
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["SK_ID_CURR"] is None
        assert 0.0 <= data["probability"] <= 1.0


def test_real_model_explain_and_manual_if_present():
    model_path = ROOT / "models/best_model.joblib"
    thresholds_path = ROOT / "ml/configs/thresholds.json"
    if not model_path.is_file() or not thresholds_path.is_file():
        pytest.skip("Không có models/best_model.joblib cục bộ.")

    predictor = Predictor.load(model_path, thresholds_path)
    profile = build_new_applicant_features(
        list(predictor.model.feature_names_in_),
        {
            "NAME_CONTRACT_TYPE": "Cash loans",
            "CODE_GENDER": "F",
            "AMT_INCOME_TOTAL": 180000.0,
            "AMT_CREDIT": 450000.0,
            "AMT_ANNUITY": 25000.0,
            "AMT_GOODS_PRICE": 450000.0,
            "DAYS_BIRTH": -12000.0,
            "DAYS_EMPLOYED": -1500.0,
            "CNT_FAM_MEMBERS": 2.0,
            "EXT_SOURCE_1": 0.55,
            "EXT_SOURCE_2": 0.62,
            "EXT_SOURCE_3": 0.58,
            "NAME_INCOME_TYPE": "Working",
            "NAME_EDUCATION_TYPE": "Higher education",
        },
    )
    res = predictor.predict_detailed(profile, top_k=5)
    assert 0.0 < res["probability"] < 1.0
    assert res["probability"] == predictor.predict(profile)["probability"]
    assert set(res["member_probabilities"]) == {"xgboost", "lightgbm"}
    assert len(res["top_risk_up"]) > 0 or len(res["top_risk_down"]) > 0


@pytest.mark.parametrize(
    "bad_applicant",
    [
        # Kiểu boolean phải bị chặn thay vì ép về 1.0
        {"AMT_INCOME_TOTAL": True, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0, "FLAG_OWN_CAR": True},
        # Chuỗi sai kiểu thay vì số
        {"AMT_INCOME_TOTAL": "180000", "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0},
        # Ngoài phạm vi nghiệp vụ thực tế
        {"AMT_INCOME_TOTAL": 500.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0},
        {"AMT_INCOME_TOTAL": 50000000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0, "EXT_SOURCE_1": 1.5},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0, "DAYS_BIRTH": -27000},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0, "DAYS_EMPLOYED": 500},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0, "CNT_CHILDREN": 12, "CNT_FAM_MEMBERS": 14},
        # Danh mục không hợp lệ
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0, "NAME_INCOME_TYPE": "Alien"},
        # Mâu thuẫn logic liên trường: trả góp > khoản vay, < 3 kỳ, tài sản lệch khoản vay, nhân khẩu < con + 1, thâm niên > tuổi
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 100000.0, "AMT_ANNUITY": 150000.0},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 100000.0, "AMT_ANNUITY": 50000.0},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 500000.0, "AMT_ANNUITY": 25000.0, "AMT_GOODS_PRICE": 100000.0},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0, "CNT_CHILDREN": 3, "CNT_FAM_MEMBERS": 2},
        {"AMT_INCOME_TOTAL": 180000.0, "AMT_CREDIT": 200000.0, "AMT_ANNUITY": 15000.0, "DAYS_BIRTH": -7300, "DAYS_EMPLOYED": -2500},
    ],
)
def test_manual_rejects_invalid_types_and_ranges(demo_api, bad_applicant):
    client, _ = demo_api
    resp = client.post("/predict/manual", json={"applicant": bad_applicant})
    assert resp.status_code == 422


@pytest.mark.parametrize(
    "bad_overrides",
    [
        {"AMT_CREDIT": True},
        {"EXT_SOURCE_2": -0.1},
        {"EXT_SOURCE_3": 1.01},
        {"DAYS_EMPLOYED": 100},
        {"AMT_CREDIT": 50000.0, "AMT_ANNUITY": 60000.0},
        {"UNKNOWN_COL": 123},
    ],
)
def test_whatif_rejects_invalid_overrides(demo_api, bad_overrides):
    client, engine = demo_api
    resp = client.post("/predict/what-if", json={"SK_ID_CURR": 100751, "overrides": bad_overrides})
    assert resp.status_code == 422
    engine.connect.assert_not_called()


def test_explain_rejects_combined_whatif_contradiction(demo_api):
    client, engine = demo_api
    conn = engine.connect.return_value.__enter__.return_value
    conn.scalar.return_value = {
        "APP_CREDIT_INCOME_RATIO": 6.0,
        "AMT_INCOME_TOTAL": 100000.0,
        "AMT_CREDIT": 600000.0,
        "AMT_ANNUITY": 30000.0,
        "DAYS_BIRTH": -10000,
    }
    # Sửa khoản vay nhỏ hơn tiền trả góp gốc -> trả 422
    resp = client.post("/predict/what-if", json={"SK_ID_CURR": 100751, "overrides": {"AMT_CREDIT": 20000.0}})
    assert resp.status_code == 422


def test_parquet_lookup_cache_tracks_file_and_isolates_rows(monkeypatch, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "gold_test.parquet"
    monkeypatch.setattr(main, "_get_gold_test_path", lambda: path)
    with path.open("wb") as stream:
        pq.write_table(pa.table({"SK_ID_CURR": [7], "AMT_CREDIT": [123]}), stream)
    read = MagicMock(wraps=pq.read_table)
    monkeypatch.setattr(pq, "read_table", read)
    first = main._lookup_from_gold_parquet(7)
    assert first is not None
    assert first == {"AMT_CREDIT": 123}
    first["AMT_CREDIT"] = 0
    assert main._lookup_from_gold_parquet(7) == {"AMT_CREDIT": 123}
    assert read.call_count == 1
    assert main._lookup_from_gold_parquet(8) is None
    with path.open("wb") as stream:
        pq.write_table(pa.table({"SK_ID_CURR": [7, 8], "AMT_CREDIT": [321, 456]}), stream)
    assert main._lookup_from_gold_parquet(7) == {"AMT_CREDIT": 321}
    assert main._lookup_from_gold_parquet(8) == {"AMT_CREDIT": 456}
