"""Kiểm thử ngoại tuyến cho ml/src/evaluate.py (tối ưu ngưỡng 3 tầng, độ nhạy 2B và Hold-out)."""
import json

import numpy as np
import pandas as pd
import pytest

from ml.src import evaluate as ev
from ml.src import train as tr
from ml.src.preprocess import load_config, split_data


@pytest.fixture
def synthetic_gold():
    rng = np.random.default_rng(123)
    n = 120
    target = np.array([1] * 24 + [0] * 96)
    rng.shuffle(target)
    return pd.DataFrame({
        "SK_ID_CURR": np.arange(2000, 2000 + n),
        "TARGET": target,
        "AMT_INCOME_TOTAL": 110000 + target * 25000 + rng.normal(0, 6000, n),
        "EXT_SOURCE_2": np.clip(0.68 - target * 0.28 + rng.normal(0, 0.08, n), 0.01, 0.99),
        "NAME_INCOME_TYPE": np.where(np.arange(n) % 5 == 0, None,
                                     np.where(target == 1, "Working", "Pensioner")),
        "FLAG_OWN_CAR": np.where(np.arange(n) % 4 == 0, None, (np.arange(n) % 2).astype(float)),
    })


def test_sorted_cost_index_matches_naive_boundary_mask():
    y = np.array([0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
    p = np.array([0.05, 0.07, 0.07, 0.15, 0.29, 0.30, 0.30, 0.60, 0.85, 0.00])
    costs = {"fn_default_loss": 10.0, "fp_opportunity_loss": 1.0, "manual_review_cost": 0.7}

    idx = ev._SortedCostIndex(y, p)
    for t1, t2 in ((0.07, 0.30), (0.05, 0.15), (0.30, 0.30), (0.00, 1.00)):
        fast = idx.evaluate_pair(t1, t2, costs)
        exact = ev.summarize_tier_policy(y, p, t1, t2, costs)
        assert fast["fn_low"] == exact["low_risk"]["defaults"]
        assert fast["tp_high"] == exact["high_risk"]["defaults"]
        assert fast["fp_high"] == exact["high_risk"]["non_defaults"]
        assert fast["total_cost"] == pytest.approx(exact["total_cost"])
        assert fast["manual_review_rate"] == pytest.approx(exact["medium_risk"]["rate"])


def test_classify_risk_tiers_and_validation():
    tiers = ev.classify_risk_tiers([0.01, 0.07, 0.299, 0.30, 0.90], t1=0.07, t2=0.30)
    assert list(tiers) == ["LOW_RISK", "MEDIUM_RISK", "MEDIUM_RISK", "HIGH_RISK", "HIGH_RISK"]
    with pytest.raises(ValueError, match="t2"):
        ev.classify_risk_tiers([0.1], t1=0.3, t2=0.2)


def test_optimize_three_tier_respects_gap_and_manual_cap():
    cfg = load_config()
    cfg["evaluation"]["risk_tiering"]["t1_grid"] = [0.05, 0.25, 0.05]
    cfg["evaluation"]["risk_tiering"]["t2_grid"] = [0.20, 0.50, 0.05]
    cfg["evaluation"]["risk_tiering"]["min_tier_gap"] = 0.10
    cfg["evaluation"]["risk_tiering"]["sensitivity_manual_review_caps"] = [0.01, 0.25]

    # Tạo 100 mẫu có nhiều xác suất nằm giữa [0.05, 0.35) để buộc unconstrained vượt 25%
    y = np.array([0] * 30 + [1] * 10 + [0] * 30 + [1] * 15 + [0] * 5 + [1] * 10)
    p = np.array(
        [0.02] * 30 + [0.12] * 20 + [0.22] * 20 + [0.28] * 15 + [0.55] * 15
    )

    unconstrained, grid_df = ev.optimize_three_tier_thresholds(y, p, cfg)
    assert unconstrained["tier_gap"] >= 0.10 - 1e-9
    assert unconstrained["medium_risk"]["rate"] > 0.25

    constrained, _ = ev.optimize_three_tier_thresholds(
        y, p, cfg, max_manual_review_rate=0.25, grid_df=grid_df
    )
    assert constrained["tier_gap"] >= 0.10 - 1e-9
    assert constrained["medium_risk"]["rate"] <= 0.25 + 1e-12
    assert constrained["total_cost"] >= unconstrained["total_cost"]

    with pytest.raises(ValueError, match="max_manual_review_rate"):
        ev.optimize_three_tier_thresholds(y, p, cfg, max_manual_review_rate=0.001, grid_df=grid_df)

    sens = ev.build_sensitivity_table(y, p, cfg, grid_df=grid_df)
    assert "optimal_2tier" in set(sens["scenario"])
    assert "optimal_3tier_unconstrained" in set(sens["scenario"])
    infeasible_row = sens[sens["scenario"] == "optimal_3tier_cap_1pct"].iloc[0]
    assert not bool(infeasible_row["feasible"])


def test_run_evaluation_end_to_end_no_leakage(tmp_path, monkeypatch, synthetic_gold):
    monkeypatch.setattr(ev, "PROJECT_ROOT", tmp_path)
    cfg = load_config()
    cfg["evaluation"]["risk_tiering"]["t1_grid"] = [0.05, 0.25, 0.05]
    cfg["evaluation"]["risk_tiering"]["t2_grid"] = [0.20, 0.60, 0.05]
    cfg["evaluation"]["risk_tiering"]["min_tier_gap"] = 0.05
    cfg["evaluation"]["risk_tiering"]["sensitivity_manual_review_caps"] = [0.20, 0.30]

    data_file = tmp_path / cfg["data"]["train_path"]
    data_file.parent.mkdir(parents=True, exist_ok=True)
    synthetic_gold.to_parquet(data_file, index=False)

    # Tạo gold_test & sample_submission giả lập (không có cột TARGET) để kiểm tra luồng Kaggle
    test_gold = synthetic_gold.drop(columns=["TARGET"]).iloc[:20].copy()
    test_gold["SK_ID_CURR"] = np.arange(9000, 9020)
    test_file = tmp_path / cfg["data"]["test_path"]
    test_gold.to_parquet(test_file, index=False)
    sample_sub_file = tmp_path / "data/raw/sample_submission.csv"
    sample_sub_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "SK_ID_CURR": test_gold["SK_ID_CURR"].iloc[::-1].to_numpy(),
        "TARGET": 0.5,
    }).to_csv(sample_sub_file, index=False)

    X_dev, X_hold, y_dev, y_hold = split_data(synthetic_gold, cfg)
    xgb_params = tr.build_estimator_params("xgboost", False, cfg, y_dev, {
        "n_estimators": 6, "max_depth": 2, "min_child_weight": 2, "n_jobs": 1,
    })
    lgb_params = tr.build_estimator_params("lightgbm", False, cfg, y_dev, {
        "n_estimators": 6, "min_child_samples": 5, "n_jobs": 1,
    })
    xgb_pipe = tr.fit_pipeline("xgboost", xgb_params, cfg, X_dev, y_dev)
    lgb_pipe = tr.fit_pipeline("lightgbm", lgb_params, cfg, X_dev, y_dev)
    ensemble = tr.build_soft_voting_ensemble([("xgboost", xgb_pipe), ("lightgbm", lgb_pipe)], [0.6, 0.4], y_dev)

    model_file = tmp_path / cfg["output"]["model_path"]
    tr.save_joblib(ensemble, model_file)

    oof_probs = ensemble.predict_proba(X_dev)[:, 1]
    oof_df = pd.DataFrame({
        "SK_ID_CURR": X_dev.index,
        "TARGET": y_dev.values,
        "fold": np.array([1 + (i % 5) for i in range(len(X_dev))]),
        "best_tuned": oof_probs,
    })
    tr.write_frame(oof_df, tmp_path / "data/exports/training/tuned_oof_predictions.parquet")
    tr.write_json(
        {
            "best_model": "ensemble_xgb_lgb",
            "cv_run_id": "test-run-id",
            "selected_source": "ensemble_blend",
            "ensemble_weights": {"xgboost": 0.6, "lightgbm": 0.4},
            "oof_roc_auc": 0.85,
            "oof_pr_auc": 0.50,
            "n_features": 4,
        },
        tmp_path / cfg["output"]["feature_names_path"],
    )

    metrics = ev.run_evaluation(cfg, max_manual_rate=None, generate_plots=True, upload=False, full_gold=None)

    thresholds_data = json.loads((tmp_path / cfg["output"]["thresholds_path"]).read_text(encoding="utf-8"))
    assert thresholds_data["policy_mode"] == "unconstrained_cost"
    assert thresholds_data["oof_summary"]["n_total"] == len(X_dev)
    assert thresholds_data["t2"] - thresholds_data["t1"] >= 0.05 - 1e-9
    assert set(thresholds_data["tiers"]) == {"LOW_RISK", "MEDIUM_RISK", "HIGH_RISK"}
    assert "binary_threshold" in thresholds_data
    assert 0.0 < thresholds_data["binary_threshold"]["t"] < 1.0

    metrics_data = json.loads((tmp_path / cfg["output"]["metrics_path"]).read_text(encoding="utf-8"))
    assert metrics_data["holdout_test"]["classification"]["n_samples"] == len(X_hold)
    assert metrics_data["holdout_test"]["binary_threshold"]["threshold"] == thresholds_data["binary_threshold"]["t"]
    assert metrics_data["holdout_test"]["selected_3tier"]["n_total"] == len(X_hold)
    assert set(metrics_data["holdout_test"]["member_classification"]) == {"xgboost", "lightgbm"}
    assert metrics["thresholds"] == {"t1": thresholds_data["t1"], "t2": thresholds_data["t2"]}

    prob_sub = pd.read_csv(tmp_path / cfg["output"]["kaggle_submission_path"])
    bin_sub = pd.read_csv(tmp_path / cfg["output"]["kaggle_submission_binary_path"])
    assert len(prob_sub) == 20 and len(bin_sub) == 20
    assert list(prob_sub["SK_ID_CURR"]) == list(range(9019, 8999, -1))
    assert prob_sub["TARGET"].between(0.0, 1.0).all()
    assert set(bin_sub["TARGET"]).issubset({0, 1})

    sens_df = pd.read_csv(tmp_path / cfg["output"]["threshold_sensitivity_path"])
    assert {"default_2tier_0.5", "optimal_2tier", "optimal_3tier_unconstrained"} <= set(sens_df["scenario"])
    assert (tmp_path / "data/exports/figures/09_roc_pr_holdout_test.png").is_file()
    assert (tmp_path / "data/exports/figures/10_toi_uu_nguong_3_tang_chi_phi.png").is_file()
    assert (tmp_path / "data/exports/figures/11_toi_uu_nguong_nhi_phan_kaggle.png").is_file()

    # Kiểm tra chế độ ràng buộc công suất --max-manual-rate
    ev.run_evaluation(cfg, max_manual_rate=0.20, generate_plots=False, generate_submission=False, upload=False, full_gold=None)
    capped = json.loads((tmp_path / cfg["output"]["thresholds_path"]).read_text(encoding="utf-8"))
    assert capped["policy_mode"] == "capacity_constrained"
    assert capped["oof_summary"]["medium_risk"]["rate"] <= 0.20 + 1e-12


def test_optimize_binary_threshold_matches_exact_f1():
    cfg = load_config()
    cfg["evaluation"]["binary_threshold"] = {"metric": "f1", "t_grid": [0.1, 0.9, 0.1]}
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.05, 0.15, 0.25, 0.65, 0.32, 0.35, 0.72, 0.88])
    selected, grid_df, refs = ev.optimize_binary_threshold(y, p, cfg)
    assert selected["threshold"] == pytest.approx(0.3)
    assert selected["f1"] == pytest.approx(8.0 / 9.0)
    assert refs["best_f1"]["t"] == pytest.approx(0.3)
    assert not grid_df.empty
