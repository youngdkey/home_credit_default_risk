"""Kiểm thử ngoại tuyến cho ml/src/train.py (CV, checkpoint, Optuna tuning và lưu model)."""
from copy import deepcopy
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.src import train as tr
from ml.src.preprocess import load_config, split_data


@pytest.fixture
def synthetic_gold():
    rng = np.random.default_rng(42)
    n = 80
    target = np.array([1] * 16 + [0] * 64)
    rng.shuffle(target)
    return pd.DataFrame({
        "SK_ID_CURR": np.arange(1000, 1000 + n),
        "TARGET": target,
        "AMT_INCOME_TOTAL": 120000 + target * 20000 + rng.normal(0, 5000, n),
        "EXT_SOURCE_2": np.clip(0.65 - target * 0.25 + rng.normal(0, 0.08, n), 0.01, 0.99),
        "NAME_INCOME_TYPE": np.where(np.arange(n) % 5 == 0, None,
                                     np.where(target == 1, "Working", "Pensioner")),
        "FLAG_OWN_CAR": np.where(np.arange(n) % 4 == 0, None, (np.arange(n) % 2).astype(float)),
    })


def test_checkpoint_dir_ignores_eval_and_tuning_changes(tmp_path):
    cfg1 = load_config()
    cfg2 = deepcopy(cfg1)
    cfg2["evaluation"]["risk_tiering"]["costs"]["manual_review_cost"] = 0.6
    cfg2["tuning"]["n_trials"] = 10
    cfg2["output"]["model_path"] = "models/other.joblib"

    dummy_data = tmp_path / "gold.parquet"
    dummy_data.write_bytes(b"gold")
    report = tmp_path / "cv_results.csv"

    assert tr.checkpoint_dir(report, dummy_data, cfg1, False) == tr.checkpoint_dir(
        report, dummy_data, cfg2, False
    )

    cfg3 = deepcopy(cfg1)
    cfg3["models"]["xgboost"]["params"]["max_depth"] = 5
    assert tr.checkpoint_dir(report, dummy_data, cfg1, False) != tr.checkpoint_dir(
        report, dummy_data, cfg3, False
    )

    cfg4 = deepcopy(cfg1)
    cfg4["preprocessing"]["feature_selection"]["enabled"] = True
    cfg4["preprocessing"]["feature_selection"]["drop_columns"] = ["FLAG_MOBIL"]
    assert tr.checkpoint_dir(report, dummy_data, cfg1, False) != tr.checkpoint_dir(
        report, dummy_data, cfg4, False
    )


def test_fit_pipeline_lightgbm_passes_ordinal_categorical(synthetic_gold):
    cfg = load_config()
    X_dev, X_hold, y_dev, _ = split_data(synthetic_gold, cfg)
    params = tr.build_estimator_params("lightgbm", False, cfg, y_dev, {
        "n_estimators": 10, "min_child_samples": 5, "n_jobs": 1,
    })
    pipe = tr.fit_pipeline("lightgbm", params, cfg, X_dev, y_dev)
    probs = pipe.predict_proba(X_hold.assign(NAME_INCOME_TYPE="Unseen"))[:, 1]
    assert probs.shape == (len(X_hold),) and np.all((probs >= 0) & (probs <= 1))


@pytest.mark.parametrize("old_id", [None, "full-187"])
def test_tune_rejects_legacy_or_different_cv_summary(tmp_path, monkeypatch, old_id):
    monkeypatch.setattr(tr, "PROJECT_ROOT", tmp_path)
    summary = pd.DataFrame([{"model": "xgboost", "weighted": False, "roc_auc_mean": 0.99}])
    if old_id:
        summary["cv_run_id"] = old_id
    with pytest.raises(ValueError, match="cv_summary"):
        tr.tune_and_train_best(None, None, summary, load_config(), tmp_path / "gold.parquet")


@pytest.mark.parametrize("trial_score, source", [(0.7, "baseline"), (0.8, "baseline"), (0.9, "tuned")])
def test_selected_pipeline_and_oof_follow_current_feature_baseline(
    tmp_path, monkeypatch, synthetic_gold, trial_score, source,
):
    monkeypatch.setattr(tr, "PROJECT_ROOT", tmp_path)
    cfg = load_config()
    cfg["models"]["xgboost"]["params"]["n_estimators"] = 2
    cfg["tuning"]["search_space"]["xgboost"] = {"n_estimators": [3]}
    cfg["preprocessing"]["feature_selection"]["drop_columns"] = ["FLAG_OWN_CAR"]
    X, _, y, _ = split_data(synthetic_gold, cfg)
    calls = []

    def controlled_fold(name, weighted, config, X_train, y_train, X_valid, y_valid, override_params=None):
        assert not X_train.index.intersection(X_valid.index).size
        assert config["preprocessing"]["feature_selection"]["drop_columns"] == ["FLAG_OWN_CAR"]
        calls.append(tuple(X_valid.index))
        score, prob = (trial_score, 0.55) if override_params else (0.8, 0.45)
        return {"roc_auc": score}, np.full(len(y_valid), prob)

    monkeypatch.setattr(tr, "run_fold", controlled_fold)
    model_path = tr.tune_and_train_best(
        X, y, None, cfg, tmp_path / "gold.parquet", candidate="xgboost", n_trials=1
    )
    assert calls[:5] == calls[5:]
    info = json.loads((tmp_path / cfg["output"]["feature_names_path"]).read_text())
    assert info["baseline_cv_score"] == pytest.approx(0.8)
    assert info["selected_source"] == source
    assert info["n_features"] == 3
    loaded = joblib.load(model_path)
    assert loaded[-1].n_estimators == (3 if source == "tuned" else 2)
    oof = pd.read_parquet(tmp_path / "data/exports/training/tuned_oof_predictions.parquet").set_index("SK_ID_CURR")
    pd.testing.assert_series_equal(oof.loc[y.index, "TARGET"], y)
    assert (oof["best_tuned"] == (0.55 if source == "tuned" else 0.45)).all()


def test_cv_and_tuning_end_to_end(tmp_path, monkeypatch, synthetic_gold):
    monkeypatch.setattr(tr, "PROJECT_ROOT", tmp_path)
    cfg = load_config()
    cfg["cross_validation"]["n_splits"] = 3
    cfg["class_imbalance"]["compare_unweighted"] = False
    for name in ("logistic_regression", "random_forest", "lightgbm"):
        cfg["models"][name]["enabled"] = False
    cfg["models"]["xgboost"]["params"].update({"n_estimators": 8, "max_depth": 3, "min_child_weight": 2, "n_jobs": 1})
    cfg["tuning"]["search_space"]["xgboost"] = {
        "n_estimators": [6, 10],
        "max_depth": [2, 3],
    }

    data_file = tmp_path / cfg["data"]["train_path"]
    data_file.parent.mkdir(parents=True, exist_ok=True)
    synthetic_gold.to_parquet(data_file, index=False)

    X_dev, X_hold, y_dev, _ = split_data(synthetic_gold, cfg)
    summary = tr.run_cv_baseline(X_dev, y_dev, cfg, data_file, pilot=False)
    assert len(summary) == 1
    assert (tmp_path / cfg["output"]["cv_results_path"]).is_file()
    assert (tmp_path / cfg["output"]["oof_predictions_path"]).is_file()

    model_path = tr.tune_and_train_best(
        X_dev, y_dev, summary, cfg, data_file, pilot=False, n_trials=2, upload=False
    )
    assert model_path == tmp_path / cfg["output"]["model_path"]
    assert model_path.is_file()

    feat_info = json.loads((tmp_path / cfg["output"]["feature_names_path"]).read_text(encoding="utf-8"))
    assert feat_info["best_model"] == "xgboost"
    assert feat_info["n_features"] == 4
    assert len(feat_info["feature_importances"]) == 4

    tuned_oof = pd.read_parquet(tmp_path / "data/exports/training/tuned_oof_predictions.parquet")
    assert len(tuned_oof) == len(X_dev) and np.isfinite(tuned_oof["best_tuned"]).all()

    loaded = joblib.load(model_path)
    hold_probs = loaded.predict_proba(X_hold)[:, 1]
    assert hold_probs.shape == (len(X_hold),) and np.all((hold_probs >= 0) & (hold_probs <= 1))


def test_build_soft_voting_ensemble_and_importances(tmp_path, synthetic_gold):
    cfg = load_config()
    X_dev, X_hold, y_dev, _ = split_data(synthetic_gold, cfg)
    xgb_params = tr.build_estimator_params("xgboost", False, cfg, y_dev, {
        "n_estimators": 6, "max_depth": 2, "min_child_weight": 2, "n_jobs": 1,
    })
    lgb_params = tr.build_estimator_params("lightgbm", False, cfg, y_dev, {
        "n_estimators": 6, "min_child_samples": 5, "n_jobs": 1,
    })
    xgb_pipe = tr.fit_pipeline("xgboost", xgb_params, cfg, X_dev, y_dev)
    lgb_pipe = tr.fit_pipeline("lightgbm", lgb_params, cfg, X_dev, y_dev)

    ensemble = tr.build_soft_voting_ensemble([("xgboost", xgb_pipe), ("lightgbm", lgb_pipe)], [0.6, 0.4], y_dev)
    expected = 0.6 * xgb_pipe.predict_proba(X_hold)[:, 1] + 0.4 * lgb_pipe.predict_proba(X_hold)[:, 1]
    np.testing.assert_allclose(ensemble.predict_proba(X_hold)[:, 1], expected, atol=1e-7)

    model_file = tmp_path / "ensemble.joblib"
    tr.save_joblib(ensemble, model_file)
    reloaded = joblib.load(model_file)
    np.testing.assert_allclose(reloaded.predict_proba(X_hold)[:, 1], expected, atol=1e-7)

    names, ranked = tr.extract_feature_importances(reloaded)
    assert len(names) == 4 and len(ranked) == 4
    assert sum(item["importance"] for item in ranked) == pytest.approx(1.0)


def test_run_ensemble_end_to_end_and_fallback(tmp_path, monkeypatch, synthetic_gold):
    monkeypatch.setattr(tr, "PROJECT_ROOT", tmp_path)
    cfg = load_config()
    cfg["cross_validation"]["n_splits"] = 3
    cfg["class_imbalance"]["compare_unweighted"] = False
    cfg["models"]["logistic_regression"]["enabled"] = False
    cfg["models"]["random_forest"]["enabled"] = False
    cfg["models"]["xgboost"]["params"].update({"n_estimators": 6, "max_depth": 2, "min_child_weight": 2, "n_jobs": 1})
    cfg["models"]["lightgbm"]["params"].update({"n_estimators": 6, "min_child_samples": 5, "n_jobs": 1})
    cfg["tuning"]["search_space"]["xgboost"] = {"n_estimators": [6, 8]}
    cfg["tuning"]["search_space"]["lightgbm"] = {"n_estimators": [6, 8]}
    cfg["ensemble"]["weight_step"] = 0.25

    data_file = tmp_path / cfg["data"]["train_path"]
    data_file.parent.mkdir(parents=True, exist_ok=True)
    synthetic_gold.to_parquet(data_file, index=False)

    X_dev, X_hold, y_dev, _ = split_data(synthetic_gold, cfg)
    model_path = tr.run_ensemble(X_dev, y_dev, cfg, data_file, pilot=False, n_trials=2, upload=False)
    assert model_path == tmp_path / cfg["output"]["model_path"]
    assert (tmp_path / "data/exports/training/ensemble_summary.csv").is_file()
    assert (tmp_path / "data/exports/training/blend_weight_sweep.csv").is_file()
    assert (tmp_path / "data/exports/training/ensemble_oof_predictions.parquet").is_file()

    sweep = pd.read_csv(tmp_path / "data/exports/training/blend_weight_sweep.csv")
    assert set(sweep["weight_xgboost"]) == {0.0, 0.25, 0.5, 0.75, 1.0}
    ens_summary = pd.read_csv(tmp_path / "data/exports/training/ensemble_summary.csv")
    for col in ("average_precision_mean", "precision_mean", "recall_mean", "f1_mean",
                "tn_sum", "fp_sum", "fn_sum", "tp_sum", "elapsed_seconds_5fold", "tuning_total_seconds"):
        assert col in ens_summary.columns
    loaded = joblib.load(model_path)
    probs = loaded.predict_proba(X_hold)[:, 1]
    assert probs.shape == (len(X_hold),) and np.all((probs >= 0) & (probs <= 1))

    # Kiểm nghiệm khi 2 mô hình bổ trợ nhau -> chọn trọng số pha trộn và đóng gói VotingClassifier
    from sklearn.ensemble import VotingClassifier
    pos_idx = np.where(y_dev.values == 1)[0]
    neg_idx = np.where(y_dev.values == 0)[0]
    p_xgb = np.where(y_dev.values == 1, 0.85, 0.15)
    p_lgb = np.where(y_dev.values == 1, 0.85, 0.15)
    p_xgb[pos_idx[0]] = 0.05   # XGBoost bỏ sót ca dương đầu tiên
    p_lgb[pos_idx[1]] = 0.05   # LightGBM bỏ sót ca dương thứ hai
    p_xgb[neg_idx[0]] = 0.90   # XGBoost báo nhầm ca âm đầu tiên
    p_lgb[neg_idx[1]] = 0.90   # LightGBM báo nhầm ca âm thứ hai
    folds = np.array([1 + (i % 3) for i in range(len(X_dev))])
    comp_xgb = pd.DataFrame({"SK_ID_CURR": X_dev.index, "TARGET": y_dev.values, "fold": folds, "best_tuned": p_xgb})
    comp_lgb = pd.DataFrame({"SK_ID_CURR": X_dev.index, "TARGET": y_dev.values, "fold": folds, "best_tuned": p_lgb})
    comp_blend = tr.optimize_blend_weights(
        [{"model": "xgboost", "oof_df": comp_xgb}, {"model": "lightgbm", "oof_df": comp_lgb}],
        cfg,
        step=0.25,
    )
    assert 0.0 < comp_blend["weights"]["xgboost"] < 1.0
    from sklearn.metrics import roc_auc_score
    assert comp_blend["oof_roc_auc"] > max(roc_auc_score(y_dev, p_xgb), roc_auc_score(y_dev, p_lgb))

    # Khi monkeypatch tune_candidate trả về cặp bổ trợ, run_ensemble phải lưu VotingClassifier
    def fake_tune_candidate(X_d, y_d, name, weighted, c, dp, splits, **kw):
        df = comp_xgb if name == "xgboost" else comp_lgb
        m, s, r, p = tr._score_oof_by_fold(df, "TARGET", "best_tuned", "roc_auc")
        return {
            "model": name, "weighted": weighted, "baseline_cv_score": m - 0.01,
            "baseline_cv_std": s, "baseline_oof_roc_auc": r - 0.01, "baseline_oof_pr_auc": p - 0.01,
            "selected_source": "tuned", "selected_cv_score": m, "selected_cv_std": s,
            "oof_roc_auc": r, "oof_pr_auc": p, "tuned_cv_score": m,
            "best_params": {"n_estimators": 6}, "oof_df": df, "tuning_df": pd.DataFrame([{"score_mean": m}]),
        }

    monkeypatch.setattr(tr, "tune_candidate", fake_tune_candidate)
    ens_path = tr.run_ensemble(X_dev, y_dev, cfg, data_file, pilot=False, n_trials=1, upload=False)
    ens_loaded = joblib.load(ens_path)
    assert isinstance(ens_loaded, VotingClassifier)
    ens_info = json.loads((tmp_path / cfg["output"]["feature_names_path"]).read_text(encoding="utf-8"))
    assert ens_info["best_model"] == "ensemble_xgb_lgb"
    assert ens_info["selected_source"] == "ensemble_blend"

    # Fallback: khi thành viên thứ 2 không mang lại thông tin (hằng số 0.5), ưu tiên mô hình đơn w=1.0
    oof_xgb = pd.DataFrame({
        "SK_ID_CURR": X_dev.index,
        "TARGET": y_dev.values,
        "fold": folds,
        "best_tuned": np.where(y_dev.values == 1, 0.9, 0.1),
    })
    oof_lgb = pd.DataFrame({
        "SK_ID_CURR": X_dev.index,
        "TARGET": y_dev.values,
        "fold": folds,
        "best_tuned": np.full(len(X_dev), 0.5),
    })
    blend = tr.optimize_blend_weights(
        [{"model": "xgboost", "oof_df": oof_xgb}, {"model": "lightgbm", "oof_df": oof_lgb}],
        cfg,
        step=0.25,
    )
    assert blend["weights"]["xgboost"] == 1.0
    assert blend["weights"]["lightgbm"] == 0.0

