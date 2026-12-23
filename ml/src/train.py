"""Task 19 — So sánh baseline 5-Fold CV, tuning Optuna và lưu best_model.joblib.

- Chia Gold theo hồ sơ (80% Development / 20% Hold-out Test) và khóa kín Hold-out.
- Chạy 5-Fold Stratified CV cho các mô hình bật trong config với 2 chế độ trọng số.
- Dùng Optuna (GridSampler) tinh chỉnh mô hình tốt nhất trên cùng 5-Fold CV.
- Fit pipeline cuối trên toàn bộ 80% Development, lưu best_model.joblib, feature_names.json
  và tùy chọn đồng bộ lên Cloudflare R2 (--upload).
"""
# ==============================================================================
# HƯỚNG DẪN CHẠY NHANH (PowerShell, chạy từ thư mục gốc repo):
#   1. Chạy thử nhanh (1 fold trên 2.500 mẫu + 2 trial tuning, không ghi đè model):
#        .\.venv\Scripts\python.exe ml/src/train.py --pilot --n-trials 2
#   2. Chạy đầy đủ cả Baseline CV + Tuning + Lưu best_model.joblib:
#        .\.venv\Scripts\python.exe ml/src/train.py
#   3. Chỉ chạy phần Baseline 5-Fold CV (xuất cv_summary.csv & oof_predictions):
#        .\.venv\Scripts\python.exe ml/src/train.py --stage cv
#   4. Chỉ chạy Tuning từ cv_summary.csv có sẵn + lưu model (+ đồng bộ R2 nếu --upload):
#        .\.venv\Scripts\python.exe ml/src/train.py --stage tune
#        .\.venv\Scripts\python.exe ml/src/train.py --stage tune --n-trials 10 --upload
#   5. Lưu ý: Có checkpoint tự resume ở data/exports/.cv_checkpoints và .tune_checkpoints.
# ==============================================================================
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.src.preprocess import build_preprocessor, load_config, split_data
from src.utils.storage import PROJECT_ROOT, download_from_r2, upload_to_r2


ESTIMATORS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "lightgbm": LGBMClassifier,
    "xgboost": XGBClassifier,
}


def build_estimator_params(name, weighted, config, y_train, override_params=None):
    """Tổng hợp siêu tham số, random_state và trọng số lớp tính riêng trên training fold."""
    params = config["models"][name]["params"].copy()
    if override_params:
        params.update(override_params)
    params["random_state"] = config["project"]["random_state"]
    if weighted:
        if name in ("lightgbm", "xgboost"):
            pos = int((y_train == 1).sum())
            neg = int((y_train == 0).sum())
            if pos == 0:
                raise ValueError("Training fold không có mẫu dương tính để tính scale_pos_weight.")
            params["scale_pos_weight"] = neg / pos
        else:
            params["class_weight"] = "balanced"
    return params


def fit_pipeline(name, params, config, X_train, y_train):
    """Dựng và fit Pipeline (tiền xử lý + mô hình), giữ đúng chỉ số cột phân loại cho LightGBM."""
    preprocessor = build_preprocessor(X_train, config, name)
    estimator = ESTIMATORS[name](**params)
    pipeline = make_pipeline(preprocessor, estimator)
    fit_kwargs = {}
    if name == "lightgbm" and config["models"][name].get("categorical_encoder") == "ordinal":
        offset = 0
        cat_indices = []
        for block_name, _, cols in preprocessor.transformers:
            if block_name == "categorical":
                cat_indices = list(range(offset, offset + len(cols)))
                break
            offset += len(cols)
        if cat_indices:
            fit_kwargs["lgbmclassifier__categorical_feature"] = cat_indices
    pipeline.fit(X_train, y_train, **fit_kwargs)
    return pipeline


def run_fold(name, weighted, config, X_train, y_train, X_valid, y_valid, override_params=None):
    """Huấn luyện và chấm điểm 1 fold CV, trả về metrics và xác suất dự đoán lớp 1."""
    params = build_estimator_params(name, weighted, config, y_train, override_params=override_params)
    started = perf_counter()
    pipeline = fit_pipeline(name, params, config, X_train, y_train)
    fitted = perf_counter()
    probability = pipeline.predict_proba(X_valid)[:, 1]
    predicted = perf_counter()

    threshold = config["evaluation"]["default_threshold"]
    labels = probability >= threshold
    tn, fp, fn, tp = confusion_matrix(y_valid, labels, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_valid, labels, average="binary", zero_division=0
    )
    metrics = {
        "model": name, "weighted": weighted, "threshold": threshold,
        "train_rows": len(y_train), "valid_rows": len(y_valid),
        "roc_auc": roc_auc_score(y_valid, probability),
        "average_precision": average_precision_score(y_valid, probability),
        "precision": precision, "recall": recall, "f1": f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fit_seconds": fitted - started, "predict_seconds": predicted - fitted,
    }
    return metrics, probability


def write_frame(frame, path):
    """Ghi CSV hoặc Parquet qua tệp tạm để tránh hỏng tệp nếu gián đoạn."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".csv":
        frame.to_csv(temp, index=False)
    else:
        frame.to_parquet(temp, index=False)
    temp.replace(path)


def write_json(payload, path):
    """Ghi JSON UTF-8 qua tệp tạm."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def save_joblib(obj, path):
    """Lưu model artifact qua tệp tạm."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(obj, temp)
    temp.replace(path)


def _cv_cache_scope(config):
    """Chỉ băm các nhóm config ảnh hưởng tới CV baseline (tránh mất cache khi sửa evaluation/tuning)."""
    return {
        "random_state": config["project"]["random_state"],
        "data": config["data"],
        "split": config["split"],
        "cross_validation": config["cross_validation"],
        "preprocessing": config["preprocessing"],
        "class_imbalance": config["class_imbalance"],
        "models": config["models"],
        "default_threshold": config["evaluation"]["default_threshold"],
    }


def checkpoint_dir(report, path, config, pilot, *, extra_scope=None, folder_name=".cv_checkpoints"):
    """Tạo thư mục checkpoint gắn với SHA-256 của dữ liệu, cấu hình liên quan và mã nguồn."""
    payload = [_cv_cache_scope(config), pilot]
    if extra_scope is not None:
        payload.append(extra_scope)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode())
    for source in (path, Path(__file__), Path(__file__).with_name("preprocess.py")):
        if source.is_file():
            with source.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    folder = report.parent / folder_name / digest.hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _build_folds(X_dev, y_dev, config):
    cv = config["cross_validation"]
    seed = config["project"]["random_state"]
    splitter = StratifiedKFold(n_splits=cv["n_splits"], shuffle=cv["shuffle"], random_state=seed)
    return list(splitter.split(X_dev, y_dev))


def run_cv_baseline(X_dev, y_dev, config, data_path, *, pilot=False):
    """Chạy 5-Fold Stratified CV cho các model được bật và xuất bảng tổng hợp + OOF."""
    seed = config["project"]["random_state"]
    splits = _build_folds(X_dev, y_dev, config)
    modes = [False, True] if config["class_imbalance"]["compare_unweighted"] else [True]
    report = PROJECT_ROOT / config["output"]["cv_results_path"]
    folder = checkpoint_dir(report, data_path, config, pilot)
    rows = []
    key = config["data"]["id_column"]
    oof = y_dev.to_frame().copy()
    oof["fold"] = 0

    for fold, (train_pos, valid_pos) in enumerate(splits, 1):
        X_train, X_valid = X_dev.iloc[train_pos], X_dev.iloc[valid_pos]
        y_train, y_valid = y_dev.iloc[train_pos], y_dev.iloc[valid_pos]
        oof.loc[y_valid.index, "fold"] = fold
        for name, settings in config["models"].items():
            if not settings["enabled"]:
                continue
            for weighted in modes:
                mode = "weighted" if weighted else "unweighted"
                column = f"{name}_{mode}"
                scores = folder / f"{fold}_{column}.csv"
                predictions = scores.with_suffix(".parquet")
                if not scores.exists():
                    print(f"Fit fold {fold}: {column}", flush=True)
                    with threadpool_limits(limits=2, user_api="blas"):
                        metrics, probability = run_fold(
                            name, weighted, config, X_train, y_train, X_valid, y_valid
                        )
                    write_frame(pd.DataFrame({key: y_valid.index, column: probability}), predictions)
                    write_frame(pd.DataFrame([{"fold": fold, "seed": seed, **metrics}]), scores)
                saved = pd.read_parquet(predictions).set_index(key)
                if not saved.index.equals(y_valid.index):
                    raise ValueError(f"Checkpoint sai thứ tự hồ sơ: {predictions}")
                oof.loc[y_valid.index, column] = saved[column]
                rows.append(pd.read_csv(scores))
        if pilot:
            break

    results = pd.concat(rows, ignore_index=True)
    if pilot:
        write_frame(results, report.with_name("pilot_fold1_metrics.csv"))
        print(results.to_string(index=False))

    metrics_cols = ["roc_auc", "average_precision", "precision", "recall", "f1"]
    timing_cols = ["fit_seconds", "predict_seconds"]
    aggregation = {m: ["mean", "std"] for m in metrics_cols}
    aggregation.update({m: ["sum", "mean", "std"] for m in timing_cols})
    aggregation.update({m: ["sum"] for m in ["tn", "fp", "fn", "tp"]})
    summary = results.groupby(["model", "weighted"]).agg(aggregation)
    summary.columns = ["_".join(pair) for pair in summary.columns]
    primary = config["evaluation"]["primary_metric"]
    summary = summary.sort_values(
        [f"{primary}_mean", "average_precision_mean"], ascending=False
    ).reset_index()
    summary["cv_run_id"] = folder.name

    if not pilot:
        if (oof["fold"] == 0).any() or not np.isfinite(oof.to_numpy()).all():
            raise ValueError("Thiếu dự đoán OOF.")
        if config["cross_validation"]["save_oof_predictions"]:
            write_frame(oof.reset_index(), PROJECT_ROOT / config["output"]["oof_predictions_path"])
        write_frame(results, report)
        write_frame(summary, report.with_name("cv_summary.csv"))
        print(summary.to_string(index=False, float_format="{:.4f}".format))
    return summary


def select_best_baseline(summary, config):
    """Chọn cặp (model, weighted) tốt nhất theo primary_metric từ cv_summary."""
    primary = config["evaluation"]["primary_metric"]
    sort_cols = [f"{primary}_mean"]
    if "average_precision_mean" in summary.columns and primary != "average_precision":
        sort_cols.append("average_precision_mean")
    ranked = summary.sort_values(sort_cols, ascending=False).reset_index(drop=True)
    top = ranked.iloc[0]
    return str(top["model"]), bool(top["weighted"]), float(top[f"{primary}_mean"])


def extract_feature_importances(pipeline):
    """Trích xuất tên đặc trưng đầu ra và độ quan trọng từ bước mô hình cuối cùng."""
    preprocessor, estimator = pipeline[0], pipeline[-1]
    names = preprocessor.get_feature_names_out().tolist()
    if hasattr(estimator, "feature_importances_"):
        raw = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw = np.abs(np.asarray(estimator.coef_, dtype=float)).ravel()
    else:
        raw = np.zeros(len(names), dtype=float)
    ranked = [
        {"feature": feat, "importance": float(score)}
        for feat, score in sorted(zip(names, raw), key=lambda item: item[1], reverse=True)
    ]
    return names, ranked


def reference_baseline(X_dev, y_dev, config, name, weighted, splits):
    """Đo baseline cùng cột, fold và trọng số với trial, lưu OOF để so sánh."""
    scores = []
    rows = []
    for fold, (tr, va) in enumerate(splits, 1):
        with threadpool_limits(limits=2, user_api="blas"):
            metrics, probabilities = run_fold(
                name, weighted, config, X_dev.iloc[tr], y_dev.iloc[tr], X_dev.iloc[va], y_dev.iloc[va]
            )
        scores.append(metrics[config["evaluation"]["primary_metric"]])
        frame = y_dev.iloc[va].to_frame().assign(fold=fold, best_tuned=probabilities)
        rows.append(frame.reset_index())
    return float(np.mean(scores)), pd.concat(rows, ignore_index=True)


def tune_and_train_best(X_dev, y_dev, summary, config, data_path, *, pilot=False, n_trials=None,
                        upload=False, candidate=None, weighted=False):
    """Tuning Optuna (GridSampler) cho mô hình tốt nhất, fit trên 80% Development và lưu artifact."""
    tuning = config["tuning"]
    if not tuning.get("enabled", True):
        print("Tuning bị tắt trong config; dùng nguyên tham số baseline cho best_model.")
    report = PROJECT_ROOT / config["output"]["cv_results_path"]
    cv_run_id = checkpoint_dir(report, data_path, config, pilot).name
    if candidate is None:
        if "cv_run_id" not in summary or set(summary["cv_run_id"]) != {cv_run_id}:
            raise ValueError("cv_summary khác phiên bản dữ liệu/cấu hình. Chạy --stage cv hoặc chỉ định --candidate.")
        best_name, best_weighted, _ = select_best_baseline(summary, config)
    else:
        best_name, best_weighted = candidate, weighted
    primary = config["evaluation"]["primary_metric"]

    seed = config["project"]["random_state"]
    key = config["data"]["id_column"]
    splits = _build_folds(X_dev, y_dev, config)
    if pilot:
        splits = splits[:1]
    baseline_score, baseline_oof = reference_baseline(
        X_dev, y_dev, config, best_name, best_weighted, splits
    )
    print(f"Baseline hiện tại: {best_name}, weighted={best_weighted}, {primary}={baseline_score:.6f}")

    search_space = tuning["search_space"][best_name]
    grid_size = math.prod(len(v) for v in search_space.values())
    requested = n_trials if n_trials is not None else (2 if pilot else tuning["n_trials"])
    trials_count = min(int(requested), grid_size)

    tune_folder = checkpoint_dir(
        report,
        data_path,
        config,
        pilot,
        extra_scope={"best_name": best_name, "best_weighted": best_weighted, "tuning": tuning},
        folder_name=".tune_checkpoints",
    )

    trial_records = []
    if tuning.get("enabled", True):
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        sampler = optuna.samplers.GridSampler(search_space, seed=seed)
        study = optuna.create_study(direction=tuning["direction"], sampler=sampler)

        def objective(trial):
            params = {k: trial.suggest_categorical(k, v) for k, v in search_space.items()}
            param_key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
            meta_file = tune_folder / f"trial_{param_key}.json"
            oof_file = tune_folder / f"trial_{param_key}.parquet"

            if meta_file.exists() and oof_file.exists():
                cached = json.loads(meta_file.read_text(encoding="utf-8"))
                trial_records.append(cached)
                return cached["score_mean"]

            fold_scores = []
            oof_df = y_dev.to_frame().copy()
            oof_df["fold"] = 0
            oof_df["best_tuned"] = np.nan
            t0 = perf_counter()
            for fold, (train_pos, valid_pos) in enumerate(splits, 1):
                X_train, X_valid = X_dev.iloc[train_pos], X_dev.iloc[valid_pos]
                y_train, y_valid = y_dev.iloc[train_pos], y_dev.iloc[valid_pos]
                oof_df.loc[y_valid.index, "fold"] = fold
                with threadpool_limits(limits=2, user_api="blas"):
                    m, prob = run_fold(
                        best_name, best_weighted, config, X_train, y_train, X_valid, y_valid,
                        override_params=params,
                    )
                oof_df.loc[y_valid.index, "best_tuned"] = prob
                fold_scores.append(m[primary])

            valid_mask = oof_df["fold"] > 0
            oof_roc = float(roc_auc_score(oof_df.loc[valid_mask, y_dev.name], oof_df.loc[valid_mask, "best_tuned"]))
            oof_pr = float(average_precision_score(
                oof_df.loc[valid_mask, y_dev.name], oof_df.loc[valid_mask, "best_tuned"]
            ))
            record = {
                "trial_key": param_key,
                "model": best_name,
                "weighted": best_weighted,
                "score_mean": float(np.mean(fold_scores)),
                "score_std": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
                "oof_roc_auc": oof_roc,
                "oof_average_precision": oof_pr,
                "elapsed_seconds": perf_counter() - t0,
                "params": params,
            }
            write_frame(oof_df.loc[valid_mask].reset_index(), oof_file)
            write_json(record, meta_file)
            trial_records.append(record)
            print(
                f"[Tune {len(trial_records)}/{trials_count}] {primary}={record['score_mean']:.4f} "
                f"| params={params}",
                flush=True,
            )
            return record["score_mean"]

        study.optimize(objective, n_trials=trials_count)
        tuning_df = pd.DataFrame([
            {**{k: v for k, v in r.items() if k != "params"}, "params_json": json.dumps(r["params"], sort_keys=True)}
            for r in trial_records
        ]).sort_values("score_mean", ascending=False).reset_index(drop=True)
        best_record = max(trial_records, key=lambda r: r["score_mean"])
    else:
        tuning_df = pd.DataFrame([{
            "model": best_name, "weighted": best_weighted,
            "score_mean": baseline_score, "params_json": "{}",
        }])

    best_params, best_cv_score, best_oof = {}, baseline_score, baseline_oof
    source = "baseline"
    if trial_records and best_record["score_mean"] > baseline_score:
        source = "tuned"
        best_params = best_record["params"]
        best_cv_score = best_record["score_mean"]
        best_oof = pd.read_parquet(tune_folder / f"trial_{best_record['trial_key']}.parquet")

    if pilot:
        write_frame(tuning_df, report.with_name("pilot_tuning_results.csv"))
        print("Pilot tuning hoàn tất (không ghi đè models/best_model.joblib).")
        return None

    write_frame(tuning_df, report.with_name("tuning_results.csv"))
    if (best_oof["fold"] == 0).any() or not np.isfinite(best_oof["best_tuned"]).all():
        raise ValueError("Thiếu dự đoán OOF sau tuning.")
    write_frame(best_oof, report.with_name("tuned_oof_predictions.parquet"))

    final_params = build_estimator_params(best_name, best_weighted, config, y_dev, override_params=best_params)
    with threadpool_limits(limits=2, user_api="blas"):
        best_pipeline = fit_pipeline(best_name, final_params, config, X_dev, y_dev)

    model_path = PROJECT_ROOT / config["output"]["model_path"]
    save_joblib(best_pipeline, model_path)

    feature_names, ranked_importances = extract_feature_importances(best_pipeline)
    feature_payload = {
        "best_model": best_name,
        "weighted": best_weighted,
        "primary_metric": primary,
        "baseline_cv_score": baseline_score,
        "cv_run_id": cv_run_id,
        "selected_source": source,
        "selected_cv_score": best_cv_score,
        "tuned_cv_score": best_record["score_mean"] if trial_records else None,
        "best_params": best_params,
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "feature_importances": ranked_importances,
    }
    write_json(feature_payload, PROJECT_ROOT / config["output"]["feature_names_path"])
    print(f"[OK] Đã lưu {model_path.relative_to(PROJECT_ROOT)} ({len(feature_names)} features)")

    if upload:
        upload_to_r2(model_path, f"models/{model_path.name}")
    return model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Chạy thử nhanh 1 fold trên 2.500 hồ sơ")
    parser.add_argument(
        "--stage", choices=("all", "cv", "tune"), default="all",
        help="cv: chỉ chạy 5-Fold CV baseline; tune: đọc cv_summary.csv để tuning & lưu model; all: chạy cả hai",
    )
    parser.add_argument("--n-trials", type=int, default=None, help="Ghi đè số Optuna trials")
    parser.add_argument("--candidate", choices=ESTIMATORS, help="Ứng viên đã chốt cho --stage tune")
    parser.add_argument("--weighted", action="store_true", help="Bật trọng số cho --candidate")
    parser.add_argument("--upload", action="store_true", help="Đẩy models/best_model.joblib lên Cloudflare R2")
    args = parser.parse_args()
    if args.candidate and args.stage != "tune" or args.weighted and not args.candidate:
        parser.error("--candidate cần --stage tune; --weighted cần --candidate")

    config = load_config()
    path = PROJECT_ROOT / config["data"]["train_path"]
    if not path.is_file():
        download_from_r2(f"gold/{path.name}", path)
    X_dev, X_holdout, y_dev, y_holdout = split_data(
        pd.read_parquet(path), config, full_gold="v2"
    )
    seed = config["project"]["random_state"]
    print(f"Development: {len(X_dev)} | Hold-out: {len(X_holdout)}")
    del X_holdout, y_holdout
    if args.pilot:
        X_dev = X_dev.sample(n=2500, random_state=seed)
        y_dev = y_dev.loc[X_dev.index]

    report = PROJECT_ROOT / config["output"]["cv_results_path"]
    summary_path = report.with_name("cv_summary.csv")

    if args.stage in ("all", "cv"):
        summary = run_cv_baseline(X_dev, y_dev, config, path, pilot=args.pilot)
    elif args.candidate:
        summary = None
    else:
        if not summary_path.is_file():
            raise FileNotFoundError(f"Chưa có {summary_path}. Hãy chạy --stage cv trước.")
        summary = pd.read_csv(summary_path)

    if args.stage in ("all", "tune"):
        tune_and_train_best(
            X_dev, y_dev, summary, config, path,
            pilot=args.pilot, n_trials=args.n_trials, upload=args.upload,
            candidate=args.candidate, weighted=args.weighted,
        )


if __name__ == "__main__":
    main()
