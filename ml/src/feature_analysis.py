"""Bước B — Phân tích, đánh giá và trực quan hóa lựa chọn đặc trưng trên 80% Development.

- Chỉ thao tác trên 80% Development (X_dev, y_dev) từ split_data(..., full_gold='v2');
  khóa kín hoàn toàn 20% Hold-out và gold_test để tránh rò rỉ dữ liệu.
- Tính chẩn đoán đơn biến (tỷ lệ thiếu, độ tập trung giá trị, Information Value - IV),
  ma trận tương quan cụm trùng lặp, Permutation Importance, SHAP và đối chứng Ablation.
- Xuất bảng CSV vào data/exports/feature_selection/ và biểu đồ tiếng Việt vào docs/figures/.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.src.preprocess import (
    DERIVED_NUMERIC_COLS,
    HISTORY_FLAG_COLS,
    _HOUSING_PREFIXES,
    build_preprocessor,
    group_features,
    load_config,
    split_data,
)
from ml.src.train import _build_folds, build_estimator_params, fit_pipeline, run_fold, write_frame
from src.utils.storage import PROJECT_ROOT, download_from_r2


DEFAULT_TABLES_DIR = PROJECT_ROOT / "data" / "exports" / "feature_selection"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"


def configure_vietnamese_plot_style() -> None:
    """Thiết lập font hỗ trợ tiếng Việt và giao diện biểu đồ sạch cho báo cáo."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10


def classify_feature_group(col: str) -> str:
    """Gán nhóm nghiệp vụ tiếng Việt cho từng cột trong bảng Gold v2."""
    if col in HISTORY_FLAG_COLS:
        return "Cờ có lịch sử (Gold)"
    if col in DERIVED_NUMERIC_COLS:
        return "Chỉ số tài chính dẫn xuất (Gold)"
    if col.startswith("BUR_"):
        return "Lịch sử tín dụng Bureau (BUR)"
    if col.startswith("BB_"):
        return "Diễn biến tháng Bureau (BB)"
    if col.startswith("PREV_"):
        return "Lịch sử hồ sơ cũ (PREV)"
    if col.startswith("POS_"):
        return "Trả góp tiêu dùng (POS)"
    if col.startswith("CC_"):
        return "Thẻ tín dụng (CC)"
    if col.startswith("INS_"):
        return "Lịch sử kỳ trả góp (INS)"
    housing_cats = {"FONDKAPREMONT_MODE", "HOUSETYPE_MODE", "WALLSMATERIAL_MODE", "EMERGENCYSTATE_MODE", "TOTALAREA_MODE"}
    if col in housing_cats or col.startswith(_HOUSING_PREFIXES):
        return "Hồ sơ gốc: Tài sản & Tòa nhà"
    contact_flags = {"FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"}
    if col.startswith("FLAG_DOCUMENT_") or col in contact_flags:
        return "Hồ sơ gốc: Cờ giấy tờ & Liên hệ"
    return "Hồ sơ gốc: Nhân khẩu & Khoản vay"


def classify_iv_strength(iv: float) -> str:
    """Phân loại sức mạnh dự báo đơn biến theo chuẩn Information Value (IV)."""
    if iv < 0.02:
        return "Rất yếu (< 0,02)"
    if iv < 0.10:
        return "Yếu (0,02 - 0,10)"
    if iv < 0.30:
        return "Trung bình (0,10 - 0,30)"
    if iv < 0.50:
        return "Mạnh (0,30 - 0,50)"
    return "Rất mạnh (>= 0,50)"


def compute_iv_for_series(series: pd.Series, target: pd.Series, *, is_numeric: bool, n_bins: int = 10) -> float:
    """Tính Information Value (IV) có làm mượt Laplace và tách riêng nhóm giá trị thiếu."""
    y = target.to_numpy(dtype=int)
    if is_numeric and series.dropna().nunique() > 10:
        non_null = series.dropna()
        try:
            binned = pd.qcut(non_null, q=n_bins, duplicates="drop").astype(str)
        except ValueError:
            binned = non_null.astype(str)
        groups = pd.Series("__THIEU__", index=series.index, dtype="object")
        groups.loc[non_null.index] = binned
    else:
        groups = series.astype("object").where(series.notna(), "__THIEU__").astype(str)

    stats = pd.DataFrame({"bin": groups, "y": y}).groupby("bin", observed=True)["y"].agg(["count", "sum"])
    stats["good"] = stats["count"] - stats["sum"]
    stats["bad"] = stats["sum"]

    total_good = float(stats["good"].sum())
    total_bad = float(stats["bad"].sum())
    k = len(stats)
    if k <= 1 or total_good == 0 or total_bad == 0:
        return 0.0

    # Làm mượt +0.5 tránh chia 0 hoặc log(0) khi một bin chỉ có 1 nhãn.
    dist_good = (stats["good"] + 0.5) / (total_good + 0.5 * k)
    dist_bad = (stats["bad"] + 0.5) / (total_bad + 0.5 * k)
    woe = np.log(dist_bad / dist_good)
    return float(((dist_bad - dist_good) * woe).sum())


def compute_univariate_table(X_dev: pd.DataFrame, y_dev: pd.Series, config: dict) -> pd.DataFrame:
    """Tổng hợp chẩn đoán đơn biến cho toàn bộ 187 đặc trưng trên 80% Development."""
    groups = group_features(X_dev, config)
    kind_map = {}
    for col in groups["numerical"]:
        kind_map[col] = ("Định lượng", True)
    for col in groups["categorical"]:
        kind_map[col] = ("Phân loại", False)
    for col in groups["binary"]:
        kind_map[col] = ("Nhị phân (0/1)", False)

    n_rows = len(X_dev)
    rows = []
    for col in X_dev.columns:
        s = X_dev[col]
        kind_label, is_num = kind_map[col]
        na_mask = s.isna()
        na_count = int(na_mask.sum())
        miss_pct = 100.0 * na_count / n_rows

        non_null = s.dropna()
        nunique = int(non_null.nunique())
        if len(non_null) > 0:
            top_share = 100.0 * float(non_null.value_counts(dropna=True).iloc[0]) / n_rows
        else:
            top_share = 100.0

        def_miss = 100.0 * float(y_dev[na_mask].mean()) if na_count > 0 else np.nan
        def_present = 100.0 * float(y_dev[~na_mask].mean()) if na_count < n_rows else np.nan
        diff_pp = (def_miss - def_present) if (pd.notna(def_miss) and pd.notna(def_present)) else np.nan

        iv = compute_iv_for_series(s, y_dev, is_numeric=is_num)
        rows.append({
            "dac_trung": col,
            "nhom_nghiep_vu": classify_feature_group(col),
            "kieu_du_lieu": kind_label,
            "ty_le_thieu_pct": round(miss_pct, 2),
            "so_gia_tri_duy_nhat": nunique,
            "ty_le_gia_tri_pho_bien_pct": round(top_share, 2),
            "iv": round(iv, 5),
            "suc_manh_iv": classify_iv_strength(iv),
            "vo_no_khi_thieu_pct": round(def_miss, 2) if pd.notna(def_miss) else np.nan,
            "vo_no_khi_co_pct": round(def_present, 2) if pd.notna(def_present) else np.nan,
            "chenh_lech_thieu_co_pp": round(diff_pp, 2) if pd.notna(diff_pp) else np.nan,
        })

    return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)


def _tag_redundancy_reason(c1: str, c2: str) -> str:
    """Phân loại cặp tương quan cao phục vụ diễn giải nghiệp vụ."""
    for prefix in _HOUSING_PREFIXES:
        if c1.startswith(prefix + "_") and c2.startswith(prefix + "_"):
            return "Biến thể tòa nhà (_AVG/_MODE/_MEDI)"
    if "SOCIAL_CIRCLE" in c1 and "SOCIAL_CIRCLE" in c2:
        return "Cửa sổ vòng tròn xã hội (30 vs 60 ngày)"
    if {c1, c2} & {"AMT_CREDIT", "AMT_GOODS_PRICE", "AMT_ANNUITY"} == {c1, c2}:
        return "Khoản vay - Giá hàng - Kỳ trả"
    if classify_feature_group(c1) == classify_feature_group(c2):
        return "Cùng nhóm lịch sử / hồ sơ"
    return "Khác nhóm nghiệp vụ"


def compute_correlation_pairs(X_dev: pd.DataFrame, numeric_cols: list[str], threshold: float = 0.85) -> pd.DataFrame:
    """Tìm các cặp biến số có tương quan Pearson |r| >= ngưỡng trên 80% Development."""
    num_df = X_dev[numeric_cols].astype("float32")
    corr = num_df.corr()
    cols = corr.columns.tolist()
    mat = corr.to_numpy()
    upper_i, upper_j = np.triu_indices_from(mat, k=1)

    records = []
    for i, j in zip(upper_i, upper_j):
        val = float(mat[i, j])
        if np.isnan(val) or abs(val) < threshold:
            continue
        c1, c2 = cols[i], cols[j]
        records.append({
            "dac_trung_1": c1,
            "dac_trung_2": c2,
            "he_so_tuong_quan": round(val, 4),
            "tri_tuyet_doi": round(abs(val), 4),
            "nhom_1": classify_feature_group(c1),
            "nhom_2": classify_feature_group(c2),
            "loai_trung_lap": _tag_redundancy_reason(c1, c2),
        })

    if not records:
        return pd.DataFrame(columns=[
            "dac_trung_1", "dac_trung_2", "he_so_tuong_quan",
            "tri_tuyet_doi", "nhom_1", "nhom_2", "loai_trung_lap",
        ])
    return pd.DataFrame(records).sort_values("tri_tuyet_doi", ascending=False).reset_index(drop=True)


def _strip_transformer_prefix(name: str) -> str:
    return name.split("__", 1)[1] if "__" in name else name


def _stratified_sample(X: pd.DataFrame, y: pd.Series, n_rows: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    if len(X) <= n_rows:
        return X, y
    frac = n_rows / len(X)
    sampled_idx = (
        y.groupby(y, group_keys=False)
        .apply(lambda s: s.sample(n=max(1, int(round(len(s) * frac))), random_state=seed))
        .index
    )
    return X.loc[sampled_idx], y.loc[sampled_idx]


def compute_model_diagnostics(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    config: dict,
    *,
    model_name: str = "xgboost",
    n_perm_rows: int = 12000,
    n_shap_rows: int = 8000,
    n_repeats: int = 3,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, dict]:
    """Huấn luyện baseline trên Fold 1 của X_dev, tính Gain, Permutation Importance và SHAP."""
    seed = config["project"]["random_state"]
    splits = _build_folds(X_dev, y_dev, config)
    train_pos, valid_pos = splits[0]
    X_tr, y_tr = X_dev.iloc[train_pos], y_dev.iloc[train_pos]
    X_va, y_va = X_dev.iloc[valid_pos], y_dev.iloc[valid_pos]

    params = build_estimator_params(model_name, False, config, y_tr)
    t0 = perf_counter()
    with threadpool_limits(limits=2, user_api="blas"):
        pipeline = fit_pipeline(model_name, params, config, X_tr, y_tr)
    fit_sec = perf_counter() - t0

    full_prob = pipeline.predict_proba(X_va)[:, 1]
    fold1_auc = float(roc_auc_score(y_va, full_prob))
    fold1_ap = float(average_precision_score(y_va, full_prob))

    preprocessor, estimator = pipeline[0], pipeline[-1]
    raw_names = [_strip_transformer_prefix(n) for n in preprocessor.get_feature_names_out()]

    # Dùng X_va đã transform (1-1 với cột gốc khi keep_missing=True & ordinal) để permutation nhanh và chính xác.
    X_perm_raw, y_perm = _stratified_sample(X_va, y_va, n_perm_rows, seed)
    X_perm_enc = preprocessor.transform(X_perm_raw)
    assert X_perm_enc.shape[1] == X_dev.shape[1], "Yêu cầu ánh xạ 1-1 giữa cột mã hóa và cột gốc."

    with threadpool_limits(limits=2, user_api="blas"):
        perm = permutation_importance(
            estimator,
            X_perm_enc,
            y_perm.to_numpy(dtype=int),
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=seed,
            n_jobs=1,
        )

    X_shap_raw, _ = _stratified_sample(X_va, y_va, n_shap_rows, seed + 1)
    X_shap_enc = preprocessor.transform(X_shap_raw)
    explainer = shap.TreeExplainer(estimator)
    shap_vals = explainer.shap_values(X_shap_enc)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap_vals = np.asarray(shap_vals, dtype=float)

    gain_raw = np.asarray(estimator.feature_importances_, dtype=float)
    gain_pct = 100.0 * gain_raw / max(float(gain_raw.sum()), 1e-12)
    shap_abs_mean = np.mean(np.abs(shap_vals), axis=0)

    df_model = pd.DataFrame({
        "dac_trung": raw_names,
        "gain_pct": np.round(gain_pct, 4),
        "perm_auc_giam_tb": np.round(perm.importances_mean, 6),
        "perm_auc_giam_std": np.round(perm.importances_std, 6),
        "shap_abs_tb": np.round(shap_abs_mean, 5),
    })

    X_shap_df = pd.DataFrame(X_shap_enc, columns=raw_names, index=X_shap_raw.index)
    meta = {
        "model": model_name,
        "fold1_train_rows": len(X_tr),
        "fold1_valid_rows": len(X_va),
        "fold1_roc_auc": fold1_auc,
        "fold1_pr_auc": fold1_ap,
        "fit_seconds": fit_sec,
        "n_perm_rows": len(X_perm_raw),
        "n_shap_rows": len(X_shap_raw),
    }
    return df_model, shap_vals, X_shap_df, meta


def annotate_recommendations(df_diag: pd.DataFrame, corr_pairs: pd.DataFrame) -> pd.DataFrame:
    """Gắn nhãn đề xuất chọn/lọc có giải trình minh bạch cho từng đặc trưng."""
    redundant_housing = {
        f"{p}_{s}" for p in _HOUSING_PREFIXES for s in ("MODE", "MEDI")
    }
    redundant_social = {"OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE"}
    high_corr_cols = set(corr_pairs.loc[corr_pairs["tri_tuyet_doi"] >= 0.95, "dac_trung_2"])

    shap_q75 = float(df_diag["shap_abs_tb"].quantile(0.75))
    decisions = []
    reasons = []
    for row in df_diag.itertuples(index=False):
        col = row.dac_trung
        if col in redundant_housing:
            decisions.append("Ứng viên gộp/loại (Trùng biến thể)")
            reasons.append("Trùng cụm tòa nhà với hậu tố _AVG (tương quan rất cao)")
        elif col in redundant_social:
            decisions.append("Ứng viên gộp/loại (Trùng cửa sổ)")
            reasons.append("Gần như trùng hoàn toàn với cửa sổ 30 ngày (_30_CNT_SOCIAL_CIRCLE)")
        elif row.ty_le_gia_tri_pho_bien_pct >= 99.5 and row.perm_auc_giam_tb <= 0.00005 and row.shap_abs_tb < 0.005:
            decisions.append("Ứng viên loại (Gần hằng số)")
            reasons.append(f"Một giá trị chiếm {row.ty_le_gia_tri_pho_bien_pct:.2f}%, gần như không đóng góp")
        elif row.iv < 0.005 and row.perm_auc_giam_tb <= 0.0 and row.shap_abs_tb < 0.005:
            decisions.append("Ứng viên loại (Tín hiệu ~0)")
            reasons.append("IV < 0,005 và không cải thiện ROC-AUC khi hoán vị")
        elif row.iv >= 0.10 or row.perm_auc_giam_tb >= 0.0005 or row.shap_abs_tb >= shap_q75:
            decisions.append("Giữ (Cốt lõi)")
            reasons.append("Đóng góp rõ rệt ở IV, Permutation Importance hoặc SHAP")
        elif col in high_corr_cols:
            decisions.append("Cân nhắc cho tuyến tính (Tương quan >= 0,95)")
            reasons.append("Tương quan rất cao với biến khác; cây giữ được nhưng mô hình tuyến tính nên lọc")
        else:
            decisions.append("Giữ theo dõi (Bổ trợ)")
            reasons.append("Đóng góp mức nhỏ-vừa, cần kiểm chứng qua đường cong Ablation")

    out = df_diag.copy()
    out["de_xuat"] = decisions
    out["ly_do_chi_tiet"] = reasons
    return out


def run_ablation_fold1(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    df_diag: pd.DataFrame,
    config: dict,
    *,
    model_name: str = "xgboost",
) -> pd.DataFrame:
    """Chạy đối chứng Ablation trên Fold 1 của 80% Development để chứng minh hiệu quả cắt tỉa."""
    splits = _build_folds(X_dev, y_dev, config)
    train_pos, valid_pos = splits[0]
    X_tr_all, y_tr = X_dev.iloc[train_pos], y_dev.iloc[train_pos]
    X_va_all, y_va = X_dev.iloc[valid_pos], y_dev.iloc[valid_pos]
    params = build_estimator_params(model_name, False, config, y_tr)

    ranked = df_diag.sort_values(
        ["perm_auc_giam_tb", "shap_abs_tb", "iv"], ascending=False
    )["dac_trung"].tolist()

    drop_noise = set(
        df_diag.loc[df_diag["de_xuat"].isin(["Ứng viên loại (Gần hằng số)", "Ứng viên loại (Tín hiệu ~0)"]), "dac_trung"]
    )
    drop_dup = drop_noise | set(
        df_diag.loc[df_diag["de_xuat"].isin(["Ứng viên gộp/loại (Trùng biến thể)", "Ứng viên gộp/loại (Trùng cửa sổ)"]), "dac_trung"]
    )

    scenarios = [
        ("1. Toàn bộ Gold v2 (Gốc)", list(X_dev.columns)),
        ("2. Loại biến gần hằng & tín hiệu ~0", [c for c in X_dev.columns if c not in drop_noise]),
        ("3. Loại thêm cụm trùng (_MODE/_MEDI, _60)", [c for c in X_dev.columns if c not in drop_dup]),
        ("4. Chỉ giữ Top-100 (Permutation + SHAP)", ranked[:100]),
        ("5. Chỉ giữ Top-60 (Permutation + SHAP)", ranked[:60]),
        ("6. Chỉ giữ Top-30 (Permutation + SHAP)", ranked[:30]),
    ]

    rows = []
    for label, cols in scenarios:
        t0 = perf_counter()
        with threadpool_limits(limits=2, user_api="blas"):
            pipe = fit_pipeline(model_name, params, config, X_tr_all[cols], y_tr)
        fit_sec = perf_counter() - t0
        prob = pipe.predict_proba(X_va_all[cols])[:, 1]
        rows.append({
            "kich_ban": label,
            "so_dac_trung": len(cols),
            "roc_auc": round(float(roc_auc_score(y_va, prob)), 5),
            "pr_auc": round(float(average_precision_score(y_va, prob)), 5),
            "thoi_gian_fit_giay": round(fit_sec, 2),
        })
    return pd.DataFrame(rows)


def plot_group_summary(df_diag: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ 1: Số lượng đặc trưng và tỷ lệ có IV >= 0,02 theo từng nhóm nghiệp vụ."""
    configure_vietnamese_plot_style()
    grp = (
        df_diag.assign(co_tin_hieu=df_diag["iv"] >= 0.02)
        .groupby("nhom_nghiep_vu", as_index=False)
        .agg(
            so_bien=("dac_trung", "count"),
            iv_trung_binh=("iv", "mean"),
            iv_toi_da=("iv", "max"),
            ty_le_co_tin_hieu=("co_tin_hieu", lambda s: 100.0 * s.mean()),
        )
        .sort_values("iv_toi_da", ascending=True)
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)
    axes[0].barh(grp["nhom_nghiep_vu"], grp["so_bien"], color="#4C78A8")
    axes[0].set_title("Số lượng đặc trưng ứng viên theo nhóm nguồn")
    axes[0].set_xlabel("Số lượng đặc trưng")
    for idx, val in enumerate(grp["so_bien"]):
        axes[0].text(val + 0.5, idx, f"{int(val)}", va="center", fontsize=9)

    colors = ["#2A9D8F" if v >= 0.10 else "#E9C46A" if v >= 0.02 else "#E76F51" for v in grp["iv_toi_da"]]
    axes[1].barh(grp["nhom_nghiep_vu"], grp["iv_toi_da"], color=colors)
    axes[1].axvline(0.02, color="#666666", linestyle="--", linewidth=1, label="Ngưỡng yếu (IV = 0,02)")
    axes[1].axvline(0.10, color="#264653", linestyle=":", linewidth=1.2, label="Ngưỡng trung bình (IV = 0,10)")
    axes[1].set_title("Information Value (IV) tối đa trong từng nhóm")
    axes[1].set_xlabel("IV tối đa (trên 80% Development)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    for idx, (mx, avg) in enumerate(zip(grp["iv_toi_da"], grp["iv_trung_binh"])):
        axes[1].text(mx + 0.008, idx, f"Max {mx:.3f} (TB {avg:.3f})", va="center", fontsize=8.5)

    fig.suptitle("Phân bổ sức mạnh đơn biến (IV) của 187 đặc trưng Gold v2 theo nhóm nghiệp vụ", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_missing_vs_iv(df_diag: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ 2: Quan hệ giữa tỷ lệ thiếu (%) và sức mạnh đơn biến (IV)."""
    configure_vietnamese_plot_style()
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    palette = {
        "Giữ (Cốt lõi)": "#2A9D8F",
        "Giữ theo dõi (Bổ trợ)": "#4C78A8",
        "Cân nhắc cho tuyến tính (Tương quan >= 0,95)": "#E9C46A",
        "Ứng viên gộp/loại (Trùng biến thể)": "#F4A261",
        "Ứng viên gộp/loại (Trùng cửa sổ)": "#F4A261",
        "Ứng viên loại (Gần hằng số)": "#E76F51",
        "Ứng viên loại (Tín hiệu ~0)": "#C44536",
    }
    sns.scatterplot(
        data=df_diag,
        x="ty_le_thieu_pct",
        y="iv",
        hue="de_xuat",
        palette=palette,
        s=55,
        alpha=0.82,
        ax=ax,
    )
    ax.axhline(0.02, color="#666666", linestyle="--", linewidth=1)
    ax.axvline(50.0, color="#888888", linestyle=":", linewidth=1)
    ax.text(51.0, df_diag["iv"].max() * 0.94, "Vùng thiếu >= 50%\n(nhiều biến vẫn có IV cao)", fontsize=8.5, color="#555555")
    ax.text(1.0, 0.025, "Ngưỡng IV = 0,02", fontsize=8.5, color="#555555")

    top_labels = df_diag.nlargest(8, "iv")
    offsets = {
        "DAYS_EMPLOYED": (6, -10),
        "BUR_DAYS_CREDIT_MEAN": (6, 5),
        "APP_EXT_SOURCE_MAX": (6, -8),
        "APP_EXT_SOURCE_MIN": (6, 4),
    }
    for row in top_labels.itertuples(index=False):
        ax.annotate(
            row.dac_trung,
            (row.ty_le_thieu_pct, row.iv),
            xytext=offsets.get(row.dac_trung, (5, 4)),
            textcoords="offset points",
            fontsize=8,
            color="#222222",
        )

    ax.set_title("Tỷ lệ thiếu (%) và Information Value (IV) — Vì sao không nên xóa mù cột thiếu nhiều")
    ax.set_xlabel("Tỷ lệ giá trị thiếu trên 80% Development (%)")
    ax.set_ylabel("Information Value (IV)")
    ax.legend(title="Đề xuất phân nhóm", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_redundancy_heatmap(X_dev: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ 3: Heatmap tương quan minh họa các cụm biến trùng lặp điển hình."""
    configure_vietnamese_plot_style()
    sample_cols = [
        "AMT_CREDIT", "AMT_GOODS_PRICE", "AMT_ANNUITY",
        "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "APP_EXT_SOURCE_MEAN",
        "OBS_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE",
        "DEF_30_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
        "APARTMENTS_AVG", "APARTMENTS_MODE", "APARTMENTS_MEDI",
        "LIVINGAREA_AVG", "LIVINGAREA_MODE", "LIVINGAREA_MEDI",
        "BUR_LOAN_COUNT", "BUR_ACTIVE_COUNT", "BUR_AMT_DEBT_SUM",
    ]
    cols = [c for c in sample_cols if c in X_dev.columns]
    corr = X_dev[cols].astype("float32").corr()

    fig, ax = plt.subplots(figsize=(12.5, 10.2))
    sns.heatmap(
        corr,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Ma trận tương quan Pearson của các cụm đặc trưng nghi trùng lặp (80% Development)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_importance_comparison(df_diag: pd.DataFrame, out_path: Path, top_n: int = 20) -> Path:
    """Biểu đồ 4: So sánh Top đặc trưng theo Permutation Importance, Mean |SHAP| và IV."""
    configure_vietnamese_plot_style()
    top = df_diag.nlargest(top_n, "perm_auc_giam_tb").sort_values("perm_auc_giam_tb", ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(16, 7.5), sharey=True)
    axes[0].barh(top["dac_trung"], top["perm_auc_giam_tb"] * 1000.0, color="#264653")
    axes[0].set_title("Permutation Importance\n(Mức giảm ROC-AUC x 10^-3)")
    axes[0].set_xlabel("Mức giảm ROC-AUC (x 10^-3)")

    axes[1].barh(top["dac_trung"], top["shap_abs_tb"], color="#2A9D8F")
    axes[1].set_title("Tác động trung bình\nMean |SHAP|")
    axes[1].set_xlabel("Mean |SHAP| (log-odds)")

    axes[2].barh(top["dac_trung"], top["iv"], color="#E9C46A")
    axes[2].set_title("Sức mạnh đơn biến\nInformation Value (IV)")
    axes[2].set_xlabel("Information Value (IV)")

    fig.suptitle(f"Top {top_n} đặc trưng đóng góp cao nhất theo Permutation Importance (Fold 1 trên 80% Development)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_shap_summary_vi(shap_vals: np.ndarray, X_shap_df: pd.DataFrame, out_path: Path, max_display: int = 20) -> Path:
    """Biểu đồ 5: SHAP Beeswarm Plot chú thích tiếng Việt cho Top đặc trưng."""
    configure_vietnamese_plot_style()
    plt.figure(figsize=(11.5, 7.8))
    shap.summary_plot(shap_vals, X_shap_df, max_display=max_display, show=False)
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_xlabel("Giá trị SHAP (Tác động lên log-odds: dương = tăng rủi ro, âm = giảm rủi ro)")
    if len(fig.axes) > 1:
        cb_ax = fig.axes[-1]
        cb_ax.set_ylabel("Giá trị đặc trưng", fontsize=10)
        cb_ax.set_yticklabels(["Thấp", "Cao"])
    fig.suptitle(
        f"Phân bố tác động SHAP của Top {max_display} đặc trưng tới xác suất vỡ nợ (TARGET = 1)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    return out_path


def plot_ablation_curve(df_ablation: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ 6: Đối chứng Ablation (Số lượng đặc trưng vs ROC-AUC, PR-AUC và thời gian fit)."""
    configure_vietnamese_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.8))
    x = np.arange(len(df_ablation))
    labels = [f"{r.kich_ban}\n({r.so_dac_trung} cột)" for r in df_ablation.itertuples(index=False)]

    ax1 = axes[0]
    auc_vals = df_ablation["roc_auc"].to_numpy()
    auc_span = max(float(auc_vals.max() - auc_vals.min()), 0.002)
    ax1.plot(x, auc_vals, marker="o", linewidth=2.2, color="#264653", label="ROC-AUC")
    ax1.set_ylim(auc_vals.min() - 0.25 * auc_span, auc_vals.max() + 0.35 * auc_span)
    for xi, val in zip(x, auc_vals):
        ax1.text(xi, val + 0.06 * auc_span, f"{val:.4f}", ha="center", va="bottom", fontsize=8.5, color="#264653")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax1.set_title("Hiệu năng ROC-AUC theo mức độ rút gọn đặc trưng", pad=10)
    ax1.set_ylabel("ROC-AUC (Fold 1 trong 80% Development)")

    ax2 = axes[1]
    t_vals = df_ablation["thoi_gian_fit_giay"].to_numpy()
    pr_vals = df_ablation["pr_auc"].to_numpy()
    pr_span = max(float(pr_vals.max() - pr_vals.min()), 0.002)
    bars = ax2.bar(x, t_vals, color="#4C78A8", alpha=0.82, label="Thời gian fit (giây)")
    ax2.set_ylim(0, t_vals.max() * 1.22)
    ax2_twin = ax2.twinx()
    line = ax2_twin.plot(x, pr_vals, marker="s", linewidth=2.2, color="#E76F51", label="PR-AUC (AP)")
    ax2_twin.set_ylim(pr_vals.min() - 0.25 * pr_span, pr_vals.max() + 0.35 * pr_span)
    for xi, (t_val, pr_val) in enumerate(zip(t_vals, pr_vals)):
        ax2.text(xi, t_val + t_vals.max() * 0.025, f"{t_val:.1f}s", ha="center", va="bottom", fontsize=8, color="#2B4C7E")
        ax2_twin.text(xi, pr_val + 0.06 * pr_span, f"{pr_val:.4f}", ha="center", va="bottom", fontsize=8, color="#C44536")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax2.set_title("PR-AUC và Thời gian huấn luyện theo kịch bản lọc", pad=10)
    ax2.set_ylabel("Thời gian fit (giây)", color="#2B4C7E")
    ax2_twin.set_ylabel("PR-AUC / Average Precision", color="#C44536")
    ax2.legend([bars, line[0]], ["Thời gian fit (giây)", "PR-AUC (AP)"], loc="upper right", fontsize=8.5)

    fig.suptitle("Kiểm chứng Ablation trên Fold 1 (80% Development): So sánh Full Gold v2 vs. Tập rút gọn", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_full_analysis(
    *,
    tables_dir: Path = DEFAULT_TABLES_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
    model_name: str = "xgboost",
) -> dict:
    """Chạy toàn bộ quy trình Bước B trên 80% Development và lưu bảng + biểu đồ tiếng Việt."""
    config = load_config()
    path = PROJECT_ROOT / config["data"]["train_path"]
    if not path.is_file():
        download_from_r2(f"gold/{path.name}", path)

    X_dev, X_holdout, y_dev, y_holdout = split_data(pd.read_parquet(path), config, full_gold="v2")
    n_holdout = len(X_holdout)
    del X_holdout, y_holdout

    df_uni = compute_univariate_table(X_dev, y_dev, config)
    numeric_cols = group_features(X_dev, config)["numerical"]
    corr_pairs = compute_correlation_pairs(X_dev, numeric_cols, threshold=0.85)
    df_model, shap_vals, X_shap_df, meta = compute_model_diagnostics(
        X_dev, y_dev, config, model_name=model_name
    )

    df_diag = df_uni.merge(df_model, on="dac_trung", how="left")
    df_diag = annotate_recommendations(df_diag, corr_pairs)
    df_ablation = run_ablation_fold1(X_dev, y_dev, df_diag, config, model_name=model_name)

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    write_frame(df_diag, tables_dir / "bang_danh_gia_dac_trung.csv")
    write_frame(corr_pairs, tables_dir / "bang_cap_tuong_quan_cao.csv")
    write_frame(df_ablation, tables_dir / "bang_ablation_fold1.csv")

    summary_group = (
        df_diag.groupby("nhom_nghiep_vu", as_index=False)
        .agg(
            so_dac_trung=("dac_trung", "count"),
            thieu_tb_pct=("ty_le_thieu_pct", "mean"),
            iv_trung_binh=("iv", "mean"),
            iv_toi_da=("iv", "max"),
            shap_tb=("shap_abs_tb", "mean"),
            so_bien_cot_loi=("de_xuat", lambda s: int((s == "Giữ (Cốt lõi)").sum())),
        )
        .sort_values("iv_toi_da", ascending=False)
        .round(4)
    )
    write_frame(summary_group, tables_dir / "bang_tong_hop_theo_nhom.csv")

    chart_paths = {
        "group_summary": plot_group_summary(df_diag, figures_dir / "01_tong_quan_iv_theo_nhom.png"),
        "missing_vs_iv": plot_missing_vs_iv(df_diag, figures_dir / "02_ty_le_thieu_va_iv.png"),
        "redundancy_heatmap": plot_redundancy_heatmap(X_dev, figures_dir / "03_heatmap_tuong_quan_cum_trung.png"),
        "importance_comparison": plot_importance_comparison(df_diag, figures_dir / "04_so_sanh_top_permutation_shap_iv.png"),
        "shap_summary": plot_shap_summary_vi(shap_vals, X_shap_df, figures_dir / "05_shap_summary_top20.png"),
        "ablation_curve": plot_ablation_curve(df_ablation, figures_dir / "06_ablation_so_sanh_rut_gon.png"),
    }

    return {
        "dev_rows": len(X_dev),
        "holdout_rows_locked": n_holdout,
        "n_features": X_dev.shape[1],
        "meta": meta,
        "df_diag": df_diag,
        "corr_pairs": corr_pairs,
        "df_ablation": df_ablation,
        "summary_group": summary_group,
        "chart_paths": chart_paths,
    }


def build_feature_subsets(df_diag: pd.DataFrame) -> dict[str, list[str]]:
    """Tạo danh sách đặc trưng cho kịch bản Pruned-132 và Top-60 từ kết quả trên 80% Development."""
    drop_labels = {
        "Ứng viên loại (Gần hằng số)",
        "Ứng viên loại (Tín hiệu ~0)",
        "Ứng viên gộp/loại (Trùng biến thể)",
        "Ứng viên gộp/loại (Trùng cửa sổ)",
    }
    pruned_132 = df_diag.loc[~df_diag["de_xuat"].isin(drop_labels), "dac_trung"].tolist()
    top_60 = (
        df_diag.sort_values(["perm_auc_giam_tb", "shap_abs_tb", "iv"], ascending=False)["dac_trung"]
        .head(60)
        .tolist()
    )
    return {
        "2. Pruned-132 (Loại trùng & nhiễu)": pruned_132,
        "3. Top-60 (Permutation + SHAP)": top_60,
    }


def plot_5fold_cv_comparison(df_cv: pd.DataFrame, out_path: Path) -> Path:
    """Biểu đồ 7: Đối chứng 5-Fold Stratified CV giữa Full-187, Pruned-132 và Top-60."""
    configure_vietnamese_plot_style()
    model_labels = {
        "xgboost": "XGBoost",
        "lightgbm": "LightGBM",
        "logistic_regression": "Logistic Regression",
    }
    df_plot = df_cv.copy()
    df_plot["ten_mo_hinh"] = df_plot["mo_hinh"].map(model_labels).fillna(df_plot["mo_hinh"])

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.6))
    palette = {
        "1. Full Gold v2 (187 cột)": "#4C78A8",
        "2. Pruned-132 (Loại trùng & nhiễu)": "#E9C46A",
        "3. Top-60 (Permutation + SHAP)": "#2A9D8F",
    }
    metrics = [
        ("roc_auc_mean", "ROC-AUC trung bình (5-Fold CV)", "ROC-AUC"),
        ("pr_auc_mean", "PR-AUC trung bình (5-Fold CV)", "PR-AUC (AP)"),
        ("fit_seconds_sum", "Tổng thời gian huấn luyện 5 Folds (giây)", "Thời gian (giây)"),
    ]
    for ax, (col, title, ylabel) in zip(axes, metrics):
        sns.barplot(
            data=df_plot,
            x="ten_mo_hinh",
            y=col,
            hue="kich_ban",
            palette=palette,
            ax=ax,
        )
        ax.set_title(title, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        vals = df_plot[col].to_numpy()
        if col != "fit_seconds_sum":
            span = max(float(vals.max() - vals.min()), 0.01)
            ax.set_ylim(max(0.0, vals.min() - 0.35 * span), vals.max() + 0.25 * span)
        else:
            ax.set_ylim(0, vals.max() * 1.18)
        for container in ax.containers:
            fmt = "{:.1f}s" if col == "fit_seconds_sum" else "{:.4f}"
            ax.bar_label(container, fmt=fmt, fontsize=7.5, padding=2)
        ax.tick_params(axis="x", rotation=10)
        if ax is not axes[0]:
            ax.get_legend().remove()

    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].get_legend().remove()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.94), frameon=True, fontsize=9)
    fig.suptitle("Đối chứng 5-Fold Stratified CV trên 80% Development: Full-187 vs. Pruned-132 vs. Top-60", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_cv_feature_comparison(
    *,
    models: tuple[str, ...] = ("xgboost", "lightgbm", "logistic_regression"),
    tables_dir: Path = DEFAULT_TABLES_DIR,
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> pd.DataFrame:
    """Chạy đối chứng 5-Fold Stratified CV (unweighted) cho Pruned-132 và Top-60, đối chiếu với Full-187."""
    config = load_config()
    diag_path = tables_dir / "bang_danh_gia_dac_trung.csv"
    if not diag_path.is_file():
        raise FileNotFoundError(f"Chưa có {diag_path}. Hãy chạy phân tích Bước B trước.")
    df_diag = pd.read_csv(diag_path)
    subsets = build_feature_subsets(df_diag)

    summary_path = PROJECT_ROOT / config["output"]["cv_results_path"]
    full_summary_path = summary_path.with_name("cv_summary.csv")
    if not full_summary_path.is_file():
        raise FileNotFoundError(f"Chưa có {full_summary_path} để đối chiếu Full-187.")
    full_df = pd.read_csv(full_summary_path)
    full_df = full_df[(full_df["weighted"] == False) & (full_df["model"].isin(models))]

    rows = []
    full_auc_map = {}
    for r in full_df.itertuples(index=False):
        full_auc_map[r.model] = float(r.roc_auc_mean)
        rows.append({
            "kich_ban": "1. Full Gold v2 (187 cột)",
            "mo_hinh": r.model,
            "so_dac_trung": 187,
            "roc_auc_mean": round(float(r.roc_auc_mean), 5),
            "roc_auc_std": round(float(r.roc_auc_std), 5),
            "pr_auc_mean": round(float(r.average_precision_mean), 5),
            "pr_auc_std": round(float(r.average_precision_std), 5),
            "fit_seconds_sum": round(float(r.fit_seconds_sum), 2),
            "delta_roc_auc_vs_full": 0.0,
        })

    path = PROJECT_ROOT / config["data"]["train_path"]
    X_dev, X_holdout, y_dev, y_holdout = split_data(pd.read_parquet(path), config, full_gold="v2")
    del X_holdout, y_holdout
    splits = _build_folds(X_dev, y_dev, config)

    for label, keep_cols in subsets.items():
        cfg_sub = deepcopy(config)
        cfg_sub["preprocessing"]["feature_selection"] = {
            "enabled": True,
            "mode": "keep",
            "drop_columns": [],
            "keep_columns": keep_cols,
        }
        for model_name in models:
            fold_metrics = []
            for fold_idx, (tr_pos, va_pos) in enumerate(splits, 1):
                print(f"[{label}] {model_name} - Fold {fold_idx}/5 ...", flush=True)
                with threadpool_limits(limits=2, user_api="blas"):
                    m, _ = run_fold(
                        model_name,
                        False,
                        cfg_sub,
                        X_dev.iloc[tr_pos],
                        y_dev.iloc[tr_pos],
                        X_dev.iloc[va_pos],
                        y_dev.iloc[va_pos],
                    )
                fold_metrics.append(m)
            mdf = pd.DataFrame(fold_metrics)
            auc_mean = float(mdf["roc_auc"].mean())
            rows.append({
                "kich_ban": label,
                "mo_hinh": model_name,
                "so_dac_trung": len(keep_cols),
                "roc_auc_mean": round(auc_mean, 5),
                "roc_auc_std": round(float(mdf["roc_auc"].std(ddof=1)), 5),
                "pr_auc_mean": round(float(mdf["average_precision"].mean()), 5),
                "pr_auc_std": round(float(mdf["average_precision"].std(ddof=1)), 5),
                "fit_seconds_sum": round(float(mdf["fit_seconds"].sum()), 2),
                "delta_roc_auc_vs_full": round(auc_mean - full_auc_map[model_name], 5),
            })

    df_cv = pd.DataFrame(rows).sort_values(["mo_hinh", "so_dac_trung"], ascending=[True, False]).reset_index(drop=True)
    write_frame(df_cv, tables_dir / "bang_so_sanh_5fold_cv.csv")
    plot_5fold_cv_comparison(df_cv, figures_dir / "07_so_sanh_5fold_cv_rut_gon.png")
    return df_cv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("xgboost", "lightgbm"), default="xgboost")
    parser.add_argument("--compare-5fold", action="store_true", help="Chạy đối chứng 5-Fold CV cho Pruned-132 và Top-60")
    args = parser.parse_args()
    if args.compare_5fold:
        df_cv = run_cv_feature_comparison()
        print("\n--- Kết quả đối chứng 5-Fold CV ---")
        print(df_cv.to_string(index=False))
        return
    res = run_full_analysis(model_name=args.model)
    print(f"Development: {res['dev_rows']} | Hold-out đã khóa: {res['holdout_rows_locked']} | Số đặc trưng: {res['n_features']}")
    print("Meta Fold 1:", res["meta"])
    print("\n--- Tóm tắt đề xuất chọn/lọc ---")
    print(res["df_diag"]["de_xuat"].value_counts().to_string())
    print("\n--- Kết quả Ablation Fold 1 ---")
    print(res["df_ablation"].to_string(index=False))


if __name__ == "__main__":
    main()
