"""
- Bước 1 (Kaggle nhị phân 0/1): Quét lưới chọn 1 ngưỡng đơn tối ưu t* trên xác suất OOF
  (tối đa hóa F1-score, đối chứng với Youden's J và ngưỡng mặc định 0.5), đánh giá Hold-out
  và xuất tệp nộp Kaggle từ gold_test.parquet (kaggle_submission.csv xác suất cho ROC-AUC
  và kaggle_submission_binary.csv nhãn 0/1 theo ngưỡng t*).
- Bước 2 (Nghiệp vụ 3 tầng): Quét lưới cặp ngưỡng (T1, T2) trên xác suất OOF theo ma trận chi phí
  và hỗ trợ ràng buộc công suất thẩm định thủ công (MANUAL_REVIEW) + bảng phân tích độ nhạy.
- Lưu t* và (T1, T2) vào ml/configs/thresholds.json để predict.py và FastAPI dùng trực tiếp.
- Chấm điểm 1 lần duy nhất trên 20% Hold-out Test (61.503 hồ sơ) bằng models/best_model.joblib,
  xuất data/exports/evaluation_metrics.json, threshold_sensitivity.csv và các biểu đồ vào docs/figures/.
"""
# ==============================================================================
# HƯỚNG DẪN CHẠY NHANH (PowerShell, chạy từ thư mục gốc repo):
#   1. Chạy đầy đủ (ngưỡng đơn t* + xuất file submit Kaggle + 3 tầng T1/T2 + Hold-out + vẽ hình):
#        .\.venv\Scripts\python.exe ml/src/evaluate.py
#   2. Chạy kèm ràng buộc công suất thẩm định thủ công (ví dụ tối đa 25% hồ sơ vào MANUAL_REVIEW):
#        .\.venv\Scripts\python.exe ml/src/evaluate.py --max-manual-rate 0.25
#   3. Bỏ qua vẽ biểu đồ, bỏ qua xuất file Kaggle hoặc đẩy báo cáo lên Cloudflare R2:
#        .\.venv\Scripts\python.exe ml/src/evaluate.py --no-plots
#        .\.venv\Scripts\python.exe ml/src/evaluate.py --skip-submission
#        .\.venv\Scripts\python.exe ml/src/evaluate.py --upload
# ==============================================================================
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.src.preprocess import load_config, split_data
from ml.src.train import write_frame, write_json
from src.utils.storage import PROJECT_ROOT, download_from_r2, upload_to_r2

TIER_NAMES = ("LOW_RISK", "MEDIUM_RISK", "HIGH_RISK")
TIER_ACTIONS = {
    "LOW_RISK": "AUTO_APPROVE",
    "MEDIUM_RISK": "MANUAL_REVIEW",
    "HIGH_RISK": "AUTO_REJECT",
}


def build_threshold_grid(start, stop, step):
    """Sinh dãy ngưỡng làm tròn sạch sai số dấu phẩy động."""
    if step <= 0 or stop < start:
        raise ValueError(f"Lưới ngưỡng không hợp lệ: [{start}, {stop}, {step}]")
    n_steps = int(np.floor((stop - start) / step + 1e-9)) + 1
    values = [round(float(start + i * step), 6) for i in range(n_steps)]
    return [v for v in values if v <= stop + 1e-9]


def _extract_costs(config):
    costs = config["evaluation"]["risk_tiering"]["costs"]
    return {
        "fn_default_loss": float(costs["fn_default_loss"]),
        "fp_opportunity_loss": float(costs["fp_opportunity_loss"]),
        "manual_review_cost": float(costs["manual_review_cost"]),
    }


def classify_risk_tiers(probabilities, t1, t2):
    """Phân loại xác suất vỡ nợ thành 3 tầng rủi ro theo cặp ngưỡng (T1, T2)."""
    probs = np.asarray(probabilities, dtype=float)
    if t2 < t1:
        raise ValueError(f"Ngưỡng t2 ({t2}) không được nhỏ hơn t1 ({t1}).")
    return np.where(probs < t1, "LOW_RISK", np.where(probs >= t2, "HIGH_RISK", "MEDIUM_RISK"))


def summarize_tier_policy(y_true, y_prob, t1, t2, costs):
    """Tính phân bổ hồ sơ, tỷ lệ vỡ nợ thực tế và tổng chi phí kỳ vọng cho cặp (T1, T2)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0:
        raise ValueError("Tập đánh giá rỗng.")
    if t2 < t1:
        raise ValueError(f"Ngưỡng t2 ({t2}) không được nhỏ hơn t1 ({t1}).")

    low_mask = p < t1
    high_mask = p >= t2
    med_mask = (~low_mask) & (~high_mask)

    n_total = int(len(y))
    n_pos = int(y.sum())

    n_low = int(low_mask.sum())
    fn_low = int(y[low_mask].sum())
    tn_low = n_low - fn_low

    n_med = int(med_mask.sum())
    pos_med = int(y[med_mask].sum())
    neg_med = n_med - pos_med

    n_high = int(high_mask.sum())
    tp_high = int(y[high_mask].sum())
    fp_high = n_high - tp_high

    fn_cost = float(costs["fn_default_loss"]) * fn_low
    manual_cost = float(costs["manual_review_cost"]) * n_med
    fp_cost = float(costs["fp_opportunity_loss"]) * fp_high
    total_cost = fn_cost + manual_cost + fp_cost

    return {
        "t1": round(float(t1), 6),
        "t2": round(float(t2), 6),
        "tier_gap": round(float(t2 - t1), 6),
        "n_total": n_total,
        "n_positive": n_pos,
        "overall_default_rate": float(n_pos / n_total),
        "low_risk": {
            "action": TIER_ACTIONS["LOW_RISK"],
            "count": n_low,
            "rate": float(n_low / n_total),
            "defaults": fn_low,
            "non_defaults": tn_low,
            "default_rate": float(fn_low / n_low) if n_low else 0.0,
            "auto_approve_accuracy": float(tn_low / n_low) if n_low else 0.0,
        },
        "medium_risk": {
            "action": TIER_ACTIONS["MEDIUM_RISK"],
            "count": n_med,
            "rate": float(n_med / n_total),
            "defaults": pos_med,
            "non_defaults": neg_med,
            "default_rate": float(pos_med / n_med) if n_med else 0.0,
        },
        "high_risk": {
            "action": TIER_ACTIONS["HIGH_RISK"],
            "count": n_high,
            "rate": float(n_high / n_total),
            "defaults": tp_high,
            "non_defaults": fp_high,
            "default_rate": float(tp_high / n_high) if n_high else 0.0,
        },
        "fn_cost": float(fn_cost),
        "manual_cost": float(manual_cost),
        "fp_cost": float(fp_cost),
        "total_cost": float(total_cost),
        "avg_cost_per_app": float(total_cost / n_total),
        "default_capture_med_high": float((pos_med + tp_high) / n_pos) if n_pos else 0.0,
        "default_capture_high_only": float(tp_high / n_pos) if n_pos else 0.0,
    }


class _SortedCostIndex:
    """Tiền xử lý mảng xác suất đã sắp xếp để tính chi phí cho mọi (T1, T2) trong O(log N)."""

    def __init__(self, y_true, y_prob):
        y = np.asarray(y_true, dtype=int)
        p = np.asarray(y_prob, dtype=float)
        if len(y) == 0:
            raise ValueError("Dữ liệu đầu vào rỗng.")
        order = np.argsort(p, kind="mergesort")
        self.p_sorted = p[order]
        self.y_sorted = y[order]
        self.cum_pos = np.concatenate(([0], np.cumsum(self.y_sorted, dtype=np.int64)))
        self.n_total = len(y)
        self.n_pos = int(self.cum_pos[-1])

    def evaluate_pair(self, t1, t2, costs):
        idx1 = int(np.searchsorted(self.p_sorted, t1, side="left"))
        idx2 = int(np.searchsorted(self.p_sorted, t2, side="left"))
        n_low = idx1
        fn_low = int(self.cum_pos[idx1])
        n_med = idx2 - idx1
        pos_med = int(self.cum_pos[idx2] - self.cum_pos[idx1])
        n_high = self.n_total - idx2
        tp_high = int(self.n_pos - self.cum_pos[idx2])
        fp_high = n_high - tp_high

        total_cost = (
            costs["fn_default_loss"] * fn_low
            + costs["manual_review_cost"] * n_med
            + costs["fp_opportunity_loss"] * fp_high
        )
        return {
            "t1": float(t1),
            "t2": float(t2),
            "tier_gap": round(float(t2 - t1), 6),
            "low_rate": float(n_low / self.n_total),
            "manual_review_rate": float(n_med / self.n_total),
            "high_rate": float(n_high / self.n_total),
            "fn_low": fn_low,
            "pos_med": pos_med,
            "tp_high": tp_high,
            "fp_high": fp_high,
            "total_cost": float(total_cost),
            "avg_cost_per_app": float(total_cost / self.n_total),
        }


def scan_three_tier_grid(y_true, y_prob, config, *, sorted_index=None):
    """Quét toàn bộ lưới (T1, T2) hợp lệ theo min_tier_gap trên OOF."""
    rt_cfg = config["evaluation"]["risk_tiering"]
    t1_values = build_threshold_grid(*rt_cfg["t1_grid"])
    t2_values = build_threshold_grid(*rt_cfg["t2_grid"])
    min_gap = float(rt_cfg.get("min_tier_gap", 0.05))
    costs = _extract_costs(config)

    index = sorted_index or _SortedCostIndex(y_true, y_prob)
    rows = []
    for t1 in t1_values:
        for t2 in t2_values:
            if t2 - t1 + 1e-9 < min_gap:
                continue
            rows.append(index.evaluate_pair(t1, t2, costs))

    if not rows:
        raise ValueError("Không có cặp (T1, T2) nào thỏa mãn min_tier_gap trong lưới cấu hình.")
    return pd.DataFrame(rows)


def select_best_pair_from_grid(grid_df, *, max_manual_review_rate=None):
    """Chọn cặp (T1, T2) có chi phí thấp nhất thỏa mãn trần công suất (nếu có)."""
    candidates = grid_df
    if max_manual_review_rate is not None:
        candidates = grid_df[grid_df["manual_review_rate"] <= float(max_manual_review_rate) + 1e-12]
    if candidates.empty:
        return None
    ordered = candidates.sort_values(
        ["total_cost", "manual_review_rate", "tier_gap", "t1", "t2"],
        ascending=[True, True, True, True, True],
    )
    return ordered.iloc[0].to_dict()


def optimize_two_tier_threshold(y_true, y_prob, config, *, sorted_index=None):
    """Tìm ngưỡng đơn tốt nhất (T1 = T2, không dùng MANUAL_REVIEW) làm mốc đối chứng."""
    rt_cfg = config["evaluation"]["risk_tiering"]
    t1_start, _, t1_step = rt_cfg["t1_grid"]
    _, t2_stop, t2_step = rt_cfg["t2_grid"]
    step = min(float(t1_step), float(t2_step))
    grid = build_threshold_grid(float(t1_start), float(t2_stop), step)
    costs = _extract_costs(config)

    index = sorted_index or _SortedCostIndex(y_true, y_prob)
    rows = [index.evaluate_pair(t, t, costs) for t in grid]
    best = min(rows, key=lambda r: (r["total_cost"], r["t1"]))
    return summarize_tier_policy(y_true, y_prob, best["t1"], best["t1"], costs)


def optimize_three_tier_thresholds(y_true, y_prob, config, *, max_manual_review_rate=None, grid_df=None):
    """Tối ưu cặp ngưỡng (T1, T2) trên OOF theo ma trận chi phí và tùy chọn ràng buộc công suất."""
    costs = _extract_costs(config)
    grid = grid_df if grid_df is not None else scan_three_tier_grid(y_true, y_prob, config)
    best_row = select_best_pair_from_grid(grid, max_manual_review_rate=max_manual_review_rate)
    if best_row is None:
        raise ValueError(
            f"Không tìm thấy cặp (T1, T2) khả thi với max_manual_review_rate={max_manual_review_rate}."
        )
    policy = summarize_tier_policy(y_true, y_prob, best_row["t1"], best_row["t2"], costs)
    return policy, grid


def build_sensitivity_table(y_true, y_prob, config, *, grid_df=None, sorted_index=None):
    """Tổng hợp bảng phân tích độ nhạy giữa 2 tầng và 3 tầng theo các mốc công suất (Phương án 2B)."""
    costs = _extract_costs(config)
    index = sorted_index or _SortedCostIndex(y_true, y_prob)
    grid = grid_df if grid_df is not None else scan_three_tier_grid(y_true, y_prob, config, sorted_index=index)

    default_t = float(config["evaluation"]["default_threshold"])
    default_2tier = summarize_tier_policy(y_true, y_prob, default_t, default_t, costs)
    optimal_2tier = optimize_two_tier_threshold(y_true, y_prob, config, sorted_index=index)
    base_2tier_cost = optimal_2tier["total_cost"]

    def _row_from_policy(scenario, cap, policy):
        saving = base_2tier_cost - policy["total_cost"]
        saving_pct = (saving / base_2tier_cost * 100.0) if base_2tier_cost > 0 else 0.0
        return {
            "scenario": scenario,
            "feasible": True,
            "max_manual_review_cap": cap,
            "t1": policy["t1"],
            "t2": policy["t2"],
            "tier_gap": policy["tier_gap"],
            "low_rate": policy["low_risk"]["rate"],
            "medium_rate": policy["medium_risk"]["rate"],
            "high_rate": policy["high_risk"]["rate"],
            "low_default_rate": policy["low_risk"]["default_rate"],
            "medium_default_rate": policy["medium_risk"]["default_rate"],
            "high_default_rate": policy["high_risk"]["default_rate"],
            "default_capture_med_high": policy["default_capture_med_high"],
            "fn_cost": policy["fn_cost"],
            "manual_cost": policy["manual_cost"],
            "fp_cost": policy["fp_cost"],
            "total_cost": policy["total_cost"],
            "avg_cost_per_app": policy["avg_cost_per_app"],
            "cost_saving_vs_opt_2tier": saving,
            "cost_saving_vs_opt_2tier_pct": saving_pct,
        }

    rows = [
        _row_from_policy(f"default_2tier_{default_t:g}", None, default_2tier),
        _row_from_policy("optimal_2tier", None, optimal_2tier),
    ]

    unconstrained_row = select_best_pair_from_grid(grid, max_manual_review_rate=None)
    unconstrained_policy = summarize_tier_policy(
        y_true, y_prob, unconstrained_row["t1"], unconstrained_row["t2"], costs
    )
    rows.append(_row_from_policy("optimal_3tier_unconstrained", None, unconstrained_policy))

    caps = config["evaluation"]["risk_tiering"].get("sensitivity_manual_review_caps") or []
    for cap in sorted({float(c) for c in caps}, reverse=True):
        label = f"optimal_3tier_cap_{int(round(cap * 100))}pct"
        matched = select_best_pair_from_grid(grid, max_manual_review_rate=cap)
        if matched is None:
            rows.append({
                "scenario": label,
                "feasible": False,
                "max_manual_review_cap": cap,
                "t1": np.nan,
                "t2": np.nan,
                "tier_gap": np.nan,
                "low_rate": np.nan,
                "medium_rate": np.nan,
                "high_rate": np.nan,
                "low_default_rate": np.nan,
                "medium_default_rate": np.nan,
                "high_default_rate": np.nan,
                "default_capture_med_high": np.nan,
                "fn_cost": np.nan,
                "manual_cost": np.nan,
                "fp_cost": np.nan,
                "total_cost": np.nan,
                "avg_cost_per_app": np.nan,
                "cost_saving_vs_opt_2tier": np.nan,
                "cost_saving_vs_opt_2tier_pct": np.nan,
            })
        else:
            cap_policy = summarize_tier_policy(y_true, y_prob, matched["t1"], matched["t2"], costs)
            rows.append(_row_from_policy(label, cap, cap_policy))

    return pd.DataFrame(rows)


def build_fine_capacity_curve(
    y_true,
    y_prob,
    config,
    *,
    grid_df=None,
    sorted_index=None,
    cap_percents=range(5, 36),
):
    """Sinh đường cong biến thiên (T1, T2) và chi phí theo trần công suất MANUAL_REVIEW mịn (5%–35%)."""
    costs = _extract_costs(config)
    index = sorted_index or _SortedCostIndex(y_true, y_prob)
    grid = grid_df if grid_df is not None else scan_three_tier_grid(y_true, y_prob, config, sorted_index=index)

    default_t = float(config["evaluation"]["default_threshold"])
    default_2tier = summarize_tier_policy(y_true, y_prob, default_t, default_t, costs)
    optimal_2tier = optimize_two_tier_threshold(y_true, y_prob, config, sorted_index=index)
    base_2tier_cost = optimal_2tier["total_cost"]
    base_05_cost = default_2tier["total_cost"]

    def _entry(cap_pct, cap_val, policy):
        save_2tier = base_2tier_cost - policy["total_cost"]
        save_05 = base_05_cost - policy["total_cost"]
        return {
            "cap_pct": cap_pct,
            "max_manual_review_cap": cap_val,
            "t1": float(policy["t1"]),
            "t2": float(policy["t2"]),
            "tier_gap": float(policy["tier_gap"]),
            "low_rate": float(policy["low_risk"]["rate"]),
            "medium_rate": float(policy["medium_risk"]["rate"]),
            "high_rate": float(policy["high_risk"]["rate"]),
            "low_default_rate": float(policy["low_risk"]["default_rate"]),
            "medium_default_rate": float(policy["medium_risk"]["default_rate"]),
            "high_default_rate": float(policy["high_risk"]["default_rate"]),
            "auto_approve_accuracy": float(policy["low_risk"]["auto_approve_accuracy"]),
            "default_capture_med_high": float(policy["default_capture_med_high"]),
            "default_capture_high_only": float(policy["default_capture_high_only"]),
            "total_cost": float(policy["total_cost"]),
            "avg_cost_per_app": float(policy["avg_cost_per_app"]),
            "cost_saving_vs_opt_2tier_pct": float(save_2tier / base_2tier_cost * 100.0) if base_2tier_cost > 0 else 0.0,
            "cost_saving_vs_default_05_pct": float(save_05 / base_05_cost * 100.0) if base_05_cost > 0 else 0.0,
        }

    curve = []
    for pct in cap_percents:
        cap = round(float(pct) / 100.0, 4)
        matched = select_best_pair_from_grid(grid, max_manual_review_rate=cap)
        if matched is None:
            continue
        policy = summarize_tier_policy(y_true, y_prob, matched["t1"], matched["t2"], costs)
        curve.append(_entry(int(pct), cap, policy))

    unconstrained_row = select_best_pair_from_grid(grid, max_manual_review_rate=None)
    unconstrained_policy = summarize_tier_policy(
        y_true, y_prob, unconstrained_row["t1"], unconstrained_row["t2"], costs
    )
    unconstrained_entry = _entry(None, None, unconstrained_policy)

    return {
        "n_oof_samples": int(len(y_true)),
        "costs": costs,
        "baselines": {
            "default_2tier_05": {
                "t1": float(default_t),
                "t2": float(default_t),
                "total_cost": float(default_2tier["total_cost"]),
                "avg_cost_per_app": float(default_2tier["avg_cost_per_app"]),
                "default_capture_high_only": float(default_2tier["default_capture_high_only"]),
            },
            "optimal_2tier": {
                "t1": float(optimal_2tier["t1"]),
                "t2": float(optimal_2tier["t2"]),
                "total_cost": float(optimal_2tier["total_cost"]),
                "avg_cost_per_app": float(optimal_2tier["avg_cost_per_app"]),
                "high_rate": float(optimal_2tier["high_risk"]["rate"]),
            },
            "unconstrained_3tier": unconstrained_entry,
        },
        "curve": curve,
    }


def plot_business_and_capacity_figures(
    holdout_3tier,
    holdout_opt_2tier,
    holdout_default_2tier,
    fine_curve_payload,
    figures_dir,
):
    """Vẽ 2 biểu đồ slide: (12) Hiệu quả kinh doanh 3 tầng Hold-out; (13) Biến thiên ngưỡng theo công suất."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Biểu đồ 12: Hiệu quả kinh doanh 3 tầng trên Hold-out (61.503 hồ sơ)
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4), dpi=160)

    # Panel (a): Tổng chi phí 0.5 vs 2 tầng tối ưu vs 3 tầng
    cost_labels = [
        "Ngưỡng mặc định\n(t = 0,50)",
        f"2 tầng tối ưu\n(t = {holdout_opt_2tier['t1']:.3f})",
        f"3 tầng (T1={holdout_3tier['t1']:.3f},\nT2={holdout_3tier['t2']:.2f})",
    ]
    costs_vals = [
        holdout_default_2tier["total_cost"],
        holdout_opt_2tier["total_cost"],
        holdout_3tier["total_cost"],
    ]
    save_vs_05 = (costs_vals[0] - costs_vals[2]) / costs_vals[0] * 100.0
    save_vs_2t = (costs_vals[1] - costs_vals[2]) / costs_vals[1] * 100.0
    c_bars = axes[0].bar(cost_labels, costs_vals, color=["#94a3b8", "#f59e0b", "#16a34a"], width=0.52)
    axes[0].set_title("(a) Tổng chi phí kỳ vọng (Hold-out 61.503 hồ sơ)", fontweight="bold")
    axes[0].set_ylabel("Tổng chi phí (FN=10 | Manual=0,7 | FP=1)")
    axes[0].set_ylim(0, max(costs_vals) * 1.24)
    for idx, (bar, val) in enumerate(zip(c_bars, costs_vals)):
        extra = ""
        if idx == 2:
            extra = f"\n(-{save_vs_2t:.2f}% vs 2 tầng\n-{save_vs_05:.2f}% vs 0,5)"
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0, val + max(costs_vals) * 0.02,
            f"{val:,.1f}{extra}", ha="center", va="bottom", fontsize=8.5, fontweight="bold" if idx == 2 else "normal",
        )

    # Panel (b): Tỷ lệ vỡ nợ thực tế trong từng nhóm vs toàn tập (8,07%)
    tiers = ["low_risk", "medium_risk", "high_risk"]
    t_names = ["LOW_RISK\n(Duyệt tự động)", "MEDIUM_RISK\n(Thẩm định tay)", "HIGH_RISK\n(Từ chối tự động)"]
    def_rates = [holdout_3tier[k]["default_rate"] * 100.0 for k in tiers]
    overall_dr = holdout_3tier["overall_default_rate"] * 100.0
    d_bars = axes[1].bar(t_names, def_rates, color=["#22c55e", "#eab308", "#ef4444"], width=0.52)
    axes[1].axhline(overall_dr, color="#1e293b", linestyle="--", linewidth=1.8,
                    label=f"Tỷ lệ vỡ nợ toàn tập ({overall_dr:.2f}%)")
    axes[1].set_title("(b) Tỷ lệ vỡ nợ thực tế từng tầng vs Toàn tập", fontweight="bold")
    axes[1].set_ylabel("Tỷ lệ vỡ nợ thực tế (%)")
    axes[1].set_ylim(0, max(def_rates) * 1.22)
    axes[1].legend(loc="upper left", fontsize=8.5)
    for bar, val in zip(d_bars, def_rates):
        ratio = val / overall_dr if overall_dr > 0 else 0.0
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0, val + 0.9,
            f"{val:.2f}%\n({ratio:.2f}x mức chung)", ha="center", va="bottom", fontsize=8.5,
        )

    # Panel (c): Tỷ trọng số hồ sơ vs Tỷ trọng ca vỡ nợ gom được
    n_pos = max(1, holdout_3tier["n_positive"])
    app_shares = [holdout_3tier[k]["rate"] * 100.0 for k in tiers]
    def_shares = [holdout_3tier[k]["defaults"] / n_pos * 100.0 for k in tiers]
    x = np.arange(len(tiers))
    w = 0.35
    b1 = axes[2].bar(x - w / 2, app_shares, width=w, color="#3b82f6", label="% Tổng số hồ sơ")
    b2 = axes[2].bar(x + w / 2, def_shares, width=w, color="#dc2626", label="% Tổng ca vỡ nợ")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(t_names, fontsize=8.5)
    axes[2].set_ylabel("Tỷ trọng (%)")
    axes[2].set_ylim(0, max(max(app_shares), max(def_shares)) * 1.26)
    cap_med_high = holdout_3tier["default_capture_med_high"] * 100.0
    axes[2].set_title(
        f"(c) Phân bổ hồ sơ vs Gom vỡ nợ (MED+HIGH gom {cap_med_high:.2f}%)", fontweight="bold"
    )
    axes[2].legend(loc="upper right", fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.2f}%",
                     ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(figures_dir / "12_hieu_qua_kinh_doanh_3_tang.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Biểu đồ 13: Biến thiên cặp ngưỡng (T1, T2) & Hiệu quả theo công suất MANUAL_REVIEW
    curve_df = pd.DataFrame(fine_curve_payload["curve"])
    uncon = fine_curve_payload["baselines"]["unconstrained_3tier"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=160)
    if not curve_df.empty:
        caps_pct = curve_df["medium_rate"] * 100.0
        axes[0].plot(caps_pct, curve_df["t1"], marker="o", markersize=3.5, linewidth=2.2,
                     color="#16a34a", label="T1 (Ngưỡng AUTO_APPROVE: p < T1)")
        axes[0].plot(caps_pct, curve_df["t2"], marker="s", markersize=3.5, linewidth=2.2,
                     color="#dc2626", label="T2 (Ngưỡng AUTO_REJECT: p ≥ T2)")
        axes[0].fill_between(caps_pct, curve_df["t1"], curve_df["t2"], color="#fef08a", alpha=0.45,
                             label="Vùng thẩm định thủ công [T1, T2)")
        axes[0].scatter([uncon["medium_rate"] * 100.0], [uncon["t1"]], color="#15803d", s=70, zorder=5)
        axes[0].scatter([uncon["medium_rate"] * 100.0], [uncon["t2"]], color="#991b1b", s=70, zorder=5)
        axes[0].set_ylim(0.04, float(curve_df["t2"].max()) * 1.12)
        axes[0].annotate(
            f"Không giới hạn ({uncon['medium_rate']*100:.1f}%)\nT1={uncon['t1']:.3f}, T2={uncon['t2']:.2f}",
            xy=(uncon["medium_rate"] * 100.0, uncon["t2"]),
            xytext=(uncon["medium_rate"] * 100.0 - 12.5, uncon["t2"] - 0.045),
            arrowprops={"arrowstyle": "->", "color": "#334155"},
            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cbd5e1", "alpha": 0.92},
            fontsize=8.5,
        )
        axes[0].set_title("(a) Ngưỡng (T1, T2) co giãn theo công suất nhân sự", fontweight="bold")
        axes[0].set_xlabel("Tỷ lệ hồ sơ đưa vào thẩm định thủ công (%)")
        axes[0].set_ylabel("Giá trị ngưỡng xác suất")
        axes[0].legend(loc="upper left", fontsize=8.5)

        axes[1].stackplot(
            caps_pct,
            curve_df["low_rate"] * 100.0,
            curve_df["medium_rate"] * 100.0,
            curve_df["high_rate"] * 100.0,
            labels=["LOW_RISK (%)", "MEDIUM_RISK (%)", "HIGH_RISK (%)"],
            colors=["#86efac", "#fde047", "#fca5a5"],
            alpha=0.65,
        )
        ax_r = axes[1].twinx()
        ax_r.plot(caps_pct, curve_df["cost_saving_vs_opt_2tier_pct"], color="#1d4ed8", linewidth=2.4,
                  marker="o", markersize=3.5, label="Tiết kiệm chi phí vs 2 tầng (%)")
        ax_r.set_ylabel("Tiết kiệm chi phí vs 2 tầng tối ưu (%)", color="#1d4ed8")
        ax_r.tick_params(axis="y", labelcolor="#1d4ed8")
        ax_r.grid(False)
        axes[1].set_title("(b) Phân bổ 3 tầng & % Tiết kiệm chi phí theo công suất", fontweight="bold")
        axes[1].set_xlabel("Tỷ lệ hồ sơ đưa vào thẩm định thủ công (%)")
        axes[1].set_ylabel("Tỷ trọng hồ sơ (%)")
        axes[1].set_ylim(0, 100)
        lines1, labels1 = axes[1].get_legend_handles_labels()
        lines2, labels2 = ax_r.get_legend_handles_labels()
        axes[1].legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(figures_dir / "13_bien_thien_nguong_theo_cong_suat.png", bbox_inches="tight")
    plt.close(fig)


def compute_classification_metrics(y_true, y_prob, threshold=0.5):
    """Tính các chỉ số phân loại chuẩn (ROC-AUC, PR-AUC, Confusion Matrix) tại một ngưỡng đơn t."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    labels = p >= float(threshold)
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, labels, average="binary", zero_division=0
    )
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    accuracy = float((tp + tn) / len(y)) if len(y) > 0 else 0.0
    balanced_accuracy = 0.5 * (float(recall) + specificity)
    youden_j = float(recall) + specificity - 1.0
    return {
        "threshold": float(threshold),
        "n_samples": int(len(y)),
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "predicted_positive_count": int(tp + fp),
        "predicted_positive_rate": float((tp + fp) / len(y)) if len(y) > 0 else 0.0,
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "specificity": specificity,
        "youden_j": youden_j,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def scan_binary_threshold_grid(y_true, y_prob, config, *, sorted_index=None):
    """Quét lưới 1 ngưỡng đơn t trên OOF để phân loại nhị phân (0/1) theo chuẩn Kaggle."""
    bin_cfg = config["evaluation"].get("binary_threshold", {})
    t_grid_cfg = bin_cfg.get("t_grid", [0.02, 0.90, 0.005])
    thresholds = build_threshold_grid(*t_grid_cfg)
    index = sorted_index or _SortedCostIndex(y_true, y_prob)
    n_neg = index.n_total - index.n_pos

    rows = []
    for t in thresholds:
        idx = int(np.searchsorted(index.p_sorted, t, side="left"))
        fn = int(index.cum_pos[idx])
        tn = idx - fn
        tp = int(index.n_pos - fn)
        fp = int(n_neg - tn)
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / index.n_pos) if index.n_pos > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        specificity = float(tn / n_neg) if n_neg > 0 else 0.0
        accuracy = float((tp + tn) / index.n_total)
        balanced_accuracy = 0.5 * (recall + specificity)
        youden_j = recall + specificity - 1.0
        rows.append({
            "t": float(t),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "predicted_positive_rate": float((tp + fp) / index.n_total),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": specificity,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "youden_j": youden_j,
        })
    return pd.DataFrame(rows)


def optimize_binary_threshold(y_true, y_prob, config, *, sorted_index=None):
    """Chọn 1 ngưỡng đơn tối ưu t* cho bài toán phân loại nhị phân (0/1) trên OOF."""
    bin_cfg = config["evaluation"].get("binary_threshold", {})
    metric = str(bin_cfg.get("metric", "f1"))
    if metric not in ("f1", "youden_j", "balanced_accuracy"):
        raise ValueError(f"binary_threshold.metric không hỗ trợ: {metric}")

    grid_df = scan_binary_threshold_grid(y_true, y_prob, config, sorted_index=sorted_index)
    ordered = grid_df.sort_values([metric, "f1", "t"], ascending=[False, False, True])
    best_row = ordered.iloc[0].to_dict()
    best_f1_row = grid_df.sort_values(["f1", "t"], ascending=[False, True]).iloc[0].to_dict()
    best_youden_row = grid_df.sort_values(["youden_j", "f1", "t"], ascending=[False, False, True]).iloc[0].to_dict()

    selected = compute_classification_metrics(y_true, y_prob, threshold=best_row["t"])
    selected["selection_metric"] = metric
    references = {
        "best_f1": best_f1_row,
        "best_youden_j": best_youden_row,
    }
    return selected, grid_df, references


def generate_kaggle_submission(
    model,
    test_df,
    config,
    *,
    binary_threshold,
    prob_output_path,
    binary_output_path=None,
    sample_submission_path=None,
):
    """Chấm điểm gold_test và xuất tệp nộp Kaggle (xác suất ROC-AUC và nhãn nhị phân 0/1 theo t*)."""
    key = config["data"]["id_column"]
    target = config["data"]["target_column"]
    if target in test_df.columns:
        raise ValueError(f"Tập test {key} không được chứa cột nhãn {target}.")
    if key not in test_df.columns:
        raise ValueError(f"Thiếu cột định danh {key} trong dữ liệu test.")
    if test_df[key].isna().any() or not test_df[key].is_unique:
        raise ValueError(f"Cột {key} trong dữ liệu test bị thiếu hoặc trùng.")

    X_test = test_df.set_index(key)
    started = perf_counter()
    probs = np.asarray(model.predict_proba(X_test)[:, 1], dtype=float)
    predict_seconds = float(perf_counter() - started)

    if not np.isfinite(probs).all() or (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("Xác suất dự đoán trên gold_test chứa NaN/Inf hoặc nằm ngoài [0, 1].")

    prob_df = pd.DataFrame({key: X_test.index.to_numpy(), target: probs})
    aligned_sample = False
    if sample_submission_path is not None and Path(sample_submission_path).is_file():
        sample_df = pd.read_csv(sample_submission_path, usecols=[key])
        if len(sample_df) != len(prob_df) or set(sample_df[key]) != set(prob_df[key]):
            raise ValueError(
                f"Tệp gold_test ({len(prob_df)} dòng) không khớp SK_ID_CURR với {sample_submission_path}."
            )
        prob_df = sample_df.merge(prob_df, on=key, how="left", sort=False)
        aligned_sample = True

    write_frame(prob_df, Path(prob_output_path))

    binary_labels = (prob_df[target].to_numpy(dtype=float) >= float(binary_threshold)).astype(int)
    if binary_output_path is not None:
        bin_df = pd.DataFrame({key: prob_df[key].to_numpy(), target: binary_labels})
        write_frame(bin_df, Path(binary_output_path))

    prob_arr = prob_df[target].to_numpy(dtype=float)
    pos_count_t = int(binary_labels.sum())
    pos_count_05 = int((prob_arr >= float(config["evaluation"]["default_threshold"])).sum())
    return {
        "n_rows": int(len(prob_df)),
        "aligned_with_sample_submission": aligned_sample,
        "predict_seconds": predict_seconds,
        "prob_submission_path": str(Path(prob_output_path)),
        "binary_submission_path": str(Path(binary_output_path)) if binary_output_path is not None else None,
        "binary_threshold": float(binary_threshold),
        "prob_min": float(prob_arr.min()),
        "prob_mean": float(prob_arr.mean()),
        "prob_p50": float(np.median(prob_arr)),
        "prob_p95": float(np.percentile(prob_arr, 95)),
        "prob_max": float(prob_arr.max()),
        "predicted_positive_count_at_t": pos_count_t,
        "predicted_positive_rate_at_t": float(pos_count_t / len(prob_arr)),
        "predicted_positive_count_at_05": pos_count_05,
        "predicted_positive_rate_at_05": float(pos_count_05 / len(prob_arr)),
    }


def evaluate_holdout_members(model, X_holdout, y_holdout, *, threshold=0.5):
    """Đánh giá thêm các mô hình thành phần trên Hold-out nếu best_model là VotingClassifier."""
    member_probs = {}
    member_metrics = {}
    named = getattr(model, "named_estimators_", None)
    if not named:
        return member_probs, member_metrics

    for name, estimator in named.items():
        started = perf_counter()
        probs = estimator.predict_proba(X_holdout)[:, 1]
        elapsed = perf_counter() - started
        member_probs[name] = probs
        metrics = compute_classification_metrics(y_holdout, probs, threshold=threshold)
        metrics["predict_seconds"] = float(elapsed)
        member_metrics[name] = metrics
    return member_probs, member_metrics


def load_oof_predictions(oof_path, config):
    """Đọc tệp xác suất OOF từ Development và kiểm tra tính hợp lệ."""
    if not oof_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy {oof_path}. Hãy chạy `ml/src/train.py --stage ensemble` trước."
        )
    df = pd.read_parquet(oof_path)
    key = config["data"]["id_column"]
    target = config["data"]["target_column"]
    required = {key, target, "best_tuned"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột trong {oof_path.name}: {sorted(missing)}")
    if (df["fold"] == 0).any() if "fold" in df.columns else False:
        raise ValueError(f"Còn dòng chưa có dự đoán fold trong {oof_path.name}.")
    probs = df["best_tuned"].to_numpy(dtype=float)
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError(f"Xác suất OOF không hợp lệ (ngoài [0, 1] hoặc NaN) trong {oof_path.name}.")
    return df


def build_thresholds_payload(selected_policy, optimal_2tier_policy, default_policy, config,
                             feature_meta, active_cap, *, binary_oof_summary=None):
    """Tạo cấu trúc JSON chuẩn cho ml/configs/thresholds.json (dùng cho predict.py & FastAPI)."""
    t1 = selected_policy["t1"]
    t2 = selected_policy["t2"]
    policy_mode = "capacity_constrained" if active_cap is not None else "unconstrained_cost"
    payload = {
        "version": str(config["project"]["version"]),
        "source": config["evaluation"].get("threshold_source", "oof"),
        "policy_mode": policy_mode,
        "max_manual_review_rate": float(active_cap) if active_cap is not None else None,
        "t1": t1,
        "t2": t2,
        "min_tier_gap": float(config["evaluation"]["risk_tiering"].get("min_tier_gap", 0.05)),
        "tiers": {
            "LOW_RISK": {
                "action": TIER_ACTIONS["LOW_RISK"],
                "rule": f"p < {t1}",
                "min_prob_inclusive": 0.0,
                "max_prob_exclusive": t1,
            },
            "MEDIUM_RISK": {
                "action": TIER_ACTIONS["MEDIUM_RISK"],
                "rule": f"{t1} <= p < {t2}",
                "min_prob_inclusive": t1,
                "max_prob_exclusive": t2,
            },
            "HIGH_RISK": {
                "action": TIER_ACTIONS["HIGH_RISK"],
                "rule": f"p >= {t2}",
                "min_prob_inclusive": t2,
                "max_prob_inclusive": 1.0,
            },
        },
        "costs": _extract_costs(config),
        "oof_summary": selected_policy,
        "oof_baselines": {
            "default_2tier": default_policy,
            "optimal_2tier": optimal_2tier_policy,
        },
        "model_metadata": {
            "best_model": feature_meta.get("best_model"),
            "cv_run_id": feature_meta.get("cv_run_id"),
            "selected_source": feature_meta.get("selected_source"),
            "ensemble_weights": feature_meta.get("ensemble_weights"),
            "oof_roc_auc": feature_meta.get("oof_roc_auc"),
            "oof_pr_auc": feature_meta.get("oof_pr_auc"),
            "n_features": feature_meta.get("n_features"),
        },
    }
    if binary_oof_summary is not None:
        t_bin = binary_oof_summary["threshold"]
        payload["binary_threshold"] = {
            "t": t_bin,
            "metric": binary_oof_summary.get("selection_metric", "f1"),
            "rule": f"TARGET = 1 if p >= {t_bin} else 0",
            "oof_summary": binary_oof_summary,
        }
    return payload


def plot_binary_threshold_figure(binary_grid_df, oof_binary_summary, holdout_default_clf, holdout_binary_clf, figures_dir):
    """Vẽ biểu đồ 11: Quét ngưỡng đơn t* (F1/Precision/Recall/Youden's J) và Confusion Matrix trên Hold-out."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.9), dpi=160)
    t_vals = binary_grid_df["t"]
    t_star = oof_binary_summary["threshold"]

    axes[0].plot(t_vals, binary_grid_df["precision"], label="Precision", color="#1f77b4", linewidth=2.0)
    axes[0].plot(t_vals, binary_grid_df["recall"], label="Recall", color="#ff7f0e", linewidth=2.0)
    axes[0].plot(t_vals, binary_grid_df["f1"], label="F1-score", color="#2ca02c", linewidth=2.4)
    axes[0].plot(t_vals, binary_grid_df["youden_j"], label="Youden's J (TPR−FPR)", color="#9467bd", linestyle="--", linewidth=1.8)
    axes[0].axvline(t_star, color="#d62728", linestyle="-.", linewidth=1.8, label=f"t* tối ưu = {t_star:.3f}")
    axes[0].axvline(0.5, color="#6b7280", linestyle=":", linewidth=1.4, label="Mặc định t = 0.500")
    axes[0].set_title("(a) Quét ngưỡng đơn t trên OOF (246.008 hồ sơ)", fontweight="bold")
    axes[0].set_xlabel("Ngưỡng phân loại t (p >= t → TARGET = 1)")
    axes[0].set_ylabel("Giá trị chỉ số")
    axes[0].set_xlim(float(t_vals.min()), min(0.75, float(t_vals.max())))
    axes[0].set_ylim(0, 1.0)
    axes[0].legend(loc="upper right", fontsize=8.2)

    for ax, clf, title in (
        (axes[1], holdout_default_clf, f"(b) Hold-out tại t = 0.500\nF1={holdout_default_clf['f1']:.3f} | Recall={holdout_default_clf['recall']*100:.1f}%"),
        (axes[2], holdout_binary_clf, f"(c) Hold-out tại t* = {t_star:.3f}\nF1={holdout_binary_clf['f1']:.3f} | Recall={holdout_binary_clf['recall']*100:.1f}%"),
    ):
        cm_dict = clf["confusion_matrix"]
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]], dtype=int)
        total = mat.sum()
        labels = np.array([
            [f"{mat[i, j]:,}\n({mat[i, j] / total * 100:.1f}%)" for j in range(2)]
            for i in range(2)
        ])
        sns.heatmap(
            mat, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Dự đoán 0", "Dự đoán 1"],
            yticklabels=["Thực tế 0", "Thực tế 1"],
        )
        ax.set_title(title, fontweight="bold")

    fig.tight_layout()
    bin_fig_path = figures_dir / "11_toi_uu_nguong_nhi_phan_kaggle.png"
    fig.savefig(bin_fig_path, bbox_inches="tight")
    plt.close(fig)
    return bin_fig_path


def plot_evaluation_figures(
    y_holdout, holdout_probs, member_probs, grid_df, sensitivity_df,
    selected_oof_policy, holdout_tier_summary, figures_dir,
):
    """Vẽ 2 bộ biểu đồ tổng hợp: (09) ROC & PR trên Hold-out; (10) Tối ưu ngưỡng 3 tầng & độ nhạy."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Biểu đồ 09: ROC Curve và Precision-Recall Curve trên Hold-out Test
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    curves = []
    for name, probs in (member_probs or {}).items():
        label = {"xgboost": "XGBoost Tuned", "lightgbm": "LightGBM Tuned"}.get(name, name)
        curves.append((label, probs, "--", 1.8))
    curves.append(("Ensemble (60% XGB + 40% LGB)" if member_probs else "Best Model", holdout_probs, "-", 2.6))

    for label, probs, style, lw in curves:
        fpr, tpr, _ = roc_curve(y_holdout, probs)
        auc_val = roc_auc_score(y_holdout, probs)
        axes[0].plot(fpr, tpr, linestyle=style, linewidth=lw, label=f"{label} (AUC = {auc_val:.5f})")

        prec, rec, _ = precision_recall_curve(y_holdout, probs)
        ap_val = average_precision_score(y_holdout, probs)
        axes[1].plot(rec, prec, linestyle=style, linewidth=lw, label=f"{label} (PR-AUC = {ap_val:.5f})")

    axes[0].plot([0, 1], [0, 1], color="#888888", linestyle=":", linewidth=1.2, label="Ngẫu nhiên (0.500)")
    axes[0].set_title("Đường cong ROC — Hold-out Test (61.503 hồ sơ)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate (FPR)")
    axes[0].set_ylabel("True Positive Rate (TPR)")
    axes[0].legend(loc="lower right", fontsize=9)

    base_rate = float(np.mean(y_holdout))
    axes[1].axhline(base_rate, color="#888888", linestyle=":", linewidth=1.2, label=f"Baseline (PR = {base_rate:.4f})")
    axes[1].set_title("Đường cong Precision-Recall — Hold-out Test", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    roc_pr_path = figures_dir / "09_roc_pr_holdout_test.png"
    fig.savefig(roc_pr_path, bbox_inches="tight")
    plt.close(fig)

    # 2. Biểu đồ 10: Heatmap chi phí OOF + Đường đánh đổi công suất 2B + Phân tầng Hold-out
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), dpi=160)

    pivot = grid_df.pivot(index="t1", columns="t2", values="avg_cost_per_app")
    # Giảm mật độ nhãn trục cho dễ đọc
    step_x = max(1, len(pivot.columns) // 8)
    step_y = max(1, len(pivot.index) // 8)
    hm = sns.heatmap(pivot, ax=axes[0], cmap="YlGnBu_r", cbar_kws={"label": "Chi phí TB / hồ sơ"})
    axes[0].set_xticks(np.arange(0, len(pivot.columns), step_x) + 0.5)
    axes[0].set_xticklabels([f"{pivot.columns[i]:.2f}" for i in range(0, len(pivot.columns), step_x)], rotation=45)
    axes[0].set_yticks(np.arange(0, len(pivot.index), step_y) + 0.5)
    axes[0].set_yticklabels([f"{pivot.index[i]:.3f}" for i in range(0, len(pivot.index), step_y)], rotation=0)

    opt_x = list(pivot.columns).index(selected_oof_policy["t2"]) + 0.5
    opt_y = list(pivot.index).index(selected_oof_policy["t1"]) + 0.5
    axes[0].scatter([opt_x], [opt_y], color="#d62728", s=90, marker="*", zorder=5,
                    label=f"Chọn ({selected_oof_policy['t1']:.3f}, {selected_oof_policy['t2']:.2f})")
    axes[0].set_title("(a) Bản đồ nhiệt chi phí OOF theo (T1, T2)", fontweight="bold")
    axes[0].set_xlabel("Ngưỡng T2 (AUTO_REJECT)")
    axes[0].set_ylabel("Ngưỡng T1 (AUTO_APPROVE)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    del hm

    feasible = sensitivity_df[sensitivity_df["feasible"]].copy()
    three_tier = feasible[feasible["scenario"].str.startswith("optimal_3tier")].sort_values("medium_rate")
    opt_2t = feasible[feasible["scenario"] == "optimal_2tier"].iloc[0]
    axes[1].plot(
        three_tier["medium_rate"] * 100.0,
        three_tier["avg_cost_per_app"],
        marker="o", linewidth=2.2, color="#1f77b4", label="3 tầng (theo trần công suất)",
    )
    for _, row in three_tier.iterrows():
        axes[1].annotate(
            f"({row['t1']:.3f}, {row['t2']:.2f})",
            (row["medium_rate"] * 100.0, row["avg_cost_per_app"]),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8,
        )
    axes[1].axhline(opt_2t["avg_cost_per_app"], color="#ff7f0e", linestyle="--", linewidth=1.8,
                    label=f"2 tầng tối ưu ({opt_2t['avg_cost_per_app']:.4f})")
    axes[1].set_title("(b) Đánh đổi chi phí vs Tỷ lệ MANUAL_REVIEW (OOF)", fontweight="bold")
    axes[1].set_xlabel("Tỷ lệ hồ sơ vào MANUAL_REVIEW (%)")
    axes[1].set_ylabel("Chi phí trung bình / hồ sơ")
    axes[1].legend(loc="upper right", fontsize=8.5)

    tiers_order = ["low_risk", "medium_risk", "high_risk"]
    tier_labels = ["LOW_RISK\n(AUTO_APPROVE)", "MEDIUM_RISK\n(MANUAL_REVIEW)", "HIGH_RISK\n(AUTO_REJECT)"]
    shares = [holdout_tier_summary[k]["rate"] * 100.0 for k in tiers_order]
    def_rates = [holdout_tier_summary[k]["default_rate"] * 100.0 for k in tiers_order]

    x_pos = np.arange(len(tiers_order))
    bars = axes[2].bar(x_pos, shares, color=["#2ca02c", "#ffbf00", "#d62728"], alpha=0.85, width=0.55)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(tier_labels, fontsize=8.5)
    axes[2].set_ylabel("Tỷ lệ hồ sơ Hold-out (%)")
    axes[2].set_ylim(0, max(shares) * 1.25)
    axes[2].set_title("(c) Phân tầng Hold-out Test & Tỷ lệ vỡ nợ thực tế", fontweight="bold")

    ax2 = axes[2].twinx()
    ax2.plot(x_pos, def_rates, color="#1f2937", marker="D", linewidth=2.0, label="Tỷ lệ vỡ nợ thực tế (%)")
    ax2.set_ylabel("Tỷ lệ vỡ nợ thực tế (%)")
    ax2.set_ylim(0, max(def_rates) * 1.35 if max(def_rates) > 0 else 10.0)
    ax2.grid(False)
    for bar, share, dr in zip(bars, shares, def_rates):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0, share + 1.2,
            f"{share:.1f}%\n(vỡ nợ {dr:.1f}%)", ha="center", va="bottom", fontsize=8,
        )

    fig.tight_layout()
    tier_fig_path = figures_dir / "10_toi_uu_nguong_3_tang_chi_phi.png"
    fig.savefig(tier_fig_path, bbox_inches="tight")
    plt.close(fig)
    return roc_pr_path, tier_fig_path


def run_evaluation(
    config,
    *,
    max_manual_rate=None,
    generate_plots=True,
    generate_submission=True,
    allow_r2_test_download=False,
    upload=False,
    full_gold="v2",
):
    """Chạy Task 20 theo 2 bước:
    1) Chọn 1 ngưỡng đơn t* (0/1) chuẩn Kaggle trên OOF, đánh giá Hold-out và xuất file submit Kaggle.
    2) Tối ưu cặp ngưỡng 3 tầng nghiệp vụ (T1, T2) trên OOF, bảng độ nhạy 2B và đánh giá Hold-out.
    """
    out_cfg = config["output"]
    train_path = PROJECT_ROOT / config["data"]["train_path"]
    if not train_path.is_file():
        download_from_r2(f"gold/{train_path.name}", train_path)

    model_path = PROJECT_ROOT / out_cfg["model_path"]
    if not model_path.is_file():
        download_from_r2(f"models/{model_path.name}", model_path)

    oof_path = (PROJECT_ROOT / out_cfg["cv_results_path"]).with_name("tuned_oof_predictions.parquet")
    if not oof_path.is_file():
        legacy_oof = PROJECT_ROOT / "data/exports/tuned_oof_predictions.parquet"
        if legacy_oof.is_file():
            oof_path = legacy_oof
    oof_df = load_oof_predictions(oof_path, config)

    feature_path = PROJECT_ROOT / out_cfg["feature_names_path"]
    feature_meta = json.loads(feature_path.read_text(encoding="utf-8")) if feature_path.is_file() else {}

    target_col = config["data"]["target_column"]
    y_oof = oof_df[target_col].to_numpy(dtype=int)
    p_oof = oof_df["best_tuned"].to_numpy(dtype=float)

    rt_cfg = config["evaluation"]["risk_tiering"]
    active_cap = max_manual_rate if max_manual_rate is not None else rt_cfg.get("max_manual_review_rate")
    costs = _extract_costs(config)
    default_t = float(config["evaluation"]["default_threshold"])

    sorted_index = _SortedCostIndex(y_oof, p_oof)

    # ==========================================================================
    # BƯỚC 1: CHỌN 1 NGƯỠNG ĐƠN TỐI ƯU t* (PHÂN LOẠI NHỊ PHÂN 0/1 THEO KAGGLE)
    # ==========================================================================
    oof_binary_clf, binary_grid_df, binary_refs = optimize_binary_threshold(
        y_oof, p_oof, config, sorted_index=sorted_index
    )
    t_binary = oof_binary_clf["threshold"]
    oof_clf_metrics = compute_classification_metrics(y_oof, p_oof, threshold=default_t)

    # Nạp model + tách 20% Hold-out Test cố định theo seed=42 để chấm điểm 1 lần
    X_dev, X_holdout, y_dev, y_holdout = split_data(
        pd.read_parquet(train_path), config, full_gold=full_gold
    )
    del X_dev, y_dev

    model = joblib.load(model_path)
    started = perf_counter()
    holdout_probs = model.predict_proba(X_holdout)[:, 1]
    holdout_predict_seconds = float(perf_counter() - started)

    member_probs, member_holdout_metrics = evaluate_holdout_members(
        model, X_holdout, y_holdout, threshold=default_t
    )
    holdout_clf_metrics = compute_classification_metrics(y_holdout, holdout_probs, threshold=default_t)
    holdout_clf_metrics["predict_seconds"] = holdout_predict_seconds
    holdout_binary_clf = compute_classification_metrics(y_holdout, holdout_probs, threshold=t_binary)
    holdout_binary_clf["selection_metric"] = oof_binary_clf["selection_metric"]

    # Xuất file submit Kaggle trên gold_test.parquet (48.744 hồ sơ) trước khi triển khai 3 tầng
    kaggle_summary = None
    test_path = PROJECT_ROOT / config["data"]["test_path"]
    if generate_submission and not test_path.is_file() and allow_r2_test_download:
        download_from_r2(f"gold/{test_path.name}", test_path)
    if generate_submission and test_path.is_file():
        prob_sub_path = PROJECT_ROOT / out_cfg.get("kaggle_submission_path", "data/exports/kaggle_submission.csv")
        bin_sub_path = PROJECT_ROOT / out_cfg.get(
            "kaggle_submission_binary_path", "data/exports/kaggle_submission_binary.csv"
        )
        sample_sub_path = PROJECT_ROOT / "data/raw/sample_submission.csv"
        kaggle_summary = generate_kaggle_submission(
            model,
            pd.read_parquet(test_path),
            config,
            binary_threshold=t_binary,
            prob_output_path=prob_sub_path,
            binary_output_path=bin_sub_path,
            sample_submission_path=sample_sub_path,
        )

    # ==========================================================================
    # BƯỚC 2: TỐI ƯU CẶP NGƯỠNG 3 TẦNG NGHIỆP VỤ (T1, T2) TRÊN OOF & ĐỘ NHẠY 2B
    # ==========================================================================
    grid_df = scan_three_tier_grid(y_oof, p_oof, config, sorted_index=sorted_index)
    selected_oof_policy, _ = optimize_three_tier_thresholds(
        y_oof, p_oof, config, max_manual_review_rate=active_cap, grid_df=grid_df
    )
    optimal_2tier_oof = optimize_two_tier_threshold(y_oof, p_oof, config, sorted_index=sorted_index)
    default_2tier_oof = summarize_tier_policy(y_oof, p_oof, default_t, default_t, costs)
    sensitivity_df = build_sensitivity_table(
        y_oof, p_oof, config, grid_df=grid_df, sorted_index=sorted_index
    )

    t1, t2 = selected_oof_policy["t1"], selected_oof_policy["t2"]
    holdout_3tier = summarize_tier_policy(y_holdout, holdout_probs, t1, t2, costs)
    holdout_opt_2tier = summarize_tier_policy(
        y_holdout, holdout_probs, optimal_2tier_oof["t1"], optimal_2tier_oof["t1"], costs
    )
    holdout_default_2tier = summarize_tier_policy(y_holdout, holdout_probs, default_t, default_t, costs)

    thresholds_payload = build_thresholds_payload(
        selected_oof_policy,
        optimal_2tier_oof,
        default_2tier_oof,
        config,
        feature_meta,
        active_cap,
        binary_oof_summary=oof_binary_clf,
    )
    thresholds_path = PROJECT_ROOT / out_cfg["thresholds_path"]
    write_json(thresholds_payload, thresholds_path)

    sensitivity_path = PROJECT_ROOT / out_cfg.get(
        "threshold_sensitivity_path", "data/exports/threshold_sensitivity.csv"
    )
    write_frame(sensitivity_df, sensitivity_path)

    fine_curve_payload = build_fine_capacity_curve(
        y_oof, p_oof, config, grid_df=grid_df, sorted_index=sorted_index
    )
    fine_policy_path = PROJECT_ROOT / "ml/configs/policy_sensitivity.json"
    write_json(fine_curve_payload, fine_policy_path)
    write_frame(
        pd.DataFrame(fine_curve_payload["curve"]),
        sensitivity_path.with_name("threshold_sensitivity_fine.csv"),
    )

    cost_saving_holdout = holdout_opt_2tier["total_cost"] - holdout_3tier["total_cost"]
    metrics_payload = {
        "model": feature_meta.get("best_model", type(model).__name__),
        "cv_run_id": feature_meta.get("cv_run_id"),
        "ensemble_weights": feature_meta.get("ensemble_weights"),
        "n_features": feature_meta.get("n_features"),
        "oof_development": {
            "classification": oof_clf_metrics,
            "binary_threshold": oof_binary_clf,
            "binary_references": binary_refs,
            "selected_3tier": selected_oof_policy,
            "optimal_2tier": optimal_2tier_oof,
            "default_2tier": default_2tier_oof,
        },
        "holdout_test": {
            "classification": holdout_clf_metrics,
            "binary_threshold": holdout_binary_clf,
            "member_classification": member_holdout_metrics,
            "selected_3tier": holdout_3tier,
            "optimal_2tier": holdout_opt_2tier,
            "default_2tier": holdout_default_2tier,
            "cost_saving_vs_opt_2tier": float(cost_saving_holdout),
            "cost_saving_vs_opt_2tier_pct": float(
                cost_saving_holdout / holdout_opt_2tier["total_cost"] * 100.0
            ) if holdout_opt_2tier["total_cost"] > 0 else 0.0,
        },
        "kaggle_submission": kaggle_summary,
        "policy_mode": thresholds_payload["policy_mode"],
        "max_manual_review_rate": thresholds_payload["max_manual_review_rate"],
        "binary_threshold": t_binary,
        "thresholds": {"t1": t1, "t2": t2},
    }
    metrics_path = PROJECT_ROOT / out_cfg["metrics_path"]
    write_json(metrics_payload, metrics_path)

    if generate_plots:
        figures_dir = PROJECT_ROOT / "data/exports/figures"
        plot_evaluation_figures(
            y_holdout.to_numpy(dtype=int),
            holdout_probs,
            member_probs,
            grid_df,
            sensitivity_df,
            selected_oof_policy,
            holdout_3tier,
            figures_dir,
        )
        plot_binary_threshold_figure(
            binary_grid_df,
            oof_binary_clf,
            holdout_clf_metrics,
            holdout_binary_clf,
            figures_dir,
        )
        plot_business_and_capacity_figures(
            holdout_3tier,
            holdout_opt_2tier,
            holdout_default_2tier,
            fine_curve_payload,
            figures_dir,
        )

    print(f"\n=== BƯỚC 1: CHỌN 1 NGƯỠNG ĐƠN t* (PHÂN LOẠI 0/1 KAGGLE) TRÊN OOF ({len(oof_df):,} HỒ SƠ) ===")
    print(
        f"Mốc tối ưu F1: t* = {binary_refs['best_f1']['t']:.3f} "
        f"(F1 = {binary_refs['best_f1']['f1']:.4f}, Precision = {binary_refs['best_f1']['precision']:.4f}, "
        f"Recall = {binary_refs['best_f1']['recall']:.4f})\n"
        f"Mốc đối chứng Youden's J: t_J = {binary_refs['best_youden_j']['t']:.3f} "
        f"(J = {binary_refs['best_youden_j']['youden_j']:.4f}, Recall = {binary_refs['best_youden_j']['recall']:.4f}, "
        f"Specificity = {binary_refs['best_youden_j']['specificity']:.4f})\n"
        f"-> Chốt t* = {t_binary:.3f} (theo {oof_binary_clf['selection_metric']}).\n"
        f"Hold-out Test ({len(y_holdout):,} hồ sơ) — So sánh t = 0.500 vs t* = {t_binary:.3f}:\n"
        f"  - Tại t = 0.500: Precision = {holdout_clf_metrics['precision']:.4f} | "
        f"Recall = {holdout_clf_metrics['recall']:.4f} | F1 = {holdout_clf_metrics['f1']:.4f} | "
        f"Báo dương = {holdout_clf_metrics['predicted_positive_count']:,} ({holdout_clf_metrics['predicted_positive_rate']*100:.2f}%)\n"
        f"  - Tại t* = {t_binary:.3f}: Precision = {holdout_binary_clf['precision']:.4f} | "
        f"Recall = {holdout_binary_clf['recall']:.4f} | F1 = {holdout_binary_clf['f1']:.4f} | "
        f"Báo dương = {holdout_binary_clf['predicted_positive_count']:,} ({holdout_binary_clf['predicted_positive_rate']*100:.2f}%)"
    )

    if kaggle_summary is not None:
        print(f"\n=== XUẤT FILE SUBMIT KAGGLE (gold_test: {kaggle_summary['n_rows']:,} HỒ SƠ) ===")
        print(
            f"1) Nộp chấm điểm ROC-AUC Kaggle (xác suất p): {kaggle_summary['prob_submission_path']}\n"
            f"   Phân phối p: min={kaggle_summary['prob_min']:.4f}, mean={kaggle_summary['prob_mean']:.4f}, "
            f"p50={kaggle_summary['prob_p50']:.4f}, p95={kaggle_summary['prob_p95']:.4f}, max={kaggle_summary['prob_max']:.4f}\n"
            f"2) Nhãn phân loại 0/1 theo t* = {t_binary:.3f}: {kaggle_summary['binary_submission_path']}\n"
            f"   Dự đoán TARGET=1: {kaggle_summary['predicted_positive_count_at_t']:,} / {kaggle_summary['n_rows']:,} "
            f"({kaggle_summary['predicted_positive_rate_at_t']*100:.2f}%) | Khớp sample_submission: {kaggle_summary['aligned_with_sample_submission']}"
        )

    print(f"\n=== BƯỚC 2: TỐI ƯU NGƯỠNG 3 TẦNG (T1, T2) & ĐỘ NHẠY CÔNG SUẤT TRÊN OOF ({len(oof_df):,} HỒ SƠ) ===")
    disp_cols = [
        "scenario", "feasible", "t1", "t2", "low_rate", "medium_rate",
        "high_rate", "avg_cost_per_app", "cost_saving_vs_opt_2tier_pct",
    ]
    print(sensitivity_df[disp_cols].to_string(index=False, float_format="{:.4f}".format))

    print(f"\n=== ĐÁNH GIÁ CUỐI CÙNG TRÊN HOLD-OUT TEST ({len(y_holdout):,} HỒ SƠ) ===")
    print(
        f"ROC-AUC = {holdout_clf_metrics['roc_auc']:.5f} | "
        f"PR-AUC = {holdout_clf_metrics['average_precision']:.5f} | "
        f"F1(@0.5) = {holdout_clf_metrics['f1']:.5f} | "
        f"F1(@t*={t_binary:.3f}) = {holdout_binary_clf['f1']:.5f} | "
        f"Thời gian suy luận = {holdout_predict_seconds:.3f}s"
    )
    for m_name, m_res in member_holdout_metrics.items():
        print(
            f"  - Thành viên {m_name}: ROC-AUC = {m_res['roc_auc']:.5f} | "
            f"PR-AUC = {m_res['average_precision']:.5f}"
        )
    print(
        f"Áp cặp ngưỡng (T1={t1:.3f}, T2={t2:.2f}) lên Hold-out:\n"
        f"  - LOW_RISK (AUTO_APPROVE):    {holdout_3tier['low_risk']['count']:>6} "
        f"({holdout_3tier['low_risk']['rate'] * 100:5.2f}%) | "
        f"Vỡ nợ thực tế = {holdout_3tier['low_risk']['default_rate'] * 100:5.2f}%\n"
        f"  - MEDIUM_RISK (MANUAL_REVIEW):{holdout_3tier['medium_risk']['count']:>6} "
        f"({holdout_3tier['medium_risk']['rate'] * 100:5.2f}%) | "
        f"Vỡ nợ thực tế = {holdout_3tier['medium_risk']['default_rate'] * 100:5.2f}%\n"
        f"  - HIGH_RISK (AUTO_REJECT):    {holdout_3tier['high_risk']['count']:>6} "
        f"({holdout_3tier['high_risk']['rate'] * 100:5.2f}%) | "
        f"Vỡ nợ thực tế = {holdout_3tier['high_risk']['default_rate'] * 100:5.2f}%\n"
        f"  - Tổng chi phí Hold-out: {holdout_3tier['total_cost']:,.1f} "
        f"(TB {holdout_3tier['avg_cost_per_app']:.4f}/hồ sơ; "
        f"giảm {metrics_payload['holdout_test']['cost_saving_vs_opt_2tier_pct']:.2f}% so với 2 tầng tối ưu)"
    )

    if upload:
        upload_to_r2(metrics_path, f"evaluations/{metrics_path.name}")
        upload_to_r2(sensitivity_path, f"evaluations/{sensitivity_path.name}")

    return metrics_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-manual-rate", type=float, default=None,
        help="Trần tỷ lệ hồ sơ vùng MANUAL_REVIEW khi chốt (T1, T2) (vd: 0.25)",
    )
    parser.add_argument("--no-plots", action="store_true", help="Không vẽ biểu đồ vào docs/figures/")
    parser.add_argument("--skip-submission", action="store_true", help="Bỏ qua bước xuất file submit Kaggle")
    parser.add_argument("--upload", action="store_true", help="Đẩy evaluation_metrics.json & sensitivity lên R2")
    args = parser.parse_args()
    if args.max_manual_rate is not None and not (0.0 < args.max_manual_rate <= 1.0):
        parser.error("--max-manual-rate phải trong khoảng (0, 1].")

    config = load_config()
    run_evaluation(
        config,
        max_manual_rate=args.max_manual_rate,
        generate_plots=not args.no_plots,
        generate_submission=not args.skip_submission,
        allow_r2_test_download=True,
        upload=args.upload,
    )


if __name__ == "__main__":
    main()
