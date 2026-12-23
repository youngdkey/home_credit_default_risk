"""Kiểm thử ngoại tuyến cho Gold Vòng 1, Vòng 2 và dữ liệu dự đoán.

- Kiểm tra khóa duy nhất, nhãn hợp lệ và sự tách biệt giữa các tập.
- Dùng dữ liệu giả để kiểm tra thống kê học lúc fit và cấu trúc đầu ra.
- Đưa ô thiếu và danh mục mới vào lúc dự đoán để phát hiện lỗi mã hóa.
"""
from decimal import Decimal
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.base import clone

from ml.src.preprocess import (
    DERIVED_NUMERIC_COLS, HISTORY_COLS, HISTORY_COUNTS, HISTORY_FLAG_COLS,
    _GOLD_FEATURES, _GOLD_V1, _GoldColumnTransformer,
    build_preprocessor, group_features, high_missing_report, load_config,
    split_data, validate_input_schema, validate_train_test_alignment,
)


@pytest.fixture
def cfg():
    loaded = load_config()
    # Tắt lọc cột toàn cục trong các test đơn vị kiểm tra cơ chế ColumnTransformer trên bảng giả lập.
    if "feature_selection" in loaded.get("preprocessing", {}):
        loaded["preprocessing"]["feature_selection"]["enabled"] = False
    return loaded


@pytest.fixture
def gold():
    # Dữ liệu sau Staging. CNT_CHILDREN vẫn là số đếm dù mẫu chỉ có 0 và 1.
    return pd.DataFrame({
        "SK_ID_CURR": [1, 2, 3, 4],
        "TARGET": [0, 1, 0, 0],
        "CNT_CHILDREN": [0, 1, 0, 1],
        "AMT_INCOME_TOTAL": [150000, 200000, None, 170000],
        "DAYS_EMPLOYED": [-1000, None, -2000, -1500],
        "IS_APP_EMPLOYED_ANOMALY": [0, 1, 0, 0],
        "FLAG_OWN_CAR": pd.array([1, 0, 1, None], dtype="Int64"),
        "OWN_CAR_AGE": [5, None, None, 2],
        "NAME_INCOME_TYPE": ["Working", "Pensioner", "Working", None],
        "BUR_LOAN_COUNT": pd.array([1, None, 3, 2], dtype="Int64"),
        "PREV_APPLICATION_COUNT": [1, 3, 2, 4],
        "CC_MEAN_BALANCE": [-100.0, None, 0.0, 500.0],
    })


def test_gold_columns_and_report(gold, cfg):
    groups = group_features(gold, cfg)
    assert "CNT_CHILDREN" in groups["numerical"]
    assert groups["binary"] == ["IS_APP_EMPLOYED_ANOMALY", "FLAG_OWN_CAR"]
    assert groups["categorical"] == ["NAME_INCOME_TYPE"]
    assert high_missing_report(gold, cfg).to_dict() == {"OWN_CAR_AGE": 0.5}
    assert "OWN_CAR_AGE" in gold


@pytest.mark.parametrize("model", ["random_forest", "logistic_regression"])
def test_all_history_fields_even_when_empty(cfg, model):
    # 13 cột từ 6 nguồn lịch sử trong Gold mở rộng.
    cols = [
        "BUR_LOAN_COUNT", "PREV_APPLICATION_COUNT", "BB_LOAN_COUNT", "BB_LOAN_MONTH_COUNT",
        "POS_CONTRACT_COUNT", "POS_CONTRACT_MONTH_COUNT", "CC_CONTRACT_COUNT",
        "CC_CONTRACT_MONTH_COUNT", "CC_MEAN_BALANCE", "INS_PERIOD_COUNT",
        "INS_PERIODS_WITH_PAYMENT", "INS_SCHEDULED_AMOUNT", "INS_PAID_AMOUNT",
    ]
    train = pd.DataFrame({col: [None, None] for col in cols})
    assert group_features(train, cfg)["numerical"] == cols
    p = build_preprocessor(train, cfg, model).fit(train)
    np.testing.assert_array_equal(p.transform(train)[0], [0] * 13 + [1] * 13)
    row = pd.DataFrame([[2] * len(cols)], columns=cols)
    np.testing.assert_array_equal(p.transform(row)[0], [2] * 13 + [0] * 13)


def test_scale_observed_balances_before_imputation(cfg):
    # 3 số dư thật có median 100 và IQR 200. Điền trước sẽ làm IQR tụt về 0.
    train = pd.DataFrame({"CC_MEAN_BALANCE": [-100, 100, 300] + [None] * 9})
    p = build_preprocessor(train, cfg, "logistic_regression").fit(train)
    valid = pd.DataFrame({"CC_MEAN_BALANCE": [300, None, 0, -100]})
    np.testing.assert_allclose(p.transform(valid), [[1, 0], [0, 1], [-0.5, 0], [-1, 0]])


def test_core_gold_and_new_missing(cfg):
    train = pd.DataFrame({"BUR_LOAN_COUNT": [1, 3], "PREV_APPLICATION_COUNT": [2, 4]})
    p = build_preprocessor(train, cfg, "random_forest").fit(train)
    row = pd.DataFrame({"BUR_LOAN_COUNT": [pd.NA], "PREV_APPLICATION_COUNT": [0]})
    np.testing.assert_array_equal(p.transform(row), [[2, 0]])


@pytest.mark.parametrize("model", ["logistic_regression", "random_forest", "lightgbm", "xgboost"])
def test_train_then_predict(gold, cfg, model):
    original = gold.copy(deep=True)
    processor = clone(build_preprocessor(gold, cfg, model))
    x = processor.fit_transform(gold)
    names = processor.get_feature_names_out().tolist()
    assert isinstance(x, np.ndarray) and x.shape == (4, len(set(names)))
    assert not any("TARGET" in n or "SK_ID_CURR" in n for n in names)
    assert not np.isinf(x).any()
    pd.testing.assert_frame_equal(gold, original)

    # Dự đoán hai hồ sơ, không kèm ID/nhãn. Giá trị cực lớn không được đổi median train.
    valid = gold.drop(columns=["TARGET", "SK_ID_CURR"]).iloc[:2].copy()
    valid["AMT_INCOME_TOTAL"] = [np.nan, 10**9]
    valid["NAME_INCOME_TYPE"] = ["Unseen", None]
    valid["PREV_APPLICATION_COUNT"] = np.nan  # chỉ thiếu lúc dự đoán
    valid["FLAG_OWN_CAR"] = None
    z = processor.transform(valid[valid.columns[::-1]])
    assert z.shape == (2, len(names)) and not np.isinf(z).any()
    assert names == processor.get_feature_names_out().tolist()
    result = pd.DataFrame(z, columns=names)

    if cfg["models"][model].get("keep_missing", False):
        # Nhánh Boosting: giữ nguyên NaN, mỗi biến gốc 1 cột, unseen category -> -1.
        assert len(names) == 10
        assert np.isnan(result.loc[0, "numerical__AMT_INCOME_TOTAL"])
        assert np.isnan(result.loc[0, "binary__FLAG_OWN_CAR"])
        assert result.loc[0, "categorical__NAME_INCOME_TYPE"] == -1.0
        assert np.isnan(result.loc[1, "categorical__NAME_INCOME_TYPE"])
        assert not any("missingindicator_" in n for n in names)
    else:
        assert np.isfinite(x).all() and np.isfinite(z).all()
        expected = 0 if cfg["models"][model]["use_scaler"] else 170000
        assert result.loc[0, "numerical__values__AMT_INCOME_TOTAL"] == expected
        assert result.loc[0, "numerical__missing__missingindicator_AMT_INCOME_TOTAL"] == 1
        assert result.loc[0, "binary__FLAG_OWN_CAR"] == 1
        assert result.filter(like="categorical__").iloc[0].sum() == 0
        assert result.loc[1, "categorical__NAME_INCOME_TYPE___MISSING__"] == 1
        assert not any("missingindicator_PREV_APPLICATION_COUNT" in n for n in names)

    saved = BytesIO()
    joblib.dump(processor, saved)
    saved.seek(0)
    np.testing.assert_array_equal(joblib.load(saved).transform(valid), z)


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA])
def test_api_missing_is_not_zero(gold, cfg, missing):
    train = gold[["BUR_LOAN_COUNT", "CC_MEAN_BALANCE", "FLAG_OWN_CAR", "NAME_INCOME_TYPE"]]
    p = build_preprocessor(train, cfg, "random_forest").fit(train)
    payload = pd.DataFrame([[missing, 0, missing, missing]], columns=train.columns)
    result = dict(zip(p.get_feature_names_out(), p.transform(payload)[0]))
    assert result["numerical__values__BUR_LOAN_COUNT"] == 2
    assert result["numerical__missing__missingindicator_BUR_LOAN_COUNT"] == 1
    assert result["numerical__values__CC_MEAN_BALANCE"] == 0
    assert result["numerical__missing__missingindicator_CC_MEAN_BALANCE"] == 0
    assert result["binary__FLAG_OWN_CAR"] == 1
    assert result["categorical__NAME_INCOME_TYPE___MISSING__"] == 1


@pytest.mark.parametrize("preserve", [True, False])
@pytest.mark.parametrize("indicator", [True, False])
def test_business_rules(gold, cfg, preserve, indicator):
    prep = cfg["preprocessing"]
    prep["numerical"]["add_indicator"] = indicator
    for key in prep["business_rules"]:
        prep["business_rules"][key] = preserve
    p = build_preprocessor(gold, cfg).fit(gold)
    names = p.get_feature_names_out().tolist()
    assert sum(n.endswith("__DAYS_EMPLOYED") for n in names) == 1
    assert ("binary__IS_APP_EMPLOYED_ANOMALY" in names) == preserve
    assert ("binary__FLAG_OWN_CAR" in names) == preserve
    for col, enabled in [("DAYS_EMPLOYED", not preserve), ("OWN_CAR_AGE", True),
                         ("BUR_LOAN_COUNT", preserve)]:
        matches = [i for i, n in enumerate(names) if n.endswith("missingindicator_" + col)]
        assert len(matches) == int(indicator and enabled)
        if matches:
            np.testing.assert_array_equal(p.transform(gold)[:, matches[0]], gold[col].isna())


def test_reject_invalid_features(gold, cfg):
    with pytest.raises(ValueError, match="FLAG_OWN_CAR"):
        group_features(gold.assign(FLAG_OWN_CAR=2), cfg)
    p = build_preprocessor(gold, cfg).fit(gold)
    with pytest.raises(ValueError, match="FLAG_OWN_CAR"):
        p.transform(gold.assign(FLAG_OWN_CAR="Y"))
    with pytest.raises(ValueError, match="365243"):
        p.transform(gold.assign(DAYS_EMPLOYED=365243))
    with pytest.raises(ValueError):
        build_preprocessor(gold[["TARGET", "SK_ID_CURR"]], cfg)
    with pytest.raises(ValueError):
        group_features(gold[["CNT_CHILDREN", "CNT_CHILDREN"]], cfg)
    with pytest.raises(ValueError):
        build_preprocessor(gold, cfg, "unknown")
    with pytest.raises(ValueError, match="SK_ID_PREV"):
        group_features(gold.assign(SK_ID_PREV=12), cfg)


@pytest.mark.parametrize("column", ["FLAG_OWN_CAR", "NAME_INCOME_TYPE", "BUR_LOAN_COUNT"])
def test_single_group_and_nullable_values(gold, cfg, column):
    frame = gold[[column]].copy()
    if column == "FLAG_OWN_CAR":
        frame[column] = frame[column].astype("boolean")
    if column == "NAME_INCOME_TYPE":
        frame[column] = frame[column].astype("category")
    p = build_preprocessor(frame, cfg).fit(frame)
    out = p.transform(pd.DataFrame({column: [pd.NA]}))
    assert isinstance(out, np.ndarray) and np.isfinite(out).all()
    assert out.shape == (1, len(p.get_feature_names_out()))


@pytest.mark.parametrize("section,key,value", [
    ("high_missing", "threshold", 1.2),
    ("numerical", "add_indicator", "false"),
    ("numerical", "deduplicate_indicators", "true"),
    ("numerical", "scaled_clip", -5.0),
    ("numerical", "scaled_clip", True),
    ("binary", "columns", "FLAG_OWN_CAR"),
    ("business_rules", "preserve_history_missing_flags", 1),
])
def test_config_errors(tmp_path, cfg, section, key, value):
    cfg["preprocessing"][section][key] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8-sig")
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_vong2_all_null_history_and_dedup_indicators(cfg):
    # Cả 50 cột lịch sử + 10 tỷ số khi toàn None (dtype object) vẫn thuộc numerical.
    all_num = sorted(HISTORY_COLS | DERIVED_NUMERIC_COLS)
    flags = sorted(HISTORY_FLAG_COLS)
    data = {col: [None, None, 1] for col in all_num}
    data["BUR_AMT_DEBT_SUM"] = [None, None, 1.5]
    data.update({flag: [0, 0, 1] for flag in flags})
    data.update({
        "APARTMENTS_AVG": [0.1, None, 0.2],
        "APARTMENTS_MODE": [0.1, None, 0.2],
        "APARTMENTS_MEDI": [0.1, None, 0.2],
    })
    df = pd.DataFrame(data)
    empty_batch = df.iloc[:2].copy()
    groups = group_features(empty_batch, cfg)
    assert set(all_num).issubset(groups["numerical"])
    assert groups["categorical"] == []
    assert set(flags) == set(groups["binary"])

    p = build_preprocessor(df, cfg, "random_forest").fit(df)
    names = p.get_feature_names_out().tolist()
    # Cột đã được phủ bởi HAS_*_HISTORY hoặc _AVG không sinh cờ thiếu trùng lặp.
    assert not any(n.endswith("missingindicator_BUR_LOAN_COUNT") for n in names)
    assert not any(n.endswith("missingindicator_APARTMENTS_MODE") for n in names)
    assert not any(n.endswith("missingindicator_APARTMENTS_MEDI") for n in names)
    # Cột có điều kiện NULL riêng (INS_PAID_AMOUNT, BUR_AMT_DEBT_SUM, _AVG) vẫn giữ cờ thiếu.
    assert any(n.endswith("missingindicator_INS_PAID_AMOUNT") for n in names)
    assert any(n.endswith("missingindicator_BUR_AMT_DEBT_SUM") for n in names)
    assert any(n.endswith("missingindicator_APARTMENTS_AVG") for n in names)

    # Nhánh Boosting giữ nguyên NaN nên 1 cột đầu vào = đúng 1 cột đầu ra.
    p_lgb = build_preprocessor(df, cfg, "lightgbm").fit(df)
    assert len(p_lgb.get_feature_names_out()) == df.shape[1]


def test_scaled_clip_only_affects_linear_branch(gold, cfg):
    p_lr = build_preprocessor(gold, cfg, "logistic_regression").fit(gold)
    p_lgb = build_preprocessor(gold, cfg, "lightgbm").fit(gold)
    extreme = gold.drop(columns=["SK_ID_CURR", "TARGET"]).iloc[:1].copy()
    extreme["AMT_INCOME_TOTAL"] = 10**9

    out_lr = pd.DataFrame(p_lr.transform(extreme), columns=p_lr.get_feature_names_out())
    out_lgb = pd.DataFrame(p_lgb.transform(extreme), columns=p_lgb.get_feature_names_out())
    assert out_lr.loc[0, "numerical__values__AMT_INCOME_TOTAL"] == 25.0
    assert out_lgb.loc[0, "numerical__AMT_INCOME_TOTAL"] == 10**9


def test_schema_validation_and_train_test_alignment(gold, cfg):
    # Chặn khóa cấm tùy chỉnh cả lúc fit lẫn lúc transform trên API/Test.
    cfg["data"]["schema_validation"]["forbidden_columns"].append("EXTRA_FORBIDDEN")
    with pytest.raises(ValueError, match="EXTRA_FORBIDDEN"):
        group_features(gold.assign(EXTRA_FORBIDDEN=1), cfg)
    p = clone(build_preprocessor(gold, cfg, "lightgbm")).fit(gold)
    with pytest.raises(ValueError, match="EXTRA_FORBIDDEN"):
        p.transform(gold.assign(EXTRA_FORBIDDEN=1))

    # Chặn kiểu dữ liệu sai lệch (Decimal, datetime, bool gán vào cột số, số gán vào cột chữ).
    with pytest.raises(TypeError, match="Decimal"):
        group_features(gold.assign(AMT_INCOME_TOTAL=Decimal("100.5")), cfg)
    with pytest.raises(TypeError, match="boolean"):
        p.transform(gold.assign(AMT_INCOME_TOTAL=True))
    with pytest.raises(TypeError, match="NAME_INCOME_TYPE"):
        p.transform(gold.assign(NAME_INCOME_TYPE=123))

    # Kiểm tra đối chiếu đồng nhất Train - Test.
    test_ok = gold.drop(columns=["TARGET"]).copy()
    validate_train_test_alignment(gold, test_ok, cfg)
    with pytest.raises(ValueError, match="Lệch đặc trưng"):
        validate_train_test_alignment(gold, test_ok.drop(columns=["OWN_CAR_AGE"]), cfg)
    with pytest.raises(ValueError, match="Thứ tự cột"):
        validate_train_test_alignment(gold, test_ok[test_ok.columns[::-1]], cfg)


@pytest.mark.parametrize("missing", [["EXT_SOURCE_1"], ["EXT_SOURCE_1", "PREV_REFUSED_RATIO"]])
def test_gold_v1_missing_application_column(cfg, missing):
    assert len(_GOLD_V1) == 141
    x = pd.DataFrame(index=[0], columns=sorted(_GOLD_V1))
    train, test = x.assign(SK_ID_CURR=1, TARGET=0), x.assign(SK_ID_CURR=2)
    validate_train_test_alignment(train, test, cfg)
    train, test = [df.drop(columns=missing) for df in (train, test)]
    with pytest.raises(ValueError, match="EXT_SOURCE_1"):
        validate_input_schema(train, cfg)
    with pytest.raises(ValueError, match="EXT_SOURCE_1"):
        validate_train_test_alignment(train, test, cfg)
    validate_train_test_alignment(train, test, cfg, full_gold=False)
    # Dù tắt kiểm tra tên, hai tập bàn giao vẫn phải có mã rời nhau.
    cfg["data"]["schema_validation"]["check_column_names"] = False
    with pytest.raises(ValueError, match="giao nhau"):
        validate_train_test_alignment(train, test.assign(SK_ID_CURR=1), cfg)


@pytest.fixture
def gold_pair(cfg):
    """Tạo hai bảng Gold V2 thu nhỏ với mã hồ sơ rời nhau."""
    cfg["data"].update(expected_train_rows=2, expected_test_rows=1)
    x = pd.DataFrame(index=[0, 1], columns=sorted(_GOLD_FEATURES))
    x[list(HISTORY_FLAG_COLS)] = 0
    return x.assign(SK_ID_CURR=[1, 2], TARGET=[0, 1]), x.iloc[:1].assign(SK_ID_CURR=3)


def test_explicit_gold_version(gold_pair, cfg):
    train, test = gold_pair
    validate_train_test_alignment(train, test, cfg, full_gold="v2")
    with pytest.raises(ValueError, match="v1"):
        validate_input_schema(train, cfg, full_gold="v1")
    extra = list(_GOLD_FEATURES - _GOLD_V1)
    v1_train, v1_test = train.drop(columns=extra), test.drop(columns=extra)
    validate_train_test_alignment(v1_train, v1_test, cfg, full_gold="v1")
    with pytest.raises(ValueError, match="Thiếu cột Gold"):
        validate_train_test_alignment(v1_train, v1_test, cfg, full_gold="v2")


@pytest.mark.parametrize("target", [None, -1, 2, "1"])
def test_reject_invalid_target(gold_pair, cfg, target):
    train, test = gold_pair
    with pytest.raises(ValueError, match="TARGET"):
        validate_train_test_alignment(train.assign(TARGET=target), test, cfg, full_gold=True)


def test_gold_handoff_requires_ids_and_target(gold_pair, cfg):
    train, test = gold_pair
    with pytest.raises(ValueError, match="SK_ID_CURR"):
        validate_train_test_alignment(train.drop(columns=["SK_ID_CURR", "TARGET"]),
                                      test.drop(columns="SK_ID_CURR"), cfg, full_gold=True)
    with pytest.raises(ValueError, match="TARGET"):
        validate_train_test_alignment(train.drop(columns="TARGET"), test, cfg, full_gold=True)
    with pytest.raises(ValueError, match="TARGET"):
        validate_train_test_alignment(train, test.assign(TARGET=0), cfg, full_gold=True)
    for key in (None, 1):
        with pytest.raises(ValueError, match="SK_ID_CURR"):
            validate_train_test_alignment(train.assign(SK_ID_CURR=key), test, cfg, full_gold=True)


@pytest.mark.parametrize("name", ["train", "test"])
def test_handoff_row_count(gold_pair, cfg, name):
    cfg["data"][f"expected_{name}_rows"] += 1
    with pytest.raises(ValueError, match=f"Gold {name}"):
        validate_train_test_alignment(*gold_pair, cfg, full_gold="v2")


@pytest.mark.parametrize("column", ["CNT_CHILDREN", "BUR_OVERDUE_LOAN_COUNT",
                                    "INS_PERIODS_WITH_PAYMENT", "AMT_REQ_CREDIT_BUREAU_YEAR"])
def test_independent_counts(cfg, column):
    validate_input_schema(pd.DataFrame({column: [0, 2.0, None]}), cfg)
    for value in (-1, 1.5):
        with pytest.raises(ValueError, match=column):
            validate_input_schema(pd.DataFrame({column: [value]}), cfg)


@pytest.mark.parametrize("model", ["random_forest", "xgboost"])
@pytest.mark.parametrize("flag,count", HISTORY_COUNTS.items())
def test_history_counts_and_inference(cfg, model, flag, count):
    train = pd.DataFrame({flag: [0, 0, 1], count: [None, None, 2]})
    processor = build_preprocessor(train, cfg, model).fit(train)
    for value in (0, -1, 1.5):
        with pytest.raises(ValueError, match=count):
            clone(processor).fit(train.assign(**{count: [None, None, value]}))
    for f, n in ((0, 4), (1, 0), (None, -1), (None, 1.5)):
        with pytest.raises(ValueError, match=count):
            processor.transform(pd.DataFrame({flag: [f], count: [n]}))
    rows = pd.DataFrame({flag: [None, None, 1, None], count: [4, 0, None, None]})
    original = rows.copy()
    index = list(processor.get_feature_names_out()).index(f"binary__{flag}")
    last = np.nan if cfg["models"][model].get("keep_missing", False) else 0
    np.testing.assert_allclose(processor.transform(rows)[:, index], [1, 0, 1, last], equal_nan=True)
    pd.testing.assert_frame_equal(rows, original)


def test_employment_anomaly_and_original_missing(cfg):
    frame = pd.DataFrame({"DAYS_EMPLOYED": [-100, None, None], "IS_APP_EMPLOYED_ANOMALY": [0, 1, 0]})
    with pytest.raises(ValueError, match="IS_APP_EMPLOYED_ANOMALY"):
        validate_input_schema(frame.assign(IS_APP_EMPLOYED_ANOMALY=1), cfg)
    with pytest.warns(UserWarning, match="DAYS_EMPLOYED"):
        processor = build_preprocessor(frame, cfg).fit(frame)
    index = list(processor.get_feature_names_out()).index("recovered__missingindicator_DAYS_EMPLOYED")
    np.testing.assert_array_equal(processor.transform(frame)[:, index], [0, 1, 1])


@pytest.mark.parametrize("dedup", [False, True])
def test_history_off_keeps_values_without_debt_indicators(cfg, dedup):
    cfg["preprocessing"]["business_rules"]["preserve_history_missing_flags"] = False
    cfg["preprocessing"]["numerical"]["deduplicate_indicators"] = dedup
    x = pd.DataFrame({"BUR_AMT_DEBT_SUM": [10, None], "GOLD_BUR_DEBT_INCOME_RATIO": [0.2, None]})
    p = build_preprocessor(x, cfg, "random_forest").fit(x)
    np.testing.assert_allclose(p.transform(x), [[10, 0.2], [10, 0.2]])


def test_transformer_without_schema(gold):
    p = _GoldColumnTransformer([("count", "passthrough", ["CNT_CHILDREN"])])
    np.testing.assert_array_equal(p.fit_transform(gold), gold[["CNT_CHILDREN"]])
    np.testing.assert_array_equal(p.transform(gold), gold[["CNT_CHILDREN"]])


@pytest.mark.parametrize("alias", ["target", "sk_id_curr", "TaRgEt"])
def test_reserved_alias_with_name_checks_off(cfg, alias):
    cfg["data"]["schema_validation"]["check_column_names"] = False
    with pytest.raises(ValueError, match=alias):
        group_features(pd.DataFrame({alias: [0, 1]}), cfg)


def test_history_missing_at_inference(cfg):
    x = pd.DataFrame({"HAS_BUREAU_HISTORY": [1, 1, 0], "BUR_LOAN_COUNT": [1, 3, None]})
    p = build_preprocessor(x, cfg, "random_forest").fit(x)
    row = x.iloc[:1].assign(HAS_BUREAU_HISTORY=None, BUR_LOAN_COUNT=None)
    with pytest.raises(ValueError, match="HAS_BUREAU_HISTORY"):
        clone(p).fit(row)
    np.testing.assert_array_equal(p.transform(row), [[2, 1]])


def test_recovered_indicator_uses_fit_mask(cfg):
    x = pd.DataFrame({"APARTMENTS_AVG": [None, 1, 2], "APARTMENTS_MODE": [1, None, 2]})
    with pytest.warns(UserWarning, match="APARTMENTS_MODE"):
        p = build_preprocessor(x, cfg).fit(x)
    j = list(p.get_feature_names_out()).index("recovered__missingindicator_APARTMENTS_MODE")
    np.testing.assert_array_equal(p.transform(x)[:, j], [0, 1, 0])
    np.testing.assert_array_equal(p.transform(x.fillna(0))[:, j], [0, 0, 0])


def test_split_data_stratified_and_preserves_index(cfg):
    df = pd.DataFrame({
        "SK_ID_CURR": list(range(100, 120)),
        "TARGET": [1] * 4 + [0] * 16,
        "AMT_INCOME_TOTAL": [100000 + i * 1000 for i in range(20)],
        "NAME_INCOME_TYPE": ["Working" if i % 2 == 0 else "Pensioner" for i in range(20)],
    })
    X_train, X_test, y_train, y_test = split_data(df, cfg)
    assert len(X_train) == 16 and len(X_test) == 4
    assert y_train.sum() == 3 and y_test.sum() == 1
    assert set(X_train.columns) == {"AMT_INCOME_TOTAL", "NAME_INCOME_TYPE"}
    assert X_train.index.name == "SK_ID_CURR" and X_test.index.name == "SK_ID_CURR"
    assert set(X_train.index).isdisjoint(X_test.index)
    assert X_train.index.equals(y_train.index) and X_test.index.equals(y_test.index)

    for model in ("logistic_regression", "xgboost"):
        pipe = build_preprocessor(X_train, cfg, model).fit(X_train)
        assert pipe.transform(X_test).shape[0] == 4

    with pytest.raises(ValueError, match="SK_ID_CURR"):
        split_data(df.assign(SK_ID_CURR=1), cfg)
    with pytest.raises(ValueError, match="TARGET"):
        split_data(df.drop(columns="TARGET"), cfg)


@pytest.mark.parametrize("model", ["lightgbm", "xgboost"])
def test_ordinal_missing_first_seen_at_inference(cfg, model):
    # Fold này có đầy đủ loại thu nhập nhưng thiếu toàn bộ loại hợp đồng.
    train = pd.DataFrame({
        "NAME_INCOME_TYPE": ["Working", "Pensioner"],
        "NAME_CONTRACT_TYPE": [None, None],
    })
    processor = build_preprocessor(train, cfg, model).fit(train)
    rows = pd.DataFrame({
        "NAME_INCOME_TYPE": pd.Series([None, np.nan, pd.NA, "Unseen", "Working"], dtype=object),
        "NAME_CONTRACT_TYPE": ["Cash loans", None, None, None, None],
    })
    # Giá trị thiếu giữ NaN, chỉ danh mục chưa học mới nhận -1.
    expected = [
        [np.nan, -1], [np.nan, np.nan], [np.nan, np.nan], [-1, np.nan], [1, np.nan],
    ]
    np.testing.assert_array_equal(processor.transform(rows), expected)


def test_fast_text_check_and_boosting_keeps_nan_and_ordinal(cfg):
    df = pd.DataFrame({
        "AMT_INCOME_TOTAL": [100.0, None, 300.0],
        "FLAG_OWN_CAR": [1, 0, None],
        "NAME_INCOME_TYPE": pd.Categorical(["Working", "Pensioner", None]),
    })
    for model in ("lightgbm", "xgboost"):
        p = build_preprocessor(df, cfg, model).fit(df)
        out = p.transform(pd.DataFrame({
            "AMT_INCOME_TOTAL": [None, 200.0],
            "FLAG_OWN_CAR": [None, 1],
            "NAME_INCOME_TYPE": ["Unseen", None],
        }))
        assert p.get_feature_names_out().tolist() == [
            "numerical__AMT_INCOME_TOTAL",
            "categorical__NAME_INCOME_TYPE",
            "binary__FLAG_OWN_CAR",
        ]
        assert np.isnan(out[0, 0]) and np.isnan(out[0, 2])
        assert out[0, 1] == -1.0 and np.isnan(out[1, 1])

    bad_cat = df.assign(NAME_INCOME_TYPE=pd.Categorical([1, 2, 3]))
    with pytest.raises(TypeError, match="NAME_INCOME_TYPE"):
        group_features(bad_cat, cfg)
    bad_obj = df.assign(NAME_INCOME_TYPE=pd.Series(["Working", 123, None], dtype=object))
    with pytest.raises(TypeError, match="NAME_INCOME_TYPE"):
        group_features(bad_obj, cfg)


def test_feature_selection_drop_and_keep_modes(gold, cfg):
    cfg_drop = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_drop["preprocessing"]["feature_selection"] = {
        "enabled": True,
        "mode": "drop",
        "drop_columns": ["OWN_CAR_AGE", "IS_APP_EMPLOYED_ANOMALY"],
        "keep_columns": [],
    }
    p_drop = build_preprocessor(gold, cfg_drop, "xgboost").fit(gold)
    names_drop = p_drop.get_feature_names_out().tolist()
    assert not any(n.endswith("__OWN_CAR_AGE") or n.endswith("__IS_APP_EMPLOYED_ANOMALY") for n in names_drop)
    assert p_drop.transform(gold.drop(columns=["TARGET", "SK_ID_CURR"])).shape[1] == len(names_drop)

    cfg_keep = yaml.safe_load(yaml.safe_dump(cfg))
    cfg_keep["preprocessing"]["feature_selection"] = {
        "enabled": True,
        "mode": "keep",
        "drop_columns": [],
        "keep_columns": ["AMT_INCOME_TOTAL", "NAME_INCOME_TYPE"],
    }
    p_keep = build_preprocessor(gold, cfg_keep, "logistic_regression").fit(gold)
    names_keep = p_keep.get_feature_names_out().tolist()
    assert any("AMT_INCOME_TOTAL" in n for n in names_keep)
    assert any("NAME_INCOME_TYPE" in n for n in names_keep)
    assert not any("BUR_LOAN_COUNT" in n or "FLAG_OWN_CAR" in n for n in names_keep)


def test_default_config_pruned_132_enabled():
    real_cfg = load_config()
    fs = real_cfg["preprocessing"]["feature_selection"]
    assert fs["enabled"] is True
    assert fs["mode"] == "drop"
    assert len(fs["drop_columns"]) == 55
