"""Kiểm tra dữ liệu Gold và xây dựng pipeline tiền xử lý cho từng fold.

- Kiểm tra khóa hồ sơ và tách TARGET trước khi chia tập theo tỷ lệ nhãn.
- Chỉ fit bộ tiền xử lý trên phần huấn luyện của từng fold để tránh rò rỉ.
- Khi dự đoán, phân biệt ô thiếu với danh mục mới ở nhánh mã hóa ordinal.
"""
from copy import deepcopy
from functools import partial
from numbers import Real
from pathlib import Path
from warnings import warn

import numpy as np
import pandas as pd
import yaml
from pandas.api import types as pt
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, RobustScaler

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "model_config.yaml"

# Các cờ 0/1 không mang tiền tố FLAG_ (6 cờ độ phủ lịch sử Gold Vòng 2 + 8 cờ Staging).
HISTORY_COUNTS = {
    "HAS_BUREAU_HISTORY": "BUR_LOAN_COUNT",
    "HAS_PREVIOUS_HISTORY": "PREV_APPLICATION_COUNT",
    "HAS_BUREAU_BALANCE_HISTORY": "BB_LOAN_COUNT",
    "HAS_POS_HISTORY": "POS_CONTRACT_COUNT",
    "HAS_CREDIT_CARD_HISTORY": "CC_CONTRACT_COUNT",
    "HAS_INSTALLMENTS_HISTORY": "INS_PERIOD_COUNT",
}
HISTORY_FLAG_COLS = set(HISTORY_COUNTS)
BINARY_COLS = HISTORY_FLAG_COLS | {
    "IS_APP_EMPLOYED_ANOMALY", "EMERGENCYSTATE_MODE", "REG_REGION_NOT_LIVE_REGION",
    "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION", "REG_CITY_NOT_LIVE_CITY",
    "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY",
}

# 1. Schema theo dbt_home_credit/macros/gold.sql. Chỉ khai báo tên, không đọc dữ liệu.
_CORE_HISTORY = {
    "BUR_LOAN_COUNT", "BUR_ACTIVE_RATIO", "BUR_DAYS_CREDIT_MAX", "BUR_OVERDUE_LOAN_COUNT",
    "BUR_AMT_DEBT_SUM", "PREV_APPLICATION_COUNT", "PREV_APPROVED_RATIO", "PREV_REFUSED_RATIO",
    "PREV_AMT_CREDIT_MEAN", "PREV_DAYS_DECISION_MAX",
}
HISTORY_COLS = _CORE_HISTORY | {
    "BUR_ACTIVE_COUNT", "BUR_CLOSED_COUNT", "BUR_DAYS_CREDIT_MEAN", "BUR_PROLONG_SUM",
    "BUR_AMT_CREDIT_SUM", "PREV_APPROVED_COUNT", "PREV_REFUSED_COUNT",
    "PREV_CREDIT_APP_RATIO_MEAN", "PREV_AMT_ANNUITY_MEAN", "PREV_CNT_PAYMENT_MEAN",
    "BB_LOAN_COUNT", "BB_LOAN_MONTH_COUNT", "BB_DPD_MONTH_COUNT",
    "BB_DPD_MONTH_RATIO", "BB_CLOSED_MONTH_RATIO", "BB_WORST_STATUS",
    "POS_CONTRACT_COUNT", "POS_CONTRACT_MONTH_COUNT", "POS_DPD_MONTH_COUNT",
    "POS_DPD_DEF_MONTH_COUNT", "POS_DPD_MAX", "POS_COMPLETED_CONTRACT_COUNT",
    "CC_CONTRACT_COUNT", "CC_CONTRACT_MONTH_COUNT", "CC_MEAN_BALANCE",
    "CC_MAX_BALANCE", "CC_UTILIZATION_MEAN", "CC_DRAWINGS_MEAN",
    "CC_PAYMENT_MIN_RATIO_MEAN", "CC_DPD_MONTH_COUNT",
    "INS_PERIOD_COUNT", "INS_PERIODS_WITH_PAYMENT", "INS_SCHEDULED_AMOUNT",
    "INS_PAID_AMOUNT", "INS_LATE_PERIOD_COUNT", "INS_LATE_PERIOD_RATIO",
    "INS_DAYS_PAST_DUE_MAX", "INS_UNDERPAID_PERIOD_COUNT",
    "INS_UNDERPAID_PERIOD_RATIO", "INS_PAYMENT_RATIO",
}

# 10 chỉ số tài chính tính tại tầng Gold (luôn là biến định lượng).
DERIVED_NUMERIC_COLS = {
    "APP_CREDIT_INCOME_RATIO", "APP_ANNUITY_INCOME_RATIO", "APP_CREDIT_TERM",
    "APP_GOODS_CREDIT_RATIO", "APP_INCOME_PER_PERSON", "APP_EMPLOYED_BIRTH_RATIO",
    "APP_EXT_SOURCE_MEAN", "APP_EXT_SOURCE_MIN", "APP_EXT_SOURCE_MAX",
    "GOLD_BUR_DEBT_INCOME_RATIO",
}

_HOUSING_PREFIXES = (
    "APARTMENTS", "BASEMENTAREA", "YEARS_BEGINEXPLUATATION", "YEARS_BUILD",
    "COMMONAREA", "ELEVATORS", "ENTRANCES", "FLOORSMAX", "FLOORSMIN",
    "LANDAREA", "LIVINGAPARTMENTS", "LIVINGAREA", "NONLIVINGAPARTMENTS", "NONLIVINGAREA",
)
DEFAULT_FORBIDDEN_COLS = ("SK_ID_PREV", "SK_ID_BUREAU")

_CATEGORICAL = {
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_TYPE_SUITE", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
    "WEEKDAY_APPR_PROCESS_START", "ORGANIZATION_TYPE", "FONDKAPREMONT_MODE",
    "HOUSETYPE_MODE", "WALLSMATERIAL_MODE",
}
_BINARY = BINARY_COLS | {
    "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "FLAG_MOBIL", "FLAG_EMP_PHONE",
    "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL",
    *(f"FLAG_DOCUMENT_{i}" for i in range(2, 22)),
}
_NUMERIC = HISTORY_COLS | DERIVED_NUMERIC_COLS | {
    "CNT_CHILDREN", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
    "REGION_POPULATION_RELATIVE", "DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH", "OWN_CAR_AGE", "CNT_FAM_MEMBERS", "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY", "HOUR_APPR_PROCESS_START", "TOTALAREA_MODE",
    "DAYS_LAST_PHONE_CHANGE", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    *(f"{p}_{s}" for p in _HOUSING_PREFIXES for s in ("AVG", "MODE", "MEDI")),
    *(f"{k}_{n}_CNT_SOCIAL_CIRCLE" for k in ("OBS", "DEF") for n in (30, 60)),
    *(f"AMT_REQ_CREDIT_BUREAU_{s}" for s in ("HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR")),
}
_GOLD_FEATURES = _NUMERIC | _CATEGORICAL | _BINARY
_GOLD_ADDED = HISTORY_COLS | DERIVED_NUMERIC_COLS | HISTORY_FLAG_COLS
_APPLICATION = _GOLD_FEATURES - _GOLD_ADDED
_V1_ADDED = _CORE_HISTORY | DERIVED_NUMERIC_COLS
_GOLD_V1 = _APPLICATION | _V1_ADDED
_GOLD_VERSIONS = {"v1": _GOLD_V1, "v2": _GOLD_FEATURES}
_COUNTS = {
    c for c in _NUMERIC if c.endswith(("_COUNT", "_CNT_SOCIAL_CIRCLE"))
    or c.startswith(("CNT_", "AMT_REQ_CREDIT_BUREAU_"))
} | {"BUR_PROLONG_SUM", "INS_PERIODS_WITH_PAYMENT"}

# Chỉ bỏ cờ thiếu nếu cột đại diện có mặt và cùng trạng thái thiếu trên fold fit.
COVERED_MISSING_BY = {
    **{c: "HAS_BUREAU_HISTORY" for c in (
        "BUR_LOAN_COUNT", "BUR_ACTIVE_COUNT", "BUR_CLOSED_COUNT", "BUR_ACTIVE_RATIO",
        "BUR_DAYS_CREDIT_MAX", "BUR_DAYS_CREDIT_MEAN", "BUR_OVERDUE_LOAN_COUNT", "BUR_PROLONG_SUM",
    )},
    **{c: "HAS_PREVIOUS_HISTORY" for c in (
        "PREV_APPLICATION_COUNT", "PREV_APPROVED_COUNT", "PREV_REFUSED_COUNT",
        "PREV_APPROVED_RATIO", "PREV_REFUSED_RATIO", "PREV_AMT_CREDIT_MEAN", "PREV_DAYS_DECISION_MAX",
    )},
    **{c: "HAS_BUREAU_BALANCE_HISTORY" for c in (
        "BB_LOAN_COUNT", "BB_LOAN_MONTH_COUNT", "BB_DPD_MONTH_COUNT",
    )},
    **{c: "HAS_POS_HISTORY" for c in (
        "POS_CONTRACT_COUNT", "POS_CONTRACT_MONTH_COUNT", "POS_DPD_MONTH_COUNT",
        "POS_DPD_DEF_MONTH_COUNT", "POS_DPD_MAX", "POS_COMPLETED_CONTRACT_COUNT",
    )},
    **{c: "HAS_CREDIT_CARD_HISTORY" for c in (
        "CC_CONTRACT_COUNT", "CC_CONTRACT_MONTH_COUNT", "CC_MEAN_BALANCE",
        "CC_MAX_BALANCE", "CC_DRAWINGS_MEAN", "CC_DPD_MONTH_COUNT",
    )},
    **{c: "HAS_INSTALLMENTS_HISTORY" for c in (
        "INS_PERIOD_COUNT", "INS_PERIODS_WITH_PAYMENT", "INS_SCHEDULED_AMOUNT",
    )},
    "BB_WORST_STATUS": "BB_DPD_MONTH_RATIO",
    "INS_LATE_PERIOD_RATIO": "INS_LATE_PERIOD_COUNT",
    "INS_DAYS_PAST_DUE_MAX": "INS_LATE_PERIOD_COUNT",
    "INS_UNDERPAID_PERIOD_RATIO": "INS_UNDERPAID_PERIOD_COUNT",
    **{f"{p}_{s}": f"{p}_AVG" for p in _HOUSING_PREFIXES for s in ("MODE", "MEDI")},
    **{f"AMT_REQ_CREDIT_BUREAU_{s}": "AMT_REQ_CREDIT_BUREAU_HOUR"
       for s in ("DAY", "WEEK", "MON", "QRT", "YEAR")},
    **{c: "OBS_30_CNT_SOCIAL_CIRCLE" for c in (
        "DEF_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE", "DEF_60_CNT_SOCIAL_CIRCLE",
    )},
    "APP_EMPLOYED_BIRTH_RATIO": "IS_APP_EMPLOYED_ANOMALY",
    "APP_GOODS_CREDIT_RATIO": "AMT_GOODS_PRICE",
    "APP_ANNUITY_INCOME_RATIO": "AMT_ANNUITY",
    "APP_CREDIT_TERM": "AMT_ANNUITY",
    "APP_INCOME_PER_PERSON": "CNT_FAM_MEMBERS",
    "APP_EXT_SOURCE_MIN": "APP_EXT_SOURCE_MEAN",
    "APP_EXT_SOURCE_MAX": "APP_EXT_SOURCE_MEAN",
    "GOLD_BUR_DEBT_INCOME_RATIO": "BUR_AMT_DEBT_SUM",
}
# 2. Kiểm tra YAML trước khi tạo bất kỳ pipeline nào.
def _section(parent, name, keys=()):
    section = parent.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Thiếu hoặc sai cấu trúc nhóm {name}.")
    for key in keys:
        if key not in section:
            raise ValueError(f"Thiếu khóa {name}.{key}")
    return section


def _names(names, key):
    if (not isinstance(names, list)
            or any(not isinstance(n, str) or not n or n != n.strip() for n in names)
            or len(names) != len({n.upper() for n in names})):
        raise ValueError(f"{key} cần danh sách tên cột hợp lệ, không trùng hoặc rỗng.")


def _bools(section, keys, path):
    for key in keys:
        if key in section and not isinstance(section[key], bool):
            raise ValueError(f"{path}.{key} cần true/false.")


def _options(section, name, **options):
    for field, allowed in options.items():
        if field not in section or section[field] not in allowed:
            raise ValueError(f"{name}.{field} chỉ hỗ trợ {allowed}.")


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Đọc YAML. Các cờ bổ sung phải được khai báo rõ và không đè lên cột đã biết."""
    with Path(path).open(encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError("YAML phải chứa các nhóm cấu hình.")
    data = _section(config, "data", ("id_column", "target_column"))
    ids = [data["id_column"], data["target_column"]]
    _names(ids, "ID và TARGET")
    project = config.get("project", {})
    if "random_state" in project and (isinstance(project["random_state"], bool)
                                      or not isinstance(project["random_state"], int)):
        raise ValueError("project.random_state phải là số nguyên.")
    if "split" in config:
        split = _section(config, "split", ("test_size", "shuffle", "stratify"))
        _bools(split, ("shuffle", "stratify"), "split")
        if type(split["test_size"]) not in (int, float) or not 0 < split["test_size"] < 1:
            raise ValueError("split.test_size phải trong (0, 1).")
        if split["stratify"] and not split["shuffle"]:
            raise ValueError("split.stratify=true yêu cầu split.shuffle=true.")
    schema = data.get("schema_validation", {})
    if not isinstance(schema, dict):
        raise ValueError("data.schema_validation phải là một mapping.")
    _bools(schema, ("enabled", "check_column_names", "check_data_types",
                    "check_train_test_alignment"), "schema_validation")
    forbidden = schema.get("forbidden_columns", list(DEFAULT_FORBIDDEN_COLS))
    _names(forbidden, "schema_validation.forbidden_columns")
    if schema.get("enabled", True) and not forbidden:
        raise ValueError("schema_validation.forbidden_columns không được để trống.")

    prep = _section(config, "preprocessing")
    num = _section(prep, "numerical", ("add_indicator",))
    _options(num, "numerical", imputer=("median", "mean", "most_frequent"), scaler=("robust",))
    _bools(num, ("add_indicator", "deduplicate_indicators"), "numerical")
    clip = num.get("scaled_clip")
    if clip is not None and (type(clip) not in (float, int) or not np.isfinite(clip) or clip <= 0):
        raise ValueError("numerical.scaled_clip phải là số dương hữu hạn hoặc null.")

    cat = _section(prep, "categorical", ("fill_value",))
    _options(cat, "categorical", imputer=("constant", "most_frequent"), encoder=("onehot", "ordinal"),
             handle_unknown=("ignore", "error", "infrequent_if_exist"))
    if not isinstance(cat["fill_value"], str) or not cat["fill_value"]:
        raise ValueError("categorical.fill_value cần một chuỗi khác rỗng.")
    binary = _section(prep, "binary")
    _options(binary, "binary", imputer=("most_frequent",), encoder=(None,), scaler=(None,))
    columns = binary.get("columns", [])
    _names(columns, "binary.columns")
    reserved = _NUMERIC | _CATEGORICAL | {n.upper() for n in ids + forbidden}
    conflicts = [n for n in columns if n.upper() in reserved]
    if conflicts:
        raise ValueError(f"binary.columns trùng cột ID, nhãn, khóa cấm, biến số hoặc chữ: {conflicts}")

    report = _section(prep, "high_missing", ("threshold",))
    _options(report, "high_missing", action=("report_only",))
    if type(report["threshold"]) not in (int, float) or not 0 <= report["threshold"] <= 1:
        raise ValueError("high_missing.threshold phải trong [0, 1].")
    _options(_section(prep, "outliers"), "outliers", method=("none",))
    rules = _section(prep, "business_rules", ("preserve_employed_anomaly_flag",))
    _bools(rules, ("preserve_employed_anomaly_flag", "preserve_car_ownership_flag",
                   "preserve_history_missing_flags"), "business_rules")
    if "feature_selection" in prep:
        fs = _section(prep, "feature_selection")
        _bools(fs, ("enabled",), "preprocessing.feature_selection")
        if "mode" in fs:
            _options(fs, "preprocessing.feature_selection", mode=("drop", "keep"))
        for key in ("drop_columns", "keep_columns"):
            if key in fs:
                _names(fs[key], f"preprocessing.feature_selection.{key}")
    models = _section(config, "models")
    for name in models:
        keys = ("enabled", "use_scaler")
        section = _section(models, name, keys)
        _bools(section, (*keys, "keep_missing"), f"models.{name}")
        if section.get("keep_missing") and section["use_scaler"]:
            raise ValueError(f"models.{name} không thể bật đồng thời keep_missing và use_scaler.")
        if "categorical_encoder" in section and section["categorical_encoder"] not in ("onehot", "ordinal"):
            raise ValueError(f"models.{name}.categorical_encoder chỉ hỗ trợ ('onehot', 'ordinal').")
    if not any(m["enabled"] for m in models.values()):
        raise ValueError("Cần bật ít nhất một mô hình.")
    return config


# 3. Phân biệt nghiệm thu Gold, tập con dùng cho thí nghiệm và dữ liệu dự đoán.
def _schema(config):
    return config["data"].get("schema_validation", {})


def _enabled(config, option):
    schema = _schema(config)
    return schema.get("enabled", True) and schema.get(option, True)


def _looks_like_gold(features):
    """Nhận diện bảng Gold theo các nhóm cột chung của hai vòng."""
    return (_APPLICATION <= features or _V1_ADDED <= features
            or bool(features & _APPLICATION) and (
                _CORE_HISTORY <= features or DERIVED_NUMERIC_COLS <= features))


def _check_names(frame, config, full_gold):
    """Kiểm tra tên cột và danh sách đặc trưng theo phiên bản Gold yêu cầu."""
    if full_gold is not None and not isinstance(full_gold, bool) and full_gold not in _GOLD_VERSIONS:
        raise ValueError("full_gold cần là None, True, False, 'v1' hoặc 'v2'.")
    data = config["data"]
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dữ liệu đầu vào phải là pandas.DataFrame.")
    if len(frame) == 0:
        raise ValueError("Dữ liệu đầu vào rỗng (0 dòng).")
    if not frame.columns.is_unique:
        raise ValueError("Tên cột bị trùng.")
    if not all(isinstance(c, str) for c in frame):
        raise TypeError("Tên cột phải là chuỗi.")
    reserved = {data["id_column"], data["target_column"]}
    features = set(frame) - reserved
    # Không để biến thể của ID hoặc nhãn lọt vào X khi cho phép cột mới.
    protected = {c.upper() for c in reserved}
    aliases = sorted(c for c in features if c.strip().upper() in protected)
    if aliases:
        raise ValueError(f"Tên cột trùng ID hoặc nhãn sau khi chuẩn hóa: {aliases}")
    schema = _schema(config)
    if schema.get("enabled", True):
        forbidden = {c.upper() for c in schema.get("forbidden_columns", DEFAULT_FORBIDDEN_COLS)}
        banned = [c for c in frame if c.upper() in forbidden]
        if banned:
            raise ValueError(f"Gold còn khóa phụ bị cấm: {banned}")
    if not full_gold and not _enabled(config, "check_column_names"):
        return
    if any(not c or c != c.strip() for c in frame):
        raise ValueError("Tên cột rỗng hoặc dư khoảng trắng.")
    extra = features - _GOLD_FEATURES - set(config["preprocessing"]["binary"].get("columns", []))
    if extra:
        raise ValueError(f"Cột ngoài schema Gold: {sorted(extra)}")

    core = features & _GOLD_FEATURES
    if full_gold is None:
        full_gold = _looks_like_gold(core)
    if full_gold:
        expected = _GOLD_VERSIONS.get(full_gold, _GOLD_V1 if core <= _GOLD_V1 else _GOLD_FEATURES)
        if core - expected:
            raise ValueError(f"Cột ngoài phiên bản Gold {full_gold}: {sorted(core - expected)}")
        if expected - core:
            raise ValueError(f"Thiếu cột Gold: {sorted(expected - core)}")


def _check_text(s):
    if isinstance(s.dtype, pd.StringDtype):
        return
    if isinstance(s.dtype, pd.CategoricalDtype):
        for value in s.cat.categories:
            if not isinstance(value, str):
                raise TypeError(f"{s.name} cần chuỗi, nhận {type(value).__name__}.")
        return
    if pt.infer_dtype(s, skipna=True) in {"string", "empty"}:
        return
    for value in s.dropna():
        if not isinstance(value, str):
            raise TypeError(f"{s.name} cần chuỗi, nhận {type(value).__name__}.")


def _check_binary(s):
    if not s.dropna().isin([0, 1]).all():
        raise ValueError(f"{s.name} chỉ nhận 0, 1 hoặc giá trị thiếu.")


def _check_number(s):
    if pt.is_bool_dtype(s):
        raise TypeError(f"Biến định lượng {s.name} không nhận kiểu boolean.")
    if pt.is_numeric_dtype(s):
        if pt.is_float_dtype(s) and np.isinf(s).any():
            raise ValueError(f"{s.name} chứa giá trị vô cực.")
        return
    # Cột JSON có thể toàn None hoặc lẫn giá trị sai sau dòng thứ 100.
    for v in s.dropna():
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real):
            raise TypeError(f"{s.name} cần số, nhận {type(v).__name__}.")
        if not np.isfinite(v):
            raise ValueError(f"{s.name} chứa giá trị vô cực.")


def _group(s, flags):
    col = s.name
    if col in _NUMERIC:
        return "numerical"
    if col in _CATEGORICAL:
        return "categorical"
    if col in flags or col.startswith(("FLAG_", "HAS_")) or pt.is_bool_dtype(s):
        return "binary"
    # Chỉ suy luận cho cột mở rộng. Không biến một cột số toàn NULL của Gold thành chuỗi.
    if pt.is_numeric_dtype(s) or pt.infer_dtype(s, skipna=True) in {"integer", "floating", "mixed-integer-float"}:
        return "numerical"
    return "categorical"


def _validate_counts(df, *, inference):
    """Kiểm tra số đếm nguyên, không âm và số bản ghi nguồn dương khi có lịch sử."""
    for col in _COUNTS.intersection(df.columns):
        values = pd.to_numeric(df[col], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        minimum = 1 if not inference and col in HISTORY_COUNTS.values() else 0
        observed = values[~np.isnan(values)]
        if (observed < minimum).any() or (observed != np.floor(observed)).any():
            raise ValueError(f"{col} phải là số nguyên từ {minimum} trở lên hoặc NULL.")


def _validate_employment(df):
    """Đối chiếu ngày làm việc với cờ mã giả do Staging tạo."""
    if "DAYS_EMPLOYED" not in df:
        return
    days = df["DAYS_EMPLOYED"]
    if days.eq(365243).any():
        raise ValueError("Staging phải đổi DAYS_EMPLOYED = 365243 thành NULL và giữ cờ.")
    if "IS_APP_EMPLOYED_ANOMALY" in df:
        flag = df["IS_APP_EMPLOYED_ANOMALY"]
        if (flag.eq(1) & days.notna()).any():
            raise ValueError("IS_APP_EMPLOYED_ANOMALY = 1 yêu cầu DAYS_EMPLOYED là NULL.")


def _validate_history(df, *, inference=False):
    """Đối chiếu các cờ lịch sử với số bản ghi của từng nguồn."""
    for flag, count in HISTORY_COUNTS.items():
        if flag not in df:
            continue
        f = pd.to_numeric(df[flag], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        if not inference and np.isnan(f).any():
            raise ValueError(f"{flag} không được thiếu khi fit hoặc nghiệm thu Gold.")
        if count not in df:
            continue
        # Không dùng errors='coerce': giá trị sai không được biến thành khoản vay thiếu.
        n = pd.to_numeric(df[count], errors="raise").to_numpy(dtype=float, na_value=np.nan)
        if inference:
            bad = ((f == 0) & (n > 0)) | ((f == 1) & (n == 0))
        else:
            bad = (f == 1) != ~np.isnan(n)
        if bad.any():
            raise ValueError(f"{flag} và {count} không nhất quán ở {int(bad.sum())} dòng.")


def _infer_history_flags(df):
    """Suy ra cờ lịch sử còn trống từ số đếm quan sát được khi dự đoán."""
    updates = {}
    for flag, count in HISTORY_COUNTS.items():
        if flag not in df or count not in df:
            continue
        missing = df[flag].isna() & df[count].notna()
        if missing.any():
            values = pd.to_numeric(df[flag], errors="raise").astype(float)
            values.loc[missing] = df.loc[missing, count].gt(0).astype(float)
            updates[flag] = values
    return df.assign(**updates) if updates else df


def _inspect(df, config, *, full_gold=False, inference=False):
    _check_names(df, config, full_gold)
    data = config["data"]
    flags = _BINARY.union(config["preprocessing"]["binary"].get("columns", []))
    checks = {"binary": _check_binary, "numerical": _check_number, "categorical": _check_text}
    groups = {"numerical": [], "categorical": [], "binary": []}
    check_types = _enabled(config, "check_data_types")
    for col, s in df.items():
        if col in (data["id_column"], data["target_column"]):
            continue
        kind = _group(s, flags)
        if check_types:
            if pt.is_datetime64_any_dtype(s) or pt.is_timedelta64_dtype(s) or pt.is_complex_dtype(s):
                raise TypeError(f"Cột {col} có kiểu không hỗ trợ ({s.dtype}).")
            checks[kind](s)
        groups[kind].append(col)
    if check_types:
        _validate_counts(df, inference=inference)
        _validate_employment(df)
        _validate_history(df, inference=inference)
    return groups


def validate_input_schema(df, config, *, full_gold=None):
    """Kiểm tra đặc trưng theo 'v1', 'v2', True (đủ một vòng), False (tập con) hoặc None (tự nhận diện)."""
    _inspect(df, config, full_gold=full_gold)


def _validate_handoff(train, test, data, *, check_rows):
    """Kiểm tra mã hồ sơ, nhãn và kích thước của hai bảng bàn giao."""
    key, target = data["id_column"], data["target_column"]
    if key not in train or key not in test or target not in train:
        raise ValueError(f"Cặp Gold cần {key} ở cả hai tập và {target} ở Train.")
    for frame in (train, test):
        if frame[key].isna().any() or not frame[key].is_unique:
            raise ValueError(f"{key} bị thiếu hoặc trùng.")
    if train[key].isin(test[key]).any():
        raise ValueError(f"Train và Test có {key} giao nhau.")
    labels = [data.get("negative_label", 0), data.get("positive_label", 1)]
    if train[target].isna().any() or not train[target].isin(labels).all():
        raise ValueError(f"{target} chỉ nhận {labels} và không được thiếu.")
    if check_rows:
        for name, frame in (("train", train), ("test", test)):
            expected = data.get(f"expected_{name}_rows")
            if expected is not None and len(frame) != expected:
                raise ValueError(f"Gold {name} cần {expected} dòng, nhận {len(frame)}.")


def validate_train_test_alignment(train_df, test_df, config, *, full_gold=None):
    """Đối chiếu hai bảng Gold. True, 'v1' hoặc 'v2' kiểm tra cả số dòng bàn giao."""
    train_groups = _inspect(train_df, config, full_gold=full_gold)
    test_groups = _inspect(test_df, config, full_gold=full_gold)
    if not _enabled(config, "check_train_test_alignment"):
        return
    key, target = config["data"]["id_column"], config["data"]["target_column"]
    if target in test_df:
        raise ValueError(f"Gold Test không được chứa {target}.")
    left, right = [[c for c in frame if c not in (key, target)] for frame in (train_df, test_df)]
    if set(left) != set(right):
        raise ValueError(f"Lệch đặc trưng Train/Test: {sorted(set(left) ^ set(right))}")
    if left != right:
        raise ValueError("Thứ tự cột đặc trưng giữa Train và Test không đồng nhất.")
    if train_groups != test_groups:
        raise ValueError("Nhóm kiểu dữ liệu giữa Train và Test không đồng nhất.")
    if full_gold or (full_gold is None and _looks_like_gold(set(left))):
        _validate_handoff(train_df, test_df, config["data"], check_rows=bool(full_gold))


def split_data(
    df: pd.DataFrame,
    config: dict,
    *,
    full_gold=None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Tách ID, nhãn TARGET và chia 80/20 Stratified trước khi fit Pipeline."""
    _inspect(df, config, full_gold=full_gold)
    data = config["data"]
    key, target = data["id_column"], data["target_column"]
    if target not in df:
        raise ValueError(f"Dữ liệu huấn luyện cần cột nhãn {target}.")
    labels = [data.get("negative_label", 0), data.get("positive_label", 1)]
    if df[target].isna().any() or not df[target].isin(labels).all():
        raise ValueError(f"{target} chỉ nhận {labels} và không được thiếu.")

    if key in df:
        if df[key].isna().any() or not df[key].is_unique:
            raise ValueError(f"{key} bị thiếu hoặc trùng.")
        work = df.set_index(key)
    elif df.index.name == key:
        if df.index.isna().any() or not df.index.is_unique:
            raise ValueError(f"{key} bị thiếu hoặc trùng.")
        work = df
    else:
        raise ValueError(f"Thiếu cột định danh {key}.")

    X = work.drop(columns=[target])
    y = work[target].astype(int)
    split = _section(config, "split", ("test_size", "shuffle", "stratify"))
    random_state = config.get("project", {}).get("random_state")
    stratify = y if split["stratify"] else None
    return train_test_split(
        X,
        y,
        test_size=split["test_size"],
        random_state=random_state,
        shuffle=split["shuffle"],
        stratify=stratify,
    )


def group_features(df, config):
    """Giữ thứ tự cột, chấp nhận tập con sau split_data kể cả khi ID là index."""
    return _inspect(df, config)


def high_missing_report(df, config, *, full_gold=None):
    """Báo cáo trên phần train, không xóa cột. Truyền False khi thử một tập con."""
    groups = _inspect(df, config, full_gold=full_gold)
    rates = pd.Series({c: df[c].isna().mean() for cols in groups.values() for c in cols}, dtype=float)
    return rates[rates >= config["preprocessing"]["high_missing"]["threshold"]].sort_values(ascending=False)


# 4. Ba nhánh sklearn. Chỉ học thống kê khi Pipeline.fit trên phần train của fold.
def _float_values(frame):
    # Với dtype object, pandas có thể ép pd.NA sang float trước khi thay na_value.
    if not all(pt.is_numeric_dtype(dtype) for dtype in frame.dtypes):
        frame = frame.apply(pd.to_numeric, errors="raise")
    return frame.to_numpy(dtype=float, na_value=np.nan)


def _normalize_numbers(frame):
    for _, s in frame.items():
        if not pt.is_numeric_dtype(s) or pt.is_bool_dtype(s):
            _check_number(s)
    if "DAYS_EMPLOYED" in frame and frame["DAYS_EMPLOYED"].eq(365243).any():
        raise ValueError("Staging phải đổi DAYS_EMPLOYED = 365243 thành NULL và giữ cờ.")
    return _float_values(frame)


def _normalize_categories(frame):
    for _, s in frame.items():
        _check_text(s)
    return frame.to_numpy(dtype=object, copy=True, na_value=np.nan)


def _binary_values(frame):
    for _, s in frame.items():
        _check_binary(s)
    return _float_values(frame)


class _GoldRobustScaler(RobustScaler):
    """Fold toàn NULL dùng tâm 0, thang đo 1. Nhánh cờ vẫn thấy NULL gốc."""

    def fit(self, X, y=None):
        empty = np.isnan(X).all(axis=0)
        if empty.any():
            X = X.copy()
            X[:, empty] = 0
        return super().fit(X, y)


class _GoldOrdinalEncoder(OrdinalEncoder):
    """Giữ NaN ngay cả khi cột trong fold huấn luyện có đủ dữ liệu."""

    def transform(self, X):
        # OrdinalEncoder có thể coi NaN xuất hiện lần đầu là danh mục lạ (-1).
        missing = pd.isna(X)
        encoded = super().transform(X)
        encoded[missing] = np.nan
        return encoded


def _transform(fn, **kwargs):
    return FunctionTransformer(fn, kw_args=kwargs, feature_names_out="one-to-one")


def build_numerical_pipeline(config, use_scaler=True, *, add_indicator=None, keep_missing=False):
    if keep_missing:
        if use_scaler:
            raise ValueError("Không hỗ trợ use_scaler=True khi keep_missing=True.")
        return Pipeline([("normalize", _transform(_normalize_numbers))])
    num = config["preprocessing"]["numerical"]
    steps = []
    if use_scaler:
        if num["scaler"] != "robust":
            raise ValueError("Hiện chỉ hỗ trợ scaler: robust.")
        # Học IQR trước khi điền median để các cột thiếu nhiều không bị co IQR về 0.
        steps.append(("scaler", _GoldRobustScaler()))
        limit = num.get("scaled_clip")
        if limit is not None:
            steps.append(("clip", _transform(np.clip, a_min=-limit, a_max=limit)))
    steps.append(("imputer", SimpleImputer(strategy=num["imputer"], keep_empty_features=True)))
    if add_indicator is None:
        add_indicator = num["add_indicator"]
    if add_indicator:
        steps = [("combined", FeatureUnion([
            ("values", Pipeline(steps)),
            ("missing", MissingIndicator(error_on_new=False)),
        ]))]
    return Pipeline([("normalize", _transform(_normalize_numbers)), *steps])


def build_categorical_pipeline(config, encoder=None):
    cat = config["preprocessing"]["categorical"]
    encoder = encoder or cat["encoder"]
    if encoder == "onehot":
        return Pipeline([
            ("normalize", _transform(_normalize_categories)),
            ("imputer", SimpleImputer(strategy=cat["imputer"], fill_value=cat["fill_value"],
                                      keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown=cat["handle_unknown"])),
        ])
    if encoder == "ordinal":
        # Giữ nguyên NaN cho cây Boosting; nhãn lạ khi suy luận gán -1.
        return Pipeline([
            ("normalize", _transform(_normalize_categories)),
            ("encoder", _GoldOrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=np.nan,
            )),
        ])
    raise ValueError("Hiện chỉ hỗ trợ encoder: ('onehot', 'ordinal').")


def build_binary_pipeline(config, *, keep_missing=False):
    binary = config["preprocessing"]["binary"]
    _options(binary, "binary", imputer=("most_frequent",), encoder=(None,), scaler=(None,))
    if keep_missing:
        return Pipeline([("validate", _transform(_binary_values))])
    return Pipeline([
        ("validate", _transform(_binary_values)),
        ("imputer", SimpleImputer(strategy=binary["imputer"], keep_empty_features=True)),
    ])


# 5. Chọn cờ thiếu. Một bảng đối chiếu duy nhất quyết định cả bỏ lẫn khôi phục cờ.
def _indicator_plan(numbers, flags, prep):
    num, rules = prep["numerical"], prep["business_rules"]
    plain = set()
    if "IS_APP_EMPLOYED_ANOMALY" in flags:
        plain.add("DAYS_EMPLOYED")
    if not rules.get("preserve_history_missing_flags", True):
        # Tỷ lệ dẫn xuất cũng mang trạng thái thiếu của dư nợ Bureau.
        plain.update(HISTORY_COLS | {"GOLD_BUR_DEBT_INCOME_RATIO"})
    pairs = {}
    if num["add_indicator"] and "DAYS_EMPLOYED" in plain and "DAYS_EMPLOYED" in numbers:
        pairs["DAYS_EMPLOYED"] = "IS_APP_EMPLOYED_ANOMALY"
    if num["add_indicator"] and num.get("deduplicate_indicators", False):
        active = set(numbers) | set(flags)
        for col in numbers:
            if col in plain:
                continue
            cover = COVERED_MISSING_BY.get(col)
            if col == "APP_EMPLOYED_BIRTH_RATIO" and cover not in active:
                cover = "DAYS_EMPLOYED"
            if cover in active and cover not in plain:
                pairs[col] = cover
    return plain | pairs.keys(), pairs


def _uncovered_indicators(frame, *, pairs):
    """Selector của ColumnTransformer chạy lúc fit, không chọn lại cờ khi transform."""
    keep = []
    for col, cover in pairs.items():
        missing = frame[col].isna()
        if not missing.any():
            continue
        if cover in HISTORY_FLAG_COLS:
            reference = frame[cover].eq(0)
        elif cover == "IS_APP_EMPLOYED_ANOMALY":
            reference = frame[cover].eq(1)
        else:
            reference = frame[cover].isna()
        if missing.ne(reference).fillna(True).any():
            keep.append(col)
    if keep:
        warn(f"Trạng thái thiếu khác cột đại diện, giữ cờ riêng cho {keep}.", UserWarning, stacklevel=2)
    return keep


class _GoldColumnTransformer(ColumnTransformer):
    """fit() của ColumnTransformer gọi fit_transform(). Dự đoán không học lại quy tắc."""

    def __init__(self, transformers, *, remainder="drop", sparse_threshold=0.0, schema_config=None):
        self.schema_config = schema_config
        super().__init__(transformers, remainder=remainder, sparse_threshold=sparse_threshold)

    def fit_transform(self, X, y=None, **params):
        if self.schema_config is not None:
            _inspect(X, self.schema_config)
        return super().fit_transform(X, y=y, **params)

    def transform(self, X, **params):
        if self.schema_config is not None:
            _inspect(X, self.schema_config, inference=True)
            X = _infer_history_flags(X)
        return super().transform(X, **params)


def build_preprocessor(df, config, model_name="logistic_regression") -> ColumnTransformer:
    """Lắp pipeline chưa fit cho đúng tập cột đang thí nghiệm, tách ID và TARGET."""
    model = config["models"].get(model_name)
    if not model or not model["enabled"]:
        raise ValueError(f"Mô hình không tồn tại hoặc chưa bật: {model_name}")
    prep = config["preprocessing"]
    _options(prep["outliers"], "outliers", method=("none",))
    _options(prep["high_missing"], "high_missing", action=("report_only",))
    groups = group_features(df, config)
    rules = prep["business_rules"]
    removed = set()
    if not rules.get("preserve_car_ownership_flag", True):
        removed.add("FLAG_OWN_CAR")
    if not rules["preserve_employed_anomaly_flag"]:
        removed.add("IS_APP_EMPLOYED_ANOMALY")
    if not rules.get("preserve_history_missing_flags", True):
        removed.update(HISTORY_FLAG_COLS)
    flags = [c for c in groups["binary"] if c not in removed]
    numbers = groups["numerical"]
    cats = groups["categorical"]
    fs = prep.get("feature_selection", {})
    if fs.get("enabled", False):
        mode = fs.get("mode", "drop")
        if mode == "drop":
            dropped = set(fs.get("drop_columns", []))
            keep_fn = lambda col: col not in dropped
        elif mode == "keep":
            kept = set(fs.get("keep_columns", []))
            keep_fn = lambda col: col in kept
        else:
            raise ValueError("preprocessing.feature_selection.mode chỉ hỗ trợ ('drop', 'keep').")
        numbers = [c for c in numbers if keep_fn(c)]
        cats = [c for c in cats if keep_fn(c)]
        flags = [c for c in flags if keep_fn(c)]
    keep_missing = model.get("keep_missing", False)
    cat_encoder = model.get("categorical_encoder") or prep["categorical"]["encoder"]

    parts = []
    if keep_missing:
        if numbers:
            parts.append(("numerical", build_numerical_pipeline(
                config, model["use_scaler"], keep_missing=True), numbers))
    else:
        plain, pairs = _indicator_plan(numbers, flags, prep)
        for name, no_flag in (("numerical_plain", True), ("numerical", False)):
            cols = [c for c in numbers if (c in plain) == no_flag]
            if cols:
                add = prep["numerical"]["add_indicator"] and not no_flag
                pipe = build_numerical_pipeline(config, model["use_scaler"], add_indicator=add)
                parts.append((name, pipe, cols))
    if cats:
        parts.append(("categorical", build_categorical_pipeline(config, encoder=cat_encoder), cats))
    if flags:
        parts.append(("binary", build_binary_pipeline(config, keep_missing=keep_missing), flags))
    if not keep_missing and pairs:
        recovered = Pipeline([
            ("normalize", _transform(_normalize_numbers)),
            ("missing", MissingIndicator(error_on_new=False)),
        ])
        parts.append(("recovered", recovered, partial(_uncovered_indicators, pairs=pairs)))
    if not parts:
        raise ValueError("Không còn đặc trưng sau khi loại ID, TARGET và các cờ đã tắt.")

    snapshot = deepcopy({"data": config["data"], "preprocessing": {"binary": prep["binary"]}})
    return _GoldColumnTransformer(parts, schema_config=snapshot)


def _self_test():
    """Thử ngoại tuyến, không ghi tệp và không cần Parquet."""
    config = load_config()
    train = pd.DataFrame({
        "BUR_LOAN_COUNT": [1, 3, None], "HAS_BUREAU_HISTORY": [1, 1, 0],
        "CC_MEAN_BALANCE": [-100, 0, None], "NAME_INCOME_TYPE": ["Working", "Pensioner", None],
        "DAYS_EMPLOYED": [-1000, None, -2000], "IS_APP_EMPLOYED_ANOMALY": [0, 1, 0],
    }).rename_axis(config["data"]["id_column"])
    valid = train.assign(BUR_LOAN_COUNT=[None, 0, None], HAS_BUREAU_HISTORY=[None, 0, 1],
                         NAME_INCOME_TYPE="Unseen")
    for name, settings in config["models"].items():
        if settings["enabled"]:
            processor = build_preprocessor(train, config, name)
            x = processor.fit_transform(train)
            z = processor.transform(valid)
            names = processor.get_feature_names_out()
            assert x.shape == z.shape == (3, len(set(names)))
            assert not np.isinf(x).any() and not np.isinf(z).any()
            if not settings.get("keep_missing", False):
                assert np.isfinite(x).all() and np.isfinite(z).all()
            print(f"PASS - {name}: train {x.shape}, inference {z.shape}")
    print("PASS - Preprocessing")


if __name__ == "__main__":
    _self_test()

