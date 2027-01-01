"""Kiểm định dữ liệu Gold Parquet thật & hàm nạp api.database.load_lookup().
- Phủ 2 mảng repo gốc chưa kiểm thử:
  1. Toàn bộ 307.511 dòng Train & 48.744 dòng Test trên Gold Parquet thật (PyArrow + DuckDB).
  2. Unit test api.database.load_lookup() (chặn TARGET, khóa bảng, guard --update, 7 case xấu).
"""

from pathlib import Path
from unittest.mock import MagicMock

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.types as pat
import pytest

from api import database as db
from ml.src import preprocess as prep
from src.preprocessing import export_data as exp

ROOT = Path(__file__).resolve().parents[1]


def _resolve_gold_path(filename: str) -> Path:
    nested = ROOT / "data" / "exports" / "gold" / filename
    return nested if nested.is_file() else ROOT / "data" / "exports" / filename


GOLD_TRAIN_PATH = _resolve_gold_path("gold_train.parquet")
GOLD_TEST_PATH = _resolve_gold_path("gold_test.parquet")
API_SAMPLE_IDS = (100001, 100005, 100107)
_HAS_GOLD_PARQUET = GOLD_TRAIN_PATH.is_file() and GOLD_TEST_PATH.is_file()

# 18 bất biến miền/tỷ lệ đối chiếu trực tiếp dbt_home_credit/tests/check_gold_features.sql.
_DBT_DOMAIN_VIOLATION_SQL = """
    BUR_ACTIVE_RATIO NOT BETWEEN 0 AND 1
    OR PREV_APPROVED_RATIO NOT BETWEEN 0 AND 1
    OR PREV_REFUSED_RATIO NOT BETWEEN 0 AND 1
    OR BUR_ACTIVE_COUNT + BUR_CLOSED_COUNT > BUR_LOAN_COUNT
    OR PREV_APPROVED_COUNT + PREV_REFUSED_COUNT > PREV_APPLICATION_COUNT
    OR BB_DPD_MONTH_COUNT > BB_LOAN_MONTH_COUNT
    OR BB_DPD_MONTH_RATIO NOT BETWEEN 0 AND 1
    OR BB_CLOSED_MONTH_RATIO NOT BETWEEN 0 AND 1
    OR BB_WORST_STATUS NOT BETWEEN 0 AND 5
    OR POS_COMPLETED_CONTRACT_COUNT > POS_CONTRACT_COUNT
    OR POS_DPD_MONTH_COUNT > POS_CONTRACT_MONTH_COUNT
    OR POS_DPD_DEF_MONTH_COUNT > POS_CONTRACT_MONTH_COUNT
    OR CC_DPD_MONTH_COUNT > CC_CONTRACT_MONTH_COUNT
    OR INS_PERIODS_WITH_PAYMENT > INS_PERIOD_COUNT
    OR INS_LATE_PERIOD_COUNT + INS_UNDERPAID_PERIOD_COUNT > INS_PERIODS_WITH_PAYMENT
    OR INS_LATE_PERIOD_RATIO NOT BETWEEN 0 AND 1
    OR INS_UNDERPAID_PERIOD_RATIO NOT BETWEEN 0 AND 1
    OR INS_PAYMENT_RATIO IS DISTINCT FROM INS_PAID_AMOUNT / NULLIF(INS_SCHEDULED_AMOUNT, 0)
"""


def _write_table(path: Path, data: dict) -> Path:
    pq.write_table(pa.table(data), path)
    return path


# =============================================================================
# 1. Kiểm định hạt dữ liệu, khóa, schema & bất biến nghiệp vụ trên Gold thật
# =============================================================================

@pytest.mark.skipif(not _HAS_GOLD_PARQUET, reason="Chưa có cặp gold_train/gold_test.parquet cục bộ")
def test_real_gold_grain_uniqueness_sorted_and_disjoint():
    forbidden_upper = {"SK_ID_PREV", "SK_ID_BUREAU"}
    for kind, path in (("train", GOLD_TRAIN_PATH), ("test", GOLD_TEST_PATH)):
        names = list(pq.ParquetFile(path).schema_arrow.names)
        assert len(names) == len(set(names)), f"Cột trùng ở {kind}"
        assert not (forbidden_upper & {c.upper() for c in names}), f"Khóa phụ bị cấm ở {kind}"

    # Dùng kết nối in-memory + fetchall() để tương thích DuckDB 2.x.
    with duckdb.connect(":memory:") as con:
        for kind, path in (("train", GOLD_TRAIN_PATH), ("test", GOLD_TEST_PATH)):
            p = str(path)
            n_rows, n_unique, n_null_id, min_id = con.execute(
                """
                SELECT count(*), count(DISTINCT SK_ID_CURR),
                       count(*) FILTER (WHERE SK_ID_CURR IS NULL),
                       min(SK_ID_CURR)
                FROM read_parquet(?)
                """,
                [p],
            ).fetchall()[0]
            assert (n_rows, n_unique, n_null_id) == (exp.ROWS[kind], exp.ROWS[kind], 0)
            assert min_id is not None and min_id > 0

            unsorted = con.execute(
                """
                SELECT count(*) FILTER (WHERE prev_id IS NOT NULL AND SK_ID_CURR <= prev_id)
                FROM (SELECT SK_ID_CURR, lag(SK_ID_CURR) OVER () AS prev_id FROM read_parquet(?))
                """,
                [p],
            ).fetchall()[0][0]
            assert unsorted == 0, f"SK_ID_CURR chưa sắp xếp tăng chặt ở {kind}"

        overlap = con.execute(
            """
            SELECT count(*) FROM read_parquet(?) t
            INNER JOIN read_parquet(?) s USING (SK_ID_CURR)
            """,
            [str(GOLD_TRAIN_PATH), str(GOLD_TEST_PATH)],
        ).fetchall()[0][0]
        assert overlap == 0, f"Train/Test trùng SK_ID_CURR: {overlap}"


@pytest.mark.skipif(not _HAS_GOLD_PARQUET, reason="Chưa có cặp gold_train/gold_test.parquet cục bộ")
def test_real_gold_schema_alignment_and_no_decimal():
    train_pf = pq.ParquetFile(GOLD_TRAIN_PATH)
    test_pf = pq.ParquetFile(GOLD_TEST_PATH)
    train_cols = list(train_pf.schema_arrow.names)
    test_cols = list(test_pf.schema_arrow.names)

    assert len(train_cols) == 189
    assert len(test_cols) == 188
    assert "TARGET" in train_cols and "TARGET" not in test_cols
    assert [c for c in train_cols if c != "TARGET"] == test_cols
    assert set(test_cols) - {"SK_ID_CURR"} == prep._GOLD_FEATURES
    assert not any(pat.is_decimal(f.type) for f in train_pf.schema_arrow)
    assert not any(pat.is_decimal(f.type) for f in test_pf.schema_arrow)


@pytest.mark.skipif(not _HAS_GOLD_PARQUET, reason="Chưa có cặp gold_train/gold_test.parquet cục bộ")
def test_real_gold_train_target_distribution():
    with duckdb.connect(":memory:") as con:
        rows = con.execute(
            "SELECT TARGET, count(*) FROM read_parquet(?) GROUP BY TARGET ORDER BY TARGET",
            [str(GOLD_TRAIN_PATH)],
        ).fetchall()
    dist = dict(rows)
    assert set(dist) == {0, 1}
    total = dist[0] + dist[1]
    assert total == 307_511
    pos_rate = dist[1] / total
    assert 0.07 <= pos_rate <= 0.09


# =============================================================================
# 1b. Kiểm định quy tắc làm sạch & 18 bất biến nghiệp vụ trên Gold thật
# =============================================================================

@pytest.mark.skipif(not _HAS_GOLD_PARQUET, reason="Chưa có cặp gold_train/gold_test.parquet cục bộ")
@pytest.mark.parametrize("kind,path", [("train", GOLD_TRAIN_PATH), ("test", GOLD_TEST_PATH)])
def test_real_gold_cleaning_and_history_flags(kind, path):
    flag_sql = " OR ".join(
        f'"{flag}" IS NULL OR "{flag}" NOT IN (0, 1) '
        f'OR "{flag}" IS DISTINCT FROM ("{cnt}" IS NOT NULL)::INTEGER'
        for flag, cnt in exp.HISTORY_FLAGS.items()
    )
    with duckdb.connect(":memory:") as con:
        emp_bad = con.execute(
            """
            SELECT count(*) FILTER (
                WHERE DAYS_EMPLOYED = 365243
                   OR IS_APP_EMPLOYED_ANOMALY IS NULL
                   OR IS_APP_EMPLOYED_ANOMALY NOT IN (0, 1)
                   OR (IS_APP_EMPLOYED_ANOMALY = 1 AND DAYS_EMPLOYED IS NOT NULL)
            ) FROM read_parquet(?)
            """,
            [str(path)],
        ).fetchall()[0][0]
        flag_bad = con.execute(
            f"SELECT count(*) FROM read_parquet(?) WHERE {flag_sql}", [str(path)]
        ).fetchall()[0][0]
    assert emp_bad == 0, f"Vi phạm làm sạch DAYS_EMPLOYED ở {kind}: {emp_bad}"
    assert flag_bad == 0, f"Vi phạm cờ HAS_*_HISTORY ở {kind}: {flag_bad}"


@pytest.mark.skipif(not _HAS_GOLD_PARQUET, reason="Chưa có cặp gold_train/gold_test.parquet cục bộ")
@pytest.mark.parametrize("kind,path", [("train", GOLD_TRAIN_PATH), ("test", GOLD_TEST_PATH)])
def test_real_gold_derived_expressions_invariants_and_non_constant(kind, path):
    expr_sql = " OR ".join(
        f'("{col}" IS DISTINCT FROM ({expr}) OR NOT isfinite("{col}"))'
        for col, expr in exp.GOLD_EXPRESSIONS.items()
    )
    added_cols = sorted(
        {c for cols in exp.HISTORIES.values() for c in cols}
        | set(exp.GOLD_EXPRESSIONS)
        | set(exp.HISTORY_FLAGS)
    )
    const_sql = ", ".join(f'min("{col}") IS NOT DISTINCT FROM max("{col}")' for col in added_cols)

    with duckdb.connect(":memory:") as con:
        bad_expr = con.execute(
            f"SELECT count(*) FROM read_parquet(?) WHERE {expr_sql}", [str(path)]
        ).fetchall()[0][0]
        bad_dom = con.execute(
            f"SELECT count(*) FROM read_parquet(?) WHERE {_DBT_DOMAIN_VIOLATION_SQL}", [str(path)]
        ).fetchall()[0][0]
        const_flags = con.execute(
            f"SELECT {const_sql} FROM read_parquet(?)", [str(path)]
        ).fetchall()[0]

    const_cols = [col for col, is_const in zip(added_cols, const_flags) if is_const]
    assert bad_expr == 0, f"Sai công thức/vô cực ở GOLD_EXPRESSIONS ({kind}): {bad_expr}"
    assert bad_dom == 0, f"Vi phạm bất biến miền check_gold_features.sql ({kind}): {bad_dom}"
    assert const_cols == [], f"Cột bổ sung bị hằng/rỗng ({kind}): {const_cols}"


# =============================================================================
# 2. Hợp đồng bàn giao Gold → tầng Serving (load_lookup & 3 mã mẫu API)
# =============================================================================

def test_load_lookup_strips_target_and_guards_updates(tmp_path, monkeypatch):
    monkeypatch.setattr(db.metadata, "create_all", lambda conn: None)
    path = _write_table(
        tmp_path / "gold_serving.parquet",
        {
            "SK_ID_CURR": [100001, 100005],
            "target": [0, 1],
            "AMT_CREDIT": [568800.0, 222768.0],
            "APP_CREDIT_INCOME_RATIO": [4.21, 2.25],
        },
    )

    engine = MagicMock()
    conn = engine.begin.return_value.__enter__.return_value
    conn.scalar.return_value = None

    count = db.load_lookup(engine, path, update=False)
    assert count == 2
    conn.exec_driver_sql.assert_called_once()
    inserted_rows = conn.execute.call_args.args[1]
    assert [row["sk_id_curr"] for row in inserted_rows] == [100001, 100005]
    for row in inserted_rows:
        assert "SK_ID_CURR" not in row["features"]
        assert all(k.upper() != "TARGET" for k in row["features"])
        assert set(row["features"]) == {"AMT_CREDIT", "APP_CREDIT_INCOME_RATIO"}

    # Khi bảng đã có dữ liệu: mặc định update=False phải chặn; update=True được phép upsert.
    conn.scalar.return_value = 100001
    with pytest.raises(ValueError, match="Bảng đã có dữ liệu"):
        db.load_lookup(engine, path, update=False)
    assert db.load_lookup(engine, path, update=True) == 2


@pytest.mark.parametrize("bad_data", [
    {"SK_ID_CURR": pa.array([], type=pa.int64()), "AMT_CREDIT": pa.array([], type=pa.float64())},
    {"AMT_CREDIT": [100.0, 200.0]},
    {"SK_ID_CURR": [100001, 100002]},
    {"SK_ID_CURR": [100001, 100001], "AMT_CREDIT": [100.0, 200.0]},
    {"SK_ID_CURR": [0, 100002], "AMT_CREDIT": [100.0, 200.0]},
    {"SK_ID_CURR": [-5, 100002], "AMT_CREDIT": [100.0, 200.0]},
    {"SK_ID_CURR": [None, 100002], "AMT_CREDIT": [100.0, 200.0]},
])
def test_load_lookup_rejects_bad_parquet(tmp_path, monkeypatch, bad_data):
    monkeypatch.setattr(db.metadata, "create_all", lambda conn: None)
    path = _write_table(tmp_path / "bad_lookup.parquet", bad_data)
    engine = MagicMock()
    engine.begin.return_value.__enter__.return_value.scalar.return_value = None
    with pytest.raises(ValueError):
        db.load_lookup(engine, path)


@pytest.mark.skipif(not GOLD_TEST_PATH.is_file(), reason="Chưa có gold_test.parquet cục bộ")
def test_real_gold_test_contains_api_sample_ids():
    table = pq.read_table(GOLD_TEST_PATH, filters=[("SK_ID_CURR", "in", list(API_SAMPLE_IDS))])
    rows = table.to_pylist()
    assert len(rows) == len(API_SAMPLE_IDS)
    found_ids = sorted(row["SK_ID_CURR"] for row in rows)
    assert found_ids == sorted(API_SAMPLE_IDS)
    for row in rows:
        assert "TARGET" not in row
        assert len(row) - 1 == 187
