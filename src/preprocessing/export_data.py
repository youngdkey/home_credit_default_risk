"""Xuất cặp Gold cuối và đồng bộ R2 khi có --upload.

- Đọc DuckDB ở chế độ chỉ đọc, kiểm tra hai tập độc lập với sáu nguồn lịch sử.
- Đối chiếu 50 cột lịch sử, 10 chỉ số và 6 cờ. Giữ NULL khi thiếu nguồn.
- Chặn mất cột, nhân dòng, sai nhãn, giao mã giữa hai tập và đặc trưng hằng.
- Đọc lại cả hai Parquet tạm trước khi thay cặp tệp trong data/exports/.
- Với --upload, đồng bộ vào gold/ trên R2 rồi tải lại để kiểm tra SHA-256.
"""
import argparse
import hashlib
import os
import shutil
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import BotoCoreError, ClientError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils import storage
from src.utils.database import PROJECT_ROOT, get_duckdb_connection


EXPORT_DIR = PROJECT_ROOT / "data" / "exports" / "gold"
ROWS = {"train": 307_511, "test": 48_744}
# Hợp đồng bàn giao độc lập với kết quả dbt. Không tự chấp nhận một cột bị
# xóa ở cả Intermediate và Gold chỉ vì hai schema vẫn khớp nhau.
HISTORIES = {
    "bureau": (
        "BUR_LOAN_COUNT", "BUR_ACTIVE_COUNT", "BUR_CLOSED_COUNT", "BUR_ACTIVE_RATIO",
        "BUR_DAYS_CREDIT_MAX", "BUR_DAYS_CREDIT_MEAN", "BUR_OVERDUE_LOAN_COUNT",
        "BUR_PROLONG_SUM", "BUR_AMT_CREDIT_SUM", "BUR_AMT_DEBT_SUM",
    ),
    "previous": (
        "PREV_APPLICATION_COUNT", "PREV_APPROVED_COUNT", "PREV_REFUSED_COUNT",
        "PREV_APPROVED_RATIO", "PREV_REFUSED_RATIO", "PREV_CREDIT_APP_RATIO_MEAN",
        "PREV_AMT_CREDIT_MEAN", "PREV_AMT_ANNUITY_MEAN", "PREV_CNT_PAYMENT_MEAN",
        "PREV_DAYS_DECISION_MAX",
    ),
    "bureau_balance": (
        "BB_LOAN_COUNT", "BB_LOAN_MONTH_COUNT", "BB_DPD_MONTH_COUNT",
        "BB_DPD_MONTH_RATIO", "BB_CLOSED_MONTH_RATIO", "BB_WORST_STATUS",
    ),
    "pos": (
        "POS_CONTRACT_COUNT", "POS_CONTRACT_MONTH_COUNT", "POS_DPD_MONTH_COUNT",
        "POS_DPD_DEF_MONTH_COUNT", "POS_DPD_MAX", "POS_COMPLETED_CONTRACT_COUNT",
    ),
    "credit_card": (
        "CC_CONTRACT_COUNT", "CC_CONTRACT_MONTH_COUNT", "CC_MEAN_BALANCE",
        "CC_MAX_BALANCE", "CC_UTILIZATION_MEAN", "CC_DRAWINGS_MEAN",
        "CC_PAYMENT_MIN_RATIO_MEAN", "CC_DPD_MONTH_COUNT",
    ),
    "installments": (
        "INS_PERIOD_COUNT", "INS_PERIODS_WITH_PAYMENT", "INS_SCHEDULED_AMOUNT",
        "INS_PAID_AMOUNT", "INS_LATE_PERIOD_COUNT", "INS_LATE_PERIOD_RATIO",
        "INS_DAYS_PAST_DUE_MAX", "INS_UNDERPAID_PERIOD_COUNT",
        "INS_UNDERPAID_PERIOD_RATIO", "INS_PAYMENT_RATIO",
    ),
}
GOLD_EXPRESSIONS = {
    "APP_CREDIT_INCOME_RATIO": "AMT_CREDIT / nullif(AMT_INCOME_TOTAL, 0)",
    "APP_ANNUITY_INCOME_RATIO": "AMT_ANNUITY / nullif(AMT_INCOME_TOTAL, 0)",
    "APP_CREDIT_TERM": "AMT_ANNUITY / nullif(AMT_CREDIT, 0)",
    "APP_GOODS_CREDIT_RATIO": "AMT_GOODS_PRICE / nullif(AMT_CREDIT, 0)",
    "APP_INCOME_PER_PERSON": "AMT_INCOME_TOTAL / nullif(CNT_FAM_MEMBERS, 0)",
    "APP_EMPLOYED_BIRTH_RATIO": "DAYS_EMPLOYED / nullif(DAYS_BIRTH, 0)",
    "APP_EXT_SOURCE_MEAN": "list_avg([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3])",
    "APP_EXT_SOURCE_MIN": "least(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)",
    "APP_EXT_SOURCE_MAX": "greatest(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)",
    "GOLD_BUR_DEBT_INCOME_RATIO": "BUR_AMT_DEBT_SUM / nullif(AMT_INCOME_TOTAL, 0)",
}
# Đối chiếu cờ với cột đếm bắt buộc, độc lập với khóa nối dùng trong SQL.
HISTORY_FLAGS = {
    "HAS_BUREAU_HISTORY": "BUR_LOAN_COUNT",
    "HAS_PREVIOUS_HISTORY": "PREV_APPLICATION_COUNT",
    "HAS_BUREAU_BALANCE_HISTORY": "BB_LOAN_COUNT",
    "HAS_POS_HISTORY": "POS_CONTRACT_COUNT",
    "HAS_CREDIT_CARD_HISTORY": "CC_CONTRACT_COUNT",
    "HAS_INSTALLMENTS_HISTORY": "INS_PERIOD_COUNT",
}


def schema(db, relation, params=()):
    return [row[:2] for row in db.execute(f"describe select * from {relation}", params).fetchall()]


def check_features(db, table, features):
    """Chỉ kiểm tra độ biến thiên của đặc trưng bổ sung, giữ nguyên cột Application."""
    # MIN và MAX đều NULL nếu toàn cột trống. Hai giá trị bằng nhau nếu cột hằng.
    checks = [f'min("{col}") is not distinct from max("{col}")' for col in features]
    flags = db.execute(f"select {', '.join(checks)} from {table}").fetchall()[0]
    invalid = [col for col, flag in zip(features, flags) if flag]
    if invalid:
        raise ValueError(f"Constant or empty features in {table}: {invalid}")

    errors = [
        f'("{col}" is distinct from ({expr}) or not isfinite("{col}"))'
        for col, expr in GOLD_EXPRESSIONS.items()
    ]
    errors.extend(
        f'"{flag}" is distinct from ("{count}" is not null)::integer'
        for flag, count in HISTORY_FLAGS.items()
    )
    if db.execute(f"select 1 from {table} where {' or '.join(errors)} limit 1").fetchall():
        raise ValueError(f"Invalid derived features in {table}")


def check_gold(db):
    """So sánh với Staging và từng nguồn đã gom, kể cả khi không có lịch sử."""
    history = {}
    for name, columns in HISTORIES.items():
        table = f"main_intermediate.int_{name}"
        history[table] = [col for col in schema(db, table) if col[0] != "SK_ID_CURR"]
        if tuple(col for col, _ in history[table]) != columns:
            raise ValueError(f"Unexpected features in {table}. Expected {columns}")
    features = [col for columns in history.values() for col in columns]
    features.extend((col, "DOUBLE") for col in GOLD_EXPRESSIONS)
    features.extend((col, "INTEGER") for col in HISTORY_FLAGS)
    schemas = {}
    for kind, n in ROWS.items():
        table = f"main_gold.gold_{kind}"
        source = f"main_staging.stg_application_{kind}"
        app = schema(db, source)
        expected = app + features
        schemas[kind] = schema(db, table)
        if schemas[kind] != expected or len({c.upper() for c, _ in expected}) != len(expected):
            raise ValueError(f"Unexpected schema in {table}. Build the final Gold models first.")
        rows = db.execute(f"select count(*), count(distinct SK_ID_CURR) from {table}").fetchall()[0]
        if rows != (n, n):
            raise ValueError(f"Expected {n} distinct, non-NULL IDs in {table}")

        # Kiểm tra hai chiều với Application. Chỉ kỳ vọng dữ liệu lịch sử cho mã có nguồn.
        for other, fields in [(source, app), *history.items()]:
            join = "full" if other == source else "left"
            errors = [f'g."{c}" is distinct from s."{c}"' for c, _ in fields]
            if other == source and kind == "train":
                errors.extend(["g.TARGET is null", "g.TARGET not in (0, 1)"])
            errors.extend(f'not isfinite(g."{c}")' for c, t in fields if t == "DOUBLE")
            total, bad = db.execute(f"""
                select count(*), count(*) filter (where {" or ".join(errors)})
                from {table} g {join} join {other} s using (SK_ID_CURR)
            """).fetchall()[0]
            if total != n or bad:
                raise ValueError(f"{table} disagrees with {other} or has invalid values")
        check_features(db, table, [col for col, _ in features])
        print(f"[OK] {table} | {n:,} rows | {len(expected)} columns | {len(features)} added")

    common = [col for col in schemas["train"] if col[0] != "TARGET"]
    if common != schemas["test"] or ("TARGET", "BIGINT") not in schemas["train"]:
        raise ValueError("Train/test schema mismatch")
    if db.execute("""
        select count(*) from main_gold.gold_train
        where SK_ID_CURR in (select SK_ID_CURR from main_gold.gold_test)
    """).fetchall()[0][0]:
        raise ValueError("Overlapping train/test IDs")
    return schemas


def sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def publish_local(staging, files):
    """Nếu thay tệp thứ hai thất bại, khôi phục tệp đầu từ bản tạm."""
    published = []
    try:
        for dest in files:
            backup = staging / (dest.name + ".bak")
            if dest.exists():
                shutil.copy2(dest, backup)
            (staging / dest.name).replace(dest)
            published.append(dest)
    except OSError:
        for dest in reversed(published):
            backup = staging / (dest.name + ".bak")
            if backup.exists():
                backup.replace(dest)
            else:
                dest.unlink(missing_ok=True)
        raise


def export(db, check_only=False):
    schemas = check_gold(db)
    if check_only:
        return {}
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    # Cùng ổ đĩa để replace từng tệp sau khi cả hai đã qua đối chiếu.
    with TemporaryDirectory(dir=EXPORT_DIR) as temp:
        staging = Path(temp)
        for kind, n in ROWS.items():
            table = f"main_gold.gold_{kind}"
            dest = EXPORT_DIR / f"gold_{kind}.parquet"
            path = staging / dest.name
            db.execute(f"""
                copy (select * from {table} order by SK_ID_CURR)
                to ? (format parquet, compression zstd)
            """, [str(path)])
            if schema(db, "read_parquet(?)", [str(path)]) != schemas[kind]:
                raise ValueError(f"Schema mismatch in {path.name}")
            counts = db.execute(f"""
                select count(*), count(distinct p.SK_ID_CURR),
                       count(*) filter (where g is distinct from p)
                from {table} g full join read_parquet(?) p using (SK_ID_CURR)
            """, [str(path)]).fetchall()[0]
            if counts != (n, n, 0):
                raise ValueError(f"{path.name} differs from Gold. Existing files kept.")
            with path.open("rb") as stream:
                files[dest] = sha256(stream)
        publish_local(staging, files)
    for dest, digest in files.items():
        print(f"[OK] {dest.relative_to(PROJECT_ROOT)} | {dest.stat().st_size} bytes | {digest}")
    return files


def upload(files):
    """Đồng bộ hai khóa cố định, tránh ghi đè thay đổi đồng thời trên R2."""
    required = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise ValueError("Missing R2 settings: " + ", ".join(missing))
    client = storage.get_r2_client()
    bucket = os.environ["R2_BUCKET_NAME"]

    def verify(path, key, digest):
        info = client.head_object(Bucket=bucket, Key=key)
        if (info["ContentLength"] != path.stat().st_size
                or info.get("Metadata", {}).get("sha256", digest) != digest):
            raise ValueError(f"Size or metadata mismatch for {key}")
        with closing(client.get_object(Bucket=bucket, Key=key)["Body"]) as stream:
            if sha256(stream) != digest:
                raise ValueError(f"SHA-256 mismatch for {key}")
        print(f"[OK] HEAD + GET SHA-256 | {key} | {info['ContentLength']} bytes")

    pending = {}
    for path, digest in files.items():
        key = f"gold/{path.name}"
        try:
            info = client.head_object(Bucket=bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"404", "NoSuchKey", "NotFound"}:
                raise
            pending[path] = (key, {"IfNoneMatch": "*"})
        else:
            if (info["ContentLength"] != path.stat().st_size
                    or info.get("Metadata", {}).get("sha256") != digest):
                pending[path] = (key, {"IfMatch": info["ETag"]})

    for path, (key, condition) in pending.items():
        with path.open("rb") as stream:
            client.put_object(Bucket=bucket, Key=key, Body=stream,
                              Metadata={"sha256": files[path]}, **condition)

    # Kiểm tra cả tệp không cần ghi lại trước khi báo sẵn sàng bàn giao.
    for path, digest in files.items():
        verify(path, f"gold/{path.name}", digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Chỉ kiểm tra Gold trong DuckDB")
    mode.add_argument("--upload", action="store_true", help="Đồng bộ hai tệp đã đối chiếu lên R2")
    args = parser.parse_args()
    with get_duckdb_connection(read_only=True) as connection:
        connection.execute("set threads=2")
        artifacts = export(connection, args.check_only)
    if args.upload:
        try:
            upload(artifacts)
        except ClientError as error:
            raise SystemExit(f"R2_UPLOAD_BLOCKED: {error.response['Error']['Code']}") from None
        except BotoCoreError as error:
            raise SystemExit(f"R2_UPLOAD_BLOCKED: {type(error).__name__}") from None
        except ValueError as error:
            raise SystemExit(f"R2_UPLOAD_BLOCKED: {error}") from None
        print("READY_FOR_HANDOFF")
