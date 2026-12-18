"""Xuất cặp Gold cuối và đồng bộ R2 khi có --upload.

- Đọc DuckDB ở chế độ chỉ đọc, kiểm tra hai tập độc lập với sáu nguồn lịch sử.
- So khớp mã, nhãn, kiểu và toàn bộ giá trị kể cả NULL trước khi bàn giao.
- Chỉ công bố cặp Parquet đã đọc lại. Không thay nội dung phiên bản đã có.
- Dùng client R2 của dự án, kiểm tra kích thước và SHA-256 từ nội dung tải lại.
"""
import argparse
import hashlib
import os
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from botocore.exceptions import BotoCoreError, ClientError

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils import storage
from src.utils.database import PROJECT_ROOT, get_duckdb_connection


VERSION = "v3_20261218"
EXPORT_DIR = PROJECT_ROOT / "data" / "exports" / VERSION
ROWS = {"train": 307_511, "test": 48_744}
HISTORIES = ("bureau", "previous", "bureau_balance", "pos", "credit_card", "installments")


def schema(db, relation, params=()):
    return [row[:2] for row in db.execute(f"describe select * from {relation}", params).fetchall()]


def check_gold(db):
    """So sánh với Staging và từng nguồn đã gom, kể cả khi không có lịch sử."""
    history = {}
    for name in HISTORIES:
        table = f"main_intermediate.int_{name}"
        history[table] = [col for col in schema(db, table) if col[0] != "SK_ID_CURR"]
    schemas = {}
    for kind, n in ROWS.items():
        table = f"main_gold.gold_{kind}"
        source = f"main_staging.stg_application_{kind}"
        app = schema(db, source)
        expected = app + [col for columns in history.values() for col in columns]
        schemas[kind] = schema(db, table)
        if schemas[kind] != expected or len({c.upper() for c, _ in expected}) != len(expected):
            raise ValueError(f"Unexpected schema in {table}. Build the final Gold models first.")
        rows = db.execute(f"select count(*), count(distinct SK_ID_CURR) from {table}").fetchone()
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
            """).fetchone()
            if total != n or bad:
                raise ValueError(f"{table} disagrees with {other} or has invalid values")
        print(f"[OK] {table} | {n:,} rows | {len(expected)} columns")

    common = [col for col in schemas["train"] if col[0] != "TARGET"]
    if common != schemas["test"] or ("TARGET", "BIGINT") not in schemas["train"]:
        raise ValueError("Train/test schema mismatch")
    if db.execute("""
        select count(*) from main_gold.gold_train
        where SK_ID_CURR in (select SK_ID_CURR from main_gold.gold_test)
    """).fetchone()[0]:
        raise ValueError("Overlapping train/test IDs")
    return schemas


def sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def export(db, check_only=False):
    schemas = check_gold(db)
    if check_only:
        return {}
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    with TemporaryDirectory(dir=EXPORT_DIR) as temp:
        for kind, n in ROWS.items():
            table = f"main_gold.gold_{kind}"
            dest = EXPORT_DIR / f"gold_{kind}.parquet"
            path = dest if dest.exists() else Path(temp) / dest.name
            if not path.exists():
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
            """, [str(path)]).fetchone()
            if counts != (n, n, 0):
                raise ValueError(f"{path.name} differs from Gold. Refusing to overwrite {VERSION}.")
            with path.open("rb") as stream:
                files[dest] = sha256(stream)
        for dest, digest in files.items():
            # Công bố sau khi cả hai tệp đạt. Trên Windows, rename từ chối đích đã có.
            staged = Path(temp) / dest.name
            if staged.exists():
                if dest.exists():
                    raise FileExistsError(dest)
                staged.rename(dest)
            print(f"[OK] {dest.relative_to(PROJECT_ROOT)} | {dest.stat().st_size} bytes | {digest}")
    return files


def upload(files):
    """Kiểm tra phiên bản cũ trước khi ghi, cho phép tiếp tục nếu lần trước bị gián đoạn."""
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
        key = f"gold/{VERSION}/{path.name}"
        try:
            verify(path, key, digest)
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"404", "NoSuchKey", "NotFound"}:
                raise
            pending[path] = key
    for path, key in pending.items():
        # Dùng client của storage.py để ghi có điều kiện, tránh ghi đè đồng thời.
        with path.open("rb") as stream:
            client.put_object(Bucket=bucket, Key=key, Body=stream, IfNoneMatch="*",
                              Metadata={"sha256": files[path]})
        verify(path, key, files[path])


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
