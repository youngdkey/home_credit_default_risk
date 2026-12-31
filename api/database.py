"""Lớp PostgreSQL phục vụ dự đoán.

- Chạy python -m api.database để nạp Gold test theo lô, không tạo Parquet phụ.
- Mỗi SK_ID_CURR có một bộ đặc trưng, không lưu TARGET trong bảng tra cứu.
- Ghi từng kết quả cùng cặp ngưỡng đã áp dụng, không sao chép hồ sơ vào log.
"""

import os
from pathlib import Path

import argparse
from dotenv import load_dotenv
from sqlalchemy import (
    BigInteger, CheckConstraint, Column, DateTime, Float, ForeignKey, Identity, MetaData,
    String, Table, create_engine, func, select,
)
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.engine import Connection, Engine, make_url
from sqlalchemy.exc import ArgumentError

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
metadata = MetaData()

customer_features = Table(
    "customer_features_lookup", metadata,
    Column("sk_id_curr", BigInteger, primary_key=True, autoincrement=False),
    Column("features", JSONB, nullable=False),
)

prediction_logs = Table(
    "prediction_logs", metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("sk_id_curr", BigInteger, ForeignKey(customer_features.c.sk_id_curr), nullable=False),
    Column("probability", Float, nullable=False),
    Column("risk_tier", String(16), nullable=False),
    Column("action", String(16), nullable=False),
    Column("t1", Float, nullable=False),
    Column("t2", Float, nullable=False),
    Column("model_source", String(16), nullable=False),
    Column("created_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
    CheckConstraint("probability BETWEEN 0 AND 1 AND t1 >= 0 AND t1 < t2 AND t2 <= 1"),
    CheckConstraint("model_source IN ('demo', 'local', 'r2')"),
    CheckConstraint(
        "(probability < t1 AND risk_tier='LOW_RISK' AND action='AUTO_APPROVE') OR "
        "(probability >= t1 AND probability < t2 AND risk_tier='MEDIUM_RISK' AND action='MANUAL_REVIEW') OR "
        "(probability >= t2 AND risk_tier='HIGH_RISK' AND action='AUTO_REJECT')"
    ),
)


def get_engine() -> Engine:
    try:
        url = make_url(os.getenv("DATABASE_URL", ""))
    except ArgumentError:
        raise ValueError("Cần đặt DATABASE_URL hợp lệ trong .env.") from None
    if url.get_backend_name() != "postgresql":
        raise ValueError("DATABASE_URL phải trỏ tới PostgreSQL.")
    if url.drivername == "postgresql":
        url = url.set(drivername="postgresql+psycopg2")
    if os.getenv("DATABASE_HOST_OVERRIDE") == "host.docker.internal" and url.host in {
        "localhost", "127.0.0.1", "::1"
    }:
        url = url.set(host="host.docker.internal")
    return create_engine(url, pool_pre_ping=True, hide_parameters=True,
                         connect_args={"connect_timeout": 5})


def load_lookup(engine: Engine, path: Path, *, update: bool = False) -> int:
    """Mặc định chỉ nạp bảng trống. Cập nhật theo khóa cần bật rõ --update."""
    import pyarrow.parquet as pq

    seen = set()
    statement = insert(customer_features)
    upsert = statement.on_conflict_do_update(
        index_elements=[customer_features.c.sk_id_curr],
        set_={"features": statement.excluded.features},
    )
    with pq.ParquetFile(path) as gold, engine.begin() as conn:
        columns = [c for c in gold.schema_arrow.names if c.strip().upper() != "TARGET"]
        if (columns.count("SK_ID_CURR") != 1 or len(columns) != len(set(columns))
                or len(columns) < 2 or not gold.metadata.num_rows):
            raise ValueError("Gold rỗng hoặc thiếu SK_ID_CURR.")
        metadata.create_all(conn)
        # Chặn hai lượt nạp đồng thời, vẫn cho phép SELECT trong lúc nạp.
        conn.exec_driver_sql("LOCK TABLE customer_features_lookup IN SHARE ROW EXCLUSIVE MODE")
        if not update and conn.scalar(select(customer_features.c.sk_id_curr).limit(1)) is not None:
            raise ValueError("Bảng đã có dữ liệu. Chỉ dùng --update khi muốn cập nhật theo khóa.")
        for batch in gold.iter_batches(batch_size=500, columns=columns):
            rows = []
            for record in batch.to_pylist():
                key = record.pop("SK_ID_CURR")
                if type(key) is not int or key <= 0 or key in seen:
                    raise ValueError("SK_ID_CURR không hợp lệ hoặc bị trùng trong Gold.")
                seen.add(key)
                rows.append({"sk_id_curr": key, "features": record})
            conn.execute(upsert, rows)
    return len(seen)


def lookup(conn: Connection, customer_id: int) -> dict | None:
    query = select(customer_features.c.features).where(
        customer_features.c.sk_id_curr == customer_id
    )
    return conn.scalar(query)


def log_prediction(conn: Connection, result: dict, t1: float, t2: float) -> None:
    conn.execute(prediction_logs.insert(), {
        "sk_id_curr": result["SK_ID_CURR"],
        "probability": result["probability"],
        "risk_tier": result["risk_tier"],
        "action": result["action"],
        "t1": t1,
        "t2": t2,
        "model_source": result["model_source"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nạp Gold test vào PostgreSQL.")
    parser.add_argument("--update", action="store_true", help="Cập nhật cả khóa đã tồn tại.")
    args = parser.parse_args()
    exports = ROOT / os.getenv("EXPORTS_DIR", "data/exports")
    gold_test_path = exports / "gold" / "gold_test.parquet"
    if not gold_test_path.is_file():
        gold_test_path = exports / "gold_test.parquet"
    try:
        engine = get_engine()
        try:
            count = load_lookup(engine, gold_test_path, update=args.update)
            print(f"Đã nạp {count:,} hồ sơ vào customer_features_lookup.")
        finally:
            engine.dispose()
    except Exception as exc:
        # Không in DSN, tham số truy vấn hay dữ liệu hồ sơ khi CLI lỗi.
        reason = str(exc) if type(exc) is ValueError and str(exc).startswith("Bảng đã") else type(exc).__name__
        raise SystemExit(f"Không nạp được Gold ({reason}). Kiểm tra kết nối và tệp nguồn.") from None
