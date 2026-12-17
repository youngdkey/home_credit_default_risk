import os
import sys
import time
from pathlib import Path

# Đảm bảo import được package 'src' khi chạy trực tiếp 'python src/ingestion/load_data.py'
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))

from src.utils.database import get_duckdb_connection
from src.utils.storage import download_from_r2

# 8 bảng nguồn Kaggle theo data/raw/README.md: (tên file CSV, tên bảng bronze, số dòng chuẩn)
RAW_TABLES: list[tuple[str,str,int]] = [
    ("application_train.csv", "application_train", 307_511),
    ("application_test.csv", "application_test", 48_744),
    ("bureau.csv","bureau",1_716_428),
    ("bureau_balance.csv", "bureau_balance", 27_299_925),
    ("previous_application.csv", "previous_application", 1_670_214),
    ("POS_CASH_balance.csv", "pos_cash_balance", 10_001_358),
    ("credit_card_balance.csv", "credit_card_balance", 3_840_312),
    ("installments_payments.csv", "installments_payments", 13_605_401),
]

def get_raw_data_dir() -> Path:
    raw_dir = Path(os.getenv("RAW_DATA_DIR") or "data/raw")
    return raw_dir if raw_dir.is_absolute() else PROJECT_ROOT / raw_dir

def load_bronze_tables() -> None:
    raw_dir = get_raw_data_dir()

    missing = [csv for csv, _, _ in RAW_TABLES if not (raw_dir / csv).is_file()]
    if missing:
        print(f"Thiếu {len(missing)} file CSV tại {raw_dir}, thử tải từ Cloudflare R2...")
        for csv_name in missing:
            try:
                download_from_r2(f"raw/{csv_name}",raw_dir / csv_name)
            except Exception as exc:
                raise FileNotFoundError(f"Không thể tải {csv_name} từ R2 ({exc}). "
                                        f"Hãy kiểm tra key R2 trong .env hoặc tải thủ công bộ dữ liệu Kaggle vào {raw_dir}"
                ) from exc


    t0 = time.perf_counter()
    with get_duckdb_connection() as con:
        con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
        for csv_name, table_name, expected_rows in RAW_TABLES:
            t_start = time.perf_counter()
            csv_path = raw_dir / csv_name
            con.execute(f"CREATE OR REPLACE TABLE bronze.{table_name} AS SELECT * FROM read_csv_auto(?)", [str(csv_path)])
            row_count = con.execute(f"SELECT COUNT(*) FROM bronze.{table_name}").fetchall()[0][0]
            col_count = con.execute(
                "SELECT COUNT(*) FROM information_schema.columns "
                "WHERE table_schema = 'bronze' AND table_name = ?",
                [table_name],
            ).fetchall()[0][0]
            assert row_count == expected_rows, (
                f"bronze.{table_name}: mong đợi {expected_rows:,} dòng, thực tế {row_count:,}"
            )
            print(f"[OK] bronze.{table_name:<22} | {row_count:>10,} dòng | {col_count:>3} cột | {time.perf_counter() - t_start:.1f}s")
        print(f"\nHoàn tất nạp {len(RAW_TABLES)} bảng vào schema bronze trong {time.perf_counter() - t0:.1f}s.")

if __name__ == "__main__":
    # Lệnh chạy trên terminal
    # python src/ingestion/load_data.py
    load_bronze_tables()
            
            