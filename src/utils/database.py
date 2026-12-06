from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path

import duckdb
from dotenv import load_dotenv

# Neo về thư mục gốc repo (home_credit_default_risk) để đường dẫn không bị lệch theo CWD (Current Working Diretory: thu mực bạn đang đứng lúc chạy lệnh)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

def get_duckdb_path() -> Path:
    """Lấy đường dẫn file DuckDB từ DUCKDB_PATH trong .env ( mặc định database/home_credit.duckdb)"""
    raw_path = Path(os.getenv("DUCKDB_PATH") or "database/home_credit.duckdb")
    return raw_path if raw_path.is_absolute() else PROJECT_ROOT / raw_path

@contextmanager 
def get_duckdb_connection(read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    """Mở kết nối DuckDB và luôn đóng sau khối with để tránh kẹt file lock trên Window"""
    db_path = get_duckdb_path()
    if not read_only: 
        db_path.parent.mkdir(parents = True, exist_ok = True)
    con = duckdb.connect(str(db_path), read_only = read_only)
    try:
        yield con
    finally:
        con.close()

if __name__ == "__main__":
    with get_duckdb_connection() as con:
        assert con.execute("SELECT 1").fetchone() == (1,) # chạy SQL tối giản, lấy 1 dòng kêt quả dạng tuple 1 phần tử (1,)
    print(f"Ok - DuckDB ready at: {get_duckdb_path()}")