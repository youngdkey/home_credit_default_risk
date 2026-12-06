import argparse
import os
from pathlib import Path
import boto3
from dotenv import load_dotenv

# Neo chặt đường dẫn về thư mục gốc của repo (home-credit-default-risk/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_RAW_DIR = PROJECT_ROOT / os.getenv("RAW_DATA_DIR", "data/raw")

RAW_TABLES = [
    "application_train.csv",
    "application_test.csv",
    "bureau.csv",
    "bureau_balance.csv",
    "previous_application.csv",
    "POS_CASH_balance.csv",
    "credit_card_balance.csv",
    "installments_payments.csv",
]


def get_r2_client():
    """Khởi tạo kết nối S3-compatible tới Cloudflare R2."""
    account_id = os.getenv("R2_ACCOUNT_ID")
    if not account_id:
        raise ValueError("Thiếu biến môi trường R2_ACCOUNT_ID trong tệp .env")

    return boto3.client(
        service_name="s3",
        endpoint_url=f"https://{account_id}.r2.cloudflarestorage.com",
        aws_access_key_id=os.getenv("R2_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("R2_SECRET_ACCESS_KEY"),
        region_name="auto",
    )


def resolve_local_path(local_path: str | Path) -> Path:
    """Chuyển đường dẫn tương đối thành tuyệt đối tính từ thư mục gốc repo."""
    path = Path(local_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def upload_to_r2(local_path: str | Path, r2_key: str) -> None:
    """Đẩy 1 tệp từ máy local lên Cloudflare R2."""
    client = get_r2_client()
    bucket = os.getenv("R2_BUCKET_NAME", "home-credit-data")
    path = resolve_local_path(local_path)

    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp local: {path}")

    print(f"Đang upload: {path} -> r2://{bucket}/{r2_key} ...")
    client.upload_file(str(path), bucket, r2_key)
    print("Hoàn tất upload!")


def download_from_r2(r2_key: str, local_path: str | Path) -> None:
    """Tải 1 tệp từ Cloudflare R2 về máy local."""
    client = get_r2_client()
    bucket = os.getenv("R2_BUCKET_NAME", "home-credit-data")
    dest = resolve_local_path(local_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    print(f"Đang download: r2://{bucket}/{r2_key} -> {dest} ...")
    client.download_file(bucket, r2_key, str(dest))
    print("Hoàn tất download!")

def list_r2_objects(prefix: str = "") -> None:
    """Liệt kê toàn bộ tệp đang lưu trên Cloudflare R2."""
    client = get_r2_client()
    bucket = os.getenv("R2_BUCKET_NAME", "home-credit-data")
    resp = client.list_objects_v2(Bucket=bucket, Prefix=prefix)

    contents = resp.get("Contents", [])
    if not contents:
        print(f"Bucket '{bucket}' trống (hoặc không có tệp khớp prefix '{prefix}').")
        return

    print(f"Danh sách tệp trên r2://{bucket}/{prefix}:")
    total_mb = 0.0
    for obj in contents:
        size_mb = obj["Size"] / (1024 * 1024)
        total_mb += size_mb
        print(f"  - {obj['Key']:<45} | {size_mb:>8.2f} MB | {obj['LastModified']:%Y-%m-%d %H:%M}")
    print(f"Tổng cộng: {len(contents)} tệp ({total_mb:.2f} MB)")

def sync_raw_dir(direction: str) -> None:
    """Đồng bộ toàn bộ 8 tệp CSV giữa thư mục data/raw/ và prefix raw/ trên R2."""
    for filename in RAW_TABLES:
        local_file = DEFAULT_RAW_DIR / filename
        r2_key = f"raw/{filename}"

        if direction == "upload":
            if local_file.exists():
                upload_to_r2(local_file, r2_key)
            else:
                print(f"[BỎ QUA] Chưa có tệp {local_file}")
        elif direction == "download":
            download_from_r2(r2_key, local_file)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tiện ích đồng bộ dữ liệu & model giữa máy local và Cloudflare R2."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. upload-raw
    subparsers.add_parser("upload-raw", help="Đẩy toàn bộ 8 CSV từ data/raw/ lên R2")

    # 2. download-raw
    subparsers.add_parser("download-raw", help="Tải toàn bộ 8 CSV từ R2 về data/raw/")

    # 3. upload <local_path> <r2_key>
    p_up = subparsers.add_parser("upload", help="Upload 1 tệp bất kỳ lên R2")
    p_up.add_argument("local_path", help="Đường dẫn tệp local (tính từ gốc repo)")
    p_up.add_argument("r2_key", help="Đường dẫn đích trên R2 (vd: gold/gold_train.parquet)")

    # 4. download <r2_key> <local_path>
    p_down = subparsers.add_parser("download", help="Download 1 tệp bất kỳ từ R2")
    p_down.add_argument("r2_key", help="Đường dẫn tệp trên R2 (vd: gold/gold_train.parquet)")
    p_down.add_argument("local_path", help="Đường dẫn lưu về máy local")

    # 5. list [--prefix ...]
    p_list = subparsers.add_parser("list", help="Xem danh sách tệp trên R2")
    p_list.add_argument("--prefix", default="", help="Lọc theo thư mục trên R2 (vd: raw/, gold/, models/)")
    
    args = parser.parse_args()

    if args.command == "upload-raw":
        sync_raw_dir("upload")
    elif args.command == "download-raw":
        sync_raw_dir("download")
    elif args.command == "upload":
        upload_to_r2(args.local_path, args.r2_key)
    elif args.command == "download":
        download_from_r2(args.r2_key, args.local_path)
    elif args.command == "list":
        list_r2_objects(args.prefix)
        

if __name__ == "__main__":
    # Ví dụ chạy từ bất kỳ thư mục nào trong repo:
    # python src/utils/storage.py upload-raw
    # python src/utils/storage.py download-raw
    # python src/utils/storage.py upload data/exports/gold_train.parquet gold/gold_train.parquet
    # python src/utils/storage.py download gold/gold_train.parquet data/exports/gold_train.parquet
    main()