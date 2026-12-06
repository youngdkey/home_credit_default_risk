import os
import sys
from pathlib import Path
import boto3
from dotenv import load_dotenv

load_dotenv()

def get_r2_client():
    account_id = os.getenv("R2_ACCOUNT_ID")
    if not account_id:
        raise ValueError("Thiếu biến mô trường R2_ACCOUNT_ID trong tệp .env")
    return boto3.client(
        service_name='s3',
        enpoint_url=f'https://{account_id}.r2.cloudflarestorage.com',
        aws_access_key_id=os.getenv('R2_ACCESS_KEY_ID'),
        aws_secret_access_key=os.getenv('R2_SECRET_ACCESS_KEY'),
        region_name='auto',
    )


def upload_to_r2(local_path: str, r2_key: str) -> None:
    client = get_r2_client()
    bucket = os.getenv('R2_BUCKET_NAME', 'home-credit-data')
    path = Path(local_path)
    if not path.exists():
        raise FileNotFoundError(f'Không tìm thấy tệp local: {path}')
    
    print(f'Đang upload: {path} -> r2://{bucket}/{r2_key} ...')
    client.upload_file(str(path), bucket, r2_key)
    print('Hoàn tất upload!')


def download_from_r2(r2_key: str, local_path: str) -> None:
    client = get_r2_client()
    bucket = os.getenv('R2_BUCKET_NAME', 'home-credit-data')
    dest = Path(local_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    print(f'Đang download: r2://{bucket}/{r2_key} -> {dest} ...')
    client.download_file(bucket, r2_key, str(dest))
    print('Hoàn tất download!')
    
def sync_raw_dir(direction: str = 'upload') -> None:
    """Đồng bộ toàn bộ 8 tệp CSV giữa thư mục local data/raw/ và prefix raw/ trên R2"""
    tables = [
        "application_train.csv",
        "application_test.csv",
        "bureau.csv",
        "bureau_balance.csv",
        "previous_application.csv",
        "POS_CASH_balance.csv",
        "credit_card_balance.csv",
        "installments_payments.csv"
    ]
    for filename in tables:
        local_file = f'data/raw/{filename}'
        r2_key = f'raw/{filename}'
        if direction == "upload":
            if Path(local_file).exists():
                upload_to_r2(local_file, r2_key)
            else:
                print(f'[BỎ QUA] Chưa có tệp {local_file}')
        elif direction == "download":
            download_from_r2(r2_key, local_file)
        
        
if __name__ == "__main__":
    # Cách dùng:
    # 1. Đẩy toàn bộ 8 CSV từ data/raw/ lên R2: python src/utils/storage.py upload-raw
    # 2. Tải toàn bộ 8 CSV từ R2 về data/raw/: python src/ultils/storage.py download-raw
    # 3. Upload 1 tệp bất kỳ:                  python src/ultils/storage.py upload <local_path> <r2_key>
    # 4. Download 1 tệp bất kỳ:                python src/ultils/storage.py download <r2_key> <local_path>
    cmd = sys.argv[1]
    if cmd == "upload-raw":
        sync_raw_dir("upload")
    elif cmd == "download-raw":
        sync_raw_dir("download")
    elif cmd == "upload":
        upload_to_r2(sys.argv[2], sys.argv[3])
    elif cmd == "download":
        download_from_r2(sys.argv[2], sys.argv[3])