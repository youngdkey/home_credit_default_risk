# Home Credit Default Risk

Dự án biến lịch sử vay và thanh toán thành một dòng dữ liệu cho mỗi hồ sơ. Nhập một mã `SK_ID_CURR`, dịch vụ sẽ tra cứu hồ sơ, tính điểm, trả đề xuất và lưu lại kết quả. Bản minh họa dùng dữ liệu Gold test của dự án và mô hình học từ sáu điểm giả lập. Chỉ dùng bản này để thử phần mềm.

**Nếu máy đã được thiết lập**, mở [Swagger](http://127.0.0.1:8010/docs), chọn `GET /health` rồi thử `POST /predict` với `{"SK_ID_CURR":100001}`. Khi `model_source` là `demo`, kết quả dự kiến là **55,97% · MEDIUM_RISK · MANUAL_REVIEW**. Nếu dịch vụ đã dừng, xem [bước 6](#s6).

| Bạn đang có gì? | Thứ tự thực hiện |
|---|---|
| Máy mới, chưa có dữ liệu | [1. Công cụ](#s1) → [2. Dữ liệu](#s2) → [3. PostgreSQL](#s3) → [4. Nạp bảng](#s4) → [5. Thử mô hình](#s5) → [6. Chạy API](#s6) → [7. Kiểm tra](#s7) |
| Có sẵn `gold_test.parquet` | Làm bước 1, mục 2A rồi tiếp tục từ bước 3. |
| Đã nạp bảng trên máy | Kiểm tra mục 4B, bỏ qua lệnh nạp. Bước 5 chỉ cần Parquet nếu muốn tính điểm độc lập. |
| Muốn thay mô hình demo | Đọc [bước 8](#s8) và chạy lại bước 7. |
| Gặp lỗi | Xem [bước 9](#s9). |

## Dữ liệu đi qua đâu?

```mermaid
flowchart TB
    K[8 CSV Kaggle] --> D[DuckDB / Bronze]
    R[Cloudflare R2 / raw] -. Tải CSV còn thiếu .-> D
    D --> S[dbt / Staging]
    S --> I[Intermediate / tổng hợp lịch sử]
    I --> G[Gold train và Gold test]
    S --> G
    G --> P[Parquet / data/exports]
    P -->|Đồng bộ theo yêu cầu| RG[Cloudflare R2 / gold]
    P -->|Chỉ Gold test| DB[(PostgreSQL / customer_features_lookup)]
    P -. Gold train .-> T[Nhóm ML / huấn luyện và chọn ngưỡng]
    T -.-> M[best_model.joblib và thresholds.json]
    T -.-> R2[Cloudflare R2 / models]
    M -.-> PR[Predictor]
    R2 -. Mô hình dự phòng .-> PR
    U[Swagger hoặc ứng dụng] --> A[FastAPI]
    A -->|Tìm theo mã| DB
    DB -->|Một hồ sơ| PR
    PR -->|Điểm và nhóm| A
    A -->|Ghi trước khi trả kết quả| L[(PostgreSQL / prediction_logs)]
```

DuckDB và dbt xử lý dữ liệu hàng loạt. PostgreSQL phục vụ từng yêu cầu. Docker đóng gói **dịch vụ API**, còn PostgreSQL, quá trình nạp dữ liệu và dbt chạy trên máy chủ. Chế độ demo không tải mô hình từ R2.

<a id="s1"></a>
## 1. Chuẩn bị máy và môi trường Python

Dùng Windows, PowerShell và Python 3.12. Cài PostgreSQL Server kèm công cụ dòng lệnh `psql` hoặc pgAdmin. Máy kiểm thử dùng PostgreSQL 19. Nếu chọn Docker, cài Docker Desktop và khởi động chế độ Linux containers. Đường dẫn bên dưới tính từ gốc dự án, nơi có `requirements.txt`. Nếu dùng Git, cần nhận riêng dữ liệu và tệp mô hình vì chúng không nằm trong kho mã.

### 1A. Tạo môi trường riêng

Chỉ chọn **một** cách. Dùng PowerShell từ thư mục gốc. Với máy đã có `.venv`, giữ nguyên thư mục và dùng trình cài tương ứng.

**Cách 1 · Python và pip**

```powershell
if (-not (Test-Path .\.venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r requirements.txt
& $py -m pip check
```

**Cách 2 · uv** (dùng được khi môi trường hiện tại báo `No module named pip`)

```powershell
if (-not (Test-Path .\.venv\Scripts\python.exe)) { uv venv --python 3.12 .venv }
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
uv pip install --python $py -r requirements.txt
uv pip check --python $py
```

Ở mỗi cửa sổ PowerShell mới, đặt lại `$py = (Resolve-Path .\.venv\Scripts\python.exe).Path`. Dùng đường dẫn này để tránh chạy nhầm Python hệ thống. Dừng nếu một lệnh báo lỗi.

```powershell
& $py -c "import fastapi, sqlalchemy, psycopg2, sklearn, pyarrow, duckdb; print('Imports OK')"
& $py -m pytest -q
```

Mong đợi `Imports OK` và các kiểm thử đạt. Pytest dùng dữ liệu thử và kết nối giả lập. Bước 7 kiểm tra dịch vụ đang chạy.

### 1B. Thiết lập cấu hình

```powershell
if (-not (Test-Path -LiteralPath .env)) { Copy-Item -LiteralPath .env.example -Destination .env }
```

Mở `.env` bằng trình soạn thảo. Chỉ thay các giá trị cần dùng. Giữ `.env.example` là tệp mẫu. Không gửi tệp thật vào Git, ảnh chụp, câu lệnh hay log. Biến đã đặt trong tiến trình Python được ưu tiên hơn `.env`. Có thể dùng `Test-Path Env:DATABASE_URL` để biết có biến ghi đè mà không in giá trị.

| Biến | Ý nghĩa và đường dẫn dùng trong hướng dẫn |
|---|---|
| `DATABASE_URL` | Điền sau khi tạo cơ sở dữ liệu ở bước 3. |
| `RAW_DATA_DIR`, `DUCKDB_PATH` | `data/raw` và `database/home_credit.duckdb`. Giữ đường dẫn này để dbt và Python đọc cùng tệp. |
| `EXPORTS_DIR` | `data/exports`. Script xuất ghi cố định ở đây. Bộ nạp PostgreSQL đọc theo biến này. |
| `MODEL_PATH`, `THRESHOLDS_PATH` | `models/best_model.joblib` và `ml/configs/thresholds.json`. Docker dùng hai đường dẫn mặc định trong thư mục được gắn. |
| `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_BUCKET_NAME` | Chỉ cần khi dùng kho R2 của nhóm. Nếu đủ dữ liệu trên máy, demo chạy không cần R2. |
| `DEMO_MODE`, `API_PORT` | Đặt trong PowerShell. `DEMO_MODE=1` bật mô phỏng. Compose mặc định dùng cổng 8010. |

<a id="s2"></a>
## 2. Chuẩn bị dữ liệu Gold

Chọn **2A** nếu nhận tệp đã xuất hoặc **2B** để dựng lại từ đầu. Tệp Parquet lưu dữ liệu theo cột. Gold là tên nhóm đặt cho dữ liệu đã tổng hợp và kiểm tra.

### 2A. Nhận Parquet

Đặt tệp đã bàn giao vào `data/exports/gold_test.parquet`. Nếu nhận từ R2, sau khi cấu hình quyền đọc, chạy đoạn sau. Lệnh bỏ qua tệp đã có. Muốn đối chiếu cả cặp thì nhận thêm Gold train.

```powershell
foreach ($name in 'gold_train.parquet','gold_test.parquet') {
    $dest = "data/exports/$name"
    if (-not (Test-Path $dest)) {
        & $py -m src.utils.storage download "gold/$name" $dest
        if ($LASTEXITCODE -ne 0) { throw "Download failed" }
    }
    Get-FileHash -Algorithm SHA256 -LiteralPath $dest
}
```

So mã băm với [báo cáo bàn giao Gold](docs/Bao_cao_Intermediate_va_Gold.pdf) nếu dùng bản ngày 18/12/2026. Với bản khác, xin mã băm của chính bản đó. Dừng khi mã băm không khớp.

### 2B. Dựng lại từ 8 CSV

1. Xem [nguồn dữ liệu](data/raw/README.md). Giải nén vào `data/raw/` gồm `application_train.csv`, `application_test.csv`, `bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `POS_CASH_balance.csv`, `credit_card_balance.csv` và `installments_payments.csv`. Script thử tải tệp thiếu từ R2.
2. Đóng ứng dụng đang ghi DuckDB. Sao lưu bản cần giữ trước khi dựng lại. Bước nạp sẽ thay các bảng Bronze và lệnh xuất cuối sẽ thay cặp Parquet hiện tại. Không chạy lên dữ liệu đã bàn giao nếu chỉ cần thử API.
3. Chạy các lệnh theo thứ tự. Khi một bước lỗi, xử lý lỗi trước khi sang bước kế tiếp.

```powershell
& $py -m src.ingestion.load_data
if ($LASTEXITCODE -ne 0) { throw "Bronze failed" }
$dbt = (Resolve-Path .\.venv\Scripts\dbt.exe).Path
Push-Location dbt_home_credit
try {
    & $dbt build --profiles-dir . --threads 1
    if ($LASTEXITCODE -ne 0) { throw "dbt failed" }
} finally { Pop-Location }
& $py -m src.preprocessing.export_data --check-only
if ($LASTEXITCODE -ne 0) { throw "Gold failed" }
& $py -m src.preprocessing.export_data
```

- **Bronze** nạp tám bảng thô và kiểm tra số dòng. **Staging** chuẩn hóa dữ liệu, ví dụ đánh dấu số ngày làm việc bất thường.
- **Intermediate** gom theo mã, hợp đồng và kỳ trước khi ghép. Nếu ghép trực tiếp 2 khoản vay với 3 đơn cũ, một người có thể thành 6 dòng. Gom riêng rồi nối trái giữ đúng số người và giữ cả hồ sơ thiếu lịch sử.
- **Gold** có bản lõi thêm 20 cột và bản đầy đủ mặc định thêm 66 cột gồm 50 chỉ số lịch sử, 10 chỉ số tính thêm, 6 cờ nguồn. Bộ xuất kiểm theo bản đầy đủ. 187 là tổng số đặc trưng gồm cả 121 cột mô tả đã có.
- **Xuất và bàn giao**. `--check-only` kiểm bảng DuckDB. Lệnh không tùy chọn ghi hai tệp tạm, đọc lại và đối chiếu trước khi thay cặp tệp. Chỉ khi được giao phát hành, dùng `& $py -m src.preprocessing.export_data --upload` để xuất và cập nhật hai khóa `gold/` trên R2. Chờ `READY_FOR_HANDOFF` sau khi tải lại kiểm tra SHA-256. Không cần upload để demo.

### 2C. Kiểm tra đầu vào trước khi nạp

```powershell
@'
import duckdb
q = """SELECT count(*), count(DISTINCT SK_ID_CURR), min(SK_ID_CURR)
       FROM read_parquet('data/exports/gold_test.parquet')"""
print(duckdb.sql(q).fetchall()[0])
for name in ("train", "test"):
    from pathlib import Path
    file = Path(f"data/exports/gold_{name}.parquet")
    if file.exists():
        data = duckdb.read_parquet(str(file))
        print(name, data.shape, "TARGET" in data.columns)
'@ | & $py -
```

Với bản đã bàn giao, Gold test có 48.744 dòng, 48.744 mã riêng biệt, 188 cột và không có `TARGET`. Gold train có 307.511 dòng, 189 cột gồm cả `TARGET`. Nếu số liệu lệch, kiểm tra phiên bản và nguồn trước khi nạp. Dữ liệu test không có nhãn để tính độ chính xác.

<a id="s3"></a>
## 3. Khởi tạo và kết nối PostgreSQL

### 3A. Tạo tài khoản và cơ sở dữ liệu trên máy mới

Mở **SQL Shell (psql)** từ Start hoặc dùng lệnh bên dưới nếu `psql` có trong PATH. Chọn tài khoản quản trị khi tạo lần đầu. Các tên `hc_app` và `home_credit` dưới đây chỉ là ví dụ. Nếu máy đã có cơ sở dữ liệu cho dự án, bỏ qua phần tạo và giữ nguyên `.env` hiện có.

```powershell
Get-Service -Name 'postgresql*'
psql -h 127.0.0.1 -p 5432 -U postgres -d postgres
```

Dịch vụ PostgreSQL cần ở trạng thái `Running`. Nếu đang dừng, mở Services, chọn đúng dịch vụ PostgreSQL rồi Start. Nhập lệnh sau **trong psql**. Lệnh `\password` hỏi mật khẩu hai lần, không gắn mật khẩu vào câu SQL. `\q` thoát về PowerShell.

```sql
CREATE ROLE hc_app LOGIN;
\password hc_app
CREATE DATABASE home_credit OWNER hc_app;
\q
```

Nếu dùng pgAdmin, vào **Login/Group Roles → Create**. Đặt tên, nhập mật khẩu ở Definition, bật Can login. Tạo **Databases → Create → Database**, chọn tài khoản vừa tạo làm Owner. Không chạy hai lệnh bắt đầu bằng `\` của psql trong Query Tool. Dùng tài khoản ứng dụng cho các bước sau.

### 3B. Khai báo kết nối

Trong `.env` ở gốc dự án, sửa đúng dòng `DATABASE_URL`. Ví dụ bên dưới hoàn toàn giả lập. Thay tên tài khoản, mật khẩu, máy chủ, cổng và tên cơ sở dữ liệu cho khớp với máy bạn.

```dotenv
DATABASE_URL=postgresql+psycopg2://hc_app:Demo%40Only%23@127.0.0.1:5432/home_credit
```

`postgresql+psycopg2` chọn đúng driver. Trong ví dụ, `Demo@Only#` được viết thành `Demo%40Only%23`. Chỉ mã hóa phần mật khẩu một lần. Những ký tự thường gặp gồm `@ → %40`, `# → %23`, `/ → %2F`, `: → %3A`, `% → %25`. Không in DSN, không dán mật khẩu vào trang chuyển đổi. Khởi động lại ứng dụng sau khi đổi cấu hình.

### 3C. Thử kết nối trước khi ghi dữ liệu

Chạy từ gốc dự án. Đoạn này dùng chính `api.database.get_engine()` của ứng dụng. Việc tạo engine mới chỉ chuẩn bị kết nối. `SELECT 1` kiểm tra phiên làm việc thật và truy vấn thứ hai báo tài khoản có quyền tạo bảng trong schema hiện tại hay không.

```powershell
@'
from api.database import get_engine
from sqlalchemy import text
try:
    engine = get_engine()
    with engine.connect() as c:
        print("Connected:", c.scalar(text("SELECT 1")) == 1)
        print("Can create:", c.scalar(text(
            "SELECT has_schema_privilege(current_schema(), 'CREATE')")))
    engine.dispose()
except Exception as exc:
    raise SystemExit(type(exc).__name__) from None
'@ | & $py -
```

Máy mới cần `Connected: True` và `Can create: True`. Sau khi khởi tạo có thể tách tài khoản chỉ chạy API với quyền đọc bảng tra cứu, đọc và thêm vào nhật ký cùng quyền dùng sequence tương ứng. Không cấp quyền quản trị máy chủ cho dịch vụ.

<a id="s4"></a>
## 4. Nạp Gold test và kiểm tra bảng

### 4A. Nạp một lần từ máy chủ

Lệnh dưới đây cần PyArrow và tệp Gold test. Nó chạy trên **máy chủ**, bên ngoài container. Nếu có sẵn dữ liệu, đi thẳng đến 4B.

```powershell
Test-Path .\data\exports\gold_test.parquet
& $py -m api.database
```

Mong đợi thông báo nạp 48.744 hồ sơ. SQLAlchemy tạo hai bảng còn thiếu. Bộ nạp đọc 500 dòng mỗi lô, loại `TARGET`, tách `SK_ID_CURR` thành khóa, đưa các cột còn lại vào một đối tượng JSONB. Một lần nạp là một giao dịch. Mã trùng, không hợp lệ hoặc lỗi ghi làm hủy lượt nạp.

| Bảng | Một dòng đại diện cho | Dùng để làm gì? |
|---|---|---|
| `customer_features_lookup` | Một hồ sơ. `sk_id_curr` là khóa chính BIGINT. `features` chứa 187 thuộc tính có tên. | Tìm theo mã, không quét lại Parquet cho từng yêu cầu. |
| `prediction_logs` | Một lần chấm điểm thành công. `id` là khóa riêng, `sk_id_curr` tham chiếu bảng trên. | Lưu điểm, nhóm, đề xuất, t1, t2, nguồn mô hình và thời điểm. Một mã có thể xuất hiện nhiều lần. |

**Khi chạy lại**, lệnh mặc định dừng nếu bảng có dữ liệu. Chỉ sau khi sao lưu và duyệt bản Gold mới, dùng `& $py -m api.database --update` để thêm mã mới hoặc thay đặc trưng theo mã đã có. Không xóa mã vắng mặt trong bản mới. Lệnh không sửa cấu trúc bảng cũ. Với schema cũ thiếu cột, cần kế hoạch chuyển đổi riêng hoặc cơ sở dữ liệu mới.

### 4B. Kiểm tra bằng SQL

Mở Query Tool của pgAdmin trên đúng database, hoặc chạy `psql -h 127.0.0.1 -p 5432 -U hc_app -d home_credit`. Nhập mật khẩu khi psql hỏi. Kiểm tra số dòng, số khóa khác nhau, trường bị lẫn và số đặc trưng.

```sql
SELECT count(*) AS records, count(DISTINCT sk_id_curr) AS unique_ids,
       count(*) FILTER (WHERE features ? 'TARGET' OR features ? 'SK_ID_CURR') AS leaked,
       count(*) FILTER (WHERE (SELECT count(*) FROM jsonb_object_keys(features)) <> 187) AS wrong_width
FROM customer_features_lookup;
```

Bản bàn giao chuẩn trả `48744 | 48744 | 0 | 0`. Đây là phép kiểm cấu trúc. Để so nội dung cần đối chiếu thêm từng giá trị theo mã. Thoát psql bằng `\q` trước khi tiếp tục với PowerShell.

<a id="s5"></a>
## 5. Chạy predict độc lập, chưa cần API hay PostgreSQL

`ml/src/predict.py` là mô-đun suy luận của phần ML. Tệp này định nghĩa các hàm và lớp, nên gọi trực tiếp `python ml/src/predict.py` sẽ không in dự đoán. Cách dưới đây gọi đúng phương thức dịch vụ dùng, với đặc trưng đọc từ Parquet. Không ghi nhật ký, không cần tài khoản R2.

```powershell
@'
from api.demo import demo_predictor
import pyarrow.parquet as pq

predictor = demo_predictor()
for key in (100065, 100001, 100074):
    rows = pq.read_table("data/exports/gold_test.parquet",
                         filters=[("SK_ID_CURR", "=", key)]).to_pylist()
    assert len(rows) == 1
    row = rows[0]
    row.pop("SK_ID_CURR")
    result = predictor.predict(row)
    print(key, result)
'@ | & $py -
```

| Mã mẫu | Điểm demo | Nhóm | Nhãn hành động |
|---|---:|---|---|
| 100065 | 27,60% | LOW_RISK | AUTO_APPROVE |
| 100001 | 55,97% | MEDIUM_RISK | MANUAL_REVIEW |
| 100074 | 92,17% | HIGH_RISK | AUTO_REJECT |

- **Vì sao đặt trong ML?** Cùng một hàm dùng được khi đọc tệp, trong kiểm thử và khi nhận HTTP. Thay cách lưu hồ sơ không làm thay đổi quy tắc chấm điểm. `api/main.py` điều phối, `api/schemas.py` kiểm tra JSON, `api/database.py` đọc và ghi dữ liệu.
- **Đầu vào** là một tập tên cột và giá trị. `Predictor.load` nạp bộ tiền xử lý và mô hình đã học, kiểm tra thứ tự lớp [0, 1], tên cột và ngưỡng. `demo_predictor()` tạo riêng mô hình minh họa trong bộ nhớ. Không tự chọn demo nếu thiếu mô hình nhóm.
- **Cách tính**. `Predictor.predict` lấy cột đúng thứ tự, phân biệt thiếu cột với một giá trị trống. `predict_proba` trả hai xác suất cho hai lớp. Chương trình kiểm tra kích thước, tổng và khoảng hợp lệ rồi lấy xác suất lớp 1. Trong demo, mô hình logistic chỉ dùng tỷ lệ tín dụng trên thu nhập. Hồ sơ 100001 có tỷ lệ xấp xỉ 4,2133 lần và cho điểm 0,559684.
- **Phân tầng**. `classify_risk` so điểm gốc trước khi làm tròn. Dưới t1 là nhóm thấp, từ t1 đến dưới t2 là nhóm giữa, từ t2 trở lên là nhóm cao. Demo đặt t1 = 0,35 và t2 = 0,65. Hai trường hợp bằng ngưỡng thuộc nhóm giữa và nhóm cao.
- **Đầu ra** gồm `probability`, `risk_tier`, `action` và `model_source`. API thêm mã. Nhãn chỉ minh họa đề xuất, không thực thi quyết định cho vay.

<a id="s6"></a>
## 6. Đóng gói và khởi động dịch vụ

### 6A. Docker Desktop trên Windows

**Cách đóng gói.** Image là bản đóng gói mã và môi trường Python. Container là tiến trình chạy từ image. Tệp `Dockerfile` bắt đầu từ Python 3.12 slim. Docker đọc khối từ `# Dependencies for API` đến `# End API` trong `requirements.txt` qua đầu vào chuẩn của pip, kiểm tra phụ thuộc và thử import. Giữ hai dòng đánh dấu khi sửa thư viện. Cả dự án chỉ có một danh mục thư viện. Máy chủ cài toàn bộ, container chỉ cài nhóm API và suy luận. Vì thế không cần mang dbt, PyArrow, notebook hay dữ liệu thô vào image.

**Cách kết nối.** `.dockerignore` chỉ cho phép các tệp cần để dựng image. Compose gắn `.env`, `models/` và `ml/configs/` lúc chạy ở chế độ chỉ đọc. Container dùng tài khoản thường và không ghi lên hệ thống tệp chính. Trong container, `localhost` là chính container. Với DSN trỏ về máy cục bộ, ứng dụng chuyển tên máy sang `host.docker.internal` để tới PostgreSQL của máy Windows. Không cần sửa URL dùng cho Python trực tiếp. Chỉ dùng cách này với môi trường Docker được tin cậy.

**Các lệnh thực hiện.** Mở Docker Desktop, đợi máy chủ Docker sẵn sàng. Từ gốc dự án, kiểm tra bước 4 trước khi chạy.

```powershell
docker info --format '{{.ServerVersion}}'
docker compose version
$env:DEMO_MODE = "1"
$env:API_PORT = "8010"
docker compose config --quiet
docker compose build api
if ($LASTEXITCODE -ne 0) { throw "Build failed" }
docker compose up -d --no-build --wait --wait-timeout 120 api
docker compose ps
```

1. `config --quiet` kiểm tra Compose mà không in cấu hình. `build` tạo image. Lần đầu cần Internet để tải image nền và gói Python.
2. `up -d` chạy nền. `--wait` chờ kiểm tra sức khỏe. Cần thấy `running`, `healthy` và ánh xạ `127.0.0.1:8010->8000/tcp`. Mở [Swagger Docker](http://127.0.0.1:8010/docs).
3. Sau khi sửa mã, dùng `docker compose up -d --build --wait api`. Nếu chỉ đổi `.env` hoặc tệp mô hình, dùng `docker compose up -d --force-recreate --wait api` để đọc lại. Giữ đúng `DEMO_MODE` ở cửa sổ đang chạy lệnh.
4. `docker compose stop api` tạm dừng. `docker compose start api` chạy lại container cũ. `docker compose down` gỡ container và mạng Compose. PostgreSQL và dữ liệu trên máy chủ vẫn còn. Dịch vụ hiện chỉ dành cho máy nội bộ, chưa có xác thực người dùng.

### 6B. Chạy bằng Python khi không dùng Docker

Uvicorn mở cổng 8000, nhận HTTP và chuyển vào FastAPI. Giữ cửa sổ này mở, dùng cửa sổ khác cho bước 7. Tắt bằng Ctrl+C.

```powershell
$env:DEMO_MODE = "1"
& $py -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

Mở [Swagger Python](http://127.0.0.1:8000/docs). Hai cách cùng dùng PostgreSQL trên máy chủ. Chỉ cần chọn một.

<a id="s7"></a>
## 7. Gọi API và đối chiếu nhật ký

### 7A. Dùng Swagger hoặc PowerShell

Trong `/docs`, chọn **GET /health → Try it out → Execute**. Trạng thái 200, `status = ok` và `model_source = demo` cho biết API đã có mô hình, đọc được hai bảng và tìm thấy các cột cần thiết trong một hồ sơ mẫu. Kiểm tra này chưa thử ghi log.

Chọn **POST /predict → Try it out**, thay Request body bằng `{"SK_ID_CURR":100001}` rồi bấm **Execute**. Nhìn Response body dưới mã 200. Chỉ gửi số nguyên dương, không gửi nhãn hoặc thông tin cá nhân. Nếu giao diện không tải được, chạy PowerShell. Đổi cổng về 8000 khi dùng Python trực tiếp.

```powershell
$base = "http://127.0.0.1:8010"
Invoke-RestMethod "$base/health"
$body = @{ SK_ID_CURR = 100001 } | ConvertTo-Json -Compress
$r = Invoke-RestMethod "$base/predict" -Method Post -ContentType "application/json" -Body $body
$r | Format-List SK_ID_CURR,probability,risk_tier,action,model_source
```

Phản hồi mẫu đã làm tròn khi trình bày.

```json
{
  "SK_ID_CURR": 100001,
  "probability": 0.559684,
  "risk_tier": "MEDIUM_RISK",
  "action": "MANUAL_REVIEW",
  "model_source": "demo"
}
```

### 7B. Đọc lại bản ghi

Mỗi lần POST thành công tạo một dòng mới. Không tự động gửi lại nếu mất phản hồi, hãy kiểm tra nhật ký trước. Trong pgAdmin hoặc psql chạy truy vấn chỉ đọc bên dưới.

```sql
SELECT id, created_at, sk_id_curr, probability, t1, t2, risk_tier, action, model_source
FROM prediction_logs
WHERE sk_id_curr = 100001 AND model_source = 'demo'
ORDER BY id DESC LIMIT 2;
```

So mã, điểm đầy đủ, nhóm, đề xuất và nguồn với phản hồi. Dòng mới có `id` riêng. Ngưỡng trong nhật ký giải thích vì sao 0,559684 thuộc khoảng [0,35; 0,65). Khi ghi thất bại, giao dịch bị hủy và API không trả thành công.

### 7C. Tái lập biểu đồ phân nhóm trong báo cáo

Chạy đoạn sau trên máy có Gold test. Đoạn này gọi cùng phương thức cho từng dòng, không gửi 48.744 yêu cầu HTTP và không ghi vào PostgreSQL. Có thể mất vài phút.

```powershell
@'
from collections import Counter
import pyarrow.parquet as pq
from api.demo import demo_predictor

model = demo_predictor()
rows = pq.read_table("data/exports/gold_test.parquet",
                     columns=["APP_CREDIT_INCOME_RATIO"])
counts = Counter(model.predict(r)["risk_tier"] for r in rows.to_pylist())
for tier in ("LOW_RISK", "MEDIUM_RISK", "HIGH_RISK"):
    print(tier, counts[tier], f"{counts[tier]/sum(counts.values()):.2%}")
'@ | & $py -
```

Kết quả demo trên bản Gold đã bàn giao là 15.575 thấp, 26.549 trung bình và 6.620 cao. Đây là phân bố **đầu ra mô phỏng**, không phải tỷ lệ vỡ nợ quan sát được.

<a id="s8"></a>
## 8. Chạy mô hình của nhóm và đối chiếu bản demo

**Bản tích hợp ngày 27/12/2026.** Mã nguồn từ `origin/main` tại `73daaf5` có bộ tiền xử lý và ngưỡng của nhóm. Mô hình đã học được lưu riêng trên R2, không nằm trong Git. Dịch vụ demo ở [cổng 8010](http://127.0.0.1:8010/docs) và dịch vụ dùng mô hình nhóm ở [cổng 8011](http://127.0.0.1:8011/docs) dùng chung PostgreSQL. Khi xem nhật ký, lọc theo nguồn và thời điểm. [Báo cáo triển khai](docs/Bao_cao_Trien_khai_API_Duc_Linh.pdf) trình bày mô hình chính thức ở cổng 8011, kết quả trên 48.744 hồ sơ Gold test và đánh giá của nhóm trên 61.503 hồ sơ có nhãn.

### 8A. Nạp bộ mô hình và ngưỡng khớp nhau

1. Dùng `ml/src/preprocess.py` và `ml/configs/thresholds.json` cùng bản. Mô hình ghép 60% XGBoost và 40% LightGBM. Cả hai nhận 187 cột đầu vào Gold rồi chọn 132 đặc trưng bên trong pipeline. Giữ nguyên 187 cột khi gọi mô hình. Chỉ nạp joblib từ nguồn nhóm kiểm soát vì quá trình đọc có thể thực thi mã.
2. Đặt `models/best_model.joblib` và `ml/configs/thresholds.json`. Tệp JSON chứa hai số `t1`, `t2` thỏa `0 ≤ t1 < t2 ≤ 1`, chọn bằng dự đoán ngoài mẫu qua kiểm định chéo trên phần huấn luyện. Không đổi tên ngưỡng demo thành ngưỡng chính thức.
3. Chạy lại bước 1A sau khi nhận mã. Bản này dùng scikit-learn 1.9.1 đúng phiên bản lưu mô hình. Docker cài thêm libgomp1 và hai thư viện cây từ khối API. Pipeline phải có `classes_ = [0, 1]`, `feature_names_in_` không chứa khóa hay nhãn và phương thức `predict_proba`.
4. Khi thiếu mô hình local nhưng đã có ngưỡng và quyền đọc R2, API tìm khóa `models/best_model.joblib` và nạp từ bộ nhớ. Nhánh này đã được kiểm thử bằng phản hồi giả lập. Thiếu cả hai nguồn hoặc thiếu ngưỡng dẫn đến 503. API không tự đổi sang demo.
5. Dùng tên dự án Compose riêng để giữ bản demo. Làm lại bước 7 với cổng 8011 và nguồn `local` hoặc `r2`. Chạy trong cửa sổ PowerShell riêng để biến cổng của bản demo vẫn là 8010.

```powershell
$env:DEMO_MODE = "0"
$env:API_PORT = "8011"
docker compose -p hc-main up -d --build --wait api
Invoke-RestMethod http://127.0.0.1:8011/health
```

Xác nhận nguồn là `local` hoặc `r2`. So một hồ sơ với đúng phiên bản pipeline và đúng ngưỡng. Khi thử độc lập với mô hình local ở bước 5, thay dòng `predictor = demo_predictor()` bằng ba dòng sau.

```python
from pathlib import Path
from ml.src.predict import Predictor
predictor = Predictor.load(Path("models/best_model.joblib"), Path("ml/configs/thresholds.json"))
```

Để dừng riêng bản nhóm, chạy `docker compose -p hc-main down`. Bản demo ở bước 6 vẫn độc lập. Khi thử lại bước 5 với mô hình nhóm, giữ nguyên toàn bộ các cột sau khi bỏ mã. Mục 7C chỉ dùng được cho mô hình demo một cột.

### 8B. So sánh trên cùng 48.744 mã Gold test

| Mức rủi ro | Demo (35% và 65%) | Mô hình nhóm (6,5% và 28%) |
|---|---:|---:|
| Thấp | 15.575 | 30.910 |
| Trung bình | 26.549 | 16.201 |
| Cao | 6.620 | 1.633 |

Có 28.688 mã đổi nhóm (58,85%). Cả mô hình và cặp ngưỡng đều thay đổi. Ví dụ khi giữ nguyên điểm của mô hình nhóm nhưng áp ngưỡng cũ, chỉ 14 hồ sơ đạt mức cao. Khi áp đúng ngưỡng mới thì có 1.633 hồ sơ ở mức cao. Ngưỡng nhị phân 16,5% trong báo cáo Kaggle dùng cho một bài toán khác, không dùng để phân ba nhóm.

| Mã | Demo | Mô hình nhóm | Nhóm mới |
|---|---:|---:|---|
| 100065 | 27,60% | 2,13% | LOW_RISK |
| 100001 | 55,97% | 3,09% | LOW_RISK |
| 100074 | 92,17% | 4,00% | LOW_RISK |
| 100005 | 37,40% | 14,29% | MEDIUM_RISK |
| 100107 | 32,14% | 29,94% | HIGH_RISK |

Năm hồ sơ đã được đối chiếu giữa Parquet, Python, API và nhật ký PostgreSQL. Để tự lặp lại phép so sánh toàn tập, dùng PowerShell ở thư mục gốc khi đã có mô hình local. Đoạn này chỉ đọc dữ liệu và tính theo lô.

```powershell
@'
from pathlib import Path
import numpy as np
import pandas as pd
from api.demo import demo_predictor
from ml.src.predict import Predictor

x = pd.read_parquet("data/exports/gold_test.parquet").set_index("SK_ID_CURR")
assert x.index.is_unique and "TARGET" not in x
demo = demo_predictor()
team = Predictor.load(Path("models/best_model.joblib"), Path("ml/configs/thresholds.json"))
def groups(p):
    scores = p.model.predict_proba(x[list(p.model.feature_names_in_)])[:, 1]
    return np.searchsorted([p.t1, p.t2], scores, side="right")
old, new = groups(demo), groups(team)
print("Demo", np.bincount(old), "Team", np.bincount(new))
print("Changed", (old != new).sum(), "Total", len(x))
'@ | & $py -
```

**Kiểm tra chéo hai môi trường.** Khi tính theo lô từ Parquet trên Windows và đọc PostgreSQL trong Docker, cả 48.744 mã đều được xếp cùng nhóm. Có 22 mã lệch điểm tuyệt đối hơn 1e-10, lớn nhất 8,94 × 10⁻⁹ sau khi ghép mô hình. Chênh lệch chủ yếu nằm ở nhánh XGBoost. Windows chạy XGBoost 3.4.1, Docker chạy xgboost-cpu 3.5.0. Khi kiểm thử liên môi trường, cần kiểm tra cả sai số điểm và nhãn ở hai bên ngưỡng. Đây là phép so theo lô, chỉ năm mã trong bảng trên được gửi qua HTTP.

Gold test không có nhãn nên tỷ lệ đổi nhóm không đo độ chính xác. Kết quả đánh giá tập giữ lại do nhóm cung cấp nằm ở [báo cáo Task 20](docs/Bao_cao_Task_20_Danh_gia_va_chon_nguong.pdf).

<a id="s9"></a>
## 9. Chẩn đoán theo triệu chứng

| Hiện tượng | Kiểm tra tiếp |
|---|---|
| Thiếu thư viện, Python không tìm thấy `api` | Chạy ở gốc dự án, kiểm tra lại `$py`, cài đúng môi trường tại 1A. Dùng `-m` cho các module. |
| Không kết nối được PostgreSQL | Kiểm tra dịch vụ, cổng, tên DB, mật khẩu mã hóa URL đúng một lần và biến môi trường ghi đè. Làm lại 3C. |
| Docker báo unhealthy, chạy Python lại được | Kiểm tra Docker Desktop có truy cập được PostgreSQL qua `host.docker.internal`. Chỉ cho phép nguồn cần thiết theo cấu hình quản trị. Không mở rộng cổng ra Internet. Có thể dùng 6B. |
| Cổng bị chiếm | Chọn cổng còn trống, ví dụ `$env:API_PORT = "8012"`, tạo lại đúng container và đổi cổng trong URL. |
| 404 | Mã hợp lệ nhưng chưa có trong Gold test. Thử 100001. |
| 422 | Sửa kiểu dữ liệu hoặc xóa trường thừa. Không dùng `"100001"` thay cho `100001`. |
| 500 | Kiểm tra cột đầu vào, kiểu dữ liệu và hai xác suất đầu ra của mô hình. |
| 503 | Kiểm tra `/health`, model, tệp ngưỡng, quyền đọc hai bảng, quyền INSERT và sequence. `/health` có thể thành công ngay cả khi thiếu quyền ghi. |

## Báo cáo đi kèm

- [Báo cáo quy trình triển khai, biểu đồ predict và hướng dẫn nghiệm thu](docs/Bao_cao_Trien_khai_API_Duc_Linh.pdf)
- [Intermediate, Gold và đối chiếu tệp bàn giao](docs/Bao_cao_Intermediate_va_Gold.pdf)
- [Báo cáo chuẩn hóa Staging](docs/Tong_hop_chuan_hoa_Staging.pdf)
- [Báo cáo khám phá dữ liệu](docs/Home_Credit_Tong_hop_EDA.pdf)
