# Home Credit Default Risk

## Mở nhanh Web Demo V2 trên Windows

Mở PowerShell tại thư mục dự án chứa `requirements.txt`. Khi đã có mô hình và Gold Test, cô có thể **bỏ qua toàn bộ quy trình xử lý dữ liệu, huấn luyện và nạp PostgreSQL**.

**1. Cài đặt một lần** với Python 3.12 hoặc 3.13 và Internet. Nếu đã cài thư viện vào `.venv`, chuyển thẳng đến bước 2.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Mỗi lần mở web**, sao chép và chạy cả khối lệnh sau trong PowerShell. Trình duyệt sẽ tự mở khi ứng dụng sẵn sàng.

```powershell
Start-Job {
    $url = "http://127.0.0.1:8000/"
    for ($i = 0; $i -lt 60; $i++) {
        try {
            Invoke-WebRequest -UseBasicParsing $url -TimeoutSec 1 | Out-Null
            Start-Process $url
            break
        } catch { Start-Sleep -Milliseconds 500 }
    }
} | Out-Null
.\.venv\Scripts\python.exe -m uvicorn api.main:app
```

**3. Thử tra cứu.** Nếu trình duyệt chưa tự mở sau khi thấy `Application startup complete`, nhấn [Mở Web Demo V2](http://127.0.0.1:8000/). Trong mục **Thẩm định**, tra cứu mã `100107` để kiểm tra điểm **29,94%**, xem SHAP hoặc thử What-if. Giữ PowerShell mở trong lúc dùng web và nhấn `Ctrl+C` để dừng.

Nếu PowerShell báo thiếu `DATABASE_URL`, V2 vẫn tra cứu được từ Gold Test. Cô không cần tạo `.env` cho phần demo này.

<details>
<summary>Các tệp cần có để chạy nhanh và xem kết quả</summary>

- `models/best_model.joblib` chứa mô hình đã huấn luyện.
- `data/exports/gold/gold_test.parquet` chứa 48.744 hồ sơ để tra cứu.
- `data/exports/evaluation/evaluation_metrics.json` cung cấp chỉ số trên trang Tổng quan, gồm Recall 77,06% trên tập kiểm tra độc lập 61.503 hồ sơ.
- Giữ nguyên các tệp cấu hình trong `ml/configs/`. Demo không cần `gold_train.parquet` hoặc dữ liệu CSV gốc.

Ứng dụng đọc các tệp đã có trên máy. Nếu thiếu mô hình và Gold Test, lệnh mở web không tự dựng dữ liệu hoặc huấn luyện lại.

</details>

---

**Bài toán:** Dự đoán xác suất vỡ nợ tín dụng (`TARGET = 1`) cho hồ sơ vay cá nhân và phân tầng 3 mức quyết định (`LOW_RISK`, `MEDIUM_RISK`, `HIGH_RISK`), tích hợp giải thích SHAP cục bộ, mô phỏng What-if và dịch vụ FastAPI + PostgreSQL.

## 1. Dataset

**Home Credit Default Risk** — Kaggle Competition. Dữ liệu gốc không lưu trên GitHub; xem hướng dẫn tải chi tiết tại `data/raw/README.md`.

- Nguồn: https://www.kaggle.com/competitions/home-credit-default-risk/data
- Gồm 8 bảng quan hệ (~56,2 triệu dòng): `application_train.csv` (307.511 dòng), `application_test.csv` (48.744 dòng), `bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `POS_CASH_balance.csv`, `credit_card_balance.csv`, `installments_payments.csv`.
- Nhãn: `TARGET = 0` (trả đúng hạn); `TARGET = 1` (gặp khó khăn thanh toán, ~8,07% trên tập train).

## 2. Cấu trúc repo

```text
home-credit-default-risk/
├── models/best_model.joblib
├── api/
│   ├── static/index.html
│   ├── database.py
│   ├── demo.py
│   ├── main.py
│   └── schemas.py
├── data/
│   ├── exports/
│   │   ├── gold/{gold_train.parquet,gold_test.parquet}
│   │   ├── evaluation/evaluation_metrics.json
│   │   └── training/feature_names.json
│   └── raw/README.md
├── dbt_home_credit/
│   ├── macros/
│   ├── models/{staging,intermediate,marts}/
│   ├── tests/
│   ├── dbt_project.yml
│   └── profiles.yml
├── ml/
│   ├── configs/
│   │   ├── model_config.yaml
│   │   ├── policy_sensitivity.json
│   │   └── thresholds.json
│   ├── notebooks/
│   │   ├── 01_eda_*.ipynb ... 09_feature_selection_eda.ipynb
│   │   ├── 10_shap_analysis.ipynb
│   │   └── 11_business_impact_and_whatif.ipynb
│   └── src/
│       ├── preprocess.py
│       ├── feature_analysis.py
│       ├── train.py
│       ├── evaluate.py
│       └── predict.py
├── src/
│   ├── ingestion/load_data.py
│   ├── preprocessing/export_data.py
│   └── utils/{database.py, storage.py}
├── tests/
│   ├── test_api.py
│   ├── test_data.py
│   ├── test_export_data.py
│   ├── test_preprocess.py
│   ├── test_train.py
│   ├── test_evaluate.py
│   ├── test_serving.py
│   └── test_whatif_explain.py
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

| Thành phần | Vai trò |
|---|---|
| `src/utils/storage.py` | Đồng bộ dữ liệu thô, dữ liệu Gold và mô hình với Cloudflare R2 |
| `src/ingestion/load_data.py` | Nạp 8 tệp CSV vào schema `bronze` trong DuckDB |
| `dbt_home_credit/` | Chuẩn hóa Staging, tổng hợp lịch sử theo `SK_ID_CURR` (Intermediate) và ghép Gold |
| `src/preprocessing/export_data.py` | Kiểm tra hợp đồng dữ liệu và xuất cặp Gold Parquet |
| `ml/src/preprocess.py` | Chia Stratified 80/20 và dựng `Pipeline` tiền xử lý chống data leakage |
| `ml/src/train.py` | Chạy 5-Fold CV (4 mô hình), tuning Optuna (XGBoost, LightGBM) và Weighted Ensemble |
| `ml/src/evaluate.py` | Quét ngưỡng nhị phân `t*`, cặp ngưỡng 3 tầng `(T1, T2)`, độ nhạy công suất và Hold-out |
| `ml/src/predict.py` | Suy luận phân tầng, tính lại biến Gold cho What-if/hồ sơ mới và Local SHAP |
| `api/` | Dịch vụ FastAPI (`/health`, `/predict`, `/predict/explain`, `/predict/what-if`, `/predict/manual`, `/policy/sensitivity`), PostgreSQL và Web Demo UI (`GET /`) |
| `tests/` | Bộ kiểm thử tự động `pytest` cho Gold export, ML pipeline, API và ràng buộc nhập liệu |

## 3. Quy trình đầy đủ cho nhóm phát triển

Chỉ thực hiện các bước bên dưới khi muốn dựng lại dữ liệu, huấn luyện mô hình hoặc dùng PostgreSQL. Bước 2 cần `gold_train.parquet`. Nếu đã có mô hình và Gold Test, có thể chuyển thẳng đến bước 3 để nạp PostgreSQL.

Yêu cầu Windows PowerShell, Python 3.12–3.13, PostgreSQL Server (cho chế độ tra cứu/log thật) và tùy chọn Docker Desktop.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Điền `DATABASE_URL` (PostgreSQL) và khóa R2 (nếu dùng Cloudflare R2) vào `.env`.

**1) Chuẩn bị dữ liệu & dựng tầng Gold (chạy khi dựng lại từ 8 CSV):**

```powershell
python -m src.ingestion.load_data
cd dbt_home_credit; dbt build --profiles-dir . --threads 1; cd ..
python -m src.preprocessing.export_data
```

Lệnh xuất ghi lại hai tệp Parquet trong `data/exports/gold/`. Nếu dùng R2, giữ nguyên khóa `gold/` và `models/` trên dịch vụ.

**2) Huấn luyện và đánh giá mô hình:**

```powershell
python -m ml.src.train
python -m ml.src.evaluate
```

Huấn luyện lại sẽ cập nhật `models/best_model.joblib` và `data/exports/training/feature_names.json`. Bước đánh giá dùng dự đoán OOF từ bước huấn luyện và ghi kết quả vào `data/exports/evaluation/evaluation_metrics.json`.

Có thể giới hạn công suất thẩm định thủ công khi tối ưu ngưỡng bằng `python -m ml.src.evaluate --max-manual-rate 0.25`.

**3) Nạp PostgreSQL và chạy Web Demo**

Chỉ chạy lệnh sau trong môi trường `.venv` khi đã có Gold Test và bảng tra cứu PostgreSQL chưa có dữ liệu. Nếu bảng đã có dữ liệu, bỏ qua bước nạp.

```powershell
python -m api.database
```

**Chạy lại Web Demo với PostgreSQL.** Khi đã có `.venv`, `.env`, mô hình và dữ liệu, bảo đảm PostgreSQL đang chạy. Dùng bước 2 ở đầu README để tự mở trình duyệt. Khi phát triển, có thể dùng lệnh sau để máy chủ tự khởi động lại mỗi khi mã nguồn thay đổi.

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --reload
```

- [Web Demo V2](http://127.0.0.1:8000/) hỗ trợ điều chỉnh công suất, tra cứu, What-if, tạo hồ sơ mới và SHAP.
- Tài liệu API Swagger: `http://127.0.0.1:8000/docs`
- Chế độ mô phỏng bằng dữ liệu giả dùng `$env:DEMO_MODE="1"`. Lệnh Docker bên dưới dùng mô hình thật và PostgreSQL.

```powershell
$env:DEMO_MODE = "0"; $env:API_PORT = "8011"
docker compose up -d --build --wait api
```

**4) Chạy kiểm thử tự động:**

```powershell
python -m pytest -v
```

## 4. Thiết kế thực nghiệm

```text
8 bảng CSV → DuckDB Bronze → dbt Staging & Intermediate → Gold (307.511 train / 48.744 test, 187 cột)
     ↓
Chia Stratified 80% Development (246.008) / 20% Hold-out Test (61.503)
     ↓
DEVELOPMENT: 5-Fold Stratified CV (fit Pipeline trong từng fold) → Chọn lọc Pruned-132 đặc trưng
     ↓
Optuna Tuning (XGBoost & LightGBM) → Weighted Soft-Voting Ensemble (0.6 XGBoost + 0.4 LightGBM)
     ↓
Quét OOF tìm ngưỡng Kaggle t* = 0,165 và cặp ngưỡng 3 tầng (T1 = 0,065; T2 = 0,28) theo chi phí 10 : 0,7 : 1
     ↓
Chấm điểm 1 lần trên 20% Hold-out Test → Phân tích SHAP & phục vụ FastAPI
```

## 5. Kết quả thực nghiệm

### 5.1. Dữ liệu

Gold Train có **307.511** hồ sơ (tỷ lệ vỡ nợ ~8,07%), tổng **187** đặc trưng và rút gọn còn **132** đặc trưng (`Pruned-132`) sau chọn lọc.

| Tập dữ liệu | Tổng số mẫu | Vỡ nợ (`TARGET = 1`) | Tỷ lệ vỡ nợ |
|---|---:|---:|---:|
| Development (80%, 5-Fold CV) | 246.008 | 19.860 | 8,07% |
| Hold-out Test (20%) | 61.503 | 4.965 | 8,07% |
| Gold Test (không nhãn) | 48.744 | — | — |

### 5.2. Kết quả 5-Fold CV, Tuning & Ensemble trên Development

| Mô hình / Ứng viên | ROC-AUC (Baseline → Tuned/Blend) | PR-AUC (Baseline → Tuned/Blend) |
|---|---:|---:|
| Logistic Regression | 0,7680 | 0,2524 |
| Random Forest (`weighted=True`) | 0,7628 | 0,2438 |
| LightGBM | 0,7812 → 0,7826 | 0,2711 → 0,2718 |
| XGBoost | 0,7832 → 0,7841 | 0,2732 → 0,2751 |
| **Ensemble (0,6 XGBoost + 0,4 LightGBM)** | **0,7852** *(OOF: 0,78516)* | **0,2763** *(OOF: 0,27585)* |

### 5.3. Đánh giá trên Hold-out Test (61.503 hồ sơ) & Chính sách 3 tầng

Trên Hold-out Test, mô hình Ensemble đạt **ROC-AUC = 0,78699**, **PR-AUC = 0,28738**, và tối ưu `F1` tại `t* = 0,165` tăng từ `0,0831` (`t = 0,5`) lên `0,3379`.

| Chính sách ra quyết định | Phân bổ (`LOW / MED / HIGH`) | Tỷ lệ vỡ nợ thực tế từng nhóm | Tổng chi phí (`10 : 0,7 : 1`) |
|---|---|---|---:|
| Ngưỡng mặc định (`t = 0,5`) | 99,38% / 0% / 0,62% | 7,76% / — / 58,27% | 47.589,0 |
| 2 tầng tối ưu (`t = 0,085`) | 70,75% / 0% / 29,25% | 3,56% / — / 18,99% | 30.064,0 |
| **3 tầng (`T1 = 0,065; T2 = 0,28`)** | **61,84% / 33,76% / 4,40%** | **2,99% / 13,26% / 39,62%** | **27.557,4** *(-8,34% vs 2 tầng)* |

### 5.4. Kiểm chứng nộp Kaggle (48.744 hồ sơ Test)

Khi nộp dự đoán xác suất của mô hình Ensemble lên hệ thống chấm điểm Kaggle Home Credit Default Risk:

| Mốc đánh giá | Số hồ sơ | ROC-AUC |
|---|---:|---:|
| 5-Fold OOF (Development) | 246.008 | 0,78516 |
| Hold-out Test nội bộ (20%) | 61.503 | 0,78699 |
| **Kaggle Public Leaderboard** | **48.744** *(subset)* | **0,78524** |
| **Kaggle Private Leaderboard** | **48.744** *(subset)* | **0,78326** |

Mức chênh lệch giữa OOF (`0,78516`), Public (`0,78524`) và Private (`0,78326`) rất nhỏ, xác nhận mô hình tổng quát hóa ổn định trên dữ liệu ẩn.
