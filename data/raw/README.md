# Raw Dataset — Home Credit Default Risk

## 1. Nguồn dữ liệu (Data Source)
* **Tên bộ dữ liệu:** Home Credit Default Risk
* **Nguồn gốc:** [Kaggle Competition - Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
* **Phạm vi sử dụng:** 8 bảng dữ liệu quan hệ chính (tổng dung lượng ~2.68 GB).

## 2. Danh sách các tệp bắt buộc trong thư mục này
| Tên tệp | Số dòng | Mô tả ngắn gọn |
| :--- | :---: | :--- |
| `application_train.csv` | 307,511 | Hồ sơ đăng ký vay tập huấn luyện (có nhãn `TARGET`) |
| `application_test.csv` | 48,744 | Hồ sơ đăng ký vay tập kiểm tra (không có `TARGET`) |
| `bureau.csv` | 1,716,428 | Lịch sử tín dụng của khách hàng tại các tổ chức tài chính khác |
| `bureau_balance.csv` | 27,299,925 | Trạng thái hàng tháng của các khoản vay trong `bureau` |
| `previous_application.csv` | 1,670,214 | Các đơn xin vay trước đây tại Home Credit |
| `POS_CASH_balance.csv` | 10,001,358 | Số dư hàng tháng các khoản vay tiêu dùng / tiền mặt trước đây |
| `credit_card_balance.csv` | 3,840,312 | Số dư thẻ tín dụng hàng tháng trước đây |
| `installments_payments.csv` | 13,605,401 | Lịch sử thanh toán từng kỳ của các khoản vay trước đây |

## 3. Hướng dẫn tải dữ liệu về máy local
**Cách A (Qua Kaggle CLI):**
```powershell
kaggle competitions download -c home-credit-default-risk -p data/raw
Expand-Archive -Path data/raw/home-credit-default-risk.zip -DestinationPath data/raw -Force
```
**Cách B (Tải thủ công):**
Truy cập link Kaggle phía trên, nhấn Download All, giải nén toàn bộ các file .csv và đặt trực tiếp vào thư mục data/raw/ này trước khi chạy python src/ingestion/load_data.py.