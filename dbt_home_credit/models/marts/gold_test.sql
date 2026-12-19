-- Dùng riêng Staging test, không tạo nhãn.
-- Ghép cùng các nguồn theo đúng thứ tự cột của train.
-- Mỗi hồ sơ xuất hiện một lần, lịch sử thiếu giữ NULL.
{{ gold_from_application(ref('stg_application_test')) }}
