-- Giữ nguyên từng dòng và nhãn của Staging train.
-- Mỗi nguồn lịch sử chỉ còn tối đa một dòng mỗi hồ sơ.
-- Nối trái để bảo toàn mã hồ sơ kể cả khi thiếu lịch sử.
{{ gold_from_application(ref('stg_application_train')) }}
