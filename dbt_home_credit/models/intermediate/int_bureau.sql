-- Một SK_ID_BUREAU là một khoản, khóa đã được kiểm tra ở Staging.
-- Giữ các khoản đã mở và được cập nhật trước ngày nộp hồ sơ.
-- Đếm theo hồ sơ, không cộng số tiền của các loại tiền tệ khác nhau.
select SK_ID_CURR, count(*) as BUR_LOAN_COUNT
from {{ ref('stg_bureau') }}
where DAYS_CREDIT < 0 and DAYS_CREDIT_UPDATE < 0
group by SK_ID_CURR
