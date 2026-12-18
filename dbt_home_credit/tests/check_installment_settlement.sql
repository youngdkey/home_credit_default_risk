-- Kiểm tra kỳ đã đến hạn và mốc trả đủ đều nằm trước ngày nộp hồ sơ.
-- Chỉ khoản có nghĩa vụ dương và trả đủ mới có ngày hoàn thành.
-- Kỳ thiếu tiền trả không được gán ngày hoàn thành hoặc trễ hạn bằng 0.
select count(*) as violations
from {{ ref('int_installment_periods') }}
where DAYS_INSTALMENT >= 0 or fully_paid_day >= 0
   or ((fully_paid_day is not null) is distinct from
       (scheduled > 0 and paid is not null and paid >= scheduled))
having count(*) > 0
