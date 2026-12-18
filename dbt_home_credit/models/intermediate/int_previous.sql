-- Một SK_ID_PREV là một đơn đã có quyết định.
-- Chỉ dùng quyết định trước ngày nộp hồ sơ hiện tại.
-- Đếm một lần mỗi đơn, không nối với các bảng nhiều dòng theo hợp đồng.
select SK_ID_CURR, count(*) as PREV_APPLICATION_COUNT
from {{ ref('stg_previous_application') }}
where DAYS_DECISION < 0
group by SK_ID_CURR
