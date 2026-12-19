-- Mỗi SK_ID_PREV là một đơn. Chỉ dùng quyết định trước ngày nộp hồ sơ hiện tại.
-- Tỷ lệ duyệt và từ chối chia cho toàn bộ đơn, kể cả đơn hủy hoặc bỏ đề nghị.
-- Tính tỷ lệ cấp/yêu cầu trên từng đơn có mẫu số khác 0 trước khi lấy trung bình.
select SK_ID_CURR,
       count(*) as PREV_APPLICATION_COUNT,
       count(*) filter (where NAME_CONTRACT_STATUS = 'Approved') as PREV_APPROVED_COUNT,
       count(*) filter (where NAME_CONTRACT_STATUS = 'Refused') as PREV_REFUSED_COUNT,
       PREV_APPROVED_COUNT / nullif(PREV_APPLICATION_COUNT, 0) as PREV_APPROVED_RATIO,
       PREV_REFUSED_COUNT / nullif(PREV_APPLICATION_COUNT, 0) as PREV_REFUSED_RATIO,
       avg(AMT_CREDIT / nullif(AMT_APPLICATION, 0) order by SK_ID_PREV) as PREV_CREDIT_APP_RATIO_MEAN,
       avg({{ exact_amount('AMT_CREDIT') }}) as PREV_AMT_CREDIT_MEAN,
       avg({{ exact_amount('AMT_ANNUITY') }}) as PREV_AMT_ANNUITY_MEAN,
       avg(CNT_PAYMENT) as PREV_CNT_PAYMENT_MEAN,
       max(DAYS_DECISION) as PREV_DAYS_DECISION_MAX
from {{ ref('stg_previous_application') }}
where DAYS_DECISION < 0
group by SK_ID_CURR
