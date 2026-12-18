-- Một kỳ được xác định bởi khoản, số kỳ, phiên bản lịch và ngày đến hạn.
-- Đối chiếu chủ khoản riêng. Một kỳ có thể gồm nhiều dòng trả.
-- Kiểm tra tiền theo lịch thống nhất, chỉ ghi nhận một lần cho mỗi kỳ.
-- Chỉ cộng các lần trả có ngày trước mốc hồ sơ. Thiếu thông tin trả giữ NULL.
with periods as (
    select SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER,
           NUM_INSTALMENT_VERSION, DAYS_INSTALMENT,
           count(*) as payment_rows,
           sum({{ exact_amount('AMT_PAYMENT') }})
               filter (where DAYS_ENTRY_PAYMENT < 0) as paid,
           min(AMT_INSTALMENT) as scheduled_amount,
           count(AMT_INSTALMENT) = count(*)
               and min(AMT_INSTALMENT) = max(AMT_INSTALMENT) as schedule_consistent
    from {{ ref('stg_installments_payments') }}
    where DAYS_INSTALMENT < 0
    group by SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER,
             NUM_INSTALMENT_VERSION, DAYS_INSTALMENT
)
select * exclude (scheduled_amount),
       case when schedule_consistent then {{ exact_amount('scheduled_amount') }}
            else error('Inconsistent instalment schedule') end as scheduled
from periods
