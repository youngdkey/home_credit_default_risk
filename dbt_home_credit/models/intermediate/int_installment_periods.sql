-- Một kỳ được định danh bởi chủ, hợp đồng, số kỳ, phiên bản lịch và ngày đến hạn.
-- Chỉ ghi nhận tiền đã trả trước ngày nộp hồ sơ, giữ NULL khi chưa quan sát được.
-- Tìm ngày đầu tiên trả đủ để các lần trả thêm không biến một kỳ đúng hạn thành trễ.
-- Kiểm tra lịch nhất quán, lấy nghĩa vụ đúng một lần kể cả khi trả nhiều đợt.
with payments as (
    select SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER, NUM_INSTALMENT_VERSION,
           DAYS_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_INSTALMENT,
           case when DAYS_ENTRY_PAYMENT < 0 then {{ exact_amount('AMT_PAYMENT') }} end as amount
    from {{ ref('stg_installments_payments') }}
    where DAYS_INSTALMENT < 0
), running as (
    select *,
           sum(amount) over (
               partition by SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER,
                            NUM_INSTALMENT_VERSION, DAYS_INSTALMENT
               order by DAYS_ENTRY_PAYMENT
               range between unbounded preceding and current row
           ) as paid_to_date
    from payments
), periods as (
    select SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER,
           NUM_INSTALMENT_VERSION, DAYS_INSTALMENT,
           count(*) as payment_rows,
           sum(amount) as paid,
           min(DAYS_ENTRY_PAYMENT) filter (
               where amount is not null and AMT_INSTALMENT > 0
                 and paid_to_date >= {{ exact_amount('AMT_INSTALMENT') }}
           ) as fully_paid_day,
           min(AMT_INSTALMENT) as scheduled_amount,
           count(AMT_INSTALMENT) = count(*)
               and min(AMT_INSTALMENT) = max(AMT_INSTALMENT) as schedule_consistent
    from running
    group by SK_ID_CURR, SK_ID_PREV, NUM_INSTALMENT_NUMBER,
             NUM_INSTALMENT_VERSION, DAYS_INSTALMENT
)
select * exclude (scheduled_amount),
       case when schedule_consistent then {{ exact_amount('scheduled_amount') }}
            else error('Inconsistent instalment schedule') end as scheduled
from periods
