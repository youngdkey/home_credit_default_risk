-- Gom kỳ về hợp đồng rồi đối chiếu chủ trước khi tổng hợp về SK_ID_CURR.
-- Độ trễ chỉ tính cho kỳ đã trả đủ. Kỳ chưa rõ ngày trả đủ không mặc định là đúng hạn.
-- Tỷ lệ trả thiếu chỉ xét kỳ có khoản phải trả dương và số tiền đã quan sát.
-- Tổng tiền và số kỳ có thanh toán giúp phân biệt lịch sử thiếu với thanh toán bằng 0.
with by_contract as (
    select SK_ID_PREV, SK_ID_CURR,
           count(*) as period_count, count(paid) as paid_period_count,
           sum(scheduled) as scheduled, sum(paid) as paid,
           count(fully_paid_day) as settled_count,
           count(*) filter (where fully_paid_day > DAYS_INSTALMENT) as late_count,
           max(greatest(fully_paid_day - DAYS_INSTALMENT, 0))
               filter (where fully_paid_day is not null) as max_delay,
           count(paid) filter (where scheduled > 0) as observed_count,
           count(*) filter (where scheduled > 0 and paid < scheduled) as underpaid_count
    from {{ ref('int_installment_periods') }}
    group by SK_ID_PREV, SK_ID_CURR
)
select {{ history_owner() }} as SK_ID_CURR,
       sum(c.period_count)::bigint as INS_PERIOD_COUNT,
       sum(c.paid_period_count)::bigint as INS_PERIODS_WITH_PAYMENT,
       sum(c.scheduled)::double as INS_SCHEDULED_AMOUNT,
       sum(c.paid)::double as INS_PAID_AMOUNT,
       case when sum(c.settled_count) > 0 then sum(c.late_count)::bigint end as INS_LATE_PERIOD_COUNT,
       sum(c.late_count) / nullif(sum(c.settled_count), 0) as INS_LATE_PERIOD_RATIO,
       max(c.max_delay) as INS_DAYS_PAST_DUE_MAX,
       case when sum(c.observed_count) > 0 then sum(c.underpaid_count)::bigint end as INS_UNDERPAID_PERIOD_COUNT,
       sum(c.underpaid_count) / nullif(sum(c.observed_count), 0) as INS_UNDERPAID_PERIOD_RATIO,
       INS_PAID_AMOUNT / nullif(INS_SCHEDULED_AMOUNT, 0) as INS_PAYMENT_RATIO
from by_contract c
left join {{ ref('stg_previous_application') }} p using (SK_ID_PREV)
group by 1
