-- Gom các kỳ về khoản rồi mới đối chiếu mã hồ sơ với Previous.
-- Một kỳ thiếu tiền trả vẫn giữ nghĩa vụ đã biết, không đổi tiền trả thành 0.
-- Tách số kỳ có khoản trả quan sát được, tránh hiểu tổng đã ghi nhận là toàn bộ nghĩa vụ.
with by_contract as (
    select SK_ID_PREV, SK_ID_CURR,
           count(*) as period_count, count(paid) as paid_period_count,
           sum(scheduled) as scheduled, sum(paid) as paid
    from {{ ref('int_installment_periods') }}
    group by SK_ID_PREV, SK_ID_CURR
)
select {{ history_owner() }} as SK_ID_CURR,
       sum(c.period_count)::bigint as INS_PERIOD_COUNT,
       sum(c.paid_period_count)::bigint as INS_PERIODS_WITH_PAYMENT,
       sum(c.scheduled)::double as INS_SCHEDULED_AMOUNT,
       sum(c.paid)::double as INS_PAID_AMOUNT
from by_contract c
left join {{ ref('stg_previous_application') }} p using (SK_ID_PREV)
group by 1
