-- Chỉ xét các tháng trước hồ sơ, bảo toàn số dư âm và các khoản hoàn tiền.
-- Mỗi chỉ tiêu dùng số quan sát hợp lệ riêng, bỏ mẫu số 0 khi tính tỷ lệ.
-- Cộng theo hợp đồng rồi theo hồ sơ, tránh trung bình của các trung bình.
-- Cố định thứ tự cộng tỷ lệ để kết quả không thay đổi theo luồng DuckDB.
with months as (
    select SK_ID_PREV, SK_ID_CURR, MONTHS_BALANCE, AMT_BALANCE, AMT_DRAWINGS_CURRENT, SK_DPD,
           AMT_BALANCE / nullif(AMT_CREDIT_LIMIT_ACTUAL, 0) as utilization,
           AMT_PAYMENT_TOTAL_CURRENT / nullif(AMT_INST_MIN_REGULARITY, 0) as payment_ratio
    from {{ ref('stg_credit_card_balance') }}
    where MONTHS_BALANCE < 0
), by_contract as (
    select SK_ID_PREV, SK_ID_CURR, count(*) as month_count,
           count(AMT_BALANCE) as observed,
           sum({{ exact_amount('AMT_BALANCE') }}) as balance_sum,
           max(AMT_BALANCE) as max_balance,
           sum(utilization order by MONTHS_BALANCE) as utilization_sum,
           count(utilization) as utilization_n,
           sum({{ exact_amount('AMT_DRAWINGS_CURRENT') }}) as drawings_sum,
           count(AMT_DRAWINGS_CURRENT) as drawings_n,
           sum(payment_ratio order by MONTHS_BALANCE) as payment_sum,
           count(payment_ratio) as payment_n,
           count(*) filter (where SK_DPD > 0) as dpd_months
    from months
    group by SK_ID_PREV, SK_ID_CURR
)
select {{ history_owner() }} as SK_ID_CURR,
       count(*) as CC_CONTRACT_COUNT,
       sum(c.month_count)::bigint as CC_CONTRACT_MONTH_COUNT,
       sum(c.balance_sum) / nullif(sum(c.observed), 0) as CC_MEAN_BALANCE,
       max(c.max_balance) as CC_MAX_BALANCE,
       sum(c.utilization_sum order by c.SK_ID_PREV) / nullif(sum(c.utilization_n), 0) as CC_UTILIZATION_MEAN,
       sum(c.drawings_sum) / nullif(sum(c.drawings_n), 0) as CC_DRAWINGS_MEAN,
       sum(c.payment_sum order by c.SK_ID_PREV) / nullif(sum(c.payment_n), 0) as CC_PAYMENT_MIN_RATIO_MEAN,
       sum(c.dpd_months)::bigint as CC_DPD_MONTH_COUNT
from by_contract c
left join {{ ref('stg_previous_application') }} p using (SK_ID_PREV)
group by 1
