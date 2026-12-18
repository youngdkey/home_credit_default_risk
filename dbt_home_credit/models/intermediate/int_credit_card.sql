-- Chỉ gom các quan sát thẻ trước tháng hiện tại, giữ số dư âm hợp lệ.
-- Tra Previous sau khi gom hợp đồng. Dùng riêng số dư đã quan sát làm mẫu số.
-- Trung bình trên hợp đồng-tháng, tránh trung bình của các trung bình từng thẻ.
with by_contract as (
    select SK_ID_PREV, SK_ID_CURR, count(*) as month_count,
           count(AMT_BALANCE) as observed,
           sum({{ exact_amount('AMT_BALANCE') }}) as balance_sum
    from {{ ref('stg_credit_card_balance') }}
    where MONTHS_BALANCE < 0
    group by SK_ID_PREV, SK_ID_CURR
)
select {{ history_owner() }} as SK_ID_CURR,
       count(*) as CC_CONTRACT_COUNT,
       sum(c.month_count)::bigint as CC_CONTRACT_MONTH_COUNT,
       sum(c.balance_sum) / nullif(sum(c.observed), 0) as CC_MEAN_BALANCE
from by_contract c
left join {{ ref('stg_previous_application') }} p using (SK_ID_PREV)
group by 1
