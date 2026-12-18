-- Mỗi hợp đồng-tháng được ghi nhận một lần, không tự điền tháng trống.
-- Gom từng hợp đồng rồi tra mã cha theo SK_ID_PREV.
-- Đếm số hợp đồng và tổng số quan sát, không đếm tháng lịch duy nhất.
with by_contract as (
    select SK_ID_PREV, SK_ID_CURR, count(*) as month_count
    from {{ ref('stg_pos_cash_balance') }}
    where MONTHS_BALANCE < 0
    group by SK_ID_PREV, SK_ID_CURR
)
select {{ history_owner() }} as SK_ID_CURR,
       count(*) as POS_CONTRACT_COUNT,
       sum(c.month_count)::bigint as POS_CONTRACT_MONTH_COUNT
from by_contract c
left join {{ ref('stg_previous_application') }} p using (SK_ID_PREV)
group by 1
