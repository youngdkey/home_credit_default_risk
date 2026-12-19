-- Mỗi hợp đồng-tháng trước tháng nộp hồ sơ là một quan sát.
-- Đếm tháng quá hạn theo cả SK_DPD và SK_DPD_DEF, mỗi hợp đồng hoàn tất chỉ tính một lần.
-- Đối chiếu chủ hợp đồng sau khi gom để không nhân dòng khi nối Previous.
with by_contract as (
    select SK_ID_PREV, SK_ID_CURR, count(*) as month_count,
           count(*) filter (where SK_DPD > 0) as dpd_months,
           count(*) filter (where SK_DPD_DEF > 0) as dpd_def_months,
           max(SK_DPD) as max_dpd,
           bool_or(NAME_CONTRACT_STATUS = 'Completed') as completed
    from {{ ref('stg_pos_cash_balance') }}
    where MONTHS_BALANCE < 0
    group by SK_ID_PREV, SK_ID_CURR
)
select {{ history_owner() }} as SK_ID_CURR,
       count(*) as POS_CONTRACT_COUNT,
       sum(c.month_count)::bigint as POS_CONTRACT_MONTH_COUNT,
       sum(c.dpd_months)::bigint as POS_DPD_MONTH_COUNT,
       sum(c.dpd_def_months)::bigint as POS_DPD_DEF_MONTH_COUNT,
       max(c.max_dpd) as POS_DPD_MAX,
       count(*) filter (where c.completed) as POS_COMPLETED_CONTRACT_COUNT
from by_contract c
left join {{ ref('stg_previous_application') }} p using (SK_ID_PREV)
group by 1
