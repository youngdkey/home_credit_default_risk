-- Gom theo khoản và tháng trước mốc hồ sơ rồi tra chủ khoản từ Bureau.
-- X là chưa rõ. Tỷ lệ quá hạn dùng tháng có điểm 0..5, tỷ lệ đóng dùng tháng biết trạng thái.
-- Chia tổng số tháng ở cấp hồ sơ để khoản có nhiều tháng được tính đúng trọng số.
with by_loan as (
    select SK_ID_BUREAU,
           count(*) as month_count,
           count(*) filter (where STATUS between '0' and '5') as scored,
           count(*) filter (where STATUS between '1' and '5') as overdue,
           count(*) filter (where STATUS = 'C') as closed,
           max(try_cast(STATUS as integer)) as worst
    from {{ ref('stg_bureau_balance') }}
    where MONTHS_BALANCE < 0
    group by SK_ID_BUREAU
)
select b.SK_ID_CURR,
       count(*) as BB_LOAN_COUNT,
       sum(m.month_count)::bigint as BB_LOAN_MONTH_COUNT,
       sum(m.overdue)::bigint as BB_DPD_MONTH_COUNT,
       sum(m.overdue) / nullif(sum(m.scored), 0) as BB_DPD_MONTH_RATIO,
       sum(m.closed) / nullif(sum(m.scored + m.closed), 0) as BB_CLOSED_MONTH_RATIO,
       max(m.worst) as BB_WORST_STATUS
from by_loan m
join {{ ref('stg_bureau') }} b using (SK_ID_BUREAU)
where b.DAYS_CREDIT < 0 and b.DAYS_CREDIT_UPDATE < 0
group by b.SK_ID_CURR
