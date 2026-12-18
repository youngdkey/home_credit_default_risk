-- Mỗi SK_ID_BUREAU đại diện một khoản. Chỉ xét khoản mở và cập nhật trước hồ sơ.
-- Tính tần suất trên mọi loại tiền. Mẫu số gồm cả Sold và Bad debt.
-- Chỉ cộng tiền của currency 1, giữ NULL nếu không có số tiền quan sát được.
select SK_ID_CURR,
       count(*) as BUR_LOAN_COUNT,
       count(*) filter (where CREDIT_ACTIVE = 'Active') as BUR_ACTIVE_COUNT,
       count(*) filter (where CREDIT_ACTIVE = 'Closed') as BUR_CLOSED_COUNT,
       BUR_ACTIVE_COUNT / nullif(BUR_LOAN_COUNT, 0) as BUR_ACTIVE_RATIO,
       max(DAYS_CREDIT) as BUR_DAYS_CREDIT_MAX,
       avg(DAYS_CREDIT) as BUR_DAYS_CREDIT_MEAN,
       count(*) filter (where CREDIT_DAY_OVERDUE > 0) as BUR_OVERDUE_LOAN_COUNT,
       sum(CNT_CREDIT_PROLONG)::bigint as BUR_PROLONG_SUM,
       sum(case when CREDIT_CURRENCY = 'currency 1'
                then {{ exact_amount('AMT_CREDIT_SUM') }} end)::double as BUR_AMT_CREDIT_SUM,
       sum(case when CREDIT_CURRENCY = 'currency 1'
                then {{ exact_amount('AMT_CREDIT_SUM_DEBT') }} end)::double as BUR_AMT_DEBT_SUM
from {{ ref('stg_bureau') }}
where DAYS_CREDIT < 0 and DAYS_CREDIT_UPDATE < 0
group by SK_ID_CURR
