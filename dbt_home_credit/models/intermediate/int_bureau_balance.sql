-- Đếm mỗi khoản-tháng trước tháng nộp hồ sơ, kể cả trạng thái X hoặc C.
-- Gom theo SK_ID_BUREAU trước khi tra chủ khoản từ Bureau.
-- Khoản thiếu cha không có SK_ID_CURR để gán. Giữ cùng mốc ngày với int_bureau.
with by_loan as (
    select SK_ID_BUREAU, count(*) as month_count
    from {{ ref('stg_bureau_balance') }}
    where MONTHS_BALANCE < 0
    group by SK_ID_BUREAU
)
select b.SK_ID_CURR,
       count(*) as BB_LOAN_COUNT,
       sum(m.month_count)::bigint as BB_LOAN_MONTH_COUNT
from by_loan m
join {{ ref('stg_bureau') }} b using (SK_ID_BUREAU)
where b.DAYS_CREDIT < 0 and b.DAYS_CREDIT_UPDATE < 0
group by b.SK_ID_CURR
