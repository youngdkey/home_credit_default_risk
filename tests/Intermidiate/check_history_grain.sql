-- Kiểm tra từng cặp khoản và tháng tại nguồn trước khi cộng số quan sát.
-- Cấp tháng áp dụng cho Bureau Balance, POS và thẻ tín dụng.
-- Nhiều lần trả trong một kỳ là hợp lệ, chỉ mức phải trả trong kỳ cần thống nhất.
{% for source, key in [('bureau_balance', 'SK_ID_BUREAU'), ('pos_cash_balance', 'SK_ID_PREV'), ('credit_card_balance', 'SK_ID_PREV')] %}
select '{{ source }}' as source_name, count(*) as violations
from (
    select {{ key }}, MONTHS_BALANCE from {{ ref('stg_' ~ source) }}
    group by {{ key }}, MONTHS_BALANCE having count(*) > 1
) duplicates
having count(*) > 0
union all
{% endfor %}
select 'installments_payments', count(*)
from {{ ref('int_installment_periods') }}
where not schedule_consistent
having count(*) > 0
