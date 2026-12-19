-- Kiểm tra số cột của cả hai vòng và số hồ sơ gốc trước khi bàn giao.
-- Tính lại các tỷ lệ tại cấp hồ sơ, không huấn luyện hoặc dùng nhãn test.
-- Giữ NULL khi thiếu dữ liệu và loại mẫu số 0. Không chặn cột hằng gốc của Application.
{% set extended = var('extended_history', true) %}
{% for kind, expected_rows, base_cols in [('train', 307511, 123), ('test', 48744, 122)] %}
{% set gold = ref('gold_' ~ kind) %}
select '{{ kind }}' as dataset, count(*) as n_rows,
       (select count(*) from information_schema.columns
        where table_catalog = '{{ gold.database }}' and table_schema = '{{ gold.schema }}'
          and table_name = '{{ gold.identifier }}') as n_cols,
       count(*) filter (where
           BUR_ACTIVE_RATIO not between 0 and 1
           or PREV_APPROVED_RATIO not between 0 and 1
           or PREV_REFUSED_RATIO not between 0 and 1
           or APP_EXT_SOURCE_MEAN is distinct from list_avg([EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3])
           or GOLD_BUR_DEBT_INCOME_RATIO is distinct from BUR_AMT_DEBT_SUM / nullif(AMT_INCOME_TOTAL, 0)
           or APP_CREDIT_INCOME_RATIO is distinct from AMT_CREDIT / nullif(AMT_INCOME_TOTAL, 0)
           {% if extended %}
           {% for source, col in [('BUREAU','BUR_LOAN_COUNT'), ('PREVIOUS','PREV_APPLICATION_COUNT'),
                                  ('BUREAU_BALANCE','BB_LOAN_COUNT'), ('POS','POS_CONTRACT_COUNT'),
                                  ('CREDIT_CARD','CC_CONTRACT_COUNT'), ('INSTALLMENTS','INS_PERIOD_COUNT')] %}
           or HAS_{{ source }}_HISTORY is distinct from ({{ col }} is not null)::integer
           {% endfor %}
           or BUR_ACTIVE_COUNT + BUR_CLOSED_COUNT > BUR_LOAN_COUNT
           or PREV_APPROVED_COUNT + PREV_REFUSED_COUNT > PREV_APPLICATION_COUNT
           or BB_DPD_MONTH_COUNT > BB_LOAN_MONTH_COUNT
           or BB_DPD_MONTH_RATIO not between 0 and 1
           or BB_CLOSED_MONTH_RATIO not between 0 and 1
           or BB_WORST_STATUS not between 0 and 5
           or POS_COMPLETED_CONTRACT_COUNT > POS_CONTRACT_COUNT
           or POS_DPD_MONTH_COUNT > POS_CONTRACT_MONTH_COUNT
           or POS_DPD_DEF_MONTH_COUNT > POS_CONTRACT_MONTH_COUNT
           or CC_DPD_MONTH_COUNT > CC_CONTRACT_MONTH_COUNT
           or INS_PERIODS_WITH_PAYMENT > INS_PERIOD_COUNT
           or INS_LATE_PERIOD_COUNT + INS_UNDERPAID_PERIOD_COUNT > INS_PERIODS_WITH_PAYMENT
           or INS_LATE_PERIOD_RATIO not between 0 and 1
           or INS_UNDERPAID_PERIOD_RATIO not between 0 and 1
           or INS_PAYMENT_RATIO is distinct from INS_PAID_AMOUNT / nullif(INS_SCHEDULED_AMOUNT, 0)
           {% endif %}
       ) as errors
from {{ gold }}
having n_rows <> {{ expected_rows }} or n_cols <> {{ base_cols + (66 if extended else 20) }} or errors > 0
{% if not loop.last %}union all{% endif %}
{% endfor %}
