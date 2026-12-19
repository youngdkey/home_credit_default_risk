{#
  - Giữ nguyên tên, thứ tự và kiểu của mọi cột Application đã chuẩn hóa.
  - Nối trái từng nguồn theo SK_ID_CURR sau khi gom, không lặp khóa phụ.
  - Vòng 1 thêm 20 cột. Vòng 2 thêm 50 cột lịch sử, 10 chỉ số và 6 cờ nguồn.
  - Tính từng hồ sơ, không dùng TARGET hay thống kê học từ train và test.
  - Tỷ lệ có mẫu số 0 trả NULL. Các hàm list_* bỏ qua điểm nguồn bị thiếu.
#}
{% macro gold_from_application(application) %}
    {% set histories = ['int_bureau', 'int_previous'] %}
    {% set extended = var('extended_history', true) %}
    {% if extended %}
        {% set histories = histories + ['int_bureau_balance', 'int_pos', 'int_credit_card', 'int_installments'] %}
    {% endif %}
    select a.*
        {% if extended %}
            {% for history in histories %}
            , {{ history }}.* exclude (SK_ID_CURR)
            {% endfor %}
        {% else %}
            , BUR_LOAN_COUNT, BUR_ACTIVE_RATIO, BUR_DAYS_CREDIT_MAX, BUR_OVERDUE_LOAN_COUNT, BUR_AMT_DEBT_SUM
            , PREV_APPLICATION_COUNT, PREV_APPROVED_RATIO, PREV_REFUSED_RATIO, PREV_AMT_CREDIT_MEAN, PREV_DAYS_DECISION_MAX
        {% endif %}
        , a.AMT_CREDIT / nullif(a.AMT_INCOME_TOTAL, 0) as APP_CREDIT_INCOME_RATIO
        , a.AMT_ANNUITY / nullif(a.AMT_INCOME_TOTAL, 0) as APP_ANNUITY_INCOME_RATIO
        , a.AMT_ANNUITY / nullif(a.AMT_CREDIT, 0) as APP_CREDIT_TERM
        , a.AMT_GOODS_PRICE / nullif(a.AMT_CREDIT, 0) as APP_GOODS_CREDIT_RATIO
        , a.AMT_INCOME_TOTAL / nullif(a.CNT_FAM_MEMBERS, 0) as APP_INCOME_PER_PERSON
        , a.DAYS_EMPLOYED / nullif(a.DAYS_BIRTH, 0) as APP_EMPLOYED_BIRTH_RATIO
        , list_avg([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) as APP_EXT_SOURCE_MEAN
        , list_min([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) as APP_EXT_SOURCE_MIN
        , list_max([a.EXT_SOURCE_1, a.EXT_SOURCE_2, a.EXT_SOURCE_3]) as APP_EXT_SOURCE_MAX
        , int_bureau.BUR_AMT_DEBT_SUM / nullif(a.AMT_INCOME_TOTAL, 0) as GOLD_BUR_DEBT_INCOME_RATIO
        {% if extended %}
        -- Cờ theo khóa của bảng bên phải sau khi lọc, độc lập với tiền và tỷ lệ bị thiếu.
        {% for history in histories %}
        , ({{ history }}.SK_ID_CURR is not null)::integer as HAS_{{ history[4:] | upper }}_HISTORY
        {% endfor %}
        {% endif %}
    from {{ application }} a
    {% for history in histories %}
    left join {{ ref(history) }} as {{ history }} using (SK_ID_CURR)
    {% endfor %}
{% endmacro %}

{#
  - Một hợp đồng đã được gom trước khi tra Previous.
  - Giữ mã có sẵn ở bảng con nếu không có bản ghi cha.
  - Dừng khi mã con khác mã cha, không chuyển lịch sử sang hồ sơ khác.
#}
{% macro history_owner() %}
    case when p.SK_ID_CURR <> c.SK_ID_CURR then error('Conflicting SK_ID_PREV owner')
         else c.SK_ID_CURR end
{% endmacro %}

{#
  - Kiểm tra từng khoản tiền được đưa vào phép cộng hoặc trung bình ở độ chính xác ba chữ số thập phân.
  - Kiểm tra chuyển ngược về DOUBLE, dừng nếu đổi giá trị. NULL vẫn là NULL.
  - Cộng ở dạng thập phân để kết quả không phụ thuộc thứ tự các luồng DuckDB.
#}
{% macro exact_amount(column) %}
    case when {{ column }}::decimal(18,3)::double is distinct from {{ column }}
         then error('Amount cannot be represented exactly at source precision')
         else {{ column }}::decimal(18,3) end
{% endmacro %}
