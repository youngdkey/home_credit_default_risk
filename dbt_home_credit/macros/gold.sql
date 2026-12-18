{#
  - Giữ nguyên tên, thứ tự và kiểu của mọi cột Application đã chuẩn hóa.
  - Nối trái từng nguồn theo SK_ID_CURR sau khi gom, không lặp khóa phụ.
  - Dùng cùng phép chiếu cho cả hai tập. Vòng 1 chỉ dùng hai nguồn lõi.
#}
{% macro gold_from_application(application) %}
    {% set histories = ['int_bureau', 'int_previous'] %}
    {% if var('extended_history', true) %}
        {% set histories = histories + ['int_bureau_balance', 'int_pos', 'int_credit_card', 'int_installments'] %}
    {% endif %}
    select a.*
        {% for history in histories %}
        , {{ history }}.* exclude (SK_ID_CURR)
        {% endfor %}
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
  - Mức tiền trong ba cột cần cộng biểu diễn chính xác được ở ba chữ số thập phân.
  - Kiểm tra chuyển ngược về DOUBLE, dừng nếu đổi giá trị. NULL vẫn là NULL.
  - Cộng ở dạng thập phân để kết quả không phụ thuộc thứ tự các luồng DuckDB.
#}
{% macro exact_amount(column) %}
    case when {{ column }}::decimal(18,3)::double is distinct from {{ column }}
         then error('Amount cannot be represented exactly at source precision')
         else {{ column }}::decimal(18,3) end
{% endmacro %}
