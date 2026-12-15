-- ============================================================================
-- Macro dùng chung cho tầng Staging (dbt + DuckDB)
-- Logic & Dòng dữ liệu:
--   1. Chuẩn hóa chuỗi: cắt khoảng trắng thừa (TRIM) và đổi chuỗi rỗng / 'XNA' -> NULL
--      (vẫn bảo toàn 'XAP' ở previous_application và 'X' ở bureau_balance).
--   2. Chuẩn hóa cờ nhị phân ('Y'/'N', BOOLEAN) về cùng kiểu INTEGER (1 / 0 / NULL)
--      để đồng nhất với các cột FLAG_* / NFLAG_* khi aggregate và đưa vào ML Pipeline.
--   3. Bảo toàn tín hiệu mã giả (như 365243) bằng cột cờ 0/1 trước khi chuyển sang NULL;
--      chuyển các giá trị âm sai vật lý (vd tiền trả trước < 0) thành NULL.
--   4. Không lọc dòng, không join và không tính thống kê xuyên bảng -> an toàn Grain & Anti-Leakage.
-- ============================================================================

{% macro clean_text(column_name) -%}
    -- Cắt khoảng trắng hai đầu và đổi chuỗi rỗng thành NULL
    NULLIF(TRIM({{ column_name }}), '')
{%- endmacro %}


{% macro clean_xna(column_name) -%}
    -- Tái sử dụng clean_text rồi chuyển 'XNA' (Not Available) thành NULL; giữ nguyên 'XAP'
    NULLIF({{ clean_text(column_name) }}, 'XNA')
{%- endmacro %}


{% macro yn_to_int(column_name) -%}
    -- Chuyển cờ chữ 'Y'/'N' sang INTEGER (1/0); giá trị NULL hoặc ngoài miền giữ NULL
    CASE
        WHEN UPPER(TRIM({{ column_name }})) = 'Y' THEN 1
        WHEN UPPER(TRIM({{ column_name }})) = 'N' THEN 0
        ELSE NULL
    END
{%- endmacro %}


{% macro bool_to_int(column_name) -%}
    -- Chuyển kiểu BOOLEAN của DuckDB (True/False/NULL) sang INTEGER (1/0/NULL)
    CASE
        WHEN {{ column_name }} IS TRUE THEN 1
        WHEN {{ column_name }} IS FALSE THEN 0
        ELSE NULL
    END
{%- endmacro %}


{% macro flag_sentinel(column_name, sentinel_value=365243) -%}
    -- Tạo cờ 1/0 (INTEGER) đánh dấu mã giả trước khi NULL hóa; NULL gốc trả về 0
    CASE
        WHEN {{ column_name }} = {{ sentinel_value }} THEN 1
        ELSE 0
    END
{%- endmacro %}


{% macro nullif_negative(column_name) -%}
    -- Chỉ dùng cho các cột bắt buộc >= 0 theo nghiệp vụ (vd AMT_DOWN_PAYMENT, RATE_DOWN_PAYMENT)
    CASE
        WHEN {{ column_name }} < 0 THEN NULL
        ELSE {{ column_name }}
    END
{%- endmacro %}
