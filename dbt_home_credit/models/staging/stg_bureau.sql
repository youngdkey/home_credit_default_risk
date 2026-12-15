-- ============================================================================
-- Model: stg_bureau
-- Nguồn: bronze.bureau (1,716,428 dòng | 17 cột | grain: SK_ID_BUREAU)
-- Tóm tắt logic & rủi ro:
--   1. Ép BIGINT cho DAYS_CREDIT_ENDDATE và DAYS_ENDDATE_FACT (Bronze lưu DOUBLE
--      do có NULL; EDA xác nhận 0 dòng có phần lẻ).
--   2. Chuẩn hóa TRIM và chuỗi rỗng -> NULL cho 3 cột phân loại CREDIT_ACTIVE,
--      CREDIT_CURRENCY, CREDIT_TYPE.
--   3. Giữ nguyên số âm ở AMT_CREDIT_SUM_DEBT / AMT_CREDIT_SUM_LIMIT (có thể là
--      trả dư/hạn mức âm hợp lệ) và giữ grain 1:1 để tầng intermediate aggregate theo SK_ID_CURR.
-- ============================================================================

WITH source AS (
    SELECT * FROM {{ source('bronze', 'bureau') }}
),

cleaned AS (
    SELECT
        * REPLACE (
            -- NHÓM 1: Thời gian (Bronze lưu DOUBLE do có NULL -> ép BIGINT)
            CAST(DAYS_CREDIT_ENDDATE AS BIGINT) AS DAYS_CREDIT_ENDDATE,
            CAST(DAYS_ENDDATE_FACT AS BIGINT) AS DAYS_ENDDATE_FACT,

            -- NHÓM 4: Phân loại dạng chữ (TRIM toàn bộ; chuỗi rỗng -> NULL)
            {{ clean_text('CREDIT_ACTIVE') }} AS CREDIT_ACTIVE,
            {{ clean_text('CREDIT_CURRENCY') }} AS CREDIT_CURRENCY,
            {{ clean_text('CREDIT_TYPE') }} AS CREDIT_TYPE
        )
    FROM source
)

SELECT * FROM cleaned
