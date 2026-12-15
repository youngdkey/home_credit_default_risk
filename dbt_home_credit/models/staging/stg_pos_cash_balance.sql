-- ============================================================================
-- Model: stg_pos_cash_balance
-- Nguồn: bronze.pos_cash_balance (10,001,358 dòng | 8 cột | grain: SK_ID_PREV + MONTHS_BALANCE)
-- Tóm tắt logic & rủi ro:
--   1. Ép BIGINT cho CNT_INSTALMENT và CNT_INSTALMENT_FUTURE (Bronze lưu DOUBLE do có
--      NULL; EDA xác nhận 0 dòng có phần lẻ; giữ nguyên NULL khi thiếu thông tin).
--   2. TRIM và đổi 'XNA' -> NULL cho NAME_CONTRACT_STATUS (2 dòng 'XNA').
--   3. Giữ nguyên các dòng có CNT_INSTALMENT_FUTURE > CNT_INSTALMENT hoặc tháng gián đoạn
--      để tầng intermediate xử lý rõ ràng theo nghiệp vụ, bảo toàn grain 1:1.
-- ============================================================================

WITH source AS (
    SELECT * FROM {{ source('bronze', 'pos_cash_balance') }}
),

cleaned AS (
    SELECT
        * REPLACE (
            -- NHÓM 2: Số đếm (Bronze lưu DOUBLE do có NULL -> ép BIGINT, giữ nguyên NULL)
            CAST(CNT_INSTALMENT AS BIGINT) AS CNT_INSTALMENT,
            CAST(CNT_INSTALMENT_FUTURE AS BIGINT) AS CNT_INSTALMENT_FUTURE,

            -- NHÓM 4: Phân loại dạng chữ (TRIM; đổi 2 dòng 'XNA' -> NULL)
            {{ clean_xna('NAME_CONTRACT_STATUS') }} AS NAME_CONTRACT_STATUS
        )
    FROM source
)

SELECT * FROM cleaned
