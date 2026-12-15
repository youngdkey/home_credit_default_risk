-- ============================================================================
-- Model: stg_credit_card_balance
-- Nguồn: bronze.credit_card_balance (3,840,312 dòng | 23 cột | grain: SK_ID_PREV + MONTHS_BALANCE)
-- Tóm tắt logic & rủi ro:
--   1. Ép BIGINT cho 4 cột số đếm (CNT_DRAWINGS_*_CURRENT, CNT_INSTALMENT_MATURE_CUM)
--      đang bị Bronze lưu DOUBLE do có NULL (0 dòng có phần lẻ).
--   2. Ép DOUBLE cho AMT_CREDIT_LIMIT_ACTUAL (Bronze lưu BIGINT) để đồng nhất kiểu tiền tệ;
--      giữ nguyên số âm ở AMT_BALANCE / AMT_RECEIVABLE_* / AMT_DRAWINGS_* (trả dư/hoàn tiền).
--   3. Làm sạch TRIM cho NAME_CONTRACT_STATUS và giữ nguyên grain 1:1 với Bronze.
-- ============================================================================

WITH source AS (
    SELECT * FROM {{ source('bronze', 'credit_card_balance') }}
),

cleaned AS (
    SELECT
        * REPLACE (
            -- NHÓM 2: Số đếm (Bronze lưu DOUBLE do có NULL -> ép BIGINT, giữ nguyên NULL)
            CAST(CNT_DRAWINGS_ATM_CURRENT AS BIGINT) AS CNT_DRAWINGS_ATM_CURRENT,
            CAST(CNT_DRAWINGS_OTHER_CURRENT AS BIGINT) AS CNT_DRAWINGS_OTHER_CURRENT,
            CAST(CNT_DRAWINGS_POS_CURRENT AS BIGINT) AS CNT_DRAWINGS_POS_CURRENT,
            CAST(CNT_INSTALMENT_MATURE_CUM AS BIGINT) AS CNT_INSTALMENT_MATURE_CUM,

            -- NHÓM 4: Phân loại dạng chữ (TRIM; chuỗi rỗng -> NULL)
            {{ clean_text('NAME_CONTRACT_STATUS') }} AS NAME_CONTRACT_STATUS,

            -- NHÓM 5: Tiền tệ (đồng bộ AMT_CREDIT_LIMIT_ACTUAL từ BIGINT -> DOUBLE)
            CAST(AMT_CREDIT_LIMIT_ACTUAL AS DOUBLE) AS AMT_CREDIT_LIMIT_ACTUAL
        )
    FROM source
)

SELECT * FROM cleaned
