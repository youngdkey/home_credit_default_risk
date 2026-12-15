-- ============================================================================
-- Model: stg_bureau_balance
-- Nguồn: bronze.bureau_balance (27,299,925 dòng | 3 cột | grain: SK_ID_BUREAU + MONTHS_BALANCE)
-- Tóm tắt logic & rủi ro:
--   1. Làm sạch TRIM và chuỗi rỗng -> NULL cho cột STATUS; giữ nguyên mã 'X' (chưa rõ
--      trạng thái, chiếm 21.28%) tách biệt hoàn toàn với '0' để tránh làm sai tỷ lệ quá hạn.
--   2. Giữ nguyên SK_ID_BUREAU và MONTHS_BALANCE ở kiểu BIGINT chuẩn từ Bronze.
--   3. Bảo toàn grain 1:1 (27,299,925 dòng); bước rút gọn theo SK_ID_BUREAU thực hiện ở intermediate.
-- ============================================================================

WITH source AS (
    SELECT * FROM {{ source('bronze', 'bureau_balance') }}
),

cleaned AS (
    SELECT
        * REPLACE (
            -- NHÓM 4: Phân loại dạng chữ (TRIM; giữ nguyên 'X', 'C', '0'..'5')
            {{ clean_text('STATUS') }} AS STATUS
        )
    FROM source
)

SELECT * FROM cleaned
