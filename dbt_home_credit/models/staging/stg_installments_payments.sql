-- ============================================================================
-- Model: stg_installments_payments
-- Nguồn: bronze.installments_payments (13,605,401 dòng | 8 cột | grain: 1 dòng thanh toán)
-- Tóm tắt logic & rủi ro:
--   1. Ép BIGINT cho NUM_INSTALMENT_VERSION, DAYS_INSTALMENT và DAYS_ENTRY_PAYMENT
--      (Bronze lưu DOUBLE do có NULL; EDA xác nhận 0 dòng có phần lẻ).
--   2. Giữ nguyên AMT_INSTALMENT và AMT_PAYMENT ở kiểu DOUBLE (độ chính xác gốc),
--      không làm tròn từng dòng và giữ NULL ở 2,905 dòng thiếu ngày/tiền trả.
--   3. Bảo toàn grain 1:1; việc cộng AMT_PAYMENT và lấy AMT_INSTALMENT một lần theo
--      nhóm kỳ (SK_ID_PREV, NUM_INSTALMENT_NUMBER, NUM_INSTALMENT_VERSION, DAYS_INSTALMENT)
--      sẽ thực hiện ở tầng intermediate để tránh cộng trùng.
-- ============================================================================

WITH source AS (
    SELECT * FROM {{ source('bronze', 'installments_payments') }}
),

cleaned AS (
    SELECT
        * REPLACE (
            -- NHÓM 1: Thời gian (Bronze lưu DOUBLE -> ép BIGINT, giữ nguyên NULL)
            CAST(DAYS_INSTALMENT AS BIGINT) AS DAYS_INSTALMENT,
            CAST(DAYS_ENTRY_PAYMENT AS BIGINT) AS DAYS_ENTRY_PAYMENT,

            -- NHÓM 2: Phiên bản lịch trả (Bronze lưu DOUBLE -> ép BIGINT)
            CAST(NUM_INSTALMENT_VERSION AS BIGINT) AS NUM_INSTALMENT_VERSION
        )
    FROM source
)

SELECT * FROM cleaned
