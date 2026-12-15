-- ============================================================================
-- Model: stg_previous_application
-- Nguồn: bronze.previous_application (1,670,214 dòng | 37 cột | grain: SK_ID_PREV)
-- Tóm tắt logic & rủi ro:
--   1. Đổi mã giả 365243 -> NULL và ép BIGINT cho 5 cột mốc ngày (bảo toàn tín hiệu
--      bằng 3 cờ độc lập: TERMINATION, LAST_DUE, FIRST_DRAWING; không tạo cờ thừa
--      cho DAYS_FIRST_DUE & DAYS_LAST_DUE_1ST_VERSION vì trùng >99.8% với tập trên/Revolving).
--   2. Ép BIGINT cho CNT_PAYMENT; đổi SELLERPLACE_AREA = -1 -> NULL (762,675 dòng)
--      và đưa giá trị âm sai vật lý của AMT_DOWN_PAYMENT / RATE_DOWN_PAYMENT -> NULL.
--   3. Quy đồng nhất cờ (FLAG_LAST_APPL_PER_CONTRACT, NFLAG_INSURED_ON_APPROVAL) -> INTEGER (0/1/NULL);
--      TRIM toàn bộ cột chữ, đổi 'XNA' -> NULL trên 10 cột và giữ nguyên 'XAP'.
--   4. Bảo toàn grain 1:1 với bronze (1,670,214 dòng); không lọc dòng hay aggregate tại đây.
-- ============================================================================

WITH source AS (
    SELECT * FROM {{ source('bronze', 'previous_application') }}
),

cleaned AS (
    SELECT
        -- Giữ nguyên toàn bộ 37 cột gốc theo đúng thứ tự, chỉ ghi đè cột cần chuẩn hóa
        * REPLACE (
            -- NHÓM 1: Thời gian & Mã giả 365243 (đổi 365243 -> NULL và ép BIGINT; 0 phần lẻ)
            CAST(NULLIF(DAYS_FIRST_DRAWING, 365243) AS BIGINT) AS DAYS_FIRST_DRAWING,
            CAST(NULLIF(DAYS_FIRST_DUE, 365243) AS BIGINT) AS DAYS_FIRST_DUE,
            CAST(NULLIF(DAYS_LAST_DUE_1ST_VERSION, 365243) AS BIGINT) AS DAYS_LAST_DUE_1ST_VERSION,
            CAST(NULLIF(DAYS_LAST_DUE, 365243) AS BIGINT) AS DAYS_LAST_DUE,
            CAST(NULLIF(DAYS_TERMINATION, 365243) AS BIGINT) AS DAYS_TERMINATION,

            -- NHÓM 2: Số đếm & Diện tích (ép BIGINT cho CNT_PAYMENT; bỏ mã giả -1 ở SELLERPLACE_AREA)
            CAST(CNT_PAYMENT AS BIGINT) AS CNT_PAYMENT,
            NULLIF(SELLERPLACE_AREA, -1) AS SELLERPLACE_AREA,

            -- NHÓM 3: Cờ nhị phân (quy đồng nhất về INTEGER 1 / 0 / NULL)
            {{ yn_to_int('FLAG_LAST_APPL_PER_CONTRACT') }} AS FLAG_LAST_APPL_PER_CONTRACT,
            CAST(NFLAG_INSURED_ON_APPROVAL AS INTEGER) AS NFLAG_INSURED_ON_APPROVAL,

            -- NHÓM 4: Phân loại dạng chữ (TRIM toàn bộ; đổi 'XNA' -> NULL trên 10 cột, giữ nguyên 'XAP')
            {{ clean_xna('NAME_CONTRACT_TYPE') }} AS NAME_CONTRACT_TYPE,
            {{ clean_xna('NAME_CASH_LOAN_PURPOSE') }} AS NAME_CASH_LOAN_PURPOSE,
            {{ clean_xna('NAME_PAYMENT_TYPE') }} AS NAME_PAYMENT_TYPE,
            {{ clean_xna('CODE_REJECT_REASON') }} AS CODE_REJECT_REASON,
            {{ clean_xna('NAME_CLIENT_TYPE') }} AS NAME_CLIENT_TYPE,
            {{ clean_xna('NAME_GOODS_CATEGORY') }} AS NAME_GOODS_CATEGORY,
            {{ clean_xna('NAME_PORTFOLIO') }} AS NAME_PORTFOLIO,
            {{ clean_xna('NAME_PRODUCT_TYPE') }} AS NAME_PRODUCT_TYPE,
            {{ clean_xna('NAME_SELLER_INDUSTRY') }} AS NAME_SELLER_INDUSTRY,
            {{ clean_xna('NAME_YIELD_GROUP') }} AS NAME_YIELD_GROUP,
            {{ clean_text('WEEKDAY_APPR_PROCESS_START') }} AS WEEKDAY_APPR_PROCESS_START,
            {{ clean_text('NAME_CONTRACT_STATUS') }} AS NAME_CONTRACT_STATUS,
            {{ clean_text('NAME_TYPE_SUITE') }} AS NAME_TYPE_SUITE,
            {{ clean_text('CHANNEL_TYPE') }} AS CHANNEL_TYPE,
            {{ clean_text('PRODUCT_COMBINATION') }} AS PRODUCT_COMBINATION,

            -- NHÓM 5: Tiền tệ & Tỷ lệ (đưa giá trị âm sai vật lý -> NULL; giữ nguyên phần hợp lệ)
            {{ nullif_negative('AMT_DOWN_PAYMENT') }} AS AMT_DOWN_PAYMENT,
            {{ nullif_negative('RATE_DOWN_PAYMENT') }} AS RATE_DOWN_PAYMENT
        ),

        -- CỘT CỜ BỔ SUNG (INTEGER 0/1: bảo toàn tín hiệu 365243 trước khi chuyển sang NULL)
        {{ flag_sentinel('DAYS_TERMINATION', 365243) }} AS IS_PREV_TERMINATION_OPEN,
        {{ flag_sentinel('DAYS_LAST_DUE', 365243) }} AS IS_PREV_LAST_DUE_PENDING,
        {{ flag_sentinel('DAYS_FIRST_DRAWING', 365243) }} AS IS_PREV_FIRST_DRAWING_UNSET

    FROM source
)

SELECT * FROM cleaned
