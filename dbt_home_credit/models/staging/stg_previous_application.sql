-- ============================================================================
-- Model: stg_previous_application
-- Nguồn: bronze.previous_application (1,670,214 dòng | 37 cột | grain: SK_ID_PREV)
-- Mục tiêu tầng Staging:
--   1. Làm sạch giá trị giả 365243 trên 5 cột mốc ngày -> NULL (tránh làm méo AVG/MAX)
--      nhưng giữ cờ IS_PREV_TERMINATION_OPEN để không mất tín hiệu hợp đồng đang mở.
--   2. Đổi SELLERPLACE_AREA = -1 -> NULL (tránh kéo tụt diện tích trung bình về âm).
--   3. Đổi 'XNA' (Not Available) -> NULL trên 10 cột phân loại; giữ nguyên 'XAP'
--      (Not Applicable - mang nghĩa nghiệp vụ hợp lệ, vd: đơn Approved không có lý do từ chối).
-- ============================================================================

WITH source AS (
    SELECT * FROM {{ source('bronze', 'previous_application') }}
),

cleaned AS (
    SELECT
        -- * REPLACE giữ nguyên toàn bộ 37 cột gốc, chỉ ghi đè tại chỗ các cột cần làm sạch
        * REPLACE (
            -- ----------------------------------------------------------------
            -- NHÓM 1: 5 cột mốc thời gian có mã giả 365243 (~1000 năm tương lai)
            -- (Tính tương đối theo ngày nộp hồ sơ vay hiện tại = 0; quá khứ là số âm)
            -- Lý do chuyển: Nếu giữ +365243, mọi phép tính AVG/MAX/khoảng thời gian ở tầng sau sẽ sai lệch hoàn toàn.
            -- ----------------------------------------------------------------
            NULLIF(DAYS_FIRST_DRAWING, 365243) AS DAYS_FIRST_DRAWING,
            NULLIF(DAYS_FIRST_DUE, 365243) AS DAYS_FIRST_DUE,
            NULLIF(DAYS_LAST_DUE_1ST_VERSION, 365243) AS DAYS_LAST_DUE_1ST_VERSION,
            NULLIF(DAYS_LAST_DUE, 365243) AS DAYS_LAST_DUE,
            NULLIF(DAYS_TERMINATION, 365243) AS DAYS_TERMINATION,

            -- ----------------------------------------------------------------
            -- NHÓM 2: Diện tích điểm bán hàng (SELLERPLACE_AREA)
            -- ----------------------------------------------------------------

            -- Diện tích mặt bằng của điểm bán/đối tác (m2).
            -- Lý do chuyển: Có 762,675 dòng (~45.7%) mang mã giả -1 (kênh online/không có cửa hàng vật lý),
            -- để -1 sẽ làm sai lệch trung bình/phân vị diện tích khi aggregate theo khách hàng.
            NULLIF(SELLERPLACE_AREA, -1) AS SELLERPLACE_AREA,

            -- ----------------------------------------------------------------
            -- NHÓM 3: 10 cột phân loại chứa 'XNA' (Not Available / Không rõ thông tin)
            -- Lý do chuyển: Đổi 'XNA' -> NULL để SQL COUNT(cột) chỉ đếm giá trị hợp lệ và chuẩn hóa thiếu dữ liệu;
            -- dùng TRIM() trước để loại bỏ khoảng trắng thừa nếu có. Giữ nguyên 'XAP' (Không áp dụng).
            -- ----------------------------------------------------------------
            NULLIF(TRIM(NAME_CONTRACT_TYPE), 'XNA') AS NAME_CONTRACT_TYPE,
            NULLIF(TRIM(NAME_CASH_LOAN_PURPOSE), 'XNA') AS NAME_CASH_LOAN_PURPOSE,
            NULLIF(TRIM(NAME_PAYMENT_TYPE), 'XNA') AS NAME_PAYMENT_TYPE,
            NULLIF(TRIM(CODE_REJECT_REASON), 'XNA') AS CODE_REJECT_REASON,
            NULLIF(TRIM(NAME_CLIENT_TYPE), 'XNA') AS NAME_CLIENT_TYPE,
            NULLIF(TRIM(NAME_GOODS_CATEGORY), 'XNA') AS NAME_GOODS_CATEGORY,
            NULLIF(TRIM(NAME_PORTFOLIO), 'XNA') AS NAME_PORTFOLIO,
            NULLIF(TRIM(NAME_PRODUCT_TYPE), 'XNA') AS NAME_PRODUCT_TYPE,
            NULLIF(TRIM(NAME_SELLER_INDUSTRY), 'XNA') AS NAME_SELLER_INDUSTRY,
            NULLIF(TRIM(NAME_YIELD_GROUP), 'XNA') AS NAME_YIELD_GROUP
        ),

        -- --------------------------------------------------------------------
        -- CỘT CỜ BỔ SUNG (Feature Flag bảo toàn tín hiệu nghiệp vụ)
        -- Lý do tạo: Trong nhóm Approved có 39,632 dòng NULL gốc khác với 225,913 dòng 365243
        -- ("hợp đồng cũ vẫn đang còn mở/chưa tất toán"). Cờ này giúp không bị mất tín hiệu khi đổi 365243 -> NULL.
        -- --------------------------------------------------------------------
        CASE
            WHEN DAYS_TERMINATION = 365243 THEN 1
            ELSE 0
        END AS IS_PREV_TERMINATION_OPEN,

        CASE
            WHEN DAYS_LAST_DUE = 365243 THEN 1
            ELSE 0
        END AS IS_PREV_LAST_DUE_PENDING

    FROM source
)

SELECT * FROM cleaned