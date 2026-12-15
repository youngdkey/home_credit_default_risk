-- ============================================================================
-- Model: stg_application_train
-- Nguồn: bronze.application_train (307,511 dòng | 122 cột | grain: SK_ID_CURR)
-- Tóm tắt logic & rủi ro:
--   1. Đổi DAYS_EMPLOYED = 365243 -> NULL (55,374 dòng) kèm cờ IS_APP_EMPLOYED_ANOMALY;
--      giữ DAYS_REGISTRATION kiểu DOUBLE (do có 1 dòng phần lẻ -10,116.04167).
--   2. Ép BIGINT cho 13 cột số đếm/tuổi xe/ngày không phần lẻ (giữ nguyên NULL).
--   3. Quy cờ Y/N (FLAG_OWN_CAR, FLAG_OWN_REALTY) và EMERGENCYSTATE_MODE -> INTEGER (0/1/NULL);
--      TRIM toàn bộ cột chữ, đổi 'XNA' và 'Unknown' -> NULL.
--   4. Không cắt outlier (vd AMT_INCOME_TOTAL = 117M) và không impute ở staging -> tránh leakage.
-- ============================================================================

WITH source AS (
    SELECT * FROM {{ source('bronze', 'application_train') }}
),

cleaned AS (
    SELECT
        -- Giữ nguyên toàn bộ 122 cột gốc theo đúng thứ tự, chỉ ghi đè cột cần chuẩn hóa
        * REPLACE (
            -- NHÓM 1: Thời gian & Mã giả 365243 (giữ DAYS_REGISTRATION dạng DOUBLE vì có phần lẻ)
            NULLIF(DAYS_EMPLOYED, 365243) AS DAYS_EMPLOYED,
            CAST(DAYS_LAST_PHONE_CHANGE AS BIGINT) AS DAYS_LAST_PHONE_CHANGE,

            -- NHÓM 2: Số đếm & Tuổi xe (Bronze lưu DOUBLE do có NULL -> ép BIGINT, giữ nguyên NULL)
            CAST(OWN_CAR_AGE AS BIGINT) AS OWN_CAR_AGE,
            CAST(CNT_FAM_MEMBERS AS BIGINT) AS CNT_FAM_MEMBERS,
            CAST(OBS_30_CNT_SOCIAL_CIRCLE AS BIGINT) AS OBS_30_CNT_SOCIAL_CIRCLE,
            CAST(DEF_30_CNT_SOCIAL_CIRCLE AS BIGINT) AS DEF_30_CNT_SOCIAL_CIRCLE,
            CAST(OBS_60_CNT_SOCIAL_CIRCLE AS BIGINT) AS OBS_60_CNT_SOCIAL_CIRCLE,
            CAST(DEF_60_CNT_SOCIAL_CIRCLE AS BIGINT) AS DEF_60_CNT_SOCIAL_CIRCLE,
            CAST(AMT_REQ_CREDIT_BUREAU_HOUR AS BIGINT) AS AMT_REQ_CREDIT_BUREAU_HOUR,
            CAST(AMT_REQ_CREDIT_BUREAU_DAY AS BIGINT) AS AMT_REQ_CREDIT_BUREAU_DAY,
            CAST(AMT_REQ_CREDIT_BUREAU_WEEK AS BIGINT) AS AMT_REQ_CREDIT_BUREAU_WEEK,
            CAST(AMT_REQ_CREDIT_BUREAU_MON AS BIGINT) AS AMT_REQ_CREDIT_BUREAU_MON,
            CAST(AMT_REQ_CREDIT_BUREAU_QRT AS BIGINT) AS AMT_REQ_CREDIT_BUREAU_QRT,
            CAST(AMT_REQ_CREDIT_BUREAU_YEAR AS BIGINT) AS AMT_REQ_CREDIT_BUREAU_YEAR,

            -- NHÓM 3: Cờ nhị phân & Boolean -> INTEGER (1 / 0 / NULL)
            {{ yn_to_int('FLAG_OWN_CAR') }} AS FLAG_OWN_CAR,
            {{ yn_to_int('FLAG_OWN_REALTY') }} AS FLAG_OWN_REALTY,
            {{ bool_to_int('EMERGENCYSTATE_MODE') }} AS EMERGENCYSTATE_MODE,

            -- NHÓM 4: Phân loại dạng chữ (TRIM toàn bộ; đổi 'XNA' và 'Unknown' -> NULL)
            {{ clean_xna('CODE_GENDER') }} AS CODE_GENDER,
            {{ clean_xna('ORGANIZATION_TYPE') }} AS ORGANIZATION_TYPE,
            NULLIF({{ clean_text('NAME_FAMILY_STATUS') }}, 'Unknown') AS NAME_FAMILY_STATUS,
            {{ clean_text('NAME_CONTRACT_TYPE') }} AS NAME_CONTRACT_TYPE,
            {{ clean_text('NAME_TYPE_SUITE') }} AS NAME_TYPE_SUITE,
            {{ clean_text('NAME_INCOME_TYPE') }} AS NAME_INCOME_TYPE,
            {{ clean_text('NAME_EDUCATION_TYPE') }} AS NAME_EDUCATION_TYPE,
            {{ clean_text('NAME_HOUSING_TYPE') }} AS NAME_HOUSING_TYPE,
            {{ clean_text('OCCUPATION_TYPE') }} AS OCCUPATION_TYPE,
            {{ clean_text('WEEKDAY_APPR_PROCESS_START') }} AS WEEKDAY_APPR_PROCESS_START,
            {{ clean_text('FONDKAPREMONT_MODE') }} AS FONDKAPREMONT_MODE,
            {{ clean_text('HOUSETYPE_MODE') }} AS HOUSETYPE_MODE,
            {{ clean_text('WALLSMATERIAL_MODE') }} AS WALLSMATERIAL_MODE
        ),

        -- CỘT CỜ BỔ SUNG (INTEGER 0/1: bảo toàn tín hiệu DAYS_EMPLOYED = 365243 trước khi NULL hóa)
        {{ flag_sentinel('DAYS_EMPLOYED', 365243) }} AS IS_APP_EMPLOYED_ANOMALY

    FROM source
)

SELECT * FROM cleaned
