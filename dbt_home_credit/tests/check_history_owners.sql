-- Kiểm tra một SK_ID_PREV chỉ có một chủ trên cả bốn nguồn.
-- Đối chiếu cả hợp đồng thiếu Previous để phát hiện xung đột giữa các bảng con.
-- Chỉ hợp nhất các cặp mã lịch sử. Lỗi được báo theo số lượng, không xuất ID.
with owners as (
    {% for source in ['previous_application', 'pos_cash_balance', 'credit_card_balance', 'installments_payments'] %}
    select SK_ID_PREV, min(SK_ID_CURR) as first_id, max(SK_ID_CURR) as last_id
    from {{ ref('stg_' ~ source) }}
    group by SK_ID_PREV
    {% if not loop.last %}union all{% endif %}
    {% endfor %}
), conflicts as (
    select SK_ID_PREV
    from owners
    group by SK_ID_PREV
    having min(first_id) <> max(last_id)
)
select count(*) as conflicts from conflicts having count(*) > 0
