-- Đối chiếu tập mã ở cả hai chiều cho từng cặp Application và Gold.
-- So sánh nhãn gốc của train theo mã hồ sơ, kể cả trường hợp NULL.
-- Kiểm tra hai tập rời nhau mà không ghép các dòng train và test.
with
{% for kind in ['train', 'test'] %}
{{ kind }}_errors as (
    select count(*) as n
    from {{ ref('stg_application_' ~ kind) }} a
    full join {{ ref('gold_' ~ kind) }} g using (SK_ID_CURR)
    where a.SK_ID_CURR is null or g.SK_ID_CURR is null
    {% if kind == 'train' %}or a.TARGET is distinct from g.TARGET{% endif %}
),
{% endfor %}
overlap_errors as (
    select count(*) as n from {{ ref('gold_train') }}
    where SK_ID_CURR in (select SK_ID_CURR from {{ ref('gold_test') }})
)
select tr.n as train_errors, te.n as test_errors, ov.n as overlapping_ids
from train_errors tr, test_errors te, overlap_errors ov
where tr.n + te.n + ov.n > 0
