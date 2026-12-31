"""Kiểm thử đường bàn giao Gold mà không cần dữ liệu thật hay quyền ghi R2.

- Dùng hồ sơ giả tách train/test, chỉ train có TARGET, có mã thiếu lịch sử.
- Kiểm tra thiếu cột, cột hằng, công thức sai và ghi đè hai tệp cố định.
- Kiểm tra khôi phục cặp cũ nếu tệp test bị khóa và xác minh SHA-256 sau upload.
"""
import hashlib
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import duckdb
import pytest
from botocore.exceptions import ClientError

from src.preprocessing import export_data as gold


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(gold, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(gold, "EXPORT_DIR", tmp_path / "data" / "exports")
    monkeypatch.setattr(gold, "ROWS", {"train": 3, "test": 3})
    monkeypatch.setattr(gold, "HISTORIES", {"bureau": ("BUR_LOAN_COUNT",)})
    monkeypatch.setattr(gold, "HISTORY_FLAGS", {"HAS_BUREAU_HISTORY": "BUR_LOAN_COUNT"})
    monkeypatch.setattr(gold, "GOLD_EXPRESSIONS", {
        "APP_CREDIT_INCOME_RATIO": "AMT_CREDIT / nullif(AMT_INCOME_TOTAL, 0)"
    })
    with duckdb.connect(":memory:") as db:
        db.execute("""
            create schema main_staging;
            create schema main_intermediate;
            create schema main_gold;
            create table main_intermediate.int_bureau as
            select * from (values (1,2), (2,4), (4,1), (5,2)) a(SK_ID_CURR, BUR_LOAN_COUNT);
        """)
        for kind, start in (("train", 1), ("test", 4)):
            target = ", i % 2 as TARGET" if kind == "train" else ""
            db.execute(f"""
                create table main_staging.stg_application_{kind} as
                select i as SK_ID_CURR, i + 1 as AMT_CREDIT, i % 3 as AMT_INCOME_TOTAL {target}
                from range({start}, {start + 3}) r(i);
                create table main_gold.gold_{kind} as
                select *, AMT_CREDIT / nullif(AMT_INCOME_TOTAL, 0) as APP_CREDIT_INCOME_RATIO,
                       (BUR_LOAN_COUNT is not null)::integer as HAS_BUREAU_HISTORY
                from main_staging.stg_application_{kind}
                left join main_intermediate.int_bureau using (SK_ID_CURR)
            """)
        yield db


def test_contract():
    assert gold.EXPORT_DIR == gold.PROJECT_ROOT / "data" / "exports" / "gold"
    names = [name for group in gold.HISTORIES.values() for name in group]
    assert len(names) == 50 and len(gold.GOLD_EXPRESSIONS) == 10
    assert len(gold.HISTORY_FLAGS) == 6
    assert len(set(names).union(gold.GOLD_EXPRESSIONS, gold.HISTORY_FLAGS)) == 66
    assert not {"SK_ID_CURR", "TARGET"}.intersection(names)


def test_export_only_two_gold_files(sample):
    folder = gold.EXPORT_DIR
    assert gold.export(sample, check_only=True) == {}
    assert not folder.exists()
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text("{}")
    (folder / "gold_train.parquet").write_bytes(b"old")
    files = gold.export(sample)
    assert set(files) == {folder / "gold_train.parquet", folder / "gold_test.parquet"}
    assert set(folder.iterdir()) == {*files, folder / "metrics.json"}
    train = sample.read_parquet(str(folder / "gold_train.parquet"))
    assert train.order("SK_ID_CURR").fetchall()[-1][-3:] == (None, None, 0)
    assert "TARGET" not in sample.read_parquet(str(folder / "gold_test.parquet")).columns


@pytest.mark.parametrize("sql, message", [
    ("alter table main_intermediate.int_bureau drop BUR_LOAN_COUNT", "Unexpected features"),
    ("update main_gold.gold_train set APP_CREDIT_INCOME_RATIO = 0", "Constant or empty"),
    ("update main_gold.gold_test set APP_CREDIT_INCOME_RATIO = null", "Constant or empty"),
    ("update main_gold.gold_test set APP_CREDIT_INCOME_RATIO = 9 where SK_ID_CURR=4", "Invalid derived"),
    ("update main_gold.gold_train set TARGET = 1 - TARGET", "disagrees"),
    ("update main_gold.gold_train set HAS_BUREAU_HISTORY = 0 where SK_ID_CURR = 1", "Invalid derived"),
])
def test_reject_bad_handoff(sample, sql, message):
    sample.execute(sql)
    with pytest.raises(ValueError, match=message):
        gold.export(sample)
    assert not gold.EXPORT_DIR.exists()


def test_second_file_locked_restores_first(sample, monkeypatch):
    folder = gold.EXPORT_DIR
    folder.mkdir(parents=True)
    for kind in gold.ROWS:
        (folder / f"gold_{kind}.parquet").write_text(kind)
    replace = Path.replace

    def simulate_lock(path, dest):
        if dest == folder / "gold_test.parquet":
            raise PermissionError("locked")
        return replace(path, dest)

    monkeypatch.setattr(Path, "replace", simulate_lock)
    with pytest.raises(PermissionError, match="locked"):
        gold.export(sample)
    assert sorted(p.read_text() for p in folder.iterdir()) == ["test", "train"]


def test_r2_update_and_verify(sample, monkeypatch):
    files = gold.export(sample)
    client = Mock()
    monkeypatch.setattr(gold.storage, "get_r2_client", lambda: client)
    for name in ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET_NAME"):
        monkeypatch.setenv(name, "test")
    objects = {"gold/gold_train.parquet": b"old"}

    def head(Bucket, Key):
        if Key not in objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        data = objects[Key]
        return {"ETag": "etag", "ContentLength": len(data),
                "Metadata": {"sha256": hashlib.sha256(data).hexdigest()}}

    def put(Bucket, Key, Body, Metadata, **condition):
        assert condition == ({"IfMatch": "etag"} if Key in objects else {"IfNoneMatch": "*"})
        objects[Key] = Body.read()
        assert Metadata == head(Bucket, Key)["Metadata"]

    client.head_object.side_effect = head
    client.put_object.side_effect = put
    client.get_object.side_effect = lambda Bucket, Key: {"Body": BytesIO(objects[Key])}
    gold.upload(files)
    assert objects == {f"gold/{p.name}": p.read_bytes() for p in files}
    gold.upload(files)
    assert client.put_object.call_count == 2
    client.get_object.side_effect = lambda **kwargs: {"Body": BytesIO(b"corrupt")}
    with pytest.raises(ValueError, match="SHA-256"):
        gold.upload(files)
