import hashlib
import json
import sqlite3
import pytest
from scripts.cloud import backup


def test_empty_sqlite_sidecars_do_not_invalidate_completed_backup(tmp_path):
    db=tmp_path/'run.sqlite'
    with sqlite3.connect(db) as conn:conn.execute('create table data (value text)')
    backup.create(tmp_path);before=(tmp_path/'backup-manifest.json').read_bytes()
    wal=tmp_path/'run.sqlite-wal';shm=tmp_path/'run.sqlite-shm'
    wal.write_bytes(b'');shm.write_bytes(b'index')
    assert backup.verify(tmp_path)==1
    assert (tmp_path/'backup-manifest.json').read_bytes()==before
    wal.write_bytes(b'pending transactions')
    with pytest.raises(ValueError,match='Backup contents'):backup.verify(tmp_path)
    wal.write_bytes(b'')
    with sqlite3.connect(db) as conn:conn.execute("insert into data values ('changed')")
    with pytest.raises(ValueError,match='Backup contents'):backup.verify(tmp_path)


def test_legacy_empty_sidecar_manifest_and_real_wal_remain_distinct(tmp_path):
    db=tmp_path/'run.sqlite'
    with sqlite3.connect(db) as conn:conn.execute('create table data (value text)')
    backup.create(tmp_path);manifest=tmp_path/'backup-manifest.json'
    expected=json.loads(manifest.read_text())
    expected['files']['run.sqlite-wal']=hashlib.sha256(b'').hexdigest()
    expected['files']['run.sqlite-shm']=hashlib.sha256(b'old index').hexdigest()
    manifest.write_text(json.dumps(expected))
    assert backup.verify(tmp_path)==1
    (tmp_path/'run.sqlite-wal').write_bytes(b'new transaction')
    with pytest.raises(ValueError):backup.verify(tmp_path)


def test_arbitrary_auxiliary_names_are_not_ignored(tmp_path):
    (tmp_path/'data.sqlite').write_bytes(b'not a database');backup.create(tmp_path)
    (tmp_path/'data.sqlite-wal').write_bytes(b'')
    with pytest.raises(ValueError):backup.verify(tmp_path)
