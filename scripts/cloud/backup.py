"""Hash private GPU results before stopping the instance; verify the local copy."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def hashes(directory):
    directory=Path(directory);files={};transient=set();paths=sorted(directory.rglob('*'))
    for p in paths:
        if p.is_symlink():raise ValueError(f'Symlink is not allowed in results: {p}')
    for wal in paths:
        if wal.name.endswith('.sqlite-wal') and wal.is_file() and wal.stat().st_size==0:
            db=wal.with_name(wal.name[:-4])
            if db.is_file():
                with db.open('rb') as f:valid=f.read(16)==b'SQLite format 3\x00'
                if valid:transient.update((wal,db.with_name(db.name+'-shm')))
    for p in paths:
        if p in transient:continue
        if p.is_file() and p.name not in {'backup-manifest.json','.run.lock'}:
            files[str(p.relative_to(directory))]=sha(p)
    return files


def create(directory):
    directory=Path(directory)
    with (directory/'.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('GPU study is still writing; backup cannot be verified') from None
        data={'files':hashes(directory)}
        if not data['files']:raise ValueError('No GPU result files to back up')
        (directory/'backup-manifest.json').write_text(json.dumps(data,indent=2)+'\n')
    return len(data['files'])


def verify(directory):
    directory=Path(directory);expected=json.loads((directory/'backup-manifest.json').read_text())['files']
    # Older manifests may include an empty WAL and its transient shared index.
    for name,digest in list(expected.items()):
        if name.endswith('.sqlite-wal') and digest==hashlib.sha256(b'').hexdigest() and name[:-4] in expected:
            expected.pop(name);expected.pop(name[:-4]+'-shm',None)
    actual=hashes(directory)
    if actual!=expected:raise ValueError('Backup contents differ from remote manifest')
    return len(actual)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['create','verify']);p.add_argument('directory');a=p.parse_args()
    n=create(a.directory) if a.action=='create' else verify(a.directory)
    print(json.dumps({'action':a.action,'verified_files':n}))
