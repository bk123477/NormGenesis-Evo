"""Fetch the public clean NormDial CSVs at a fixed release revision."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

REV='31ba525b9785646e11c60668163c565bae80da3d'
CATEGORIES=('apology','compliments','condolence','criticism','greeting','leave','persuasion','request','respond_compliments','thanks')


def fetch(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    paths=[f'NormDial_clean_dataset/{c}/{kind}/{topic}/cleaned_dialogue.csv' for c in ('American','Chinese') for kind in ('adherence','violation') for topic in CATEGORIES]
    def one(path):
        dest=root/path;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            req=urllib.request.Request(f'https://raw.githubusercontent.com/Aochong-Li/NormDial/{REV}/{path}',headers={'User-Agent':'NormGenesis-Evo research'})
            with urllib.request.urlopen(req,timeout=60) as r:data=r.read()
            temp=dest.with_suffix('.csv.tmp');temp.write_bytes(data);temp.replace(dest)
        data=dest.read_bytes()
        return {'path':path,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:files=list(pool.map(one,paths))
    manifest={'repository':'https://github.com/Aochong-Li/NormDial','revision':REV,'files':files,
              'license':'No explicit repository license found; research use and redistribution must be checked independently.'}
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'files':len(files),'bytes':sum(x['bytes'] for x in files),'revision':REV}))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args();fetch(a.output)
