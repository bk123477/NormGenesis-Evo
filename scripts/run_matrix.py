"""Materialize and run paired conditions without modifying source configs."""
import argparse
import json
from pathlib import Path
from normgenesis.core import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument('config')
    p.add_argument('matrix')
    p.add_argument('output')
    a = p.parse_args()
    base = json.loads(Path(a.config).read_text())
    base['countries'] = [str((Path(a.config).resolve().parent / x).resolve()) for x in base['countries']]
    matrix = json.loads(Path(a.matrix).read_text())
    output = Path(a.output)
    output.mkdir(parents=True, exist_ok=True)
    for seed in matrix['seeds']:
        for condition in matrix['conditions']:
            c = dict(base, seed=seed, condition=condition)
            path = output / f'{condition}-{seed}.json'
            content = json.dumps(c, ensure_ascii=False, indent=2)+'\n'
            if path.exists() and path.read_text() != content:
                raise ValueError(f'Existing matrix config differs: {path}')
            path.write_text(content)
            print(run(path, output / f'{condition}-{seed}'), flush=True)


if __name__ == '__main__':
    main()
