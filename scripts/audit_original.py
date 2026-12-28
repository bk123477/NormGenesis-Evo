"""Audit the released NormGenesis corpus without changing text or invoking any model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def normalized(text):
    return ' '.join(text.replace('\\\\n', '\n').replace('\\n', '\n').split())


def audit(root):
    root = Path(root)
    files, global_dialogues = [], Counter()
    for path in sorted((root/'dataset').glob('*/*.json')):
        rows = json.loads(path.read_text())
        if not isinstance(rows, list):
            raise ValueError(f'Expected list: {path}')
        dialogue_counts, scenario_counts, categories = Counter(), Counter(), Counter()
        missing = escaped = narrator_lines = multi_speaker = 0
        for row in rows:
            if not isinstance(row, dict) or any(not isinstance(row.get(k), str) or not row[k].strip() for k in ('scenario','situation','dialogue','category','norm')):
                missing += 1
                continue
            text = row['dialogue']
            escaped += '\\n' in text
            lines = text.replace('\\\\n', '\n').replace('\\n', '\n').splitlines()
            speakers = set()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                match = re.match(r'^([^:：\n]{1,60})[:：]\s*(.+)$', line)
                if match and not match[1].startswith(('(', '（')):
                    speakers.add(match[1])
                else:
                    narrator_lines += 1
            multi_speaker += len(speakers) > 2
            dialogue_counts[normalized(text)] += 1
            scenario_counts[normalized(row['scenario'])] += 1
            categories[row['category']] += 1
        global_dialogues.update(dialogue_counts)
        files.append(dict(path=str(path.relative_to(root)), records=len(rows), missing_required_text=missing,
                          literal_newline_records=escaped, unparsed_nonempty_lines=narrator_lines,
                          records_over_two_speaker_labels=multi_speaker,
                          duplicate_dialogue_excess=sum(n-1 for n in dialogue_counts.values()),
                          duplicate_scenario_excess=sum(n-1 for n in scenario_counts.values()),
                          categories=dict(categories), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    if not files:
        raise ValueError('No dataset JSON files')
    return dict(files=files, total_records=sum(f['records'] for f in files),
                global_duplicate_dialogue_excess=sum(n-1 for n in global_dialogues.values()),
                note='Descriptive corpus audit only. Speaker parsing is a diagnostic heuristic; it does not identify independent scenario families or human dialogue quality.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('output')
    a = p.parse_args()
    result = audit(a.root)
    with Path(a.output).open('x') as out:
        json.dump(result, out, ensure_ascii=False, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != 'files'}))
