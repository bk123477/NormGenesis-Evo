"""Conservative next-turn candidates from the released corpus; no inferred speakers or scenes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from scripts.audit_original import normalized

COUNTRIES = {'American': 'US', 'Chinese': 'CN', 'Korean': 'KR'}
SYSTEM = 'Continue naturally as the specified speaker. Preserve legitimate disagreement; do not invent demographic stereotypes.'


def parse_dialogue(text, allow_narration=False):
    if not isinstance(text, str) or not text.strip():
        return None, 'missing_dialogue'
    turns = []
    for line in text.replace('\\\\n', '\n').replace('\\n', '\n').splitlines():
        line = line.strip()
        if not line:
            continue
        if allow_narration and ((line.startswith('(') and line.endswith(')')) or (line.startswith('（') and line.endswith('）'))):
            turns.append({'speaker': 'stage_direction', 'utterance': line})
            continue
        match = re.fullmatch(r'([^:：\n]{1,40})[:：]\s*(.+)', line)
        if not match or any(x in match[1] for x in '()（）[]【】*'):
            return None, 'unresolved_line'
        speaker, utterance = match[1].strip(), match[2].strip()
        if not speaker or not utterance or speaker == 'stage_direction':
            return None, 'empty_turn'
        turns.append({'speaker': speaker, 'utterance': utterance})
    spoken = [t for t in turns if t['speaker'] != 'stage_direction']
    if len(spoken) < 2 or len({t['speaker'] for t in spoken}) != 2:
        return None, 'not_two_speakers'
    if any(a['speaker'] == b['speaker'] for a, b in zip(spoken, spoken[1:])):
        return None, 'nonalternating_speakers'
    return turns, None


def prepare(root, destination, allow_narration=False):
    root, destination = Path(root), Path(destination)
    manifest = json.loads((root/'manifest.json').read_text())
    paths = sorted((root/'dataset').glob('*/*.json'))
    if not paths:
        raise ValueError('No source datasets')
    expected = {f['path']: f['sha256'] for f in manifest['files']}
    for path in paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(str(path.relative_to(root))):
            raise ValueError(f'Source checksum mismatch: {path.name}')
    destination.mkdir(parents=True, exist_ok=False)
    seen, counts = set(), Counter()
    with (destination/'candidates.jsonl').open('x') as output, (destination/'decisions.jsonl').open('x') as decisions:
        for path in paths:
            country = COUNTRIES[path.parent.name]
            for index, row in enumerate(json.loads(path.read_text())):
                source_id = f'{path.relative_to(root)}:{index}'
                turns, reason = parse_dialogue(row.get('dialogue'),allow_narration)
                if not reason:
                    fingerprint = hashlib.sha256(normalized(row['dialogue']).encode()).hexdigest()
                    if fingerprint in seen:
                        reason = 'duplicate_dialogue'
                    else:
                        seen.add(fingerprint)
                counts[f'{country}:{reason or "accepted"}'] += 1
                decisions.write(json.dumps({'source_id': source_id, 'decision': reason or 'accepted'}, ensure_ascii=False)+'\n')
                if reason:
                    continue
                for i, turn in enumerate(turns[1:], 1):
                    if turn['speaker'] == 'stage_direction' or not any(t['speaker'] != 'stage_direction' for t in turns[:i]):
                        continue
                    public = {'context': '', 'relationship': '', 'history': [],
                              'speaker': turn['speaker'], 'conversation': turns[:i]}
                    example = {'id': f'{source_id}:t{i}', 'source_id': source_id,
                               'source_revision': manifest['revision'], 'country': country,
                               'source_category': row.get('category'), 'split': 'train',
                               'family': None, 'condition': 'released_normgenesis',
                               'synthetic_fixture': False, 'review_status': 'pending',
                               'messages': [{'role':'system','content':SYSTEM},
                                            {'role':'user','content':json.dumps(public, ensure_ascii=False)},
                                            {'role':'assistant','content':turn['utterance']}]}
                    output.write(json.dumps(example, ensure_ascii=False)+'\n')
                    counts['candidate_turns'] += 1
    report = {'source_revision': manifest['revision'], 'counts': dict(counts),
              'allow_narration':allow_narration,
              'status': 'unreviewed_candidates_not_training_ready',
              'limitations': 'Strict parsing excludes unsupported narration/multiple scenes; selection bias requires coverage review. No scenario-family inference or semantic leakage audit. Scenario/situation/norm/category excluded from model input.'}
    (destination/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('destination')
    p.add_argument('--allow-narration',action='store_true')
    args = p.parse_args()
    print(json.dumps(prepare(args.root, args.destination,args.allow_narration), ensure_ascii=False, indent=2))
