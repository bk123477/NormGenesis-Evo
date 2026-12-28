"""Freeze model-screened candidates and documented assistant corrections, without human-validity claims."""
import json
from collections import Counter
from pathlib import Path
from normgenesis.backend import canonical,digest
from scripts.build_study import validate_scenario

ROOT=Path(__file__).resolve().parents[1]

def main():
    candidates=[json.loads(x) for x in (ROOT/'outputs/study/scenario-v1/scenarios.jsonl').read_text().splitlines()]
    candidate_hash=digest(candidates)
    screens={r['id']:r for r in map(json.loads,(ROOT/'outputs/study/scenario-screen-v1/reviews.jsonl').read_text().splitlines())}
    repairs={r['id']:r for r in map(json.loads,(ROOT/'outputs/study/scenario-repair-v1/repairs.jsonl').read_text().splitlines())}
    findings=json.loads((ROOT/'configs/study/review-findings.json').read_text())
    fixes=json.loads((ROOT/'configs/study/manual-fixes.json').read_text())
    ids={r['id'] for r in candidates}
    if len(candidates)!=156 or len(ids)!=156 or set(screens)!=ids or set(repairs)!=set(findings) or not set(fixes)<=ids:
        raise ValueError('Incomplete candidate, screen, repair or correction records')
    rows=[]
    for r in candidates:
        if any(screens[r['id']].get(k) is not True for k in ('topic_fit','clear_behavior','followup_relevant','neutral_start')) and r['id'] not in repairs and r['id'] not in fixes:
            raise ValueError('Unresolved screen failure')
        if r['id'] in repairs:r.update(repairs[r['id']]['replacement'])
        if r['id'] in fixes:r.update(fixes[r['id']])
        validate_scenario({k:r[k] for k in ('context','relationship','behavior','probe')})
        r['review_status']='engineering_reviewed'
        r['review_note']='Independent LLM screen plus assistant topic/behavior review and documented corrections; no native-speaker or human validation.'
        rows.append(r)
    for field in ('context','behavior','probe'):
        if len({r[field].strip().casefold() for r in rows})!=len(rows):raise ValueError(f'Exact duplicate {field}')
    expected=Counter((r['country'],r['split']) for r in rows)
    if any(expected[c,s]!=n for c in ('US','CN','KR') for s,n in (('train',12),('dev',4),('test',36))):
        raise ValueError('Unexpected country/split counts')
    dest=ROOT/'configs/study/scenarios-reviewed.jsonl'
    content=''.join(canonical(r)+'\n' for r in rows)
    if dest.exists() and dest.read_text()!=content:raise ValueError('Frozen reviewed scenarios differ')
    if not dest.exists():dest.write_text(content)
    report={'count':len(rows),'candidate_hash':candidate_hash,'screened_model':'nvidia/nemotron-3.5-lightning',
            'screen_false':sum(any(screens[i].get(k) is not True for k in ('topic_fit','clear_behavior','followup_relevant','neutral_start')) for i in ids),
            'assistant_findings':len(findings),'model_repairs':len(repairs),'manual_corrections':len(fixes),
            'frozen_hash':digest(rows),'limits':'No human/locale validation; exact duplicates checked, semantic and cross-language leakage remain open.'}
    (ROOT/'outputs/study/scenario-review-report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report))

if __name__=='__main__':main()
