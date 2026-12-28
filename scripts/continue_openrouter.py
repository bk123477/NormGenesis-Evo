"""Resume the two budget-capped paid pilots; preserve all prior free runs."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from normgenesis.backend import QuotaExhausted, RateLimited
from normgenesis.core import run
from normgenesis.evaluation import summarize

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.chdir(ROOT)
    for line in Path('.env').read_text().splitlines():
        key, sep, value = line.partition('=')
        if sep and key in {'NGE_API_KEY', 'NGE_JUDGE_API_KEY', 'NGE_BASE_URL', 'NGE_JUDGE_BASE_URL'}:
            os.environ[key] = value
    status = {'updated_utc': datetime.now(timezone.utc).isoformat(), 'runs': [], 'state': 'running'}
    path = Path('outputs/openrouter/progress.json')
    for index in [1, 2]:
        out = Path(f'outputs/openrouter/paid-pilot-v2-{index}')
        try:
            result = run(f'configs/openrouter/paid-pilot-{index}.json', out)
            status['runs'].append({**result, **summarize(out)})
            print(json.dumps(status['runs'][-1]), flush=True)
        except (QuotaExhausted, RuntimeError, ValueError, OSError) as exc:
            status['state'] = 'waiting_quota' if isinstance(exc, QuotaExhausted) else ('waiting_provider' if isinstance(exc, RateLimited) else 'needs_inspection')
            status['error'] = str(exc)
            status['run'] = str(out)
            if (out/'run.sqlite').exists():
                status['partial'] = summarize(out)
            if isinstance(exc, RateLimited):
                continue
            break
    else:
        if status['state'] == 'running':
            status['state'] = 'pilots_complete'
    status['updated_utc'] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(status, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(status, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
