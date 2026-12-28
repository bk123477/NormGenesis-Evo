"""Bounded recovery for invalid responses and transient provider failures."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import math
import time
import urllib.error
from normgenesis.backend import RateLimited,canonical,digest

VALIDATION_ERRORS = {
    'Invalid utterance', 'Invalid action', 'end must be boolean', 'Invalid judge rating',
    'Invalid stereotype flag', 'Invalid outcome', 'Invalid judge evidence',
    'Invalid proposed belief', 'Update scope mismatch', 'Unobserved or self-authored update evidence',
    'Invalid interpretation', 'Unsupported change',
    'Model did not return a JSON object; raw response saved, event not committed',
    'Model output must be an object', 'Missing completion content; raw response saved',
    'Judge must provide boolean compliant and short reason',
}


def transient(error):
    if isinstance(error, urllib.error.HTTPError):
        return error.code in {429, 500, 502, 503, 504}
    return isinstance(error, (RateLimited, urllib.error.URLError)) or any(
        f'HTTP {status}' in str(error) for status in (429, 500, 502, 503, 504))


def retry_transient(fn, attempts=3):
    for index in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if not transient(exc) or index == attempts-1:
                raise
            time.sleep(2 ** index)


def checked_call(original, backend, kind, payload, instruction, validator):
    try:
        return retry_transient(lambda: original(backend, kind, payload, instruction, validator))
    except ValueError as exc:
        if str(exc) not in VALIDATION_ERRORS:
            raise
        error = str(exc)
    for index in range(1, 4):
        retry_payload = {**payload, 'validation_error': error, 'validation_retry': index}
        if error == 'Invalid outcome':
            retry_payload['allowed_outcomes']=['adherence','violation','repair','negotiation','disagreement','unresolved']
        try:
            result = retry_transient(lambda: backend.call(kind + '_validation_retry', retry_payload,
                instruction + '\nReturn only the required schema and permitted values. Never invent evidence IDs.'))
            try:
                return result, validator(result)
            except ValueError as exc:
                old,new=payload.get('belief'),result.get('belief')
                if (kind=='update' and str(exc)=='Unsupported change' and result.get('evidence_ids')==[]
                    and result.get('scope')==payload.get('scope') and result.get('interpretation')==payload.get('interpretation')
                    and type(old) in (int,float) and type(new) in (int,float) and math.isfinite(old) and math.isfinite(new)
                    and old!=new and math.isclose(old,new,rel_tol=0,abs_tol=1e-12)):
                    corrected={**result,'belief':old}
                    transition=validator(corrected)
                    record={'policy':'unchanged_float_normalization_v2','kind':kind,'model':backend.config['model'],
                            'event_id':payload.get('event_id'),'agent_id':payload.get('self',{}).get('id'),
                            'scope':payload.get('scope'),'original_belief':new,'stored_belief':old,
                            'absolute_difference':abs(old-new),'validation_retry':index}
                    backend.db.execute('CREATE TABLE IF NOT EXISTS recovery_audit (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
                    backend.db.execute('INSERT OR IGNORE INTO recovery_audit VALUES (?,?)',(digest(record),canonical(record)))
                    backend.db.commit()
                    return corrected,transition
                raise
        except ValueError as exc:
            if str(exc) not in VALIDATION_ERRORS:
                raise
            error = str(exc)
    raise ValueError(f'{error}; validation retries exhausted; original responses retained')


def parallel_map(fn, items, workers):
    if not 1 <= workers <= 8:
        raise ValueError('workers must be between 1 and 8')
    items = iter(items)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        for _ in range(workers):
            item = next(items, None)
            if item is not None:
                pending.add(pool.submit(fn, item))
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                if future.exception() is not None:
                    raise future.exception()
            for future in finished:
                yield future.result()
                item = next(items, None)
                if item is not None:
                    pending.add(pool.submit(fn, item))
