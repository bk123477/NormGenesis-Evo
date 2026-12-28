"""Shared paid-call ledger: reserve before sending, retain unknown/failure costs."""
import json
import math
from pathlib import Path
import sqlite3
import uuid

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT/'configs/openrouter/paid-budget.json'
LEDGER = ROOT/'outputs/openrouter/paid-spend.sqlite'


def reserve(model, body, policy_path=POLICY, ledger_path=LEDGER):
    policy = json.loads(Path(policy_path).read_text())
    if model not in policy['models']:
        raise ValueError('Paid model not in approved budget policy')
    prices = policy['models'][model]
    size = len(json.dumps(body['messages'],ensure_ascii=False).encode())
    tokens = body['max_tokens']
    if size > policy['max_input_bytes'] or not 0 < tokens <= policy['max_output_tokens']:
        raise ValueError('Request exceeds paid input/output limits')
    # UTF-8 byte count plus framing allowance conservatively budgets text tokenization.
    amount = math.ceil((size+1024)*prices['prompt'] + tokens*prices['completion'])
    cap = math.floor(policy['cap_usd']*1_000_000)
    Path(ledger_path).parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(ledger_path,timeout=30) as db:
        db.execute('CREATE TABLE IF NOT EXISTS spend (id TEXT PRIMARY KEY, model TEXT, reserved_micro INTEGER, charged_micro INTEGER, status TEXT)')
        db.execute('BEGIN IMMEDIATE')
        used = db.execute('SELECT coalesce(sum(charged_micro),0) FROM spend').fetchone()[0]
        if used+amount > cap:
            raise RuntimeError('Global USD10 API budget exhausted; no request sent')
        identifier = uuid.uuid4().hex
        db.execute('INSERT INTO spend VALUES (?,?,?,?,?)',(identifier,model,amount,amount,'reserved_or_unknown'))
    return identifier, prices


def settle(identifier, usage, ledger_path=LEDGER):
    cost = usage.get('cost')
    if type(cost) not in (int,float) or not math.isfinite(cost) or cost < 0:
        raise RuntimeError('Missing valid billed cost; reservation retained, stop paid calls')
    actual = math.ceil(cost*1_000_000)
    with sqlite3.connect(ledger_path,timeout=30) as db:
        db.execute('BEGIN IMMEDIATE')
        row = db.execute('SELECT reserved_micro,status FROM spend WHERE id=?',(identifier,)).fetchone()
        if not row or row[1] != 'reserved_or_unknown':
            raise ValueError('Unknown or already settled cost reservation')
        db.execute('UPDATE spend SET charged_micro=?,status=? WHERE id=?',(actual,'settled',identifier))
    if actual > row[0]:
        raise RuntimeError('Billed cost exceeded conservative reservation; inspect before resuming')
