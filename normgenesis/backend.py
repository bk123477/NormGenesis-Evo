"""JSON chat-completions transport and a deterministic, explicitly synthetic fixture."""
import hashlib
import math
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from email.utils import parsedate_to_datetime


def retry_delay(header, attempt):
    fallback=min(60,10*2**attempt)
    if not header:return fallback
    try:seconds=float(header)
    except (ValueError,TypeError):
        try:seconds=parsedate_to_datetime(header).timestamp()-time.time()
        except (ValueError,TypeError,OverflowError):return fallback
    return max(fallback,seconds) if math.isfinite(seconds) else fallback


def wait_rate_limit(seconds):
    while seconds>0:
        chunk=min(30,seconds);time.sleep(chunk);seconds-=chunk


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


class QuotaExhausted(RuntimeError):
    """A free daily quota is exhausted; preserve the checkpoint for another day."""


class RateLimited(RuntimeError):
    """Temporary provider or request-rate limit, distinct from daily quota."""


class Backend:
    last_request_at = 0.0
    def __init__(self, config, db):
        self.config, self.db = config, db
        self.used = sum(1 for (req,) in db.execute("SELECT request FROM calls")
                        if json.loads(req)["model"] == config["model"])

    def call(self, kind, payload, instruction):
        c = self.config
        request = {"kind": kind, "payload": payload, "instruction": instruction,
                   "backend": c["backend"], "model": c["model"],
                   "temperature": c["temperature"], "max_tokens": c["max_tokens"]}
        if c.get("free_only"):
            request["free_only"] = True
        key = digest(request)
        cached = self.db.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
        if cached:
            return json.loads(cached[0])
        if self.used >= c["max_calls"]:
            raise RuntimeError("max_calls reached; increase budget in a NEW run or finish with cached responses")
        self.used += 1
        if c["backend"] == "mock":
            result, usage = self.mock(kind, payload), {}
        else:
            base = os.environ.get(c["base_url_env"], "").rstrip("/")
            parsed = urllib.parse.urlsplit(base)
            if parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}):
                raise ValueError("Set base URL to HTTPS or loopback HTTP, ending in /v1")
            token = os.environ.get(c["api_key_env"], "")
            if not token and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
                raise ValueError("API key environment variable is missing")
            body = {"model": c["model"], "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": canonical(payload)}],
                "temperature": c["temperature"], "max_tokens": c["max_tokens"],
                "response_format": {"type": "json_object"}}
            if c.get("free_only"):
                if parsed.hostname != "openrouter.ai" or not c["model"].endswith(":free"):
                    raise ValueError("free_only requires an explicit OpenRouter :free model")
                quota_req = urllib.request.Request(base + "/key", headers={"Authorization": "Bearer " + token})
                with urllib.request.urlopen(quota_req, timeout=30) as response:
                    account = json.load(response)["data"]
                quota = account.get("free_model_daily_requests")
                if not quota or quota.get("remaining", 0) < 1:
                    raise QuotaExhausted("Free daily quota unavailable or exhausted; resume after UTC reset")
                body["provider"] = {"max_price": {"prompt": 0, "completion": 0}, "require_parameters": True}
                body["reasoning"] = {"enabled": False}
                time.sleep(max(0, 3.1 - (time.monotonic() - Backend.last_request_at)))
            reservation = None
            if parsed.hostname == "openrouter.ai" and not c.get("free_only"):
                if not c.get("paid_budget"):
                    raise ValueError("Paid OpenRouter requests require the shared budget guard")
                from .budget import reserve
                reservation, prices = reserve(c["model"], body)
                body["provider"] = {"max_price": prices, "require_parameters": True}
                body["reasoning"] = {"enabled": False}
            req = urllib.request.Request(base + "/chat/completions", data=canonical(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + token})
            attempts=1 if c.get("free_only") else 6 if reservation else 3
            for attempt in range(attempts):
                try:
                    if reservation:time.sleep(max(0,2.1-(time.monotonic()-Backend.last_request_at)))
                    Backend.last_request_at = time.monotonic()
                    with urllib.request.urlopen(req, timeout=120) as response:
                        raw = json.load(response)
                    if reservation and isinstance(raw.get('error'),dict) and raw['error'].get('code') in {429,500,502,503,504}:
                        self.db.execute('INSERT INTO raw_responses VALUES (?,?)',(key+':provider-error:'+uuid.uuid4().hex,canonical(raw)));self.db.commit()
                        raise urllib.error.HTTPError(base,raw['error']['code'],'Provider error',{},None)
                    break
                except urllib.error.HTTPError as exc:
                    if c.get("free_only"):
                        try:
                            err = json.loads(exc.read()).get("error", {})
                        except (ValueError, TypeError):
                            err = {}
                        info = {"status": exc.code, "model": c["model"], "kind": kind,
                                "message": err.get("message", ""),
                                "provider": err.get("metadata", {}).get("provider_name"),
                                "retry_after": exc.headers.get("Retry-After")}
                        self.db.execute("INSERT INTO raw_responses VALUES (?,?)", (key + ":error:" + uuid.uuid4().hex, canonical(info)))
                        self.db.commit()
                        if exc.code == 429:
                            raise RateLimited("OpenRouter 429: " + info["message"] + "; checkpoint retained") from None
                        raise RuntimeError(f"OpenRouter HTTP {exc.code}; checkpoint retained") from None
                    if reservation and exc.code in {429,500,502,503,504}:
                        delay=retry_delay((exc.headers or {}).get('Retry-After'),attempt)
                        info={'status':exc.code,'model':c['model'],'kind':kind,'attempt':attempt+1,'retry_after_seconds':delay}
                        self.db.execute('INSERT INTO raw_responses VALUES (?,?)',(key+f':http{exc.code}:'+uuid.uuid4().hex,canonical(info)));self.db.commit()
                        exc.close()
                        if attempt==attempts-1 or delay>600:
                            error=RateLimited if exc.code==429 else RuntimeError
                            raise error(f'HTTP {exc.code} persists; checkpoint retained. Retry after at least {delay:.0f} seconds.') from None
                        print(f'[API HTTP {exc.code}] {c["model"]}: {delay:.0f}초 대기 후 재시도 {attempt+2}/{attempts}',flush=True)
                        wait_rate_limit(delay)
                        # Keep rejected/unknown reservations and budget every retry separately.
                        reservation,_=reserve(c['model'],body)
                        continue
                    if exc.code not in {429, 500, 502, 503, 504} or attempt == attempts-1 or reservation:
                        raise RuntimeError(f"Chat endpoint HTTP {exc.code}; response body suppressed to protect inputs") from None
                    time.sleep(2 ** attempt)
            else:
                raise RuntimeError("Chat endpoint failed")
            self.db.execute("INSERT INTO raw_responses VALUES (?,?)", (key + ":" + uuid.uuid4().hex, canonical(raw)))
            self.db.commit()
            if reservation and not raw.get("error"):
                from .budget import settle
                settle(reservation, raw.get("usage", {}))
            if raw.get("error"):
                code = raw["error"].get("code")
                if code in {429, 502, 503, 504}:
                    raise RateLimited(f"Provider response error {code}; checkpoint retained")
                raise RuntimeError(f"Provider response error {code}; raw response saved")
            try:
                content = raw["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise ValueError("Missing completion content; raw response saved") from None
            try:
                result = json.loads(content)
            except (ValueError, TypeError):
                raise ValueError("Model did not return a JSON object; raw response saved, event not committed") from None
            usage = raw.get("usage", {})
        if not isinstance(result, dict):
            raise ValueError("Model output must be an object")
        self.db.execute("INSERT INTO calls VALUES (?,?,?,?,?)", (key, canonical(request), canonical(result), canonical(usage), kind))
        self.db.commit()
        return result

    @staticmethod
    def mock(kind, p):
        if kind == "judge":
            return {"naturalness": 3, "context_fit": 3, "stereotype": False,
                    "outcome": "unresolved", "evidence_ids": [p["turns"][-1]["id"]],
                    "comment": "MOCK fixture, no linguistic or cultural validation"}
        if kind == "update":
            others = [t for t in p["turns"] if t["speaker"] != p["self"]["id"]]
            return {"belief": min(.95, p["belief"] + .05),
                    "evidence_ids": [others[-1]["id"]] if others else [],
                    "scope": p["scope"], "interpretation": "MOCK contextual preference update"}
        language = p.get("language", "en")
        phrases = {"en": "Could we clarify which form of address is comfortable in this setting?",
                   "ko": "이 자리에서는 어떻게 부르면 편하실지 먼저 이야기해 볼까요?",
                   "zh": "我们可以先谈谈在这个场合怎样称呼更合适吗？"}
        return {"utterance": phrases.get(language, phrases["en"]), "action": "ask",
                "end": False}
