"""The turn log (brief section 3.b): "Log every turn: the user message, the intent, the entities, the
template, the Cypher, the retrieved results, the prompt, the answer, the model, the latency, and the token
counts."

One JSON object per line in `logs/turns.jsonl` (the folder is not committed: it can hold anything a user
types). Set the environment variable F1_APP_LOG to write somewhere else; `eval/check_app.py` uses this to
write the committed sample `eval/results/app_logs/sample_turns.jsonl`. The API key is never logged, only the
key slot (1, 2, 3) of each call.
"""

import datetime as _dt
import json
import os
import re
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, "logs", "turns.jsonl")


def log_path():
    return os.environ.get("F1_APP_LOG") or DEFAULT_PATH


def display_path():
    """The log path for the interface: relative to the project when it is inside it; breakable at '/'."""
    path = os.path.abspath(log_path())
    try:
        rel = os.path.relpath(path, ROOT)
        if not rel.startswith(".."):
            path = rel
    except ValueError:           # another drive
        pass
    return path.replace("\\", "/").replace("/", "/​")


def _plain(v):
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [_plain(x) for x in v]
    if isinstance(v, float) and v != v:
        return None
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if hasattr(v, "to_dict"):
        return _plain(v.to_dict())
    if hasattr(v, "item"):                 # numpy scalars
        return v.item()
    return str(v)


_ACCOUNT_IDS = re.compile(r"\b(org|user|proj)_[A-Za-z0-9]+")


def redact(text):
    """Error texts from the API can name the account (organisation id); the log keeps only the kind of id."""
    return _ACCOUNT_IDS.sub(lambda m: m.group(1) + "_[redacted]", text) if text else text


def llm_entry(out):
    """The per-model part of a log record, from an `llm.answer.answer()` or `llm.explanation.explain()` result."""
    r = out.get("result")
    return {
        "model": out["model"],
        "prompt": out.get("prompt"),
        "answer": out["text"],
        "fallback": out.get("fallback", False),
        "shown_error": out.get("user_message"),
        "ok": r.ok if r else None,
        "latency_s": round(r.latency_s, 3) if r and r.latency_s is not None else None,
        "input_tokens": r.input_tokens if r else None,
        "output_tokens": r.output_tokens if r else None,
        "reasoning_tokens": r.reasoning_tokens if r else None,
        "error_kind": r.error_kind if r else None,
        "error_detail": redact(r.error_detail) if r else None,
        "key_slot": r.key_slot if r else None,
    }


_lock = threading.Lock()


def write(record, path=None):
    """Append one record; returns the path written. A failure to log never breaks the chat."""
    path = path or log_path()
    record = {"time": _dt.datetime.now().isoformat(timespec="seconds"), **record}
    line = json.dumps(_plain(record), ensure_ascii=False, default=str)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with _lock, open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        return None
    return path
