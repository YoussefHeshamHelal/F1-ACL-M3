"""One Groq chat call that never raises (brief section 3.a).

The API key is read from the environment or from `.env` in the project root (`GROQ_API_KEY=...`).
Extra keys may follow as `GROQ_API_KEY_2`, `GROQ_API_KEY_3`, ...: when a model reaches the daily limit of
one key, the next key is used for that model. `.env` is in .gitignore, so no key enters the repository,
and nothing here prints or logs a key (the log records only which key slot, 1, 2, ..., was used).

Every failure (no key, no network, timeout, rate limit, model refused the request, empty answer) comes
back as an `LLMResult` with `ok=False`. The interface then shows only `API_ERROR_MESSAGE` and falls back
to a direct reading of the retrieved results; the details stay in `error_kind` / `error_detail` for the log.
"""

import os
import re
import threading
import time
from dataclasses import asdict, dataclass
from typing import Optional

from llm.models import MODELS, SEED, TEMPERATURE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_ERROR_MESSAGE = "API connection error"
_THINK = re.compile(r"<think>.*?</think>", re.S)


@dataclass
class LLMResult:
    model: str
    ok: bool
    text: str = ""
    latency_s: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    error_kind: Optional[str] = None      # missing_key | rate_limit | daily_limit | context_length | status |
                                          # connection | timeout | empty | other
    error_detail: Optional[str] = None
    retry_after_s: Optional[float] = None
    key_slot: Optional[int] = None        # 1 = GROQ_API_KEY, 2 = GROQ_API_KEY_2, ... (never the key itself)

    @property
    def user_message(self):
        """What the interface shows about this call: nothing when it worked, otherwise only the brief's text."""
        return None if self.ok else API_ERROR_MESSAGE

    def to_dict(self):
        return asdict(self)


def to_messages(prompt):
    """A prompt dict {"system", optional "turns": [{"user", "assistant"}], "user"} as chat messages."""
    messages = []
    if prompt.get("system"):
        messages.append({"role": "system", "content": prompt["system"]})
    for turn in prompt.get("turns", []):
        messages.append({"role": "user", "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    messages.append({"role": "user", "content": prompt["user"]})
    return messages


def load_keys():
    """GROQ_API_KEY, then GROQ_API_KEY_2, GROQ_API_KEY_3, ... (empty values are skipped)."""
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except ImportError:
        pass
    keys = [os.getenv("GROQ_API_KEY", "").strip()]
    n = 2
    while os.getenv(f"GROQ_API_KEY_{n}") is not None:
        keys.append(os.getenv(f"GROQ_API_KEY_{n}", "").strip())
        n += 1
    return [k for k in keys if k]


def _retry_after(exc):
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


class GroqClient:
    def __init__(self, api_key=None, timeout=30.0, max_retries=0):
        if api_key is not None:
            self.api_keys = [api_key] if api_key else []
        else:
            self.api_keys = load_keys()
        self.timeout = timeout
        self.max_retries = max_retries
        self._clients = {}
        self._slot = {}            # model -> index of the key in use (daily limits are per model)
        self._lock = threading.Lock()

    @property
    def has_key(self):
        return bool(self.api_keys)

    def _groq(self, slot=0):
        if slot not in self._clients:
            from groq import Groq
            self._clients[slot] = Groq(api_key=self.api_keys[slot], timeout=self.timeout,
                                       max_retries=self.max_retries)
        return self._clients[slot]

    def request_settings(self, model, max_tokens=None):
        info = MODELS.get(model)
        settings = {"temperature": TEMPERATURE, "seed": SEED,
                    "max_completion_tokens": max_tokens or (info.max_output_tokens if info else 1024)}
        if info:
            settings.update(info.extra)
        return settings

    def chat(self, model, messages, max_tokens=None):
        """One call; on a daily limit it moves this model to the next key and tries again."""
        if not self.has_key:
            return LLMResult(model, False, error_kind="missing_key", error_detail="GROQ_API_KEY is not set")
        while True:
            with self._lock:
                slot = self._slot.get(model, 0)
            result = self._call(model, messages, max_tokens, slot)
            if result.error_kind != "daily_limit" or slot + 1 >= len(self.api_keys):
                return result
            with self._lock:
                if self._slot.get(model, 0) == slot:
                    self._slot[model] = slot + 1

    def _call(self, model, messages, max_tokens, slot):
        settings = self.request_settings(model, max_tokens)
        start = time.perf_counter()
        try:
            raw = self._groq(slot).chat.completions.with_raw_response.create(model=model, messages=messages,
                                                                            **settings)
            response = raw.parse()
        except Exception as exc:   # every failure becomes a flag; the key is never part of these messages
            latency = time.perf_counter() - start
            kind, detail = _classify(exc)
            return LLMResult(model, False, latency_s=latency, error_kind=kind, error_detail=detail,
                             retry_after_s=_retry_after(exc), key_slot=slot + 1)
        latency = time.perf_counter() - start
        choice = response.choices[0]
        text = _THINK.sub("", choice.message.content or "").strip()
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        result = LLMResult(model, bool(text), text=text, latency_s=latency,
                           input_tokens=getattr(usage, "prompt_tokens", None),
                           output_tokens=getattr(usage, "completion_tokens", None),
                           reasoning_tokens=getattr(details, "reasoning_tokens", None) if details else None,
                           finish_reason=choice.finish_reason, key_slot=slot + 1)
        if not text:
            result.error_kind = "empty"
            result.error_detail = f"no answer text (finish_reason={choice.finish_reason})"
        return result


def _classify(exc):
    name = type(exc).__name__
    message = str(exc)[:500]
    low = message.lower()
    if name == "RateLimitError":
        if "per day" in low or "(tpd)" in low or "(rpd)" in low:
            return "daily_limit", message
        return "rate_limit", message
    if name in ("APITimeoutError",):
        return "timeout", message
    if name in ("APIConnectionError",):
        return "connection", message
    if "context" in low and ("length" in low or "window" in low or "too long" in low or "maximum" in low):
        return "context_length", message
    if hasattr(exc, "status_code"):
        return "status", f"HTTP {exc.status_code}: {message}"
    return "other", f"{name}: {message}"
