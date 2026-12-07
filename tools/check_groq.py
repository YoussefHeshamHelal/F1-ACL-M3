"""
Check which Groq chat models the key in .env can use, and with what rate limits.

Reads GROQ_API_KEY (and GROQ_API_KEY_2, GROQ_API_KEY_3, ... if present) from .env. No key is printed;
keys are shown only by their slot number.
For every active chat model it sends one tiny request ("Reply with OK") and prints
the latency, the token counts and the rate-limit headers Groq returns:
    x-ratelimit-limit-requests   requests per day (RPD)
    x-ratelimit-limit-tokens     tokens per minute (TPM)

Run from the project root:  python tools/check_groq.py
The last line is GROQ_OK (at least one chat model answered), GROQ_KEY_MISSING or GROQ_FAILED.
"""

import os
import re
import sys
import time


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOT_CHAT = re.compile(r"whisper|orpheus|tts|guard|compound|playai|distil", re.I)


def main():
    sys.path.insert(0, ROOT)
    from llm.client import load_keys
    keys = load_keys()
    if not keys:
        print("GROQ_KEY_MISSING")
        return 1
    ok = 0
    for slot, key in enumerate(keys, 1):
        print(f"===== key slot {slot}")
        ok += check_key(key)
    print("GROQ_OK" if ok else "GROQ_FAILED")
    return 0 if ok else 1


def check_key(key):
    from groq import Groq

    client = Groq(api_key=key, timeout=60, max_retries=0)
    try:
        models = client.models.list().data
    except Exception as e:  # no key text is ever part of these messages
        print("Listing models failed:", type(e).__name__, str(e)[:300])
        return 0

    print(f"{len(models)} active models for this key:")
    for m in sorted(models, key=lambda m: m.id):
        print(f"  {m.id:45s} owner={getattr(m, 'owned_by', '?'):15s} context={getattr(m, 'context_window', '?')}")

    chat = sorted(m.id for m in models if not NOT_CHAT.search(m.id))
    print("\nOne tiny request per chat model:")
    ok = 0
    for mid in chat:
        t0 = time.perf_counter()
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=mid,
                messages=[{"role": "user", "content": "Reply with the single word OK."}],
                temperature=0,
                max_completion_tokens=300,
            )
            r = raw.parse()
            h = raw.headers
            dt = time.perf_counter() - t0
            text = (r.choices[0].message.content or "").strip().replace("\n", " ")[:30]
            u = r.usage
            print(f"  {mid:45s} OK   {dt:5.2f}s in={u.prompt_tokens} out={u.completion_tokens} "
                  f"reply={text!r} RPD={h.get('x-ratelimit-limit-requests')} "
                  f"TPM={h.get('x-ratelimit-limit-tokens')} "
                  f"left_today={h.get('x-ratelimit-remaining-requests')}")
            ok += 1
        except Exception as e:
            print(f"  {mid:45s} FAIL {type(e).__name__}: {str(e)[:200]}")
        time.sleep(2.5)
    return ok


if __name__ == "__main__":
    sys.exit(main())
