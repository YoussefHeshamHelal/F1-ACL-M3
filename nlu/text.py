"""Text normalisation and tokenisation shared by entity extraction and both intent classifiers."""
import html
import re
import unicodedata

from unidecode import unidecode

_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", re.UNICODE)


def fold(text):
    """Lower-case ASCII form: accents removed ('Räikkönen' -> 'raikkonen'), HTML entities decoded."""
    return unidecode(html.unescape(str(text))).lower()


def norm_phrase(text):
    """Normalised form of a name or phrase: folded, punctuation and hyphens -> spaces."""
    return " ".join(tok for tok, _raw, _start in tokenize(text))


def tokenize(text):
    """Tokens of `text` as (normalised token, raw token, character offset).

    Hyphens split words ('Mercedes-AMG' -> mercedes, amg). A possessive "'s" is dropped
    ("Leclerc's" -> leclerc); other apostrophes inside a name are kept ("d'Orey").
    """
    out = []
    for match in _TOKEN_RE.finditer(str(text)):
        raw = match.group(0)
        token = fold(raw)
        if token.endswith("'s"):
            token = token[:-2]
        token = token.strip("'")
        if token:
            out.append((token, raw, match.start()))
    return out


def is_sentence_start(text, offset):
    """True if the character at `offset` begins the message or follows . ? or !"""
    before = str(text)[:offset].rstrip()
    return before == "" or before[-1] in ".?!"
