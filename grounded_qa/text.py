"""Tokenisation shared by BM25, TF-IDF, the confidence check and the extractive answerer."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers herself him himself his how i if in into is it
    its itself just me more most my myself no nor not now of off on once only or other our ours
    ourselves out over own same she should so some such than that the their theirs them
    themselves then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours yourself yourselves
    i'm it's what's there's let's tell please also get got may might must shall us via per
    """.split()
)


def _stem(token: str) -> str:
    """Very light suffix stripping: enough to match 'refunds'/'refund', 'policies'/'policy'."""
    if token.endswith("'s"):
        token = token[:-2]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    return [_stem(t) for t in tokens if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip(" -*\t") for p in _SENTENCE.split(text)]
    return [p for p in parts if len(p) > 3]
