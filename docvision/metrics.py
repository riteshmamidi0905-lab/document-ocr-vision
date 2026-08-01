"""Character- and word-error rates via edit distance (from scratch)."""

from __future__ import annotations

from typing import List, Sequence


def _levenshtein(a: Sequence, b: Sequence) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


def _norm(s: str) -> str:
    return " ".join(s.split())


def cer(reference: str, hypothesis: str) -> float:
    ref = _norm(reference)
    if not ref:
        return 0.0 if not _norm(hypothesis) else 1.0
    return _levenshtein(ref, _norm(hypothesis)) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    ref = _norm(reference).split()
    if not ref:
        return 0.0 if not _norm(hypothesis) else 1.0
    return _levenshtein(ref, _norm(hypothesis).split()) / len(ref)
