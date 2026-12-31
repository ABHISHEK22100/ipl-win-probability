"""Small text helpers for match results and commentary."""

from __future__ import annotations


def count_noun(count: int, singular: str, plural: str | None = None) -> str:
    """Return ``'1 run'`` or ``'6 wickets'`` with the noun agreeing with the count."""
    n = int(count)
    word = singular if abs(n) == 1 else (plural if plural is not None else f"{singular}s")
    return f"{n} {word}"
