"""Strict parsing of Paprika's free-text recipe times.

Paprika stores prep, cook and total time as free text ("15 mins",
"1 hr 30 min"). ``parse_minutes`` reads only plain durations made of hours
and minutes and returns None for anything else (ranges, "about", "plus
overnight", bare numbers), so callers never guess a time.
"""

from __future__ import annotations

import re
from fractions import Fraction

_UNITS = {
    "h": 60, "hr": 60, "hrs": 60, "hour": 60, "hours": 60,
    "m": 1, "min": 1, "mins": 1, "minute": 1, "minutes": 1,
}
_NUMBER = r"(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)"
_PART = re.compile(rf"\s*({_NUMBER})\s*([a-z]+)\.?\s*(?:,|and)?", re.IGNORECASE)


def _number(text: str) -> Fraction:
    parts = text.split()
    if len(parts) == 2:
        return Fraction(parts[0]) + Fraction(parts[1])
    return Fraction(parts[0])


def parse_minutes(text: str | None) -> int | None:
    """Return the whole number of minutes in a plain duration, else None.

    Accepts "15 min", "9 mins", "1 hr 15 min", "1 1/2 hours", "1.5 hr",
    "2hrs 10mins", "1 hour and 5 minutes". Each unit may appear once, hours
    before minutes. Returns None for blank text, ranges, approximate or
    qualified times, unitless numbers, and anything that is not a whole
    number of minutes.
    """
    s = str(text or "").strip()
    if not s:
        return None
    pos, total, seen = 0, Fraction(0), []
    while pos < len(s):
        m = _PART.match(s, pos)
        if not m or m.end() == pos:
            return None
        unit = _UNITS.get(m.group(2).lower())
        if unit is None or unit in seen or (seen and unit > seen[-1]):
            return None
        seen.append(unit)
        total += _number(m.group(1)) * unit
        pos = m.end()
    if total.denominator != 1:
        return None
    return int(total)


def format_minutes(minutes: int) -> str:
    """Format minutes the way the library already writes totals: "25 min", "1 hr", "6 hr 15 min"."""
    hours, mins = divmod(int(minutes), 60)
    if hours and mins:
        return f"{hours} hr {mins} min"
    if hours:
        return f"{hours} hr"
    return f"{mins} min"


def total_from_prep_cook(prep_time: str | None, cook_time: str | None) -> str:
    """Return "prep + cook" as text when both are plain durations and the sum is above zero, else ""."""
    prep, cook = parse_minutes(prep_time), parse_minutes(cook_time)
    if prep is None or cook is None or prep + cook <= 0:
        return ""
    return format_minutes(prep + cook)
