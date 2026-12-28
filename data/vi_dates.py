"""Spell Vietnamese dates the way people say them, before the teacher's normalizer.

The pinned normalizer reads "ngày 5 tháng 4 năm 2025" as "ngày năm tháng bốn năm
hai nghìn không trăm hai mươi lăm". Everyday speech says "ngày mùng năm tháng tư
năm hai ngàn hai mươi lăm" (the chosen voices are southern). This module rewrites only full or partial dates and
leaves every other number to the normalizer.
"""
from __future__ import annotations

import re

_DIGITS = ("không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín")


def _below_100(n: int) -> str:
    if n < 10:
        return _DIGITS[n]
    tens, ones = divmod(n, 10)
    words = "mười" if tens == 1 else f"{_DIGITS[tens]} mươi"
    if ones == 0:
        return words
    if ones == 5:
        return f"{words} lăm"
    if ones == 1 and tens > 1:
        return f"{words} mốt"
    return f"{words} {_DIGITS[ones]}"


def _day(n: int) -> str:
    return f"mùng {_below_100(n)}" if n <= 10 else _below_100(n)


def _month(n: int) -> str:
    return "tư" if n == 4 else _below_100(n)


def _year(n: int) -> str:
    """1900-2099 with the southern "ngàn"; other years are left to the normalizer."""
    if not 1900 <= n <= 2099:
        return str(n)
    head, rest = ("một ngàn chín trăm", n - 1900) if n < 2000 else ("hai ngàn", n - 2000)
    if rest == 0:
        return head
    return f"{head} lẻ {_DIGITS[rest]}" if rest < 10 else f"{head} {_below_100(rest)}"


def _valid(day: int, month: int) -> bool:
    return 1 <= day <= 31 and 1 <= month <= 12


# "20/11/1990", "ngày 1-1-2027"
_FULL = re.compile(r"(?<![\w/.-])(ngày\s+|mùng\s+|mồng\s+)?(\d{1,2})([/-])(\d{1,2})\3(\d{4})(?![\w/-])", re.I)
# "ngày 2/9" (without "ngày" a slash pair is too often a fraction or score)
_DAY_MONTH = re.compile(r"\b(ngày\s+|mùng\s+|mồng\s+)(\d{1,2})/(\d{1,2})(?![\w/])", re.I)
# "ngày 5 tháng 4", "mùng 5 tháng 4"
_SPOKEN = re.compile(r"\b(ngày\s+mùng\s+|ngày\s+mồng\s+|ngày\s+|mùng\s+|mồng\s+)(\d{1,2})(?=\s+tháng\s+\d)", re.I)
_MONTH = re.compile(r"\b(tháng\s+)(\d{1,2})(?![\w/]|[.,]\d)", re.I)
_YEAR = re.compile(r"\b(năm\s+)(\d{4})(?![\w/]|[.,]\d)", re.I)


def _prefix(word: str | None) -> str:
    """Keep the writer's "mùng"/"mồng"; otherwise return "ngày " to start the date."""
    return word if word else "ngày "


def _spoken_day(prefix: str, day: int) -> str:
    said = _day(day)
    if said.startswith("mùng ") and re.search(r"(mùng|mồng)\s+$", prefix, re.I):
        said = said[len("mùng "):]
    return prefix + said


def say_dates(text: str) -> str:
    def full(m: re.Match) -> str:
        day, month, year = int(m[2]), int(m[4]), int(m[5])
        if not _valid(day, month):
            return m[0]
        return f"{_spoken_day(_prefix(m[1]), day)} tháng {_month(month)} năm {_year(year)}"

    def day_month(m: re.Match) -> str:
        day, month = int(m[2]), int(m[3])
        if not _valid(day, month):
            return m[0]
        return f"{_spoken_day(m[1], day)} tháng {_month(month)}"

    def spoken(m: re.Match) -> str:
        day = int(m[2])
        return _spoken_day(m[1], day) if 1 <= day <= 31 else m[0]

    text = _FULL.sub(full, text)
    text = _DAY_MONTH.sub(day_month, text)
    text = _SPOKEN.sub(spoken, text)
    text = _MONTH.sub(lambda m: m[1] + _month(int(m[2])) if 1 <= int(m[2]) <= 12 else m[0], text)
    return _YEAR.sub(lambda m: m[1] + _year(int(m[2])), text)
