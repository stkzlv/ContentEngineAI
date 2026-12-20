"""A topic's sources: where its numbers come from (design 0046, #953).

A topic entry can list `sources`, each with a `name`, a `url` and optional
`values`: the exact figures, dates and quotes taken from that source. Code
uses them twice. Every number in the script is looked up in the values, so a
figure that differs from its source is reported before voicing (REQ-CNT-204),
and the description ends with a line naming the sources (REQ-CNT-206).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlparse

SOURCE_KEYS = ("name", "url", "values")
SOURCES_PREFIX = "Sources: "

_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {
    "thousand": 10**3,
    "million": 10**6,
    "billion": 10**9,
    "trillion": 10**12,
}
_NUMBER_WORDS = {*_UNITS, *_TENS, "hundred", *_SCALES}
_STARTERS = {*_UNITS, *_TENS}

# A numeral, with thousands separators or a decimal part, and an optional
# scale word after it ("1.5 million"). Not inside a word or after a dot, so
# an id such as "B0TEST1" or the "4" of "2.4" read alone yields nothing.
_NUMERAL = re.compile(
    r"(?<![\w.,])(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<dec>\d+))?"
    r"(?:\s+(?P<scale>(?i:thousand|million|billion|trillion))\b"
    r"|(?P<abbr>[kK]|M|B|bn)\b)?"
)
# "5k", "1.5M", "$1.2B": the letter scales the number. Case-sensitive, so
# "5m" (metres) and "5b" stay 5.
_ABBREVIATIONS = {"k": 10**3, "m": 10**6, "b": 10**9, "bn": 10**9}
_WORD = re.compile(r"[a-z]+", re.I)


class SourcesError(ValueError):
    """A topic's `sources` list that can't be used, with the source named."""


@dataclass(frozen=True)
class Number:
    """A number found in text: what it says, and its value."""

    text: str
    value: Decimal


def parse_sources(raw: Any) -> list[dict[str, Any]]:
    """A topic entry's `sources`, checked and in stored form.

    Each source is a mapping with a non-empty `name`, an http(s) `url`, and
    optional `values`: a list of text, numbers read as text.
    """
    if not isinstance(raw, list) or not raw:
        raise SourcesError("'sources' must be a non-empty list")
    sources: list[dict[str, Any]] = []
    for i, entry in enumerate(raw):
        where = f"source {i + 1}"
        if not isinstance(entry, dict):
            raise SourcesError(f"{where}: expected a mapping")
        unknown = set(entry) - set(SOURCE_KEYS)
        if unknown:
            raise SourcesError(
                f"{where}: unknown key(s): {', '.join(sorted(map(str, unknown)))}"
            )
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            raise SourcesError(f"{where}: 'name' must be non-empty text")
        url = entry.get("url")
        if not isinstance(url, str) or urlparse(url.strip()).scheme not in (
            "http",
            "https",
        ):
            raise SourcesError(f"{where} ({name.strip()!r}): 'url' must be http(s)")
        if not urlparse(url.strip()).hostname:
            raise SourcesError(f"{where} ({name.strip()!r}): 'url' has no host")
        values = entry.get("values", [])
        if values is None:
            values = []
        if not isinstance(values, list) or any(
            isinstance(v, bool) or not isinstance(v, str | int | float | date)
            for v in values
        ):
            raise SourcesError(
                f"{where} ({name.strip()!r}): 'values' must be a list of text"
            )
        # An unquoted YAML date loads as a date: kept as written.
        texts = [v.isoformat() if isinstance(v, date) else str(v) for v in values]
        sources.append(
            {
                "name": " ".join(name.split()),
                "url": url.strip(),
                "values": [" ".join(t.split()) for t in texts if t.strip()],
            }
        )
    return sources


def _value(
    num: str, dec: str | None, scale: str | None, abbr: str | None
) -> Decimal | None:
    try:
        value = Decimal(num.replace(",", "") + (f".{dec}" if dec else ""))
    except InvalidOperation:
        return None
    if scale:
        value *= _SCALES[scale.lower()]
    elif abbr:
        value *= _ABBREVIATIONS[abbr.lower()]
    return value.normalize()


def _numerals(text: str) -> list[tuple[int, int, Number]]:
    found = []
    for match in _NUMERAL.finditer(text):
        value = _value(match["num"], match["dec"], match["scale"], match["abbr"])
        if value is not None:
            found.append((match.start(), match.end(), Number(match[0], value)))
    return found


def _spelled(text: str) -> list[tuple[int, int, Number]]:
    """Runs of number words read as one value: "two hundred and fifty".

    A run ends at punctuation, at an "and" not after "hundred" or a scale
    word ("five and ten" is two numbers), and at a word that can't extend the
    value ("nineteen eighty-four" is two). "a" or "an" before "hundred" or a
    scale word counts as one. A lone "one" is skipped: it is far more often a
    pronoun or an article ("one port") than a figure.
    """
    found = []
    words = list(_WORD.finditer(text))

    def gap(j: int) -> str:
        return text[words[j - 1].end() : words[j].start()]

    i = 0
    while i < len(words):
        first = words[i][0].lower()
        following = words[i + 1][0].lower() if i + 1 < len(words) else ""
        led_by_a = first in ("a", "an") and following in ("hundred", *_SCALES)
        if first not in _STARTERS and not led_by_a:
            i += 1
            continue
        total, current, last = 0, 0, i
        previous = ""
        j = i + 1 if led_by_a else i
        if led_by_a:
            current = 1
        while j < len(words):
            if j > i and gap(j).strip(" -"):
                break
            word = words[j][0].lower()
            low = current % 100
            if word == "and":
                after = words[j + 1][0].lower() if j + 1 < len(words) else ""
                if previous not in ("hundred", *_SCALES) or after not in _STARTERS:
                    break
                j += 1
                continue
            if word in _UNITS:
                if low and not (low % 10 == 0 and low >= 20 and _UNITS[word] < 10):
                    break
                current += _UNITS[word]
            elif word in _TENS:
                if low:
                    break
                current += _TENS[word]
            elif word == "hundred":
                if current >= 100:
                    break
                current = max(current, 1) * 100
            elif word in _SCALES:
                total += max(current, 1) * _SCALES[word]
                current = 0
            else:
                break
            previous, last = word, j
            j += 1
        start, end = words[i].start(), words[last].end()
        if not (last == i and first == "one"):
            number = Number(text[start:end], Decimal(total + current))
            found.append((start, end, number))
        i = last + 1
    return found


def numbers_in(text: str) -> list[Number]:
    """Every number in `text`, numerals and spelled-out ones, in text order.

    A scale word after a numeral counts ("1.5 million" is 1500000), and a
    percent sign or an ordinal suffix doesn't change the value.
    """
    spans = _numerals(text)
    taken = [(s, e) for s, e, _ in spans]
    for s, e, number in _spelled(text):
        if not any(s < te and ts < e for ts, te in taken):
            spans.append((s, e, number))
    return [n for _, _, n in sorted(spans, key=lambda span: span[0])]


def unsourced_numbers(script: str, sources: list[dict[str, Any]]) -> list[str]:
    """The script's numbers that no source's `values` give, as written.

    Compared by value, so "three" matches "3" and "1.5 million" matches
    "1,500,000".
    """
    given = {
        n.value
        for source in sources
        for text in source.get("values", [])
        for n in numbers_in(str(text))
    }
    return [n.text for n in numbers_in(script) if n.value not in given]


def _host(url: str) -> str:
    host = urlparse(url).hostname or ""
    return host[4:] if host.startswith("www.") else host


def sources_line(sources: list[dict[str, Any]]) -> str:
    """The description's closing line: each source's name and host."""
    parts = []
    for source in sources:
        name, host = source.get("name", ""), _host(source.get("url", ""))
        if not name:
            continue
        named = not host or host.lower() in name.lower()
        part = name if named else f"{name} ({host})"
        if part not in parts:
            parts.append(part)
    return SOURCES_PREFIX + ", ".join(parts) if parts else ""
